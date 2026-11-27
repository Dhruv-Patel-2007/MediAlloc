"""
Reproducibility and RNG isolation tests for MediAlloc.

Specification: Master Blueprint v3.3.2 Sections 9.1, 9.2, 13 (test_reproducibility.py).
Verifies:
- Bit-exact determinism for identical seed + action trajectories (dynamic, manifest, and same-instance reset).
- Full state reset isolation (queues, admitted carryover beds, waits, SLA flags, arrival ring, patient ID counter).
- Dynamic B / rho sampling reproducibility and cross-seed diversity.
- Comparable initial hour-0 states across distinct policies on the same seed.
- Complete independence from global numpy.random state.
"""

from __future__ import annotations

import numpy as np

from medialloc import ICUEnvironment
from medialloc.baselines import (
    FCFSPolicy,
    FixedPriorityPolicy,
    SeverityWeightedGreedyPolicy,
)

TEST_SMOKE_E_S_ROUNDED = 40.8
VAL_MANIFEST = "data/scenario_manifests/validation_manifest.json"
TEST_MANIFEST = "data/scenario_manifests/test_manifest.json"


def _make_smoke_env(**kwargs) -> ICUEnvironment:
    return ICUEnvironment(E_S_rounded_override=TEST_SMOKE_E_S_ROUNDED, **kwargs)


def _snapshot_full_state(env: ICUEnvironment) -> tuple:
    """Capture complete episode state across queues, beds, clocks, ring buffer, and IDs."""
    queued = tuple(
        (
            key,
            tuple(
                (
                    p.patient_id,
                    int(p.patient_class),
                    p.arrival_hour,
                    p.waiting_time,
                    p.stay_hours,
                    p.sla_breached,
                    p.is_burn_in_patient,
                )
                for p in env.queues[key]
            ),
        )
        for key in ("critical", "urgent", "standard")
    )
    admitted = tuple(
        (
            p.patient_id,
            int(p.patient_class),
            p.arrival_hour,
            p.waiting_time,
            p.stay_hours,
            p.elapsed_treatment,
            p.sla_breached,
            p.is_burn_in_patient,
        )
        for p in env.admitted_patients
    )
    return (
        env.B,
        float(env.rho),
        env.free_beds,
        env.current_hour,
        env.measured_waits,
        env.next_patient_id,
        tuple(env.arrivals_ring),
        queued,
        admitted,
    )


def _run_fcfs_episode(env: ICUEnvironment, seed: int) -> tuple[tuple, list[tuple]]:
    obs, info = env.reset(seed=seed)
    snap = _snapshot_full_state(env)
    policy = FCFSPolicy()
    trace: list[tuple] = [(obs.copy(), info["queue_heads"], info["bed_capacity"], info["workload_rho"])]
    done = False
    while not done:
        mask = env.action_masks()
        act = policy.select_action(obs, mask, info=info)
        obs, rew, term, trunc, info = env.step(act)
        trace.append(
            (
                act,
                obs.copy(),
                rew,
                term,
                trunc,
                info["queue_counts"],
                info["adverse_counts"],
                info["reward_breakdown"],
            )
        )
        done = term or trunc
    return snap, trace


def _assert_traces_identical(trace_a: list[tuple], trace_b: list[tuple]) -> None:
    assert len(trace_a) == len(trace_b)
    assert np.array_equal(trace_a[0][0], trace_b[0][0])
    assert trace_a[0][1:] == trace_b[0][1:]
    for step_a, step_b in zip(trace_a[1:], trace_b[1:]):
        assert step_a[0] == step_b[0]
        assert np.array_equal(step_a[1], step_b[1])
        assert step_a[2:] == step_b[2:]


class TestReproducibility:
    """Verify deterministic RNG isolation, intra-instance reset isolation, and episode reproducibility."""

    def test_identical_seed_produces_bit_exact_trajectory_across_instances(self) -> None:
        env_a = _make_smoke_env(reward_id="R3", B=10, rho=1.0)
        env_b = _make_smoke_env(reward_id="R3", B=10, rho=1.0)
        try:
            snap_a, trace_a = _run_fcfs_episode(env_a, seed=777)
            snap_b, trace_b = _run_fcfs_episode(env_b, seed=777)
            assert snap_a == snap_b
            _assert_traces_identical(trace_a, trace_b)
        finally:
            env_a.close()
            env_b.close()

    def test_repeated_reset_on_same_instance_leaves_zero_stale_state(self) -> None:
        """
        Running an episode on seed=777, dirtying state with seed=888, and resetting the SAME
        ICUEnvironment instance back to seed=777 must reproduce identical full state & trajectory.
        """
        env = _make_smoke_env(reward_id="R2", B=8, rho=1.1)
        try:
            snap_first, trace_first = _run_fcfs_episode(env, seed=777)

            # Dirty same instance using a completely different episode
            _run_fcfs_episode(env, seed=888)

            snap_repeat, trace_repeat = _run_fcfs_episode(env, seed=777)
            assert snap_first == snap_repeat
            _assert_traces_identical(trace_first, trace_repeat)
        finally:
            env.close()

    def test_manifest_mode_seed_deterministic_for_val_and_test_manifests(self) -> None:
        for manifest_path, m_seed, exp_b, exp_rho in [
            (VAL_MANIFEST, 100015, 8, 1.2),
            (TEST_MANIFEST, 200015, 8, 1.2),
        ]:
            env_a = _make_smoke_env(reward_id="R1", manifest_path=manifest_path)
            env_b = _make_smoke_env(reward_id="R1", manifest_path=manifest_path)
            try:
                obs_a, info_a = env_a.reset(seed=m_seed)
                obs_b, info_b = env_b.reset(seed=m_seed)
                assert np.array_equal(obs_a, obs_b)
                assert info_a["bed_capacity"] == info_b["bed_capacity"] == exp_b
                assert info_a["workload_rho"] == info_b["workload_rho"] == exp_rho
                assert _snapshot_full_state(env_a) == _snapshot_full_state(env_b)
            finally:
                env_a.close()
                env_b.close()

    def test_dynamic_capacity_and_rho_sampling_reproducible_and_diverse(self) -> None:
        """Dynamic mode (B=None, rho=None) is deterministic per seed and diverse across seeds."""
        env_a = _make_smoke_env(reward_id="R1")
        env_b = _make_smoke_env(reward_id="R1")
        try:
            obs_a, info_a = env_a.reset(seed=42)
            obs_b, info_b = env_b.reset(seed=42)
            assert info_a["bed_capacity"] == info_b["bed_capacity"]
            assert info_a["workload_rho"] == info_b["workload_rho"]
            assert np.array_equal(obs_a, obs_b)
            assert _snapshot_full_state(env_a) == _snapshot_full_state(env_b)

            sampled_pairs = set()
            snapshots = set()
            for ep_seed in range(1, 20):
                _obs, ep_info = env_a.reset(seed=ep_seed)
                assert ep_info["bed_capacity"] in {8, 10, 12}
                assert 0.5 <= ep_info["workload_rho"] <= 1.3
                sampled_pairs.add((ep_info["bed_capacity"], round(ep_info["workload_rho"], 6)))
                snapshots.add(_snapshot_full_state(env_a))

            assert len(sampled_pairs) > 5
            assert len(snapshots) == 19
        finally:
            env_a.close()
            env_b.close()

    def test_common_burn_in_identical_across_distinct_policies(self) -> None:
        """Different policies evaluated on the same seed start from identical hour-0 state."""
        env1 = _make_smoke_env(reward_id="R1", manifest_path=VAL_MANIFEST)
        env2 = _make_smoke_env(reward_id="R1", manifest_path=VAL_MANIFEST)
        env3 = _make_smoke_env(reward_id="R1", manifest_path=VAL_MANIFEST)
        try:
            obs1, info1 = env1.reset(seed=100015)
            obs2, info2 = env2.reset(seed=100015)
            obs3, info3 = env3.reset(seed=100015)

            assert np.array_equal(obs1, obs2) and np.array_equal(obs2, obs3)
            assert info1["queue_heads"] == info2["queue_heads"] == info3["queue_heads"]
            assert _snapshot_full_state(env1) == _snapshot_full_state(env2) == _snapshot_full_state(env3)

            act1 = FixedPriorityPolicy().select_action(obs1, env1.action_masks(), info=info1)
            act2 = FCFSPolicy().select_action(obs2, env2.action_masks(), info=info2)
            act3 = SeverityWeightedGreedyPolicy().select_action(obs3, env3.action_masks(), info=info3)
            assert act1 in (0, 1, 2, 3) and act2 in (0, 1, 2, 3) and act3 in (0, 1, 2, 3)
        finally:
            env1.close()
            env2.close()
            env3.close()

    def test_global_numpy_random_state_isolation(self) -> None:
        """Global np.random operations neither affect nor are affected by ICUEnvironment."""
        np.random.seed(12345)
        expected_global_seq = np.random.random(5)

        np.random.seed(12345)
        env_ref = _make_smoke_env(reward_id="R1", B=10, rho=0.9)
        env_test = _make_smoke_env(reward_id="R1", B=10, rho=0.9)
        try:
            obs_ref, _ = env_ref.reset(seed=50)
            _ = np.random.random(100)
            np.random.seed(99999)
            obs_test, _ = env_test.reset(seed=50)
            assert np.array_equal(obs_ref, obs_test)

            np.random.seed(12345)
            for _ in range(10):
                env_test.step(3)
            actual_global_seq = np.random.random(5)
            assert np.array_equal(actual_global_seq, expected_global_seq)
        finally:
            env_ref.close()
            env_test.close()
