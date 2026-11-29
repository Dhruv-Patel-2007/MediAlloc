"""
Live Integration Tests: ICUEnvironment + M2 Baselines + WAIT-Hour Contract.

Verifies post-merge compatibility between Member 1's ICUEnvironment (commit 32e1e98)
and Member 2's five baseline policies:
  - RandomValidPolicy
  - FixedPriorityPolicy
  - FCFSPolicy
  - SeverityWeightedGreedyPolicy
  - ReservationPolicy

Note: Uses explicit E_S_rounded_override until Phase 3 calibration locks E_S_rounded
in configs/environment.yaml.
"""

from __future__ import annotations

import numpy as np
import pytest

from medialloc import ICUEnvironment
from medialloc.baselines import (
    FCFSPolicy,
    FixedPriorityPolicy,
    RandomValidPolicy,
    ReservationPolicy,
    SeverityWeightedGreedyPolicy,
)

SMOKE_E_S_ROUNDED = 40.8
VAL_MANIFEST = "data/scenario_manifests/validation_manifest.json"
HIGH_LOAD_VAL_SEED = 100015  # B=8, rho=1.2 in validation_manifest.json


def _assert_measured_patient_timestamps(env: ICUEnvironment, info: dict) -> None:
    """Verify waiting_age + arrival_hour == simulated_hour for all measured arrivals."""
    sim_hour = info["simulated_hour"]
    assert info["hour"] == sim_hour
    for _class_idx, head in info["queue_heads"].items():
        if head is not None and head["arrival_hour"] >= 0:
            assert head["waiting_age"] + head["arrival_hour"] == sim_hour
    for q_list in env.queues.values():
        for patient in q_list:
            if patient.arrival_hour >= 0:
                assert patient.waiting_time + patient.arrival_hour == sim_hour


class TestWaitHourContract:
    """Verify WAIT-hour info semantics and queue-head timestamp consistency."""

    def test_reset_and_consecutive_wait_transitions_measured_patients(self) -> None:
        env = ICUEnvironment(
            reward_id="R1",
            B=8,
            rho=1.2,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            obs, info = env.reset(seed=10)
            assert obs.shape == (13,) and obs.dtype == np.float32
            assert info["event"] == "reset"
            assert info["hour"] == 0
            assert info["simulated_hour"] == 0
            assert info["hour_closing"] == 0
            assert info["time_advanced"] is False
            _assert_measured_patient_timestamps(env, info)

            # Execute consecutive WAIT actions so existing measured patients age and new arrivals enter
            for expected_hour in range(1, 25):
                _obs, _rew, terminated, truncated, info = env.step(3)
                assert terminated is False
                assert truncated is False
                assert info["event"] == "wait"
                assert info["time_advanced"] is True
                assert info["hour"] == expected_hour
                assert info["simulated_hour"] == expected_hour
                assert info["hour_closing"] == expected_hour - 1
                _assert_measured_patient_timestamps(env, info)
        finally:
            env.close()

    def test_admission_substep_preserves_active_hour(self) -> None:
        env = ICUEnvironment(
            reward_id="R1",
            B=10,
            rho=1.2,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            _obs, info = env.reset(seed=11)
            while not any(env.action_masks()[:3]):
                _obs, _rew, _term, _trunc, info = env.step(3)

            active_hour = info["simulated_hour"]
            valid_admit = int(np.flatnonzero(env.action_masks()[:3])[0])
            _obs, reward, terminated, truncated, admit_info = env.step(valid_admit)

            assert reward == 0.0
            assert terminated is False
            assert truncated is False
            assert admit_info["event"] == "admission"
            assert admit_info["time_advanced"] is False
            assert admit_info["hour"] == active_hour
            assert admit_info["simulated_hour"] == active_hour
            assert admit_info["hour_closing"] == active_hour
            _assert_measured_patient_timestamps(env, admit_info)
        finally:
            env.close()

    def test_truncation_wait_reports_hour_336_and_closing_335(self) -> None:
        env = ICUEnvironment(
            reward_id="R1",
            manifest_path=VAL_MANIFEST,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            _obs, info = env.reset(seed=HIGH_LOAD_VAL_SEED)
            policy = FixedPriorityPolicy()
            done = False
            waits = 0
            while not done:
                mask = env.action_masks()
                action = policy.select_action(_obs, mask, info=info)
                _obs, _rew, terminated, truncated, info = env.step(action)
                if action == 3:
                    waits += 1
                done = terminated or truncated

            assert waits == 336
            assert truncated is True and terminated is False
            assert info["episode_complete"] is True
            assert info["measured_waits"] == 336
            assert info["hour"] == 336
            assert info["simulated_hour"] == 336
            assert info["hour_closing"] == 335
            _assert_measured_patient_timestamps(env, info)
        finally:
            env.close()

    def test_burn_in_carryover_queue_heads_satisfy_clock_invariant(self) -> None:
        env = ICUEnvironment(
            reward_id="R1",
            manifest_path=VAL_MANIFEST,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            _obs, info = env.reset(seed=HIGH_LOAD_VAL_SEED)
            for _class_idx, head in info["queue_heads"].items():
                if head is not None:
                    assert head["waiting_age"] + head["arrival_hour"] == info["simulated_hour"]
        finally:
            env.close()


class TestBaselinesWithLiveICUEnvironment:
    """Full-episode live integration tests for all five M2 baseline policies."""

    @pytest.mark.parametrize("policy_kind", [
        "random_valid",
        "fixed_priority",
        "fcfs_info",
        "fcfs_bound_env",
        "greedy_info",
        "greedy_bound_env",
        "reservation_r1_info",
        "reservation_r1_obs_only",
        "reservation_r2_info",
        "reservation_r2_known_B_obs_only",
    ])
    def test_full_episode_rollout_compatible(self, policy_kind: str) -> None:
        env = ICUEnvironment(
            reward_id="R1",
            manifest_path=VAL_MANIFEST,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            obs, info = env.reset(seed=HIGH_LOAD_VAL_SEED)

            if policy_kind == "random_valid":
                policy = RandomValidPolicy(seed=123)
                pass_info = True
            elif policy_kind == "fixed_priority":
                policy = FixedPriorityPolicy()
                pass_info = True
            elif policy_kind == "fcfs_info":
                policy = FCFSPolicy()
                pass_info = True
            elif policy_kind == "fcfs_bound_env":
                policy = FCFSPolicy(env=env)
                pass_info = False
            elif policy_kind == "greedy_info":
                policy = SeverityWeightedGreedyPolicy()
                pass_info = True
            elif policy_kind == "greedy_bound_env":
                policy = SeverityWeightedGreedyPolicy(env=env)
                pass_info = False
            elif policy_kind == "reservation_r1_info":
                policy = ReservationPolicy(B=None, reservation_threshold=1)
                pass_info = True
            elif policy_kind == "reservation_r1_obs_only":
                policy = ReservationPolicy(B=None, reservation_threshold=1)
                pass_info = False
            elif policy_kind == "reservation_r2_info":
                policy = ReservationPolicy(B=None, reservation_threshold=2)
                pass_info = True
            else:
                policy = ReservationPolicy(B=env.B, reservation_threshold=2)
                pass_info = False

            admits = 0
            waits = 0
            done = False
            while not done:
                mask = env.action_masks()
                assert mask.shape == (4,) and mask.dtype == np.bool_
                assert bool(mask[3]) is True

                if pass_info:
                    action = policy.select_action(obs, mask, info=info)
                else:
                    action = policy.select_action(obs, mask)

                assert action in (0, 1, 2, 3)
                assert bool(mask[action]) is True

                obs, reward, terminated, truncated, info = env.step(action)
                if action == 3:
                    waits += 1
                else:
                    admits += 1
                    assert reward == 0.0

                _assert_measured_patient_timestamps(env, info)
                done = terminated or truncated

            assert waits == 336
            assert admits > 0
            assert info["hour"] == 336
            assert info["simulated_hour"] == 336
        finally:
            env.close()

    def test_fcfs_with_burn_in_carryover_when_bed_available(self) -> None:
        env = ICUEnvironment(
            reward_id="R1",
            manifest_path=VAL_MANIFEST,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            obs, info = env.reset(seed=100005)
            fcfs = FCFSPolicy()
            done = False
            while not done:
                mask = env.action_masks()
                action = fcfs.select_action(obs, mask, info=info)
                obs, _rew, terminated, truncated, info = env.step(action)
                done = terminated or truncated
        finally:
            env.close()

    def test_greedy_uses_raw_wait_hours_even_when_obs_saturates(self) -> None:
        env = ICUEnvironment(
            reward_id="R1",
            B=8,
            rho=1.3,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            obs, info = env.reset(seed=25)
            greedy = SeverityWeightedGreedyPolicy()

            for _ in range(10):
                obs, _r, _term, _trunc, info = env.step(3)

            raw_waits = info["raw_max_wait_hours"]
            assert isinstance(raw_waits, dict)
            assert set(raw_waits.keys()) == {0, 1, 2}

            mask = env.action_masks()
            action = greedy.select_action(obs, mask, info=info)
            assert action in (0, 1, 2, 3)
            assert bool(mask[action]) is True
        finally:
            env.close()

    def test_reservation_reserves_last_bed_in_live_env(self) -> None:
        env = ICUEnvironment(
            reward_id="R1",
            B=8,
            rho=1.2,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            policy = ReservationPolicy(B=None, reservation_threshold=1)
            obs, info = env.reset(seed=HIGH_LOAD_VAL_SEED - 100_000)

            found_reserved_state = False
            for _ in range(336):
                mask = env.action_masks()
                if not mask[0] and (mask[1] or mask[2]) and env.free_beds == 1:
                    act_via_info = policy.select_action(obs, mask, info=info)
                    act_via_obs = policy.select_action(obs, mask)
                    assert act_via_info == 3
                    assert act_via_obs == 3
                    found_reserved_state = True
                    break
                step_act = FixedPriorityPolicy().select_action(obs, mask)
                obs, _r, term, trunc, info = env.step(step_act)
                if term or trunc:
                    break

            assert found_reserved_state, "Expected to encounter free_beds==1 with non-Critical waiting."
        finally:
            env.close()

    def test_severity_greedy_readme_import_path_works_live(self) -> None:
        """Verify README §2.1 & §3 path `medialloc.baselines.severity_greedy` matches compatibility paths."""
        from medialloc.baselines.severity_greedy import (
            SeverityWeightedGreedyPolicy as CanonicalPolicy,
            greedy_select_action as canonical_fn,
        )
        from medialloc.baselines.greedy import (
            SeverityWeightedGreedyPolicy as CompatPolicy,
            greedy_select_action as compat_fn,
        )

        assert CanonicalPolicy is SeverityWeightedGreedyPolicy
        assert CanonicalPolicy is CompatPolicy
        assert canonical_fn is compat_fn

        env = ICUEnvironment(
            reward_id="R1",
            B=10,
            rho=1.2,
            E_S_rounded_override=SMOKE_E_S_ROUNDED,
        )
        try:
            obs, info = env.reset(seed=26)
            mask = env.action_masks()
            act_canon = CanonicalPolicy().select_action(obs, mask, info=info)
            act_compat = CompatPolicy().select_action(obs, mask, info=info)
            assert act_canon == act_compat
            assert bool(mask[act_canon]) is True
        finally:
            env.close()
