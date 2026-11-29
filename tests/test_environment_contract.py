"""
Unit & contract tests for ICUEnvironment API, observation space, admissions,
truncation, seed guards, option precedence, invalid actions, and anti-leakage guarantees.

Specification: Master Blueprint v3.3.2 Sections 4, 6.1, 6.2, 6.3, 9.2, 13.
Uses explicit test-only E_S_rounded_override until Phase 3 calibration locks E_S_rounded.
"""

from __future__ import annotations

import math

from gymnasium.utils import env_checker
import numpy as np
import pytest

from medialloc import ICUEnv, ICUEnvironment, MediAllocEnv, create_env, make_env
from medialloc.config_loader import ConfigError, load_environment_config
from medialloc.observations import build_observation
from medialloc.patients import Patient, PatientClass

TEST_SMOKE_E_S_ROUNDED = 40.8
VAL_MANIFEST = "data/scenario_manifests/validation_manifest.json"
TEST_MANIFEST = "data/scenario_manifests/test_manifest.json"


def _make_smoke_env(**kwargs) -> ICUEnvironment:
    """Construct ICUEnvironment with test-only E_S_rounded_override."""
    return ICUEnvironment(E_S_rounded_override=TEST_SMOKE_E_S_ROUNDED, **kwargs)


class TestEnvironmentContract:
    """Contract tests matching README §6 & §13 (test_environment_contract.py)."""

    def test_factory_and_class_aliases(self) -> None:
        assert ICUEnv is ICUEnvironment
        assert MediAllocEnv is ICUEnvironment
        assert create_env is make_env
        env = make_env(reward_id="R1", B=10, rho=0.9, E_S_rounded_override=TEST_SMOKE_E_S_ROUNDED)
        try:
            assert isinstance(env, ICUEnvironment)
        finally:
            env.close()

    def test_invalid_constructor_reward_id_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="reward_id"):
            _make_smoke_env(reward_id="R9")

    def test_observation_space_shape_dtype_finite_and_readme_features(self) -> None:
        """Verify (13,) float32 finite observation and exact README §6.1 formulas obs[0..12]."""
        env = _make_smoke_env(reward_id="R1", B=8, rho=1.2)
        try:
            obs, info = env.reset(seed=21)
            assert env.observation_space.shape == (13,)
            assert env.observation_space.dtype == np.float32
            assert isinstance(obs, np.ndarray)
            assert obs.shape == (13,) and obs.dtype == np.float32
            assert np.all(np.isfinite(obs))
            assert env.observation_space.contains(obs)

            for _ in range(15):
                obs, _r, _t, _tr, info = env.step(3)
                assert obs.shape == (13,) and obs.dtype == np.float32
                assert np.all(np.isfinite(obs))
                assert env.observation_space.contains(obs)

            # Verify against explicit README §6.1 constants (q_norm=10.0, T_SLA={2,6,12}, mu={72,48,24})
            b = float(env.B)
            q_c, q_u, q_s = env.queues["critical"], env.queues["urgent"], env.queues["standard"]

            assert obs[0] == pytest.approx(env.free_beds / b, abs=1e-6)
            assert obs[1] == pytest.approx(len(env.admitted_patients) / b, abs=1e-6)
            assert obs[0] + obs[1] == pytest.approx(1.0, abs=1e-6)
            assert obs[2] == pytest.approx(min(1.0, len(q_c) / 10.0), abs=1e-6)
            assert obs[3] == pytest.approx(min(1.0, len(q_u) / 10.0), abs=1e-6)
            assert obs[4] == pytest.approx(min(1.0, len(q_s) / 10.0), abs=1e-6)

            for idx_max, idx_mean, q_list, t_sla in [
                (5, 8, q_c, 2.0),
                (6, 9, q_u, 6.0),
                (7, 10, q_s, 12.0),
            ]:
                if q_list:
                    waits = [p.waiting_time for p in q_list]
                    exp_max = min(3.0, max(waits) / t_sla)
                    exp_mean = min(3.0, (sum(waits) / len(waits)) / t_sla)
                else:
                    exp_max = 0.0
                    exp_mean = 0.0
                assert obs[idx_max] == pytest.approx(exp_max, abs=1e-6)
                assert obs[idx_mean] == pytest.approx(exp_mean, abs=1e-6)

            mu_map = {PatientClass.CRITICAL: 72.0, PatientClass.URGENT: 48.0, PatientClass.STANDARD: 24.0}
            if env.admitted_patients:
                exp_prog = sum(
                    min(1.0, p.elapsed_treatment / mu_map[p.patient_class])
                    for p in env.admitted_patients
                ) / len(env.admitted_patients)
            else:
                exp_prog = 0.0
            assert obs[11] == pytest.approx(exp_prog, abs=1e-6)
            assert obs[12] == pytest.approx(min(1.0, sum(env.arrivals_ring) / b), abs=1e-6)
            assert info["arrivals_last_24h"] == sum(env.arrivals_ring)
        finally:
            env.close()

    def test_observation_empty_and_saturated_clamp_boundaries(self) -> None:
        """Verify empty ICU zeros and README §6.1 upper saturation caps (1.0 / 3.0)."""
        cfg = load_environment_config()

        # 1. Empty state via build_observation unit call
        empty_obs = build_observation(
            free_beds=10,
            B=10,
            admitted_patients=[],
            queues={"critical": [], "urgent": [], "standard": []},
            arrivals_last_24h=0,
            env_config=cfg,
        )
        assert empty_obs.shape == (13,) and empty_obs.dtype == np.float32
        assert empty_obs[0] == pytest.approx(1.0, abs=1e-6)
        assert np.allclose(empty_obs[1:], 0.0, atol=1e-6)

        # 2. Saturated state via live ICUEnvironment.step(0) (admit 1 from overfull queues)
        env = _make_smoke_env(reward_id="R1", B=8, rho=1.2)
        try:
            env.reset(seed=22)
            env.free_beds = 1
            env.admitted_patients = [
                Patient(i + 1, PatientClass.CRITICAL, -100, 0, 120, 90, True, False, False, False, True)
                for i in range(7)
            ]
            # Put 13 Critical (>10 after admitting 1 -> 12 left), 12 Urgent, 15 Standard; waits > 3*T_SLA
            env.queues = {
                "critical": [
                    Patient(100 + i, PatientClass.CRITICAL, -20, 9, 50, 0, False, False, True, False, True)
                    for i in range(13)
                ],
                "urgent": [
                    Patient(200 + i, PatientClass.URGENT, -30, 21, 40, 0, False, False, True, False, True)
                    for i in range(12)
                ],
                "standard": [
                    Patient(300 + i, PatientClass.STANDARD, -50, 40, 20, 0, False, False, True, False, True)
                    for i in range(15)
                ],
            }
            env.arrivals_ring.clear()
            env.arrivals_ring.append(25)  # 25 / 8 > 1.0

            obs_sat, _r, _t, _tr, _info = env.step(0)
            assert obs_sat[0] == pytest.approx(0.0, abs=1e-6)
            assert obs_sat[1] == pytest.approx(1.0, abs=1e-6)
            assert obs_sat[2] == pytest.approx(1.0, abs=1e-6)  # 12/10 clamped to 1.0
            assert obs_sat[3] == pytest.approx(1.0, abs=1e-6)  # 12/10 clamped to 1.0
            assert obs_sat[4] == pytest.approx(1.0, abs=1e-6)  # 15/10 clamped to 1.0
            assert np.allclose(obs_sat[5:11], 3.0, atol=1e-6)  # max & mean wait ratios clamped to 3.0
            assert obs_sat[11] == pytest.approx(7.0 / 8.0, abs=1e-6)  # 7 patients clamped to 1.0 + newly admitted e=0
            assert obs_sat[12] == pytest.approx(1.0, abs=1e-6)  # 25/8 clamped to 1.0
        finally:
            env.close()

    def test_observation_elapsed_bed_progress_cap_and_exact_zero_beds(self) -> None:
        """
        Verify obs[11] clamps individual patient progress min(1.0, e_i / mu_k) BEFORE averaging
        (reaching 1.0 when all beds exceed mu_k), and obs[12] clamps arrivals_last_24h / B to 1.0.
        """
        cfg = load_environment_config()
        admitted_mixed = [
            Patient(1, PatientClass.CRITICAL, 0, 0, 150, 144, True, False, False, False, False),  # 144/72 -> clamp 1.0
            Patient(2, PatientClass.STANDARD, 0, 0, 50, 12, True, False, False, False, False),    # 12/24 = 0.5
        ]
        obs_mixed = build_observation(
            free_beds=6,
            B=8,
            admitted_patients=admitted_mixed,
            queues={"critical": [], "urgent": [], "standard": []},
            arrivals_last_24h=20,
            env_config=cfg,
        )
        assert obs_mixed[11] == pytest.approx(0.75, abs=1e-6)  # (1.0 + 0.5) / 2
        assert obs_mixed[12] == pytest.approx(1.0, abs=1e-6)

        admitted_all_sat = [
            Patient(3, PatientClass.URGENT, 0, 0, 150, 96, True, False, False, False, False),  # 96/48 -> clamp 1.0
            Patient(4, PatientClass.STANDARD, 0, 0, 100, 48, True, False, False, False, False),  # 48/24 -> clamp 1.0
        ]
        obs_sat = build_observation(
            free_beds=6,
            B=8,
            admitted_patients=admitted_all_sat,
            queues={"critical": [], "urgent": [], "standard": []},
            arrivals_last_24h=20,
            env_config=cfg,
        )
        assert obs_sat[11] == pytest.approx(1.0, abs=1e-6)

    def test_zero_time_admission_substeps_and_multi_admit_same_hour(self) -> None:
        """Admissions return reward 0.0, keep clock fixed, and allow multiple per hour."""
        env = _make_smoke_env(reward_id="R1", B=8, rho=1.0)
        try:
            env.reset(seed=33)
            env.admitted_patients = env.admitted_patients[: max(0, env.B - 2)]
            env.free_beds = env.B - len(env.admitted_patients)
            assert env.free_beds >= 2

            p1 = Patient(1001, PatientClass.CRITICAL, 0, 1, 20, 0, False, False, False, False, False)
            p2 = Patient(1002, PatientClass.STANDARD, 0, 2, 10, 0, False, False, False, False, False)
            env.queues["critical"].append(p1)
            env.queues["standard"].append(p2)

            hour_before = env.current_hour
            beds_before = env.free_beds

            _obs1, rew1, term1, trunc1, info1 = env.step(0)
            assert rew1 == 0.0
            assert term1 is False and trunc1 is False
            assert info1["event"] == "admission"
            assert info1["time_advanced"] is False
            assert info1["hour"] == hour_before
            assert env.free_beds == beds_before - 1

            _obs2, rew2, term2, trunc2, info2 = env.step(2)
            assert rew2 == 0.0
            assert term2 is False and trunc2 is False
            assert info2["event"] == "admission"
            assert info2["time_advanced"] is False
            assert info2["hour"] == hour_before
            assert env.free_beds == beds_before - 2
        finally:
            env.close()

    def test_invalid_masked_admission_action_raises_value_error(self) -> None:
        env = _make_smoke_env(reward_id="R1", B=8, rho=0.9)
        try:
            env.reset(seed=14)
            mask = env.action_masks()
            invalid_actions = [int(a) for a in (0, 1, 2) if not mask[a]]
            if not invalid_actions:
                while all(env.action_masks()[:3]):
                    env.step(0)
                mask = env.action_masks()
                invalid_actions = [int(a) for a in (0, 1, 2) if not mask[a]]

            assert invalid_actions, "Expected at least one invalid admission action."
            with pytest.raises(ValueError, match="invalid"):
                env.step(invalid_actions[0])
        finally:
            env.close()

    def test_invalid_out_of_range_action_negative_one_raises_value_error(self) -> None:
        """
        README §6.2 & §13 contract: invalid actions outside {0, 1, 2, 3} must raise ValueError.
        Exposes M1 defect if mask[-1] wraps to WAIT (mask[3]==True) without raising.
        """
        env = _make_smoke_env(reward_id="R1", B=8, rho=0.9)
        try:
            env.reset(seed=14)
            with pytest.raises(ValueError):
                env.step(-1)
        finally:
            env.close()

    def test_invalid_out_of_range_action_four_raises_value_error(self) -> None:
        """
        README §6.2 & §13 contract: invalid action 4 must raise ValueError (not raw IndexError).
        """
        env = _make_smoke_env(reward_id="R1", B=8, rho=0.9)
        try:
            env.reset(seed=14)
            with pytest.raises(ValueError):
                env.step(4)
        finally:
            env.close()

    def test_wait_only_states_require_explicit_step_and_truncate_at_336(self) -> None:
        """WAIT-only states do not auto-advance; horizon truncates cleanly at hour 336."""
        env = _make_smoke_env(reward_id="R1", B=8, rho=1.2)
        try:
            env.reset(seed=15)
            waits = 0
            saw_wait_only = False
            truncated = False
            terminated = False
            info = {}

            while not (terminated or truncated):
                mask = env.action_masks()
                if not any(mask[:3]):
                    saw_wait_only = True
                    assert env.measured_waits == waits
                    assert env.current_hour == waits
                act = int(np.flatnonzero(mask)[0])
                _obs, _rew, terminated, truncated, info = env.step(act)
                if act == 3:
                    waits += 1

            assert saw_wait_only is True
            assert waits == 336
            assert terminated is False
            assert truncated is True
            assert info["episode_complete"] is True
            assert info["measured_waits"] == 336
            assert info["hour"] == 336
            assert info["hour_closing"] == 335
        finally:
            env.close()

    def test_seed_tier_guard_and_reset_options_precedence(self) -> None:
        """Enforce 3-tier seed guards and strict manifest/pinned/options precedence."""
        train_env = _make_smoke_env(reward_id="R1")
        try:
            with pytest.raises(ValueError, match=r"Seed must be a valid integer, got boolean \(bool\)\."):
                train_env.reset(seed=True)  # type: ignore[arg-type]
            for eval_seed in (100_000, 100_001, 200_001, 299_999):
                with pytest.raises(ValueError, match="outside the training seed range"):
                    train_env.reset(seed=eval_seed)

            _obs, info = train_env.reset(seed=42, options={"bed_capacity": 12, "rho": 0.75, "reward_id": "R3"})
            assert info["bed_capacity"] == 12
            assert info["workload_rho"] == pytest.approx(0.75)
            assert info["reward_id"] == "R3"

            with pytest.raises(ValueError, match="reward_id"):
                train_env.reset(seed=42, options={"reward_id": "BAD"})
            with pytest.raises(ValueError, match="bed capacity"):
                train_env.reset(seed=42, options={"bed_capacity": 99})
            with pytest.raises(ValueError, match="positive"):
                train_env.reset(seed=42, options={"rho": 0.0})

            caps = set()
            for ep_seed in range(1, 25):
                _obs, ep_info = train_env.reset(seed=ep_seed)
                caps.add(ep_info["bed_capacity"])
                assert ep_info["bed_capacity"] in {8, 10, 12}
                assert 0.5 <= ep_info["workload_rho"] <= 1.3
            assert caps.issubset({8, 10, 12})
        finally:
            train_env.close()

        pinned_env = _make_smoke_env(reward_id="R1", B=10, rho=0.9)
        try:
            with pytest.raises(ValueError, match="conflicts with constructor-pinned"):
                pinned_env.reset(seed=7, options={"bed_capacity": 8})
            with pytest.raises(ValueError, match="conflicts with constructor-pinned"):
                pinned_env.reset(seed=7, options={"rho": 1.1})
        finally:
            pinned_env.close()

        for manifest_file, m_seed, exp_b, exp_rho in [
            (VAL_MANIFEST, 100001, 8, 0.6),
            (TEST_MANIFEST, 200001, 8, 0.6),
        ]:
            m_env = _make_smoke_env(reward_id="R1", manifest_path=manifest_file)
            try:
                with pytest.raises(ValueError, match="outside the evaluation seed ranges"):
                    m_env.reset(seed=42)
                with pytest.raises(ValueError, match="outside the evaluation seed ranges"):
                    m_env.reset(seed=999_999)
                _obs, m_info = m_env.reset(seed=m_seed)
                assert m_info["bed_capacity"] == exp_b
                assert m_info["workload_rho"] == pytest.approx(exp_rho)
                with pytest.raises(ValueError, match="conflicts with manifest"):
                    m_env.reset(seed=m_seed, options={"bed_capacity": 10})
                with pytest.raises(ValueError, match="conflicts with manifest"):
                    m_env.reset(seed=m_seed, options={"rho": 0.9})
                with pytest.raises(ConfigError, match="not found in manifest"):
                    m_env.reset(seed=m_seed + 1000)
            finally:
                m_env.close()

        bad_manifest_env = _make_smoke_env(reward_id="R1", manifest_path="data/scenario_manifests/does_not_exist.json")
        try:
            with pytest.raises(ConfigError, match="not found"):
                bad_manifest_env.reset(seed=100001)
        finally:
            bad_manifest_env.close()

    def test_anti_leakage_public_step_invariant_to_stays_and_rho(self) -> None:
        """
        Public reset()/step() observations never leak future stay_hours, remaining stay,
        or underlying workload_rho / lambda across identical queue & bed occupancy states.
        """
        env_low_rho = _make_smoke_env(reward_id="R1", B=10, rho=0.5)
        env_high_rho = _make_smoke_env(reward_id="R1", B=10, rho=1.3)
        try:
            env_low_rho.reset(seed=55)
            env_high_rho.reset(seed=55)

            # Force identical queues, beds, and arrivals_ring with vastly different stay_hours & rhos
            shared_arrivals_count = 4
            for e, stay_offset in ((env_low_rho, 0), (env_high_rho, 500)):
                e.admitted_patients = [
                    Patient(1, PatientClass.CRITICAL, 0, 0, 60 + stay_offset, 10, True, False, False, False, False)
                ]
                e.free_beds = 9
                e.queues = {
                    "critical": [
                        Patient(2, PatientClass.CRITICAL, 0, 1, 20 + stay_offset, 0, False, False, False, False, False),
                        Patient(3, PatientClass.CRITICAL, 0, 0, 80 + stay_offset, 0, False, False, False, False, False),
                    ],
                    "urgent": [],
                    "standard": [],
                }
                e.arrivals_ring.clear()
                e.arrivals_ring.append(shared_arrivals_count)

            # Execute public zero-time admission step(0): consumes patient id=2 without changing lam/clock
            obs_a, r_a, t_a, tr_a, info_a = env_low_rho.step(0)
            obs_b, r_b, t_b, tr_b, info_b = env_high_rho.step(0)

            assert r_a == r_b == 0.0 and t_a is t_b is False and tr_a is tr_b is False
            assert np.array_equal(obs_a, obs_b)
            assert info_a["workload_rho"] == pytest.approx(0.5)
            assert info_b["workload_rho"] == pytest.approx(1.3)

            for head in info_a["queue_heads"].values():
                if head is not None:
                    assert set(head.keys()) == {"patient_id", "waiting_age", "arrival_hour", "patient_class"}
                    assert "stay_hours" not in head
        finally:
            env_low_rho.close()
            env_high_rho.close()

    def test_gymnasium_env_checker_subchecks_pass_on_live_env(self) -> None:
        """
        Verify individual Gymnasium env_checker invariants against live ICUEnvironment.
        Note: Full top-level check_env() in gymnasium==1.4.0 samples action_space BEFORE
        reset(seed=123) inside check_step_determinism(), conflicting with state-dependent
        invalid-action ValueErrors when queues differ across resets.
        """
        env = _make_smoke_env(reward_id="R1", B=10, rho=0.9)
        try:
            env_checker.check_action_space(env.action_space)
            env_checker.check_observation_space(env.observation_space)
            env_checker.check_reset_return_type(env)
            env_checker.check_reset_seed_determinism(env)
            env_checker.check_reset_options(env)
            env_checker.env_reset_passive_checker(env)
            env.reset(seed=42)
            env_checker.env_step_passive_checker(env, 3)
            env.reset(seed=123)
            env_checker.check_step_determinism(env, seed=123)
            env_checker.check_returned_data_not_reused(env, seed=123)
        finally:
            env.close()

    def test_null_e_s_rounded_raises_config_error_without_override(self) -> None:
        """Without calibrated E_S_rounded or explicit override, reset() raises ConfigError."""
        base_cfg = load_environment_config()
        if base_cfg.E_S_rounded is None:
            env = ICUEnvironment(reward_id="R1", B=10, rho=0.9)
            try:
                with pytest.raises(ConfigError, match="E_S_rounded is null"):
                    env.reset(seed=1)
            finally:
                env.close()
        else:
            assert math.isfinite(base_cfg.E_S_rounded) and base_cfg.E_S_rounded > 0
