"""
Tests verifying the exact v3.3.2 6-step WAIT event order (Steps 3a-3f) and
live R1/R2/R3 reward and hazard/SLA integration across ICUEnvironment, rewards.py, and hazards.py.

Specification: Master Blueprint v3.3.2 Sections 6.3, 7.1, 13 (test_event_order.py).
Uses in-memory test EnvironmentConfig instances + E_S_rounded_override without
altering configs/environment.yaml or production behavior.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from medialloc import ICUEnvironment
from medialloc.config_loader import load_environment_config, load_rewards_config
from medialloc.patients import Patient, PatientClass
from medialloc.rewards import compute_reward

TEST_SMOKE_E_S_ROUNDED = 40.8


def _make_test_env(
    *,
    p0_all: float | None = None,
    t_haz_all: float | None = None,
    reward_id: str = "R1",
    B: int = 8,
    rho: float = 1.2,
    burn_in_hours: int = 0,
    measured_hours: int = 336,
) -> ICUEnvironment:
    """Create live ICUEnvironment with optional deterministic test-only hazard config."""
    cfg = load_environment_config()
    if p0_all is not None:
        cfg = replace(
            cfg,
            burn_in_hours=burn_in_hours,
            measured_hours=measured_hours,
            p0_k={"critical": p0_all, "urgent": p0_all, "standard": p0_all},
        )
    else:
        cfg = replace(cfg, burn_in_hours=burn_in_hours, measured_hours=measured_hours)

    if t_haz_all is not None:
        cfg = replace(
            cfg,
            T_haz_k={"critical": t_haz_all, "urgent": t_haz_all, "standard": t_haz_all},
        )

    return ICUEnvironment(
        env_config=cfg,
        reward_id=reward_id,
        B=B,
        rho=rho,
        E_S_rounded_override=TEST_SMOKE_E_S_ROUNDED,
    )


class TestEventOrderSequence:
    """Verify v3.3.2 six-substep WAIT order (3a -> 3b -> 3c -> 3d -> 3e -> 3f)."""

    def test_newly_arrived_patients_observed_before_deterioration(self) -> None:
        """
        Even with p0=1.0 (100% deterioration probability in Step 3a), newly arriving
        patients generated at reset() (hour 0) or WAIT Step 3e (start of hour t+1)
        must be returned alive at w=0 before facing Step 3a.
        """
        env = _make_test_env(p0_all=1.0, reward_id="R1", B=8, rho=1.5, burn_in_hours=24)
        try:
            obs, info = env.reset(seed=77)
            assert info["simulated_hour"] == 0
            assert obs.shape == (13,)

            all_hour0 = [p for q in env.queues.values() for p in q]
            for p in all_hour0:
                assert p.arrival_hour == 0
                assert p.waiting_time == 0
                assert p.has_deteriorated is False

            found_new_arrivals = False
            for _ in range(40):
                _obs, _rew, _t, _tr, step_info = env.step(3)
                if step_info["arrivals_this_step"] > 0:
                    found_new_arrivals = True
                    h = step_info["simulated_hour"]
                    waiting = [p for q in env.queues.values() for p in q]
                    assert len(waiting) == step_info["arrivals_this_step"]
                    for p in waiting:
                        assert p.arrival_hour == h
                        assert p.waiting_time == 0
                        assert p.has_deteriorated is False
                    break

            assert found_new_arrivals, "Expected at least one Step 3e arrival wave."
        finally:
            env.close()

    def test_step_3a_evaluates_pre_increment_w_distinct_from_w_plus_1(self) -> None:
        """
        Distinguish p_k(w) from p_k(w + 1) deterministically:
          With p0=0.6 and T_haz=1.0:
            - At w=0 (pre-increment): p_k(0) = 0.6
            - At w=1 (post-increment): p_k(1) = min(1.0, 1.2) = 1.0
          With np.random.default_rng(0), first random() draw is ~0.63696 >= 0.6 (< 1.0).
          Therefore Step 3a using w=0 must keep the patient alive and advance w -> 1 in Step 3b;
          using w+1 would wrongly trigger deterioration on WAIT 1.
          On WAIT 2 (starting at w=1), p_k(1)=1.0 guarantees deterioration in Step 3a.
        """
        rng_probe = np.random.default_rng(0).random()
        assert 0.6 < rng_probe < 1.0

        env = _make_test_env(
            p0_all=0.6, t_haz_all=1.0, reward_id="R1", B=8, rho=1.0, burn_in_hours=0
        )
        try:
            env.reset(seed=10)
            env.arrival_gen.lam = 0.0
            env.queues = {"critical": [], "urgent": [], "standard": []}
            env.admitted_patients = []
            env.free_beds = env.B

            p_wait = Patient(9002, PatientClass.CRITICAL, 0, 0, 10, 0, False, False, False, False, False)
            env.queues["critical"].append(p_wait)
            env.hazard_rng = np.random.default_rng(0)

            # WAIT 1: p_k(0) = 0.6 vs draw ~0.63696 -> must survive Step 3a and reach w=1 in Step 3b
            _obs1, rew1, _t1, _tr1, info1 = env.step(3)
            assert p_wait.has_deteriorated is False
            assert p_wait.waiting_time == 1
            assert info1["adverse_counts"]["critical"] == 0
            assert info1["queue_counts"][0] == 1
            assert rew1 == pytest.approx(-0.03, abs=1e-9)  # 1 Critical waiting (omega=3)

            # WAIT 2: now w=1 -> p_k(1) = 1.0 -> must deteriorate in Step 3a before Step 3b
            _obs2, rew2, _t2, _tr2, info2 = env.step(3)
            assert p_wait.has_deteriorated is True
            assert p_wait.waiting_time == 1  # Not incremented because Step 3a removed patient
            assert info2["adverse_counts"]["critical"] == 1
            assert info2["queue_counts"][0] == 0
            assert rew2 == pytest.approx(-(250.0 * 3.0) / 100.0, abs=1e-9)
        finally:
            env.close()

    def test_admitted_patients_bypass_step_3a_and_tick_treatment_in_step_3b(self) -> None:
        """
        Verify admitted patients bypass Step 3a deterioration even under p0=1.0
        and advance elapsed_treatment from 0 to 1 in Step 3b, while waiting queue dies.
        """
        env = _make_test_env(p0_all=1.0, reward_id="R1", B=8, rho=1.0, burn_in_hours=0)
        try:
            env.reset(seed=10)
            env.arrival_gen.lam = 0.0
            env.queues = {"critical": [], "urgent": [], "standard": []}
            env.admitted_patients = []
            env.free_beds = env.B

            p_admit = Patient(9001, PatientClass.CRITICAL, 0, 0, 5, 0, False, False, False, False, False)
            p_wait = Patient(9002, PatientClass.URGENT, 0, 0, 10, 0, False, False, False, False, False)
            env.queues["critical"].append(p_admit)
            env.queues["urgent"].append(p_wait)

            env.step(0)
            assert p_admit.is_admitted is True
            assert p_admit.elapsed_treatment == 0

            _obs, reward, _term, _trunc, info = env.step(3)
            assert info["hour_closing"] == 0
            assert info["simulated_hour"] == 1
            assert p_admit.has_deteriorated is False
            assert p_admit.elapsed_treatment == 1
            assert p_wait.has_deteriorated is True

            breakdown = info["reward_breakdown"]
            assert breakdown["queue_cost"] == pytest.approx(0.0, abs=1e-9)
            assert breakdown["adverse_cost"] == pytest.approx(-(250.0 * 2.0) / 100.0, abs=1e-9)
            assert breakdown["sla_cost"] == pytest.approx(0.0, abs=1e-9)
            assert reward == pytest.approx(-5.0, abs=1e-9)
        finally:
            env.close()

    def test_step_3c_sla_breach_triggers_strictly_once_under_r3(self) -> None:
        """
        Verify Step 3b -> Step 3c once-per-patient SLA transition beta_k(t) under R3:
        Critical threshold T_SLA=2 triggers when w moves 2 -> 3, NOT at 0->1, 1->2, or 3->4.
        """
        env = _make_test_env(p0_all=1e-12, reward_id="R3", B=8, rho=0.5, burn_in_hours=0)
        try:
            env.reset(seed=12)
            env.arrival_gen.lam = 0.0
            env.queues = {"critical": [], "urgent": [], "standard": []}
            env.admitted_patients = []
            env.free_beds = env.B

            crit_p = Patient(9100, PatientClass.CRITICAL, 0, 0, 10, 0, False, False, False, False, False)
            env.queues["critical"].append(crit_p)

            expected_sla_breaches = [0, 0, 1, 0]  # w: 0->1, 1->2, 2->3 (breach!), 3->4
            for expected_beta in expected_sla_breaches:
                _obs, reward, _t, _tr, info = env.step(3)
                assert info["sla_breach_counts"]["critical"] == expected_beta
                expected_total = -0.03 - (0.01 * expected_beta)
                assert info["reward_breakdown"]["sla_cost"] == pytest.approx(-0.01 * expected_beta, abs=1e-9)
                assert reward == pytest.approx(expected_total, abs=1e-9)

            assert crit_p.sla_breached is True
            assert crit_p.waiting_time == 4
        finally:
            env.close()

    def test_step_3d_truncation_stops_before_step_3e_discharge_and_arrivals(self) -> None:
        """At measured wait == measured_hours, episode truncates in Step 3d before Step 3e."""
        env = _make_test_env(p0_all=1e-12, reward_id="R1", B=8, rho=1.0, burn_in_hours=0, measured_hours=2)
        try:
            env.reset(seed=20)
            env.queues = {"critical": [], "urgent": [], "standard": []}
            p_stay1 = Patient(9200, PatientClass.STANDARD, 0, 0, 1, 0, True, False, False, False, False)
            env.admitted_patients = [p_stay1]
            env.free_beds = env.B - 1

            _o1, _r1, t1, tr1, info1 = env.step(3)
            assert t1 is False and tr1 is False
            assert info1["discharged_count"] == 1
            assert env.free_beds == env.B

            p_stay1_final = Patient(9201, PatientClass.STANDARD, 1, 0, 1, 0, True, False, False, False, False)
            env.admitted_patients = [p_stay1_final]
            env.free_beds = env.B - 1

            _o2, _r2, t2, tr2, info2 = env.step(3)
            assert t2 is False and tr2 is True
            assert info2["measured_waits"] == 2
            assert info2["discharged_count"] == 0
            assert info2["arrivals_this_step"] == 0
            assert p_stay1_final.elapsed_treatment == 1
            assert env.free_beds == env.B - 1
        finally:
            env.close()

    def test_step_3e_discharges_precede_new_arrivals_before_decision_obs(self) -> None:
        """
        When the last occupied bed finishes treatment at Step 3e, it frees BEFORE Step 3f
        returns obs/mask so incoming arrivals at hour t+1 see free_beds > 0.
        """
        env = _make_test_env(p0_all=1e-12, reward_id="R1", B=1, rho=2.0, burn_in_hours=0)
        try:
            env.reset(seed=30)
            p_finishing = Patient(9300, PatientClass.STANDARD, 0, 0, 1, 0, True, False, False, False, False)
            env.admitted_patients = [p_finishing]
            env.queues = {"critical": [], "urgent": [], "standard": []}
            env.free_beds = 0

            env.arrival_gen.lam = 5.0
            obs, _rew, term, trunc, info = env.step(3)
            assert term is False and trunc is False
            assert info["discharged_count"] == 1
            assert info["free_beds"] == 1
            assert obs[0] == pytest.approx(1.0, abs=1e-6)
            assert obs[1] == pytest.approx(0.0, abs=1e-6)
            assert info["arrivals_this_step"] > 0
            mask = env.action_masks()
            assert any(mask[:3])
        finally:
            env.close()


class TestLiveRewardVariants:
    """Live verification of R1, R2, and R3 against medialloc.rewards and ICUEnvironment."""

    def test_compute_reward_direct_variants_and_invalid_id(self) -> None:
        rewards_cfg = load_rewards_config()
        weights = {"critical": 3, "urgent": 2, "standard": 1}
        q = {"critical": 1, "urgent": 2, "standard": 3}   # weighted_q = 3 + 4 + 3 = 10
        adv = {"critical": 0, "urgent": 1, "standard": 0}  # weighted_adv = 2
        sla = {"critical": 2, "urgent": 0, "standard": 1}  # sum beta = 3

        b_r1 = compute_reward("R1", q, adv, sla, weights, rewards_cfg)
        assert b_r1["queue_cost"] == pytest.approx(-0.10, abs=1e-9)
        assert b_r1["adverse_cost"] == pytest.approx(-5.00, abs=1e-9)
        assert b_r1["sla_cost"] == pytest.approx(0.0, abs=1e-9)
        assert b_r1["total"] == pytest.approx(-5.10, abs=1e-9)

        b_r2 = compute_reward("R2", q, adv, sla, weights, rewards_cfg)
        assert b_r2["queue_cost"] == pytest.approx(-0.01, abs=1e-9)  # 0.1x queue cost
        assert b_r2["adverse_cost"] == pytest.approx(-5.00, abs=1e-9)
        assert b_r2["sla_cost"] == pytest.approx(0.0, abs=1e-9)
        assert b_r2["total"] == pytest.approx(-5.01, abs=1e-9)

        b_r3 = compute_reward("R3", q, adv, sla, weights, rewards_cfg)
        assert b_r3["queue_cost"] == pytest.approx(-0.10, abs=1e-9)
        assert b_r3["adverse_cost"] == pytest.approx(-5.00, abs=1e-9)
        assert b_r3["sla_cost"] == pytest.approx(-0.03, abs=1e-9)
        assert b_r3["total"] == pytest.approx(-5.13, abs=1e-9)

        with pytest.raises(ValueError, match="Unknown reward_id"):
            compute_reward("R4", q, adv, sla, weights, rewards_cfg)

    @pytest.mark.parametrize(
        "reward_id,expected_q_cost,expected_sla_cost",
        [
            ("R1", -0.03, 0.0),
            ("R2", -0.003, 0.0),
            ("R3", -0.03, -0.01),
        ],
    )
    def test_live_env_r1_r2_r3_wait_rewards_on_sla_crossing(
        self, reward_id: str, expected_q_cost: float, expected_sla_cost: float
    ) -> None:
        """
        Run R1, R2, R3 on identical controlled ICUEnvironment state where 1 Critical patient
        crosses w=2 -> 3: R1 & R2 must report sla_cost == 0.0; R2 scales queue_cost by 0.1.
        """
        env = _make_test_env(p0_all=1e-12, reward_id=reward_id, B=8, rho=0.5, burn_in_hours=0)
        try:
            env.reset(seed=15)
            env.arrival_gen.lam = 0.0
            env.admitted_patients = []
            env.free_beds = env.B
            env.queues = {
                "critical": [Patient(9400, PatientClass.CRITICAL, 0, 2, 10, 0, False, False, False, False, False)],
                "urgent": [],
                "standard": [],
            }

            _obs, reward, _t, _tr, info = env.step(3)
            assert info["sla_breach_counts"]["critical"] == 1
            bd = info["reward_breakdown"]
            assert bd["queue_cost"] == pytest.approx(expected_q_cost, abs=1e-9)
            assert bd["adverse_cost"] == pytest.approx(0.0, abs=1e-9)
            assert bd["sla_cost"] == pytest.approx(expected_sla_cost, abs=1e-9)
            assert reward == pytest.approx(expected_q_cost + expected_sla_cost, abs=1e-9)
        finally:
            env.close()

    @pytest.mark.parametrize("reward_id", ["R1", "R2", "R3"])
    def test_live_env_empty_system_wait_reward_is_zero(self, reward_id: str) -> None:
        env = _make_test_env(p0_all=1e-12, reward_id=reward_id, B=8, rho=0.5, burn_in_hours=0)
        try:
            env.reset(seed=16)
            env.arrival_gen.lam = 0.0
            env.queues = {"critical": [], "urgent": [], "standard": []}
            env.admitted_patients = []
            env.free_beds = env.B
            _obs, reward, _t, _tr, info = env.step(3)
            assert reward == 0.0
            assert info["reward_breakdown"]["total"] == 0.0
        finally:
            env.close()
