"""
Unit and live integration tests for ICU action masks.
Specification: Master Blueprint v3.3.2 Sections 6.2, 13 (test_action_mask.py).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from medialloc import ICUEnvironment
from medialloc.action_masks import compute_action_mask
from medialloc.baselines import FixedPriorityPolicy
from medialloc.config_loader import load_environment_config
from medialloc.patients import Patient, PatientClass

TEST_SMOKE_E_S_ROUNDED = 40.8


class TestActionMaskUnit:
    """Unit tests for compute_action_mask() across all bed & queue combinations."""

    def test_zero_free_beds_blocks_all_admissions_even_when_queues_populated(self) -> None:
        mask = compute_action_mask(
            free_beds=0,
            queue_counts={"critical": 5, "urgent": 4, "standard": 10},
        )
        assert mask.shape == (4,)
        assert mask.dtype == np.bool_
        assert mask.tolist() == [False, False, False, True]

    @pytest.mark.parametrize("bad_beds", [-1, -10])
    def test_negative_free_beds_blocks_all_admissions(self, bad_beds: int) -> None:
        mask = compute_action_mask(
            free_beds=bad_beds,
            queue_counts={"critical": 1, "urgent": 1, "standard": 1},
        )
        assert mask.tolist() == [False, False, False, True]

    def test_empty_and_negative_queue_counts_treated_as_invalid_admission(self) -> None:
        assert compute_action_mask(free_beds=3, queue_counts={}).tolist() == [False, False, False, True]
        mask_neg = compute_action_mask(
            free_beds=3,
            queue_counts={"critical": -1, "urgent": 0, "standard": 2},
        )
        assert mask_neg.tolist() == [False, False, True, True]

    @pytest.mark.parametrize("has_c", [False, True])
    @pytest.mark.parametrize("has_u", [False, True])
    @pytest.mark.parametrize("has_s", [False, True])
    def test_positive_free_beds_tracks_every_queue_subset(
        self, has_c: bool, has_u: bool, has_s: bool
    ) -> None:
        counts = {
            "critical": 2 if has_c else 0,
            "urgent": 3 if has_u else 0,
            "standard": 1 if has_s else 0,
        }
        mask = compute_action_mask(free_beds=1, queue_counts=counts)
        assert mask.shape == (4,)
        assert mask.dtype == np.bool_
        assert mask.tolist() == [has_c, has_u, has_s, True]


class TestActionMaskLiveEnvironment:
    """Verify ICUEnvironment.action_masks() stays synchronized with state transitions."""

    def test_mask_disables_on_bed_saturation_and_recovers_after_discharge(self) -> None:
        cfg = replace(
            load_environment_config(),
            burn_in_hours=0,
            p0_k={"critical": 0.0 + 1e-12, "urgent": 0.0 + 1e-12, "standard": 0.0 + 1e-12},
        )
        env = ICUEnvironment(
            env_config=cfg,
            reward_id="R1",
            B=8,
            rho=0.9,
            E_S_rounded_override=TEST_SMOKE_E_S_ROUNDED,
        )
        try:
            _obs, reset_info = env.reset(seed=9)
            assert isinstance(reset_info["action_mask"], np.ndarray)
            env.arrival_gen.lam = 0.0

            env.admitted_patients = [
                Patient(i + 1, PatientClass.STANDARD, -1, 0, 1, 0, True, False, False, False, True)
                for i in range(7)
            ]
            env.free_beds = 1
            env.queues = {
                "critical": [Patient(801, PatientClass.CRITICAL, 0, 0, 10, 0, False, False, False, False, False)],
                "urgent": [Patient(802, PatientClass.URGENT, 0, 0, 10, 0, False, False, False, False, False)],
                "standard": [Patient(803, PatientClass.STANDARD, 0, 0, 10, 0, False, False, False, False, False)],
            }

            m_before = env.action_masks()
            assert m_before.tolist() == [True, True, True, True]

            # Admit Critical -> consumes final free bed -> all admission bits become False
            _obs1, _r1, _t1, _tr1, info1 = env.step(0)
            m_after_admit = env.action_masks()
            assert env.free_beds == 0
            assert m_after_admit.tolist() == [False, False, False, True]
            assert np.array_equal(info1["action_mask"], m_after_admit)

            # WAIT ticks treatment -> Step 3e discharges all 7 stay=1 patients -> beds recover
            _obs2, _r2, _t2, _tr2, info2 = env.step(3)
            assert info2["discharged_count"] == 7
            assert env.free_beds == 7
            m_after_wait = env.action_masks()
            assert np.array_equal(info2["action_mask"], m_after_wait)
            assert m_after_wait.tolist() == [False, True, True, True]
        finally:
            env.close()

    def test_natural_rollout_mask_consistency_across_saturation_and_recovery(self) -> None:
        """
        Without mutating internal queues/beds manually, verify action_masks() matches
        env.free_beds / env.queues across natural saturation (free_beds==0 with non-empty queue)
        and post-discharge unmasking.
        """
        env = ICUEnvironment(
            reward_id="R1",
            B=8,
            rho=1.3,
            E_S_rounded_override=TEST_SMOKE_E_S_ROUNDED,
        )
        try:
            env.reset(seed=18)
            policy = FixedPriorityPolicy()
            saw_saturated_wait_only = False
            saw_recovered_admission = False

            for _ in range(1500):
                mask = env.action_masks()
                expected = [
                    env.free_beds > 0 and len(env.queues["critical"]) > 0,
                    env.free_beds > 0 and len(env.queues["urgent"]) > 0,
                    env.free_beds > 0 and len(env.queues["standard"]) > 0,
                    True,
                ]
                assert mask.tolist() == expected

                has_waiting = any(len(q) > 0 for q in env.queues.values())
                if env.free_beds == 0 and has_waiting:
                    saw_saturated_wait_only = True
                    assert mask.tolist() == [False, False, False, True]
                elif saw_saturated_wait_only and env.free_beds > 0 and any(mask[:3]):
                    saw_recovered_admission = True

                act = policy.select_action(np.zeros(13, dtype=np.float32), mask)
                _obs, _r, term, trunc, info = env.step(act)
                assert np.array_equal(info["action_mask"], env.action_masks())
                if term or trunc:
                    break

            assert saw_saturated_wait_only is True
            assert saw_recovered_admission is True
        finally:
            env.close()
