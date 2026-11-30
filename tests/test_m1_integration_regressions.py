"""
Permanent M2-owned regression tests covering M1 integration guarantees (commit f0056a9):
  1. Calibration seed tier [300000, 399999], seed_role enforcement, and reserved seed 340001.
  2. Episode patient ledger, hourly occupancies, burn-in exclusion, and terminal cohort metrics.
  3. Strict integer action validation (rejecting booleans and floats without state mutation).
  4. Burn-in carryover timestamp and waiting-age invariants across the hour-0 boundary.
  5. Consecutive WAIT-hour progression (`current_hour`, `measured_waits`, and final-hour truncation).
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from medialloc import ICUEnvironment, make_env
from medialloc.baselines import FixedPriorityPolicy
from medialloc.config_loader import ConfigError, EnvironmentConfig, load_environment_config
from medialloc.environment import CALIBRATION_ESTIMATOR_SEED, VALID_SEED_ROLES

VAL_MANIFEST = "data/scenario_manifests/validation_manifest.json"
TEST_MANIFEST = "data/scenario_manifests/test_manifest.json"
HIGH_LOAD_VAL_SEED = 100029  # B=9, rho=1.2 in validation_manifest.json
ADMIT_AT_H0_VAL_SEED = 100041  # Validation scenario (B=10, rho=1.2) with burn-in carryover and free bed at hour 0 under zero hazard


def _make_zero_hazard_env_config() -> EnvironmentConfig:
    """Return an isolated in-memory EnvironmentConfig with zero deterioration hazard."""
    return replace(
        load_environment_config(),
        p0_k={"critical": 0.0, "urgent": 0.0, "standard": 0.0},
    )


def _recompute_cohort_metrics(env: ICUEnvironment) -> dict[str, Any]:
    """Recompute measured-cohort metrics independently from env ledger & hourly occupancies."""
    cfg = env.env_config
    cohort = [p for p in env.get_episode_patients() if not p.is_burn_in_patient]
    n_measured = len(cohort)

    adverse_by_class = {0: 0, 1: 0, 2: 0}
    adherent_by_class = {0: 0, 1: 0, 2: 0}
    breached_by_class = {0: 0, 1: 0, 2: 0}
    censored_by_class = {0: 0, 1: 0, 2: 0}

    class_keys = ("critical", "urgent", "standard")
    weights = {idx: float(cfg.class_weights[key]) for idx, key in enumerate(class_keys)}
    thresholds = {idx: float(cfg.T_SLA_k[key]) for idx, key in enumerate(class_keys)}

    for patient in cohort:
        cls_int = int(patient.patient_class)
        t_sla = thresholds[cls_int]
        if patient.has_deteriorated:
            adverse_by_class[cls_int] += 1
            breached_by_class[cls_int] += 1
        elif patient.is_admitted:
            if patient.waiting_time <= t_sla:
                adherent_by_class[cls_int] += 1
            else:
                breached_by_class[cls_int] += 1
        else:
            if patient.waiting_time > t_sla:
                breached_by_class[cls_int] += 1
            else:
                censored_by_class[cls_int] += 1

    if n_measured > 0:
        war = float(sum(weights[c] * adverse_by_class[c] for c in (0, 1, 2)) / n_measured)
        adverse_rate = float(sum(adverse_by_class.values()) / n_measured)
    else:
        war = 0.0
        adverse_rate = 0.0

    slas: dict[int, float] = {}
    for c in (0, 1, 2):
        denom = adherent_by_class[c] + breached_by_class[c]
        slas[c] = float(adherent_by_class[c] / denom) if denom > 0 else 1.0

    occs = env.hourly_occupancies
    bed_utilization = float((sum(occs) / len(occs)) / env.B) if (occs and env.B > 0) else 0.0

    return {
        "war": war,
        "adverse_rate": adverse_rate,
        "sla_critical": slas[0],
        "sla_urgent": slas[1],
        "sla_standard": slas[2],
        "bed_utilization": bed_utilization,
        "cohort_counts": {
            "measured_arrivals": n_measured,
            "adverse_by_class": adverse_by_class,
            "adherent_by_class": adherent_by_class,
            "breached_by_class": breached_by_class,
            "right_censored_by_class": censored_by_class,
        },
        "measured_by_class": {
            c: sum(1 for p in cohort if int(p.patient_class) == c) for c in (0, 1, 2)
        },
    }


def _assert_all_queue_timestamps(env: ICUEnvironment, info: dict[str, Any]) -> None:
    """Verify arrival_hour, waiting_time, FIFO ordering, and raw_max_wait_hours for all queued patients."""
    sim_hour = info["simulated_hour"]
    assert info["hour"] == sim_hour
    class_keys = ("critical", "urgent", "standard")

    for cls_int, cls_key in enumerate(class_keys):
        queue = env.queues[cls_key]
        head = info["queue_heads"][cls_int]
        if not queue:
            assert head is None
            assert info["raw_max_wait_hours"][cls_int] == pytest.approx(0.0)
            continue

        assert head is not None
        front = queue[0]
        assert head["patient_id"] == front.patient_id
        assert head["patient_class"] == cls_int
        assert head["arrival_hour"] == front.arrival_hour
        assert head["waiting_age"] == front.waiting_time
        assert head["waiting_age"] + head["arrival_hour"] == sim_hour
        assert info["raw_max_wait_hours"][cls_int] == pytest.approx(
            float(max(p.waiting_time for p in queue))
        )

        prev_arrival = None
        for patient in queue:
            assert patient.is_burn_in_patient is (patient.arrival_hour < 0)
            assert patient.waiting_time + patient.arrival_hour == sim_hour
            if prev_arrival is not None:
                assert patient.arrival_hour >= prev_arrival
            prev_arrival = patient.arrival_hour


def _write_temp_manifest(tmp_path: Path, scenarios: list[dict[str, Any]], filename: str) -> Path:
    """Write a temporary manifest JSON file for negative validation tests."""
    target = tmp_path / filename
    target.write_text(
        json.dumps({"manifest_id": target.stem, "scenarios": scenarios}),
        encoding="utf-8",
    )
    return target


# =============================================================================
# 1. Calibration Seed Tier & Reserved Estimator Seed Regressions
# =============================================================================


class TestCalibrationSeedTierAndReservedSeed:
    """Verify 4-tier seed separation, calibration seed_role, and reserved seed 340001 rejection."""

    @pytest.mark.parametrize("valid_seed", [300_000, 340_000, 340_002, 399_999])
    def test_calibration_role_accepts_valid_range_and_uses_default_config(
        self, valid_seed: int
    ) -> None:
        env = make_env(reward_id="R1", B=8, rho=1.0, seed_role="calibration")
        try:
            obs, info = env.reset(seed=valid_seed)
            assert obs.shape == (13,) and obs.dtype == np.float32
            assert info["scenario_seed"] == valid_seed
            assert info["hour"] == 0
        finally:
            env.close()

    @pytest.mark.parametrize("numpy_seed", [np.int64(300010), np.int32(300011)])
    def test_calibration_role_accepts_and_normalizes_numpy_integer_seeds(
        self, numpy_seed: np.integer
    ) -> None:
        env = ICUEnvironment(reward_id="R1", B=8, rho=1.0, seed_role="calibration")
        try:
            obs, info = env.reset(seed=numpy_seed)
            assert obs.shape == (13,) and obs.dtype == np.float32
            assert type(env._current_seed) is int
            assert env._current_seed == int(numpy_seed)
            assert type(info["scenario_seed"]) is int
            assert info["scenario_seed"] == int(numpy_seed)
        finally:
            env.close()

    @pytest.mark.parametrize("out_of_range_seed", [-1, 0, 99_999, 100_001, 200_001, 299_999, 400_000, 999_999])
    def test_calibration_role_rejects_seeds_outside_calibration_range(
        self, out_of_range_seed: int
    ) -> None:
        env = ICUEnvironment(reward_id="R1", B=8, rho=1.0, seed_role="calibration")
        try:
            with pytest.raises(ValueError, match=r"outside the calibration seed range \[300000, 399999\]"):
                env.reset(seed=out_of_range_seed)
        finally:
            env.close()

    def test_calibration_role_rejects_none_seed(self) -> None:
        env = ICUEnvironment(reward_id="R1", B=8, rho=1.0, seed_role="calibration")
        try:
            with pytest.raises(ValueError, match="Calibration seed_role requires an explicit integer seed"):
                env.reset(seed=None)
        finally:
            env.close()

    @pytest.mark.parametrize(
        "bad_seed",
        [True, False, np.bool_(True), np.bool_(False), 300000.0, 300000.5, "300000", float("nan"), float("inf")],
    )
    def test_calibration_role_rejects_boolean_and_non_integer_seeds(self, bad_seed: Any) -> None:
        env = ICUEnvironment(reward_id="R1", B=8, rho=1.0, seed_role="calibration")
        try:
            expected_pattern = (
                r"Seed must be a valid integer, got boolean \("
                if isinstance(bad_seed, (bool, np.bool_))
                else r"Seed must be a valid integer, got (?!boolean)"
            )
            with pytest.raises(ValueError, match=expected_pattern):
                env.reset(seed=bad_seed)
        finally:
            env.close()

    def test_reserved_estimator_seed_rejected_across_all_roles_and_manifests(
        self, tmp_path: Path
    ) -> None:
        assert CALIBRATION_ESTIMATOR_SEED == 340001

        role_envs = [
            ICUEnvironment(reward_id="R1", B=8, rho=1.0, seed_role="calibration"),
            ICUEnvironment(reward_id="R1", B=8, rho=1.0, seed_role="training"),
            ICUEnvironment(reward_id="R1", B=8, rho=1.0),
            ICUEnvironment(reward_id="R1", manifest_path=VAL_MANIFEST, seed_role="validation"),
            ICUEnvironment(reward_id="R1", manifest_path=VAL_MANIFEST),
            ICUEnvironment(reward_id="R1", manifest_path=TEST_MANIFEST, seed_role="test"),
        ]
        for env in role_envs:
            try:
                with pytest.raises(ValueError, match=r"reserved for the empirical E\[S_rounded\]"):
                    env.reset(seed=CALIBRATION_ESTIMATOR_SEED)
            finally:
                env.close()

        poisoned_manifest = _write_temp_manifest(
            tmp_path,
            scenarios=[
                {
                    "scenario_id": "val_bad_reserved",
                    "bed_capacity": 8,
                    "workload_rho": 1.0,
                    "scenario_seed": CALIBRATION_ESTIMATOR_SEED,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
            filename="validation_poisoned_manifest.json",
        )
        m_env = ICUEnvironment(reward_id="R1", manifest_path=poisoned_manifest, seed_role="validation")
        try:
            with pytest.raises(ConfigError, match="Reserved calibration estimator seed 340001"):
                m_env.reset(seed=100001)
        finally:
            m_env.close()

    @pytest.mark.parametrize("manifest_path", [VAL_MANIFEST, TEST_MANIFEST])
    @pytest.mark.parametrize("forbidden_role", ["calibration", "training"])
    def test_calibration_and_training_roles_cannot_combine_with_manifest_path(
        self, manifest_path: str, forbidden_role: str
    ) -> None:
        with pytest.raises(ValueError, match="cannot be used when manifest_path is set"):
            ICUEnvironment(reward_id="R1", manifest_path=manifest_path, seed_role=forbidden_role)
        with pytest.raises(ValueError, match="cannot be used when manifest_path is set"):
            make_env(reward_id="R1", manifest_path=manifest_path, seed_role=forbidden_role)

    def test_existing_training_validation_test_seed_role_contracts_remain_intact(self) -> None:
        assert VALID_SEED_ROLES == frozenset({"training", "evaluation", "validation", "test", "calibration"})

        for eval_only_role in ("evaluation", "validation", "test"):
            with pytest.raises(ValueError, match="requires manifest_path to be set"):
                ICUEnvironment(reward_id="R1", seed_role=eval_only_role)

        with pytest.raises(ValueError, match="seed_role must be one of"):
            ICUEnvironment(reward_id="R1", seed_role="unsupported_role")

        train_env = ICUEnvironment(reward_id="R1", B=8, rho=1.0, seed_role="training")
        try:
            train_env.reset(seed=None)
            train_env.reset(seed=0)
            train_env.reset(seed=99_999)
            for forbidden_seed in (100_000, 200_000, 300_000):
                with pytest.raises(ValueError, match="outside the training seed range"):
                    train_env.reset(seed=forbidden_seed)
        finally:
            train_env.close()

        val_env = ICUEnvironment(reward_id="R1", manifest_path=VAL_MANIFEST, seed_role="validation")
        try:
            val_env.reset(seed=100001)
            for non_val_seed in (42, 200001, 300000):
                with pytest.raises(ValueError, match="outside the validation seed range"):
                    val_env.reset(seed=non_val_seed)
        finally:
            val_env.close()

        test_env = ICUEnvironment(reward_id="R1", manifest_path=TEST_MANIFEST, seed_role="test")
        try:
            test_env.reset(seed=200001)
            for non_test_seed in (42, 100001, 300000):
                with pytest.raises(ValueError, match="outside the test seed range"):
                    test_env.reset(seed=non_test_seed)
        finally:
            test_env.close()


# =============================================================================
# 2. Patient Ledger & Terminal Cohort Metrics Regressions
# =============================================================================


class TestPatientLedgerAndTerminalCohortMetrics:
    """Verify episode ledger tracking, burn-in exclusion, hourly occupancies, and final_info."""

    @pytest.mark.parametrize(
        ("env_kwargs", "seed"),
        [
            ({"reward_id": "R1", "manifest_path": VAL_MANIFEST, "seed_role": "validation"}, HIGH_LOAD_VAL_SEED),
            ({"reward_id": "R1", "B": 8, "rho": 1.3, "seed_role": "calibration"}, 310001),
        ],
    )
    def test_episode_ledger_and_terminal_cohort_metrics_consistency(
        self, env_kwargs: dict[str, Any], seed: int
    ) -> None:
        env = ICUEnvironment(**env_kwargs)
        try:
            obs, reset_info = env.reset(seed=seed)
            assert obs.shape == (13,)
            assert "cohort_counts" not in reset_info
            assert "war" not in reset_info

            # Defensive copy contract on get_episode_patients() and all_patients
            initial_ledger = env.get_episode_patients()
            initial_count = len(initial_ledger)
            assert initial_ledger == env.all_patients
            initial_ledger.clear()
            assert len(env.get_episode_patients()) == initial_count
            assert len(env.all_patients) == initial_count

            policy = FixedPriorityPolicy()
            done = False
            final_info = reset_info
            while not done:
                mask = env.action_masks()
                action = policy.select_action(obs, mask, info=final_info)
                obs, _rew, term, trunc, final_info = env.step(action)
                done = term or trunc
                if not done:
                    assert "cohort_counts" not in final_info

            assert term is False and trunc is True
            assert final_info["episode_complete"] is True

            # Complete episode ledger checks
            ledger = env.get_episode_patients()
            assert ledger == env.all_patients
            assert [p.patient_id for p in ledger] == list(range(1, len(ledger) + 1))

            burn_in_patients = [p for p in ledger if p.is_burn_in_patient]
            measured_patients = [p for p in ledger if not p.is_burn_in_patient]
            assert len(burn_in_patients) > 0
            assert len(measured_patients) > 0
            assert all(-168 <= p.arrival_hour <= -1 for p in burn_in_patients)
            assert all(0 <= p.arrival_hour <= 335 for p in measured_patients)

            # High-load scenarios generate burn-in adverse exits that must NOT pollute measured metrics
            burn_in_adverse = sum(1 for p in burn_in_patients if p.has_deteriorated)
            assert burn_in_adverse > 0

            # Occupancy history records exactly 336 WAIT steps
            occupancies = env.hourly_occupancies
            assert len(occupancies) == 336
            assert all(isinstance(occ, int) and 0 <= occ <= env.B for occ in occupancies)

            required_keys = {
                "war",
                "adverse_rate",
                "sla_critical",
                "sla_urgent",
                "sla_standard",
                "bed_utilization",
                "cohort_counts",
            }
            assert required_keys.issubset(final_info.keys())

            for frac_key in (
                "adverse_rate",
                "sla_critical",
                "sla_urgent",
                "sla_standard",
                "bed_utilization",
            ):
                val = final_info[frac_key]
                assert isinstance(val, float) and math.isfinite(val)
                assert 0.0 <= val <= 1.0

            assert isinstance(final_info["war"], float) and math.isfinite(final_info["war"])
            assert final_info["war"] >= 0.0

            expected = _recompute_cohort_metrics(env)
            counts = final_info["cohort_counts"]
            assert counts == expected["cohort_counts"]
            assert counts["measured_arrivals"] == len(measured_patients)
            assert counts["measured_arrivals"] < len(ledger)

            total_all_adverse = sum(1 for p in ledger if p.has_deteriorated)
            assert sum(counts["adverse_by_class"].values()) == total_all_adverse - burn_in_adverse
            for cls_int in (0, 1, 2):
                cls_partition_total = (
                    counts["adherent_by_class"][cls_int]
                    + counts["breached_by_class"][cls_int]
                    + counts["right_censored_by_class"][cls_int]
                )
                assert cls_partition_total == expected["measured_by_class"][cls_int]
                assert counts["adverse_by_class"][cls_int] <= counts["breached_by_class"][cls_int]

            assert final_info["war"] == pytest.approx(expected["war"], abs=1e-12)
            assert final_info["adverse_rate"] == pytest.approx(expected["adverse_rate"], abs=1e-12)
            assert final_info["sla_critical"] == pytest.approx(expected["sla_critical"], abs=1e-12)
            assert final_info["sla_urgent"] == pytest.approx(expected["sla_urgent"], abs=1e-12)
            assert final_info["sla_standard"] == pytest.approx(expected["sla_standard"], abs=1e-12)
            assert final_info["bed_utilization"] == pytest.approx(expected["bed_utilization"], abs=1e-12)
        finally:
            env.close()

    def test_reset_clears_ledger_and_hourly_occupancies(self) -> None:
        env = ICUEnvironment(reward_id="R1", B=8, rho=1.2, seed_role="calibration")
        try:
            env.reset(seed=310010)
            for _ in range(5):
                env.step(3)
            assert len(env.hourly_occupancies) == 5
            prior_max_id = env.get_episode_patients()[-1].patient_id

            env.reset(seed=310011)
            new_ledger = env.get_episode_patients()
            assert env.hourly_occupancies == []
            assert new_ledger == env.all_patients
            assert len(new_ledger) > 0
            assert new_ledger[0].patient_id == 1
            assert all(p.arrival_hour <= 0 for p in new_ledger)
            assert len(new_ledger) != prior_max_id or new_ledger[-1].arrival_hour == 0
        finally:
            env.close()


# =============================================================================
# 3. Action Validation Regressions (Bool & Float Rejection)
# =============================================================================


class TestActionValidationBoolFloatAndBounds:
    """Verify strict integer action validation without weakening bounds or mask checks."""

    @pytest.mark.parametrize(
        "invalid_action",
        [
            True,
            False,
            np.bool_(True),
            np.bool_(False),
            1.0,
            0.0,
            3.0,
            1.5,
            -0.0,
            np.float64(3.0),
            float("nan"),
            float("inf"),
            "3",
            None,
        ],
    )
    def test_rejects_boolean_float_and_non_integer_actions_atomically(
        self, invalid_action: Any
    ) -> None:
        env = ICUEnvironment(reward_id="R1", B=8, rho=1.0, seed_role="calibration")
        try:
            env.reset(seed=310020)
            snapshot = (
                env.current_hour,
                env.measured_waits,
                env.free_beds,
                {k: len(q) for k, q in env.queues.items()},
                len(env.hourly_occupancies),
            )
            with pytest.raises(ValueError, match=r"Action must be an integer in \{0, 1, 2, 3\}"):
                env.step(invalid_action)

            assert (
                env.current_hour,
                env.measured_waits,
                env.free_beds,
                {k: len(q) for k, q in env.queues.items()},
                len(env.hourly_occupancies),
            ) == snapshot
        finally:
            env.close()

    def test_accepts_numpy_integer_and_preserves_bounds_and_mask_errors(self) -> None:
        env = ICUEnvironment(reward_id="R1", B=8, rho=0.9, seed_role="calibration")
        try:
            env.reset(seed=310021)

            for out_of_bounds in (-1, 4, np.int64(-1), np.int64(4)):
                with pytest.raises(ValueError, match="out of bounds"):
                    env.step(out_of_bounds)

            mask = env.action_masks()
            invalid_admits = [int(a) for a in (0, 1, 2) if not mask[a]]
            if not invalid_admits:
                while all(env.action_masks()[:3]):
                    env.step(0)
                mask = env.action_masks()
                invalid_admits = [int(a) for a in (0, 1, 2) if not mask[a]]
            assert invalid_admits
            with pytest.raises(ValueError, match="invalid in current state"):
                env.step(invalid_admits[0])

            _obs, _rew, term, trunc, info = env.step(np.int64(3))
            assert term is False and trunc is False
            assert env.current_hour == 1
            assert info["hour"] == 1
        finally:
            env.close()


# =============================================================================
# 4. Burn-in Timestamp & Waiting-Age Boundary Regressions
# =============================================================================


class TestBurnInTimestampAndWaitingAgeRegression:
    """Verify burn-in carryover timestamps and waiting ages stay aligned across hour 0 -> 1 -> 2."""

    def test_burn_in_carryover_queue_heads_and_patients_preserve_timestamps_across_first_waits(
        self,
    ) -> None:
        env = ICUEnvironment(reward_id="R1", manifest_path=VAL_MANIFEST, seed_role="validation")
        try:
            _obs, info0 = env.reset(seed=HIGH_LOAD_VAL_SEED)
            assert info0["simulated_hour"] == 0
            _assert_all_queue_timestamps(env, info0)

            initial_heads: dict[int, tuple[int, int, int]] = {}
            for cls_int in (0, 1, 2):
                head = info0["queue_heads"][cls_int]
                assert head is not None
                assert head["arrival_hour"] < 0
                assert head["waiting_age"] == -head["arrival_hour"] >= 1
                initial_heads[cls_int] = (
                    head["patient_id"],
                    head["arrival_hour"],
                    head["waiting_age"],
                )

            # Advance across first two measured WAIT transitions (hour 0 -> 1 -> 2)
            for step_hour in (1, 2):
                _obs, _rew, term, trunc, info = env.step(3)
                assert term is False and trunc is False
                assert info["simulated_hour"] == step_hour
                assert info["hour_closing"] == step_hour - 1
                _assert_all_queue_timestamps(env, info)

                for cls_int in (0, 1, 2):
                    head = info["queue_heads"][cls_int]
                    init_pid, init_arr, init_wait = initial_heads[cls_int]
                    if head is not None and head["patient_id"] == init_pid:
                        assert head["arrival_hour"] == init_arr
                        assert head["waiting_age"] == init_wait + step_hour
                        assert head["waiting_age"] + head["arrival_hour"] == step_hour
        finally:
            env.close()

    def test_admission_substep_does_not_shift_burn_in_carryover_timestamps(self) -> None:
        env = ICUEnvironment(
            env_config=_make_zero_hazard_env_config(),
            reward_id="R1",
            manifest_path=VAL_MANIFEST,
            seed_role="validation",
        )
        try:
            _obs, info0 = env.reset(seed=ADMIT_AT_H0_VAL_SEED)
            _assert_all_queue_timestamps(env, info0)

            valid_admits = [int(a) for a in (0, 1, 2) if info0["action_mask"][a]]
            assert valid_admits, "Expected at least one valid admission at hour 0 under zero-hazard config."

            # Record all waiting burn-in patients before admission substep
            carryover_before = {
                p.patient_id: (p.arrival_hour, p.waiting_time)
                for q in env.queues.values()
                for p in q
                if p.is_burn_in_patient
            }
            assert carryover_before

            _obs, _rew, term_admit, trunc_admit, admit_info = env.step(valid_admits[0])
            assert term_admit is False and trunc_admit is False
            assert admit_info["event"] == "admission"
            assert admit_info["time_advanced"] is False
            assert env.current_hour == 0 and env.measured_waits == 0
            assert admit_info["simulated_hour"] == 0
            _assert_all_queue_timestamps(env, admit_info)

            # Remaining burn-in carryover waiting patients keep exact timestamps
            remaining_after_admit = [
                p for q in env.queues.values() for p in q if p.is_burn_in_patient
            ]
            assert remaining_after_admit
            for p in remaining_after_admit:
                orig_arr, orig_wait = carryover_before[p.patient_id]
                assert p.arrival_hour == orig_arr
                assert p.waiting_time == orig_wait

            # Subsequent WAIT increments every surviving carryover patient's waiting_time by 1 (zero hazard => no losses)
            _obs, _rew, term_wait, trunc_wait, wait_info = env.step(3)
            assert term_wait is False and trunc_wait is False
            assert wait_info["event"] == "wait"
            assert wait_info["time_advanced"] is True
            assert env.current_hour == 1 and env.measured_waits == 1
            assert wait_info["simulated_hour"] == 1
            assert wait_info["hour_closing"] == 0
            assert sum(wait_info["adverse_counts"].values()) == 0
            _assert_all_queue_timestamps(env, wait_info)

            surviving_carryover = [
                p
                for q in env.queues.values()
                for p in q
                if p.patient_id in carryover_before
            ]
            assert {p.patient_id for p in surviving_carryover} == {
                p.patient_id for p in remaining_after_admit
            }
            for p in surviving_carryover:
                orig_arr, orig_wait = carryover_before[p.patient_id]
                assert p.arrival_hour == orig_arr
                assert p.waiting_time == orig_wait + 1
        finally:
            env.close()


# =============================================================================
# 5. Consecutive WAIT-Hour Progression Regressions
# =============================================================================


class TestConsecutiveWaitHourProgression:
    """Verify consecutive WAIT progression, admission clock hold, and hour-336 truncation."""

    def test_consecutive_wait_transitions_advance_current_hour_and_measured_waits(self) -> None:
        env = ICUEnvironment(reward_id="R1", B=8, rho=1.2, seed_role="calibration")
        try:
            _obs, reset_info = env.reset(seed=310005)
            assert env.current_hour == 0
            assert env.measured_waits == 0
            assert env.hourly_occupancies == []
            assert reset_info["event"] == "reset"
            assert reset_info["hour"] == 0
            assert reset_info["simulated_hour"] == 0
            assert reset_info["hour_closing"] == 0
            assert reset_info["measured_waits"] == 0
            assert reset_info["time_advanced"] is False

            for expected_hour in range(1, 6):
                _obs, _rew, term, trunc, info = env.step(3)
                assert term is False and trunc is False
                assert env.current_hour == expected_hour
                assert env.measured_waits == expected_hour
                assert len(env.hourly_occupancies) == expected_hour
                assert info["event"] == "wait"
                assert info["time_advanced"] is True
                assert info["hour"] == expected_hour
                assert info["simulated_hour"] == expected_hour
                assert info["hour_closing"] == expected_hour - 1
                assert info["measured_waits"] == expected_hour
                assert info["episode_complete"] is False
        finally:
            env.close()

    def test_interleaved_admission_and_final_two_consecutive_waits_into_truncation(self) -> None:
        env = ICUEnvironment(
            env_config=_make_zero_hazard_env_config(),
            reward_id="R1",
            manifest_path=VAL_MANIFEST,
            seed_role="validation",
        )
        try:
            obs, info = env.reset(seed=ADMIT_AT_H0_VAL_SEED)

            # Perform one valid zero-time admission, then verify two consecutive WAIT transitions
            valid_admit = next(int(a) for a in (0, 1, 2) if env.action_masks()[a])
            obs, _r, _t, _tr, admit_info = env.step(valid_admit)
            assert admit_info["event"] == "admission"
            assert admit_info["time_advanced"] is False
            assert env.current_hour == 0 and env.measured_waits == 0
            assert admit_info["hour"] == 0 and admit_info["measured_waits"] == 0

            for expected_h in (1, 2):
                obs, _r, term, trunc, info = env.step(3)
                assert term is False and trunc is False
                assert info["event"] == "wait"
                assert info["time_advanced"] is True
                assert env.current_hour == expected_h
                assert env.measured_waits == expected_h
                assert info["hour"] == expected_h
                assert info["hour_closing"] == expected_h - 1
                assert info["measured_waits"] == expected_h

            # Advance to measured_waits == 334 using FixedPriorityPolicy, verifying clock invariance on every step
            policy = FixedPriorityPolicy()
            interleaved_admits = 0
            while env.measured_waits < 334:
                prev_hour = env.current_hour
                prev_waits = env.measured_waits
                mask = env.action_masks()
                act = policy.select_action(obs, mask, info=info)
                obs, _r, term, trunc, info = env.step(act)
                assert term is False and trunc is False
                if act in (0, 1, 2):
                    interleaved_admits += 1
                    assert info["event"] == "admission"
                    assert info["time_advanced"] is False
                    assert env.current_hour == prev_hour
                    assert env.measured_waits == prev_waits
                else:
                    assert info["event"] == "wait"
                    assert info["time_advanced"] is True
                    assert env.current_hour == prev_hour + 1
                    assert env.measured_waits == prev_waits + 1
                    assert info["hour_closing"] == prev_hour

            assert interleaved_admits > 0
            assert env.current_hour == 334 and env.measured_waits == 334

            # Execute the final two consecutive WAIT transitions (334 -> 335 -> 336)
            _obs, _r, term335, trunc335, info335 = env.step(3)
            assert term335 is False and trunc335 is False
            assert info335["event"] == "wait"
            assert info335["time_advanced"] is True
            assert env.current_hour == 335
            assert env.measured_waits == 335
            assert info335["hour"] == 335
            assert info335["simulated_hour"] == 335
            assert info335["hour_closing"] == 334
            assert info335["measured_waits"] == 335
            assert info335["episode_complete"] is False

            _obs, _r, term336, trunc336, info336 = env.step(3)
            assert term336 is False and trunc336 is True
            assert info336["event"] == "wait"
            assert info336["time_advanced"] is True
            assert env.current_hour == 336
            assert env.measured_waits == 336
            assert len(env.hourly_occupancies) == 336
            assert info336["hour"] == 336
            assert info336["simulated_hour"] == 336
            assert info336["hour_closing"] == 335
            assert info336["measured_waits"] == 336
            assert info336["episode_complete"] is True
        finally:
            env.close()
