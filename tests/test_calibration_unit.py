"""
Phase 3B Calibration Unit & Config Specification Tests for MediAlloc.

Organized explicitly into two sections:
  1. Production-Code Tests: directly exercise Member 1's stay/arrival/hazard samplers
     and Member 2's manifest disjointness validation using parameterized test-only inputs.
  2. Spec-Alignment Checks: verify repository configs match README v3.3.2 constants
     (while E_S_rounded remains null prior to Phase 3 calibration).

Note: Does NOT establish official calibration sample size N, RNG seeds, seed ranges,
or workload grids, and does NOT use validation or test manifest seeds for calibration.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from medialloc.arrivals import compute_lambda, sample_n_arrivals, sample_patient_classes
from medialloc.config_loader import load_environment_config, load_rewards_config, load_scenarios_config
from medialloc.evaluation.calibrate import validate_manifest_disjointness
from medialloc.hazards import evaluate_sla_breaches, hazard_probability, sample_adverse_events
from medialloc.patients import Patient, PatientClass, sample_stay_hours


# ==============================================================================
# 1. Production-Code Tests: Stay, Arrival & Gamma Samplers
# ==============================================================================


class TestProductionGammaAndArrivalSamplers:
    """Verify Member 1's production stay-duration and Poisson arrival samplers."""

    @pytest.mark.parametrize(
        "patient_class,nominal_mean",
        [
            (PatientClass.CRITICAL, 72.0),
            (PatientClass.URGENT, 48.0),
            (PatientClass.STANDARD, 24.0),
        ],
    )
    def test_sample_stay_hours_exact_gamma_rounding_and_tolerance(
        self, patient_class: PatientClass, nominal_mean: float
    ) -> None:
        cfg = load_environment_config()
        alpha = cfg.gamma_alpha
        assert alpha == pytest.approx(1.0 / (0.6 ** 2), abs=1e-12)

        n_test = 3000
        seed = 70001
        rng = np.random.default_rng(seed)
        rounded_stays = [sample_stay_hours(patient_class, rng, cfg.mu_k, alpha) for _ in range(n_test)]

        # Identical RNG seed produces exact match with continuous Gamma + max(1, ceil(S))
        rng_cont = np.random.default_rng(seed)
        theta = nominal_mean / alpha
        cont_stays = [rng_cont.gamma(shape=alpha, scale=theta) for _ in range(n_test)]

        for r_val, c_val in zip(rounded_stays, cont_stays):
            assert isinstance(r_val, int) and r_val >= 1
            assert r_val == max(1, math.ceil(c_val))

        # Ceiling rounding guarantees sample mean shift is strictly positive and bounded for S > 1
        rounded_mean = float(np.mean(rounded_stays))
        cont_mean = float(np.mean(cont_stays))
        assert rounded_mean > cont_mean
        assert 0.0 < (rounded_mean - cont_mean) <= 1.0

        # Sample mean must stay within 4.0 * SE of nominal mu_k (accounting for <= 1h rounding bias)
        se = float(np.std(rounded_stays, ddof=1) / math.sqrt(n_test))
        assert abs(rounded_mean - (nominal_mean + 0.5)) < 4.0 * se + 0.5

    def test_sample_patient_classes_and_mixed_rounding_shift(self) -> None:
        n_test = 4000
        seed = 70002
        rng = np.random.default_rng(seed)
        probs = (0.20, 0.30, 0.50)

        assert sample_patient_classes(0, rng, probs) == []

        classes = sample_patient_classes(n_test, rng, class_probs=probs)
        assert len(classes) == n_test

        counts = {
            PatientClass.CRITICAL: sum(1 for c in classes if c == PatientClass.CRITICAL),
            PatientClass.URGENT: sum(1 for c in classes if c == PatientClass.URGENT),
            PatientClass.STANDARD: sum(1 for c in classes if c == PatientClass.STANDARD),
        }
        for cls_enum, expected_p in zip(
            (PatientClass.CRITICAL, PatientClass.URGENT, PatientClass.STANDARD), probs
        ):
            emp_p = counts[cls_enum] / n_test
            se_p = math.sqrt(expected_p * (1.0 - expected_p) / n_test)
            assert abs(emp_p - expected_p) < 4.0 * se_p

        # Paired continuous vs rounded stays from identical class sequence & RNG
        cfg = load_environment_config()
        rng_round = np.random.default_rng(70003)
        rng_cont = np.random.default_rng(70003)
        rounded_stays = [sample_stay_hours(c, rng_round, cfg.mu_k, cfg.gamma_alpha) for c in classes]
        cont_stays = [rng_cont.gamma(cfg.gamma_alpha, cfg.mu_k[c.key] / cfg.gamma_alpha) for c in classes]

        mean_round = float(np.mean(rounded_stays))
        mean_cont = float(np.mean(cont_stays))
        assert mean_round > mean_cont
        assert 0.0 < (mean_round - mean_cont) < 1.0

        # Nominal class-mixed unrounded mean is 40.8; verify sample mean within 4*SE around [40.8, 41.8]
        se_mix = float(np.std(rounded_stays, ddof=1) / math.sqrt(n_test))
        assert (40.8 - 4.0 * se_mix) <= mean_round <= (41.8 + 4.0 * se_mix)

    def test_sample_n_arrivals_and_compute_lambda_contracts(self) -> None:
        lam = compute_lambda(rho=1.2, B=10, E_S_rounded=41.3)
        assert lam == pytest.approx((1.2 * 10) / 41.3, abs=1e-12)
        assert compute_lambda(rho=0.0, B=10, E_S_rounded=41.3) == 0.0

        n_draws = 4000
        draws_a = [sample_n_arrivals(np.random.default_rng(80000 + i), lam) for i in range(n_draws)]
        draws_b = [sample_n_arrivals(np.random.default_rng(80000 + i), lam) for i in range(n_draws)]
        assert draws_a == draws_b
        assert all(isinstance(x, int) and x >= 0 for x in draws_a)

        mean_arr = float(np.mean(draws_a))
        se_arr = math.sqrt(lam / n_draws)
        assert abs(mean_arr - lam) < 4.0 * se_arr

        for bad_kwargs in (
            {"rho": -0.1, "B": 10, "E_S_rounded": 41.0},
            {"rho": 1.0, "B": 0, "E_S_rounded": 41.0},
            {"rho": 1.0, "B": 10, "E_S_rounded": 0.0},
        ):
            with pytest.raises(ValueError):
                compute_lambda(**bad_kwargs)


# ==============================================================================
# 2. Production-Code Tests: Manifest Seed Disjointness & Boundary Collisions
# ==============================================================================


class TestRealManifestCalibrationIsolation:
    """Verify actual repository manifests strictly reject boundary calibration seed collisions."""

    @pytest.mark.parametrize("colliding_seed", [100001, 100075, 200001, 200075])
    def test_real_manifests_reject_boundary_seed_as_calibration_seed(
        self, colliding_seed: int
    ) -> None:
        val_data = json.loads(Path("data/scenario_manifests/validation_manifest.json").read_text(encoding="utf-8"))
        test_data = json.loads(Path("data/scenario_manifests/test_manifest.json").read_text(encoding="utf-8"))

        with pytest.raises(ValueError, match="overlaps with calibration seeds"):
            validate_manifest_disjointness(
                val_data,
                test_data,
                training_seeds=[10, 20],
                calibration_seeds=[colliding_seed],
                require_full_isolation=True,
            )


# ==============================================================================
# 3. Production-Code Tests: Hazard Formula & Adverse Sampling
# ==============================================================================


class TestProductionHazardFormulaAndSampling:
    """Verify medialloc.hazards against exact README §5.1 numeric values and boundary rules."""

    def test_hazard_probability_exact_readme_table_values_and_clamp(self) -> None:
        # Isolated README §5.1 reference values (kept separate from calibrated production config)
        cfg = replace(
            load_environment_config(),
            p0_k={"critical": 0.020, "urgent": 0.010, "standard": 0.005},
            T_haz_k={"critical": 12.0, "urgent": 24.0, "standard": 48.0},
        )

        # w = 0 -> exact initial hazards p0_k from README §5.1
        assert hazard_probability(PatientClass.CRITICAL, 0, cfg) == pytest.approx(0.020, abs=1e-12)
        assert hazard_probability(PatientClass.URGENT, 0, cfg) == pytest.approx(0.010, abs=1e-12)
        assert hazard_probability(PatientClass.STANDARD, 0, cfg) == pytest.approx(0.005, abs=1e-12)

        # w = T_haz_k (12, 24, 48) -> doubles baseline hazard: 2 * p0_k
        assert hazard_probability(PatientClass.CRITICAL, 12, cfg) == pytest.approx(0.040, abs=1e-12)
        assert hazard_probability(PatientClass.URGENT, 24, cfg) == pytest.approx(0.020, abs=1e-12)
        assert hazard_probability(PatientClass.STANDARD, 48, cfg) == pytest.approx(0.010, abs=1e-12)

        # w = 2 * T_haz_k -> triples baseline hazard: 3 * p0_k
        assert hazard_probability(PatientClass.CRITICAL, 24, cfg) == pytest.approx(0.060, abs=1e-12)
        assert hazard_probability(PatientClass.URGENT, 48, cfg) == pytest.approx(0.030, abs=1e-12)
        assert hazard_probability(PatientClass.STANDARD, 96, cfg) == pytest.approx(0.015, abs=1e-12)

        # Critical exact clamp threshold: 0.02 * (1 + w/12) == 1.0 <=> w = 588
        assert hazard_probability(PatientClass.CRITICAL, 587, cfg) < 1.0
        assert hazard_probability(PatientClass.CRITICAL, 588, cfg) == 1.0
        assert hazard_probability(PatientClass.CRITICAL, 10_000, cfg) == 1.0

    def test_sample_adverse_events_and_sla_transition_semantics(self) -> None:
        cfg = load_environment_config()
        zero_haz_cfg = replace(cfg, p0_k={"critical": 0.0, "urgent": 0.0, "standard": 0.0})
        full_haz_cfg = replace(cfg, p0_k={"critical": 1.0, "urgent": 1.0, "standard": 1.0})

        p_surv = Patient(1, PatientClass.CRITICAL, 0, 2, 10, 0, False, False, False, False, False)
        p_adv = Patient(2, PatientClass.STANDARD, 0, 0, 10, 0, False, False, False, False, False)

        surv, det, counts = sample_adverse_events([p_surv], np.random.default_rng(1), zero_haz_cfg)
        assert surv == [p_surv] and det == [] and counts["critical"] == 0

        # Evaluate SLA transition at waiting_time=3 (> T_SLA=2)
        p_surv.waiting_time = 3
        breaches = evaluate_sla_breaches([p_surv], zero_haz_cfg)
        assert breaches["critical"] == 1 and p_surv.sla_breached is True
        breaches_again = evaluate_sla_breaches([p_surv], zero_haz_cfg)
        assert breaches_again["critical"] == 0

        surv2, det2, counts2 = sample_adverse_events([p_adv], np.random.default_rng(1), full_haz_cfg)
        assert surv2 == [] and det2 == [p_adv] and counts2["standard"] == 1
        assert p_adv.has_deteriorated is True


# ==============================================================================
# 4. Spec-Alignment Checks (YAML Config vs README v3.3.2 Constants)
# ==============================================================================


class TestConfigMatchesReadmeSpec:
    """Verify loaded YAML configurations match README v3.3.2 specification constants."""

    def test_environment_rewards_and_scenarios_configs_match_readme(self) -> None:
        env_cfg = load_environment_config()
        rew_cfg = load_rewards_config()
        sc_cfg = load_scenarios_config()

        assert env_cfg.bed_capacities == (8, 9, 10, 11, 12)
        assert env_cfg.train_capacities == (8, 10, 12)
        assert env_cfg.heldout_capacities == (9, 11)
        assert env_cfg.burn_in_hours == 168
        assert env_cfg.measured_hours == 336
        assert env_cfg.gamma_cv == pytest.approx(0.6)
        assert env_cfg.mu_k == {"critical": 72.0, "urgent": 48.0, "standard": 24.0}
        assert env_cfg.class_mix == {"critical": 0.20, "urgent": 0.30, "standard": 0.50}
        assert env_cfg.class_weights == {"critical": 3, "urgent": 2, "standard": 1}
        assert env_cfg.T_SLA_k == {"critical": 2.0, "urgent": 6.0, "standard": 12.0}
        assert env_cfg.queue_norm_const == pytest.approx(10.0)

        assert rew_cfg.Z == pytest.approx(100.0)
        assert rew_cfg.gamma == pytest.approx(0.99)
        assert rew_cfg.queue_cost_R1 == pytest.approx(1.0)
        assert rew_cfg.queue_cost_R2 == pytest.approx(0.1)
        assert rew_cfg.adverse_penalty == pytest.approx(250.0)
        assert rew_cfg.sla_penalty_R3 == pytest.approx(1.0)

        assert sc_cfg.training_seed_max < sc_cfg.validation_seed_min
        assert sc_cfg.validation_seed_max < sc_cfg.test_seed_min
