"""
Unit & contract tests for the empirical E[S_rounded] calibration estimator.
Specification: Master Blueprint v3.3.2 Section 4.3 and M1/M2 calibration protocol
(approved defaults: N = 1_000_000, dedicated estimator RNG seed = 340001).
"""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from medialloc.arrivals import sample_patient_classes
from medialloc.config_loader import load_environment_config
from medialloc.evaluation.calibrate import (
    DEFAULT_E_S_ESTIMATOR_SAMPLES,
    DEFAULT_E_S_ESTIMATOR_SEED,
    estimate_expected_rounded_stay,
)
from medialloc.patients import PatientClass, sample_stay_hours

REQUIRED_RESULT_KEYS = {
    "n_samples",
    "estimator_seed",
    "overall_mean_rounded_stay_hours",
    "overall_sample_std_hours",
    "overall_standard_error_hours",
    "class_counts",
    "class_means_rounded_stay_hours",
    "class_sample_std_hours",
    "class_standard_error_hours",
    "class_probabilities",
}


class TestEstimatorDefaultsAndSchema:
    """Verify approved default parameters and JSON-serializable result schema."""

    def test_approved_defaults_signature(self) -> None:
        sig = inspect.signature(estimate_expected_rounded_stay)
        assert DEFAULT_E_S_ESTIMATOR_SAMPLES == 1_000_000
        assert DEFAULT_E_S_ESTIMATOR_SEED == 340_001
        assert sig.parameters["n_samples"].default == 1_000_000
        assert sig.parameters["seed"].default == 340_001

    def test_result_structure_counts_and_json_serializable(self) -> None:
        n = 3000
        seed = 340_999
        res = estimate_expected_rounded_stay(n_samples=n, seed=seed)

        assert REQUIRED_RESULT_KEYS.issubset(res.keys())
        assert res["n_samples"] == n
        assert res["estimator_seed"] == seed
        assert isinstance(res["n_samples"], int)
        assert isinstance(res["estimator_seed"], int)

        class_keys = ("critical", "urgent", "standard")
        assert set(res["class_counts"].keys()) == set(class_keys)
        assert sum(res["class_counts"].values()) == n
        for k in class_keys:
            cnt = res["class_counts"][k]
            assert isinstance(cnt, int) and cnt > 0
            mean_k = res["class_means_rounded_stay_hours"][k]
            std_k = res["class_sample_std_hours"][k]
            se_k = res["class_standard_error_hours"][k]
            assert isinstance(mean_k, float) and math.isfinite(mean_k) and mean_k >= 1.0
            assert isinstance(std_k, float) and math.isfinite(std_k) and std_k > 0.0
            assert isinstance(se_k, float) and math.isfinite(se_k) and se_k > 0.0
            assert se_k == pytest.approx(std_k / math.sqrt(cnt), rel=1e-12, abs=1e-12)

        assert res["class_probabilities"] == pytest.approx(
            {"critical": 0.20, "urgent": 0.30, "standard": 0.50}, abs=1e-12
        )
        assert math.isfinite(res["overall_mean_rounded_stay_hours"])
        assert res["overall_sample_std_hours"] > 0.0
        assert res["overall_standard_error_hours"] == pytest.approx(
            res["overall_sample_std_hours"] / math.sqrt(n), rel=1e-12, abs=1e-12
        )

        # Strict JSON serializability (no NaN/Inf/NumPy scalar objects)
        dumped = json.dumps(res, allow_nan=False)
        reloaded = json.loads(dumped)
        assert reloaded["n_samples"] == n

    def test_exact_consistency_with_m1_samplers_and_full_precision(self) -> None:
        cfg = load_environment_config()
        n = 2500
        seed = 340_123
        res = estimate_expected_rounded_stay(n_samples=n, seed=seed, env_config=cfg)

        # Replay M1 samplers directly with identical seed
        rng_ref = np.random.default_rng(seed)
        probs = (
            cfg.class_mix["critical"],
            cfg.class_mix["urgent"],
            cfg.class_mix["standard"],
        )
        ref_classes = sample_patient_classes(n, rng_ref, class_probs=probs)
        ref_stays = [sample_stay_hours(c, rng_ref, cfg.mu_k, cfg.gamma_alpha) for c in ref_classes]

        stays_arr = np.asarray(ref_stays, dtype=np.float64)
        expected_mean = float(np.mean(stays_arr))
        expected_std = float(np.std(stays_arr, ddof=1))
        expected_se = expected_std / math.sqrt(n)

        assert res["overall_mean_rounded_stay_hours"] == pytest.approx(
            expected_mean, rel=1e-12, abs=1e-12
        )
        assert res["overall_sample_std_hours"] == pytest.approx(
            expected_std, rel=1e-12, abs=1e-12
        )
        assert res["overall_standard_error_hours"] == pytest.approx(
            expected_se, rel=1e-12, abs=1e-12
        )

        # Check weighted mean identity & full unrounded precision
        weighted_sum = sum(
            res["class_counts"][k] * res["class_means_rounded_stay_hours"][k]
            for k in ("critical", "urgent", "standard")
        )
        assert res["overall_mean_rounded_stay_hours"] == pytest.approx(
            weighted_sum / n, rel=1e-12, abs=1e-12
        )
        # Check per-class exact stats against independent replay
        for cls_enum, key in (
            (PatientClass.CRITICAL, "critical"),
            (PatientClass.URGENT, "urgent"),
            (PatientClass.STANDARD, "standard"),
        ):
            cls_stays = np.asarray(
                [s for c, s in zip(ref_classes, ref_stays) if c == cls_enum], dtype=np.float64
            )
            assert res["class_counts"][key] == len(cls_stays)
            assert res["class_means_rounded_stay_hours"][key] == pytest.approx(
                float(np.mean(cls_stays)), rel=1e-12, abs=1e-12
            )
            assert res["class_sample_std_hours"][key] == pytest.approx(
                float(np.std(cls_stays, ddof=1)), rel=1e-12, abs=1e-12
            )

    def test_handles_zero_and_single_class_observations_safely(self) -> None:
        base_cfg = load_environment_config()
        crit_only_cfg = replace(
            base_cfg,
            class_mix={"critical": 1.0, "urgent": 0.0, "standard": 0.0},
        )

        res_single = estimate_expected_rounded_stay(
            n_samples=1, seed=340_005, env_config=crit_only_cfg
        )
        assert res_single["class_counts"] == {"critical": 1, "urgent": 0, "standard": 0}
        assert res_single["overall_sample_std_hours"] is None
        assert res_single["overall_standard_error_hours"] is None
        assert res_single["class_means_rounded_stay_hours"]["urgent"] is None
        assert res_single["class_sample_std_hours"]["urgent"] is None
        assert res_single["class_standard_error_hours"]["critical"] is None
        assert res_single["class_means_rounded_stay_hours"]["standard"] is None
        json.dumps(res_single, allow_nan=False)

        res_multi = estimate_expected_rounded_stay(
            n_samples=20, seed=340_006, env_config=crit_only_cfg
        )
        assert res_multi["class_counts"] == {"critical": 20, "urgent": 0, "standard": 0}
        assert res_multi["overall_mean_rounded_stay_hours"] == pytest.approx(
            res_multi["class_means_rounded_stay_hours"]["critical"], abs=1e-12
        )
        assert res_multi["class_means_rounded_stay_hours"]["urgent"] is None
        assert res_multi["class_sample_std_hours"]["standard"] is None
        json.dumps(res_multi, allow_nan=False)


class TestEstimatorReproducibilityAndIsolation:
    """Verify determinism, distinct seeds, RNG isolation, and config immutability."""

    def test_identical_inputs_produce_bit_exact_reproducible_results(self) -> None:
        res_a = estimate_expected_rounded_stay(n_samples=2000, seed=340_010)
        res_b = estimate_expected_rounded_stay(n_samples=2000, seed=340_010)
        assert res_a == res_b

    def test_different_seeds_produce_distinct_estimates(self) -> None:
        res_a = estimate_expected_rounded_stay(n_samples=2000, seed=340_011)
        res_b = estimate_expected_rounded_stay(n_samples=2000, seed=340_012)
        assert res_a["estimator_seed"] != res_b["estimator_seed"]
        assert (
            res_a["overall_mean_rounded_stay_hours"] != res_b["overall_mean_rounded_stay_hours"]
            or res_a["class_counts"] != res_b["class_counts"]
        )

    def test_global_numpy_rng_state_completely_isolated(self) -> None:
        np.random.seed(777)
        expected_global = np.random.random(6)

        np.random.seed(777)
        res_ref = estimate_expected_rounded_stay(n_samples=1500, seed=340_020)

        np.random.seed(999_999)
        _ = np.random.random(50)
        res_dirty = estimate_expected_rounded_stay(n_samples=1500, seed=340_020)
        assert res_ref == res_dirty

        np.random.seed(777)
        _ = estimate_expected_rounded_stay(n_samples=1500, seed=340_020)
        actual_global = np.random.random(6)
        assert np.array_equal(actual_global, expected_global)

    def test_does_not_mutate_config_or_disk_files(self) -> None:
        cfg = load_environment_config()
        assert cfg.E_S_rounded == pytest.approx(41.301977, abs=1e-12)
        env_yaml_before = Path("configs/environment.yaml").read_bytes()
        val_manifest_before = Path("data/scenario_manifests/validation_manifest.json").read_bytes()
        test_manifest_before = Path("data/scenario_manifests/test_manifest.json").read_bytes()
        cfg_snapshot_before = (
            cfg.E_S_rounded,
            cfg.gamma_cv,
            cfg.gamma_alpha,
            dict(cfg.mu_k),
            dict(cfg.class_mix),
        )

        _ = estimate_expected_rounded_stay(n_samples=1000, seed=340_030, env_config=cfg)

        assert (
            cfg.E_S_rounded,
            cfg.gamma_cv,
            cfg.gamma_alpha,
            dict(cfg.mu_k),
            dict(cfg.class_mix),
        ) == cfg_snapshot_before
        assert load_environment_config().E_S_rounded == cfg.E_S_rounded
        assert Path("configs/environment.yaml").read_bytes() == env_yaml_before
        assert (
            Path("data/scenario_manifests/validation_manifest.json").read_bytes()
            == val_manifest_before
        )
        assert (
            Path("data/scenario_manifests/test_manifest.json").read_bytes()
            == test_manifest_before
        )


class TestEstimatorInputValidation:
    """Verify strict rejection of malformed N, seed, and sampler configuration inputs."""

    @pytest.mark.parametrize(
        "bad_n",
        [0, -1, -500, True, False, np.bool_(True), 10.5, 10.0, "1000", None, float("nan"), float("inf")],
    )
    def test_rejects_invalid_n_samples(self, bad_n) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            estimate_expected_rounded_stay(n_samples=bad_n, seed=340_001)

    @pytest.mark.parametrize(
        "bad_seed",
        [-1, -42, True, False, np.bool_(False), 340001.0, 1.5, "340001", None, float("nan"), float("inf")],
    )
    def test_rejects_invalid_seed(self, bad_seed) -> None:
        with pytest.raises(ValueError, match="seed"):
            estimate_expected_rounded_stay(n_samples=100, seed=bad_seed)

    def test_rejects_invalid_config_sources_and_missing_attributes(self, tmp_path: Path) -> None:
        cfg = load_environment_config()
        cfg_file = tmp_path / "env.yaml"
        cfg_file.write_text(Path("configs/environment.yaml").read_text(encoding="utf-8"), encoding="utf-8")

        with pytest.raises(ValueError, match="at most one"):
            estimate_expected_rounded_stay(n_samples=100, seed=340_001, env_config=cfg, config_path=cfg_file)

        with pytest.raises(ValueError, match="not found"):
            estimate_expected_rounded_stay(
                n_samples=100, seed=340_001, config_path=tmp_path / "missing.yaml"
            )

        incomplete = SimpleNamespace(class_mix=cfg.class_mix, mu_k=cfg.mu_k)
        with pytest.raises(ValueError, match="missing required attribute"):
            estimate_expected_rounded_stay(n_samples=100, seed=340_001, env_config=incomplete)

    def test_rejects_invalid_class_mix_mu_k_and_gamma_params(self) -> None:
        cfg = load_environment_config()

        bad_mixes = [
            {"critical": 0.2, "urgent": 0.3},  # missing standard
            {"critical": -0.1, "urgent": 0.6, "standard": 0.5},  # negative prob
            {"critical": 0.5, "urgent": 0.5, "standard": 0.5},  # sum != 1.0
            {"critical": True, "urgent": 0.0, "standard": 0.0},  # bool prob
            {"critical": float("nan"), "urgent": 0.5, "standard": 0.5},  # NaN
        ]
        for bad_mix in bad_mixes:
            with pytest.raises(ValueError, match="class_mix"):
                estimate_expected_rounded_stay(
                    n_samples=50,
                    seed=340_001,
                    env_config=replace(cfg, class_mix=bad_mix),
                )

        bad_mus = [
            {"critical": 72.0, "urgent": 48.0},  # missing standard
            {"critical": 0.0, "urgent": 48.0, "standard": 24.0},  # zero stay
            {"critical": -5.0, "urgent": 48.0, "standard": 24.0},  # negative stay
            {"critical": True, "urgent": 48.0, "standard": 24.0},  # bool stay
            {"critical": float("inf"), "urgent": 48.0, "standard": 24.0},  # Inf stay
        ]
        for bad_mu in bad_mus:
            with pytest.raises(ValueError, match="mu_k"):
                estimate_expected_rounded_stay(
                    n_samples=50,
                    seed=340_001,
                    env_config=replace(cfg, mu_k=bad_mu),
                )

        with pytest.raises(ValueError, match="gamma_cv"):
            estimate_expected_rounded_stay(
                n_samples=50,
                seed=340_001,
                env_config=replace(cfg, gamma_cv=0.0),
            )
        with pytest.raises(ValueError, match="gamma_alpha"):
            estimate_expected_rounded_stay(
                n_samples=50,
                seed=340_001,
                env_config=replace(cfg, gamma_alpha=-1.0),
            )
        with pytest.raises(ValueError, match="inconsistent"):
            estimate_expected_rounded_stay(
                n_samples=50,
                seed=340_001,
                env_config=replace(cfg, gamma_alpha=5.0),
            )


class TestApprovedScaleEstimatorSmoke:
    """Bounded smoke verification of the approved N=1,000,000, seed=340001 estimator call."""

    def test_approved_one_million_sample_smoke_uses_default_params_without_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Exercise the default signature (n_samples=1_000_000, seed=340_001) while keeping
        # unit-test runtime bounded via mocked sampler draws matching exact M1 contracts.
        observed_calls: dict[str, int] = {}

        def _fast_classes(n: int, rng: np.random.Generator, class_probs=(0.2, 0.3, 0.5)):
            observed_calls["n_requested"] = n
            idx = int(rng.integers(0, 3))
            cls_map = (PatientClass.CRITICAL, PatientClass.URGENT, PatientClass.STANDARD)
            # Yield exact length n cleanly without invoking 1M Gamma calls in unit test suite
            c = cls_map[idx]
            return [c] * n

        def _fast_stay(patient_class: PatientClass, rng: np.random.Generator, mu_k, alpha: float) -> int:
            return 41

        monkeypatch.setattr("medialloc.evaluation.calibrate.sample_patient_classes", _fast_classes)
        monkeypatch.setattr("medialloc.evaluation.calibrate.sample_stay_hours", _fast_stay)

        res = estimate_expected_rounded_stay()
        assert observed_calls["n_requested"] == 1_000_000
        assert res["n_samples"] == 1_000_000
        assert res["estimator_seed"] == 340_001
        assert sum(res["class_counts"].values()) == 1_000_000
        assert res["overall_mean_rounded_stay_hours"] == pytest.approx(41.0, abs=1e-12)
        assert res["overall_sample_std_hours"] == pytest.approx(0.0, abs=1e-12)
