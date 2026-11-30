"""
Tests for Phase 3 calibration CLI, strict seed-isolation gate, 120-episode runner,
metric aggregation, ratio-preserving hazard tuning, and fail-closed freeze record.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from medialloc import make_env
from medialloc.config_loader import (
    EnvironmentConfig,
    load_environment_config,
    load_scenarios_config,
)
from medialloc.evaluation import calibrate as cal_mod
from medialloc.evaluation.calibrate import (
    CalibrationGateError,
    DEFAULT_E_S_ESTIMATOR_SEED,
    aggregate_calibration_results,
    build_argument_parser,
    derive_training_seed_schedule,
    generate_calibration_manifest,
    main as calibrate_main,
    resolve_training_seed_inventory,
    run_calibration_episodes,
    run_calibration_pipeline,
    scale_p0_k_preserving_ratios,
    validate_calibration_gate,
    validate_calibration_manifest_design,
    write_freeze_record,
)
from medialloc.training._common import collect_calibration_seeds, export_training_seed_inventory


_TEST_INITIAL_P0_K: dict[str, float] = {
    "critical": 0.020,
    "urgent": 0.010,
    "standard": 0.005,
}
_TEST_T_HAZ_K: dict[str, float] = {
    "critical": 12.0,
    "urgent": 24.0,
    "standard": 48.0,
}


def _build_test_environment_config() -> EnvironmentConfig:
    """Return an isolated README baseline config decoupled from live production YAML."""
    gamma_cv = 0.6
    return EnvironmentConfig(
        bed_capacities=(8, 9, 10, 11, 12),
        train_capacities=(8, 10, 12),
        heldout_capacities=(9, 11),
        burn_in_hours=168,
        measured_hours=336,
        gamma_cv=gamma_cv,
        gamma_alpha=1.0 / (gamma_cv**2),
        mu_k={"critical": 72.0, "urgent": 48.0, "standard": 24.0},
        E_S_rounded=41.301977,
        queue_norm_const=10.0,
        class_mix={"critical": 0.20, "urgent": 0.30, "standard": 0.50},
        class_weights={"critical": 3, "urgent": 2, "standard": 1},
        p0_k=dict(_TEST_INITIAL_P0_K),
        T_haz_k=dict(_TEST_T_HAZ_K),
        T_SLA_k={"critical": 2.0, "urgent": 6.0, "standard": 12.0},
    )


def _write_test_environment_yaml(path: Path) -> Path:
    """Write an isolated test environment YAML with explicit test-local initial p0_k."""
    cfg = _build_test_environment_config()
    path.write_text(
        "\n".join(
            [
                f"bed_capacities: {list(cfg.bed_capacities)}",
                f"train_capacities: {list(cfg.train_capacities)}",
                f"heldout_capacities: {list(cfg.heldout_capacities)}",
                f"burn_in_hours: {cfg.burn_in_hours}",
                f"measured_hours: {cfg.measured_hours}",
                f"gamma_cv: {cfg.gamma_cv}",
                "mu_k:",
                f"  critical: {cfg.mu_k['critical']}",
                f"  urgent: {cfg.mu_k['urgent']}",
                f"  standard: {cfg.mu_k['standard']}",
                f"E_S_rounded: {cfg.E_S_rounded}",
                f"queue_norm_const: {cfg.queue_norm_const}",
                "class_mix:",
                f"  critical: {cfg.class_mix['critical']}",
                f"  urgent: {cfg.class_mix['urgent']}",
                f"  standard: {cfg.class_mix['standard']}",
                "class_weights:",
                f"  critical: {cfg.class_weights['critical']}",
                f"  urgent: {cfg.class_weights['urgent']}",
                f"  standard: {cfg.class_weights['standard']}",
                "p0_k:",
                f"  critical: {cfg.p0_k['critical']}",
                f"  urgent: {cfg.p0_k['urgent']}",
                f"  standard: {cfg.p0_k['standard']}",
                "T_haz_k:",
                f"  critical: {cfg.T_haz_k['critical']}",
                f"  urgent: {cfg.T_haz_k['urgent']}",
                f"  standard: {cfg.T_haz_k['standard']}",
                "T_SLA_k:",
                f"  critical: {cfg.T_SLA_k['critical']}",
                f"  urgent: {cfg.T_SLA_k['urgent']}",
                f"  standard: {cfg.T_SLA_k['standard']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


class _MockCalibrationEnv(gym.Env):
    """Lightweight deterministic calibration env obeying M1 seed_role and cohort contracts."""

    def __init__(
        self,
        *,
        B: int = 10,
        rho: float = 1.0,
        seed_role: str | None = None,
        env_config: Any = None,
        base_rate: float | None = None,
        rate_scale: float = 5.0,
        emit_arrivals_by_class: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.B = int(B)
        self.rho = float(rho)
        self.seed_role = seed_role
        self.env_config = env_config if env_config is not None else _build_test_environment_config()
        self.base_rate = base_rate
        self.rate_scale = rate_scale
        self.emit_arrivals_by_class = emit_arrivals_by_class
        self.extra_kwargs = dict(kwargs)
        self._step_idx = 0
        self._reset_seed: int | None = None
        self.observation_space = gym.spaces.Box(low=0.0, high=3.0, shape=(13,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4)

    def action_masks(self) -> np.ndarray:
        if self._step_idx == 0:
            return np.array([True, False, False, True], dtype=bool)
        return np.array([False, False, False, True], dtype=bool)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self.seed_role != "calibration":
            raise ValueError(f"Expected seed_role='calibration', got {self.seed_role!r}")
        if seed is None or int(seed) == DEFAULT_E_S_ESTIMATOR_SEED:
            raise ValueError(f"Invalid calibration reset seed: {seed!r}")
        self._reset_seed = int(seed)
        self._step_idx = 0
        return np.zeros(13, dtype=np.float32), {"action_mask": self.action_masks()}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_idx += 1
        truncated = self._step_idx >= 2
        info: dict[str, Any] = {"action_mask": self.action_masks()}
        if truncated:
            # Deterministic class arrivals totaling 100 patients (20/30/50 split)
            arr_by_cls = {"critical": 20, "urgent": 30, "standard": 50}
            if self.base_rate is not None:
                eff_rate = self.base_rate
            else:
                # Tied monotonically to mean baseline p0_k so ratio-preserving scaling tests tune cleanly
                mean_p0 = sum(self.env_config.p0_k.values()) / 3.0
                eff_rate = min(1.0, max(0.0, mean_p0 * self.rate_scale + 0.01 * (self.rho - 1.0)))

            adv_c = int(round(arr_by_cls["critical"] * eff_rate))
            adv_u = int(round(arr_by_cls["urgent"] * eff_rate))
            adv_s = int(round(arr_by_cls["standard"] * eff_rate))
            cohort_counts: dict[str, Any] = {
                "measured_arrivals": 100,
                "adverse_by_class": {0: adv_c, 1: adv_u, 2: adv_s},
                "adherent_by_class": {0: 20 - adv_c, 1: 30 - adv_u, 2: 50 - adv_s},
                "breached_by_class": {0: adv_c, 1: adv_u, 2: adv_s},
                "right_censored_by_class": {0: 0, 1: 0, 2: 0},
            }
            if self.emit_arrivals_by_class:
                cohort_counts["arrivals_by_class"] = dict(arr_by_cls)
            info["cohort_counts"] = cohort_counts
        return np.zeros(13, dtype=np.float32), 0.0, False, truncated, info


def _write_approved_experiments_yaml(path: Path, budgets: tuple[int | None, int | None, int | None]) -> Path:
    b1, b2, b3 = budgets
    fmt = lambda v: "null" if v is None else str(int(v))
    path.write_text(
        "\n".join(
            [
                "wave1_training_run_seeds: [42, 123, 7]",
                "wave2_training_run_seeds: [42, 123, 7]",
                "wave3_training_run_seeds: [42, 123, 7]",
                f"episode_budget_wave1: {fmt(b1)}",
                f"episode_budget_wave2: {fmt(b2)}",
                f"episode_budget_wave3: {fmt(b3)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    src_dir = str(Path("src").resolve())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    return env


# ==============================================================================
# 1. CLI Execution & Invalid Argument Tests
# ==============================================================================


class TestCalibrationCLI:
    """Verify `python -m medialloc.evaluation.calibrate` CLI execution, errors, and warnings."""

    def test_module_cli_help_executes_without_runpy_warning(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "medialloc.evaluation.calibrate", "--help"],
            capture_output=True,
            text=True,
            env=_subprocess_env(),
            check=False,
        )
        assert proc.returncode == 0
        assert "--output" in proc.stdout
        assert "--calibration-report" in proc.stdout
        assert "--training-seeds" in proc.stdout
        assert "RuntimeWarning" not in proc.stderr

    @pytest.mark.parametrize(
        "bad_args",
        [
            ["--max-tune-iterations", "-1"],
            ["--estimator-samples", "0"],
            ["--e-s-rounded-override", "0"],
            ["--e-s-rounded-override", "-1.0"],
            ["--reward", "R9"],
        ],
    )
    def test_cli_rejects_invalid_arguments_nonzero(self, bad_args: list[str]) -> None:
        parser = build_argument_parser()
        assert parser is not None
        with pytest.raises(SystemExit) as exc_info:
            calibrate_main(bad_args)
        assert exc_info.value.code != 0

    def test_module_cli_blocks_when_repo_training_inventory_and_budgets_absent(
        self, tmp_path: Path
    ) -> None:
        exp_cfg = _write_approved_experiments_yaml(
            tmp_path / "experiments.yaml", (None, None, None)
        )
        freeze_out = tmp_path / "results" / "freeze_record.json"
        report_out = tmp_path / "results" / "calibration_report.json"
        manifest_out = tmp_path / "calibration_manifest.json"
        empty_logs = tmp_path / "empty_logs"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "medialloc.evaluation.calibrate",
                "--output",
                str(freeze_out),
                "--calibration-report",
                str(report_out),
                "--calibration-manifest",
                str(manifest_out),
                "--experiments-config",
                str(exp_cfg),
                "--log-dir",
                str(empty_logs),
            ],
            capture_output=True,
            text=True,
            env=_subprocess_env(),
            check=False,
        )
        assert proc.returncode == 1
        assert "CalibrationGateError" in proc.stderr
        assert "episode_budget_wave1" in proc.stderr
        assert "episode_budget_wave2" in proc.stderr
        assert "episode_budget_wave3" in proc.stderr
        assert not freeze_out.exists()
        assert not report_out.exists()
        assert not manifest_out.exists()

    def test_cli_main_succeeds_end_to_end_with_approved_schedule_and_mock_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exp_cfg = _write_approved_experiments_yaml(tmp_path / "experiments.yaml", (4, 4, 4))
        freeze_out = tmp_path / "results" / "freeze_record.json"
        report_out = tmp_path / "results" / "calibration_report.json"
        manifest_out = tmp_path / "data" / "calibration_manifest.json"

        monkeypatch.setattr(
            cal_mod,
            "run_calibration_episodes",
            lambda cal_manifest, **kw: _run_mock_episodes(
                cal_manifest, base_rate=0.10, **kw
            ),
        )

        test_sha = "0123456789abcdef0123456789abcdef01234567"
        exit_code = calibrate_main(
            [
                "--output",
                str(freeze_out),
                "--calibration-report",
                str(report_out),
                "--calibration-manifest",
                str(manifest_out),
                "--experiments-config",
                str(exp_cfg),
                "--frozen-commit-sha",
                test_sha,
                "--log-dir",
                str(tmp_path / "missing_logs"),
                "--estimator-samples",
                "1000",
            ]
        )
        assert exit_code == 0
        assert manifest_out.is_file()
        assert report_out.is_file()
        assert freeze_out.is_file()

        freeze_data = json.loads(freeze_out.read_text(encoding="utf-8"))
        assert freeze_data["freeze_certified"] is True
        assert freeze_data["seed_isolation"]["fully_isolated"] is True
        assert freeze_data["calibration_results"]["acceptance"]["passed"] is True


def _run_mock_episodes(
    cal_manifest: dict[str, Any],
    *,
    env_config: Any,
    base_rate: float | None = None,
    rate_scale: float = 5.0,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    return run_calibration_episodes(
        cal_manifest,
        env_config=env_config,
        env_factory=lambda **fkw: _MockCalibrationEnv(
            base_rate=base_rate, rate_scale=rate_scale, **fkw
        ),
    )


# ==============================================================================
# 2. Calibration Manifest Persistence & Design Validation
# ==============================================================================


class TestCalibrationManifestDesign:
    """Verify strict 120-episode calibration manifest validation and persistence."""

    def test_validates_approved_120_episode_design(self) -> None:
        manifest = generate_calibration_manifest()
        seeds = validate_calibration_manifest_design(manifest)
        assert len(seeds) == 120
        assert len(set(seeds)) == 120
        assert all(300_000 <= s <= 399_999 for s in seeds)
        assert DEFAULT_E_S_ESTIMATOR_SEED not in seeds

    def test_rejects_held_out_capacity_missing_reps_and_estimator_seed(self) -> None:
        base = generate_calibration_manifest()

        bad_cap = json.loads(json.dumps(base))
        bad_cap["scenarios"][0]["bed_capacity"] = 9
        with pytest.raises(CalibrationGateError, match="invalid capacity B=9"):
            validate_calibration_manifest_design(bad_cap)

        bad_rho = json.loads(json.dumps(base))
        bad_rho["scenarios"][0]["workload_rho"] = 0.9
        with pytest.raises(CalibrationGateError, match="invalid workload_rho=0.9"):
            validate_calibration_manifest_design(bad_rho)

        bad_seed = json.loads(json.dumps(base))
        bad_seed["scenarios"][5]["scenario_seed"] = DEFAULT_E_S_ESTIMATOR_SEED
        with pytest.raises(CalibrationGateError, match="340001"):
            validate_calibration_manifest_design(bad_seed)

        short_manifest = json.loads(json.dumps(base))
        short_manifest["scenarios"] = short_manifest["scenarios"][:-1]
        with pytest.raises(CalibrationGateError, match="must contain 120 scenarios"):
            validate_calibration_manifest_design(short_manifest)

    def test_gate_failure_does_not_persist_calibration_manifest(self, tmp_path: Path) -> None:
        exp_cfg = _write_approved_experiments_yaml(tmp_path / "experiments.yaml", (None, 5, 5))
        manifest_out = tmp_path / "calibration_manifest.json"
        with pytest.raises(CalibrationGateError, match="episode_budget_wave1"):
            run_calibration_pipeline(
                freeze_record_path=tmp_path / "freeze.json",
                calibration_report_path=tmp_path / "report.json",
                calibration_manifest_path=manifest_out,
                experiments_config_path=exp_cfg,
                log_dir=tmp_path / "no_logs",
            )
        assert not manifest_out.exists()


# ==============================================================================
# 3. Strict Seed Isolation & Training Inventory Gate Failures
# ==============================================================================


class TestSeedIsolationAndTrainingInventoryGate:
    """Verify training schedule derivation via EpisodeSeedStream and fail-closed gates."""

    @pytest.mark.parametrize(
        "budgets",
        [
            (None, None, None),
            (10, None, None),
            (10, 10, None),
        ],
    )
    def test_null_wave_budgets_keep_gate_blocked(
        self, tmp_path: Path, budgets: tuple[int | None, int | None, int | None]
    ) -> None:
        exp_cfg = _write_approved_experiments_yaml(tmp_path / "experiments.yaml", budgets)
        with pytest.raises(CalibrationGateError, match="Do not substitute `range\\(0, 100000\\)`"):
            derive_training_seed_schedule(experiments_config_path=exp_cfg)

        with pytest.raises(CalibrationGateError, match="No recorded training-episode seed logs"):
            validate_calibration_gate(
                experiments_config_path=exp_cfg,
                log_dir=tmp_path / "no_logs",
            )

    def test_episode_seed_stream_schedule_reproducible_and_disjoint(self, tmp_path: Path) -> None:
        exp_cfg = _write_approved_experiments_yaml(tmp_path / "experiments.yaml", (5, 3, 4))
        seeds_a, prov_a = derive_training_seed_schedule(experiments_config_path=exp_cfg)
        seeds_b, _ = derive_training_seed_schedule(experiments_config_path=exp_cfg)

        assert seeds_a == seeds_b
        assert len(seeds_a) > 0
        assert prov_a["source"] == "episode_seed_stream_schedule"
        assert all(0 <= s <= 99_999 for s in seeds_a)
        assert DEFAULT_E_S_ESTIMATOR_SEED not in seeds_a

        gate = validate_calibration_gate(
            experiments_config_path=exp_cfg,
            log_dir=tmp_path / "no_logs",
        )
        assert gate["isolation_report"].fully_isolated is True
        assert gate["training_seeds"] == seeds_a

    def test_accepts_logged_seed_inventory_and_rejects_bad_inventories(self, tmp_path: Path) -> None:
        log_dir = tmp_path / "logs"
        export_training_seed_inventory([11, 22, 33, 44], log_dir / "run_seed_inventory.json")

        resolved, prov = resolve_training_seed_inventory(log_dir=log_dir)
        assert resolved == [11, 22, 33, 44]
        assert prov["source"] == "training_logs"

        bad_bool_file = tmp_path / "bool_seeds.json"
        bad_bool_file.write_text(json.dumps({"seeds": [True, 10]}), encoding="utf-8")
        with pytest.raises(ValueError, match="booleans rejected"):
            resolve_training_seed_inventory(training_seeds_path=bad_bool_file)

        out_of_tier_file = tmp_path / "out_of_tier.json"
        out_of_tier_file.write_text(json.dumps({"seeds": [100_005]}), encoding="utf-8")
        with pytest.raises(CalibrationGateError, match="outside configured training range"):
            resolve_training_seed_inventory(training_seeds_path=out_of_tier_file)

    def test_rejects_validation_seed_collision_in_strict_gate(self, tmp_path: Path) -> None:
        bad_val = {
            "manifest_id": "bad_val",
            "scenarios": [
                {
                    "scenario_id": "v1",
                    "bed_capacity": 10,
                    "workload_rho": 1.0,
                    "scenario_seed": 300_001,  # overlaps calibration manifest
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        val_path = tmp_path / "val.json"
        val_path.write_text(json.dumps(bad_val), encoding="utf-8")
        exp_cfg = _write_approved_experiments_yaml(tmp_path / "experiments.yaml", (2, 2, 2))

        with pytest.raises(CalibrationGateError, match="outside configured range"):
            validate_calibration_gate(
                validation_manifest_path=val_path,
                experiments_config_path=exp_cfg,
                log_dir=tmp_path / "no_logs",
            )


# ==============================================================================
# 4. Calibration Runner & Environment Contract Tests
# ==============================================================================


class TestCalibrationRunner:
    """Verify calibration runner uses `seed_role='calibration'` cleanly without `manifest_path`."""

    def test_runner_never_passes_manifest_path_and_resets_with_scenario_seed(self) -> None:
        env_cfg = load_environment_config()
        sc_cfg = load_scenarios_config()
        manifest = generate_calibration_manifest()
        mini_manifest = {
            "manifest_id": "mini_cal",
            "scenarios": manifest["scenarios"][:3],
        }

        observed_calls: list[dict[str, Any]] = []
        created_envs: list[_MockCalibrationEnv] = []

        def spy_factory(**kwargs: Any) -> _MockCalibrationEnv:
            assert "manifest_path" not in kwargs
            observed_calls.append(dict(kwargs))
            env = _MockCalibrationEnv(base_rate=0.10, **kwargs)
            created_envs.append(env)
            return env

        records = run_calibration_episodes(
            mini_manifest,
            env_config=env_cfg,
            scenarios_config=sc_cfg,
            env_factory=spy_factory,
        )
        assert len(records) == 3
        assert len(observed_calls) == 3
        for sc, call_kw, env in zip(mini_manifest["scenarios"], observed_calls, created_envs):
            assert call_kw["seed_role"] == "calibration"
            assert call_kw["B"] == sc["bed_capacity"]
            assert call_kw["rho"] == sc["workload_rho"]
            assert env._reset_seed == sc["scenario_seed"]

    def test_live_icu_environment_calibration_episode_ledger_cross_check(self) -> None:
        env_cfg = load_environment_config()
        sc_cfg = load_scenarios_config()
        single_cal = {
            "manifest_id": "single_live_cal",
            "scenarios": [generate_calibration_manifest()["scenarios"][0]],
        }
        records = run_calibration_episodes(
            single_cal,
            env_config=env_cfg,
            scenarios_config=sc_cfg,
            env_factory=make_env,
        )
        assert len(records) == 1
        rec = records[0]
        assert rec["measured_arrivals"] > 0
        assert sum(rec["arrivals_by_class"].values()) == rec["measured_arrivals"]
        assert sum(rec["adverse_by_class"].values()) == rec["adverse_events"]
        assert 0.0 <= rec["adverse_rate"] <= 1.0
        assert rec["war"] >= 0.0

    def test_runner_fails_closed_when_env_lacks_cohort_telemetry(self) -> None:
        class _SilentEnv(gym.Env):
            def __init__(self, **_: Any) -> None:
                self.observation_space = gym.spaces.Box(low=0.0, high=3.0, shape=(13,), dtype=np.float32)
                self.action_space = gym.spaces.Discrete(4)

            def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
                return np.zeros(13, dtype=np.float32), {"action_mask": np.array([False, False, False, True])}

            def step(self, action: int):
                return np.zeros(13, dtype=np.float32), 0.0, False, True, {"action_mask": np.array([False, False, False, True])}

        env_cfg = load_environment_config()
        mini = {"manifest_id": "m", "scenarios": [generate_calibration_manifest()["scenarios"][0]]}
        with pytest.raises(CalibrationGateError, match="without patient ledger"):
            run_calibration_episodes(mini, env_config=env_cfg, env_factory=_SilentEnv)


# ==============================================================================
# 5. Metric Aggregation, Acceptance Criteria & Ratio-Preserving Tuning Tests
# ==============================================================================


class TestMetricAggregationAndTuning:
    """Verify exact pooled/per-cell/per-class metrics, [5%, 15%] acceptance, and p0_k tuning."""

    def test_pooled_aggregation_weights_by_arrivals_and_tracks_all_12_cells(self) -> None:
        env_cfg = load_environment_config()
        manifest = generate_calibration_manifest()
        episodes = run_calibration_episodes(
            manifest,
            env_config=env_cfg,
            env_factory=lambda **kw: _MockCalibrationEnv(base_rate=0.10, **kw),
        )
        agg = aggregate_calibration_results(episodes, env_config=env_cfg)
        assert agg["episode_count"] == 120
        assert len(agg["cells"]) == 12
        assert all(c["episode_count"] == 10 for c in agg["cells"])
        pooled = agg["pooled_rho_ge_1"]
        assert pooled["episode_count"] == 120
        assert pooled["measured_arrivals"] == 12_000
        assert pooled["adverse_events"] == 1_200
        assert pooled["adverse_rate"] == pytest.approx(0.10)
        assert pooled["adverse_rate_pct"] == pytest.approx(10.0)
        # weights 3*240 + 2*360 + 1*600 = 2040 / 12000 = 0.17
        assert pooled["war"] == pytest.approx(0.17)
        assert agg["acceptance"]["passed"] is True

    @pytest.mark.parametrize(
        "rate,expected_pass",
        [(0.04, False), (0.05, True), (0.10, True), (0.15, True), (0.16, False)],
    )
    def test_acceptance_boundary_thresholds(self, rate: float, expected_pass: bool) -> None:
        env_cfg = load_environment_config()
        manifest = generate_calibration_manifest()
        episodes = run_calibration_episodes(
            manifest,
            env_config=env_cfg,
            env_factory=lambda **kw: _MockCalibrationEnv(base_rate=rate, **kw),
        )
        agg = aggregate_calibration_results(episodes, env_config=env_cfg)
        assert agg["acceptance"]["passed"] is expected_pass

    @pytest.mark.parametrize("rate_scale", [1.5, 25.0])
    def test_auto_tuning_scales_only_p0_k_and_preserves_ratios_and_t_haz(
        self, tmp_path: Path, rate_scale: float
    ) -> None:
        env_cfg = _write_test_environment_yaml(tmp_path / "environment.yaml")
        base_cfg = load_environment_config(env_cfg)
        exp_cfg = _write_approved_experiments_yaml(tmp_path / "experiments.yaml", (3, 3, 3))
        result = run_calibration_pipeline(
            freeze_record_path=tmp_path / "freeze_record.json",
            calibration_report_path=tmp_path / "calibration_report.json",
            calibration_manifest_path=tmp_path / "calibration_manifest.json",
            env_config_path=env_cfg,
            experiments_config_path=exp_cfg,
            frozen_integration_commit_sha="0123456789abcdef0123456789abcdef01234567",
            log_dir=tmp_path / "no_logs",
            env_factory=lambda **kw: _MockCalibrationEnv(rate_scale=rate_scale, **kw),
            auto_tune=True,
            max_tune_iterations=5,
            estimator_samples=1000,
        )
        report = result["calibration_report"]
        params = report["parameters"]
        assert params["adjustment_applied"] is True
        assert len(report["tuning_history"]) >= 2
        assert params["T_haz_k"] == base_cfg.T_haz_k

        init_p0 = params["initial_p0_k"]
        cal_p0 = params["calibrated_p0_k"]
        assert cal_p0["critical"] / cal_p0["urgent"] == pytest.approx(
            init_p0["critical"] / init_p0["urgent"], rel=1e-12
        )
        assert cal_p0["urgent"] / cal_p0["standard"] == pytest.approx(
            init_p0["urgent"] / init_p0["standard"], rel=1e-12
        )
        assert 0.05 <= report["pooled_rho_ge_1"]["adverse_rate"] <= 0.15
        assert result["freeze_record"]["freeze_certified"] is True

    def test_scale_p0_k_rejects_excessive_multiplier(self) -> None:
        with pytest.raises(ValueError, match="must lie in \\(0.0, 1.0\\]"):
            scale_p0_k_preserving_ratios(
                {"critical": 0.02, "urgent": 0.01, "standard": 0.005}, 60.0
            )


# ==============================================================================
# 6. Freeze Record Fail-Closed Behavior
# ==============================================================================


class TestFreezeRecordFailClosed:
    """Verify `freeze_record.json` is never created unless every gate succeeds."""

    def test_failed_acceptance_writes_failed_report_and_blocks_freeze_record(
        self, tmp_path: Path
    ) -> None:
        exp_cfg = _write_approved_experiments_yaml(tmp_path / "experiments.yaml", (3, 3, 3))
        freeze_path = tmp_path / "freeze_record.json"
        report_path = tmp_path / "calibration_report.json"

        with pytest.raises(CalibrationGateError, match="acceptance criterion failed"):
            run_calibration_pipeline(
                freeze_record_path=freeze_path,
                calibration_report_path=report_path,
                calibration_manifest_path=tmp_path / "calibration_manifest.json",
                experiments_config_path=exp_cfg,
                log_dir=tmp_path / "no_logs",
                env_factory=lambda **kw: _MockCalibrationEnv(base_rate=0.02, **kw),
                auto_tune=False,
                estimator_samples=1000,
            )

        assert report_path.is_file()
        failed_report = json.loads(report_path.read_text(encoding="utf-8"))
        assert failed_report["status"] == "failed"
        assert failed_report["acceptance"]["passed"] is False
        assert not freeze_path.exists()

    def test_write_freeze_record_rejects_incomplete_or_unisolated_reports(
        self, tmp_path: Path
    ) -> None:
        env_cfg = load_environment_config()
        cal_manifest = tmp_path / "cal_manifest.json"
        cal_report = tmp_path / "cal_report.json"
        cal_manifest.write_text("{}", encoding="utf-8")
        cal_report.write_text("{}", encoding="utf-8")

        base_report = {
            "calibration_manifest_id": "calibration_manifest_v1",
            "calibration_seeds": list(range(300_001, 300_121)),
            "episodes": [{"id": i} for i in range(119)],  # missing 1 episode
            "seed_isolation": {"fully_isolated": True},
            "acceptance": {"passed": True},
            "parameters": {
                "E_S_rounded": env_cfg.E_S_rounded,
                "T_haz_k": dict(env_cfg.T_haz_k),
                "initial_p0_k": dict(env_cfg.p0_k),
                "calibrated_p0_k": dict(env_cfg.p0_k),
                "adjustment_applied": False,
            },
            "e_s_rounded_estimator": {},
            "seed_ranges": {},
            "training_seed_provenance": {},
            "pooled_rho_ge_1": {},
            "cells": [],
            "tuning_history": [],
        }

        with pytest.raises(CalibrationGateError, match="expected 120 completed episodes"):
            write_freeze_record(
                tmp_path / "freeze.json",
                report=base_report,
                calibration_report_path=cal_report,
                calibration_manifest_path=cal_manifest,
                validation_manifest_path="data/scenario_manifests/validation_manifest.json",
                test_manifest_path="data/scenario_manifests/test_manifest.json",
                env_config_path="configs/environment.yaml",
                scenarios_config_path="configs/scenarios.yaml",
                rewards_config_path="configs/rewards.yaml",
                experiments_config_path="configs/experiments.yaml",
                frozen_integration_commit_sha="0123456789abcdef0123456789abcdef01234567",
                env_config=env_cfg,
            )

        base_report["episodes"] = [{"id": i} for i in range(120)]
        base_report["seed_isolation"] = {"fully_isolated": False}
        with pytest.raises(CalibrationGateError, match="fully_isolated=True"):
            write_freeze_record(
                tmp_path / "freeze.json",
                report=base_report,
                calibration_report_path=cal_report,
                calibration_manifest_path=cal_manifest,
                validation_manifest_path="data/scenario_manifests/validation_manifest.json",
                test_manifest_path="data/scenario_manifests/test_manifest.json",
                env_config_path="configs/environment.yaml",
                scenarios_config_path="configs/scenarios.yaml",
                rewards_config_path="configs/rewards.yaml",
                experiments_config_path="configs/experiments.yaml",
                frozen_integration_commit_sha="0123456789abcdef0123456789abcdef01234567",
                env_config=env_cfg,
            )

    def test_freeze_record_seeds_discovered_by_collect_calibration_seeds(
        self, tmp_path: Path
    ) -> None:
        exp_cfg = _write_approved_experiments_yaml(tmp_path / "experiments.yaml", (2, 2, 2))
        freeze_path = tmp_path / "freeze_record.json"
        report_path = tmp_path / "calibration_report.json"

        res = run_calibration_pipeline(
            freeze_record_path=freeze_path,
            calibration_report_path=report_path,
            calibration_manifest_path=tmp_path / "cal_manifest.json",
            experiments_config_path=exp_cfg,
            frozen_integration_commit_sha="0123456789abcdef0123456789abcdef01234567",
            log_dir=tmp_path / "no_logs",
            env_factory=lambda **kw: _MockCalibrationEnv(base_rate=0.10, **kw),
            estimator_samples=1000,
        )
        discovered = sorted(collect_calibration_seeds(freeze_path, report_path))
        assert len(discovered) == 120
        assert discovered == res["freeze_record"]["calibration_seeds"]
        assert DEFAULT_E_S_ESTIMATOR_SEED not in discovered


class TestFreezeRecordIntegrityContract:
    """Unit tests for freeze-record SHA, source-hash, and config-hash fail-closed rules."""

    @staticmethod
    def _build_valid_report(env_cfg: Any) -> dict[str, Any]:
        return {
            "calibration_manifest_id": "calibration_manifest_v1",
            "calibration_seeds": list(range(300_001, 300_121)),
            "episodes": [{"id": i} for i in range(120)],
            "seed_isolation": {"fully_isolated": True},
            "acceptance": {"passed": True},
            "parameters": {
                "E_S_rounded": env_cfg.E_S_rounded,
                "T_haz_k": dict(env_cfg.T_haz_k),
                "initial_p0_k": dict(env_cfg.p0_k),
                "calibrated_p0_k": dict(env_cfg.p0_k),
                "adjustment_applied": False,
            },
            "e_s_rounded_estimator": {},
            "seed_ranges": {},
            "training_seed_provenance": {},
            "pooled_rho_ge_1": {},
            "cells": [],
            "tuning_history": [],
        }

    @staticmethod
    def _create_fixture_files(tmp_path: Path) -> dict[str, Any]:
        source_root = tmp_path / "repo"
        source_files = [
            "src/medialloc/environment.py",
            "src/medialloc/hazards.py",
            "src/medialloc/arrivals.py",
            "src/medialloc/patients.py",
            "src/medialloc/observations.py",
            "src/medialloc/action_masks.py",
            "src/medialloc/rewards.py",
        ]
        for rel in source_files:
            p = source_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"# fixture content for {rel}\n", encoding="utf-8")

        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        env_cfg_p = cfg_dir / "environment.yaml"
        sc_cfg_p = cfg_dir / "scenarios.yaml"
        rew_cfg_p = cfg_dir / "rewards.yaml"
        exp_cfg_p = cfg_dir / "experiments.yaml"
        env_cfg_p.write_text("env: 1\n", encoding="utf-8")
        sc_cfg_p.write_text("scenarios: 1\n", encoding="utf-8")
        rew_cfg_p.write_text("rewards: R1\n", encoding="utf-8")
        exp_cfg_p.write_text("experiments: approved\n", encoding="utf-8")

        val_m = tmp_path / "val_manifest.json"
        test_m = tmp_path / "test_manifest.json"
        cal_m = tmp_path / "cal_manifest.json"
        cal_r = tmp_path / "cal_report.json"
        val_m.write_text('{"manifest_id": "val"}\n', encoding="utf-8")
        test_m.write_text('{"manifest_id": "test"}\n', encoding="utf-8")
        cal_m.write_text('{"manifest_id": "cal"}\n', encoding="utf-8")
        cal_r.write_text('{"status": "passed"}\n', encoding="utf-8")

        return {
            "source_root": source_root,
            "source_files": source_files,
            "env_cfg": env_cfg_p,
            "sc_cfg": sc_cfg_p,
            "rew_cfg": rew_cfg_p,
            "exp_cfg": exp_cfg_p,
            "val_m": val_m,
            "test_m": test_m,
            "cal_m": cal_m,
            "cal_r": cal_r,
        }

    def test_valid_freeze_record_records_sha_and_all_hashes(self, tmp_path: Path) -> None:
        env_cfg = load_environment_config()
        fx = self._create_fixture_files(tmp_path)
        freeze_path = tmp_path / "freeze_record.json"
        commit_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"

        payload = write_freeze_record(
            freeze_path,
            report=self._build_valid_report(env_cfg),
            calibration_report_path=fx["cal_r"],
            calibration_manifest_path=fx["cal_m"],
            validation_manifest_path=fx["val_m"],
            test_manifest_path=fx["test_m"],
            env_config_path=fx["env_cfg"],
            scenarios_config_path=fx["sc_cfg"],
            rewards_config_path=fx["rew_cfg"],
            experiments_config_path=fx["exp_cfg"],
            frozen_integration_commit_sha=commit_sha,
            env_config=env_cfg,
            source_root=fx["source_root"],
        )

        assert payload["freeze_certified"] is True
        assert payload["frozen_integration_commit_sha"] == commit_sha
        assert set(payload["source_hashes"].keys()) == set(fx["source_files"])
        for rel in fx["source_files"]:
            expected = hashlib.sha256((fx["source_root"] / rel).read_bytes()).hexdigest()
            assert payload["source_hashes"][rel] == expected

        expected_rew = hashlib.sha256(fx["rew_cfg"].read_bytes()).hexdigest()
        expected_exp = hashlib.sha256(fx["exp_cfg"].read_bytes()).hexdigest()
        assert payload["artifact_hashes"]["rewards_config_sha256"] == expected_rew
        assert payload["artifact_hashes"]["experiments_config_sha256"] == expected_exp
        assert freeze_path.is_file()

    @pytest.mark.parametrize(
        "bad_sha",
        [
            "",
            "abc1234",
            "g" * 40,
            "a" * 39,
            "a" * 41,
            None,
        ],
    )
    def test_invalid_commit_sha_is_rejected_without_writing_freeze_record(
        self, tmp_path: Path, bad_sha: Any
    ) -> None:
        env_cfg = load_environment_config()
        fx = self._create_fixture_files(tmp_path)
        freeze_path = tmp_path / "freeze_record.json"

        with pytest.raises(CalibrationGateError, match="40-character hexadecimal"):
            write_freeze_record(
                freeze_path,
                report=self._build_valid_report(env_cfg),
                calibration_report_path=fx["cal_r"],
                calibration_manifest_path=fx["cal_m"],
                validation_manifest_path=fx["val_m"],
                test_manifest_path=fx["test_m"],
                env_config_path=fx["env_cfg"],
                scenarios_config_path=fx["sc_cfg"],
                rewards_config_path=fx["rew_cfg"],
                experiments_config_path=fx["exp_cfg"],
                frozen_integration_commit_sha=bad_sha,
                env_config=env_cfg,
                source_root=fx["source_root"],
            )
        assert not freeze_path.exists()

    def test_missing_source_file_is_rejected_fail_closed(self, tmp_path: Path) -> None:
        env_cfg = load_environment_config()
        fx = self._create_fixture_files(tmp_path)
        (fx["source_root"] / "src/medialloc/rewards.py").unlink()
        freeze_path = tmp_path / "freeze_record.json"

        with pytest.raises(CalibrationGateError, match="missing"):
            write_freeze_record(
                freeze_path,
                report=self._build_valid_report(env_cfg),
                calibration_report_path=fx["cal_r"],
                calibration_manifest_path=fx["cal_m"],
                validation_manifest_path=fx["val_m"],
                test_manifest_path=fx["test_m"],
                env_config_path=fx["env_cfg"],
                scenarios_config_path=fx["sc_cfg"],
                rewards_config_path=fx["rew_cfg"],
                experiments_config_path=fx["exp_cfg"],
                frozen_integration_commit_sha="a" * 40,
                env_config=env_cfg,
                source_root=fx["source_root"],
            )
        assert not freeze_path.exists()

    def test_missing_rewards_or_experiments_config_is_rejected(self, tmp_path: Path) -> None:
        env_cfg = load_environment_config()
        fx = self._create_fixture_files(tmp_path)
        freeze_path = tmp_path / "freeze_record.json"

        fx["rew_cfg"].unlink()
        with pytest.raises(CalibrationGateError, match="missing"):
            write_freeze_record(
                freeze_path,
                report=self._build_valid_report(env_cfg),
                calibration_report_path=fx["cal_r"],
                calibration_manifest_path=fx["cal_m"],
                validation_manifest_path=fx["val_m"],
                test_manifest_path=fx["test_m"],
                env_config_path=fx["env_cfg"],
                scenarios_config_path=fx["sc_cfg"],
                rewards_config_path=fx["rew_cfg"],
                experiments_config_path=fx["exp_cfg"],
                frozen_integration_commit_sha="a" * 40,
                env_config=env_cfg,
                source_root=fx["source_root"],
            )
        assert not freeze_path.exists()

        fx["rew_cfg"].write_text("rewards: R1\n", encoding="utf-8")
        fx["exp_cfg"].unlink()
        with pytest.raises(CalibrationGateError, match="missing"):
            write_freeze_record(
                freeze_path,
                report=self._build_valid_report(env_cfg),
                calibration_report_path=fx["cal_r"],
                calibration_manifest_path=fx["cal_m"],
                validation_manifest_path=fx["val_m"],
                test_manifest_path=fx["test_m"],
                env_config_path=fx["env_cfg"],
                scenarios_config_path=fx["sc_cfg"],
                rewards_config_path=fx["rew_cfg"],
                experiments_config_path=fx["exp_cfg"],
                frozen_integration_commit_sha="a" * 40,
                env_config=env_cfg,
                source_root=fx["source_root"],
            )
        assert not freeze_path.exists()

    def test_unreadable_required_file_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_cfg = load_environment_config()
        fx = self._create_fixture_files(tmp_path)
        freeze_path = tmp_path / "freeze_record.json"
        orig_open = Path.open

        def _failing_open(self_path: Path, *args: Any, **kwargs: Any):
            if self_path.name == "hazards.py":
                raise PermissionError("simulated unreadable file")
            return orig_open(self_path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", _failing_open)
        with pytest.raises(CalibrationGateError, match="unreadable"):
            write_freeze_record(
                freeze_path,
                report=self._build_valid_report(env_cfg),
                calibration_report_path=fx["cal_r"],
                calibration_manifest_path=fx["cal_m"],
                validation_manifest_path=fx["val_m"],
                test_manifest_path=fx["test_m"],
                env_config_path=fx["env_cfg"],
                scenarios_config_path=fx["sc_cfg"],
                rewards_config_path=fx["rew_cfg"],
                experiments_config_path=fx["exp_cfg"],
                frozen_integration_commit_sha="a" * 40,
                env_config=env_cfg,
                source_root=fx["source_root"],
            )
        assert not freeze_path.exists()

    def test_failed_acceptance_still_blocks_freeze_even_with_valid_hashes(
        self, tmp_path: Path
    ) -> None:
        env_cfg = load_environment_config()
        fx = self._create_fixture_files(tmp_path)
        freeze_path = tmp_path / "freeze_record.json"
        bad_report = self._build_valid_report(env_cfg)
        bad_report["acceptance"] = {"passed": False}

        with pytest.raises(CalibrationGateError, match="acceptance criteria"):
            write_freeze_record(
                freeze_path,
                report=bad_report,
                calibration_report_path=fx["cal_r"],
                calibration_manifest_path=fx["cal_m"],
                validation_manifest_path=fx["val_m"],
                test_manifest_path=fx["test_m"],
                env_config_path=fx["env_cfg"],
                scenarios_config_path=fx["sc_cfg"],
                rewards_config_path=fx["rew_cfg"],
                experiments_config_path=fx["exp_cfg"],
                frozen_integration_commit_sha="a" * 40,
                env_config=env_cfg,
                source_root=fx["source_root"],
            )
        assert not freeze_path.exists()


class TestAdditionalPipelineEdgeCases:
    """Verify lazy package exports, weighted-by-arrivals pooling, ledger cross-check, and CLI bad paths."""

    def test_evaluation_package_namespace_avoids_eager_import_and_preserves_submodule_identity(
        self,
    ) -> None:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib, sys, medialloc.evaluation as pkg; "
                    "assert getattr(pkg, '__file__', None) is None; "
                    "assert 'medialloc.evaluation.calibrate' not in sys.modules; "
                    "sub = importlib.import_module('medialloc.evaluation.calibrate'); "
                    "assert sub.validate_manifest_schema.__name__ == 'validate_manifest_schema'"
                ),
            ],
            capture_output=True,
            text=True,
            env=_subprocess_env(),
            check=False,
        )
        assert probe.returncode == 0, probe.stderr

        import medialloc.evaluation as eval_pkg
        from medialloc.evaluation import calibrate as direct_cal

        assert getattr(eval_pkg, "__file__", None) is None
        assert direct_cal.validate_manifest_schema is cal_mod.validate_manifest_schema
        assert direct_cal.validate_manifest_disjointness is cal_mod.validate_manifest_disjointness
        assert direct_cal.generate_scenario_manifests is cal_mod.generate_scenario_manifests

    def test_cli_nonexistent_training_seeds_file_exits_nonzero(self, tmp_path: Path) -> None:
        code = calibrate_main(
            [
                "--output",
                str(tmp_path / "freeze.json"),
                "--training-seeds",
                str(tmp_path / "does_not_exist.json"),
            ]
        )
        assert code == 1
        assert not (tmp_path / "freeze.json").exists()

    def test_pooled_rate_weights_by_arrivals_across_unequal_episodes(self) -> None:
        env_cfg = load_environment_config()
        episodes = [
            {
                "scenario_id": "ep1",
                "bed_capacity": 8,
                "workload_rho": 1.0,
                "scenario_seed": 300001,
                "measured_arrivals": 100,
                "adverse_events": 20,  # 20%
                "weighted_adverse_burden": 40.0,
                "arrivals_by_class": {"critical": 20, "urgent": 30, "standard": 50},
                "adverse_by_class": {"critical": 5, "urgent": 10, "standard": 5},
            },
            {
                "scenario_id": "ep2",
                "bed_capacity": 8,
                "workload_rho": 1.0,
                "scenario_seed": 300002,
                "measured_arrivals": 300,
                "adverse_events": 20,  # 6.67%
                "weighted_adverse_burden": 40.0,
                "arrivals_by_class": {"critical": 60, "urgent": 90, "standard": 150},
                "adverse_by_class": {"critical": 5, "urgent": 10, "standard": 5},
            },
        ]
        agg = aggregate_calibration_results(episodes, env_config=env_cfg)
        pooled = agg["pooled_rho_ge_1"]
        # True pooled = 40 / 400 = 0.10 (NOT unweighted episode mean (0.20 + 0.0667)/2 = 0.1333)
        assert pooled["adverse_rate"] == pytest.approx(0.10)
        assert pooled["war"] == pytest.approx(80.0 / 400.0)
        assert agg["acceptance"]["passed"] is True

    def test_runner_rejects_ledger_vs_final_info_disagreement(self) -> None:
        from medialloc.patients import Patient, PatientClass

        class _MismatchEnv(gym.Env):
            def __init__(self, **_: Any) -> None:
                self.observation_space = gym.spaces.Box(low=0.0, high=3.0, shape=(13,), dtype=np.float32)
                self.action_space = gym.spaces.Discrete(4)

            def get_episode_patients(self):
                return [
                    Patient(
                        patient_id=1,
                        patient_class=PatientClass.CRITICAL,
                        arrival_hour=0,
                        waiting_time=0,
                        stay_hours=10,
                        elapsed_treatment=0,
                        is_admitted=True,
                        has_deteriorated=False,
                        sla_breached=False,
                        sla_newly_breached=False,
                        is_burn_in_patient=False,
                    )
                ]

            def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
                return np.zeros(13, dtype=np.float32), {"action_mask": np.array([False, False, False, True])}

            def step(self, action: int):
                return (
                    np.zeros(13, dtype=np.float32),
                    0.0,
                    False,
                    True,
                    {
                        "action_mask": np.array([False, False, False, True]),
                        "cohort_counts": {"measured_arrivals": 99, "adverse_by_class": {0: 0, 1: 0, 2: 0}},
                    },
                )

        env_cfg = load_environment_config()
        mini = {"manifest_id": "m", "scenarios": [generate_calibration_manifest()["scenarios"][0]]}
        with pytest.raises(CalibrationGateError, match="disagrees with final_info"):
            run_calibration_episodes(mini, env_config=env_cfg, env_factory=_MismatchEnv)
