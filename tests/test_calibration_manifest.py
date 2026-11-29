"""
Unit & contract tests for the Phase 3 deterministic calibration scenario manifest generator.
Specification: Master Blueprint v3.3.2 Sections 5.1, 9.2 and M1-approved calibration protocol:
  - Seed range [300000, 399999] (default allocation starts at 300001)
  - B in {8, 10, 12} (capacities {9, 11} strictly held out)
  - rho in {1.0, 1.1, 1.2, 1.3}
  - 10 repetitions per (B, rho) cell -> 120 scenarios
  - Burn-in 168h, measured horizon 336h
  - Estimator RNG seed 340001 excluded
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import pytest

from medialloc.evaluation.calibrate import (
    DEFAULT_CALIBRATION_CAPACITIES,
    DEFAULT_CALIBRATION_REPS_PER_CELL,
    DEFAULT_CALIBRATION_RHOS,
    DEFAULT_CALIBRATION_SEED_MAX,
    DEFAULT_CALIBRATION_SEED_MIN,
    DEFAULT_CALIBRATION_SEED_START,
    DEFAULT_E_S_ESTIMATOR_SEED,
    generate_calibration_manifest,
    validate_manifest_disjointness,
    validate_manifest_schema,
)


class TestCalibrationManifestProtocol:
    """Verify the 120-scenario calibration manifest structure, cells, and determinism."""

    def test_generates_exact_120_scenarios_with_10_per_cell_and_valid_schema(
        self, tmp_path: Path
    ) -> None:
        out_file = tmp_path / "calibration_manifest.json"
        val_before = Path("data/scenario_manifests/validation_manifest.json").read_text(
            encoding="utf-8"
        )
        test_before = Path("data/scenario_manifests/test_manifest.json").read_text(
            encoding="utf-8"
        )

        manifest = generate_calibration_manifest(output_path=out_file)

        assert out_file.is_file()
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        assert loaded == manifest

        assert manifest["manifest_id"] == "calibration_manifest_v1"
        assert validate_manifest_schema(manifest) is True

        scenarios = manifest["scenarios"]
        assert len(scenarios) == 120

        # Exact capacity/rho sets and cell counts
        assert {sc["bed_capacity"] for sc in scenarios} == {8, 10, 12}
        assert 9 not in {sc["bed_capacity"] for sc in scenarios}
        assert 11 not in {sc["bed_capacity"] for sc in scenarios}
        assert {sc["workload_rho"] for sc in scenarios} == {1.0, 1.1, 1.2, 1.3}

        cell_counts = Counter((sc["bed_capacity"], sc["workload_rho"]) for sc in scenarios)
        expected_cells = [
            (b, r) for b in (8, 10, 12) for r in (1.0, 1.1, 1.2, 1.3)
        ]
        assert list(cell_counts.keys()) == expected_cells
        assert all(cell_counts[cell] == 10 for cell in expected_cells)

        # Preserve approved B outer / rho inner ordering block by block
        for idx, sc in enumerate(scenarios):
            b_idx = idx // (len(DEFAULT_CALIBRATION_RHOS) * DEFAULT_CALIBRATION_REPS_PER_CELL)
            rem = idx % (len(DEFAULT_CALIBRATION_RHOS) * DEFAULT_CALIBRATION_REPS_PER_CELL)
            r_idx = rem // DEFAULT_CALIBRATION_REPS_PER_CELL
            assert sc["bed_capacity"] == DEFAULT_CALIBRATION_CAPACITIES[b_idx]
            assert sc["workload_rho"] == DEFAULT_CALIBRATION_RHOS[r_idx]
            assert sc["burn_in_hours"] == 168
            assert sc["measured_hours"] == 336

        # Unique IDs and unique strict-int seeds inside [300000, 399999] excluding 340001
        ids = [sc["scenario_id"] for sc in scenarios]
        seeds = [sc["scenario_seed"] for sc in scenarios]
        assert len(set(ids)) == 120
        assert len(set(seeds)) == 120
        assert all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)
        assert all(300_000 <= s <= 399_999 for s in seeds)
        assert seeds == list(range(DEFAULT_CALIBRATION_SEED_START, DEFAULT_CALIBRATION_SEED_START + 120))
        assert 340_001 not in seeds
        assert DEFAULT_E_S_ESTIMATOR_SEED not in seeds

        # Disjoint against repository validation and test manifests
        val_data = json.loads(val_before)
        test_data = json.loads(test_before)
        report = validate_manifest_disjointness(
            val_data,
            test_data,
            training_seeds=[1, 2, 3],
            calibration_seeds=seeds,
            require_full_isolation=True,
        )
        assert report.fully_isolated is True

        # Repo validation & test manifests untouched
        assert (
            Path("data/scenario_manifests/validation_manifest.json").read_text(encoding="utf-8")
            == val_before
        )
        assert (
            Path("data/scenario_manifests/test_manifest.json").read_text(encoding="utf-8")
            == test_before
        )

    def test_deterministic_repeated_calls_and_skips_estimator_seed(self) -> None:
        m_a = generate_calibration_manifest()
        m_b = generate_calibration_manifest()
        assert m_a == m_b

        # Crossing 340001 skips 340001 rather than emitting it as a scenario seed
        m_cross = generate_calibration_manifest(seed_start=339_990)
        cross_seeds = [sc["scenario_seed"] for sc in m_cross["scenarios"]]
        assert len(cross_seeds) == 120
        assert len(set(cross_seeds)) == 120
        assert 340_001 not in cross_seeds
        assert 340_000 in cross_seeds and 340_002 in cross_seeds
        assert all(300_000 <= s <= 399_999 for s in cross_seeds)

        # Explicitly starting at 340001 still never emits 340001
        m_at_est = generate_calibration_manifest(seed_start=340_001)
        at_est_seeds = [sc["scenario_seed"] for sc in m_at_est["scenarios"]]
        assert 340_001 not in at_est_seeds
        assert at_est_seeds[0] == 340_002

    def test_supports_optional_scenarios_yaml_seed_bounds(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "scenarios.yaml"
        cfg_file.write_text(
            "calibration_seed_min: 310000\ncalibration_seed_max: 319999\n",
            encoding="utf-8",
        )
        manifest = generate_calibration_manifest(
            seed_start=310_001,
            scenarios_config_path=cfg_file,
        )
        seeds = [sc["scenario_seed"] for sc in manifest["scenarios"]]
        assert seeds[0] == 310_001 and seeds[-1] == 310_120
        assert all(310_000 <= s <= 319_999 for s in seeds)

        with pytest.raises(ValueError, match="must lie within calibration seed range"):
            generate_calibration_manifest(
                seed_start=300_001,
                scenarios_config_path=cfg_file,
            )


class TestCalibrationManifestValidationErrors:
    """Verify strict rejection of held-out capacities, invalid rho, bad reps, seed bounds, and overlaps."""

    @pytest.mark.parametrize(
        "bad_caps",
        [
            [8, 9, 10],         # 9 strictly held out
            [8, 10, 11, 12],    # 11 strictly held out
            [7, 8, 10],         # unsupported bed capacity
            [8, 10, 10],        # duplicate
            [True, 10, 12],     # bool masquerading as int
            [],                 # empty
            "8,10,12",          # wrong container
        ],
    )
    def test_rejects_invalid_and_heldout_capacities(self, bad_caps) -> None:
        with pytest.raises(ValueError):
            generate_calibration_manifest(capacities=bad_caps)

    @pytest.mark.parametrize(
        "bad_rhos",
        [
            [0.6, 1.0, 1.1],        # < 1.0 below calibration target
            [0.9, 1.2],             # < 1.0 below calibration target
            [0.0, 1.0],             # non-positive
            [-0.5, 1.0],            # negative
            [1.0, 1.4],             # > 1.3 max offered load
            [1.0, 1.1, 1.1],        # duplicate
            [1, 1.0],               # int/float duplicate
            [True, 1.0],            # bool
            [1.0, float("nan")],    # NaN
            [1.0, float("inf")],    # Inf
            [],                     # empty
        ],
    )
    def test_rejects_invalid_rho_values(self, bad_rhos) -> None:
        with pytest.raises(ValueError):
            generate_calibration_manifest(rho_values=bad_rhos)

    @pytest.mark.parametrize("bad_reps", [0, -1, -10, True, False, 10.0, "10", None])
    def test_rejects_invalid_repetitions(self, bad_reps) -> None:
        with pytest.raises(ValueError, match="scenarios_per_cell"):
            generate_calibration_manifest(scenarios_per_cell=bad_reps)

    def test_rejects_invalid_seed_bounds_and_capacity_exhaustion(self) -> None:
        with pytest.raises(ValueError, match="seed_min"):
            generate_calibration_manifest(seed_min=-1, seed_max=399_999)

        with pytest.raises(ValueError, match="seed_max"):
            generate_calibration_manifest(seed_min=350_000, seed_max=340_000)

        with pytest.raises(ValueError, match="seed_min"):
            generate_calibration_manifest(seed_min=True, seed_max=399_999)

        with pytest.raises(ValueError, match="calibration seed range"):
            generate_calibration_manifest(
                seed_start=299_999,
                seed_min=DEFAULT_CALIBRATION_SEED_MIN,
                seed_max=DEFAULT_CALIBRATION_SEED_MAX,
            )

        with pytest.raises(ValueError, match="Cannot allocate 120"):
            generate_calibration_manifest(
                seed_start=399_950,
                seed_min=DEFAULT_CALIBRATION_SEED_MIN,
                seed_max=DEFAULT_CALIBRATION_SEED_MAX,
            )

    def test_rejects_overlap_with_validation_or_test_manifests(self, tmp_path: Path) -> None:
        val_file = tmp_path / "val.json"
        test_file = tmp_path / "test.json"

        val_overlap = {
            "manifest_id": "val_tmp",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 300_005,  # collides with calibration range
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_clean = {
            "manifest_id": "test_tmp",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 200_001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        val_file.write_text(json.dumps(val_overlap), encoding="utf-8")
        test_file.write_text(json.dumps(test_clean), encoding="utf-8")

        with pytest.raises(ValueError, match="Validation manifest overlaps with calibration seeds"):
            generate_calibration_manifest(
                validation_manifest_path=val_file,
                test_manifest_path=test_file,
            )

        val_clean = {
            "manifest_id": "val_tmp",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 100_001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_overlap = {
            "manifest_id": "test_tmp",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 300_120,  # collides with last default calibration seed
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        val_file.write_text(json.dumps(val_clean), encoding="utf-8")
        test_file.write_text(json.dumps(test_overlap), encoding="utf-8")

        with pytest.raises(ValueError, match="Test manifest overlaps with calibration seeds"):
            generate_calibration_manifest(
                validation_manifest_path=val_file,
                test_manifest_path=test_file,
            )


class TestCustomExcludedSeedsAndSingleManifestValidation:
    """Regression tests for custom excluded_seeds generators and single-manifest schema validation."""

    def test_custom_excluded_seeds_one_pass_generator_skipped_and_consumed_once(self) -> None:
        class SinglePassSeedIterable:
            def __init__(self, items) -> None:
                self._items = list(items)
                self.iter_calls = 0

            def __iter__(self):
                self.iter_calls += 1
                if self.iter_calls > 1:
                    raise AssertionError("excluded_seeds iterable was iterated more than once")
                yield from self._items

        excluded = SinglePassSeedIterable([300_005, 300_006, 300_050])
        manifest = generate_calibration_manifest(
            validation_manifest_path=None,
            test_manifest_path=None,
            excluded_seeds=excluded,
        )

        assert excluded.iter_calls == 1
        seeds = [sc["scenario_seed"] for sc in manifest["scenarios"]]
        assert len(seeds) == 120
        assert len(set(seeds)) == 120
        assert all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)
        assert all(300_000 <= s <= 399_999 for s in seeds)
        for skipped in (300_005, 300_006, 300_050, 340_001):
            assert skipped not in seeds
        assert seeds[0] == 300_001
        assert seeds[-1] == 300_123

    @pytest.mark.parametrize(
        "bad_excluded",
        [
            [True],
            [False, 300_005],
            (s for s in [300_005, True]),
            [300_005.5],
            ["300005"],
            [None],
        ],
    )
    def test_rejects_invalid_excluded_seed_values(self, bad_excluded) -> None:
        with pytest.raises(ValueError, match="Must be strict int"):
            generate_calibration_manifest(
                validation_manifest_path=None,
                test_manifest_path=None,
                excluded_seeds=bad_excluded,
            )

    def test_single_manifest_valid_disjoint_and_overlap_checks(self, tmp_path: Path) -> None:
        valid_val = {
            "manifest_id": "val_single",
            "scenarios": [
                {
                    "scenario_id": "val_ok",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 100_001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        valid_test = {
            "manifest_id": "test_single",
            "scenarios": [
                {
                    "scenario_id": "test_ok",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 200_001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }

        m_val_only = generate_calibration_manifest(
            val_manifest=valid_val,
            test_manifest_path=None,
        )
        assert len(m_val_only["scenarios"]) == 120

        m_test_only = generate_calibration_manifest(
            validation_manifest_path=None,
            test_manifest=valid_test,
        )
        assert len(m_test_only["scenarios"]) == 120

        # Overlap on single validation manifest
        overlap_val = {
            "manifest_id": "val_overlap",
            "scenarios": [{**valid_val["scenarios"][0], "scenario_seed": 300_010}],
        }
        with pytest.raises(ValueError, match="Validation manifest overlaps with calibration seeds"):
            generate_calibration_manifest(val_manifest=overlap_val, test_manifest_path=None)

        # Overlap on single test manifest via JSON file
        test_file = tmp_path / "test_overlap.json"
        test_file.write_text(
            json.dumps(
                {
                    "manifest_id": "test_overlap",
                    "scenarios": [{**valid_test["scenarios"][0], "scenario_seed": 300_120}],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Test manifest overlaps with calibration seeds"):
            generate_calibration_manifest(
                validation_manifest_path=None,
                test_manifest_path=test_file,
            )

    @pytest.mark.parametrize(
        "malformed_manifest",
        [
            [],  # not a dict
            {"manifest_id": "missing_scenarios"},
            {"manifest_id": "empty_scenarios", "scenarios": []},
            {"manifest_id": "missing_seed", "scenarios": [{"scenario_id": "x"}]},
            {
                "manifest_id": "bool_seed",
                "scenarios": [
                    {
                        "scenario_id": "bad_s",
                        "bed_capacity": 10,
                        "workload_rho": 0.9,
                        "scenario_seed": True,
                        "burn_in_hours": 168,
                        "measured_hours": 336,
                    }
                ],
            },
        ],
    )
    def test_single_manifest_rejects_malformed_schema_with_value_error(
        self, malformed_manifest
    ) -> None:
        with pytest.raises(ValueError):
            generate_calibration_manifest(
                val_manifest=malformed_manifest,
                test_manifest_path=None,
            )

        with pytest.raises(ValueError):
            generate_calibration_manifest(
                validation_manifest_path=None,
                test_manifest=malformed_manifest,
            )
