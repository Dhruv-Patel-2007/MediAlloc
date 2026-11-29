"""
Unit tests for Phase 1 Baselines and Manifest Utilities.
Specification: Master Blueprint v3.3.2 Sections 8.1.1, 8.1.3, 9.2.

Covers:
- Random-Valid baseline uniform sampling, seed determinism, and mask conformance.
- Fixed Priority baseline decision ordering and error handling.
- Scenario manifest schema validation (duplicate seeds, strict type checking).
- Scenario manifest disjointness reporting, missing inventory handling, and collision detection.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from medialloc.baselines.random_valid import RandomValidPolicy
from medialloc.baselines.fixed_priority import (
    FixedPriorityPolicy,
    fixed_priority_select_action,
)
from medialloc.evaluation.calibrate import (
    ManifestDisjointnessReport,
    generate_scenario_manifests,
    validate_manifest_disjointness,
    validate_manifest_schema,
)


class TestRandomValidBaseline:
    """Unit tests for RandomValidPolicy."""

    def test_random_valid_always_picks_valid_action(self):
        """Random-Valid must never pick an action whose mask is False."""
        policy = RandomValidPolicy(seed=42)
        obs = np.zeros(13, dtype=np.float32)

        masks = [
            np.array([True, False, False, True]),   # Critical + WAIT
            np.array([False, True, False, True]),   # Urgent + WAIT
            np.array([False, False, True, True]),   # Standard + WAIT
            np.array([False, False, False, True]),  # WAIT only
            np.array([True, True, True, True]),     # All valid
        ]

        for mask in masks:
            valid_actions = np.flatnonzero(mask)
            for _ in range(50):
                a = policy.select_action(obs, mask)
                assert a in valid_actions
                assert mask[a] is True or mask[a] == 1

    def test_random_valid_deterministic_reproducibility(self):
        """Two policies with the same seed must produce identical action sequences."""
        p1 = RandomValidPolicy(seed=12345)
        p2 = RandomValidPolicy(seed=12345)

        obs = np.zeros(13, dtype=np.float32)
        mask = np.array([True, True, False, True])

        seq1 = [p1.select_action(obs, mask) for _ in range(30)]
        seq2 = [p2.select_action(obs, mask) for _ in range(30)]

        assert seq1 == seq2

    def test_random_valid_uniform_distribution(self):
        """Verifies uniform distribution across valid actions."""
        policy = RandomValidPolicy(seed=999)
        obs = np.zeros(13, dtype=np.float32)
        mask = np.array([True, False, False, True])  # 0 or 3

        counts = {0: 0, 3: 0}
        n_trials = 1000
        for _ in range(n_trials):
            a = policy.select_action(obs, mask)
            counts[a] += 1

        assert 400 < counts[0] < 600
        assert 400 < counts[3] < 600

    def test_random_valid_invalid_mask_raises(self):
        """Empty or invalid mask must raise ValueError."""
        policy = RandomValidPolicy()
        obs = np.zeros(13, dtype=np.float32)

        with pytest.raises(ValueError, match="no valid actions"):
            policy.select_action(obs, np.array([False, False, False, False]))

        with pytest.raises(ValueError, match="shape"):
            policy.select_action(obs, np.array([True, True]))


class TestFixedPriorityBaseline:
    """Unit tests for FixedPriorityPolicy and fixed_priority_select_action."""

    def test_fixed_priority_order_critical_first(self):
        """If Critical is valid, must select 0 regardless of others."""
        mask = np.array([True, True, True, True])
        assert fixed_priority_select_action(mask) == 0

    def test_fixed_priority_order_urgent_second(self):
        """If Critical is invalid and Urgent is valid, must select 1."""
        mask = np.array([False, True, True, True])
        assert fixed_priority_select_action(mask) == 1

    def test_fixed_priority_order_standard_third(self):
        """If Critical and Urgent are invalid, must select Standard (2)."""
        mask = np.array([False, False, True, True])
        assert fixed_priority_select_action(mask) == 2

    def test_fixed_priority_order_wait_fallback(self):
        """If all admissions are invalid, must select WAIT (3)."""
        mask = np.array([False, False, False, True])
        assert fixed_priority_select_action(mask) == 3

    def test_fixed_priority_policy_class_delegation(self):
        """FixedPriorityPolicy.select_action delegates to fixed_priority_select_action."""
        policy = FixedPriorityPolicy()
        obs = np.zeros(13, dtype=np.float32)

        assert policy.select_action(obs, np.array([True, False, False, True])) == 0
        assert policy.select_action(obs, np.array([False, True, False, True])) == 1
        assert policy.select_action(obs, np.array([False, False, False, True])) == 3

    def test_fixed_priority_invalid_mask_raises(self):
        """Empty mask or wrong length raises ValueError."""
        with pytest.raises(ValueError):
            fixed_priority_select_action(np.array([False, False, False, False]))

        with pytest.raises(ValueError):
            fixed_priority_select_action(np.array([True, True, True]))

    def test_fixed_priority_rejects_numeric_masks(self):
        """Numeric masks (both Python list and ndarray) must be rejected without coercion."""
        with pytest.raises(ValueError):
            fixed_priority_select_action([1, 1, 0, 1])  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            fixed_priority_select_action(np.array([1, 1, 0, 1], dtype=np.int64))

        with pytest.raises(ValueError):
            fixed_priority_select_action(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32))

    def test_fixed_priority_rejects_invalid_wait(self):
        """Boolean mask with WAIT (index 3) False must raise ValueError even if another action is True."""
        with pytest.raises(ValueError):
            fixed_priority_select_action(np.array([True, False, False, False], dtype=np.bool_))

    def test_fixed_priority_rejects_invalid_shapes(self):
        """Boolean masks with shapes other than (4,) must raise ValueError."""
        for bad_shape in [
            np.array([[True, False, False, True]], dtype=np.bool_),
            np.array([True, False, False, True, False], dtype=np.bool_),
            np.array(True, dtype=np.bool_),
        ]:
            with pytest.raises(ValueError):
                fixed_priority_select_action(bad_shape)

    def test_fixed_priority_valid_boolean_mask_preserves_priority(self):
        """Valid boolean mask with WAIT enabled preserves Critical > Urgent > Standard > WAIT."""
        assert fixed_priority_select_action(np.array([True, True, False, True], dtype=np.bool_)) == 0
        assert fixed_priority_select_action(np.array([False, True, True, True], dtype=np.bool_)) == 1
        assert fixed_priority_select_action(np.array([False, False, True, True], dtype=np.bool_)) == 2
        assert fixed_priority_select_action(np.array([False, False, False, True], dtype=np.bool_)) == 3


class TestManifestUtilities:
    """Unit tests for scenario manifest generation and validation."""

    def test_generated_manifests_exist_and_pass_schema(self):
        """Validates the generated validation and test manifests."""
        val_path = Path("data/scenario_manifests/validation_manifest.json")
        test_path = Path("data/scenario_manifests/test_manifest.json")

        assert val_path.exists(), "validation_manifest.json must exist"
        assert test_path.exists(), "test_manifest.json must exist"

        with open(val_path, "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(test_path, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        assert validate_manifest_schema(val_data) is True
        assert validate_manifest_schema(test_data) is True

    def test_schema_rejects_boolean_types_for_integer_fields(self):
        """Rejects booleans (e.g. True/False) passed where integers are required."""
        bad_manifest = {
            "manifest_id": "bad_manifest",
            "scenarios": [
                {
                    "scenario_id": "bad_1",
                    "bed_capacity": True,  # Boolean instead of int!
                    "workload_rho": 0.9,
                    "scenario_seed": 100001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        with pytest.raises(ValueError, match="must be strict int"):
            validate_manifest_schema(bad_manifest)

        bad_manifest_seed = {
            "manifest_id": "bad_manifest_2",
            "scenarios": [
                {
                    "scenario_id": "bad_2",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": False,  # Boolean instead of int!
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        with pytest.raises(ValueError, match="must be strict int"):
            validate_manifest_schema(bad_manifest_seed)

    def test_schema_rejects_duplicate_seeds_within_manifest(self):
        """Rejects manifests containing duplicate scenario seeds."""
        duplicate_seed_manifest = {
            "manifest_id": "dup_seeds",
            "scenarios": [
                {
                    "scenario_id": "sc_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 100001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                },
                {
                    "scenario_id": "sc_2",
                    "bed_capacity": 12,
                    "workload_rho": 1.2,
                    "scenario_seed": 100001,  # Duplicate seed!
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                },
            ],
        }
        with pytest.raises(ValueError, match="Duplicate scenario_seed found"):
            validate_manifest_schema(duplicate_seed_manifest)

    def test_disjointness_missing_inventories_reports_not_verified(self):
        """
        When training or calibration inventories are unsupplied, they must be
        reported as NOT VERIFIED, and fully_isolated must be False.
        """
        val_path = Path("data/scenario_manifests/validation_manifest.json")
        test_path = Path("data/scenario_manifests/test_manifest.json")

        with open(val_path, "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(test_path, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        report = validate_manifest_disjointness(val_data, test_data)
        assert isinstance(report, ManifestDisjointnessReport)
        assert report.val_vs_test_disjoint is True
        assert report.training_inventory_supplied is False
        assert report.training_disjoint is None  # NOT VERIFIED
        assert report.calibration_inventory_supplied is False
        assert report.calibration_disjoint is None  # NOT VERIFIED
        assert report.fully_isolated is False  # Cannot claim full isolation!
        assert "Training: NOT VERIFIED" in report.summary
        assert "PARTIAL" in report.summary

    def test_disjointness_require_full_isolation_raises_on_missing_inventories(self):
        """If require_full_isolation=True (freeze gate mode), missing inventories must raise."""
        val_path = Path("data/scenario_manifests/validation_manifest.json")
        test_path = Path("data/scenario_manifests/test_manifest.json")

        with open(val_path, "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(test_path, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        with pytest.raises(ValueError, match="Full isolation check requires actual"):
            validate_manifest_disjointness(val_data, test_data, require_full_isolation=True)

    def test_disjointness_full_isolation_when_inventories_supplied(self):
        """When actual disjoint inventories are supplied, fully_isolated is True."""
        val_path = Path("data/scenario_manifests/validation_manifest.json")
        test_path = Path("data/scenario_manifests/test_manifest.json")

        with open(val_path, "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(test_path, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        training_seeds = [1, 2, 3, 500, 999]
        calibration_seeds = [900001, 900002]

        report = validate_manifest_disjointness(
            val_data, test_data,
            training_seeds=training_seeds,
            calibration_seeds=calibration_seeds,
            require_full_isolation=True,
        )
        assert report.val_vs_test_disjoint is True
        assert report.training_inventory_supplied is True
        assert report.training_disjoint is True
        assert report.calibration_inventory_supplied is True
        assert report.calibration_disjoint is True
        assert report.fully_isolated is True
        assert "FULLY ISOLATED" in report.summary

    def test_disjointness_catches_val_vs_test_collision(self):
        """Catches seed collision between validation and test."""
        val_manifest = {
            "manifest_id": "val",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 5001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_manifest = {
            "manifest_id": "test",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 5001,  # Colliding seed!
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        with pytest.raises(ValueError, match="overlapping seeds"):
            validate_manifest_disjointness(val_manifest, test_manifest)

    def test_disjointness_catches_training_seed_collision(self):
        """Catches seed collision between validation and actual training inventory."""
        val_manifest = {
            "manifest_id": "val",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 7001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_manifest = {
            "manifest_id": "test",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 8001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        # Collision with training seed 7001!
        with pytest.raises(ValueError, match="Validation manifest overlaps with training seeds"):
            validate_manifest_disjointness(val_manifest, test_manifest, training_seeds=[7001, 7002])

    def test_disjointness_catches_calibration_seed_collision(self):
        """Catches seed collision between test and actual calibration inventory."""
        val_manifest = {
            "manifest_id": "val",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 7001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_manifest = {
            "manifest_id": "test",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 8001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        # Collision with calibration seed 8001!
        with pytest.raises(ValueError, match="Test manifest overlaps with calibration seeds"):
            validate_manifest_disjointness(val_manifest, test_manifest, calibration_seeds=[8001, 9001])

    def test_schema_rejects_nan_workload_rho(self):
        """Rejects NaN workload_rho values in scenario manifest."""
        manifest = {
            "manifest_id": "test_nan",
            "scenarios": [
                {
                    "scenario_id": "sc_nan",
                    "bed_capacity": 10,
                    "workload_rho": float("nan"),
                    "scenario_seed": 5001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        with pytest.raises(ValueError, match="finite, strictly positive"):
            validate_manifest_schema(manifest)

    def test_schema_rejects_infinity_workload_rho(self):
        """Rejects positive and negative infinity workload_rho values."""
        for inf_val in (float("inf"), float("-inf")):
            manifest = {
                "manifest_id": "test_inf",
                "scenarios": [
                    {
                        "scenario_id": "sc_inf",
                        "bed_capacity": 10,
                        "workload_rho": inf_val,
                        "scenario_seed": 5001,
                        "burn_in_hours": 168,
                        "measured_hours": 336,
                    }
                ],
            }
            with pytest.raises(ValueError, match="finite, strictly positive"):
                validate_manifest_schema(manifest)

    def test_schema_rejects_non_positive_workload_rho(self):
        """Rejects zero or negative workload_rho values."""
        for bad_rho in (0.0, -0.5, -10.0):
            manifest = {
                "manifest_id": "test_nonpos",
                "scenarios": [
                    {
                        "scenario_id": "sc_nonpos",
                        "bed_capacity": 10,
                        "workload_rho": bad_rho,
                        "scenario_seed": 5001,
                        "burn_in_hours": 168,
                        "measured_hours": 336,
                    }
                ],
            }
            with pytest.raises(ValueError, match="finite, strictly positive"):
                validate_manifest_schema(manifest)

    def test_generator_validates_capacities(self, tmp_path):
        """Rejects invalid capacities, duplicates, non-ints, and empty sequence."""
        v_path = tmp_path / "val.json"
        t_path = tmp_path / "test.json"

        # Disallowed capacity
        with pytest.raises(ValueError, match="Invalid capacity 7"):
            generate_scenario_manifests(v_path, t_path, capacities=[7, 8, 10])

        # Duplicate capacity
        with pytest.raises(ValueError, match="Duplicate capacity"):
            generate_scenario_manifests(v_path, t_path, capacities=[8, 10, 10])

        # Boolean capacity
        with pytest.raises(ValueError, match="Capacity must be strict int"):
            generate_scenario_manifests(v_path, t_path, capacities=[True, 8, 10])

        # Empty capacities
        with pytest.raises(ValueError, match="capacities sequence must not be empty"):
            generate_scenario_manifests(v_path, t_path, capacities=[])

    def test_generator_validates_rho_values(self, tmp_path):
        """Rejects duplicate, NaN, Infinity, negative, boolean, and empty rho_values."""
        v_path = tmp_path / "val.json"
        t_path = tmp_path / "test.json"

        # Duplicate rho
        with pytest.raises(ValueError, match="Duplicate workload_rho"):
            generate_scenario_manifests(v_path, t_path, rho_values=[0.6, 0.9, 0.9])

        # NaN rho
        with pytest.raises(ValueError, match="finite and strictly positive"):
            generate_scenario_manifests(v_path, t_path, rho_values=[0.6, float("nan")])

        # Infinity rho
        with pytest.raises(ValueError, match="finite and strictly positive"):
            generate_scenario_manifests(v_path, t_path, rho_values=[0.6, float("inf")])

        # Negative Infinity rho
        with pytest.raises(ValueError, match="finite and strictly positive"):
            generate_scenario_manifests(v_path, t_path, rho_values=[0.6, float("-inf")])

        # Zero or negative rho
        with pytest.raises(ValueError, match="finite and strictly positive"):
            generate_scenario_manifests(v_path, t_path, rho_values=[0.6, 0.0])

        # Boolean rho
        with pytest.raises(ValueError, match="workload_rho must be strict numeric"):
            generate_scenario_manifests(v_path, t_path, rho_values=[True, 0.9])

        # Empty rho_values
        with pytest.raises(ValueError, match="rho_values sequence must not be empty"):
            generate_scenario_manifests(v_path, t_path, rho_values=[])

    def test_generator_validates_scenarios_per_cell(self, tmp_path):
        """Rejects boolean and non-positive scenarios_per_cell."""
        v_path = tmp_path / "val.json"
        t_path = tmp_path / "test.json"

        with pytest.raises(ValueError, match="scenarios_per_cell must be a positive strict int"):
            generate_scenario_manifests(v_path, t_path, scenarios_per_cell=True)

        with pytest.raises(ValueError, match="scenarios_per_cell must be a positive strict int"):
            generate_scenario_manifests(v_path, t_path, scenarios_per_cell=0)

        with pytest.raises(ValueError, match="scenarios_per_cell must be a positive strict int"):
            generate_scenario_manifests(v_path, t_path, scenarios_per_cell=-3)

    def test_generator_validates_seed_starts(self, tmp_path):
        """Rejects boolean seed start values."""
        v_path = tmp_path / "val.json"
        t_path = tmp_path / "test.json"

        with pytest.raises(ValueError, match="val_seed_start must be strict int"):
            generate_scenario_manifests(v_path, t_path, val_seed_start=True)

        with pytest.raises(ValueError, match="test_seed_start must be strict int"):
            generate_scenario_manifests(v_path, t_path, test_seed_start=False)

    def test_generator_rejects_overlapping_seed_ranges(self, tmp_path):
        """Rejects overlapping validation and test seed ranges in generator."""
        v_path = tmp_path / "val.json"
        t_path = tmp_path / "test.json"

        # 2 caps * 1 rho * 10 per cell = 20 scenarios each
        # val: 100..119, test: 110..129 -> overlap on 110..119
        with pytest.raises(ValueError, match="inventories overlap"):
            generate_scenario_manifests(
                v_path, t_path,
                capacities=[8, 10],
                rho_values=[0.9],
                scenarios_per_cell=10,
                val_seed_start=100,
                test_seed_start=110,
            )

    def test_generator_preserves_user_order_determinism(self, tmp_path):
        """Ensures generator does not silently re-sort capacities or rhos."""
        v_path = tmp_path / "val.json"
        t_path = tmp_path / "test.json"

        # Custom order: 12, 8, 10 (not sorted 8, 10, 12)
        # Custom rhos: 1.2, 0.6 (not sorted 0.6, 1.2)
        val_m, _ = generate_scenario_manifests(
            v_path, t_path,
            capacities=[12, 8, 10],
            rho_values=[1.2, 0.6],
            scenarios_per_cell=1,
            val_seed_start=300001,
            test_seed_start=400001,
        )

        extracted_caps = [sc["bed_capacity"] for sc in val_m["scenarios"]]
        extracted_rhos = [sc["workload_rho"] for sc in val_m["scenarios"]]

        assert extracted_caps == [12, 12, 8, 8, 10, 10]
        assert extracted_rhos == [1.2, 0.6, 1.2, 0.6, 1.2, 0.6]

    def test_disjointness_generator_training_overlaps_calibration(self):
        """Regression test: training_seeds is a one-pass generator overlapping calibration_seeds."""
        val_manifest = {
            "manifest_id": "val",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 1001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_manifest = {
            "manifest_id": "test",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 2001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        # One-pass generator where 3002 overlaps with calibration_seeds
        training_gen = (s for s in [3001, 3002])
        calibration_list = [3002, 4001]

        with pytest.raises(ValueError, match="Training seeds overlap with calibration seeds"):
            validate_manifest_disjointness(
                val_manifest, test_manifest,
                training_seeds=training_gen,
                calibration_seeds=calibration_list,
            )

    def test_disjointness_generator_training_overlaps_val_or_test(self):
        """Regression test: generator training_seeds overlapping with validation or test seeds."""
        val_manifest = {
            "manifest_id": "val",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 7001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_manifest = {
            "manifest_id": "test",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 8001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }

        # Generator overlapping with validation
        with pytest.raises(ValueError, match="Validation manifest overlaps with training seeds"):
            validate_manifest_disjointness(
                val_manifest, test_manifest,
                training_seeds=(s for s in [7001, 7002]),
            )

        # Generator overlapping with test
        with pytest.raises(ValueError, match="Test manifest overlaps with training seeds"):
            validate_manifest_disjointness(
                val_manifest, test_manifest,
                training_seeds=(s for s in [8001, 8002]),
            )

    def test_disjointness_rejects_invalid_inventory_seed_values(self):
        """Rejects booleans, floats, strings, and None in seed inventories."""
        val_manifest = {
            "manifest_id": "val",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 1001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_manifest = {
            "manifest_id": "test",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 2001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }

        # Boolean in training_seeds
        with pytest.raises(ValueError, match="Must be strict int"):
            validate_manifest_disjointness(val_manifest, test_manifest, training_seeds=[100, True])

        # Float in training_seeds
        with pytest.raises(ValueError, match="Must be strict int"):
            validate_manifest_disjointness(val_manifest, test_manifest, training_seeds=[100, 200.5])

        # String in training_seeds
        with pytest.raises(ValueError, match="Must be strict int"):
            validate_manifest_disjointness(val_manifest, test_manifest, training_seeds=[100, "200"])

        # Boolean in calibration_seeds
        with pytest.raises(ValueError, match="Must be strict int"):
            validate_manifest_disjointness(val_manifest, test_manifest, calibration_seeds=[300, False])

        # None in calibration_seeds
        with pytest.raises(ValueError, match="Must be strict int"):
            validate_manifest_disjointness(val_manifest, test_manifest, calibration_seeds=[300, None])

    def test_disjointness_report_api_compatibility(self):
        """Verifies ManifestDisjointnessReport boolean compatibility without falsely claiming full isolation."""
        val_path = Path("data/scenario_manifests/validation_manifest.json")
        test_path = Path("data/scenario_manifests/test_manifest.json")

        with open(val_path, "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(test_path, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        report = validate_manifest_disjointness(val_data, test_data)

        # Truthiness check: evaluates to True when disjointness holds
        assert bool(report) is True
        if not report:
            pytest.fail("report must evaluate to truthy when disjointness holds")

        # Boolean equality: report == True returns True
        assert report == True  # noqa: E712
        assert report != False  # noqa: E712

        # Crucial: Must NOT claim full isolation when inventories are unsupplied!
        assert report.fully_isolated is False
        assert report.training_disjoint is None
        assert report.calibration_disjoint is None

        # Full isolation is only True when all tiers are actually verified
        full_report = validate_manifest_disjointness(
            val_data, test_data,
            training_seeds=[1, 2, 3],
            calibration_seeds=[4, 5, 6],
        )
        assert bool(full_report) is True
        assert full_report == True  # noqa: E712
        assert full_report.fully_isolated is True


class TestStrictSeedInventoryValidation:
    """Regression tests for strict and empty seed inventory handling in validate_manifest_disjointness."""

    @staticmethod
    def _sample_manifests() -> tuple[dict, dict]:
        val_manifest = {
            "manifest_id": "val_strict_test",
            "scenarios": [
                {
                    "scenario_id": "val_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 100001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        test_manifest = {
            "manifest_id": "test_strict_test",
            "scenarios": [
                {
                    "scenario_id": "test_1",
                    "bed_capacity": 10,
                    "workload_rho": 0.9,
                    "scenario_seed": 200001,
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                }
            ],
        }
        return val_manifest, test_manifest

    @pytest.mark.parametrize(
        "training_seeds,calibration_seeds,match_pattern",
        [
            (None, [300001], "training_seeds"),
            ([1, 2], None, "calibration_seeds"),
            (None, None, "training_seeds, calibration_seeds"),
        ],
    )
    def test_strict_mode_rejects_missing_inventories(
        self, training_seeds, calibration_seeds, match_pattern: str
    ) -> None:
        val_m, test_m = self._sample_manifests()
        with pytest.raises(ValueError, match=match_pattern):
            validate_manifest_disjointness(
                val_m,
                test_m,
                training_seeds=training_seeds,
                calibration_seeds=calibration_seeds,
                require_full_isolation=True,
            )

    @pytest.mark.parametrize(
        "training_seeds,calibration_seeds,match_pattern",
        [
            ([], [300001], "non-empty training_seeds"),
            ([1, 2], [], "non-empty calibration_seeds"),
            ([], [], "non-empty training_seeds, calibration_seeds"),
        ],
    )
    def test_strict_mode_rejects_empty_inventories(
        self, training_seeds, calibration_seeds, match_pattern: str
    ) -> None:
        val_m, test_m = self._sample_manifests()
        with pytest.raises(ValueError, match=match_pattern):
            validate_manifest_disjointness(
                val_m,
                test_m,
                training_seeds=training_seeds,
                calibration_seeds=calibration_seeds,
                require_full_isolation=True,
            )

    def test_strict_mode_rejects_empty_generators(self) -> None:
        val_m, test_m = self._sample_manifests()

        with pytest.raises(ValueError, match="non-empty training_seeds"):
            validate_manifest_disjointness(
                val_m,
                test_m,
                training_seeds=(s for s in ()),
                calibration_seeds=[300001],
                require_full_isolation=True,
            )

        with pytest.raises(ValueError, match="non-empty calibration_seeds"):
            validate_manifest_disjointness(
                val_m,
                test_m,
                training_seeds=[1, 2],
                calibration_seeds=(s for s in []),
                require_full_isolation=True,
            )

        with pytest.raises(ValueError, match="non-empty training_seeds, calibration_seeds"):
            validate_manifest_disjointness(
                val_m,
                test_m,
                training_seeds=(s for s in []),
                calibration_seeds=(s for s in ()),
                require_full_isolation=True,
            )

    def test_strict_mode_accepts_non_empty_disjoint_lists_and_generators(self) -> None:
        val_m, test_m = self._sample_manifests()

        list_report = validate_manifest_disjointness(
            val_m,
            test_m,
            training_seeds=[1, 2, 3],
            calibration_seeds=[300001, 300002],
            require_full_isolation=True,
        )
        assert list_report.val_vs_test_disjoint is True
        assert list_report.training_inventory_supplied is True
        assert list_report.training_disjoint is True
        assert list_report.calibration_inventory_supplied is True
        assert list_report.calibration_disjoint is True
        assert list_report.fully_isolated is True

        gen_report = validate_manifest_disjointness(
            val_m,
            test_m,
            training_seeds=(s for s in [10, 20, 30]),
            calibration_seeds=(s for s in [300010, 300020]),
            require_full_isolation=True,
        )
        assert gen_report.training_inventory_supplied is True
        assert gen_report.training_disjoint is True
        assert gen_report.calibration_inventory_supplied is True
        assert gen_report.calibration_disjoint is True
        assert gen_report.fully_isolated is True
        assert "FULLY ISOLATED" in gen_report.summary

    def test_strict_mode_one_pass_generator_overlap_and_invalid_type_checks(self) -> None:
        val_m, test_m = self._sample_manifests()

        # Generator overlaps with validation manifest
        with pytest.raises(ValueError, match="Validation manifest overlaps with training seeds"):
            validate_manifest_disjointness(
                val_m,
                test_m,
                training_seeds=(s for s in [1, 100001]),
                calibration_seeds=[300001],
                require_full_isolation=True,
            )

        # Generator calibration overlaps with training generator
        with pytest.raises(ValueError, match="Training seeds overlap with calibration seeds"):
            validate_manifest_disjointness(
                val_m,
                test_m,
                training_seeds=(s for s in [42, 43]),
                calibration_seeds=(s for s in [300001, 43]),
                require_full_isolation=True,
            )

        # Boolean seed in strict mode is rejected
        with pytest.raises(ValueError, match="Must be strict int"):
            validate_manifest_disjointness(
                val_m,
                test_m,
                training_seeds=(s for s in [1, True]),
                calibration_seeds=[300001],
                require_full_isolation=True,
            )

    def test_non_strict_mode_empty_inventories_never_certify_full_isolation(self) -> None:
        val_m, test_m = self._sample_manifests()

        both_empty = validate_manifest_disjointness(
            val_m,
            test_m,
            training_seeds=[],
            calibration_seeds=(s for s in ()),
            require_full_isolation=False,
        )
        assert bool(both_empty) is True
        assert both_empty.val_vs_test_disjoint is True
        assert both_empty.training_inventory_supplied is False
        assert both_empty.training_disjoint is None
        assert both_empty.calibration_inventory_supplied is False
        assert both_empty.calibration_disjoint is None
        assert both_empty.fully_isolated is False
        assert "Training: NOT VERIFIED (empty inventory supplied)" in both_empty.summary
        assert "Calibration: NOT VERIFIED (empty inventory supplied)" in both_empty.summary
        assert "PARTIAL" in both_empty.summary

        partial_empty = validate_manifest_disjointness(
            val_m,
            test_m,
            training_seeds=[1, 2],
            calibration_seeds=[],
            require_full_isolation=False,
        )
        assert partial_empty.training_inventory_supplied is True
        assert partial_empty.training_disjoint is True
        assert partial_empty.calibration_inventory_supplied is False
        assert partial_empty.calibration_disjoint is None
        assert partial_empty.fully_isolated is False
