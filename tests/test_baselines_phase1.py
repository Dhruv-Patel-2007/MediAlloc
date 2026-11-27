"""
Unit tests for Phase 1 Baselines and Manifest Utilities.
Specification: Master Blueprint v3.3.2 Sections 8.1.1, 8.1.3, 9.2.

Covers:
- Random-Valid baseline uniform sampling, seed determinism, and mask conformance.
- Fixed Priority baseline decision ordering and error handling.
- Scenario manifest schema validation and seed disjointness verification.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from medialloc.baselines.random_valid import RandomValidPolicy
from medialloc.baselines.fixed_priority import FixedPriorityPolicy, fixed_priority_select_action
from medialloc.evaluation.calibrate import (
    validate_manifest_schema,
    validate_manifest_disjointness,
    generate_scenario_manifests,
)


class TestRandomValidBaseline:
    """Unit tests for RandomValidPolicy."""

    def test_random_valid_always_picks_valid_action(self):
        """Random-Valid must never pick an action whose mask is False."""
        policy = RandomValidPolicy(seed=42)
        obs = np.zeros(13, dtype=np.float32)

        # Test various masks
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

        # Both actions should be chosen approximately 50% of the time (p in [0.42, 0.58])
        assert 400 < counts[0] < 600
        assert 400 < counts[3] < 600

    def test_random_valid_invalid_mask_raises(self):
        """Empty or invalid mask must raise ValueError."""
        policy = RandomValidPolicy()
        obs = np.zeros(13, dtype=np.float32)

        # All False mask
        with pytest.raises(ValueError, match="no valid actions"):
            policy.select_action(obs, np.array([False, False, False, False]))

        # Invalid shape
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

    def test_manifest_disjointness_verification(self):
        """Validation and test manifests must be mutually disjoint."""
        val_path = Path("data/scenario_manifests/validation_manifest.json")
        test_path = Path("data/scenario_manifests/test_manifest.json")

        with open(val_path, "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(test_path, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        # Disjoint from each other
        assert validate_manifest_disjointness(val_data, test_data) is True

        # Disjoint from explicit training seeds inventory
        training_seeds = [1, 2, 3, 500, 999]
        calibration_seeds = [900001, 900002]
        assert validate_manifest_disjointness(
            val_data, test_data,
            training_seeds=training_seeds,
            calibration_seeds=calibration_seeds
        ) is True

    def test_disjointness_catches_collision(self):
        """Ensures validate_manifest_disjointness raises on seed overlap."""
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
