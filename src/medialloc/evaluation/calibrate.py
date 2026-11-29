"""
Calibration, Scenario Manifests & Freeze Utilities for MediAlloc.
Specification: Master Blueprint v3.3.2 Sections 4.3, 4.4, 5.1, 9.2, 13.

Phase 1 Scope:
- Scenario manifest generation and schema/disjointness validation.
- Preserves explicit dependency documentation for Member 1's Gamma stay sampler
  (per Member 2 Phase 1 Implementation Constraint 1).
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from medialloc.arrivals import sample_patient_classes
from medialloc.config_loader import (
    EnvironmentConfig,
    ScenariosConfig,
    load_environment_config,
    load_experiments_config,
    load_scenarios_config,
)
from medialloc.patients import PatientClass, sample_stay_hours

DEFAULT_E_S_ESTIMATOR_SAMPLES = 1_000_000
DEFAULT_E_S_ESTIMATOR_SEED = 340_001
DEFAULT_CALIBRATION_CAPACITIES: tuple[int, ...] = (8, 10, 12)
DEFAULT_CALIBRATION_RHOS: tuple[float, ...] = (1.0, 1.1, 1.2, 1.3)
DEFAULT_CALIBRATION_REPS_PER_CELL = 10
DEFAULT_CALIBRATION_SEED_MIN = 300_000
DEFAULT_CALIBRATION_SEED_MAX = 399_999
DEFAULT_CALIBRATION_SEED_START = 300_001
DEFAULT_CALIBRATION_MANIFEST_PATH = Path("data/scenario_manifests/calibration_manifest.json")
DEFAULT_CALIBRATION_REPORT_PATH = Path("results/calibration_report.json")
DEFAULT_FREEZE_RECORD_PATH = Path("results/freeze_record.json")
DEFAULT_ADVERSE_RATE_MIN = 0.05
DEFAULT_ADVERSE_RATE_MAX = 0.15
_CLASS_KEYS: tuple[str, str, str] = ("critical", "urgent", "standard")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
LOCKED_SIMULATION_SOURCE_FILES: tuple[str, ...] = (
    "src/medialloc/environment.py",
    "src/medialloc/hazards.py",
    "src/medialloc/arrivals.py",
    "src/medialloc/patients.py",
    "src/medialloc/observations.py",
    "src/medialloc/action_masks.py",
    "src/medialloc/rewards.py",
)


class CalibrationGateError(ValueError):
    """Raised when a strict calibration preflight, isolation, or acceptance gate fails."""


def _is_strict_int(val: Any) -> bool:
    """Check that val is an integer and NOT a boolean (bool is subclass of int in Python)."""
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_numeric(val: Any) -> bool:
    """Check that val is an int or float, and NOT a boolean."""
    return isinstance(val, (int, float)) and not isinstance(val, bool)


@dataclass
class ManifestDisjointnessReport:
    """
    Structured report for manifest disjointness verification.
    Guarantees missing inventories are never reported as verified.
    """
    val_vs_test_disjoint: bool
    training_inventory_supplied: bool
    training_disjoint: bool | None
    calibration_inventory_supplied: bool
    calibration_disjoint: bool | None
    fully_isolated: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "val_vs_test_disjoint": self.val_vs_test_disjoint,
            "training_inventory_supplied": self.training_inventory_supplied,
            "training_disjoint": self.training_disjoint,
            "calibration_inventory_supplied": self.calibration_inventory_supplied,
            "calibration_disjoint": self.calibration_disjoint,
            "fully_isolated": self.fully_isolated,
            "summary": self.summary,
        }

    def __bool__(self) -> bool:
        """
        Truthiness reflects whether all checked tiers passed without collision.
        Note: To verify full freeze-gate isolation, check `.fully_isolated` explicitly.
        """
        return self.val_vs_test_disjoint is True

    def __eq__(self, other: Any) -> bool:
        """
        Backwards compatibility with boolean equality checks (e.g. `report == True`).
        """
        if isinstance(other, bool):
            return (self.val_vs_test_disjoint is True) == other
        if isinstance(other, ManifestDisjointnessReport):
            return (
                self.val_vs_test_disjoint == other.val_vs_test_disjoint
                and self.training_inventory_supplied == other.training_inventory_supplied
                and self.training_disjoint == other.training_disjoint
                and self.calibration_inventory_supplied == other.calibration_inventory_supplied
                and self.calibration_disjoint == other.calibration_disjoint
                and self.fully_isolated == other.fully_isolated
                and self.summary == other.summary
            )
        return False


def validate_manifest_schema(manifest: dict[str, Any]) -> bool:
    """
    Validate that a scenario manifest conforms to the MediAlloc schema.

    Required top-level keys:
        - manifest_id (str)
        - scenarios (list of dict)

    Required per-scenario keys:
        - scenario_id (str)
        - bed_capacity (int in {8, 9, 10, 11, 12})
        - workload_rho (float > 0)
        - scenario_seed (int)
        - burn_in_hours (int, 168)
        - measured_hours (int, 336)

    Strict Type Enforcement:
        - Rejects booleans where integers or floats are expected.
        - Checks for duplicate scenario_id and duplicate scenario_seed.

    Args:
        manifest: Dictionary loaded from manifest JSON.

    Returns:
        bool: True if schema is fully valid.

    Raises:
        ValueError: If any required key is missing, duplicate, or has invalid type/value.
    """
    if not isinstance(manifest, dict):
        raise ValueError(f"Manifest must be a JSON object, got {type(manifest).__name__}")

    if "manifest_id" not in manifest or not isinstance(manifest["manifest_id"], str):
        raise ValueError("Manifest missing valid string 'manifest_id'")

    if "scenarios" not in manifest or not isinstance(manifest["scenarios"], list):
        raise ValueError("Manifest missing list 'scenarios'")

    if len(manifest["scenarios"]) == 0:
        raise ValueError("Manifest 'scenarios' list must not be empty")

    required_scenario_keys = [
        "scenario_id",
        "bed_capacity",
        "workload_rho",
        "scenario_seed",
        "burn_in_hours",
        "measured_hours",
    ]

    allowed_capacities = {8, 9, 10, 11, 12}

    seen_scenario_ids = set()
    seen_scenario_seeds = set()

    for idx, sc in enumerate(manifest["scenarios"]):
        if not isinstance(sc, dict):
            raise ValueError(f"Scenario at index {idx} is not a dictionary")

        for key in required_scenario_keys:
            if key not in sc:
                raise ValueError(f"Scenario at index {idx} missing required key '{key}'")

        # Strict type checking (rejecting booleans masquerading as ints/floats)
        if not isinstance(sc["scenario_id"], str):
            raise ValueError(f"Scenario at index {idx} key 'scenario_id' must be str, got {type(sc['scenario_id'])}")

        if not _is_strict_int(sc["bed_capacity"]):
            raise ValueError(f"Scenario at index {idx} key 'bed_capacity' must be strict int, got {type(sc['bed_capacity'])}")

        if not _is_strict_numeric(sc["workload_rho"]):
            raise ValueError(f"Scenario at index {idx} key 'workload_rho' must be float or int, got {type(sc['workload_rho']).__name__}")

        rho = sc["workload_rho"]
        if not math.isfinite(rho) or rho <= 0:
            raise ValueError(
                f"Scenario at index {idx} has invalid workload_rho {rho}. "
                "Must be a finite, strictly positive number (rejects NaN, +/-Infinity, and non-positive numbers)."
            )

        if not _is_strict_int(sc["scenario_seed"]):
            raise ValueError(f"Scenario at index {idx} key 'scenario_seed' must be strict int, got {type(sc['scenario_seed'])}")

        if not _is_strict_int(sc["burn_in_hours"]):
            raise ValueError(f"Scenario at index {idx} key 'burn_in_hours' must be strict int, got {type(sc['burn_in_hours'])}")

        if not _is_strict_int(sc["measured_hours"]):
            raise ValueError(f"Scenario at index {idx} key 'measured_hours' must be strict int, got {type(sc['measured_hours'])}")

        # Value bounds validation
        if sc["bed_capacity"] not in allowed_capacities:
            raise ValueError(
                f"Scenario at index {idx} has invalid capacity {sc['bed_capacity']}. Allowed: {allowed_capacities}"
            )

        if sc["burn_in_hours"] != 168:
            raise ValueError(f"Scenario at index {idx} must have burn_in_hours=168, got {sc['burn_in_hours']}")

        if sc["measured_hours"] != 336:
            raise ValueError(f"Scenario at index {idx} must have measured_hours=336, got {sc['measured_hours']}")

        # Uniqueness checks within manifest
        if sc["scenario_id"] in seen_scenario_ids:
            raise ValueError(f"Duplicate scenario_id found within manifest: '{sc['scenario_id']}'")
        seen_scenario_ids.add(sc["scenario_id"])

        if sc["scenario_seed"] in seen_scenario_seeds:
            raise ValueError(f"Duplicate scenario_seed found within manifest: {sc['scenario_seed']}")
        seen_scenario_seeds.add(sc["scenario_seed"])

    return True


def _normalize_seed_inventory(
    seeds: Iterable[Any] | None,
    label: str,
) -> set[int] | None:
    """Normalize an optional seed iterable once, enforcing strict non-bool ints."""
    if seeds is None:
        return None
    normalized: set[int] = set()
    for idx, s in enumerate(seeds):
        if not _is_strict_int(s):
            raise ValueError(
                f"{label} seed inventory contains invalid seed at index {idx}: {s!r} "
                f"of type {type(s).__name__}. Must be strict int (booleans rejected)."
            )
        normalized.add(s)
    return normalized


def validate_manifest_disjointness(
    val_manifest: dict[str, Any],
    test_manifest: dict[str, Any],
    training_seeds: Iterable[Any] | None = None,
    calibration_seeds: Iterable[Any] | None = None,
    require_full_isolation: bool = False,
) -> ManifestDisjointnessReport:
    """
    Validate that validation and test manifests are strictly disjoint from each other,
    and disjoint from any provided training seeds inventory and calibration seeds.

    Audit Rules:
        - Validation-vs-test overlap check is mandatory.
        - When training_seeds or calibration_seeds are None or empty, those checks are
          recorded as NOT VERIFIED (None) in non-strict mode.
        - fully_isolated is False unless both training and calibration inventories
          are genuinely supplied, non-empty, and verified disjoint.
        - If require_full_isolation=True (mandatory for freeze gate), raises ValueError
          if training_seeds or calibration_seeds are None or empty.
        - Does NOT hardcode arbitrary fixed seed ranges; checks actual seed sets.

    Args:
        val_manifest: Validation manifest dictionary.
        test_manifest: Test manifest dictionary.
        training_seeds: Optional iterable of actual training episode / run seeds.
        calibration_seeds: Optional iterable of calibration seeds.
        require_full_isolation: If True, requires both training and calibration inventories.

    Returns:
        ManifestDisjointnessReport: Detailed status report.

    Raises:
        ValueError: If seed collisions are found or required inventories are missing/empty.
    """
    validate_manifest_schema(val_manifest)
    validate_manifest_schema(test_manifest)

    val_seeds = {sc["scenario_seed"] for sc in val_manifest["scenarios"]}
    test_seeds = {sc["scenario_seed"] for sc in test_manifest["scenarios"]}

    # 1. Mandatory validation vs. test disjointness
    val_test_overlap = val_seeds.intersection(test_seeds)
    if val_test_overlap:
        raise ValueError(
            f"Validation and Test manifests share overlapping seeds: {sorted(val_test_overlap)}"
        )
    val_vs_test_ok = True

    # Check for require_full_isolation enforcement against None inputs before consuming iterables
    if require_full_isolation:
        missing_names: list[str] = []
        if training_seeds is None:
            missing_names.append("training_seeds")
        if calibration_seeds is None:
            missing_names.append("calibration_seeds")
        if missing_names:
            raise ValueError(
                f"Full isolation check requires actual {', '.join(missing_names)} "
                f"{'inventory' if len(missing_names) == 1 else 'inventories'}. "
                "Missing inventories cannot be certified for freeze."
            )

    # Normalize and validate each supplied iterable exactly once (supporting one-pass generators)
    raw_train_set = _normalize_seed_inventory(training_seeds, "Training")
    raw_cal_set = _normalize_seed_inventory(calibration_seeds, "Calibration")

    # Enforce non-empty inventories under strict full-isolation mode
    if require_full_isolation:
        empty_names: list[str] = []
        if not raw_train_set:
            empty_names.append("training_seeds")
        if not raw_cal_set:
            empty_names.append("calibration_seeds")
        if empty_names:
            raise ValueError(
                f"Full isolation check requires non-empty {', '.join(empty_names)} "
                f"{'inventory' if len(empty_names) == 1 else 'inventories'}. "
                "Empty inventories cannot be certified for freeze."
            )

    # In non-strict mode, empty inventories cannot verify disjointness or full isolation
    train_empty = raw_train_set is not None and len(raw_train_set) == 0
    cal_empty = raw_cal_set is not None and len(raw_cal_set) == 0
    train_set: set[int] | None = raw_train_set if raw_train_set else None
    cal_set: set[int] | None = raw_cal_set if raw_cal_set else None
    train_supplied = train_set is not None
    cal_supplied = cal_set is not None

    # 2. Training seeds disjointness (reusing normalized train_set)
    train_ok: bool | None = None
    if train_set is not None:
        val_train_overlap = val_seeds.intersection(train_set)
        if val_train_overlap:
            raise ValueError(
                f"Validation manifest overlaps with training seeds: {sorted(val_train_overlap)}"
            )

        test_train_overlap = test_seeds.intersection(train_set)
        if test_train_overlap:
            raise ValueError(
                f"Test manifest overlaps with training seeds: {sorted(test_train_overlap)}"
            )
        train_ok = True

    # 3. Calibration seeds disjointness (reusing normalized cal_set and train_set)
    cal_ok: bool | None = None
    if cal_set is not None:
        val_cal_overlap = val_seeds.intersection(cal_set)
        if val_cal_overlap:
            raise ValueError(
                f"Validation manifest overlaps with calibration seeds: {sorted(val_cal_overlap)}"
            )

        test_cal_overlap = test_seeds.intersection(cal_set)
        if test_cal_overlap:
            raise ValueError(
                f"Test manifest overlaps with calibration seeds: {sorted(test_cal_overlap)}"
            )

        if train_set is not None:
            train_cal_overlap = train_set.intersection(cal_set)
            if train_cal_overlap:
                raise ValueError(
                    f"Training seeds overlap with calibration seeds: {sorted(train_cal_overlap)}"
                )
        cal_ok = True

    # Fully isolated ONLY if all 3 tiers are genuinely supplied (non-empty) and verified
    fully_isolated = bool(val_vs_test_ok and train_ok is True and cal_ok is True)

    parts = ["Val vs Test: DISJOINT"]
    if train_supplied:
        parts.append("Training: DISJOINT")
    elif train_empty:
        parts.append("Training: NOT VERIFIED (empty inventory supplied)")
    else:
        parts.append("Training: NOT VERIFIED (inventory unsupplied)")

    if cal_supplied:
        parts.append("Calibration: DISJOINT")
    elif cal_empty:
        parts.append("Calibration: NOT VERIFIED (empty inventory supplied)")
    else:
        parts.append("Calibration: NOT VERIFIED (inventory unsupplied)")

    if fully_isolated:
        parts.append("Overall: FULLY ISOLATED")
    else:
        parts.append("Overall: PARTIAL (unverified tiers remain)")

    summary = "; ".join(parts)

    return ManifestDisjointnessReport(
        val_vs_test_disjoint=val_vs_test_ok,
        training_inventory_supplied=train_supplied,
        training_disjoint=train_ok,
        calibration_inventory_supplied=cal_supplied,
        calibration_disjoint=cal_ok,
        fully_isolated=fully_isolated,
        summary=summary,
    )


def _validate_capacity_sequence(
    capacities: Sequence[int],
    allowed_capacities: set[int],
) -> tuple[int, ...]:
    """Validate an ordered, duplicate-free sequence of strict integer capacities."""
    if not isinstance(capacities, (list, tuple)):
        raise ValueError(f"capacities must be a sequence of ints, got {type(capacities).__name__}")
    if len(capacities) == 0:
        raise ValueError("capacities sequence must not be empty")

    seen_caps: set[int] = set()
    validated: list[int] = []
    for c in capacities:
        if not _is_strict_int(c):
            raise ValueError(f"Capacity must be strict int, got {type(c).__name__}: {c}")
        if c not in allowed_capacities:
            raise ValueError(f"Invalid capacity {c}. Allowed capacities: {sorted(allowed_capacities)}")
        if c in seen_caps:
            raise ValueError(f"Duplicate capacity provided in capacities: {c}")
        seen_caps.add(c)
        validated.append(int(c))
    return tuple(validated)


def _validate_rho_sequence(
    rho_values: Sequence[float],
    *,
    min_rho: float = 0.0,
    min_inclusive: bool = False,
    max_rho: float | None = None,
) -> tuple[float, ...]:
    """Validate an ordered, duplicate-free sequence of finite positive workload_rho values."""
    if not isinstance(rho_values, (list, tuple)):
        raise ValueError(f"rho_values must be a sequence of numbers, got {type(rho_values).__name__}")
    if len(rho_values) == 0:
        raise ValueError("rho_values sequence must not be empty")

    seen_rhos: set[float] = set()
    validated: list[float] = []
    for rho in rho_values:
        if not _is_strict_numeric(rho):
            raise ValueError(f"workload_rho must be strict numeric, got {type(rho).__name__}: {rho}")
        rho_f = float(rho)
        if not math.isfinite(rho_f) or rho_f <= 0.0:
            raise ValueError(
                f"workload_rho must be finite and strictly positive (> 0), got: {rho} "
                "(rejects NaN, +/-Infinity, and non-positive numbers)"
            )
        if min_inclusive and rho_f < min_rho:
            raise ValueError(f"Calibration workload_rho must be >= {min_rho}, got: {rho}")
        if not min_inclusive and rho_f <= min_rho:
            raise ValueError(
                f"workload_rho must be finite and strictly positive (> {min_rho}), got: {rho}"
            )
        if max_rho is not None and rho_f > max_rho:
            raise ValueError(f"Calibration workload_rho must be <= {max_rho}, got: {rho}")
        if rho_f in seen_rhos:
            raise ValueError(f"Duplicate workload_rho provided in rho_values: {rho}")
        seen_rhos.add(rho_f)
        validated.append(rho_f)
    return tuple(validated)


def _resolve_manifest_input(
    manifest: dict[str, Any] | None,
    manifest_path: str | Path | None,
    label: str,
) -> dict[str, Any] | None:
    """Resolve an optional manifest dict from in-memory dict or JSON file path."""
    if manifest is not None:
        return manifest
    if manifest_path is None:
        return None
    p = Path(manifest_path)
    if not p.is_file():
        raise ValueError(f"{label} manifest not found at: {manifest_path}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_calibration_seed_bounds(
    seed_min: int | None,
    seed_max: int | None,
    scenarios_config_path: str | Path | None,
) -> tuple[int, int]:
    """Resolve and validate calibration seed range bounds, optionally reading YAML keys."""
    yaml_data: dict[str, Any] = {}
    if scenarios_config_path is not None:
        cfg_path = Path(scenarios_config_path)
        if not cfg_path.is_file():
            raise ValueError(f"Scenarios config file not found: {scenarios_config_path}")
        import yaml

        with cfg_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if isinstance(loaded, dict):
            yaml_data = loaded

    raw_min = (
        seed_min
        if seed_min is not None
        else yaml_data.get("calibration_seed_min", DEFAULT_CALIBRATION_SEED_MIN)
    )
    raw_max = (
        seed_max
        if seed_max is not None
        else yaml_data.get("calibration_seed_max", DEFAULT_CALIBRATION_SEED_MAX)
    )

    resolved_min = _validate_strict_int_bound(raw_min, "seed_min", min_val=0)
    resolved_max = _validate_strict_int_bound(raw_max, "seed_max", min_val=0)
    if resolved_max < resolved_min:
        raise ValueError(
            f"Invalid calibration seed range: seed_max ({resolved_max}) < seed_min ({resolved_min})."
        )
    return resolved_min, resolved_max


def generate_scenario_manifests(
    validation_path: str | Path = "data/scenario_manifests/validation_manifest.json",
    test_path: str | Path = "data/scenario_manifests/test_manifest.json",
    capacities: Sequence[int] = (8, 9, 10, 11, 12),
    rho_values: Sequence[float] = (0.6, 0.9, 1.2),
    scenarios_per_cell: int = 5,
    val_seed_start: int = 100_001,
    test_seed_start: int = 200_001,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Generate deterministic, mutually disjoint validation and test scenario manifests.

    Covers:
        - All capacities B in {8, 9, 10, 11, 12} (trained {8, 10, 12} + held-out {9, 11})
        - Standard workload bands: Low (0.6), Medium (0.9), High (1.2)
        - Fixed 168h burn-in under Fixed Priority and 336h measured horizon

    Strict Generator Input Validation:
        - capacities: Validated against allowed set {8, 9, 10, 11, 12}, no duplicates, non-empty.
        - rho_values: Must be finite and strictly positive (> 0), no duplicates, non-empty.
        - scenarios_per_cell: Must be a positive strict integer (rejects bool).
        - val_seed_start, test_seed_start: Must be strict integers (rejects bool).
        - Non-overlapping seed ranges guaranteed between validation and test manifests.
        - Preserves exact user-provided ordering without silent re-sorting.

    Args:
        validation_path: Destination path for validation_manifest.json.
        test_path: Destination path for test_manifest.json.
        capacities: Sequence of bed capacities.
        rho_values: Sequence of offered load values.
        scenarios_per_cell: Number of independent random seeds per (B, rho) cell.
        val_seed_start: Starting integer seed for validation scenarios.
        test_seed_start: Starting integer seed for test scenarios.

    Returns:
        tuple[dict, dict]: (validation_manifest, test_manifest)
    """
    # 1. Validate capacities
    validated_caps = _validate_capacity_sequence(capacities, allowed_capacities={8, 9, 10, 11, 12})

    # 2. Validate rho_values
    validated_rhos = _validate_rho_sequence(rho_values, min_rho=0.0, min_inclusive=False)

    # 3. Validate scenarios_per_cell
    if not _is_strict_int(scenarios_per_cell) or scenarios_per_cell <= 0:
        raise ValueError(
            f"scenarios_per_cell must be a positive strict int (> 0), got {type(scenarios_per_cell).__name__}: {scenarios_per_cell}"
        )

    # 4. Validate seed start values
    if not _is_strict_int(val_seed_start):
        raise ValueError(f"val_seed_start must be strict int, got {type(val_seed_start).__name__}: {val_seed_start}")
    if not _is_strict_int(test_seed_start):
        raise ValueError(f"test_seed_start must be strict int, got {type(test_seed_start).__name__}: {test_seed_start}")

    # 5. Validate non-overlapping seed inventories between generated validation and test manifests
    total_scenarios = len(validated_caps) * len(validated_rhos) * scenarios_per_cell
    val_seed_set = set(range(val_seed_start, val_seed_start + total_scenarios))
    test_seed_set = set(range(test_seed_start, test_seed_start + total_scenarios))
    seed_overlap = val_seed_set.intersection(test_seed_set)
    if seed_overlap:
        raise ValueError(
            f"Generated validation and test seed inventories overlap: {sorted(seed_overlap)[:5]}... "
            f"({len(seed_overlap)} colliding seeds). val_seed_start={val_seed_start}, "
            f"test_seed_start={test_seed_start}, scenarios_per_manifest={total_scenarios}."
        )

    val_scenarios = []
    val_current_seed = val_seed_start
    for cap in validated_caps:
        for rho in validated_rhos:
            for rep in range(scenarios_per_cell):
                val_scenarios.append({
                    "scenario_id": f"val_B{cap}_rho{rho:.1f}_rep{rep+1}_s{val_current_seed}",
                    "bed_capacity": int(cap),
                    "workload_rho": float(rho),
                    "scenario_seed": int(val_current_seed),
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                })
                val_current_seed += 1

    val_manifest = {
        "manifest_id": "validation_manifest_v1",
        "description": "Validation scenario manifest for baseline tuning and checkpoint selection",
        "scenarios": val_scenarios,
    }

    test_scenarios = []
    test_current_seed = test_seed_start
    for cap in validated_caps:
        for rho in validated_rhos:
            for rep in range(scenarios_per_cell):
                test_scenarios.append({
                    "scenario_id": f"test_B{cap}_rho{rho:.1f}_rep{rep+1}_s{test_current_seed}",
                    "bed_capacity": int(cap),
                    "workload_rho": float(rho),
                    "scenario_seed": int(test_current_seed),
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                })
                test_current_seed += 1

    test_manifest = {
        "manifest_id": "test_manifest_v1",
        "description": "Held-out test scenario manifest for final evaluation (zero tuning/retraining)",
        "scenarios": test_scenarios,
    }

    # Verify schema and mutual disjointness prior to saving
    validate_manifest_schema(val_manifest)
    validate_manifest_schema(test_manifest)
    validate_manifest_disjointness(val_manifest, test_manifest)

    val_p = Path(validation_path)
    val_p.parent.mkdir(parents=True, exist_ok=True)
    with open(val_p, "w", encoding="utf-8") as f:
        json.dump(val_manifest, f, indent=2)

    test_p = Path(test_path)
    test_p.parent.mkdir(parents=True, exist_ok=True)
    with open(test_p, "w", encoding="utf-8") as f:
        json.dump(test_manifest, f, indent=2)

    return val_manifest, test_manifest


def generate_calibration_manifest(
    output_path: str | Path | None = None,
    capacities: Sequence[int] = DEFAULT_CALIBRATION_CAPACITIES,
    rho_values: Sequence[float] = DEFAULT_CALIBRATION_RHOS,
    scenarios_per_cell: int = DEFAULT_CALIBRATION_REPS_PER_CELL,
    seed_start: int = DEFAULT_CALIBRATION_SEED_START,
    seed_min: int | None = None,
    seed_max: int | None = None,
    validation_manifest_path: str | Path | None = "data/scenario_manifests/validation_manifest.json",
    test_manifest_path: str | Path | None = "data/scenario_manifests/test_manifest.json",
    val_manifest: dict[str, Any] | None = None,
    test_manifest: dict[str, Any] | None = None,
    scenarios_config_path: str | Path | None = None,
    excluded_seeds: Iterable[int] | None = None,
) -> dict[str, Any]:
    """
    Generate and validate a deterministic calibration scenario manifest.

    Follows the M1-approved Phase 3 calibration protocol:
        - Bed capacities B in {8, 10, 12} (capacities {9, 11} strictly held out)
        - Workload rho in {1.0, 1.1, 1.2, 1.3} (10 repetitions/cell -> 120 scenarios)
        - Burn-in 168h, measured horizon 336h
        - Calibration seed interval [300000, 399999] (compatible with future
          `calibration_seed_min` / `calibration_seed_max` in configs/scenarios.yaml)
        - Estimator RNG seed 340001 strictly excluded from generated episode seeds
        - Verified disjoint against validation and test manifests via
          `validate_manifest_disjointness()`.

    Args:
        output_path: Optional file destination to write the manifest JSON. If None,
            returns the validated manifest dictionary without writing to disk.
        capacities: Sequence of trained calibration capacities (subset of {8, 10, 12}).
        rho_values: Sequence of calibration workload rho values in [1.0, 1.3].
        scenarios_per_cell: Positive integer repetitions per (B, rho) cell.
        seed_start: Starting strict integer seed for sequential seed assignment.
        seed_min: Lower inclusive seed bound (defaults to YAML or 300_000).
        seed_max: Upper inclusive seed bound (defaults to YAML or 399_999).
        validation_manifest_path: Optional path to validation_manifest.json.
        test_manifest_path: Optional path to test_manifest.json.
        val_manifest: Optional in-memory validation manifest dict (overrides path).
        test_manifest: Optional in-memory test manifest dict (overrides path).
        scenarios_config_path: Optional YAML path to read `calibration_seed_min` /
            `calibration_seed_max` when `seed_min`/`seed_max` are None.
        excluded_seeds: Optional additional seeds to exclude from allocation.

    Returns:
        dict[str, Any]: Validated manifest dictionary following repository schema.

    Raises:
        ValueError: If capacities, rho_values, repetition counts, seed bounds,
            disjointness checks, or schema validation fail.
    """
    validated_caps = _validate_capacity_sequence(
        capacities, allowed_capacities={8, 10, 12}
    )
    validated_rhos = _validate_rho_sequence(
        rho_values, min_rho=1.0, min_inclusive=True, max_rho=1.3
    )
    reps = _validate_strict_int_bound(scenarios_per_cell, "scenarios_per_cell", min_val=1)
    start_seed = _validate_strict_int_bound(seed_start, "seed_start", min_val=0)
    bound_min, bound_max = _resolve_calibration_seed_bounds(
        seed_min, seed_max, scenarios_config_path
    )

    if start_seed < bound_min or start_seed > bound_max:
        raise ValueError(
            f"seed_start ({start_seed}) must lie within calibration seed range "
            f"[{bound_min}, {bound_max}]."
        )

    blocked_seeds: set[int] = {DEFAULT_E_S_ESTIMATOR_SEED}
    if excluded_seeds is not None:
        normalized_excl = _normalize_seed_inventory(excluded_seeds, "Excluded")
        if normalized_excl is not None:
            blocked_seeds.update(normalized_excl)

    total_scenarios = len(validated_caps) * len(validated_rhos) * reps
    allocated_seeds: list[int] = []
    candidate = start_seed
    while len(allocated_seeds) < total_scenarios:
        if candidate > bound_max:
            raise ValueError(
                f"Cannot allocate {total_scenarios} unique non-excluded calibration seeds "
                f"starting at {start_seed} within [{bound_min}, {bound_max}]."
            )
        if candidate not in blocked_seeds:
            allocated_seeds.append(int(candidate))
        candidate += 1

    cal_scenarios: list[dict[str, Any]] = []
    seed_iter = iter(allocated_seeds)
    for cap in validated_caps:
        for rho in validated_rhos:
            for rep in range(reps):
                sc_seed = next(seed_iter)
                cal_scenarios.append({
                    "scenario_id": f"cal_B{cap}_rho{rho:.1f}_rep{rep+1}_s{sc_seed}",
                    "bed_capacity": int(cap),
                    "workload_rho": float(rho),
                    "scenario_seed": int(sc_seed),
                    "burn_in_hours": 168,
                    "measured_hours": 336,
                })

    cal_manifest: dict[str, Any] = {
        "manifest_id": "calibration_manifest_v1",
        "description": (
            "Calibration scenario manifest for Fixed Priority hazard tuning "
            "(B in {8, 10, 12}, rho in {1.0, 1.1, 1.2, 1.3})"
        ),
        "scenarios": cal_scenarios,
    }

    validate_manifest_schema(cal_manifest)
    cal_seeds = [sc["scenario_seed"] for sc in cal_scenarios]
    if DEFAULT_E_S_ESTIMATOR_SEED in cal_seeds:
        raise ValueError(
            f"Estimator RNG seed {DEFAULT_E_S_ESTIMATOR_SEED} must never appear in calibration seeds."
        )

    resolved_val = _resolve_manifest_input(val_manifest, validation_manifest_path, "Validation")
    resolved_test = _resolve_manifest_input(test_manifest, test_manifest_path, "Test")
    if resolved_val is not None and resolved_test is not None:
        disjoint_report = validate_manifest_disjointness(
            resolved_val,
            resolved_test,
            calibration_seeds=cal_seeds,
        )
        if disjoint_report.calibration_disjoint is not True:
            raise ValueError("Calibration seeds failed manifest disjointness verification.")
    elif resolved_val is not None or resolved_test is not None:
        single_manifest, label = (
            (resolved_val, "Validation") if resolved_val is not None else (resolved_test, "Test")
        )
        assert single_manifest is not None
        validate_manifest_schema(single_manifest)
        existing_seeds = {sc["scenario_seed"] for sc in single_manifest["scenarios"]}
        overlap = existing_seeds.intersection(cal_seeds)
        if overlap:
            raise ValueError(f"{label} manifest overlaps with calibration seeds: {sorted(overlap)}")

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(cal_manifest, f, indent=2)
            f.write("\n")

    return cal_manifest


def _validate_strict_int_bound(val: Any, name: str, min_val: int) -> int:
    """Validate strict integer >= min_val, rejecting bool, floats, and strings."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(
            f"{name} must be a strict integer (not bool or float), "
            f"got {type(val).__name__}: {val!r}."
        )
    int_val = int(val)
    if int_val < min_val:
        comp = "> 0" if min_val == 1 else f">= {min_val}"
        raise ValueError(f"{name} must be {comp}, got {int_val}.")
    return int_val


def _validate_strict_finite_number(
    val: Any, name: str, *, min_val: float, strict_positive: bool = False
) -> float:
    """Validate finite numeric value (rejecting bool, NaN, Inf)."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"{name} must be a finite numeric value (not bool), "
            f"got {type(val).__name__}: {val!r}."
        )
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite (not NaN or Inf), got {val!r}.")
    if strict_positive:
        if num <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {num}.")
    elif num < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {num}.")
    return num


def _validate_estimator_config(
    cfg: Any,
) -> tuple[tuple[float, float, float], dict[str, float], float, float]:
    """Validate and extract immutable sampler configuration parameters."""
    for attr in ("class_mix", "mu_k", "gamma_cv", "gamma_alpha"):
        if not hasattr(cfg, attr):
            raise ValueError(f"Sampler configuration missing required attribute '{attr}'.")

    mix_raw = cfg.class_mix
    if not isinstance(mix_raw, Mapping):
        raise ValueError(
            f"class_mix must be a mapping, got {type(mix_raw).__name__}."
        )
    if set(mix_raw.keys()) != set(_CLASS_KEYS):
        raise ValueError(
            f"class_mix must contain exact keys {set(_CLASS_KEYS)}, got {set(mix_raw.keys())}."
        )

    probs_list: list[float] = []
    for k in _CLASS_KEYS:
        p = _validate_strict_finite_number(
            mix_raw[k], f"class_mix[{k!r}]", min_val=0.0, strict_positive=False
        )
        if p > 1.0:
            raise ValueError(f"class_mix[{k!r}] must be <= 1.0, got {p}.")
        probs_list.append(p)
    prob_sum = sum(probs_list)
    if abs(prob_sum - 1.0) > 1e-6:
        raise ValueError(f"class_mix probabilities must sum to 1.0, got {prob_sum}.")

    mu_raw = cfg.mu_k
    if not isinstance(mu_raw, Mapping):
        raise ValueError(f"mu_k must be a mapping, got {type(mu_raw).__name__}.")
    if set(mu_raw.keys()) != set(_CLASS_KEYS):
        raise ValueError(
            f"mu_k must contain exact keys {set(_CLASS_KEYS)}, got {set(mu_raw.keys())}."
        )
    mu_k = {
        k: _validate_strict_finite_number(
            mu_raw[k], f"mu_k[{k!r}]", min_val=0.0, strict_positive=True
        )
        for k in _CLASS_KEYS
    }

    gamma_cv = _validate_strict_finite_number(
        cfg.gamma_cv, "gamma_cv", min_val=0.0, strict_positive=True
    )
    gamma_alpha = _validate_strict_finite_number(
        cfg.gamma_alpha, "gamma_alpha", min_val=0.0, strict_positive=True
    )
    expected_alpha = 1.0 / (gamma_cv ** 2)
    if abs(gamma_alpha - expected_alpha) > 1e-9 * max(1.0, expected_alpha):
        raise ValueError(
            f"Sampler config gamma_alpha={gamma_alpha} is inconsistent with "
            f"1 / gamma_cv**2 = {expected_alpha} (gamma_cv={gamma_cv})."
        )

    return (probs_list[0], probs_list[1], probs_list[2]), mu_k, gamma_cv, gamma_alpha


def _compute_int_sample_stats(
    count: int, sum_vals: int, sum_sq: int
) -> tuple[float | None, float | None, float | None]:
    """Compute exact full-precision (mean, sample_std ddof=1, standard_error) from integer sums."""
    if count <= 0:
        return None, None, None
    mean = sum_vals / count
    if count < 2:
        return float(mean), None, None
    # Exact Python integer arithmetic avoids catastrophic floating-point cancellation
    numerator = count * sum_sq - sum_vals * sum_vals
    variance = max(0, numerator) / (count * (count - 1))
    std = math.sqrt(variance)
    se = std / math.sqrt(count)
    return float(mean), float(std), float(se)


def estimate_expected_rounded_stay(
    n_samples: int = DEFAULT_E_S_ESTIMATOR_SAMPLES,
    seed: int = DEFAULT_E_S_ESTIMATOR_SEED,
    env_config: EnvironmentConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Empirically estimate E[S_rounded] using Member 1's exact class and Gamma stay samplers.

    Specification: README v3.3.2 Section 4.3 and M1/M2 approved calibration protocol
    (default N = 1,000,000; dedicated estimator RNG seed = 340001).

    Uses a fresh dedicated np.random.default_rng(seed) instance per invocation, calls
    `medialloc.arrivals.sample_patient_classes` and `medialloc.patients.sample_stay_hours`,
    and accumulates exact integer moments online to avoid duplicate stay arrays.

    Args:
        n_samples: Positive strict integer number of Monte Carlo patient draws.
        seed: Non-negative strict integer seed for the isolated estimator RNG.
        env_config: Optional pre-loaded frozen EnvironmentConfig instance.
        config_path: Optional path to an environment YAML config file.

    Returns:
        dict[str, Any]: Full-precision JSON-serializable summary dictionary containing:
            n_samples, estimator_seed, overall_mean_rounded_stay_hours,
            overall_sample_std_hours, overall_standard_error_hours, class_counts,
            class_means_rounded_stay_hours, class_sample_std_hours,
            class_standard_error_hours, class_probabilities, empirical_class_proportions,
            gamma_cv, gamma_alpha, and mu_k.
            Note: For classes with 0 observations, mean/std/SE are None; for counts < 2,
            sample std (ddof=1) and standard error are None.

    Raises:
        ValueError: If n_samples, seed, config arguments, or sampler parameters are invalid.
    """
    n_int = _validate_strict_int_bound(n_samples, "n_samples", min_val=1)
    seed_int = _validate_strict_int_bound(seed, "seed", min_val=0)

    if env_config is not None and config_path is not None:
        raise ValueError("Specify at most one of 'env_config' or 'config_path'.")

    if env_config is not None:
        cfg: Any = env_config
    elif config_path is not None:
        resolved_path = Path(config_path)
        if not resolved_path.is_file():
            raise ValueError(f"Environment config file not found: {config_path}")
        cfg = load_environment_config(resolved_path)
    else:
        cfg = load_environment_config()

    class_probs, mu_k, gamma_cv, gamma_alpha = _validate_estimator_config(cfg)

    rng = np.random.default_rng(seed_int)
    sampled_classes = sample_patient_classes(n_int, rng, class_probs=class_probs)

    class_counts_arr = [0, 0, 0]
    class_sums_arr = [0, 0, 0]
    class_sum_sqs_arr = [0, 0, 0]

    for p_class in sampled_classes:
        cls_idx = int(p_class)
        stay = sample_stay_hours(p_class, rng, mu_k, gamma_alpha)
        class_counts_arr[cls_idx] += 1
        class_sums_arr[cls_idx] += stay
        class_sum_sqs_arr[cls_idx] += stay * stay

    del sampled_classes

    total_sum = sum(class_sums_arr)
    total_sum_sq = sum(class_sum_sqs_arr)
    overall_mean, overall_std, overall_se = _compute_int_sample_stats(
        n_int, total_sum, total_sum_sq
    )

    class_counts: dict[str, int] = {}
    class_means: dict[str, float | None] = {}
    class_stds: dict[str, float | None] = {}
    class_ses: dict[str, float | None] = {}

    for cls_enum, key in (
        (PatientClass.CRITICAL, "critical"),
        (PatientClass.URGENT, "urgent"),
        (PatientClass.STANDARD, "standard"),
    ):
        idx = int(cls_enum)
        cnt = class_counts_arr[idx]
        c_mean, c_std, c_se = _compute_int_sample_stats(
            cnt, class_sums_arr[idx], class_sum_sqs_arr[idx]
        )
        class_counts[key] = int(cnt)
        class_means[key] = c_mean
        class_stds[key] = c_std
        class_ses[key] = c_se

    return {
        "n_samples": n_int,
        "estimator_seed": seed_int,
        "overall_mean_rounded_stay_hours": overall_mean,
        "overall_sample_std_hours": overall_std,
        "overall_standard_error_hours": overall_se,
        "class_counts": class_counts,
        "class_means_rounded_stay_hours": class_means,
        "class_sample_std_hours": class_stds,
        "class_standard_error_hours": class_ses,
        "class_probabilities": {
            key: float(p) for key, p in zip(_CLASS_KEYS, class_probs)
        },
        "empirical_class_proportions": {
            key: float(class_counts[key] / n_int) for key in _CLASS_KEYS
        },
        "gamma_cv": gamma_cv,
        "gamma_alpha": gamma_alpha,
        "mu_k": mu_k,
    }


# ==============================================================================
# Phase 3 Calibration Pipeline, Strict Freeze Gate & CLI
# ==============================================================================


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _validate_commit_sha(commit_sha: Any) -> str:
    """Validate that commit_sha is an explicit 40-character hexadecimal Git SHA."""
    if not isinstance(commit_sha, str) or not _COMMIT_SHA_RE.fullmatch(commit_sha):
        raise CalibrationGateError(
            "Cannot certify freeze: `frozen_integration_commit_sha` must be an explicit "
            "40-character hexadecimal Git commit SHA."
        )
    return commit_sha


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk, failing closed if missing or unreadable."""
    if not path.is_file():
        raise CalibrationGateError(
            f"Cannot certify freeze: required file for SHA-256 hashing is missing: {path}."
        )
    digest = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
    except OSError as exc:
        raise CalibrationGateError(
            f"Cannot certify freeze: required file is unreadable ({path}): {exc}."
        ) from exc
    return digest.hexdigest()


def _write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write strict finite JSON atomically using a temporary sibling file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp_path.write_text(serialized, encoding="utf-8")
    tmp_path.replace(target)
    return target


def _filter_factory_kwargs(
    factory: Callable[..., Any],
    candidate_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Pass only non-None kwargs accepted by `factory`, never forwarding `manifest_path`."""
    clean = {k: v for k, v in candidate_kwargs.items() if v is not None and k != "manifest_path"}
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return clean
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return clean
    return {k: v for k, v in clean.items() if k in sig.parameters}


def scale_p0_k_preserving_ratios(
    p0_k: Mapping[str, float],
    scale_factor: float,
) -> dict[str, float]:
    """Scale baseline hazard rates `p0_k` uniformly while preserving class ratios."""
    factor = _validate_strict_finite_number(
        scale_factor, "scale_factor", min_val=0.0, strict_positive=True
    )
    if set(p0_k.keys()) != set(_CLASS_KEYS):
        raise ValueError(
            f"p0_k must contain exact keys {set(_CLASS_KEYS)}, got {set(p0_k.keys())}."
        )
    scaled: dict[str, float] = {}
    for key in _CLASS_KEYS:
        base_val = _validate_strict_finite_number(
            p0_k[key], f"p0_k[{key!r}]", min_val=0.0, strict_positive=True
        )
        new_val = float(base_val * factor)
        if not math.isfinite(new_val) or new_val <= 0.0 or new_val > 1.0:
            raise ValueError(
                f"Scaled p0_k[{key!r}]={new_val} (factor={factor}) must lie in (0.0, 1.0]."
            )
        scaled[key] = new_val
    return scaled


def validate_calibration_manifest_design(
    manifest: Mapping[str, Any],
    *,
    scenarios_config: ScenariosConfig | None = None,
    expected_capacities: Sequence[int] = DEFAULT_CALIBRATION_CAPACITIES,
    expected_rhos: Sequence[float] = DEFAULT_CALIBRATION_RHOS,
    expected_reps_per_cell: int = DEFAULT_CALIBRATION_REPS_PER_CELL,
) -> list[int]:
    """Validate approved 120-episode calibration manifest schema, cells, and seed bounds."""
    validate_manifest_schema(dict(manifest))
    scenarios = manifest["scenarios"]

    sc_cfg = scenarios_config or load_scenarios_config()
    cal_min = int(sc_cfg.calibration_seed_min)
    cal_max = int(sc_cfg.calibration_seed_max)

    cap_set = {int(c) for c in expected_capacities}
    rho_set = {float(r) for r in expected_rhos}
    expected_total = len(cap_set) * len(rho_set) * int(expected_reps_per_cell)
    if len(scenarios) != expected_total:
        raise CalibrationGateError(
            f"Calibration manifest must contain {expected_total} scenarios, found {len(scenarios)}."
        )

    cell_counts: dict[tuple[int, float], int] = {
        (int(b), float(r)): 0 for b in expected_capacities for r in expected_rhos
    }
    cal_seeds: list[int] = []
    for sc in scenarios:
        b = int(sc["bed_capacity"])
        rho = float(sc["workload_rho"])
        seed = int(sc["scenario_seed"])
        if b not in cap_set:
            raise CalibrationGateError(
                f"Calibration scenario {sc['scenario_id']!r} has invalid capacity B={b}; "
                f"expected subset of {sorted(cap_set)}."
            )
        if rho not in rho_set or rho < 1.0:
            raise CalibrationGateError(
                f"Calibration scenario {sc['scenario_id']!r} has invalid workload_rho={rho}; "
                f"expected rho >= 1.0 in {sorted(rho_set)}."
            )
        if seed == DEFAULT_E_S_ESTIMATOR_SEED:
            raise CalibrationGateError(
                f"Reserved estimator seed {DEFAULT_E_S_ESTIMATOR_SEED} cannot appear in calibration manifest."
            )
        if seed < cal_min or seed > cal_max:
            raise CalibrationGateError(
                f"Calibration seed {seed} in {sc['scenario_id']!r} falls outside "
                f"[{cal_min}, {cal_max}]."
            )
        cell_counts[(b, rho)] += 1
        cal_seeds.append(seed)

    bad_cells = {
        cell: cnt for cell, cnt in cell_counts.items() if cnt != expected_reps_per_cell
    }
    if bad_cells:
        raise CalibrationGateError(
            f"Calibration manifest cells do not each have {expected_reps_per_cell} repetitions: {bad_cells}."
        )
    return cal_seeds


def _validate_manifest_tier_seeds(
    manifest: Mapping[str, Any],
    *,
    label: str,
    seed_min: int,
    seed_max: int,
) -> set[int]:
    """Validate manifest schema, absence of estimator seed, and tier range containment."""
    validate_manifest_schema(dict(manifest))
    seeds: set[int] = set()
    for sc in manifest["scenarios"]:
        seed = int(sc["scenario_seed"])
        if seed == DEFAULT_E_S_ESTIMATOR_SEED:
            raise CalibrationGateError(
                f"{label} manifest contains reserved estimator seed {DEFAULT_E_S_ESTIMATOR_SEED}."
            )
        if seed < seed_min or seed > seed_max:
            raise CalibrationGateError(
                f"{label} manifest scenario {sc['scenario_id']!r} seed {seed} falls outside "
                f"configured range [{seed_min}, {seed_max}]."
            )
        seeds.add(seed)
    return seeds


def _load_seed_list_json(path: str | Path) -> list[Any]:
    """Load raw seed list from JSON list or `{'seeds': [...]}` object."""
    p = Path(path)
    if not p.is_file():
        raise CalibrationGateError(f"Training seed inventory file not found: {p}")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CalibrationGateError(f"Failed to parse training seed inventory JSON {p}: {exc}") from exc
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("seeds"), list):
        return payload["seeds"]
    raise CalibrationGateError(
        f"Training seed inventory {p} must be a JSON list or an object with a 'seeds' list."
    )


def derive_training_seed_schedule(
    *,
    experiments_config_path: str | Path = "configs/experiments.yaml",
    scenarios_config_path: str | Path = "configs/scenarios.yaml",
    validation_manifest_path: str | Path | None = "data/scenario_manifests/validation_manifest.json",
    test_manifest_path: str | Path | None = "data/scenario_manifests/test_manifest.json",
    calibration_seeds: Iterable[int] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Derive the reproducible Wave 1-3 training-episode seed schedule via `EpisodeSeedStream`.

    Fails closed with `CalibrationGateError` if any approved Wave 1-3 episode budget
    in `configs/experiments.yaml` is `null` rather than inventing budgets or substituting
    raw tier ranges.
    """
    exp_path = Path(experiments_config_path)
    exp_cfg = load_experiments_config(exp_path)
    sc_cfg = load_scenarios_config(Path(scenarios_config_path))

    wave_specs = (
        ("wave1", "A", exp_cfg.wave1_training_run_seeds, exp_cfg.episode_budget_wave1),
        ("wave2", "A", exp_cfg.wave2_training_run_seeds, exp_cfg.episode_budget_wave2),
        ("wave3", "B", exp_cfg.wave3_training_run_seeds, exp_cfg.episode_budget_wave3),
    )
    missing_budgets = [f"episode_budget_{w}" for w, _, _, budget in wave_specs if budget is None]
    if missing_budgets:
        raise CalibrationGateError(
            "Cannot derive training-episode seed schedule because approved episode budgets are unset "
            f"in `{exp_path}`: {missing_budgets} are null (pending Member 3/4 benchmarking). "
            "Do not substitute `range(0, 100000)` or fabricate budgets."
        )

    from medialloc.training._common import EpisodeSeedStream, collect_manifest_seeds

    excluded: set[int] = collect_manifest_seeds(validation_manifest_path, test_manifest_path) | {
        DEFAULT_E_S_ESTIMATOR_SEED
    }
    if calibration_seeds is not None:
        excluded |= _normalize_seed_inventory(calibration_seeds, "Calibration") or set()

    schedule_seeds: set[int] = set()
    wave_details: dict[str, Any] = {}
    for wave_name, experiment_id, run_seeds, budget in wave_specs:
        assert budget is not None
        per_wave_count = 0
        for run_seed in run_seeds:
            stream = EpisodeSeedStream(
                training_run_seed=int(run_seed),
                experiment=experiment_id,
                seed_min=int(sc_cfg.training_seed_min),
                seed_max=int(sc_cfg.training_seed_max),
                excluded_seeds=excluded,
            )
            for _ in range(int(budget)):
                spec = stream.next_episode_spec()
                schedule_seeds.add(int(spec["seed"]))
                per_wave_count += 1
        wave_details[wave_name] = {
            "experiment": experiment_id,
            "training_run_seeds": [int(s) for s in run_seeds],
            "episode_budget": int(budget),
            "episodes_drawn": per_wave_count,
        }

    ordered = sorted(schedule_seeds)
    provenance = {
        "source": "episode_seed_stream_schedule",
        "experiments_config_path": str(exp_path),
        "count": len(ordered),
        "min_seed": ordered[0] if ordered else None,
        "max_seed": ordered[-1] if ordered else None,
        "waves": wave_details,
    }
    return ordered, provenance


def _validate_training_seed_bounds(
    seeds: set[int],
    *,
    scenarios_config: ScenariosConfig,
) -> list[int]:
    """Ensure training seeds are non-empty, avoid estimator seed, and stay within tier bounds."""
    if not seeds:
        raise CalibrationGateError(
            "Training seed inventory is empty; cannot certify strict seed isolation."
        )
    tr_min = int(scenarios_config.training_seed_min)
    tr_max = int(scenarios_config.training_seed_max)
    if DEFAULT_E_S_ESTIMATOR_SEED in seeds:
        raise CalibrationGateError(
            f"Training seed inventory contains reserved estimator seed {DEFAULT_E_S_ESTIMATOR_SEED}."
        )
    out_of_bounds = sorted(s for s in seeds if s < tr_min or s > tr_max)
    if out_of_bounds:
        raise CalibrationGateError(
            f"Training seeds {out_of_bounds[:5]} fall outside configured training range "
            f"[{tr_min}, {tr_max}]."
        )
    return sorted(seeds)


def resolve_training_seed_inventory(
    *,
    training_seeds: Iterable[Any] | None = None,
    training_seeds_path: str | Path | None = None,
    log_dir: str | Path = "results/logs",
    experiments_config_path: str | Path = "configs/experiments.yaml",
    scenarios_config_path: str | Path = "configs/scenarios.yaml",
    validation_manifest_path: str | Path | None = "data/scenario_manifests/validation_manifest.json",
    test_manifest_path: str | Path | None = "data/scenario_manifests/test_manifest.json",
    calibration_seeds: Iterable[int] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Resolve a verified non-empty training-episode seed inventory without fabrication.

    Resolution order:
      1. Explicit `training_seeds` iterable (if provided).
      2. Explicit `training_seeds_path` JSON inventory file (if provided).
      3. Non-empty recorded training logs in `log_dir` via `collect_training_seeds_from_logs`.
      4. Deterministic `EpisodeSeedStream` schedule derived from approved Wave 1-3 budgets
         in `configs/experiments.yaml`.
    """
    sc_cfg = load_scenarios_config(Path(scenarios_config_path))

    if training_seeds is not None:
        seed_set = _normalize_seed_inventory(training_seeds, "Training") or set()
        validated = _validate_training_seed_bounds(seed_set, scenarios_config=sc_cfg)
        return validated, {
            "source": "explicit_training_seeds",
            "count": len(validated),
            "min_seed": validated[0],
            "max_seed": validated[-1],
        }

    if training_seeds_path is not None:
        raw_seeds = _load_seed_list_json(training_seeds_path)
        seed_set = _normalize_seed_inventory(raw_seeds, "Training") or set()
        validated = _validate_training_seed_bounds(seed_set, scenarios_config=sc_cfg)
        return validated, {
            "source": "training_seeds_file",
            "path": str(training_seeds_path),
            "count": len(validated),
            "min_seed": validated[0],
            "max_seed": validated[-1],
        }

    from medialloc.training._common import collect_training_seeds_from_logs

    logged_seeds = collect_training_seeds_from_logs(log_dir)
    if logged_seeds:
        seed_set = _normalize_seed_inventory(logged_seeds, "Training") or set()
        validated = _validate_training_seed_bounds(seed_set, scenarios_config=sc_cfg)
        return validated, {
            "source": "training_logs",
            "log_dir": str(log_dir),
            "count": len(validated),
            "min_seed": validated[0],
            "max_seed": validated[-1],
        }

    try:
        scheduled, provenance = derive_training_seed_schedule(
            experiments_config_path=experiments_config_path,
            scenarios_config_path=scenarios_config_path,
            validation_manifest_path=validation_manifest_path,
            test_manifest_path=test_manifest_path,
            calibration_seeds=calibration_seeds,
        )
    except CalibrationGateError as exc:
        raise CalibrationGateError(
            f"No recorded training-episode seed logs found in `{log_dir}`, and {exc}"
        ) from exc

    seed_set = _normalize_seed_inventory(scheduled, "Training") or set()
    validated = _validate_training_seed_bounds(seed_set, scenarios_config=sc_cfg)
    return validated, provenance


def validate_calibration_gate(
    *,
    env_config_path: str | Path = "configs/environment.yaml",
    scenarios_config_path: str | Path = "configs/scenarios.yaml",
    experiments_config_path: str | Path = "configs/experiments.yaml",
    validation_manifest_path: str | Path = "data/scenario_manifests/validation_manifest.json",
    test_manifest_path: str | Path = "data/scenario_manifests/test_manifest.json",
    calibration_manifest: Mapping[str, Any] | None = None,
    log_dir: str | Path = "results/logs",
    training_seeds: Iterable[Any] | None = None,
    training_seeds_path: str | Path | None = None,
    e_s_rounded_override: float | None = None,
) -> dict[str, Any]:
    """Run strict preflight & full seed-isolation checks prior to calibration execution."""
    env_cfg = load_environment_config(Path(env_config_path))
    if env_cfg.E_S_rounded is None and e_s_rounded_override is None:
        raise CalibrationGateError(
            f"`E_S_rounded` is null in `{env_config_path}` and no override was provided."
        )
    sc_cfg = load_scenarios_config(Path(scenarios_config_path))

    val_path = Path(validation_manifest_path)
    test_path = Path(test_manifest_path)
    if not val_path.is_file():
        raise CalibrationGateError(f"Validation manifest not found at: {val_path}")
    if not test_path.is_file():
        raise CalibrationGateError(f"Test manifest not found at: {test_path}")

    val_manifest = json.loads(val_path.read_text(encoding="utf-8"))
    test_manifest = json.loads(test_path.read_text(encoding="utf-8"))

    _validate_manifest_tier_seeds(
        val_manifest,
        label="Validation",
        seed_min=int(sc_cfg.validation_seed_min),
        seed_max=int(sc_cfg.validation_seed_max),
    )
    _validate_manifest_tier_seeds(
        test_manifest,
        label="Test",
        seed_min=int(sc_cfg.test_seed_min),
        seed_max=int(sc_cfg.test_seed_max),
    )

    if calibration_manifest is None:
        cal_manifest = generate_calibration_manifest(
            output_path=None,
            val_manifest=val_manifest,
            test_manifest=test_manifest,
            scenarios_config_path=scenarios_config_path,
        )
    else:
        cal_manifest = dict(calibration_manifest)

    cal_seeds = validate_calibration_manifest_design(cal_manifest, scenarios_config=sc_cfg)
    resolved_training_seeds, training_provenance = resolve_training_seed_inventory(
        training_seeds=training_seeds,
        training_seeds_path=training_seeds_path,
        log_dir=log_dir,
        experiments_config_path=experiments_config_path,
        scenarios_config_path=scenarios_config_path,
        validation_manifest_path=val_path,
        test_manifest_path=test_path,
        calibration_seeds=cal_seeds,
    )

    isolation_report = validate_manifest_disjointness(
        val_manifest,
        test_manifest,
        training_seeds=resolved_training_seeds,
        calibration_seeds=cal_seeds,
        require_full_isolation=True,
    )
    if not isolation_report.fully_isolated:
        raise CalibrationGateError(
            f"Strict seed isolation failed: {isolation_report.summary}"
        )

    return {
        "env_config": env_cfg,
        "scenarios_config": sc_cfg,
        "validation_manifest": val_manifest,
        "test_manifest": test_manifest,
        "calibration_manifest": cal_manifest,
        "calibration_seeds": cal_seeds,
        "training_seeds": resolved_training_seeds,
        "training_provenance": training_provenance,
        "isolation_report": isolation_report,
    }


def _resolve_episode_action_mask(env: Any, info: Mapping[str, Any]) -> np.ndarray:
    """Resolve boolean action mask from `info['action_mask']` or `env.action_masks()`."""
    raw = info.get("action_mask")
    if raw is None and hasattr(env, "action_masks"):
        raw = env.action_masks()
    if raw is None:
        raise CalibrationGateError("Environment did not expose `action_mask` or `action_masks()`.")
    mask = np.asarray(raw, dtype=bool)
    if mask.shape != (4,) or not bool(mask[3]):
        raise CalibrationGateError(f"Invalid action mask encountered during calibration: {mask!r}")
    return mask


def _select_fixed_priority_step(
    policy: Any,
    obs: np.ndarray,
    mask: np.ndarray,
    info: dict[str, Any],
) -> int:
    """Invoke FixedPriorityPolicy (or compatible mock policy) using its accepted signature."""
    select_fn = policy.select_action
    try:
        sig = inspect.signature(select_fn)
        params = sig.parameters
        if "info" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return int(select_fn(obs, mask, deterministic=True, info=info))
        if "deterministic" in params:
            return int(select_fn(obs, mask, deterministic=True))
    except (TypeError, ValueError):
        pass
    return int(select_fn(obs, mask))


def _normalize_class_counts(raw: Mapping[Any, Any]) -> dict[str, int]:
    """Normalize `{0/1/2 | '0'/'1'/'2' | 'critical'/'urgent'/'standard': count}` dict."""
    alias_to_key = {
        0: "critical",
        "0": "critical",
        "critical": "critical",
        1: "urgent",
        "1": "urgent",
        "urgent": "urgent",
        2: "standard",
        "2": "standard",
        "standard": "standard",
    }
    counts: dict[str, int] = {k: 0 for k in _CLASS_KEYS}
    for raw_key, raw_val in raw.items():
        norm_key = alias_to_key.get(raw_key)
        if norm_key is None:
            continue
        if not _is_strict_int(raw_val) or int(raw_val) < 0:
            raise CalibrationGateError(
                f"Invalid non-negative integer count for class {raw_key!r}: {raw_val!r}."
            )
        counts[norm_key] = int(raw_val)
    return counts


def _extract_episode_patients_if_available(env: Any) -> list[Any] | None:
    """Return full episode patient list if exposed by `env`, otherwise `None`."""
    target = getattr(env, "unwrapped", env)
    for attr in ("get_episode_patients", "all_patients", "episode_patients"):
        val = getattr(target, attr, None)
        if callable(val):
            patients = val()
            if patients is not None:
                return list(patients)
        elif isinstance(val, (list, tuple)):
            return list(val)
    return None


def _extract_episode_cohort_summary(
    env: Any,
    final_info: Mapping[str, Any],
    *,
    env_config: EnvironmentConfig,
    measured_hours: int = 336,
) -> dict[str, Any]:
    """Extract cohort arrivals, per-class adverse counts, and WAR using `medialloc.metrics`."""
    from medialloc.metrics import (
        CLASS_INT_TO_NAME,
        _extract_patient_class,
        _has_deteriorated,
        calculate_adverse_rates,
        calculate_war,
        filter_measured_cohort,
    )

    weights_by_int = {idx: float(env_config.class_weights[k]) for idx, k in enumerate(_CLASS_KEYS)}
    raw_patients = _extract_episode_patients_if_available(env)
    cohort_counts_info = final_info.get("cohort_counts")

    if raw_patients is not None:
        cohort = filter_measured_cohort(
            raw_patients,
            measured_start_hour=0,
            measured_end_hour=measured_hours,
        )
        arrivals_by_class: dict[str, int] = {k: 0 for k in _CLASS_KEYS}
        adverse_by_class: dict[str, int] = {k: 0 for k in _CLASS_KEYS}
        for patient in cohort:
            cls_idx = _extract_patient_class(patient)
            cls_key = CLASS_INT_TO_NAME.get(cls_idx, "standard")
            arrivals_by_class[cls_key] += 1
            if _has_deteriorated(patient):
                adverse_by_class[cls_key] += 1

        n_measured = len(cohort)
        total_adverse = sum(adverse_by_class.values())
        weighted_burden = float(
            sum(float(env_config.class_weights[k]) * adverse_by_class[k] for k in _CLASS_KEYS)
        )
        war = float(calculate_war(cohort, class_weights=weights_by_int))
        adverse_rates_pct = calculate_adverse_rates(cohort)
        adverse_rate = float(total_adverse / n_measured) if n_measured > 0 else 0.0

        if isinstance(cohort_counts_info, Mapping):
            info_arr = cohort_counts_info.get("measured_arrivals")
            if info_arr is not None and int(info_arr) != n_measured:
                raise CalibrationGateError(
                    f"Episode patient ledger count ({n_measured}) disagrees with "
                    f"final_info cohort_counts.measured_arrivals ({info_arr})."
                )
            info_adv_raw = cohort_counts_info.get("adverse_by_class")
            if isinstance(info_adv_raw, Mapping):
                info_adv = _normalize_class_counts(info_adv_raw)
                if info_adv != adverse_by_class:
                    raise CalibrationGateError(
                        f"Episode ledger adverse_by_class ({adverse_by_class}) disagrees with "
                        f"final_info ({info_adv})."
                    )

        return {
            "measured_arrivals": n_measured,
            "adverse_events": total_adverse,
            "adverse_rate": adverse_rate,
            "adverse_rate_pct": adverse_rate * 100.0,
            "weighted_adverse_burden": weighted_burden,
            "war": war,
            "arrivals_by_class": arrivals_by_class,
            "adverse_by_class": adverse_by_class,
            "per_class_adverse_rates": {
                k: (float(adverse_by_class[k] / arrivals_by_class[k]) if arrivals_by_class[k] > 0 else 0.0)
                for k in _CLASS_KEYS
            },
            "per_class_adverse_rates_pct": {
                k: float(adverse_rates_pct[k]) for k in _CLASS_KEYS
            },
        }

    if not isinstance(cohort_counts_info, Mapping):
        raise CalibrationGateError(
            "Episode completed without patient ledger (`get_episode_patients`/`all_patients`) "
            "or `final_info['cohort_counts']`."
        )
    raw_measured = cohort_counts_info.get("measured_arrivals")
    if not _is_strict_int(raw_measured) or int(raw_measured) < 0:
        raise CalibrationGateError(
            f"Invalid cohort_counts['measured_arrivals']: {raw_measured!r}."
        )
    n_measured = int(raw_measured)
    raw_adv_map = cohort_counts_info.get("adverse_by_class")
    if not isinstance(raw_adv_map, Mapping):
        raise CalibrationGateError(
            "Mock environment `cohort_counts` must supply `adverse_by_class`."
        )
    adverse_by_class = _normalize_class_counts(raw_adv_map)
    total_adverse = sum(adverse_by_class.values())
    weighted_burden = float(
        sum(float(env_config.class_weights[k]) * adverse_by_class[k] for k in _CLASS_KEYS)
    )
    war = float(weighted_burden / n_measured) if n_measured > 0 else 0.0
    adverse_rate = float(total_adverse / n_measured) if n_measured > 0 else 0.0

    raw_arr_map = cohort_counts_info.get("arrivals_by_class") or final_info.get("arrivals_by_class")
    arrivals_by_class_opt: dict[str, int] | None = (
        _normalize_class_counts(raw_arr_map) if isinstance(raw_arr_map, Mapping) else None
    )
    per_class_rates: dict[str, float] | None = None
    per_class_rates_pct: dict[str, float] | None = None
    if arrivals_by_class_opt is not None:
        per_class_rates = {
            k: (float(adverse_by_class[k] / arrivals_by_class_opt[k]) if arrivals_by_class_opt[k] > 0 else 0.0)
            for k in _CLASS_KEYS
        }
        per_class_rates_pct = {k: per_class_rates[k] * 100.0 for k in _CLASS_KEYS}

    return {
        "measured_arrivals": n_measured,
        "adverse_events": total_adverse,
        "adverse_rate": adverse_rate,
        "adverse_rate_pct": adverse_rate * 100.0,
        "weighted_adverse_burden": weighted_burden,
        "war": war,
        "arrivals_by_class": arrivals_by_class_opt,
        "adverse_by_class": adverse_by_class,
        "per_class_adverse_rates": per_class_rates,
        "per_class_adverse_rates_pct": per_class_rates_pct,
    }


def _pool_episode_group(
    records: Sequence[Mapping[str, Any]],
    *,
    env_config: EnvironmentConfig,
) -> dict[str, Any]:
    """Pool raw episode cohort counts cleanly across any group of episodes."""
    total_arrivals = sum(int(r["measured_arrivals"]) for r in records)
    total_adverse = sum(int(r["adverse_events"]) for r in records)
    total_weighted = float(sum(float(r["weighted_adverse_burden"]) for r in records))
    adverse_by_class = {
        k: sum(int(r["adverse_by_class"][k]) for r in records) for k in _CLASS_KEYS
    }

    has_class_arrivals = all(isinstance(r.get("arrivals_by_class"), Mapping) for r in records)
    arrivals_by_class: dict[str, int] | None = None
    per_class_rates: dict[str, float] | None = None
    per_class_rates_pct: dict[str, float] | None = None
    if has_class_arrivals:
        arrivals_by_class = {
            k: sum(int(r["arrivals_by_class"][k]) for r in records) for k in _CLASS_KEYS
        }
        per_class_rates = {
            k: (float(adverse_by_class[k] / arrivals_by_class[k]) if arrivals_by_class[k] > 0 else 0.0)
            for k in _CLASS_KEYS
        }
        per_class_rates_pct = {k: per_class_rates[k] * 100.0 for k in _CLASS_KEYS}

    if total_arrivals <= 0:
        raise CalibrationGateError(
            "Pooled calibration group recorded zero measured arrivals; cannot compute rates or WAR."
        )

    pooled_rate = float(total_adverse / total_arrivals)
    pooled_war = float(total_weighted / total_arrivals)
    expected_weighted = float(
        sum(float(env_config.class_weights[k]) * adverse_by_class[k] for k in _CLASS_KEYS)
    )
    if abs(total_weighted - expected_weighted) > 1e-9:
        raise CalibrationGateError(
            f"Pooled weighted burden inconsistency: {total_weighted} vs {expected_weighted}."
        )

    return {
        "episode_count": len(records),
        "measured_arrivals": total_arrivals,
        "adverse_events": total_adverse,
        "adverse_rate": pooled_rate,
        "adverse_rate_pct": pooled_rate * 100.0,
        "weighted_adverse_burden": total_weighted,
        "war": pooled_war,
        "arrivals_by_class": arrivals_by_class,
        "adverse_by_class": adverse_by_class,
        "per_class_adverse_rates": per_class_rates,
        "per_class_adverse_rates_pct": per_class_rates_pct,
    }


def aggregate_calibration_results(
    episode_records: Sequence[Mapping[str, Any]],
    *,
    env_config: EnvironmentConfig,
    adverse_rate_min: float = DEFAULT_ADVERSE_RATE_MIN,
    adverse_rate_max: float = DEFAULT_ADVERSE_RATE_MAX,
) -> dict[str, Any]:
    """Aggregate per-cell, per-class, and pooled (`rho >= 1.0`) calibration metrics."""
    if not episode_records:
        raise CalibrationGateError("Cannot aggregate an empty sequence of calibration episodes.")

    rho_ge_1 = [r for r in episode_records if float(r["workload_rho"]) >= 1.0]
    if not rho_ge_1:
        raise CalibrationGateError("No calibration episodes had workload_rho >= 1.0.")

    pooled_rho_ge_1 = _pool_episode_group(rho_ge_1, env_config=env_config)
    observed_rate = float(pooled_rho_ge_1["adverse_rate"])
    passed = bool(adverse_rate_min <= observed_rate <= adverse_rate_max)

    by_cell: dict[tuple[int, float], list[Mapping[str, Any]]] = {}
    for rec in episode_records:
        key = (int(rec["bed_capacity"]), float(rec["workload_rho"]))
        by_cell.setdefault(key, []).append(rec)

    cell_summaries: list[dict[str, Any]] = []
    for cap, rho in sorted(by_cell.keys()):
        cell_stats = _pool_episode_group(by_cell[(cap, rho)], env_config=env_config)
        cell_summaries.append(
            {
                "bed_capacity": cap,
                "workload_rho": rho,
                **cell_stats,
            }
        )

    return {
        "episode_count": len(episode_records),
        "pooled_rho_ge_1": pooled_rho_ge_1,
        "cells": cell_summaries,
        "acceptance": {
            "criterion": (
                f"pooled unweighted adverse-event rate (rho >= 1.0) in "
                f"[{adverse_rate_min * 100.0:.1f}%, {adverse_rate_max * 100.0:.1f}%]"
            ),
            "min_rate": float(adverse_rate_min),
            "max_rate": float(adverse_rate_max),
            "observed_rate": observed_rate,
            "observed_rate_pct": observed_rate * 100.0,
            "passed": passed,
        },
    }


def run_calibration_episodes(
    calibration_manifest: Mapping[str, Any],
    *,
    env_config: EnvironmentConfig,
    scenarios_config: ScenariosConfig | None = None,
    env_factory: Callable[..., Any] | None = None,
    policy: Any | None = None,
    reward_id: str = "R1",
    e_s_rounded_override: float | None = None,
) -> list[dict[str, Any]]:
    """Execute all calibration scenarios with FixedPriorityPolicy and `seed_role='calibration'`."""
    from medialloc.baselines.fixed_priority import FixedPriorityPolicy

    if env_factory is None:
        from medialloc.environment import make_env

        active_factory: Callable[..., Any] = make_env
    else:
        active_factory = env_factory

    active_policy = policy if policy is not None else FixedPriorityPolicy()
    measured_hours = int(env_config.measured_hours)
    episode_records: list[dict[str, Any]] = []

    for sc in calibration_manifest["scenarios"]:
        cap = int(sc["bed_capacity"])
        rho = float(sc["workload_rho"])
        seed = int(sc["scenario_seed"])

        kwargs = _filter_factory_kwargs(
            active_factory,
            {
                "reward_id": reward_id,
                "B": cap,
                "rho": rho,
                "seed_role": "calibration",
                "env_config": env_config,
                "scenarios_config": scenarios_config,
                "E_S_rounded_override": e_s_rounded_override,
            },
        )
        env = active_factory(**kwargs)
        try:
            obs, info = env.reset(seed=seed)
            obs_arr = np.asarray(obs, dtype=np.float32)
            done = False
            steps = 0
            final_info: dict[str, Any] = dict(info)

            while not done:
                mask = _resolve_episode_action_mask(env, final_info)
                action = _select_fixed_priority_step(active_policy, obs_arr, mask, final_info)
                if not bool(mask[action]):
                    raise CalibrationGateError(
                        f"FixedPriority selected invalid action {action} under mask {mask.tolist()}."
                    )
                next_obs, _reward, terminated, truncated, next_info = env.step(action)
                obs_arr = np.asarray(next_obs, dtype=np.float32)
                done = bool(terminated or truncated)
                final_info = dict(next_info)
                steps += 1

            cohort_summary = _extract_episode_cohort_summary(
                env,
                final_info,
                env_config=env_config,
                measured_hours=measured_hours,
            )
        finally:
            env.close()

        episode_records.append(
            {
                "scenario_id": str(sc["scenario_id"]),
                "bed_capacity": cap,
                "workload_rho": rho,
                "scenario_seed": seed,
                "steps": steps,
                **cohort_summary,
            }
        )

    return episode_records


def _propose_next_p0_scale(
    *,
    current_scale: float,
    current_rate: float,
    low_bracket: tuple[float, float] | None,
    high_bracket: tuple[float, float] | None,
    max_scale: float,
    min_rate: float,
    max_rate: float,
) -> float | None:
    """Propose next uniform multiplier for `p0_k` targeting midpoint of `[min_rate, max_rate]`."""
    target = 0.5 * (min_rate + max_rate)
    if low_bracket is not None and high_bracket is not None:
        s_lo, r_lo = low_bracket
        s_hi, r_hi = high_bracket
        if abs(s_hi - s_lo) <= 1e-12:
            return None
        if abs(r_hi - r_lo) > 1e-9:
            secant = s_lo + (target - r_lo) * (s_hi - s_lo) / (r_hi - r_lo)
        else:
            secant = 0.5 * (s_lo + s_hi)
        margin = 0.1 * (s_hi - s_lo)
        return float(min(s_hi - margin, max(s_lo + margin, secant)))

    if current_rate <= 1e-9:
        proposed = current_scale * 4.0
    else:
        ratio = max(0.2, min(5.0, target / current_rate))
        proposed = current_scale * ratio
    proposed = min(proposed, max_scale)
    if abs(proposed - current_scale) <= 1e-12:
        return None
    return float(proposed)


def _build_calibration_report(
    *,
    gate: Mapping[str, Any],
    calibration_manifest_path: Path,
    calibrated_env_config: EnvironmentConfig,
    initial_p0_k: Mapping[str, float],
    aggregated: Mapping[str, Any],
    episode_records: Sequence[Mapping[str, Any]],
    tuning_history: Sequence[Mapping[str, Any]],
    adjustment_applied: bool,
    e_s_result: Mapping[str, Any],
    e_s_rounded_override: float | None = None,
) -> dict[str, Any]:
    """Assemble the complete `results/calibration_report.json` payload."""
    acceptance = dict(aggregated["acceptance"])
    cal_manifest = gate["calibration_manifest"]
    env_cfg: EnvironmentConfig = gate["env_config"]
    sc_cfg: ScenariosConfig = gate["scenarios_config"]
    if calibrated_env_config.E_S_rounded is not None:
        e_s_val = float(calibrated_env_config.E_S_rounded)
    elif e_s_rounded_override is not None:
        e_s_val = float(e_s_rounded_override)
    else:
        e_s_val = float(e_s_result["overall_mean_rounded_stay_hours"])
    return {
        "schema_version": "1.0",
        "status": "passed" if acceptance["passed"] else "failed",
        "generated_at_utc": _utc_now_iso(),
        "calibration_manifest_id": cal_manifest["manifest_id"],
        "calibration_manifest_path": str(calibration_manifest_path),
        "calibration_seeds": list(gate["calibration_seeds"]),
        "estimator_seed_excluded": DEFAULT_E_S_ESTIMATOR_SEED,
        "acceptance": acceptance,
        "parameters": {
            "E_S_rounded": e_s_val,
            "T_SLA_k": dict(env_cfg.T_SLA_k),
            "T_haz_k": dict(env_cfg.T_haz_k),
            "initial_p0_k": {k: float(initial_p0_k[k]) for k in _CLASS_KEYS},
            "calibrated_p0_k": {k: float(calibrated_env_config.p0_k[k]) for k in _CLASS_KEYS},
            "adjustment_applied": adjustment_applied,
            "class_mix": dict(env_cfg.class_mix),
            "class_weights": dict(env_cfg.class_weights),
            "queue_norm_const": float(env_cfg.queue_norm_const),
            "burn_in_hours": int(env_cfg.burn_in_hours),
            "measured_hours": int(env_cfg.measured_hours),
        },
        "e_s_rounded_estimator": dict(e_s_result),
        "seed_isolation": gate["isolation_report"].to_dict(),
        "seed_ranges": {
            "training": [int(sc_cfg.training_seed_min), int(sc_cfg.training_seed_max)],
            "validation": [int(sc_cfg.validation_seed_min), int(sc_cfg.validation_seed_max)],
            "test": [int(sc_cfg.test_seed_min), int(sc_cfg.test_seed_max)],
            "calibration": [int(sc_cfg.calibration_seed_min), int(sc_cfg.calibration_seed_max)],
        },
        "training_seed_provenance": dict(gate["training_provenance"]),
        "pooled_rho_ge_1": dict(aggregated["pooled_rho_ge_1"]),
        "cells": list(aggregated["cells"]),
        "tuning_history": list(tuning_history),
        "episodes": list(episode_records),
    }


def write_freeze_record(
    freeze_record_path: str | Path,
    *,
    report: Mapping[str, Any],
    calibration_report_path: str | Path,
    calibration_manifest_path: str | Path,
    validation_manifest_path: str | Path,
    test_manifest_path: str | Path,
    env_config_path: str | Path,
    scenarios_config_path: str | Path,
    rewards_config_path: str | Path,
    experiments_config_path: str | Path,
    frozen_integration_commit_sha: str,
    env_config: EnvironmentConfig,
    expected_episode_count: int = 120,
    source_root: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed writer for `results/freeze_record.json`."""
    validated_commit_sha = _validate_commit_sha(frozen_integration_commit_sha)
    cal_manifest_p = Path(calibration_manifest_path)
    cal_report_p = Path(calibration_report_path)
    if not cal_manifest_p.is_file():
        raise CalibrationGateError(
            f"Cannot certify freeze: calibration manifest missing at {cal_manifest_p}."
        )
    if not cal_report_p.is_file():
        raise CalibrationGateError(
            f"Cannot certify freeze: calibration report missing at {cal_report_p}."
        )
    if not report.get("calibration_seeds") or len(report["episodes"]) != expected_episode_count:
        raise CalibrationGateError(
            f"Cannot certify freeze: expected {expected_episode_count} completed episodes, "
            f"got {len(report.get('episodes', []))}."
        )
    isolation = report.get("seed_isolation") or {}
    if isolation.get("fully_isolated") is not True:
        raise CalibrationGateError(
            "Cannot certify freeze: strict seed isolation is not `fully_isolated=True`."
        )
    acceptance = report.get("acceptance") or {}
    if acceptance.get("passed") is not True:
        raise CalibrationGateError(
            "Cannot certify freeze: calibration acceptance criteria did not pass."
        )

    repo_root = Path(source_root) if source_root is not None else Path(".")
    source_hashes = {
        rel_path: _sha256_file(repo_root / rel_path)
        for rel_path in LOCKED_SIMULATION_SOURCE_FILES
    }
    artifact_hashes = {
        "validation_manifest_sha256": _sha256_file(Path(validation_manifest_path)),
        "test_manifest_sha256": _sha256_file(Path(test_manifest_path)),
        "calibration_manifest_sha256": _sha256_file(cal_manifest_p),
        "calibration_report_sha256": _sha256_file(cal_report_p),
        "environment_config_sha256": _sha256_file(Path(env_config_path)),
        "scenarios_config_sha256": _sha256_file(Path(scenarios_config_path)),
        "rewards_config_sha256": _sha256_file(Path(rewards_config_path)),
        "experiments_config_sha256": _sha256_file(Path(experiments_config_path)),
    }

    params = report["parameters"]
    freeze_payload = {
        "schema_version": "1.0",
        "freeze_certified": True,
        "frozen_at_utc": _utc_now_iso(),
        "frozen_integration_commit_sha": validated_commit_sha,
        "calibration_report_path": str(cal_report_p),
        "calibration_manifest_path": str(cal_manifest_p),
        "calibration_manifest_id": report["calibration_manifest_id"],
        "calibration_seeds": list(report["calibration_seeds"]),
        "estimator_seed": DEFAULT_E_S_ESTIMATOR_SEED,
        "E_S_rounded": params["E_S_rounded"],
        "e_s_rounded_estimator": dict(report["e_s_rounded_estimator"]),
        "environment_parameters": {
            "bed_capacities": list(env_config.bed_capacities),
            "train_capacities": list(env_config.train_capacities),
            "heldout_capacities": list(env_config.heldout_capacities),
            "burn_in_hours": int(env_config.burn_in_hours),
            "measured_hours": int(env_config.measured_hours),
            "gamma_cv": float(env_config.gamma_cv),
            "gamma_alpha": float(env_config.gamma_alpha),
            "mu_k": dict(env_config.mu_k),
            "queue_norm_const": float(env_config.queue_norm_const),
            "class_mix": dict(env_config.class_mix),
            "class_weights": dict(env_config.class_weights),
            "T_SLA_k": dict(env_config.T_SLA_k),
            "T_haz_k": dict(params["T_haz_k"]),
            "initial_p0_k": dict(params["initial_p0_k"]),
            "p0_k": dict(params["calibrated_p0_k"]),
            "adjustment_applied": bool(params["adjustment_applied"]),
        },
        "seed_isolation": dict(isolation),
        "seed_ranges": dict(report["seed_ranges"]),
        "training_seed_inventory": dict(report["training_seed_provenance"]),
        "calibration_results": {
            "episode_count": len(report["episodes"]),
            "pooled_rho_ge_1": dict(report["pooled_rho_ge_1"]),
            "cells": list(report["cells"]),
            "acceptance": dict(acceptance),
            "tuning_attempts": len(report["tuning_history"]),
        },
        "source_hashes": source_hashes,
        "artifact_hashes": artifact_hashes,
    }
    _write_json_atomic(freeze_record_path, freeze_payload)
    return freeze_payload


def run_calibration_pipeline(
    *,
    freeze_record_path: str | Path = DEFAULT_FREEZE_RECORD_PATH,
    calibration_report_path: str | Path = DEFAULT_CALIBRATION_REPORT_PATH,
    calibration_manifest_path: str | Path = DEFAULT_CALIBRATION_MANIFEST_PATH,
    validation_manifest_path: str | Path = "data/scenario_manifests/validation_manifest.json",
    test_manifest_path: str | Path = "data/scenario_manifests/test_manifest.json",
    env_config_path: str | Path = "configs/environment.yaml",
    scenarios_config_path: str | Path = "configs/scenarios.yaml",
    rewards_config_path: str | Path = "configs/rewards.yaml",
    experiments_config_path: str | Path = "configs/experiments.yaml",
    frozen_integration_commit_sha: str | None = None,
    source_root: str | Path | None = None,
    log_dir: str | Path = "results/logs",
    training_seeds: Iterable[Any] | None = None,
    training_seeds_path: str | Path | None = None,
    env_factory: Callable[..., Any] | None = None,
    policy: Any | None = None,
    reward_id: str = "R1",
    auto_tune: bool = True,
    max_tune_iterations: int = 5,
    estimator_samples: int = DEFAULT_E_S_ESTIMATOR_SAMPLES,
    e_s_rounded_override: float | None = None,
) -> dict[str, Any]:
    """Execute strict calibration preflight, 120-episode calibration, reporting, and freeze."""
    tune_iters = _validate_strict_int_bound(max_tune_iterations, "max_tune_iterations", min_val=0)
    est_n = _validate_strict_int_bound(estimator_samples, "estimator_samples", min_val=1)

    gate = validate_calibration_gate(
        env_config_path=env_config_path,
        scenarios_config_path=scenarios_config_path,
        experiments_config_path=experiments_config_path,
        validation_manifest_path=validation_manifest_path,
        test_manifest_path=test_manifest_path,
        log_dir=log_dir,
        training_seeds=training_seeds,
        training_seeds_path=training_seeds_path,
        e_s_rounded_override=e_s_rounded_override,
    )

    cal_manifest_p = _write_json_atomic(calibration_manifest_path, gate["calibration_manifest"])
    base_env_cfg: EnvironmentConfig = gate["env_config"]
    sc_cfg: ScenariosConfig = gate["scenarios_config"]
    initial_p0_k = {k: float(base_env_cfg.p0_k[k]) for k in _CLASS_KEYS}

    e_s_result = estimate_expected_rounded_stay(
        n_samples=est_n,
        seed=DEFAULT_E_S_ESTIMATOR_SEED,
        env_config=base_env_cfg,
    )

    scale = 1.0
    max_scale = (1.0 - 1e-12) / max(initial_p0_k.values())
    low_bracket: tuple[float, float] | None = None
    high_bracket: tuple[float, float] | None = None
    tuning_history: list[dict[str, Any]] = []

    current_env_cfg = base_env_cfg
    current_episodes: list[dict[str, Any]] = []
    current_agg: dict[str, Any] = {}

    attempts = 1 + (tune_iters if auto_tune else 0)
    for attempt_idx in range(attempts):
        scaled_p0 = (
            dict(initial_p0_k)
            if attempt_idx == 0
            else scale_p0_k_preserving_ratios(initial_p0_k, scale)
        )
        current_env_cfg = replace(base_env_cfg, p0_k=scaled_p0)
        current_episodes = run_calibration_episodes(
            gate["calibration_manifest"],
            env_config=current_env_cfg,
            scenarios_config=sc_cfg,
            env_factory=env_factory,
            policy=policy,
            reward_id=reward_id,
            e_s_rounded_override=e_s_rounded_override,
        )
        current_agg = aggregate_calibration_results(
            current_episodes,
            env_config=current_env_cfg,
        )
        pooled = current_agg["pooled_rho_ge_1"]
        acc = current_agg["acceptance"]
        obs_rate = float(pooled["adverse_rate"])

        tuning_history.append(
            {
                "attempt": attempt_idx,
                "scale_factor": float(scale),
                "p0_k": dict(scaled_p0),
                "T_haz_k": dict(current_env_cfg.T_haz_k),
                "measured_arrivals": int(pooled["measured_arrivals"]),
                "adverse_events": int(pooled["adverse_events"]),
                "pooled_adverse_rate": obs_rate,
                "pooled_adverse_rate_pct": float(pooled["adverse_rate_pct"]),
                "pooled_war": float(pooled["war"]),
                "acceptance_passed": bool(acc["passed"]),
            }
        )
        if acc["passed"] or not auto_tune or attempt_idx == attempts - 1:
            break

        if obs_rate < DEFAULT_ADVERSE_RATE_MIN:
            low_bracket = (scale, obs_rate)
        else:
            high_bracket = (scale, obs_rate)

        next_scale = _propose_next_p0_scale(
            current_scale=scale,
            current_rate=obs_rate,
            low_bracket=low_bracket,
            high_bracket=high_bracket,
            max_scale=max_scale,
            min_rate=DEFAULT_ADVERSE_RATE_MIN,
            max_rate=DEFAULT_ADVERSE_RATE_MAX,
        )
        if next_scale is None:
            break
        scale = next_scale

    adjustment_applied = len(tuning_history) > 1 and dict(current_env_cfg.p0_k) != initial_p0_k
    report = _build_calibration_report(
        gate=gate,
        calibration_manifest_path=cal_manifest_p,
        calibrated_env_config=current_env_cfg,
        initial_p0_k=initial_p0_k,
        aggregated=current_agg,
        episode_records=current_episodes,
        tuning_history=tuning_history,
        adjustment_applied=adjustment_applied,
        e_s_result=e_s_result,
        e_s_rounded_override=e_s_rounded_override,
    )
    cal_report_p = _write_json_atomic(calibration_report_path, report)

    if not current_agg["acceptance"]["passed"]:
        raise CalibrationGateError(
            "Calibration acceptance criterion failed: pooled unweighted adverse-event rate for "
            f"rho >= 1.0 was {current_agg['pooled_rho_ge_1']['adverse_rate_pct']:.3f}%, "
            "outside the required [5.0%, 15.0%] range. "
            f"Report saved to `{cal_report_p}`; freeze record was NOT generated."
        )

    freeze_record = write_freeze_record(
        freeze_record_path,
        report=report,
        calibration_report_path=cal_report_p,
        calibration_manifest_path=cal_manifest_p,
        validation_manifest_path=validation_manifest_path,
        test_manifest_path=test_manifest_path,
        env_config_path=env_config_path,
        scenarios_config_path=scenarios_config_path,
        rewards_config_path=rewards_config_path,
        experiments_config_path=experiments_config_path,
        frozen_integration_commit_sha=frozen_integration_commit_sha,  # type: ignore[arg-type]
        env_config=base_env_cfg,
        expected_episode_count=len(gate["calibration_manifest"]["scenarios"]),
        source_root=source_root,
    )
    return {
        "status": "passed",
        "calibration_manifest_path": str(cal_manifest_p),
        "calibration_report_path": str(cal_report_p),
        "freeze_record_path": str(freeze_record_path),
        "calibration_report": report,
        "freeze_record": freeze_record,
    }


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `python -m medialloc.evaluation.calibrate`."""
    parser = argparse.ArgumentParser(
        description="MediAlloc Phase 3 calibration, strict seed-isolation gate, and freeze generator."
    )
    parser.add_argument(
        "--output",
        "--freeze-record",
        dest="output",
        default=str(DEFAULT_FREEZE_RECORD_PATH),
        help="Destination path for results/freeze_record.json.",
    )
    parser.add_argument(
        "--calibration-report",
        default=str(DEFAULT_CALIBRATION_REPORT_PATH),
        help="Destination path for results/calibration_report.json.",
    )
    parser.add_argument(
        "--calibration-manifest",
        default=str(DEFAULT_CALIBRATION_MANIFEST_PATH),
        help="Destination path for data/scenario_manifests/calibration_manifest.json.",
    )
    parser.add_argument(
        "--val-manifest",
        default="data/scenario_manifests/validation_manifest.json",
        help="Path to validation_manifest.json.",
    )
    parser.add_argument(
        "--test-manifest",
        default="data/scenario_manifests/test_manifest.json",
        help="Path to test_manifest.json.",
    )
    parser.add_argument(
        "--env-config",
        default="configs/environment.yaml",
        help="Path to configs/environment.yaml.",
    )
    parser.add_argument(
        "--scenarios-config",
        default="configs/scenarios.yaml",
        help="Path to configs/scenarios.yaml.",
    )
    parser.add_argument(
        "--experiments-config",
        default="configs/experiments.yaml",
        help="Path to configs/experiments.yaml.",
    )
    parser.add_argument(
        "--rewards-config",
        default="configs/rewards.yaml",
        help="Path to configs/rewards.yaml.",
    )
    parser.add_argument(
        "--frozen-commit-sha",
        default=None,
        help="Explicit 40-character hexadecimal Git commit SHA for freeze certification.",
    )
    parser.add_argument(
        "--log-dir",
        default="results/logs",
        help="Training log directory containing *_seed_inventory.json or *_episodes.csv.",
    )
    parser.add_argument(
        "--training-seeds",
        default=None,
        help="Optional explicit JSON file containing approved training-episode seeds.",
    )
    parser.add_argument(
        "--reward",
        choices=["R1", "R2", "R3"],
        default="R1",
        help="Reward variant used when instantiating calibration environments.",
    )
    parser.add_argument(
        "--no-auto-tune",
        dest="auto_tune",
        action="store_false",
        default=True,
        help="Disable ratio-preserving p0_k adjustments when initial pooled rate is outside 5-15%%.",
    )
    parser.add_argument(
        "--max-tune-iterations",
        type=int,
        default=5,
        help="Maximum ratio-preserving p0_k tuning reruns after initial baseline evaluation.",
    )
    parser.add_argument(
        "--estimator-samples",
        type=int,
        default=DEFAULT_E_S_ESTIMATOR_SAMPLES,
        help="Monte Carlo draws for empirical E[S_rounded] verification.",
    )
    parser.add_argument(
        "--e-s-rounded-override",
        type=float,
        default=None,
        help="Optional positive E[S_rounded] override (only when YAML E_S_rounded is null).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m medialloc.evaluation.calibrate`."""
    parser = build_argument_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.max_tune_iterations < 0:
        parser.error("--max-tune-iterations must be >= 0.")
    if args.estimator_samples < 1:
        parser.error("--estimator-samples must be >= 1.")
    if args.e_s_rounded_override is not None and (
        not math.isfinite(args.e_s_rounded_override) or args.e_s_rounded_override <= 0.0
    ):
        parser.error("--e-s-rounded-override must be finite and > 0.")

    try:
        outcome = run_calibration_pipeline(
            freeze_record_path=args.output,
            calibration_report_path=args.calibration_report,
            calibration_manifest_path=args.calibration_manifest,
            validation_manifest_path=args.val_manifest,
            test_manifest_path=args.test_manifest,
            env_config_path=args.env_config,
            scenarios_config_path=args.scenarios_config,
            rewards_config_path=args.rewards_config,
            experiments_config_path=args.experiments_config,
            frozen_integration_commit_sha=args.frozen_commit_sha,
            log_dir=args.log_dir,
            training_seeds_path=args.training_seeds,
            reward_id=args.reward,
            auto_tune=args.auto_tune,
            max_tune_iterations=args.max_tune_iterations,
            estimator_samples=args.estimator_samples,
            e_s_rounded_override=args.e_s_rounded_override,
        )
    except Exception as exc:
        print(f"[CALIBRATION BLOCKED / FAILED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    report = outcome["calibration_report"]
    summary = {
        "status": outcome["status"],
        "freeze_record_path": outcome["freeze_record_path"],
        "calibration_report_path": outcome["calibration_report_path"],
        "calibration_manifest_path": outcome["calibration_manifest_path"],
        "pooled_rho_ge_1": report["pooled_rho_ge_1"],
        "acceptance": report["acceptance"],
        "adjustment_applied": report["parameters"]["adjustment_applied"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
