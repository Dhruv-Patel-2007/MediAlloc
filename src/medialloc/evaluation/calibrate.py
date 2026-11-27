"""
Calibration, Scenario Manifests & Freeze Utilities for MediAlloc.
Specification: Master Blueprint v3.3.2 Sections 4.3, 4.4, 5.1, 9.2, 13.

Phase 1 Scope:
- Scenario manifest generation and schema/disjointness validation.
- Preserves explicit dependency documentation for Member 1's Gamma stay sampler
  (per Member 2 Phase 1 Implementation Constraint 1).
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence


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
        - When training_seeds or calibration_seeds are None, those checks are explicitly
          recorded as NOT VERIFIED (None).
        - fully_isolated is False unless both training and calibration inventories
          are actually supplied and verified disjoint.
        - If require_full_isolation=True (mandatory for freeze gate), raises ValueError
          if training_seeds or calibration_seeds are unsupplied.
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
        ValueError: If seed collisions are found or required inventories are missing.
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

    # Check for require_full_isolation enforcement
    if require_full_isolation:
        if training_seeds is None or calibration_seeds is None:
            raise ValueError(
                "Full isolation check requires actual training_seeds and calibration_seeds inventories. "
                "Missing inventories cannot be certified for freeze."
            )

    # Normalize and validate training_seeds exactly once (supporting one-pass generators)
    train_set: set[int] | None = None
    train_supplied = training_seeds is not None
    if train_supplied:
        train_set = set()
        for idx, s in enumerate(training_seeds):  # type: ignore[union-attr]
            if not _is_strict_int(s):
                raise ValueError(
                    f"Training seed inventory contains invalid seed at index {idx}: {s!r} "
                    f"of type {type(s).__name__}. Must be strict int (booleans rejected)."
                )
            train_set.add(s)

    # Normalize and validate calibration_seeds exactly once (supporting one-pass generators)
    cal_set: set[int] | None = None
    cal_supplied = calibration_seeds is not None
    if cal_supplied:
        cal_set = set()
        for idx, s in enumerate(calibration_seeds):  # type: ignore[union-attr]
            if not _is_strict_int(s):
                raise ValueError(
                    f"Calibration seed inventory contains invalid seed at index {idx}: {s!r} "
                    f"of type {type(s).__name__}. Must be strict int (booleans rejected)."
                )
            cal_set.add(s)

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

    # Fully isolated ONLY if all 3 tiers are supplied and verified
    fully_isolated = bool(val_vs_test_ok and train_ok is True and cal_ok is True)

    parts = ["Val vs Test: DISJOINT"]
    if train_supplied:
        parts.append("Training: DISJOINT")
    else:
        parts.append("Training: NOT VERIFIED (inventory unsupplied)")

    if cal_supplied:
        parts.append("Calibration: DISJOINT")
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
    if not isinstance(capacities, (list, tuple)):
        raise ValueError(f"capacities must be a sequence of ints, got {type(capacities).__name__}")
    if len(capacities) == 0:
        raise ValueError("capacities sequence must not be empty")

    allowed_capacities = {8, 9, 10, 11, 12}
    seen_caps: set[int] = set()
    for c in capacities:
        if not _is_strict_int(c):
            raise ValueError(f"Capacity must be strict int, got {type(c).__name__}: {c}")
        if c not in allowed_capacities:
            raise ValueError(f"Invalid capacity {c}. Allowed capacities: {sorted(allowed_capacities)}")
        if c in seen_caps:
            raise ValueError(f"Duplicate capacity provided in capacities: {c}")
        seen_caps.add(c)

    # 2. Validate rho_values
    if not isinstance(rho_values, (list, tuple)):
        raise ValueError(f"rho_values must be a sequence of numbers, got {type(rho_values).__name__}")
    if len(rho_values) == 0:
        raise ValueError("rho_values sequence must not be empty")

    seen_rhos: set[float] = set()
    for rho in rho_values:
        if not _is_strict_numeric(rho):
            raise ValueError(f"workload_rho must be strict numeric, got {type(rho).__name__}: {rho}")
        if not math.isfinite(rho) or rho <= 0:
            raise ValueError(
                f"workload_rho must be finite and strictly positive (> 0), got: {rho} "
                "(rejects NaN, +/-Infinity, and non-positive numbers)"
            )
        if rho in seen_rhos:
            raise ValueError(f"Duplicate workload_rho provided in rho_values: {rho}")
        seen_rhos.add(rho)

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
    total_scenarios = len(capacities) * len(rho_values) * scenarios_per_cell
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
    for cap in capacities:
        for rho in rho_values:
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
    for cap in capacities:
        for rho in rho_values:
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


# ==============================================================================
# Freeze Enforcement & Status Documentation
# ==============================================================================
# Master Blueprint v3.3.2 Section 13 mandates that results/freeze_record.json
# can only be produced when:
#   1. All 8 required pytest test modules pass.
#   2. Member 1's environment, observations, action masks, and rewards are integrated.
#   3. Empirical E[S_rounded] is measured using Member 1's exact Gamma stay sampler.
#   4. Hazard parameters are tuned to 5-15% adverse rate at rho >= 1.0.
#   5. Actual training and calibration seed inventories are supplied and verified
#      via validate_manifest_disjointness(..., require_full_isolation=True).
#
# Implementation Status:
# - An actual freeze_record.json generation function does NOT exist yet in Phase 1
#   (deferred per approved Member 2 Phase 1 scope and implementation constraints).
# - validate_manifest_disjointness(..., require_full_isolation=True) is implemented
#   and verified to enforce full isolation when called.
# - Full freeze gate enforcement remains pending Phase 3 execution and cannot be
#   certified until all 8 modules and actual cross-member implementations are present.
# ==============================================================================
