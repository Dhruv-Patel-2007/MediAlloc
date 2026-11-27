"""
Calibration, Scenario Manifests & Freeze Utilities for MediAlloc.
Specification: Master Blueprint v3.3.2 Sections 4.3, 4.4, 5.1, 9.2, 13.

Phase 1 Scope:
- Scenario manifest generation and schema/disjointness validation.
- Preserves explicit dependency documentation for Member 1's Gamma stay sampler
  (per Member 2 Phase 1 Implementation Constraint 1).
"""

import json
from pathlib import Path
from typing import Any, Iterable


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
        
    Args:
        manifest: Dictionary loaded from manifest JSON.
        
    Returns:
        bool: True if schema is fully valid.
        
    Raises:
        ValueError: If any required key is missing or has invalid type/value.
    """
    if not isinstance(manifest, dict):
        raise ValueError(f"Manifest must be a JSON object, got {type(manifest).__name__}")

    if "manifest_id" not in manifest or not isinstance(manifest["manifest_id"], str):
        raise ValueError("Manifest missing valid string 'manifest_id'")

    if "scenarios" not in manifest or not isinstance(manifest["scenarios"], list):
        raise ValueError("Manifest missing list 'scenarios'")

    if len(manifest["scenarios"]) == 0:
        raise ValueError("Manifest 'scenarios' list must not be empty")

    required_scenario_keys = {
        "scenario_id": str,
        "bed_capacity": int,
        "workload_rho": (int, float),
        "scenario_seed": int,
        "burn_in_hours": int,
        "measured_hours": int,
    }

    allowed_capacities = {8, 9, 10, 11, 12}

    seen_scenario_ids = set()
    for idx, sc in enumerate(manifest["scenarios"]):
        if not isinstance(sc, dict):
            raise ValueError(f"Scenario at index {idx} is not a dictionary")

        for key, expected_type in required_scenario_keys.items():
            if key not in sc:
                raise ValueError(f"Scenario at index {idx} missing required key '{key}'")
            if not isinstance(sc[key], expected_type):
                raise ValueError(
                    f"Scenario at index {idx} key '{key}' expected {expected_type}, got {type(sc[key])}"
                )

        if sc["bed_capacity"] not in allowed_capacities:
            raise ValueError(
                f"Scenario at index {idx} has invalid capacity {sc['bed_capacity']}. Allowed: {allowed_capacities}"
            )

        if sc["workload_rho"] <= 0:
            raise ValueError(f"Scenario at index {idx} has non-positive workload_rho {sc['workload_rho']}")

        if sc["burn_in_hours"] != 168:
            raise ValueError(f"Scenario at index {idx} must have burn_in_hours=168, got {sc['burn_in_hours']}")

        if sc["measured_hours"] != 336:
            raise ValueError(f"Scenario at index {idx} must have measured_hours=336, got {sc['measured_hours']}")

        if sc["scenario_id"] in seen_scenario_ids:
            raise ValueError(f"Duplicate scenario_id found: '{sc['scenario_id']}'")
        seen_scenario_ids.add(sc["scenario_id"])

    return True


def validate_manifest_disjointness(
    val_manifest: dict[str, Any],
    test_manifest: dict[str, Any],
    training_seeds: Iterable[int] | None = None,
    calibration_seeds: Iterable[int] | None = None,
) -> bool:
    """
    Validate that validation and test manifests are strictly disjoint from each other,
    and disjoint from any provided training seeds inventory and calibration seeds.
    
    Constraint: Does NOT hardcode arbitrary fixed seed ranges; checks actual seed sets.
    
    Args:
        val_manifest: Validation manifest dictionary.
        test_manifest: Test manifest dictionary.
        training_seeds: Optional iterable of actual training episode / run seeds.
        calibration_seeds: Optional iterable of calibration seeds.
        
    Returns:
        bool: True if all seed sets are completely disjoint.
        
    Raises:
        ValueError: If any seed overlap is detected.
    """
    validate_manifest_schema(val_manifest)
    validate_manifest_schema(test_manifest)

    val_seeds = {sc["scenario_seed"] for sc in val_manifest["scenarios"]}
    test_seeds = {sc["scenario_seed"] for sc in test_manifest["scenarios"]}

    # Check validation vs. test overlap
    val_test_overlap = val_seeds.intersection(test_seeds)
    if val_test_overlap:
        raise ValueError(
            f"Validation and Test manifests share overlapping seeds: {sorted(val_test_overlap)}"
        )

    # Check training seeds overlap if provided
    if training_seeds is not None:
        train_set = set(training_seeds)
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

    # Check calibration seeds overlap if provided
    if calibration_seeds is not None:
        cal_set = set(calibration_seeds)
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

        if training_seeds is not None:
            train_cal_overlap = set(training_seeds).intersection(cal_set)
            if train_cal_overlap:
                raise ValueError(
                    f"Training seeds overlap with calibration seeds: {sorted(train_cal_overlap)}"
                )

    return True


def generate_scenario_manifests(
    validation_path: str | Path = "data/scenario_manifests/validation_manifest.json",
    test_path: str | Path = "data/scenario_manifests/test_manifest.json",
    capacities: list[int] = [8, 9, 10, 11, 12],
    rho_values: list[float] = [0.6, 0.9, 1.2],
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
        
    Args:
        validation_path: Destination path for validation_manifest.json.
        test_path: Destination path for test_manifest.json.
        capacities: List of bed capacities.
        rho_values: List of offered load values.
        scenarios_per_cell: Number of independent random seeds per (B, rho) cell.
        val_seed_start: Starting integer seed for validation scenarios.
        test_seed_start: Starting integer seed for test scenarios.
        
    Returns:
        tuple[dict, dict]: (validation_manifest, test_manifest)
    """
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

    # Verify disjointness prior to saving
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
