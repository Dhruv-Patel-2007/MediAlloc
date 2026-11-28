"""
tests/test_metrics.py — Unit tests for MediAlloc v3.3.2 metrics library.

Verifies:
- WAR formula and class weighting (omega_C=3, omega_U=2, omega_S=1)
- Burn-in carryover patient exclusion from numerator and denominator
- Right-censored SLA adherence per class and overall
- Proposal A wait-time calculation (completed waits + right-censored counts)
- Class-wise SLA feasibility guardrail enforcement
Specification: README v3.3.2 §10.1, §10.2, §10.3, and Member 2 REQ-2.1/REQ-2.2.
"""

import sys
from pathlib import Path

# Add src to sys.path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from medialloc.metrics import (
    calculate_war,
    calculate_sla_adherence,
    calculate_wait_times,
    check_sla_feasibility,
    calculate_adverse_rates,
    filter_measured_cohort,
    compute_cohort_metrics,
    compute_pooled_cohort_metrics,
    compute_pooled_bed_utilization,
)


def test_war_with_hand_checked_numbers():
    """
    Test WAR computation against hand-checked mathematical calculation.
    Cohort: 10 patients
      - Critical: 2 patients, 1 adverse exit (weight 3 * 1 = 3)
      - Urgent: 3 patients, 2 adverse exits (weight 2 * 2 = 4)
      - Standard: 5 patients, 1 adverse exit (weight 1 * 1 = 1)
      - Total weighted adverse = 3 + 4 + 1 = 8
      - Denominator = 10
      - Expected WAR = 8 / 10 = 0.80
    """
    patients = [
        # Critical
        {"patient_class": 0, "arrival_hour": 5, "has_deteriorated": True, "waiting_time": 3},
        {"patient_class": 0, "arrival_hour": 10, "has_deteriorated": False, "is_admitted": True, "waiting_time": 1},
        # Urgent
        {"patient_class": 1, "arrival_hour": 15, "has_deteriorated": True, "waiting_time": 7},
        {"patient_class": 1, "arrival_hour": 20, "has_deteriorated": True, "waiting_time": 8},
        {"patient_class": 1, "arrival_hour": 25, "has_deteriorated": False, "is_admitted": True, "waiting_time": 4},
        # Standard
        {"patient_class": 2, "arrival_hour": 30, "has_deteriorated": True, "waiting_time": 15},
        {"patient_class": 2, "arrival_hour": 35, "has_deteriorated": False, "is_admitted": True, "waiting_time": 8},
        {"patient_class": 2, "arrival_hour": 40, "has_deteriorated": False, "is_admitted": True, "waiting_time": 10},
        {"patient_class": 2, "arrival_hour": 45, "has_deteriorated": False, "is_admitted": True, "waiting_time": 6},
        {"patient_class": 2, "arrival_hour": 50, "has_deteriorated": False, "is_admitted": True, "waiting_time": 5},
    ]

    war = calculate_war(patients)
    assert abs(war - 0.80) < 1e-6, f"Expected WAR 0.80, got {war}"


def test_burn_in_carryover_exclusion():
    """
    Test that burn-in carryover patients (arrival_hour < 0 or is_burn_in_patient=True)
    are strictly excluded from WAR and SLA numerators and denominators.
    """
    patients = [
        # Measured cohort patient (Standard, adverse exit)
        {"patient_class": 2, "arrival_hour": 10, "has_deteriorated": True, "waiting_time": 15},
        # Carryover patient 1: arrival_hour < 0
        {"patient_class": 0, "arrival_hour": -50, "has_deteriorated": True, "waiting_time": 20},
        # Carryover patient 2: is_burn_in_patient = True
        {"patient_class": 0, "arrival_hour": -2, "is_burn_in_patient": True, "has_deteriorated": True, "waiting_time": 5},
    ]

    # Only patient 1 should be counted
    cohort = filter_measured_cohort(patients)
    assert len(cohort) == 1
    assert cohort[0]["patient_class"] == 2

    # WAR: 1 Standard adverse (weight 1) / 1 arrival = 1.0
    war = calculate_war(patients)
    assert abs(war - 1.0) < 1e-6, f"Expected WAR 1.0, got {war}"


def test_sla_right_censoring():
    """
    Test right-censored SLA adherence per README §10.3:
    Critical SLA threshold = 2h:
      - Patient A: admitted at w=1h -> adherent
      - Patient B: admitted at w=3h -> breached
      - Patient C: adverse exit at w=1h -> breached
      - Patient D: still waiting at hour 336 with w=1h <= 2h -> right-censored (excluded)
      - Patient E: still waiting at hour 336 with w=3h > 2h -> breached
    Denominator for Critical: Adherent (1) + Breached (3) = 4.
    Expected SLA = 1 / 4 * 100 = 25.0%
    """
    patients = [
        {"patient_class": 0, "arrival_hour": 10, "is_admitted": True, "waiting_time": 1.0},
        {"patient_class": 0, "arrival_hour": 20, "is_admitted": True, "waiting_time": 3.0},
        {"patient_class": 0, "arrival_hour": 30, "has_deteriorated": True, "waiting_time": 1.0},
        {"patient_class": 0, "arrival_hour": 335, "is_admitted": False, "has_deteriorated": False, "waiting_time": 1.0},
        {"patient_class": 0, "arrival_hour": 330, "is_admitted": False, "has_deteriorated": False, "waiting_time": 3.0},
    ]

    sla = calculate_sla_adherence(patients, current_hour=336)
    assert abs(sla["critical"] - 25.0) < 1e-3, f"Expected Critical SLA 25.0%, got {sla['critical']}"


def test_wait_times_proposal_a():
    """
    Test wait-time calculation under Proposal A:
    Completed waits (admitted or adverse exit) included in mean/p95.
    Unresolved waiting patients counted under n_right_censored.
    """
    patients = [
        # Completed
        {"patient_class": 0, "arrival_hour": 10, "is_admitted": True, "waiting_time": 2.0},
        {"patient_class": 0, "arrival_hour": 20, "has_deteriorated": True, "waiting_time": 4.0},
        # Right-censored
        {"patient_class": 0, "arrival_hour": 330, "is_admitted": False, "has_deteriorated": False, "waiting_time": 1.0},
    ]

    waits = calculate_wait_times(patients, current_hour=336)
    crit = waits["critical"]
    assert crit["n_completed"] == 2
    assert abs(crit["mean"] - 3.0) < 1e-4  # (2 + 4) / 2 = 3.0
    assert waits["n_right_censored"] == 1
    assert waits["right_censored_by_class"]["critical"] == 1


def test_sla_feasibility_guardrail():
    """
    Test class-wise SLA feasibility guardrail (README §10.2).
    SLA_candidate,k >= SLA_FixedPriority,k - 5.0% for all k.
    """
    fp_sla = {"critical": 95.0, "urgent": 85.0, "standard": 70.0}

    # Case 1: All pass within margin
    candidate_pass = {"critical": 91.0, "urgent": 82.0, "standard": 68.0}
    is_feasible, per_class = check_sla_feasibility(candidate_pass, fp_sla, margin=5.0)
    assert is_feasible is True
    assert all(per_class.values())

    # Case 2: One class violates (Critical drops 6% -> 89.0 < 90.0)
    candidate_fail = {"critical": 89.0, "urgent": 85.0, "standard": 75.0}
    is_feasible, per_class = check_sla_feasibility(candidate_fail, fp_sla, margin=5.0)
    assert is_feasible is False
    assert per_class["critical"] is False
    assert per_class["urgent"] is True
    assert per_class["standard"] is True


def test_compute_cohort_metrics_consolidation():
    """
    Test the consolidated compute_cohort_metrics function.
    """
    patients = [
        {"patient_class": 0, "arrival_hour": 5, "is_admitted": True, "waiting_time": 1.0},
        {"patient_class": 1, "arrival_hour": 10, "is_admitted": True, "waiting_time": 3.0},
        {"patient_class": 2, "arrival_hour": 15, "has_deteriorated": True, "waiting_time": 14.0},
        # Carryover patient (should be filtered out)
        {"patient_class": 0, "arrival_hour": -20, "is_admitted": True, "waiting_time": 2.0},
    ]
    occupancies = [8, 9, 10, 10, 8]  # mean = 9.0

    result = compute_cohort_metrics(
        patients,
        bed_capacity=10,
        total_measured_hours=336,
        hourly_occupancies=occupancies,
    )

    assert result["n_measured_arrivals"] == 3
    # 1 Standard adverse: weight 1 / 3 = 0.333333
    assert abs(result["war"] - 0.333333) < 1e-4
    assert result["bed_utilization_pct"] == 90.0
    assert "sla_adherence_pct" in result
    assert "wait_times_hours" in result


def test_compute_pooled_cohort_metrics():
    """
    Test pooling cohort metrics across multiple scenarios (avoiding percent averaging).
    Scenario 1: 2 arrivals, 1 adverse Critical (w=3).
    Scenario 2: 1 arrival, 0 adverse Standard (w=1).
    Total measured arrivals = 3. Total weighted adverse = 3 * 1 = 3.
    Pooled WAR = 3 / 3 = 1.0.
    """
    sc1 = [
        {"patient_class": 0, "arrival_hour": 10, "has_deteriorated": True, "waiting_time": 3.0},
        {"patient_class": 1, "arrival_hour": 20, "is_admitted": True, "waiting_time": 1.0},
    ]
    sc2 = [
        {"patient_class": 2, "arrival_hour": 50, "is_admitted": True, "waiting_time": 2.0},
        # Carryover patient (must be filtered out)
        {"patient_class": 0, "arrival_hour": -5, "is_admitted": True, "waiting_time": 2.0},
    ]

    pooled = compute_pooled_cohort_metrics([sc1, sc2])
    assert pooled["n_measured_arrivals"] == 3
    assert abs(pooled["pooled_war"] - 1.0) < 1e-6
    assert "pooled_sla_adherence_pct" in pooled
    assert "pooled_wait_times_hours" in pooled
    assert "cohort_counts" in pooled


def test_compute_pooled_bed_utilization():
    """
    Test compute_pooled_bed_utilization across scenarios.
    Formula: U_pooled = sum(O_{i,t}) / sum(336 * B_i) * 100
    """
    # 2 scenarios, each with 336 hours
    # Scenario 1: B=10, occupancy 8 for all 336 hours -> 8 * 336 = 2688 occupied bed-hours
    # Scenario 2: B=12, occupancy 10 for all 336 hours -> 10 * 336 = 3360 occupied bed-hours
    # Total occupied = 2688 + 3360 = 6048
    # Total available = 336 * 10 + 336 * 12 = 3360 + 4032 = 7392
    # Utilization = 6048 / 7392 * 100 = 81.8182%
    occ1 = [8] * 336
    occ2 = [10] * 336

    res = compute_pooled_bed_utilization([(occ1, 10), (occ2, 12)], measured_hours=336)
    assert res["available"] is True
    assert abs(res["pooled_bed_utilization_pct"] - 81.8182) < 1e-3
    assert res["total_occupied_bed_hours"] == 6048
    assert res["total_available_bed_hours"] == 7392
