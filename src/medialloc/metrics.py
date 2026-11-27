"""
src/medialloc/metrics.py — MediAlloc v3.3.2

Cohort metrics, right-censored SLA adherence, wait-time aggregation,
and class-wise SLA feasibility guardrails.
Specification: README v3.3.2 §10.1, §10.2, §10.3, and Member 2 Interface Requests (REQ-2.1, REQ-2.2).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

# Class priority weights per README §4.2: Critical=3, Urgent=2, Standard=1
DEFAULT_CLASS_WEIGHTS: dict[int, float] = {0: 3.0, 1: 2.0, 2: 1.0}

# SLA waiting thresholds in hours per README §5.2
DEFAULT_SLA_THRESHOLDS: dict[int, float] = {0: 2.0, 1: 6.0, 2: 12.0}

CLASS_INT_TO_NAME: dict[int, str] = {
    0: "critical",
    1: "urgent",
    2: "standard",
}
CLASS_NAME_TO_INT: dict[str, int] = {
    "critical": 0,
    "urgent": 1,
    "standard": 2,
}


def _get_field(obj: Any, field_names: Sequence[str], default: Any = None) -> Any:
    """
    Safely retrieve a field from either a dataclass/object or a dictionary,
    trying multiple candidate field names for cross-member compatibility.
    """
    for name in field_names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _extract_patient_class(patient: Any) -> int:
    """
    Extract patient class as integer in {0, 1, 2}.
    Supports IntEnum, int, or string ('critical', 'urgent', 'standard').
    """
    val = _get_field(patient, ["patient_class", "class", "k", "priority_class"], default=2)
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str):
        return CLASS_NAME_TO_INT.get(val.lower(), 2)
    if hasattr(val, "value"):
        return int(val.value)
    return int(val)


def _is_burn_in_patient(patient: Any, measured_start_hour: int = 0) -> bool:
    """
    Check if a patient arrived during burn-in (carryover patient).
    README §10: burn-in carryover patients are excluded from all numerators and denominators.
    """
    flag = _get_field(patient, ["is_burn_in_patient", "is_burn_in", "burn_in"], default=None)
    if flag is True:
        return True
    arrival_hour = _get_field(patient, ["arrival_hour", "arrived_hour", "arrival_time"], default=None)
    if arrival_hour is not None and arrival_hour < measured_start_hour:
        return True
    return False


def _has_deteriorated(patient: Any) -> bool:
    """Check if patient experienced an adverse deterioration exit."""
    return bool(
        _get_field(
            patient,
            ["has_deteriorated", "adverse_exit", "deteriorated", "is_adverse"],
            default=False,
        )
    )


def _is_admitted(patient: Any) -> bool:
    """Check if patient was admitted to a bed."""
    return bool(
        _get_field(
            patient,
            ["is_admitted", "admitted"],
            default=False,
        )
    )


def _get_waiting_time(patient: Any) -> float:
    """Extract waiting time in hours."""
    val = _get_field(
        patient,
        ["waiting_time", "waiting_age", "wait_hours", "wait_time"],
        default=0.0,
    )
    return float(val)


def filter_measured_cohort(
    patients: Sequence[Any],
    measured_start_hour: int = 0,
    measured_end_hour: int = 336,
) -> list[Any]:
    """
    Filter patient records to retain strictly the measured-window cohort.

    README §10: Only patients whose arrival hour falls within the 336-hour
    measured window belong to the evaluation cohort. Burn-in carryover patients
    (arrival_hour < 0 or is_burn_in_patient == True) are strictly excluded.

    Parameters
    ----------
    patients : Sequence[Any]
        Sequence of Patient objects or patient attribute dictionaries.
    measured_start_hour : int, default=0
        Start hour of the measured evaluation window.
    measured_end_hour : int, default=336
        End hour of the measured evaluation window.

    Returns
    -------
    list[Any]
        Filtered list of cohort patients.
    """
    cohort: list[Any] = []
    for p in patients:
        if _is_burn_in_patient(p, measured_start_hour=measured_start_hour):
            continue
        arrival_hour = _get_field(p, ["arrival_hour", "arrived_hour"], default=0)
        if arrival_hour is not None and (arrival_hour < measured_start_hour or arrival_hour >= measured_end_hour):
            continue
        cohort.append(p)
    return cohort


def calculate_war(
    measured_arrivals: Sequence[Any],
    adverse_exits: Sequence[Any] | None = None,
    class_weights: dict[int, float] | None = None,
) -> float:
    """
    Compute Weighted Adverse-Event Burden per Measured Arrival (WAR).

    README §10.1:
      WAR = sum_k (omega_k * N_adverse,k) / N_measured_arrivals

    Parameters
    ----------
    measured_arrivals : Sequence[Any]
        Cohort patients arriving within the measured window (denominator).
    adverse_exits : Sequence[Any] | None, default=None
        Cohort patients who experienced an adverse exit on or before hour 336.
        If None, adverse status is extracted directly from measured_arrivals.
    class_weights : dict[int, float] | None, default=None
        Mapping from class int {0: Critical, 1: Urgent, 2: Standard} to weight.
        Defaults to {0: 3.0, 1: 2.0, 2: 1.0}.

    Returns
    -------
    float
        Weighted adverse-event burden per arrival (lower is better).
        Returns 0.0 if measured_arrivals is empty.
    """
    weights = class_weights or DEFAULT_CLASS_WEIGHTS

    # Filter out carryovers if any slipped into input
    cohort = [p for p in measured_arrivals if not _is_burn_in_patient(p)]
    n_measured_arrivals = len(cohort)
    if n_measured_arrivals == 0:
        return 0.0

    if adverse_exits is not None:
        adverse_cohort = [p for p in adverse_exits if not _is_burn_in_patient(p)]
    else:
        adverse_cohort = [p for p in cohort if _has_deteriorated(p)]

    weighted_adverse_sum = 0.0
    for p in adverse_cohort:
        c_int = _extract_patient_class(p)
        w = weights.get(c_int, 1.0)
        weighted_adverse_sum += w

    return float(weighted_adverse_sum / n_measured_arrivals)


def calculate_sla_adherence(
    measured_arrivals: Sequence[Any],
    sla_thresholds: dict[int, float] | None = None,
    current_hour: int = 336,
) -> dict[str, float]:
    """
    Compute right-censored Service-Level Adherence (SLA) per class and overall.

    README §10.3:
      - Admitted at or before T_SLA,k -> adherent.
      - Adverse exit or waiting > T_SLA,k -> breached.
      - Still waiting at hour 336 with w <= T_SLA,k -> right-censored and excluded
        from the SLA denominator.
      SLA_k = N_adherent,k / (N_adherent,k + N_breached,k) * 100.0

    Parameters
    ----------
    measured_arrivals : Sequence[Any]
        Cohort patients arriving within the measured window.
    sla_thresholds : dict[int, float] | None, default=None
        Mapping from class int to threshold in hours. Defaults to {0: 2, 1: 6, 2: 12}.
    current_hour : int, default=336
        Evaluation horizon hour (default 336).

    Returns
    -------
    dict[str, float]
        {'critical': float, 'urgent': float, 'standard': float, 'overall': float}
        Values are adherence percentages in [0.0, 100.0].
    """
    thresholds = sla_thresholds or DEFAULT_SLA_THRESHOLDS
    cohort = [p for p in measured_arrivals if not _is_burn_in_patient(p)]

    counts: dict[int, dict[str, int]] = {
        k: {"adherent": 0, "breached": 0, "censored": 0} for k in (0, 1, 2)
    }

    for p in cohort:
        c_int = _extract_patient_class(p)
        if c_int not in counts:
            c_int = 2
        t_sla = thresholds.get(c_int, 12.0)
        w = _get_waiting_time(p)
        admitted = _is_admitted(p)
        deteriorated = _has_deteriorated(p)

        if admitted:
            if w <= t_sla:
                counts[c_int]["adherent"] += 1
            else:
                counts[c_int]["breached"] += 1
        elif deteriorated:
            # Deterioration exit from queue counts as breach per README §10.3
            counts[c_int]["breached"] += 1
        else:
            # Still waiting at end of horizon
            if w > t_sla:
                counts[c_int]["breached"] += 1
            else:
                # w <= t_sla and still waiting: right-censored, excluded from denominator
                counts[c_int]["censored"] += 1

    result: dict[str, float] = {}
    total_adherent = 0
    total_breached = 0

    for c_int in (0, 1, 2):
        c_name = CLASS_INT_TO_NAME[c_int]
        adh = counts[c_int]["adherent"]
        bre = counts[c_int]["breached"]
        denom = adh + bre
        total_adherent += adh
        total_breached += bre

        if denom > 0:
            result[c_name] = round(float(adh / denom * 100.0), 4)
        else:
            result[c_name] = 100.0

    total_denom = total_adherent + total_breached
    if total_denom > 0:
        result["overall"] = round(float(total_adherent / total_denom * 100.0), 4)
    else:
        result["overall"] = 100.0

    return result


def _calculate_p95(values: list[float]) -> float:
    """Compute 95th percentile using linear interpolation."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    # 95th percentile index
    rank = 0.95 * (n - 1)
    low_idx = int(math.floor(rank))
    high_idx = int(math.ceil(rank))
    weight = rank - low_idx
    return float(sorted_vals[low_idx] * (1.0 - weight) + sorted_vals[high_idx] * weight)


def calculate_wait_times(
    measured_arrivals: Sequence[Any],
    sla_thresholds: dict[int, float] | None = None,
    current_hour: int = 336,
) -> dict[str, Any]:
    """
    Compute mean and 95th percentile wait times using Proposal A (completed waits)
    along with explicit counts of right-censored patients.

    README §10.3 & REQ-2.2:
      Completed waits: admitted or adverse deterioration exit.
      Right-censored: unresolved waiting patients at hour 336.

    Parameters
    ----------
    measured_arrivals : Sequence[Any]
        Cohort patients arriving within the measured window.
    sla_thresholds : dict[int, float] | None, default=None
        Thresholds dictionary.
    current_hour : int, default=336
        Evaluation horizon hour.

    Returns
    -------
    dict[str, Any]
        Dictionary with per-class and overall wait statistics and censored counts.
    """
    cohort = [p for p in measured_arrivals if not _is_burn_in_patient(p)]

    completed_by_class: dict[int, list[float]] = {0: [], 1: [], 2: []}
    censored_by_class: dict[int, int] = {0: 0, 1: 0, 2: 0}

    for p in cohort:
        c_int = _extract_patient_class(p)
        if c_int not in completed_by_class:
            c_int = 2
        w = _get_waiting_time(p)
        admitted = _is_admitted(p)
        deteriorated = _has_deteriorated(p)

        if admitted or deteriorated:
            completed_by_class[c_int].append(w)
        else:
            censored_by_class[c_int] += 1

    all_completed: list[float] = []
    for c_int in (0, 1, 2):
        all_completed.extend(completed_by_class[c_int])

    def _stats(arr: list[float]) -> dict[str, Any]:
        if not arr:
            return {"mean": 0.0, "p95": 0.0, "n_completed": 0}
        return {
            "mean": round(float(sum(arr) / len(arr)), 4),
            "p95": round(_calculate_p95(arr), 4),
            "n_completed": len(arr),
        }

    total_censored = sum(censored_by_class.values())

    return {
        "overall": _stats(all_completed),
        "critical": _stats(completed_by_class[0]),
        "urgent": _stats(completed_by_class[1]),
        "standard": _stats(completed_by_class[2]),
        "n_right_censored": total_censored,
        "right_censored_by_class": {
            CLASS_INT_TO_NAME[k]: censored_by_class[k] for k in (0, 1, 2)
        },
    }


def check_sla_feasibility(
    candidate_sla: dict[str, float],
    fixed_priority_sla: dict[str, float],
    margin: float = 5.0,
) -> tuple[bool, dict[str, bool]]:
    """
    Enforce mandatory class-wise SLA feasibility guardrail.

    README §10.2:
      On validation scenarios, for EVERY patient class k in {Critical, Urgent, Standard}
      separately, a candidate policy's SLA adherence must be no more than 5 percentage
      points below Fixed Priority:
        SLA_candidate,k >= SLA_FixedPriority,k - margin

    Parameters
    ----------
    candidate_sla : dict[str, float]
        Per-class SLA adherence of candidate policy (in percentage [0, 100]).
    fixed_priority_sla : dict[str, float]
        Per-class SLA adherence of Fixed Priority baseline (in percentage [0, 100]).
    margin : float, default=5.0
        Allowed drop in percentage points (5.0 pp).

    Returns
    -------
    tuple[bool, dict[str, bool]]
        (is_feasible, per_class_pass)
        is_feasible is True iff all three classes satisfy the guardrail.
    """
    classes = ["critical", "urgent", "standard"]
    per_class_pass: dict[str, bool] = {}
    all_passed = True

    for c in classes:
        cand_val = candidate_sla.get(c, 0.0)
        fp_val = fixed_priority_sla.get(c, 0.0)
        # Check if candidate meets threshold
        threshold = fp_val - margin
        passed = cand_val >= threshold
        per_class_pass[c] = passed
        if not passed:
            all_passed = False

    return all_passed, per_class_pass


def calculate_adverse_rates(
    measured_arrivals: Sequence[Any],
) -> dict[str, float]:
    """
    Compute unweighted adverse-event rates overall and per class.

    Returns
    -------
    dict[str, float]
        Percentages in [0.0, 100.0] for 'overall', 'critical', 'urgent', 'standard'.
    """
    cohort = [p for p in measured_arrivals if not _is_burn_in_patient(p)]
    total_arrivals = len(cohort)
    if total_arrivals == 0:
        return {"overall": 0.0, "critical": 0.0, "urgent": 0.0, "standard": 0.0}

    arrivals_by_class: dict[int, int] = {0: 0, 1: 0, 2: 0}
    adverse_by_class: dict[int, int] = {0: 0, 1: 0, 2: 0}

    for p in cohort:
        c_int = _extract_patient_class(p)
        if c_int not in arrivals_by_class:
            c_int = 2
        arrivals_by_class[c_int] += 1
        if _has_deteriorated(p):
            adverse_by_class[c_int] += 1

    total_adverse = sum(adverse_by_class.values())

    res: dict[str, float] = {
        "overall": round(float(total_adverse / total_arrivals * 100.0), 4),
    }
    for c_int in (0, 1, 2):
        c_name = CLASS_INT_TO_NAME[c_int]
        arr_k = arrivals_by_class[c_int]
        adv_k = adverse_by_class[c_int]
        res[c_name] = round(float(adv_k / arr_k * 100.0), 4) if arr_k > 0 else 0.0

    return res


def compute_cohort_metrics(
    all_patients: Sequence[Any],
    bed_capacity: int,
    total_measured_hours: int = 336,
    hourly_occupancies: Sequence[int] | None = None,
    class_weights: dict[int, float] | None = None,
    sla_thresholds: dict[int, float] | None = None,
) -> dict[str, Any]:
    """
    Comprehensive consolidated evaluation aggregator for an episode or scenario.

    Parameters
    ----------
    all_patients : Sequence[Any]
        All patients from simulation (carryover patients will be filtered automatically).
    bed_capacity : int
        ICU capacity B in {8, 9, 10, 11, 12}.
    total_measured_hours : int, default=336
        Duration of measured horizon in hours.
    hourly_occupancies : Sequence[int] | None, default=None
        Hourly occupied bed counts across the 336-hour horizon.
    class_weights : dict[int, float] | None, default=None
        Priority weights.
    sla_thresholds : dict[int, float] | None, default=None
        SLA waiting thresholds.

    Returns
    -------
    dict[str, Any]
        Complete performance dictionary ready for logging, tables, and Streamlit.
    """
    cohort = filter_measured_cohort(all_patients, measured_start_hour=0, measured_end_hour=total_measured_hours)
    war = calculate_war(cohort, class_weights=class_weights)
    sla = calculate_sla_adherence(cohort, sla_thresholds=sla_thresholds, current_hour=total_measured_hours)
    waits = calculate_wait_times(cohort, sla_thresholds=sla_thresholds, current_hour=total_measured_hours)
    adverse_rates = calculate_adverse_rates(cohort)

    # Bed utilization
    utilization_pct = 0.0
    if hourly_occupancies and bed_capacity > 0:
        mean_occ = sum(hourly_occupancies) / len(hourly_occupancies)
        utilization_pct = round(float(mean_occ / bed_capacity * 100.0), 4)

    return {
        "n_measured_arrivals": len(cohort),
        "war": round(war, 6),
        "adverse_rates_pct": adverse_rates,
        "sla_adherence_pct": sla,
        "wait_times_hours": waits,
        "bed_utilization_pct": utilization_pct,
        "bed_capacity": bed_capacity,
        "measured_hours": total_measured_hours,
    }
