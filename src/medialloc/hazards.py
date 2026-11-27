"""
hazards.py — MediAlloc v3.3.2

Deterioration hazard function, adverse event sampling, and strict SLA breach evaluation.
Specification: README v3.3.2 §5.1, §5.2, §6.3 (Step 3a & 3c).
"""

from __future__ import annotations

import numpy as np
from medialloc.patients import Patient, PatientClass, evaluate_sla
from medialloc.config_loader import EnvironmentConfig


def hazard_probability(
    patient_class: PatientClass,
    waiting_time_before_increment: int,
    env_config: EnvironmentConfig,
) -> float:
    """
    Compute hourly hazard probability.
    README §5.1:
      p_k(w) = min(1, p0_k * (1 + w / T_haz_k))
    where w is waiting age in hours BEFORE the current hourly increment.
    """
    p0 = env_config.p0_k[patient_class.key]
    T_haz = env_config.T_haz_k[patient_class.key]
    prob = p0 * (1.0 + float(waiting_time_before_increment) / T_haz)
    return float(min(1.0, max(0.0, prob)))


def sample_adverse_events(
    waiting_patients: list[Patient],
    rng: np.random.Generator,
    env_config: EnvironmentConfig,
) -> tuple[list[Patient], list[Patient], dict[str, int]]:
    """
    Draw adverse events for all patients waiting at end of hour t's decision phase.
    README §6.3 Step 3a: using their current waiting age w BEFORE increment.

    Returns:
      surviving_patients : list of patients who stay in queue
      deteriorated_patients : list of patients who experienced adverse exit (removed from queue)
      adverse_counts : {"critical": count, "urgent": count, "standard": count}
    """
    surviving: list[Patient] = []
    deteriorated: list[Patient] = []
    counts: dict[str, int] = {"critical": 0, "urgent": 0, "standard": 0}

    for p in waiting_patients:
        prob = hazard_probability(p.patient_class, p.waiting_time, env_config)
        # Bernoulli trial
        if rng.random() < prob:
            p.has_deteriorated = True
            deteriorated.append(p)
            counts[p.patient_class.key] += 1
        else:
            surviving.append(p)

    return surviving, deteriorated, counts


def evaluate_sla_breaches(
    waiting_patients: list[Patient],
    env_config: EnvironmentConfig,
) -> dict[str, int]:
    """
    Evaluate strict SLA breaches (w_i > T_SLA_k) for patients waiting AFTER clock progress.
    README §6.3 Step 3c & §7: beta_k(t) counts newly triggered SLA breach transitions
    once per patient at the hour their waiting age moves from T_SLA_k to T_SLA_k + 1.

    Returns:
      {"critical": count, "urgent": count, "standard": count} of newly triggered breaches.
    """
    new_breach_counts: dict[str, int] = {"critical": 0, "urgent": 0, "standard": 0}
    for p in waiting_patients:
        evaluate_sla(p, env_config.T_SLA_k)
        if p.sla_newly_breached:
            new_breach_counts[p.patient_class.key] += 1

    return new_breach_counts
