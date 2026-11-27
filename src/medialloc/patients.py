"""
patients.py — MediAlloc v3.3.2

Patient data structure, Gamma treatment-duration sampler, and state-update helpers.
Specification: README v3.3.2 §2.1, §4.2, §4.3, §5.2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
import numpy as np


class PatientClass(IntEnum):
    """
    Patient priority classes per README §4.2:
    Critical (0, weight 3, nominal mean stay 72 h)
    Urgent   (1, weight 2, nominal mean stay 48 h)
    Standard (2, weight 1, nominal mean stay 24 h)
    """
    CRITICAL = 0
    URGENT = 1
    STANDARD = 2

    @property
    def key(self) -> str:
        """Return lowercase string key matching config dicts: 'critical', etc."""
        return self.name.lower()


@dataclass
class Patient:
    """
    Represents one synthetic ICU patient.

    All time values in integer simulated hours.
    stay_hours is sampled at arrival (Decision J.3) and is immutable.
    Anti-leakage: stay_hours of waiting patients is NEVER exposed in the observation.
    """
    patient_id: int               # Sequential integer; fresh per episode
    patient_class: PatientClass   # 0=Critical, 1=Urgent, 2=Standard
    arrival_hour: int             # Simulated hour of arrival (episode-relative)
    waiting_time: int             # w: hours spent in queue; incremented in Step 3b
    stay_hours: int               # S: max(1, ceil(Gamma sample)); sampled at arrival (J.3)
    elapsed_treatment: int        # e: hours since admission; incremented in Step 3b
    is_admitted: bool             # True once moved to a bed
    has_deteriorated: bool        # True if adverse event in Step 3a; never reset
    sla_breached: bool            # True once w > T_SLA_k; never reset
    sla_newly_breached: bool      # True ONLY at the transition hour w == T_SLA_k + 1
    is_burn_in_patient: bool      # True if arrived during 168-h burn-in


def sample_stay_hours(
    patient_class: PatientClass,
    rng: np.random.Generator,
    mu_k: dict[str, float],
    alpha: float,
) -> int:
    """
    Sample integer treatment duration from Gamma(alpha, theta_k).
    README §4.3:
      alpha = 1 / CV^2 approx 2.7778
      theta_k = mu_k[k] / alpha
      S_hours = max(1, ceil(S_sampled))

    Parameters
    ----------
    patient_class : PatientClass
        Determines nominal mean mu_k (72, 48, or 24 h).
    rng : np.random.Generator
        Episode-level explicit Generator; never uses global random state.
    mu_k : dict[str, float]
        Class mean stays from config.
    alpha : float
        Gamma shape parameter (1/CV^2).

    Returns
    -------
    int
        Integer stay duration >= 1.
    """
    mean_stay = mu_k[patient_class.key]
    theta = mean_stay / alpha
    # numpy.random.Generator.gamma(shape, scale)
    continuous_stay = rng.gamma(shape=alpha, scale=theta)
    return max(1, math.ceil(continuous_stay))


def make_patient(
    patient_id: int,
    patient_class: PatientClass,
    arrival_hour: int,
    rng: np.random.Generator,
    mu_k: dict[str, float],
    alpha: float,
    is_burn_in: bool = False,
) -> Patient:
    """
    Construct a new waiting Patient.
    Samples stay_hours immediately (Decision J.3).
    """
    stay_hours = sample_stay_hours(
        patient_class=patient_class,
        rng=rng,
        mu_k=mu_k,
        alpha=alpha,
    )
    return Patient(
        patient_id=patient_id,
        patient_class=patient_class,
        arrival_hour=arrival_hour,
        waiting_time=0,
        stay_hours=stay_hours,
        elapsed_treatment=0,
        is_admitted=False,
        has_deteriorated=False,
        sla_breached=False,
        sla_newly_breached=False,
        is_burn_in_patient=is_burn_in,
    )


def tick_waiting(patient: Patient) -> None:
    """
    Increment patient.waiting_time by 1.
    Called in Step 3b for each remaining waiting patient.
    """
    patient.waiting_time += 1


def tick_treatment(patient: Patient) -> None:
    """
    Increment patient.elapsed_treatment by 1.
    Called in Step 3b for each in-bed patient.
    """
    patient.elapsed_treatment += 1


def admit_patient(patient: Patient) -> None:
    """
    Transition patient from queue to bed.
    Elapsed treatment remains 0 until Step 3b.
    stay_hours is immutable (J.3).
    """
    patient.is_admitted = True


def is_ready_for_discharge(patient: Patient) -> bool:
    """
    Return True iff patient.elapsed_treatment >= patient.stay_hours.
    README §6.3 Step 3e: "discharge in-bed patients whose elapsed treatment e_j == S_j"
    """
    return patient.elapsed_treatment >= patient.stay_hours


def evaluate_sla(
    patient: Patient,
    T_SLA_k: dict[str, float],
) -> None:
    """
    Evaluate SLA breach for a waiting patient AFTER Step 3b clock increment.
    README §5.2: breach_i = I[w_i > T_SLA_k] (strict greater-than).
    README §7: beta_k(t) counts once per patient at the hour their waiting age
    moves from w_i = T_SLA_k to T_SLA_k + 1.
    """
    threshold = T_SLA_k[patient.patient_class.key]
    if patient.waiting_time > threshold:
        if not patient.sla_breached:
            patient.sla_breached = True
            patient.sla_newly_breached = True
        else:
            patient.sla_newly_breached = False
    else:
        patient.sla_newly_breached = False
