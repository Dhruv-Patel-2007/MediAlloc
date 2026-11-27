"""
arrivals.py — MediAlloc v3.3.2

Banded Poisson arrival generator and multinomial class-mix sampler.
Specification: README v3.3.2 §4.2, §4.4.
"""

from __future__ import annotations

import warnings
import numpy as np
from medialloc.config_loader import EnvironmentConfig, ConfigError
from medialloc.patients import Patient, PatientClass, make_patient


def compute_lambda(
    rho: float,
    B: int,
    E_S_rounded: float,
) -> float:
    """
    Compute hourly Poisson arrival rate.
    README §4.4: lambda = rho * B / E[S_rounded]
    """
    if E_S_rounded <= 0:
        raise ValueError(f"E_S_rounded must be > 0; got {E_S_rounded}")
    if B <= 0:
        raise ValueError(f"B must be > 0; got {B}")
    if rho < 0:
        raise ValueError(f"rho must be >= 0; got {rho}")
    return float((rho * B) / E_S_rounded)


def sample_n_arrivals(
    rng: np.random.Generator,
    lam: float,
) -> int:
    """
    Draw number of hourly arrivals from Poisson(lam) using explicit Generator.
    """
    return int(rng.poisson(lam))


def sample_patient_classes(
    n: int,
    rng: np.random.Generator,
    class_probs: tuple[float, float, float] = (0.20, 0.30, 0.50),
) -> list[PatientClass]:
    """
    Sample n patient classes according to class_probs.
    Returns list of PatientClass.
    """
    if n <= 0:
        return []
    # rng.choice with replacement
    classes = [PatientClass.CRITICAL, PatientClass.URGENT, PatientClass.STANDARD]
    indices = rng.choice(len(classes), size=n, p=class_probs)
    return [classes[i] for i in indices]


class ArrivalGenerator:
    """
    Hourly Poisson arrival generator for an episode.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        rho: float,
        B: int,
        env_config: EnvironmentConfig,
        E_S_rounded_override: float | None = None,
    ) -> None:
        self.rng = rng
        self.rho = rho
        self.B = B
        self.env_config = env_config

        e_s = env_config.E_S_rounded
        if e_s is None:
            if E_S_rounded_override is None:
                raise ConfigError(
                    "E_S_rounded is null in environment.yaml. This value must be "
                    "empirically measured by Member 2 via calibrate.py and recorded in "
                    "results/freeze_record.json before final training or evaluation. "
                    "For smoke-test only execution, supply E_S_rounded_override=<float>."
                )
            warnings.warn(
                f"Using E_S_rounded_override={E_S_rounded_override}. "
                "This is labelled SMOKE-TEST-ONLY and must not be used for calibrated training.",
                RuntimeWarning,
                stacklevel=2,
            )
            e_s = E_S_rounded_override

        self.E_S_rounded = float(e_s)
        self.lam = compute_lambda(self.rho, self.B, self.E_S_rounded)
        self.class_probs = (
            env_config.class_mix["critical"],
            env_config.class_mix["urgent"],
            env_config.class_mix["standard"],
        )

    def generate_hour(
        self,
        arrival_hour: int,
        next_patient_id: int,
        is_burn_in: bool = False,
    ) -> tuple[list[Patient], int]:
        """
        Generate arrivals for one simulated hour.
        Returns:
            (list_of_patients, updated_next_patient_id)
        """
        n_arrivals = sample_n_arrivals(self.rng, self.lam)
        classes = sample_patient_classes(n_arrivals, self.rng, self.class_probs)
        new_patients: list[Patient] = []
        curr_id = next_patient_id

        for p_class in classes:
            p = make_patient(
                patient_id=curr_id,
                patient_class=p_class,
                arrival_hour=arrival_hour,
                rng=self.rng,
                mu_k=self.env_config.mu_k,
                alpha=self.env_config.gamma_alpha,
                is_burn_in=is_burn_in,
            )
            new_patients.append(p)
            curr_id += 1

        return new_patients, curr_id
