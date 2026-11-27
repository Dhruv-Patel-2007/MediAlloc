"""
observations.py — MediAlloc v3.3.2

Zero-based 13-feature float32 observation vector builder.
Specification: README v3.3.2 §6.1.
"""

from __future__ import annotations

import numpy as np
from medialloc.patients import Patient, PatientClass
from medialloc.config_loader import EnvironmentConfig


def build_observation(
    free_beds: int,
    B: int,
    admitted_patients: list[Patient],
    queues: dict[str, list[Patient]],
    arrivals_last_24h: int,
    env_config: EnvironmentConfig,
) -> np.ndarray:
    """
    Build 13-feature float32 observation vector:
      0: Free Bed Ratio: b_free / B in [0, 1]
      1: Occupied Bed Ratio: N_occupied / B in [0, 1]
      2: Norm. Critical Queue: min(1, q_Critical / q_norm)
      3: Norm. Urgent Queue: min(1, q_Urgent / q_norm)
      4: Norm. Standard Queue: min(1, q_Standard / q_norm)
      5: Critical Max Wait Ratio: min(3, w_max,C / T_SLA,C)
      6: Urgent Max Wait Ratio: min(3, w_max,U / T_SLA,U)
      7: Standard Max Wait Ratio: min(3, w_max,S / T_SLA,S)
      8: Critical Mean Wait Ratio: min(3, w_mean,C / T_SLA,C)
      9: Urgent Mean Wait Ratio: min(3, w_mean,U / T_SLA,U)
      10: Standard Mean Wait Ratio: min(3, w_mean,S / T_SLA,S)
      11: Mean Elapsed Bed Progress: (1 / N_occupied) sum min(1, e_i / mu_k_i)
      12: 24h Arrival-History Proxy: min(1, arrivals_last_24h / B)
    """
    obs = np.zeros(13, dtype=np.float32)

    # 0 & 1: Bed ratios
    obs[0] = float(free_beds) / float(B)
    obs[1] = float(len(admitted_patients)) / float(B)

    # 2, 3, 4: Normalized queues (q_norm = 10.0)
    q_norm = env_config.queue_norm_const
    q_c = queues.get("critical", [])
    q_u = queues.get("urgent", [])
    q_s = queues.get("standard", [])

    obs[2] = min(1.0, float(len(q_c)) / q_norm)
    obs[3] = min(1.0, float(len(q_u)) / q_norm)
    obs[4] = min(1.0, float(len(q_s)) / q_norm)

    # 5, 6, 7: Max wait ratios
    # 8, 9, 10: Mean wait ratios
    for idx_max, idx_mean, q_list, class_key in [
        (5, 8, q_c, "critical"),
        (6, 9, q_u, "urgent"),
        (7, 10, q_s, "standard"),
    ]:
        t_sla = env_config.T_SLA_k[class_key]
        if len(q_list) > 0:
            waits = [p.waiting_time for p in q_list]
            w_max = max(waits)
            w_mean = sum(waits) / len(waits)
            obs[idx_max] = min(3.0, float(w_max) / t_sla)
            obs[idx_mean] = min(3.0, float(w_mean) / t_sla)
        else:
            obs[idx_max] = 0.0
            obs[idx_mean] = 0.0

    # 11: Mean elapsed bed progress
    if len(admitted_patients) > 0:
        progress_sum = 0.0
        for p in admitted_patients:
            mu = env_config.mu_k[p.patient_class.key]
            progress = min(1.0, float(p.elapsed_treatment) / mu)
            progress_sum += progress
        obs[11] = float(progress_sum / len(admitted_patients))
    else:
        obs[11] = 0.0

    # 12: 24h Arrival proxy
    obs[12] = min(1.0, float(arrivals_last_24h) / float(B))

    return obs
