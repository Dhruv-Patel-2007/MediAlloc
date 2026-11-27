"""
rewards.py — MediAlloc v3.3.2

Reward calculation for R1, R2, and R3.
Specification: README v3.3.2 §7.
"""

from __future__ import annotations

from typing import TypedDict
from medialloc.config_loader import RewardsConfig


class RewardBreakdown(TypedDict):
    """
    Decomposed reward components for one WAIT step.
    All values are negative or zero (costs).
    """
    reward_id: str                # "R1", "R2", or "R3"
    queue_cost: float             # -(queue_coeff / Z) * sum_k omega_k * q_k(t)
    adverse_cost: float           # -(adverse_penalty / Z) * sum_k omega_k * A_k(t)
    sla_cost: float               # -(sla_penalty / Z) * sum_k beta_k(t) [R3 only; else 0.0]
    total: float                  # sum of queue_cost + adverse_cost + sla_cost


def compute_reward(
    reward_id: str,
    queue_counts: dict[str, int],
    adverse_counts: dict[str, int],
    sla_breach_counts: dict[str, int],
    class_weights: dict[str, int],
    rewards_config: RewardsConfig,
) -> RewardBreakdown:
    """
    Compute reward R1, R2, or R3 for one WAIT step.
    README §7.1:
      R1(t) = -(1/100) * [ sum_k omega_k * q_k(t) + 250 * sum_k omega_k * A_k(t) ]
      R2(t) = -(1/100) * [ 0.1 * sum_k omega_k * q_k(t) + 250 * sum_k omega_k * A_k(t) ]
      R3(t) = -(1/100) * [ sum_k omega_k * q_k(t) + 250 * sum_k omega_k * A_k(t) + sum_k beta_k(t) ]
    """
    valid_ids = {"R1", "R2", "R3"}
    if reward_id not in valid_ids:
        raise ValueError(f"Unknown reward_id '{reward_id}'; must be one of {valid_ids}")

    Z = rewards_config.Z
    if reward_id == "R2":
        q_coeff = rewards_config.queue_cost_R2
    else:
        q_coeff = rewards_config.queue_cost_R1

    # Weighted queue sum
    weighted_q = sum(class_weights[k] * queue_counts.get(k, 0) for k in class_weights)
    queue_cost = -(q_coeff / Z) * float(weighted_q)

    # Weighted adverse sum
    weighted_adv = sum(class_weights[k] * adverse_counts.get(k, 0) for k in class_weights)
    adverse_cost = -(rewards_config.adverse_penalty / Z) * float(weighted_adv)

    # SLA breach sum (R3 only: unweighted once-per-breach)
    if reward_id == "R3":
        total_sla_breaches = sum(sla_breach_counts.get(k, 0) for k in class_weights)
        sla_cost = -(rewards_config.sla_penalty_R3 / Z) * float(total_sla_breaches)
    else:
        sla_cost = 0.0

    total = queue_cost + adverse_cost + sla_cost

    return RewardBreakdown(
        reward_id=reward_id,
        queue_cost=float(queue_cost),
        adverse_cost=float(adverse_cost),
        sla_cost=float(sla_cost),
        total=float(total),
    )
