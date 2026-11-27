"""
Severity-Weighted Greedy Baseline Policy for MediAlloc.
Specification: Master Blueprint v3.3.2 Section 8.1.4.

Maximizes urgency-weighted instantaneous waiting time across eligible queue heads:
    score[k] = omega[k] * raw_max_wait_hours[k]

Weights:
    Critical (0): omega = 3.0
    Urgent (1):   omega = 2.0
    Standard (2): omega = 1.0

Tie-breaking: Critical (0) > Urgent (1) > Standard (2).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
import numpy as np


def _validate_action_mask(action_mask: Any) -> np.ndarray:
    """Validate that action_mask is a 1D boolean array of shape (4,) with WAIT valid."""
    mask = np.asarray(action_mask)
    if mask.dtype != np.bool_:
        raise ValueError(
            f"action_mask must have boolean dtype (bool), got dtype={mask.dtype}."
        )
    if mask.ndim != 1 or mask.shape != (4,):
        raise ValueError(f"action_mask must have shape (4,), got {mask.shape}.")
    if not bool(mask[3]):
        raise ValueError(
            "action_mask has no valid actions; WAIT (action 3) must always be valid."
        )
    return mask


def _parse_nonneg_finite_number(
    val: Any, field_name: str, class_idx: int | None = None
) -> float:
    """Validate that val is a finite, non-negative numeric value (rejecting bool)."""
    ctx = f" for class {class_idx}" if class_idx is not None else ""
    if isinstance(val, bool) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"{field_name}{ctx} must be a finite non-negative number (not bool), "
            f"got {type(val).__name__}: {val!r}."
        )
    num = float(val)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(
            f"{field_name}{ctx} must be finite and non-negative (>= 0), got {val!r}."
        )
    return num


def _validate_weights(weights: Any) -> dict[int, float]:
    """Validate weights as mapping {0, 1, 2} or length-3 sequence of finite >= 0 numbers."""
    if isinstance(weights, Mapping):
        if set(weights.keys()) != {0, 1, 2}:
            raise ValueError(
                f"weights mapping must contain exact keys {{0, 1, 2}}, got {set(weights.keys())}."
            )
        return {
            k: _parse_nonneg_finite_number(weights[k], f"weights[{k}]")
            for k in (0, 1, 2)
        }

    if isinstance(weights, (Sequence, np.ndarray)) and not isinstance(
        weights, (str, bytes, bytearray)
    ):
        if isinstance(weights, np.ndarray) and weights.ndim != 1:
            raise ValueError(
                f"weights array must be 1D of length 3, got shape {weights.shape}."
            )
        if len(weights) != 3:
            raise ValueError(
                f"weights sequence must contain exactly 3 values for (Critical, Urgent, Standard), "
                f"got length {len(weights)}."
            )
        return {
            k: _parse_nonneg_finite_number(weights[k], f"weights[{k}]")
            for k in (0, 1, 2)
        }

    raise ValueError(
        f"weights must be a mapping {{0, 1, 2}} or length-3 sequence, got {type(weights).__name__}."
    )


def _extract_raw_wait_for_class(
    k: int,
    raw_max_wait_hours: Mapping[int, Any] | None,
    queue_heads: Mapping[int, Any] | None,
    env: Any,
    class_keys: dict[int, str],
) -> float | None:
    """
    Resolve and validate raw wait time for class k following strict precedence:
      1. raw_max_wait_hours[k]
      2. queue_heads[k]
      3. env.queues[class_keys[k]][0].waiting_time
    """
    # Precedence 1: raw_max_wait_hours
    if raw_max_wait_hours is not None and k in raw_max_wait_hours:
        w_raw = raw_max_wait_hours[k]
        if w_raw is not None:
            return _parse_nonneg_finite_number(w_raw, "raw_max_wait_hours", k)

    # Precedence 2: queue_heads
    if queue_heads is not None and k in queue_heads:
        candidate = queue_heads[k]
        if candidate is not None:
            if isinstance(candidate, Mapping):
                w_cand = candidate.get("waiting_time", candidate.get("waiting_age", None))
            else:
                w_cand = getattr(
                    candidate, "waiting_time", getattr(candidate, "waiting_age", None)
                )
            if w_cand is not None:
                return _parse_nonneg_finite_number(w_cand, "waiting_time", k)

    # Precedence 3: env.queues (FIFO guarantees head has max wait)
    if env is not None and hasattr(env, "queues"):
        q_list = env.queues.get(class_keys[k], [])
        if len(q_list) > 0:
            p = q_list[0]
            w_p = getattr(p, "waiting_time", getattr(p, "waiting_age", None))
            if w_p is not None:
                return _parse_nonneg_finite_number(w_p, "waiting_time", k)

    return None


def greedy_select_action(
    action_mask: np.ndarray,
    raw_max_wait_hours: dict[int, float] | None = None,
    queue_heads: dict[int, Any] | None = None,
    env: Any = None,
    weights: dict[int, float] | Sequence[float] = (3.0, 2.0, 1.0),
) -> int:
    """
    Stateless decision rule for Severity-Weighted Greedy.

    Args:
        action_mask: 1D boolean array of length 4 indicating action validity.
        raw_max_wait_hours: Optional mapping {class_index: raw_wait_hours}.
        queue_heads: Optional mapping {class_index: head_patient_data}.
        env: Optional environment reference providing env.queues.
        weights: Class priority weights (default: Critical=3, Urgent=2, Standard=1).

    Returns:
        int: Selected action in {0, 1, 2, 3}.

    Raises:
        ValueError: If action_mask or weights are invalid, or if raw wait time is
            missing, non-finite, or negative.
    """
    mask = _validate_action_mask(action_mask)
    omega = _validate_weights(weights)

    if raw_max_wait_hours is not None and not isinstance(raw_max_wait_hours, Mapping):
        raise ValueError(
            f"raw_max_wait_hours must be a mapping when provided, got {type(raw_max_wait_hours).__name__}."
        )
    if queue_heads is not None and not isinstance(queue_heads, Mapping):
        raise ValueError(
            f"queue_heads must be a mapping when provided, got {type(queue_heads).__name__}."
        )

    # Validate any explicitly supplied raw_max_wait_hours entries regardless of eligibility
    if raw_max_wait_hours is not None:
        for k_raw, v_raw in raw_max_wait_hours.items():
            if v_raw is not None:
                _parse_nonneg_finite_number(v_raw, "raw_max_wait_hours", k_raw)

    class_keys = {0: "critical", 1: "urgent", 2: "standard"}

    eligible = [k for k in (0, 1, 2) if mask[k]]
    if len(eligible) == 0:
        return 3
    if len(eligible) == 1:
        k_only = eligible[0]
        # Validate queue_heads if explicitly supplied for the single eligible class
        if queue_heads is not None and k_only in queue_heads and queue_heads[k_only] is not None:
            _extract_raw_wait_for_class(k_only, raw_max_wait_hours, queue_heads, None, class_keys)
        return k_only

    # Resolve raw unclipped max waiting time per eligible class
    raw_waits: dict[int, float] = {}
    for k in eligible:
        w_val = _extract_raw_wait_for_class(
            k, raw_max_wait_hours, queue_heads, env, class_keys
        )
        if w_val is None:
            raise ValueError(
                f"SeverityWeightedGreedyPolicy requires raw max wait times for eligible class {k} "
                "(via info['raw_max_wait_hours'], info['queue_heads'], or env.queues). "
                "Normalized obs[5..7] cannot be used."
            )
        raw_waits[k] = w_val

    # Evaluate score[k] = omega[k] * raw_wait[k]
    # Tie-breaking: Critical (0) > Urgent (1) > Standard (2)
    def sort_key(k: int) -> tuple[float, int]:
        score = omega[k] * raw_waits[k]
        return (-score, k)

    best_action = min(eligible, key=sort_key)
    return best_action


class SeverityWeightedGreedyPolicy:
    """
    Severity-Weighted Greedy admission policy.
    Selects the waiting class maximizing urgency-weighted instantaneous waiting time.
    """

    def __init__(
        self,
        env: Any = None,
        weights: dict[int, float] | Sequence[float] = (3.0, 2.0, 1.0),
    ) -> None:
        _validate_weights(weights)
        self.name = "Severity-Weighted-Greedy"
        self._env = env
        self.weights = weights

    def bind_env(self, env: Any) -> None:
        """Bind environment reference for queue inspection."""
        self._env = env

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
        info: dict[str, Any] | None = None,
        *,
        env: Any = None,
    ) -> int:
        """
        Select action maximizing score[k] = omega[k] * raw_wait[k].

        Args:
            obs: 13-dimensional observation vector (unused by Greedy).
            action_mask: 1D boolean array of length 4.
            deterministic: Accepted for Member 4 API parity (defaults to False).
            info: Optional environment diagnostics dictionary.
            env: Optional environment reference overriding bound instance.

        Returns:
            int: Selected action in {0, 1, 2, 3}.
        """
        active_env = env if env is not None else self._env
        raw_waits = None
        queue_heads = None
        if info is not None:
            raw_waits = info.get("raw_max_wait_hours", None)
            queue_heads = info.get("queue_heads", None)

        return greedy_select_action(
            action_mask=action_mask,
            raw_max_wait_hours=raw_waits,
            queue_heads=queue_heads,
            env=active_env,
            weights=self.weights,
        )
