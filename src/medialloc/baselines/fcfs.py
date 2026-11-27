"""
First-Come, First-Served (FCFS) Baseline Policy for MediAlloc.
Specification: Master Blueprint v3.3.2 Section 8.1.2.

Selects the waiting class containing the globally oldest eligible queue-head patient.
Tie-break order:
  1. Greatest waiting age (or earliest arrival hour).
  2. Class priority: Critical (0) > Urgent (1) > Standard (2).
"""

from __future__ import annotations

import math
from typing import Any, Mapping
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


def _parse_finite_number(
    val: Any, field_name: str, class_idx: int | None = None
) -> float:
    """Validate that val is a finite numeric value (rejecting bool, NaN, Inf)."""
    ctx = f" for class {class_idx}" if class_idx is not None else ""
    if isinstance(val, bool) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"{field_name}{ctx} must be a finite numeric value (not bool), "
            f"got {type(val).__name__}: {val!r}."
        )
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(
            f"{field_name}{ctx} must be finite (cannot be NaN or Inf), got {val!r}."
        )
    return num


def _extract_head_data(
    candidate: Any, class_idx: int
) -> tuple[float | None, float | None]:
    """
    Extract and validate (waiting_time, arrival_hour) from a queue head.
    Supports dictionary mappings, dataclass instances, or object attributes.
    Does not extract or use patient_id for selection.
    """
    if candidate is None:
        return None, None

    if isinstance(candidate, Mapping):
        w = candidate.get("waiting_time", candidate.get("waiting_age", None))
        a = candidate.get("arrival_hour", None)
    else:
        w = getattr(candidate, "waiting_time", getattr(candidate, "waiting_age", None))
        a = getattr(candidate, "arrival_hour", None)

    w_val: float | None = None
    if w is not None:
        w_val = _parse_finite_number(w, "waiting_time", class_idx)
        if w_val < 0.0:
            raise ValueError(
                f"waiting_time for class {class_idx} must be non-negative (>= 0), got {w_val}."
            )

    a_val: float | None = None
    if a is not None:
        a_val = _parse_finite_number(a, "arrival_hour", class_idx)

    return w_val, a_val


def fcfs_select_action(
    action_mask: np.ndarray,
    queue_heads: dict[int, Any] | None = None,
    env: Any = None,
    simulated_hour: int | None = None,
) -> int:
    """
    Stateless decision rule for First-Come, First-Served (FCFS).

    Args:
        action_mask: 1D boolean array of length 4 indicating action validity.
        queue_heads: Optional mapping {class_index: head_patient_data}.
        env: Optional environment reference providing env.queues.
        simulated_hour: Optional current simulated hour for clock conversion.

    Returns:
        int: Selected action in {0, 1, 2, 3}.

    Raises:
        ValueError: If action_mask is invalid, or if required queue head data is
            missing, non-finite, negative, or contains contradictory timestamps.
    """
    mask = _validate_action_mask(action_mask)

    if queue_heads is not None and not isinstance(queue_heads, Mapping):
        raise ValueError(
            f"queue_heads must be a mapping when provided, got {type(queue_heads).__name__}."
        )

    # Resolve and validate clock hour if available
    raw_clock = simulated_hour
    if raw_clock is None and env is not None:
        raw_clock = getattr(env, "current_hour", None)
    clock: float | None = (
        _parse_finite_number(raw_clock, "simulated_hour")
        if raw_clock is not None
        else None
    )

    eligible = [k for k in (0, 1, 2) if mask[k]]
    if len(eligible) == 0:
        return 3

    class_keys = {0: "critical", 1: "urgent", 2: "standard"}

    # When only 1 class is eligible, return it directly unless explicit candidate data
    # was supplied (in which case validate supplied timestamps first).
    if len(eligible) == 1:
        k_only = eligible[0]
        if queue_heads is not None and k_only in queue_heads and queue_heads[k_only] is not None:
            w_only, a_only = _extract_head_data(queue_heads[k_only], k_only)
            if w_only is None and a_only is None:
                raise ValueError(
                    f"Queue head for class {k_only} has neither waiting_time nor arrival_hour."
                )
            if w_only is not None and a_only is not None and clock is not None:
                if abs((w_only + a_only) - clock) > 1e-5:
                    raise ValueError(
                        f"Contradictory queue head data for class {k_only}: "
                        f"waiting_time ({w_only}) + arrival_hour ({a_only}) != simulated_hour ({clock})."
                    )
            if w_only is None and a_only is not None and clock is not None and (clock - a_only) < 0.0:
                raise ValueError(
                    f"Contradictory queue head data for class {k_only}: "
                    f"arrival_hour ({a_only}) exceeds simulated_hour ({clock})."
                )
        return k_only

    # Extract head data for all eligible classes (>= 2)
    candidates: dict[int, tuple[float | None, float | None]] = {}
    for k in eligible:
        head_data = None
        if queue_heads is not None and k in queue_heads:
            head_data = queue_heads[k]
        elif env is not None and hasattr(env, "queues"):
            q_list = env.queues.get(class_keys[k], [])
            if len(q_list) > 0:
                head_data = q_list[0]

        if head_data is None:
            raise ValueError(
                f"FCFS requires queue head information for eligible class {k} "
                "(via info['queue_heads'] or env reference) to determine the globally oldest patient."
            )
        candidates[k] = _extract_head_data(head_data, k)

    # Validate and normalize waiting age for each candidate
    normalized_waits: dict[int, float] = {}
    has_wait: list[int] = []
    has_arr: list[int] = []

    for k in eligible:
        w, a = candidates[k]
        if w is None and a is None:
            raise ValueError(
                f"Queue head for class {k} has neither waiting_time nor arrival_hour."
            )

        # Check single-candidate contradiction against known clock
        if w is not None and a is not None and clock is not None:
            if abs((w + a) - clock) > 1e-5:
                raise ValueError(
                    f"Contradictory queue head data for class {k}: "
                    f"waiting_time ({w}) + arrival_hour ({a}) != simulated_hour ({clock})."
                )

        if w is not None:
            has_wait.append(k)
        if a is not None:
            has_arr.append(k)

    # Check for mixed-field situation without reference clock
    mixed_fields = len(has_wait) > 0 and len(has_wait) < len(eligible)
    if mixed_fields:
        if clock is None:
            raise ValueError(
                "FCFS cannot establish a common comparable waiting age across candidates "
                "with mixed fields (some supply only waiting_time, others supply only arrival_hour) "
                "without a verified simulated clock."
            )
        # Convert all arrival hours using the verified clock
        for k in eligible:
            w, a = candidates[k]
            if w is not None:
                normalized_waits[k] = w
            else:
                assert a is not None
                converted_wait = float(clock - a)
                if converted_wait < 0.0:
                    raise ValueError(
                        f"Contradictory queue head data for class {k}: "
                        f"arrival_hour ({a}) exceeds simulated_hour ({clock})."
                    )
                normalized_waits[k] = converted_wait
    elif len(has_wait) == len(eligible):
        # All supply waiting_time
        for k in eligible:
            w, _ = candidates[k]
            assert w is not None
            normalized_waits[k] = w

        # Cross-candidate consistency check if arrival hours are also present
        for i in range(len(eligible)):
            for j in range(i + 1, len(eligible)):
                ki, kj = eligible[i], eligible[j]
                wi, ai = candidates[ki]
                wj, aj = candidates[kj]
                if wi is not None and wj is not None and ai is not None and aj is not None:
                    # Implied clocks must agree
                    if abs((wi + ai) - (wj + aj)) > 1e-5:
                        raise ValueError(
                            f"Contradictory queue head data across classes {ki} and {kj}: "
                            f"implied simulated clock mismatch ({wi + ai} != {wj + aj})."
                        )
                    # Direction must be consistent: wi > wj <=> ai < aj
                    if (wi > wj and ai > aj) or (wi < wj and ai < aj):
                        raise ValueError(
                            f"Contradictory queue head data across classes {ki} and {kj}: "
                            "inverted wait/arrival relationship."
                        )
    else:
        # All supply only arrival_hour
        for k in eligible:
            _, a = candidates[k]
            assert a is not None
            if clock is not None:
                converted_wait = float(clock - a)
                if converted_wait < 0.0:
                    raise ValueError(
                        f"Contradictory queue head data for class {k}: "
                        f"arrival_hour ({a}) exceeds simulated_hour ({clock})."
                    )
                normalized_waits[k] = converted_wait
            else:
                normalized_waits[k] = -a  # Earlier arrival corresponds to larger effective wait

    # Sort candidates by:
    # 1. Greatest waiting age (-normalized_wait)
    # 2. Class priority: Critical (0) > Urgent (1) > Standard (2)
    def sort_key(k: int) -> tuple[float, int]:
        return (-normalized_waits[k], k)

    best_action = min(eligible, key=sort_key)
    return best_action


class FCFSPolicy:
    """
    First-Come, First-Served admission policy.
    Selects the class containing the globally oldest waiting patient.
    """

    def __init__(self, env: Any = None) -> None:
        self.name = "FCFS"
        self._env = env

    def bind_env(self, env: Any) -> None:
        """Bind environment reference for white-box queue inspection."""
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
        Select action admitting the globally oldest eligible queue head.

        Args:
            obs: 13-dimensional observation vector (unused by FCFS).
            action_mask: 1D boolean array of length 4.
            deterministic: Parameter accepted for Member 4 API parity (defaults to False).
            info: Optional environment diagnostics dictionary containing 'queue_heads'.
            env: Optional environment reference overriding bound instance.

        Returns:
            int: Selected action in {0, 1, 2, 3}.
        """
        active_env = env if env is not None else self._env
        queue_heads = None
        clock = None
        if info is not None:
            queue_heads = info.get("queue_heads", None)
            clock = info.get("simulated_hour", info.get("hour", None))

        return fcfs_select_action(
            action_mask=action_mask,
            queue_heads=queue_heads,
            env=active_env,
            simulated_hour=clock,
        )
