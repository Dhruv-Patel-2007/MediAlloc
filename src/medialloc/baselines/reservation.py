"""
Reservation Baseline Policy for MediAlloc.
Specification: Master Blueprint v3.3.2 Section 8.1.5.

Decision rule:
  1. Always respect action_mask.
  2. Admit Critical (Action 0) whenever valid.
  3. If Critical queue is empty (Action 0 invalid) and free_beds <= reservation_threshold:
     Return WAIT (Action 3), reserving remaining beds for Critical arrivals.
  4. Otherwise, follow Fixed Priority: Urgent (1) -> Standard (2) -> WAIT (3).
"""

from __future__ import annotations

from typing import Any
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


def _validate_strict_int(val: Any, name: str, min_val: int) -> int:
    """Validate strict integer >= min_val, rejecting bool, float, and strings."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(
            f"{name} must be a strict integer (not bool or float), "
            f"got {type(val).__name__}: {val!r}."
        )
    int_val = int(val)
    if int_val < min_val:
        comp = "> 0" if min_val == 1 else f">= {min_val}"
        raise ValueError(f"{name} must be {comp}, got {int_val}.")
    return int_val


def _validate_obs(obs: Any) -> float:
    """Validate observation availability, 1D numeric shape, finiteness, and ratio bounds."""
    if obs is None:
        raise ValueError(
            "ReservationPolicy requires a valid non-None observation vector when reading obs[0]."
        )
    obs_arr = np.asarray(obs)
    if obs_arr.dtype == np.bool_ or not np.issubdtype(obs_arr.dtype, np.number):
        raise ValueError(
            f"obs must have numeric (non-boolean) dtype, got {obs_arr.dtype}."
        )
    if obs_arr.ndim != 1 or obs_arr.shape[0] < 1:
        raise ValueError(
            f"obs must be a non-empty 1D array, got shape {obs_arr.shape}."
        )
    if not np.all(np.isfinite(obs_arr)):
        raise ValueError("obs contains non-finite values (NaN or Inf).")
    obs0 = float(obs_arr[0])
    if obs0 < 0.0 or obs0 > 1.0 + 1e-6:
        raise ValueError(
            f"obs[0] (free bed ratio) must be in [0.0, 1.0], got {obs0}."
        )
    return obs0


def reservation_select_action(
    action_mask: np.ndarray,
    free_beds: int | None = None,
    obs: np.ndarray | None = None,
    B: int | None = None,
    reservation_threshold: int = 1,
) -> int:
    """
    Stateless decision rule for Reservation policy.

    Args:
        action_mask: 1D boolean array of length 4 indicating action validity.
        free_beds: Optional exact non-negative integer count of unoccupied beds.
        obs: Optional observation vector (obs[0] contains free bed ratio b_free / B).
        B: Optional positive integer ICU bed capacity.
        reservation_threshold: Positive integer threshold r of reserved beds (default: 1).

    Returns:
        int: Selected action in {0, 1, 2, 3}.

    Raises:
        ValueError: If action_mask, parameters, or observation are invalid, or if
            free_beds cannot be reliably determined when required.
    """
    mask = _validate_action_mask(action_mask)
    threshold = _validate_strict_int(
        reservation_threshold, "reservation_threshold", min_val=1
    )

    cap_b: int | None = None
    if B is not None:
        cap_b = _validate_strict_int(B, "B", min_val=1)

    validated_free_beds: int | None = None
    if free_beds is not None:
        validated_free_beds = _validate_strict_int(free_beds, "free_beds", min_val=0)

    # 1. Admit Critical whenever valid (must not be blocked by malformed/missing obs)
    if mask[0]:
        return 0

    # 2. If no admission actions are valid at all, return WAIT immediately
    if not (mask[1] or mask[2]):
        return 3

    # 3. Lower-priority classes are valid and Critical is empty.
    # Resolve free_beds using authoritative sources first, then obs[0] only if needed.
    resolved_beds: int | None = None

    if validated_free_beds is not None:
        resolved_beds = validated_free_beds
    else:
        validated_obs0 = _validate_obs(obs)
        # obs[0] == 0.0 strictly means zero free beds
        if validated_obs0 <= 0.0 or abs(validated_obs0) < 1e-6:
            resolved_beds = 0
        elif cap_b is not None:
            # Capacity B is known; verify obs[0] * B is close to an integer within float32 tolerance
            raw_beds = validated_obs0 * cap_b
            nearest_beds = round(raw_beds)
            if abs(raw_beds - nearest_beds) > 1e-4:
                raise ValueError(
                    f"obs[0]={validated_obs0} is inconsistent with integer bed count for B={cap_b} "
                    f"(obs[0] * B = {raw_beds:.6f}, not within 1e-4 of an integer)."
                )
            resolved_beds = int(nearest_beds)
        elif threshold == 1:
            # Analytic interval verification:
            # Across all B in {8, 9, 10, 11, 12}:
            # b_free == 1 <=> 0.0 < obs[0] <= 1/8 = 0.125
            # b_free >= 2 <=> obs[0] >= 2/12 = 0.166667
            if 0.0 < validated_obs0 <= 0.125001:
                resolved_beds = 1
            elif validated_obs0 >= 0.1666:
                resolved_beds = 2  # At least 2 beds; sufficient to know > 1
            else:
                raise ValueError(
                    f"Observation obs[0]={validated_obs0} falls outside valid B in {{8..12}} "
                    "free-bed ratios when B is unknown."
                )
        else:
            # reservation_threshold > 1 cannot be resolved from obs[0] when B is unknown
            raise ValueError(
                f"ReservationPolicy with reservation_threshold={threshold} (>1) "
                f"requires exact free_beds information (via free_beds argument or known capacity B). "
                f"obs[0] alone cannot resolve free_beds <= {threshold} when B is unknown."
            )

    # 4. Reservation condition check
    if resolved_beds <= threshold:
        return 3  # WAIT (reserving remaining beds for future Critical arrivals)

    # 4. Fallback to Fixed Priority (Urgent -> Standard -> WAIT)
    if mask[1]:
        return 1
    if mask[2]:
        return 2

    return 3


class ReservationPolicy:
    """
    Reservation admission policy.
    Reserves r beds exclusively for Critical patients when free beds <= r.
    """

    def __init__(
        self,
        B: int | None = None,
        reservation_threshold: int = 1,
        env: Any = None,
    ) -> None:
        if B is not None:
            B = _validate_strict_int(B, "B", min_val=1)
        reservation_threshold = _validate_strict_int(
            reservation_threshold, "reservation_threshold", min_val=1
        )
        self.name = "Reservation"
        self.B = B
        self.reservation_threshold = reservation_threshold
        self._env = env

    def bind_env(self, env: Any) -> None:
        """Bind environment reference for state inspection."""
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
        Select action respecting bed reservation threshold.

        Args:
            obs: 13-dimensional observation vector (obs[0] contains free bed ratio).
            action_mask: 1D boolean array of length 4.
            deterministic: Accepted for Member 4 API parity (defaults to False).
            info: Optional environment diagnostics dictionary.
            env: Optional environment reference overriding bound instance.

        Returns:
            int: Selected action in {0, 1, 2, 3}.
        """
        active_env = env if env is not None else self._env
        free_beds = None
        b_cap = self.B

        if info is not None and info.get("free_beds") is not None:
            free_beds = info["free_beds"]
        elif active_env is not None and getattr(active_env, "free_beds", None) is not None:
            free_beds = active_env.free_beds

        if b_cap is None and active_env is not None and getattr(active_env, "B", None) is not None:
            b_cap = active_env.B

        return reservation_select_action(
            action_mask=action_mask,
            free_beds=free_beds,
            obs=obs,
            B=b_cap,
            reservation_threshold=self.reservation_threshold,
        )
