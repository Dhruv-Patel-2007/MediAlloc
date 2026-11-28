"""Shared valid-action mask utilities for MediAlloc RL agents."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


def validate_action_mask(mask: Any, action_dim: int = 4) -> np.ndarray:
    """Validate and coerce an action mask into a 1D boolean array.

    Args:
        mask: Array-like mask indicating valid actions (`True`/`1` = valid).
        action_dim: Expected discrete action-space size.

    Returns:
        Boolean NumPy array of shape `(action_dim,)`.

    Raises:
        ValueError: If shape does not match `(action_dim,)`, no action is valid, or
            `WAIT` (action index `3`) is `False` for `action_dim == 4`.
    """
    arr = np.asarray(mask, dtype=bool)
    if arr.shape != (action_dim,):
        raise ValueError(
            f"Expected action mask of shape ({action_dim},), got {arr.shape}."
        )
    if not np.any(arr):
        raise ValueError("Action mask has zero valid actions; at least WAIT must be valid.")
    if action_dim == 4 and not bool(arr[3]):
        raise ValueError("WAIT (action 3) must always be valid in action_mask.")
    return arr


def resolve_action_mask(
    env: gym.Env,
    info: dict[str, Any] | None = None,
    action_dim: int = 4,
) -> np.ndarray:
    """Extract and validate the current action mask from an environment or info dict.

    Supports standard `action_masks()` (sb3-contrib convention), `get_action_mask()`,
    unwrapped variants, and `info["action_mask"]` / `info["action_masks"]`.
    """
    if info is not None:
        for key in ("action_mask", "action_masks"):
            if key in info and info[key] is not None:
                return validate_action_mask(info[key], action_dim=action_dim)

    candidates = [env]
    unwrapped = getattr(env, "unwrapped", None)
    if unwrapped is not None and unwrapped is not env:
        candidates.append(unwrapped)

    for target in candidates:
        for attr in ("action_masks", "get_action_mask"):
            fn = getattr(target, attr, None)
            if callable(fn):
                return validate_action_mask(fn(), action_dim=action_dim)

    raise AttributeError(
        "Environment does not expose `action_masks()` or `get_action_mask()`, "
        "and `info` did not provide an action mask."
    )
