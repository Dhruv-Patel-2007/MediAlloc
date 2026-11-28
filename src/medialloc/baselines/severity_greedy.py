"""
Severity-Weighted Greedy Baseline Policy for MediAlloc.
Specification: Master Blueprint v3.3.2 Section 8.1.4.

Maximizes instantaneous urgency-weighted deterioration risk per unit nominal
expected bed stay across eligible queue heads:
    score_k = omega_k * p_k(w_max,k) / E[S_k]

where the hourly deterioration hazard follows Section 5.1:
    p_k(w) = min(1.0, p0_k * (1.0 + w / T_haz_k))

Parameters are read dynamically from the runtime EnvironmentConfig:
    - omega_k: env_config.class_weights (Critical=3, Urgent=2, Standard=1)
    - p0_k:    env_config.p0_k
    - T_haz_k: env_config.T_haz_k
    - E[S_k]:  env_config.mu_k (nominal class means: 72.0, 48.0, 24.0; never E_S_rounded)

Raw unclipped waiting ages (w_max,k) are resolved strictly from:
    1. info["raw_max_wait_hours"]
    2. info["queue_heads"]
    3. env.queues (FIFO head waiting age fallback)

Normalized observation features obs[5..7] are never used.
Tie-breaking: Critical (0) > Urgent (1) > Standard (2).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
import numpy as np

from medialloc.config_loader import load_environment_config

_CLASS_KEYS: dict[int, str] = {0: "critical", 1: "urgent", 2: "standard"}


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
    val: Any,
    field_name: str,
    class_idx: int | None = None,
    *,
    strict_positive: bool = False,
) -> float:
    """Validate that val is a finite, non-negative (or > 0) numeric value (rejecting bool)."""
    ctx = f" for class {class_idx}" if class_idx is not None else ""
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        req = "strictly positive (> 0)" if strict_positive else "non-negative (>= 0)"
        raise ValueError(
            f"{field_name}{ctx} must be a finite {req} number (not bool), "
            f"got {type(val).__name__}: {val!r}."
        )
    num = float(val)
    if not math.isfinite(num) or (num <= 0.0 if strict_positive else num < 0.0):
        cond = "> 0" if strict_positive else ">= 0"
        desc = "strictly positive" if strict_positive else "non-negative"
        raise ValueError(
            f"{field_name}{ctx} must be finite and {desc} ({cond}), got {val!r}."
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


def _resolve_env_config(env_config: Any = None, env: Any = None) -> Any:
    """Resolve runtime EnvironmentConfig from explicit arg, env, or repository loader."""
    if env_config is not None:
        return env_config
    if env is not None:
        direct_cfg = getattr(env, "env_config", None)
        if direct_cfg is not None:
            return direct_cfg
        unwrapped = getattr(env, "unwrapped", None)
        if unwrapped is not None:
            unwrapped_cfg = getattr(unwrapped, "env_config", None)
            if unwrapped_cfg is not None:
                return unwrapped_cfg
    return load_environment_config()


def _extract_class_config_value(
    env_config: Any,
    attr_name: str,
    class_idx: int,
    *,
    strict_positive: bool = False,
) -> float:
    """Extract and validate a per-class parameter from an EnvironmentConfig-like object."""
    mapping = getattr(env_config, attr_name, None)
    if not isinstance(mapping, Mapping):
        raise ValueError(
            f"env_config.{attr_name} must be a mapping with class keys, got {type(mapping).__name__}."
        )
    class_key = _CLASS_KEYS[class_idx]
    if class_key in mapping:
        raw_val = mapping[class_key]
    elif class_idx in mapping:
        raw_val = mapping[class_idx]
    else:
        raise ValueError(
            f"env_config.{attr_name} missing key {class_key!r} (class {class_idx})."
        )
    return _parse_nonneg_finite_number(
        raw_val,
        f"env_config.{attr_name}[{class_key!r}]",
        class_idx,
        strict_positive=strict_positive,
    )


def _resolve_weights(
    weights: Mapping[int, Any] | Sequence[Any] | None,
    env_config: Any,
) -> dict[int, float]:
    """Resolve urgency weights omega_k from explicit override or env_config.class_weights."""
    if weights is not None:
        return _validate_weights(weights)
    return {
        k: _extract_class_config_value(env_config, "class_weights", k, strict_positive=False)
        for k in (0, 1, 2)
    }


def compute_class_hazard(
    class_idx: int,
    wait_hours: float,
    env_config: Any,
) -> float:
    """
    Compute hourly deterioration hazard probability per README Section 5.1:
        p_k(w) = min(1.0, p0_k * (1.0 + w / T_haz_k))
    """
    if isinstance(class_idx, bool) or class_idx not in _CLASS_KEYS:
        raise ValueError(f"class_idx must be in {{0, 1, 2}}, got {class_idx!r}.")
    w = _parse_nonneg_finite_number(wait_hours, "wait_hours", class_idx)
    p0 = _extract_class_config_value(env_config, "p0_k", class_idx, strict_positive=False)
    if p0 > 1.0:
        raise ValueError(
            f"env_config.p0_k[{_CLASS_KEYS[class_idx]!r}] must be <= 1.0, got {p0}."
        )
    t_haz = _extract_class_config_value(env_config, "T_haz_k", class_idx, strict_positive=True)
    prob = p0 * (1.0 + w / t_haz)
    return float(min(1.0, max(0.0, prob)))


def compute_severity_greedy_score(
    class_idx: int,
    wait_hours: float,
    env_config: Any,
    weights: Mapping[int, Any] | Sequence[Any] | None = None,
) -> float:
    """
    Compute Severity-Weighted Greedy priority score per README Section 8.1.4:
        score_k = omega_k * p_k(w) / E[S_k]

    Uses nominal class-specific expected stay E[S_k] = env_config.mu_k[k]
    (critical=72.0, urgent=48.0, standard=24.0), never E_S_rounded.
    """
    if isinstance(class_idx, bool) or class_idx not in _CLASS_KEYS:
        raise ValueError(f"class_idx must be in {{0, 1, 2}}, got {class_idx!r}.")
    omega = _resolve_weights(weights, env_config)
    hazard = compute_class_hazard(class_idx, wait_hours, env_config)
    expected_stay = _extract_class_config_value(env_config, "mu_k", class_idx, strict_positive=True)
    return float(omega[class_idx] * hazard / expected_stay)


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
    weights: dict[int, float] | Sequence[float] | None = None,
    env_config: Any = None,
) -> int:
    """
    Stateless decision rule for Severity-Weighted Greedy (README Section 8.1.4).

    Maximizes:
        score_k = omega_k * p_k(w_max,k) / E[S_k]
    with deterministic tie-breaking: Critical (0) > Urgent (1) > Standard (2).

    Args:
        action_mask: 1D boolean array of length 4 indicating action validity.
        raw_max_wait_hours: Optional mapping {class_index: raw_wait_hours}.
        queue_heads: Optional mapping {class_index: head_patient_data}.
        env: Optional environment reference providing env.queues and/or env.env_config.
        weights: Optional class priority weights overriding env_config.class_weights.
        env_config: Optional EnvironmentConfig overriding env.env_config and YAML defaults.

    Returns:
        int: Selected action in {0, 1, 2, 3}.

    Raises:
        ValueError: If action_mask, weights, or env_config are invalid, or if raw wait
            time is missing, non-finite, or negative when multiple classes are eligible.
    """
    mask = _validate_action_mask(action_mask)
    active_cfg = _resolve_env_config(env_config=env_config, env=env)
    omega = _resolve_weights(weights, active_cfg)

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

    eligible = [k for k in (0, 1, 2) if mask[k]]
    if len(eligible) == 0:
        return 3
    if len(eligible) == 1:
        k_only = eligible[0]
        # Validate queue_heads if explicitly supplied for the single eligible class
        if queue_heads is not None and k_only in queue_heads and queue_heads[k_only] is not None:
            _extract_raw_wait_for_class(k_only, raw_max_wait_hours, queue_heads, None, _CLASS_KEYS)
        return k_only

    # Resolve raw unclipped max waiting time per eligible class
    raw_waits: dict[int, float] = {}
    for k in eligible:
        w_val = _extract_raw_wait_for_class(
            k, raw_max_wait_hours, queue_heads, env, _CLASS_KEYS
        )
        if w_val is None:
            raise ValueError(
                f"SeverityWeightedGreedyPolicy requires raw max wait times for eligible class {k} "
                "(via info['raw_max_wait_hours'], info['queue_heads'], or env.queues). "
                "Normalized obs[5..7] cannot be used."
            )
        raw_waits[k] = w_val

    # Validate configured parameters across all eligible classes
    scores: dict[int, float] = {
        k: compute_severity_greedy_score(k, raw_waits[k], active_cfg, weights=omega)
        for k in eligible
    }

    # Tie-breaking: Critical (0) > Urgent (1) > Standard (2).
    # Tolerance guards analytically equal fractions against 1-ULP IEEE-754 differences
    # (e.g., 3*0.020/72.0 vs 2*0.020/48.0).
    best_action = eligible[0]
    best_score = scores[best_action]
    for k in eligible[1:]:
        candidate_score = scores[k]
        if candidate_score > best_score and not math.isclose(
            candidate_score, best_score, rel_tol=1e-12, abs_tol=1e-15
        ):
            best_action = k
            best_score = candidate_score
    return best_action


def severity_greedy_select_action(
    obs: np.ndarray | None,
    action_mask: np.ndarray,
    info: Mapping[str, Any] | None = None,
    env: Any = None,
    env_config: Any = None,
    *,
    weights: dict[int, float] | Sequence[float] | None = None,
) -> int:
    """
    Public compatibility entrypoint for Severity-Weighted Greedy (README §8.1.4).

    Signature aligned for cross-member evaluators (e.g. M5 `evaluate_all.py`):
        severity_greedy_select_action(obs, mask, info=info, env=env)

    Uses `info["raw_max_wait_hours"]`, `info["queue_heads"]`, or `env.queues` fallback;
    never infers waiting time from normalized `obs`.
    """
    del obs  # Normalized observation features must never be used for raw waiting ages.
    if info is not None and not isinstance(info, Mapping):
        raise ValueError(
            f"info must be a mapping when provided, got {type(info).__name__}."
        )
    raw_waits = info.get("raw_max_wait_hours", None) if info is not None else None
    queue_heads = info.get("queue_heads", None) if info is not None else None
    return greedy_select_action(
        action_mask=action_mask,
        raw_max_wait_hours=raw_waits,  # type: ignore[arg-type]
        queue_heads=queue_heads,  # type: ignore[arg-type]
        env=env,
        weights=weights,
        env_config=env_config,
    )


class SeverityWeightedGreedyPolicy:
    """
    Severity-Weighted Greedy admission policy (README Section 8.1.4).
    Selects the waiting class maximizing omega_k * p_k(w_max,k) / E[S_k].
    """

    def __init__(
        self,
        env: Any = None,
        weights: dict[int, float] | Sequence[float] | None = None,
        env_config: Any = None,
    ) -> None:
        if weights is not None:
            _validate_weights(weights)
        self.name = "Severity-Weighted-Greedy"
        self._env = env
        self._env_config = env_config
        self.weights = weights

    def bind_env(self, env: Any) -> None:
        """Bind environment reference for queue and config inspection."""
        self._env = env

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
        info: dict[str, Any] | None = None,
        *,
        env: Any = None,
        env_config: Any = None,
    ) -> int:
        """
        Select action maximizing score_k = omega_k * p_k(w_max,k) / E[S_k].

        Args:
            obs: 13-dimensional observation vector (unused by Greedy).
            action_mask: 1D boolean array of length 4.
            deterministic: Accepted for Member 4 API parity (defaults to False).
            info: Optional environment diagnostics dictionary.
            env: Optional environment reference overriding bound instance.
            env_config: Optional EnvironmentConfig overriding bound or env config.

        Returns:
            int: Selected action in {0, 1, 2, 3}.
        """
        del deterministic  # Policy is inherently deterministic.
        active_env = env if env is not None else self._env
        active_cfg = env_config if env_config is not None else self._env_config
        return severity_greedy_select_action(
            obs=obs,
            action_mask=action_mask,
            info=info,
            env=active_env,
            env_config=active_cfg,
            weights=self.weights,
        )
