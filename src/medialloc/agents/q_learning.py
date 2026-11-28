"""Masked Tabular Q-Learning agent and 2,304-state discretizer (MediAlloc v3.3.2)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from medialloc.baselines.fixed_priority import fixed_priority_select_action

try:
    from medialloc.agents._mask_utils import (
        validate_action_mask as _shared_validate_action_mask,
    )
except ImportError:
    _shared_validate_action_mask = None

WAIT_ACTION = 3


def validate_action_mask(mask: Any, action_dim: int = 4) -> np.ndarray:
    """Validate an action mask and enforce the mandatory WAIT (index 3) invariant."""
    if _shared_validate_action_mask is not None:
        arr = _shared_validate_action_mask(mask, action_dim=action_dim)
    else:
        arr = np.asarray(mask, dtype=bool)
        if arr.shape != (action_dim,):
            raise ValueError(
                f"Expected action mask of shape ({action_dim},), got {arr.shape}."
            )
        if not np.any(arr):
            raise ValueError(
                "Action mask has zero valid actions; at least WAIT must be valid."
            )

    if action_dim <= WAIT_ACTION or not bool(arr[WAIT_ACTION]):
        raise ValueError(
            f"Action mask must keep WAIT (action {WAIT_ACTION}) valid; got {arr.tolist()}."
        )
    return arr


NUM_FREE_BED_BINS = 4
NUM_QUEUE_BINS = 4
NUM_CRIT_WAIT_BINS = 3
NUM_ARRIVAL_PROXY_BINS = 3
NUM_STATES = (
    NUM_FREE_BED_BINS
    * NUM_QUEUE_BINS
    * NUM_QUEUE_BINS
    * NUM_QUEUE_BINS
    * NUM_CRIT_WAIT_BINS
    * NUM_ARRIVAL_PROXY_BINS
)  # 4 * 4 * 4 * 4 * 3 * 3 = 2,304
NUM_ACTIONS = 4
OBS_DIM = 13


@dataclass
class QLearningConfig:
    """Configuration for the 2,304-state masked tabular Q-Learning agent.

    Note: `alpha`, `epsilon_start`, `epsilon_min`, and `epsilon_decay` are `None`
    in `configs/experiments.yaml` until Member 1/team populate approved values.
    Use `provisional_smoke_defaults()` only for bounded smoke tests.
    """

    alpha: float | None = None
    gamma: float = 0.99
    epsilon_start: float | None = None
    epsilon_min: float | None = None
    epsilon_decay: float | None = None
    fallback_visit_threshold: int = 5
    queue_norm_const: float = 10.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if not (0.0 < float(self.gamma) <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}.")
        if self.alpha is not None and not (0.0 < float(self.alpha) <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}.")
        if self.epsilon_start is not None and not (0.0 <= float(self.epsilon_start) <= 1.0):
            raise ValueError(
                f"epsilon_start must be in [0, 1], got {self.epsilon_start}."
            )
        if self.epsilon_min is not None and not (0.0 <= float(self.epsilon_min) <= 1.0):
            raise ValueError(f"epsilon_min must be in [0, 1], got {self.epsilon_min}.")
        if (
            self.epsilon_start is not None
            and self.epsilon_min is not None
            and float(self.epsilon_min) > float(self.epsilon_start)
        ):
            raise ValueError(
                f"epsilon_min ({self.epsilon_min}) cannot exceed epsilon_start ({self.epsilon_start})."
            )
        if self.epsilon_decay is not None and not (0.0 < float(self.epsilon_decay) <= 1.0):
            raise ValueError(
                f"epsilon_decay must be in (0, 1], got {self.epsilon_decay}."
            )
        if type(self.fallback_visit_threshold) is bool or int(self.fallback_visit_threshold) < 0:
            raise ValueError(
                f"fallback_visit_threshold must be a non-negative int, got {self.fallback_visit_threshold}."
            )
        if float(self.queue_norm_const) <= 0.0:
            raise ValueError(
                f"queue_norm_const must be positive, got {self.queue_norm_const}."
            )

    def require_training_hyperparameters(self) -> tuple[float, float, float, float]:
        """Return validated training hyperparameters or raise if any are unset (`None`)."""
        missing = [
            name
            for name in ("alpha", "epsilon_start", "epsilon_min", "epsilon_decay")
            if getattr(self, name) is None
        ]
        if missing:
            raise ValueError(
                "Missing required Q-Learning training hyperparameters "
                f"{missing}. Populate `configs/experiments.yaml` (Request M3-1) or pass "
                "explicit values; full-scale training will not invent defaults."
            )
        return (
            float(self.alpha),  # type: ignore[arg-type]
            float(self.epsilon_start),  # type: ignore[arg-type]
            float(self.epsilon_min),  # type: ignore[arg-type]
            float(self.epsilon_decay),  # type: ignore[arg-type]
        )

    @classmethod
    def provisional_smoke_defaults(
        cls,
        *,
        seed: int | None = None,
        fallback_visit_threshold: int = 5,
        queue_norm_const: float = 10.0,
    ) -> QLearningConfig:
        """Create a clearly marked provisional config for bounded smoke tests only."""
        return cls(
            alpha=0.1,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.995,
            fallback_visit_threshold=fallback_visit_threshold,
            queue_norm_const=queue_norm_const,
            seed=seed,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QLearningConfig:
        """Construct `QLearningConfig` from a dictionary."""
        return cls(**data)


def state_index(
    free_bed_bin: int,
    critical_q_bin: int,
    urgent_q_bin: int,
    standard_q_bin: int,
    critical_wait_bin: int,
    arrival_proxy_bin: int,
) -> int:
    """Encode the six discrete component bins into a collision-free index in `[0, 2303]`."""
    bins_and_limits = (
        ("free_bed_bin", free_bed_bin, NUM_FREE_BED_BINS),
        ("critical_q_bin", critical_q_bin, NUM_QUEUE_BINS),
        ("urgent_q_bin", urgent_q_bin, NUM_QUEUE_BINS),
        ("standard_q_bin", standard_q_bin, NUM_QUEUE_BINS),
        ("critical_wait_bin", critical_wait_bin, NUM_CRIT_WAIT_BINS),
        ("arrival_proxy_bin", arrival_proxy_bin, NUM_ARRIVAL_PROXY_BINS),
    )
    for name, val, limit in bins_and_limits:
        if type(val) is bool or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, got {val!r}.")
        if not (0 <= int(val) < limit):
            raise ValueError(f"{name} must be in [0, {limit - 1}], got {val}.")

    idx = int(free_bed_bin)
    idx = idx * NUM_QUEUE_BINS + int(critical_q_bin)
    idx = idx * NUM_QUEUE_BINS + int(urgent_q_bin)
    idx = idx * NUM_QUEUE_BINS + int(standard_q_bin)
    idx = idx * NUM_CRIT_WAIT_BINS + int(critical_wait_bin)
    idx = idx * NUM_ARRIVAL_PROXY_BINS + int(arrival_proxy_bin)
    return idx


def _bin_count_0_1_23_4plus(count: int) -> int:
    """Map non-negative integer count to 4 bins: `0`, `1`, `2-3`, `4+`."""
    if count <= 0:
        return 0
    if count == 1:
        return 1
    if count <= 3:
        return 2
    return 3


def _bin_free_beds(free_beds: int) -> int:
    """Map free-bed count to 4 bins: `0`, `1`, `2`, `3+`."""
    if free_beds <= 0:
        return 0
    if free_beds == 1:
        return 1
    if free_beds == 2:
        return 2
    return 3


def discretize_observation(
    obs: np.ndarray,
    bed_capacity: int,
    queue_norm_const: float = 10.0,
) -> int:
    """Discretize a 13D MediAlloc observation into the 2,304-state index `[0, 2303]`.

    `bed_capacity` is required because `obs[0]` exposes `free_beds / B`, which
    cannot uniquely identify integer free-bed counts across `B in {8..12}`.
    """
    arr = np.asarray(obs, dtype=np.float64)
    if arr.shape != (OBS_DIM,):
        raise ValueError(f"Expected observation of shape ({OBS_DIM},), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Observation contains non-finite values (NaN or Inf).")

    if type(bed_capacity) is bool or not isinstance(bed_capacity, (int, np.integer)):
        raise ValueError(f"bed_capacity must be a positive integer, got {bed_capacity!r}.")
    b_cap = int(bed_capacity)
    if b_cap <= 0:
        raise ValueError(f"bed_capacity must be positive, got {b_cap}.")
    if float(queue_norm_const) <= 0.0:
        raise ValueError(f"queue_norm_const must be positive, got {queue_norm_const}.")

    free_beds = max(0, int(round(float(arr[0]) * b_cap)))
    b_bin = _bin_free_beds(free_beds)

    q_norm = float(queue_norm_const)
    c_bin = _bin_count_0_1_23_4plus(max(0, int(round(float(arr[2]) * q_norm))))
    u_bin = _bin_count_0_1_23_4plus(max(0, int(round(float(arr[3]) * q_norm))))
    s_bin = _bin_count_0_1_23_4plus(max(0, int(round(float(arr[4]) * q_norm))))

    crit_wait_ratio = float(arr[5])
    if crit_wait_ratio < 0.5 - 1e-6:
        w_bin = 0
    elif crit_wait_ratio <= 1.0 + 1e-6:
        w_bin = 1
    else:
        w_bin = 2

    arrival_proxy = float(arr[12])
    if arrival_proxy < 0.40 - 1e-6:
        a_bin = 0
    elif arrival_proxy <= 0.60 + 1e-6:
        a_bin = 1
    else:
        a_bin = 2

    return state_index(b_bin, c_bin, u_bin, s_bin, w_bin, a_bin)


class QLearningAgent:
    """Masked tabular Q-Learning agent with Fixed Priority fallback and ablation support."""

    def __init__(self, config: QLearningConfig | None = None) -> None:
        self.config = config or QLearningConfig()
        self.q_table = np.zeros((NUM_STATES, NUM_ACTIONS), dtype=np.float64)
        self.state_visits = np.zeros((NUM_STATES,), dtype=np.int64)
        self.rng = np.random.default_rng(self.config.seed)

        self.epsilon: float = (
            float(self.config.epsilon_start)
            if self.config.epsilon_start is not None
            else 0.0
        )
        self.env_steps: int = 0
        self.train_steps: int = 0

        # Inference-only diagnostics (never mutate q_table or trained state_visits).
        self.eval_state_visits = np.zeros((NUM_STATES,), dtype=np.int64)
        self.inference_steps: int = 0
        self.fallback_count: int = 0

    def reset_inference_stats(self) -> None:
        """Reset inference-only fallback and visit counters before an evaluation run."""
        self.eval_state_visits.fill(0)
        self.inference_steps = 0
        self.fallback_count = 0

    def inference_stats(self) -> dict[str, Any]:
        """Return inference fallback count, rate, and unique states visited."""
        rate = (
            float(self.fallback_count) / float(self.inference_steps)
            if self.inference_steps > 0
            else 0.0
        )
        return {
            "inference_steps": int(self.inference_steps),
            "fallback_count": int(self.fallback_count),
            "fallback_rate": rate,
            "eval_unique_states_visited": int(np.count_nonzero(self.eval_state_visits)),
        }

    def _greedy_valid_action(
        self,
        state: int,
        valid_actions: np.ndarray,
        *,
        random_tie_break: bool,
    ) -> int:
        q_vals = self.q_table[state, valid_actions]
        max_q = float(np.max(q_vals))
        best_candidates = valid_actions[np.isclose(q_vals, max_q, rtol=0.0, atol=1e-12)]
        if len(best_candidates) == 1 or not random_tie_break:
            return int(best_candidates[0])
        return int(self.rng.choice(best_candidates))

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        bed_capacity: int,
        deterministic: bool = False,
        use_fallback: bool = True,
    ) -> int:
        """Select a valid action in `{0, 1, 2, 3}` for the given observation and mask.

        During training (`deterministic=False`), uses epsilon-greedy exploration over
        valid actions without Fixed Priority fallback. During inference
        (`deterministic=True`), uses Fixed Priority fallback when `use_fallback=True`
        and `state_visits[s] < fallback_visit_threshold`.
        """
        mask = validate_action_mask(action_mask, action_dim=NUM_ACTIONS)
        valid_actions = np.flatnonzero(mask)
        state = discretize_observation(
            obs,
            bed_capacity=bed_capacity,
            queue_norm_const=self.config.queue_norm_const,
        )

        if deterministic:
            self.inference_steps += 1
            self.eval_state_visits[state] += 1
            if use_fallback and int(self.state_visits[state]) < int(
                self.config.fallback_visit_threshold
            ):
                action = fixed_priority_select_action(mask)
                if not mask[action]:
                    raise ValueError(
                        f"Fixed Priority fallback selected invalid action {action}."
                    )
                self.fallback_count += 1
                return int(action)
            return self._greedy_valid_action(state, valid_actions, random_tie_break=False)

        if float(self.rng.random()) < self.epsilon:
            return int(self.rng.choice(valid_actions))
        return self._greedy_valid_action(state, valid_actions, random_tie_break=True)

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        next_mask: np.ndarray,
        *,
        bed_capacity: int,
    ) -> dict[str, float]:
        """Apply one masked Bellman Q-Learning update.

        Aligned with `_common.py:run_episode()`, which validates `action` against
        the current mask prior to `env.step()` and passes `is_terminated = bool(terminated)`
        so hour-336 horizon truncation (`truncated=True`) still bootstraps.
        """
        if type(action) is bool or not isinstance(action, (int, np.integer)):
            raise ValueError(f"action must be an integer in [0, 3], got {action!r}.")
        act = int(action)
        if not (0 <= act < NUM_ACTIONS):
            raise ValueError(f"action must be in [0, {NUM_ACTIONS - 1}], got {act}.")

        alpha, _, _, _ = self.config.require_training_hyperparameters()
        validated_next_mask = validate_action_mask(next_mask, action_dim=NUM_ACTIONS)

        state = discretize_observation(
            obs,
            bed_capacity=bed_capacity,
            queue_norm_const=self.config.queue_norm_const,
        )
        next_state = discretize_observation(
            next_obs,
            bed_capacity=bed_capacity,
            queue_norm_const=self.config.queue_norm_const,
        )

        if terminated:
            target = float(reward)
        else:
            valid_next = np.flatnonzero(validated_next_mask)
            next_max_q = float(np.max(self.q_table[next_state, valid_next]))
            target = float(reward) + float(self.config.gamma) * next_max_q

        td_error = target - float(self.q_table[state, act])
        self.q_table[state, act] += alpha * td_error
        self.state_visits[state] += 1
        self.env_steps += 1
        self.train_steps += 1
        return {"td_error": float(td_error), "abs_td_error": float(abs(td_error))}

    def decay_epsilon(self) -> float:
        """Apply one episode-level exponential epsilon decay step."""
        _, _, eps_min, eps_decay = self.config.require_training_hyperparameters()
        self.epsilon = max(eps_min, self.epsilon * eps_decay)
        return self.epsilon

    def state_dict(self) -> dict[str, Any]:
        """Return serializable agent state."""
        return {
            "q_table": self.q_table.copy(),
            "state_visits": self.state_visits.copy(),
            "epsilon": float(self.epsilon),
            "env_steps": int(self.env_steps),
            "train_steps": int(self.train_steps),
            "config": self.config.to_dict(),
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore agent state from `state_dict()`."""
        q_table = np.asarray(state["q_table"], dtype=np.float64)
        state_visits = np.asarray(state["state_visits"], dtype=np.int64)
        if q_table.shape != (NUM_STATES, NUM_ACTIONS):
            raise ValueError(
                f"Expected q_table shape ({NUM_STATES}, {NUM_ACTIONS}), got {q_table.shape}."
            )
        if state_visits.shape != (NUM_STATES,):
            raise ValueError(
                f"Expected state_visits shape ({NUM_STATES},), got {state_visits.shape}."
            )
        self.q_table = q_table.copy()
        self.state_visits = state_visits.copy()
        self.epsilon = float(state["epsilon"])
        self.env_steps = int(state["env_steps"])
        self.train_steps = int(state["train_steps"])
        if "rng_state" in state and state["rng_state"] is not None:
            self.rng.bit_generator.state = state["rng_state"]

    def save(self, path: str | Path) -> Path:
        """Save Q-table, visit counts, config, and RNG state to a `.npz` archive."""
        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            q_table=self.q_table,
            state_visits=self.state_visits,
            epsilon=np.array([self.epsilon], dtype=np.float64),
            env_steps=np.array([self.env_steps], dtype=np.int64),
            train_steps=np.array([self.train_steps], dtype=np.int64),
            config_json=np.array([json.dumps(self.config.to_dict())]),
            rng_state_json=np.array([json.dumps(self.rng.bit_generator.state)]),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> QLearningAgent:
        """Restore a `QLearningAgent` from a `.npz` checkpoint archive."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Q-Learning checkpoint not found: {target}")
        with np.load(target, allow_pickle=False) as archive:
            cfg = QLearningConfig.from_dict(json.loads(str(archive["config_json"][0])))
            agent = cls(config=cfg)
            agent.load_state_dict(
                {
                    "q_table": archive["q_table"],
                    "state_visits": archive["state_visits"],
                    "epsilon": float(archive["epsilon"][0]),
                    "env_steps": int(archive["env_steps"][0]),
                    "train_steps": int(archive["train_steps"][0]),
                    "rng_state": json.loads(str(archive["rng_state_json"][0])),
                }
            )
        return agent
