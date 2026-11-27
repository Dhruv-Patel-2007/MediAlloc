"""Shared training, seeding, freeze-gate, and rollout helpers for MediAlloc."""

from __future__ import annotations

import csv
import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import gymnasium as gym
import numpy as np

from medialloc.agents._mask_utils import resolve_action_mask

DEFAULT_TRAIN_BEDS: tuple[int, ...] = (8, 10, 12)
DEFAULT_RHO_BOUNDS: dict[str, tuple[float, float]] = {
    "A": (0.5, 1.3),
    "B": (0.5, 1.0),
}


def ensure_freeze_gate(
    freeze_record_path: str | Path = "results/freeze_record.json",
    allow_unfrozen: bool = False,
) -> dict[str, Any] | None:
    """Enforce the Phase 3 Mandatory Freeze Gate before RL training.

    Returns the parsed freeze record when present, or `None` when `allow_unfrozen=True`
    for smoke tests and mock-environment unit tests.
    """
    path = Path(freeze_record_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    if allow_unfrozen:
        return None

    raise FileNotFoundError(
        f"Mandatory Freeze Gate blocked training: `{path}` not found. "
        "Wait for Member 1 & Member 2 to commit `results/freeze_record.json`, "
        "or pass `allow_unfrozen=True` / `--allow-unfrozen` for mock smoke tests."
    )


class EpisodeSeedStream:
    """Deterministic `SeedSequence`-backed sampler for randomized training episodes."""

    def __init__(
        self,
        training_run_seed: int,
        experiment: str = "A",
        bed_choices: tuple[int, ...] = DEFAULT_TRAIN_BEDS,
    ) -> None:
        if experiment not in DEFAULT_RHO_BOUNDS:
            raise ValueError(f"Unsupported experiment {experiment!r}; expected 'A' or 'B'.")
        self.training_run_seed = int(training_run_seed)
        self.experiment = experiment
        self.bed_choices = tuple(int(b) for b in bed_choices)
        self.rho_min, self.rho_max = DEFAULT_RHO_BOUNDS[experiment]
        self._seed_sequence = np.random.SeedSequence(self.training_run_seed)
        self._rng = np.random.default_rng(self._seed_sequence)

    def next_episode_spec(self) -> dict[str, Any]:
        """Sample a fresh `(episode_seed, bed_capacity, rho)` tuple."""
        child_seq = self._seed_sequence.spawn(1)[0]
        episode_seed = int(child_seq.generate_state(1, dtype=np.uint32)[0])
        bed_capacity = int(self._rng.choice(self.bed_choices))
        rho = float(self._rng.uniform(self.rho_min, self.rho_max))
        return {
            "seed": episode_seed,
            "bed_capacity": bed_capacity,
            "rho": rho,
        }


def reset_with_optional_options(
    env: gym.Env,
    seed: int | None = None,
    options: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Call `env.reset(seed=..., options=...)`, falling back cleanly if `options` is unused."""
    if options is None:
        return env.reset(seed=seed)
    try:
        sig = inspect.signature(env.reset)
        if "options" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return env.reset(seed=seed, options=options)
    except (TypeError, ValueError):
        pass
    return env.reset(seed=seed)


def resolve_env_factory(
    env_factory: Callable[..., gym.Env] | None = None,
    *,
    reward_id: str = "R1",
    config_dir: str | Path = "configs",
) -> Callable[..., gym.Env]:
    """Return `env_factory` or lazily resolve Member 1's ICU environment factory."""
    if env_factory is not None:
        return env_factory

    try:
        env_mod = __import__("medialloc.environment", fromlist=["*"])
    except ImportError as exc:
        raise RuntimeError(
            "Member 1's `medialloc.environment` module is not available yet. "
            "Pass an explicit `env_factory` for mock/unit tests, or merge `main` first."
        ) from exc

    for attr in ("make_env", "create_env", "MediAllocEnv", "ICUEnv"):
        candidate = getattr(env_mod, attr, None)
        if callable(candidate):
            def _factory(**kwargs: Any) -> gym.Env:
                call_kwargs = {"reward_id": reward_id, "config_dir": str(config_dir), **kwargs}
                try:
                    sig = inspect.signature(candidate)
                    accepted = {
                        k: v
                        for k, v in call_kwargs.items()
                        if k in sig.parameters
                        or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in sig.parameters.values()
                        )
                    }
                    return candidate(**accepted)
                except (TypeError, ValueError):
                    return candidate()

            return _factory

    raise RuntimeError(
        "`medialloc.environment` was imported, but none of "
        "`make_env`, `create_env`, `MediAllocEnv`, or `ICUEnv` was found."
    )


def load_scenario_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load validation or test scenarios from a JSON manifest."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get("scenarios"), list):
        return [dict(item) for item in payload["scenarios"]]
    raise ValueError(
        f"Manifest `{path}` must be a JSON list or an object with a `scenarios` list."
    )


def resolve_eval_scenarios(
    scenarios: Iterable[dict[str, Any] | int] | None = None,
    manifest_path: str | Path | None = None,
    unseen_seeds: Iterable[int] | None = None,
) -> list[dict[str, Any] | int]:
    """Resolve evaluation scenarios from explicit scenarios, manifest JSON, or seeds."""
    if scenarios is not None:
        return list(scenarios)
    if manifest_path is not None:
        return load_scenario_manifest(manifest_path)
    if unseen_seeds is not None:
        return [int(s) for s in unseen_seeds]
    raise ValueError(
        "Provide `scenarios`, `manifest_path`, or `unseen_seeds` for evaluation."
    )


def write_eval_json(summary: dict[str, Any], output_json: str | Path | None) -> None:
    """Write an evaluation summary dict to disk when `output_json` is given."""
    if output_json is None:
        return
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


def append_csv_row(csv_path: str | Path, row: dict[str, Any]) -> None:
    """Append a single flat dictionary row to a CSV log, writing headers if new."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def run_episode(
    env: gym.Env,
    policy_fn: Callable[[np.ndarray, np.ndarray], int],
    *,
    seed: int | None = None,
    options: dict[str, Any] | None = None,
    on_step: Callable[[np.ndarray, int, float, np.ndarray, bool, np.ndarray, dict[str, Any]], None]
    | None = None,
) -> dict[str, Any]:
    """Execute one full episode with strict action-mask resolution and timing."""
    start = time.perf_counter()
    obs, info = reset_with_optional_options(env, seed=seed, options=options)
    obs = np.asarray(obs, dtype=np.float32)

    episode_return = 0.0
    steps = 0
    wait_steps = 0
    done = False
    final_info: dict[str, Any] = dict(info)

    while not done:
        mask = resolve_action_mask(env, info=final_info)
        action = int(policy_fn(obs, mask))
        if not mask[action]:
            raise ValueError(f"Policy selected invalid action {action} under mask {mask}.")

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        is_terminated = bool(terminated)
        done = bool(is_terminated or truncated)
        next_info_dict = dict(next_info)
        next_mask = resolve_action_mask(env, info=next_info_dict)

        if on_step is not None:
            # Pass `is_terminated` (not `truncated`) so value-based agents still bootstrap on horizon truncation.
            on_step(obs, action, float(reward), next_obs, is_terminated, next_mask, next_info_dict)

        episode_return += float(reward)
        steps += 1
        if action == 3:
            wait_steps += 1
        obs = next_obs
        final_info = next_info_dict

    wall_time_sec = time.perf_counter() - start
    summary: dict[str, Any] = {
        "seed": seed,
        "episode_return": episode_return,
        "steps": steps,
        "wait_steps": wait_steps,
        "wall_time_sec": wall_time_sec,
        "ms_per_step": (wall_time_sec * 1000.0 / steps) if steps > 0 else 0.0,
    }
    for key in (
        "war",
        "adverse_rate",
        "sla_critical",
        "sla_urgent",
        "sla_standard",
        "mean_wait",
        "p95_wait",
        "bed_utilization",
    ):
        if key in final_info:
            summary[key] = final_info[key]
    return summary


def evaluate_on_scenarios(
    policy_fn: Callable[[np.ndarray, np.ndarray], int],
    env_factory: Callable[..., gym.Env],
    scenarios: Iterable[dict[str, Any] | int],
    *,
    reward_id: str = "R1",
) -> dict[str, Any]:
    """Run deterministic evaluation across scenario dicts or integer seeds."""
    records: list[dict[str, Any]] = []
    for item in scenarios:
        if isinstance(item, (int, np.integer)):
            seed = int(item)
            options: dict[str, Any] | None = {"reward_id": reward_id}
            scenario_meta: dict[str, Any] = {"seed": seed}
        else:
            scenario_meta = dict(item)
            seed = int(scenario_meta["seed"]) if "seed" in scenario_meta else None
            options = {**scenario_meta, "reward_id": scenario_meta.get("reward_id", reward_id)}

        env = env_factory()
        try:
            ep_summary = run_episode(env, policy_fn, seed=seed, options=options)
        finally:
            env.close()

        records.append({**scenario_meta, **ep_summary})

    if not records:
        raise ValueError("Cannot evaluate on an empty scenario collection.")

    returns = [float(r["episode_return"]) for r in records]
    wars = [float(r["war"]) for r in records if "war" in r]
    latencies = [float(r["ms_per_step"]) for r in records]

    aggregate: dict[str, Any] = {
        "num_scenarios": len(records),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_ms_per_step": float(np.mean(latencies)),
        "episodes": records,
    }
    if wars:
        aggregate["mean_war"] = float(np.mean(wars))
        aggregate["std_war"] = float(np.std(wars))
    return aggregate


def selection_score(eval_summary: dict[str, Any]) -> tuple[float, float]:
    """Ranking key for validation checkpoint selection: lower WAR if available, else higher return."""
    mean_war = eval_summary.get("mean_war")
    mean_return = float(eval_summary["mean_return"])
    if mean_war is not None:
        return (-float(mean_war), mean_return)
    return (mean_return, mean_return)
