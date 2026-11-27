"""Staged Wave 1-3 RL training runner for MediAlloc (Specification v3.3.2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import gymnasium as gym
import yaml

from medialloc.agents.dqn import DQNConfig
from medialloc.agents.ppo import PPOConfig
from medialloc.training._common import ensure_freeze_gate
from medialloc.training.train_dqn import DQNTrainConfig, train_dqn
from medialloc.training.train_ppo import PPOTrainConfig, train_ppo

DEFAULT_SEEDS: tuple[int, ...] = (123, 456, 789)


def load_experiments_config(config_path: str | Path | None) -> dict[str, Any]:
    """Load `configs/experiments.yaml` if present, otherwise return empty defaults."""
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return dict(loaded)


def _train_single_run(
    algorithm: Literal["dqn", "ppo"],
    experiment: Literal["A", "B"],
    reward_id: Literal["R1", "R2", "R3"],
    seed: int,
    config: dict[str, Any],
    *,
    env_factory: Callable[..., gym.Env] | None = None,
    validation_scenarios: list[dict[str, Any] | int] | None = None,
    validation_manifest_path: str | Path = "data/scenario_manifests/validation_manifest.json",
    freeze_record_path: str | Path = "results/freeze_record.json",
    output_root: str | Path = "models",
    log_root: str | Path = "results/logs",
    allow_unfrozen: bool = False,
) -> dict[str, Any]:
    if algorithm == "dqn":
        dqn_section = dict(config.get("dqn", {}))
        num_episodes = int(dqn_section.pop("num_episodes", 1_500))
        eval_freq_episodes = int(dqn_section.pop("eval_freq_episodes", 100))
        output_dir = str(dqn_section.pop("output_dir", Path(output_root) / "dqn"))
        log_dir = str(dqn_section.pop("log_dir", Path(log_root) / "dqn"))
        dqn_cfg = DQNConfig.from_dict({**dqn_section, "seed": seed})
        return train_dqn(
            DQNTrainConfig(
                experiment=experiment,
                reward_id=reward_id,
                training_run_seed=seed,
                num_episodes=num_episodes,
                eval_freq_episodes=eval_freq_episodes,
                output_dir=output_dir,
                log_dir=log_dir,
                freeze_record_path=str(freeze_record_path),
                validation_manifest_path=str(validation_manifest_path),
                allow_unfrozen=allow_unfrozen,
            ),
            dqn_cfg=dqn_cfg,
            env_factory=env_factory,
            validation_scenarios=validation_scenarios,
        )

    if algorithm == "ppo":
        ppo_section = dict(config.get("ppo", {}))
        total_timesteps = int(ppo_section.pop("total_timesteps", 600_000))
        eval_freq_steps = int(ppo_section.pop("eval_freq_steps", 25_000))
        output_dir = str(ppo_section.pop("output_dir", Path(output_root) / "ppo"))
        log_dir = str(ppo_section.pop("log_dir", Path(log_root) / "ppo"))
        ppo_cfg = PPOConfig.from_dict({**ppo_section, "seed": seed})
        return train_ppo(
            PPOTrainConfig(
                experiment=experiment,
                reward_id=reward_id,
                training_run_seed=seed,
                total_timesteps=total_timesteps,
                eval_freq_steps=eval_freq_steps,
                output_dir=output_dir,
                log_dir=log_dir,
                freeze_record_path=str(freeze_record_path),
                validation_manifest_path=str(validation_manifest_path),
                allow_unfrozen=allow_unfrozen,
            ),
            ppo_cfg=ppo_cfg,
            env_factory=env_factory,
            validation_scenarios=validation_scenarios,
        )

    raise ValueError(f"Unsupported Member 4 algorithm {algorithm!r}; expected 'dqn' or 'ppo'.")


def run_wave(
    wave: Literal[1, 2, 3],
    *,
    config_path: str | Path | None = "configs/experiments.yaml",
    config_override: dict[str, Any] | None = None,
    algorithms: Iterable[Literal["dqn", "ppo"]] | None = None,
    selected_algorithm: Literal["dqn", "ppo"] = "ppo",
    seeds: Iterable[int] | None = None,
    env_factory: Callable[..., gym.Env] | None = None,
    validation_scenarios: list[dict[str, Any] | int] | None = None,
    validation_manifest_path: str | Path = "data/scenario_manifests/validation_manifest.json",
    freeze_record_path: str | Path = "results/freeze_record.json",
    output_root: str | Path = "models",
    log_root: str | Path = "results/logs",
    allow_unfrozen: bool = False,
) -> list[dict[str, Any]]:
    """Execute Wave 1 (Exp A/R1), Wave 2 (Exp A/R2+R3), or Wave 3 (Exp B/R1)."""
    ensure_freeze_gate(
        freeze_record_path=freeze_record_path,
        allow_unfrozen=allow_unfrozen,
    )

    cfg = {**load_experiments_config(config_path), **(config_override or {})}
    run_seeds = [int(s) for s in (seeds or cfg.get("seeds", DEFAULT_SEEDS))]
    results: list[dict[str, Any]] = []

    if wave == 1:
        wave_algos = list(algorithms or ("dqn", "ppo"))
        for algo in wave_algos:
            for seed in run_seeds:
                results.append(
                    _train_single_run(
                        algo,
                        "A",
                        "R1",
                        seed,
                        cfg,
                        env_factory=env_factory,
                        validation_scenarios=validation_scenarios,
                        validation_manifest_path=validation_manifest_path,
                        freeze_record_path=freeze_record_path,
                        output_root=output_root,
                        log_root=log_root,
                        allow_unfrozen=allow_unfrozen,
                    )
                )
        return results

    if wave == 2:
        for reward_id in ("R2", "R3"):
            for seed in run_seeds:
                results.append(
                    _train_single_run(
                        selected_algorithm,
                        "A",
                        reward_id,
                        seed,
                        cfg,
                        env_factory=env_factory,
                        validation_scenarios=validation_scenarios,
                        validation_manifest_path=validation_manifest_path,
                        freeze_record_path=freeze_record_path,
                        output_root=output_root,
                        log_root=log_root,
                        allow_unfrozen=allow_unfrozen,
                    )
                )
        return results

    if wave == 3:
        for seed in run_seeds:
            results.append(
                _train_single_run(
                    selected_algorithm,
                    "B",
                    "R1",
                    seed,
                    cfg,
                    env_factory=env_factory,
                    validation_scenarios=validation_scenarios,
                    validation_manifest_path=validation_manifest_path,
                    freeze_record_path=freeze_record_path,
                    output_root=output_root,
                    log_root=log_root,
                    allow_unfrozen=allow_unfrozen,
                )
            )
        return results

    raise ValueError(f"Invalid wave {wave}; expected 1, 2, or 3.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MediAlloc Wave 1-3 RL training.")
    parser.add_argument("--wave", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--algorithms", nargs="+", choices=["dqn", "ppo"])
    parser.add_argument("--selected-algorithm", choices=["dqn", "ppo"], default="ppo")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--val-manifest", default="data/scenario_manifests/validation_manifest.json")
    parser.add_argument("--freeze-record", default="results/freeze_record.json")
    parser.add_argument("--output-root", default="models")
    parser.add_argument("--log-root", default="results/logs")
    parser.add_argument("--allow-unfrozen", action="store_true")
    args = parser.parse_args()

    summary = run_wave(
        args.wave,
        config_path=args.config,
        algorithms=args.algorithms,
        selected_algorithm=args.selected_algorithm,
        seeds=args.seeds,
        validation_manifest_path=args.val_manifest,
        freeze_record_path=args.freeze_record,
        output_root=args.output_root,
        log_root=args.log_root,
        allow_unfrozen=args.allow_unfrozen,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
