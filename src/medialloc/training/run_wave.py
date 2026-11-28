"""Staged Wave 1-3 RL training runner for MediAlloc (Specification v3.3.2)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import gymnasium as gym
import numpy as np
import yaml

from medialloc.agents._mask_utils import resolve_action_mask
from medialloc.agents.dqn import DQNAgent, DQNConfig
from medialloc.agents.ppo import MaskablePPOAgent, PPOConfig
from medialloc.training._common import (
    ensure_freeze_gate,
    reset_with_optional_options,
    resolve_env_factory,
)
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


def benchmark_throughput(
    *,
    env_factory: Callable[..., gym.Env] | None = None,
    reward_id: str = "R1",
    env_steps: int = 1_000,
    dqn_steps: int = 500,
    ppo_steps: int = 512,
    seed: int = 123,
    E_S_rounded_override: float | None = None,
) -> dict[str, Any]:
    """Benchmark raw environment, DQN, and MaskablePPO throughput (steps/sec)."""
    factory = resolve_env_factory(
        env_factory,
        reward_id=reward_id,
        E_S_rounded_override=E_S_rounded_override,
    )
    rng = np.random.default_rng(seed)

    # 1. Raw environment steps/sec
    env = factory()
    try:
        _, info = reset_with_optional_options(env, seed=seed, options={"reward_id": reward_id})
        t0 = time.perf_counter()
        for step_idx in range(env_steps):
            mask = resolve_action_mask(env, info=info)
            action = int(rng.choice(np.flatnonzero(mask)))
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                _, info = reset_with_optional_options(
                    env, seed=seed + step_idx + 1, options={"reward_id": reward_id}
                )
        env_elapsed = max(1e-9, time.perf_counter() - t0)
    finally:
        env.close()

    # 2. Masked DQN steps/sec (collect + update)
    dqn_env = factory()
    try:
        dqn = DQNAgent(DQNConfig(min_buffer_size=32, batch_size=32, seed=seed))
        obs, info = reset_with_optional_options(dqn_env, seed=seed, options={"reward_id": reward_id})
        t0 = time.perf_counter()
        for step_idx in range(dqn_steps):
            mask = resolve_action_mask(dqn_env, info=info)
            action = dqn.select_action(obs, mask, deterministic=False)
            next_obs, reward, terminated, truncated, next_info = dqn_env.step(action)
            next_mask = resolve_action_mask(dqn_env, info=next_info)
            dqn.store_transition(obs, action, float(reward), next_obs, bool(terminated), next_mask)
            dqn.train_step()
            if terminated or truncated:
                obs, info = reset_with_optional_options(
                    dqn_env, seed=seed + step_idx + 1, options={"reward_id": reward_id}
                )
            else:
                obs, info = next_obs, next_info
        dqn_elapsed = max(1e-9, time.perf_counter() - t0)
    finally:
        dqn_env.close()

    # 3. MaskablePPO steps/sec (rollout + PPO update)
    ppo_env = factory()
    try:
        n_steps = min(64, max(8, ppo_steps // 4))
        ppo = MaskablePPOAgent(
            ppo_env,
            PPOConfig(n_steps=n_steps, batch_size=min(32, n_steps), n_epochs=4, seed=seed),
        )
        t0 = time.perf_counter()
        ppo.learn(total_timesteps=ppo_steps)
        ppo_elapsed = max(1e-9, time.perf_counter() - t0)
    finally:
        ppo_env.close()

    env_sps = env_steps / env_elapsed
    dqn_sps = dqn_steps / dqn_elapsed
    ppo_sps = ppo_steps / ppo_elapsed
    return {
        "env_steps_per_sec": round(env_sps, 2),
        "dqn_steps_per_sec": round(dqn_sps, 2),
        "ppo_steps_per_sec": round(ppo_sps, 2),
        "est_minutes_per_600k_dqn_steps": round(600_000.0 / dqn_sps / 60.0, 2),
        "est_minutes_per_600k_ppo_steps": round(600_000.0 / ppo_sps / 60.0, 2),
    }


def _clean_yaml_algo_section(
    raw: dict[str, Any],
    aliases: dict[str, str],
) -> dict[str, Any]:
    """Normalize Member 1's YAML keys and drop `null` TODO stubs."""
    cleaned: dict[str, Any] = {}
    for key, value in raw.items():
        if value is None:
            continue
        mapped_key = aliases.get(key, key)
        cleaned[mapped_key] = value
    return cleaned


def _train_single_run(
    algorithm: Literal["dqn", "ppo"],
    experiment: Literal["A", "B"],
    reward_id: Literal["R1", "R2", "R3"],
    seed: int,
    config: dict[str, Any],
    *,
    wave: int = 1,
    env_factory: Callable[..., gym.Env] | None = None,
    validation_scenarios: list[dict[str, Any] | int] | None = None,
    validation_manifest_path: str | Path = "data/scenario_manifests/validation_manifest.json",
    test_manifest_path: str | Path = "data/scenario_manifests/test_manifest.json",
    scenarios_config_path: str | Path = "configs/scenarios.yaml",
    freeze_record_path: str | Path = "results/freeze_record.json",
    calibration_report_path: str | Path = "results/calibration_report.json",
    output_root: str | Path = "models",
    log_root: str | Path = "results/logs",
    tensorboard_log: str | None = None,
    E_S_rounded_override: float | None = None,
    allow_unfrozen: bool = False,
) -> dict[str, Any]:
    wave_budget = config.get(f"episode_budget_wave{wave}")
    if algorithm == "dqn":
        dqn_section = _clean_yaml_algo_section(
            dict(config.get("dqn", {})),
            {
                "hidden_sizes": "hidden_dims",
                "replay_buffer_size": "buffer_capacity",
                "epsilon_start": "eps_start",
                "epsilon_min": "eps_end",
                "epsilon_decay_steps": "eps_decay_steps",
            },
        )
        default_episodes = int(wave_budget) if wave_budget is not None else 1_500
        num_episodes = int(dqn_section.pop("num_episodes", default_episodes))
        eval_freq_episodes = int(dqn_section.pop("eval_freq_episodes", 100))
        output_dir = str(dqn_section.pop("output_dir", Path(output_root) / "dqn"))
        log_dir = str(dqn_section.pop("log_dir", Path(log_root) / "dqn"))
        tb_dir = dqn_section.pop("tensorboard_log", tensorboard_log)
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
                calibration_report_path=str(calibration_report_path),
                scenarios_config_path=str(scenarios_config_path),
                validation_manifest_path=str(validation_manifest_path),
                test_manifest_path=str(test_manifest_path),
                tensorboard_log=tb_dir,
                E_S_rounded_override=E_S_rounded_override,
                allow_unfrozen=allow_unfrozen,
            ),
            dqn_cfg=dqn_cfg,
            env_factory=env_factory,
            validation_scenarios=validation_scenarios,
        )

    if algorithm == "ppo":
        ppo_section = _clean_yaml_algo_section(dict(config.get("ppo", {})), {})
        default_ppo_timesteps = int(wave_budget) * 400 if wave_budget is not None else 600_000
        total_timesteps = int(ppo_section.pop("total_timesteps", default_ppo_timesteps))
        eval_freq_steps = int(ppo_section.pop("eval_freq_steps", 25_000))
        output_dir = str(ppo_section.pop("output_dir", Path(output_root) / "ppo"))
        log_dir = str(ppo_section.pop("log_dir", Path(log_root) / "ppo"))
        tb_dir = ppo_section.pop("tensorboard_log", tensorboard_log)
        ppo_cfg = PPOConfig.from_dict({**ppo_section, "seed": seed, "tensorboard_log": tb_dir})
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
                calibration_report_path=str(calibration_report_path),
                scenarios_config_path=str(scenarios_config_path),
                validation_manifest_path=str(validation_manifest_path),
                test_manifest_path=str(test_manifest_path),
                tensorboard_log=tb_dir,
                E_S_rounded_override=E_S_rounded_override,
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
    test_manifest_path: str | Path = "data/scenario_manifests/test_manifest.json",
    scenarios_config_path: str | Path = "configs/scenarios.yaml",
    freeze_record_path: str | Path = "results/freeze_record.json",
    calibration_report_path: str | Path = "results/calibration_report.json",
    output_root: str | Path = "models",
    log_root: str | Path = "results/logs",
    tensorboard_log: str | None = None,
    E_S_rounded_override: float | None = None,
    allow_unfrozen: bool = False,
) -> list[dict[str, Any]]:
    """Execute Wave 1 (Exp A/R1), Wave 2 (Exp A/R2+R3), or Wave 3 (Exp B/R1)."""
    ensure_freeze_gate(
        freeze_record_path=freeze_record_path,
        allow_unfrozen=allow_unfrozen,
    )

    cfg = {**load_experiments_config(config_path), **(config_override or {})}
    yaml_seeds = cfg.get(f"wave{wave}_training_run_seeds") or cfg.get("seeds") or DEFAULT_SEEDS
    run_seeds = [int(s) for s in (seeds or yaml_seeds)]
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
                        wave=wave,
                        env_factory=env_factory,
                        validation_scenarios=validation_scenarios,
                        validation_manifest_path=validation_manifest_path,
                        test_manifest_path=test_manifest_path,
                        scenarios_config_path=scenarios_config_path,
                        freeze_record_path=freeze_record_path,
                        calibration_report_path=calibration_report_path,
                        output_root=output_root,
                        log_root=log_root,
                        tensorboard_log=tensorboard_log,
                        E_S_rounded_override=E_S_rounded_override,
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
                        wave=wave,
                        env_factory=env_factory,
                        validation_scenarios=validation_scenarios,
                        validation_manifest_path=validation_manifest_path,
                        test_manifest_path=test_manifest_path,
                        scenarios_config_path=scenarios_config_path,
                        freeze_record_path=freeze_record_path,
                        calibration_report_path=calibration_report_path,
                        output_root=output_root,
                        log_root=log_root,
                        tensorboard_log=tensorboard_log,
                        E_S_rounded_override=E_S_rounded_override,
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
                    wave=wave,
                    env_factory=env_factory,
                    validation_scenarios=validation_scenarios,
                    validation_manifest_path=validation_manifest_path,
                    test_manifest_path=test_manifest_path,
                    scenarios_config_path=scenarios_config_path,
                    freeze_record_path=freeze_record_path,
                    calibration_report_path=calibration_report_path,
                    output_root=output_root,
                    log_root=log_root,
                    tensorboard_log=tensorboard_log,
                    E_S_rounded_override=E_S_rounded_override,
                    allow_unfrozen=allow_unfrozen,
                )
            )
        return results

    raise ValueError(f"Invalid wave {wave}; expected 1, 2, or 3.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MediAlloc Wave 1-3 RL training or throughput benchmark.")
    parser.add_argument("--wave", type=int, choices=[1, 2, 3])
    parser.add_argument("--benchmark", action="store_true", help="Benchmark env, DQN, and PPO steps/sec.")
    parser.add_argument("--benchmark-steps", type=int, default=1_000)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--algorithms", nargs="+", choices=["dqn", "ppo"])
    parser.add_argument("--selected-algorithm", choices=["dqn", "ppo"], default="ppo")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--val-manifest", default="data/scenario_manifests/validation_manifest.json")
    parser.add_argument("--test-manifest", default="data/scenario_manifests/test_manifest.json")
    parser.add_argument("--scenarios-config", default="configs/scenarios.yaml")
    parser.add_argument("--freeze-record", default="results/freeze_record.json")
    parser.add_argument("--calibration-report", default="results/calibration_report.json")
    parser.add_argument("--output-root", default="models")
    parser.add_argument("--log-root", default="results/logs")
    parser.add_argument("--tb-log", default=None, help="Optional TensorBoard log directory.")
    parser.add_argument("--e-s-rounded-override", type=float, default=None, help="Smoke-test only E[S_rounded] override.")
    parser.add_argument("--allow-unfrozen", action="store_true")
    args = parser.parse_args()

    if args.benchmark:
        bench = benchmark_throughput(
            env_steps=args.benchmark_steps,
            dqn_steps=min(args.benchmark_steps, 500),
            ppo_steps=min(args.benchmark_steps, 512),
            E_S_rounded_override=args.e_s_rounded_override,
        )
        print(json.dumps(bench, indent=2))
        if args.wave is None:
            return

    if args.wave is None:
        parser.error("Either --wave {1,2,3} or --benchmark must be provided.")

    summary = run_wave(
        args.wave,
        config_path=args.config,
        algorithms=args.algorithms,
        selected_algorithm=args.selected_algorithm,
        seeds=args.seeds,
        validation_manifest_path=args.val_manifest,
        test_manifest_path=args.test_manifest,
        scenarios_config_path=args.scenarios_config,
        freeze_record_path=args.freeze_record,
        calibration_report_path=args.calibration_report,
        output_root=args.output_root,
        log_root=args.log_root,
        tensorboard_log=args.tb_log,
        E_S_rounded_override=args.e_s_rounded_override,
        allow_unfrozen=args.allow_unfrozen,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
