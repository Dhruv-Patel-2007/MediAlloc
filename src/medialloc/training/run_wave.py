"""Staged Wave 1-3 RL training runner for MediAlloc (Specification v3.3.2)."""

from __future__ import annotations

import argparse
from dataclasses import fields
import importlib.util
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
    ResolvedTrainingPaths,
    ensure_freeze_gate,
    reset_with_optional_options,
    resolve_env_factory,
    resolve_training_paths,
)
from medialloc.training.train_dqn import DQNTrainConfig, train_dqn
from medialloc.training.train_ppo import PPOTrainConfig, train_ppo

AlgorithmName = Literal["q_learning", "dqn", "ppo"]
DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 7)


def load_experiments_config(config_path: str | Path | None) -> dict[str, Any]:
    """Load `configs/experiments.yaml` if present, otherwise return empty defaults."""
    if config_path is None:
        return {}
    path = resolve_training_paths(experiments_config_path=config_path).experiments_config_path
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
    ql_steps: int = 500,
    seed: int = 123,
    E_S_rounded_override: float | None = None,
) -> dict[str, Any]:
    """Benchmark raw environment, DQN, MaskablePPO, and (when present) Q-Learning throughput."""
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
    report: dict[str, Any] = {
        "env_steps_per_sec": round(env_sps, 2),
        "dqn_steps_per_sec": round(dqn_sps, 2),
        "ppo_steps_per_sec": round(ppo_sps, 2),
        "est_minutes_per_600k_dqn_steps": round(600_000.0 / dqn_sps / 60.0, 2),
        "est_minutes_per_600k_ppo_steps": round(600_000.0 / ppo_sps / 60.0, 2),
    }

    # 4. Optional Tabular Q-Learning benchmark when Member 3's module is present
    try:
        from medialloc.agents.q_learning import QLearningAgent, QLearningConfig
    except ImportError:
        QLearningAgent = None  # type: ignore[assignment]
        QLearningConfig = None  # type: ignore[assignment]

    if QLearningAgent is not None and QLearningConfig is not None and ql_steps > 0:
        ql_env = factory()
        try:
            ql = QLearningAgent(QLearningConfig.provisional_smoke_defaults(seed=seed))
            obs, info = reset_with_optional_options(
                ql_env, seed=seed, options={"reward_id": reward_id}
            )
            raw_b = getattr(getattr(ql_env, "unwrapped", ql_env), "B", 10)
            b_cap = int(raw_b) if raw_b is not None else 10
            t0 = time.perf_counter()
            for step_idx in range(ql_steps):
                mask = resolve_action_mask(ql_env, info=info)
                action = ql.select_action(obs, mask, bed_capacity=b_cap, deterministic=False)
                next_obs, reward, terminated, truncated, next_info = ql_env.step(action)
                next_mask = resolve_action_mask(ql_env, info=next_info)
                ql.update(
                    obs,
                    action,
                    float(reward),
                    next_obs,
                    bool(terminated),
                    next_mask,
                    bed_capacity=b_cap,
                )
                if terminated or truncated:
                    ql.decay_epsilon()
                    obs, info = reset_with_optional_options(
                        ql_env, seed=seed + step_idx + 1, options={"reward_id": reward_id}
                    )
                    raw_b = getattr(getattr(ql_env, "unwrapped", ql_env), "B", 10)
                    b_cap = int(raw_b) if raw_b is not None else 10
                else:
                    obs, info = next_obs, next_info
            ql_elapsed = max(1e-9, time.perf_counter() - t0)
            ql_sps = ql_steps / ql_elapsed
            report["q_learning_steps_per_sec"] = round(ql_sps, 2)
            report["est_minutes_per_600k_q_learning_steps"] = round(
                600_000.0 / ql_sps / 60.0, 2
            )
        finally:
            ql_env.close()

    return report


def _merge_experiments_config(
    base: dict[str, Any], override: dict[str, Any] | None
) -> dict[str, Any]:
    """Deep-merge algorithm sub-sections so partial overrides preserve sibling YAML fields."""
    merged = dict(base)
    if not override:
        return merged
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _validate_resolved_wave_config(
    cfg: dict[str, Any],
    *,
    wave: int,
    algorithms: Iterable[AlgorithmName],
    config_path: str | Path,
) -> None:
    """Reject unfilled `null` budget/hyperparameter stubs in an active YAML file when not smoke-testing."""
    wave_budget = cfg.get(f"episode_budget_wave{wave}")
    for algo in algorithms:
        section = dict(cfg.get(algo) or {})
        budget_override = (
            section.get("total_timesteps")
            if algo == "ppo"
            else section.get("num_episodes")
        )
        if wave_budget is None and budget_override is None:
            raise ValueError(
                f"Missing episode budget for `{algo}` in `{config_path}`: "
                f"`episode_budget_wave{wave}` is null and no explicit budget override was provided. "
                "Populate `configs/experiments.yaml` after throughput benchmarking or pass `smoke_test=True`."
            )
        null_keys = sorted(k for k, v in section.items() if v is None)
        if null_keys:
            raise ValueError(
                f"Unfilled null hyperparameters for `{algo}` in `{config_path}`: {null_keys}. "
                "Populate `configs/experiments.yaml` before full-scale Wave runs or pass `smoke_test=True`."
            )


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
    algorithm: AlgorithmName,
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
    experiments_config_path: str | Path = "configs/experiments.yaml",
    freeze_record_path: str | Path = "results/freeze_record.json",
    calibration_report_path: str | Path = "results/calibration_report.json",
    output_root: str | Path = "models",
    log_root: str | Path = "results/logs",
    tensorboard_log: str | None = None,
    E_S_rounded_override: float | None = None,
    allow_unfrozen: bool = False,
    smoke_test: bool = False,
    environment_config_path: str | Path | None = None,
    rewards_config_path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    wave_budget = config.get(f"episode_budget_wave{wave}")
    if algorithm == "q_learning":
        try:
            from medialloc.agents.q_learning import QLearningConfig
            from medialloc.training.train_q_learning import (
                QLearningTrainConfig,
                train_q_learning,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Member 3's Q-Learning modules (`medialloc.agents.q_learning` and "
                "`medialloc.training.train_q_learning`) are required for `algorithm='q_learning'`."
            ) from exc

        ql_section = _clean_yaml_algo_section(dict(config.get("q_learning", {})), {})
        ql_smoke = bool(ql_section.pop("smoke_test", smoke_test))
        raw_budget = ql_section.pop("num_episodes", wave_budget)
        num_episodes = int(raw_budget) if raw_budget is not None else None
        eval_freq_episodes = int(ql_section.pop("eval_freq_episodes", 100))
        output_dir = str(ql_section.pop("output_dir", Path(output_root) / "q_learning"))
        log_dir = str(ql_section.pop("log_dir", Path(log_root) / "q_learning"))

        known_ql_fields = {f.name for f in fields(QLearningConfig)}
        ql_cfg_kwargs = {k: v for k, v in ql_section.items() if k in known_ql_fields}
        required_ql = ("alpha", "epsilon_start", "epsilon_min", "epsilon_decay")
        if all(k in ql_cfg_kwargs for k in required_ql):
            ql_cfg: QLearningConfig | None = QLearningConfig.from_dict({**ql_cfg_kwargs, "seed": seed})
        elif ql_smoke:
            ql_cfg = QLearningConfig.provisional_smoke_defaults(
                seed=seed,
                fallback_visit_threshold=int(ql_cfg_kwargs.get("fallback_visit_threshold", 5)),
                queue_norm_const=float(ql_cfg_kwargs.get("queue_norm_const", 10.0)),
            )
        else:
            ql_cfg = QLearningConfig.from_dict({**ql_cfg_kwargs, "seed": seed})

        extra_ql_cfg: dict[str, Any] = {}
        if environment_config_path is not None:
            extra_ql_cfg["environment_config_path"] = str(environment_config_path)
        if rewards_config_path is not None:
            extra_ql_cfg["rewards_config_path"] = str(rewards_config_path)
        if config_dir is not None:
            extra_ql_cfg["config_dir"] = str(config_dir)

        return train_q_learning(
            QLearningTrainConfig(
                experiment=experiment,
                reward_id=reward_id,
                training_run_seed=seed,
                num_episodes=num_episodes,
                eval_freq_episodes=eval_freq_episodes,
                wave=wave,
                output_dir=output_dir,
                log_dir=log_dir,
                experiments_config_path=str(experiments_config_path),
                freeze_record_path=str(freeze_record_path),
                calibration_report_path=str(calibration_report_path),
                scenarios_config_path=str(scenarios_config_path),
                validation_manifest_path=str(validation_manifest_path),
                test_manifest_path=str(test_manifest_path),
                E_S_rounded_override=E_S_rounded_override,
                allow_unfrozen=allow_unfrozen,
                smoke_test=ql_smoke,
                **extra_ql_cfg,
            ),
            q_learning_cfg=ql_cfg,
            env_factory=env_factory,
            validation_scenarios=validation_scenarios,
        )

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
                experiments_config_path=str(experiments_config_path),
                environment_config_path=(
                    str(environment_config_path) if environment_config_path is not None else None
                ),
                rewards_config_path=(
                    str(rewards_config_path) if rewards_config_path is not None else None
                ),
                config_dir=str(config_dir) if config_dir is not None else None,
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
                experiments_config_path=str(experiments_config_path),
                environment_config_path=(
                    str(environment_config_path) if environment_config_path is not None else None
                ),
                rewards_config_path=(
                    str(rewards_config_path) if rewards_config_path is not None else None
                ),
                config_dir=str(config_dir) if config_dir is not None else None,
            ),
            ppo_cfg=ppo_cfg,
            env_factory=env_factory,
            validation_scenarios=validation_scenarios,
        )

    raise ValueError(
        f"Unsupported algorithm {algorithm!r}; expected 'q_learning', 'dqn', or 'ppo'."
    )


def _is_smoke_budget_config(
    cfg: dict[str, Any],
    wave: int,
    *,
    config_path: str | Path | None,
) -> bool:
    """Return True only for small in-memory/override smoke-test budgets."""
    if config_path is not None:
        return False
    wave_budget = cfg.get(f"episode_budget_wave{wave}")
    ql_eps = (cfg.get("q_learning") or {}).get("num_episodes", wave_budget)
    dqn_eps = (cfg.get("dqn") or {}).get("num_episodes", wave_budget)
    ppo_steps = (cfg.get("ppo") or {}).get("total_timesteps")
    ql_ok = ql_eps is None or (not isinstance(ql_eps, bool) and 1 <= int(ql_eps) <= 10)
    dqn_ok = dqn_eps is None or (not isinstance(dqn_eps, bool) and 1 <= int(dqn_eps) <= 20)
    ppo_ok = ppo_steps is None or (not isinstance(ppo_steps, bool) and 1 <= int(ppo_steps) <= 2000)
    return ql_ok and dqn_ok and ppo_ok


def _wave_algos_within_smoke_limits(
    cfg: dict[str, Any],
    wave: int,
    algorithms: Iterable[AlgorithmName],
) -> bool:
    """Return True strictly when every selected algorithm's budget stays within smoke caps."""
    wave_budget = cfg.get(f"episode_budget_wave{wave}")
    for algo in algorithms:
        section = dict(cfg.get(algo) or {})
        if algo == "q_learning":
            raw = section.get("num_episodes", wave_budget)
            if raw is not None and (
                isinstance(raw, bool)
                or not isinstance(raw, (int, np.integer))
                or not (1 <= int(raw) <= 10)
            ):
                return False
        elif algo == "dqn":
            raw = section.get("num_episodes", wave_budget)
            eps = raw if raw is not None else 1_500
            if (
                isinstance(eps, bool)
                or not isinstance(eps, (int, np.integer))
                or not (1 <= int(eps) <= 20)
            ):
                return False
        elif algo == "ppo":
            default_ppo = (
                int(wave_budget) * 400
                if wave_budget is not None and not isinstance(wave_budget, bool)
                else 600_000
            )
            raw = section.get("total_timesteps", default_ppo)
            if (
                isinstance(raw, bool)
                or not isinstance(raw, (int, np.integer))
                or not (1 <= int(raw) <= 2000)
            ):
                return False
    return True


def _enforce_wave_freeze_gate(
    resolved_paths: ResolvedTrainingPaths,
    *,
    allow_unfrozen: bool,
    effective_smoke_test: bool,
    config_dir: str | Path | None = None,
) -> None:
    """Verify the freeze gate against the exact resolved paths that wave training will load."""
    ensure_freeze_gate(
        freeze_record_path=resolved_paths.freeze_record_path,
        allow_unfrozen=allow_unfrozen,
        is_smoke_test=effective_smoke_test,
        calibration_report_path=resolved_paths.calibration_report_path,
        environment_config_path=resolved_paths.environment_config_path,
        rewards_config_path=resolved_paths.rewards_config_path,
        scenarios_config_path=resolved_paths.scenarios_config_path,
        experiments_config_path=resolved_paths.experiments_config_path,
        validation_manifest_path=resolved_paths.validation_manifest_path,
        test_manifest_path=resolved_paths.test_manifest_path,
        config_dir=config_dir,
    )


def run_wave(
    wave: Literal[1, 2, 3],
    *,
    config_path: str | Path | None = "configs/experiments.yaml",
    config_override: dict[str, Any] | None = None,
    algorithms: Iterable[AlgorithmName] | None = None,
    selected_algorithm: AlgorithmName = "ppo",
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
    smoke_test: bool = False,
    environment_config_path: str | Path | None = None,
    rewards_config_path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Execute Wave 1 (Exp A/R1), Wave 2 (Exp A/R2+R3), or Wave 3 (Exp B/R1)."""
    resolved_paths = resolve_training_paths(
        freeze_record_path=freeze_record_path,
        calibration_report_path=calibration_report_path,
        environment_config_path=environment_config_path,
        rewards_config_path=rewards_config_path,
        scenarios_config_path=scenarios_config_path,
        experiments_config_path=config_path,
        validation_manifest_path=validation_manifest_path,
        test_manifest_path=test_manifest_path,
        config_dir=config_dir,
    )
    loaded_exp_cfg = (
        load_experiments_config(resolved_paths.experiments_config_path)
        if config_path is not None
        else {}
    )
    cfg = _merge_experiments_config(loaded_exp_cfg, config_override)
    yaml_seeds = cfg.get(f"wave{wave}_training_run_seeds") or cfg.get("seeds") or DEFAULT_SEEDS
    run_seeds = [int(s) for s in (seeds or yaml_seeds)]
    exp_cfg_path = resolved_paths.experiments_config_path
    yaml_active = config_path is not None and exp_cfg_path.exists()
    env_override_arg = resolved_paths.environment_config_path if environment_config_path is not None else None
    rew_override_arg = resolved_paths.rewards_config_path if rewards_config_path is not None else None
    results: list[dict[str, Any]] = []

    if wave == 1:
        if algorithms is not None:
            wave_algos = list(algorithms)
        elif importlib.util.find_spec("medialloc.training.train_q_learning") is not None:
            wave_algos = ["q_learning", "dqn", "ppo"]
        else:
            wave_algos = ["dqn", "ppo"]
        if yaml_active and not smoke_test:
            _validate_resolved_wave_config(
                cfg,
                wave=wave,
                algorithms=wave_algos,
                config_path=exp_cfg_path,
            )
        effective_smoke_test = (
            smoke_test and _wave_algos_within_smoke_limits(cfg, wave, wave_algos)
        ) or _is_smoke_budget_config(cfg, wave, config_path=config_path)
        _enforce_wave_freeze_gate(
            resolved_paths,
            allow_unfrozen=allow_unfrozen,
            effective_smoke_test=effective_smoke_test,
            config_dir=config_dir,
        )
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
                        validation_manifest_path=resolved_paths.validation_manifest_path,
                        test_manifest_path=resolved_paths.test_manifest_path,
                        scenarios_config_path=resolved_paths.scenarios_config_path,
                        experiments_config_path=exp_cfg_path,
                        freeze_record_path=resolved_paths.freeze_record_path,
                        calibration_report_path=resolved_paths.calibration_report_path,
                        output_root=output_root,
                        log_root=log_root,
                        tensorboard_log=tensorboard_log,
                        E_S_rounded_override=E_S_rounded_override,
                        allow_unfrozen=allow_unfrozen,
                        smoke_test=smoke_test,
                        environment_config_path=env_override_arg,
                        rewards_config_path=rew_override_arg,
                        config_dir=config_dir,
                    )
                )
        return results

    if wave == 2:
        if yaml_active and not smoke_test:
            _validate_resolved_wave_config(
                cfg,
                wave=wave,
                algorithms=[selected_algorithm],
                config_path=exp_cfg_path,
            )
        effective_smoke_test = (
            smoke_test and _wave_algos_within_smoke_limits(cfg, wave, [selected_algorithm])
        ) or _is_smoke_budget_config(cfg, wave, config_path=config_path)
        _enforce_wave_freeze_gate(
            resolved_paths,
            allow_unfrozen=allow_unfrozen,
            effective_smoke_test=effective_smoke_test,
            config_dir=config_dir,
        )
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
                        validation_manifest_path=resolved_paths.validation_manifest_path,
                        test_manifest_path=resolved_paths.test_manifest_path,
                        scenarios_config_path=resolved_paths.scenarios_config_path,
                        experiments_config_path=exp_cfg_path,
                        freeze_record_path=resolved_paths.freeze_record_path,
                        calibration_report_path=resolved_paths.calibration_report_path,
                        output_root=output_root,
                        log_root=log_root,
                        tensorboard_log=tensorboard_log,
                        E_S_rounded_override=E_S_rounded_override,
                        allow_unfrozen=allow_unfrozen,
                        smoke_test=smoke_test,
                        environment_config_path=env_override_arg,
                        rewards_config_path=rew_override_arg,
                        config_dir=config_dir,
                    )
                )
        return results

    if wave == 3:
        if yaml_active and not smoke_test:
            _validate_resolved_wave_config(
                cfg,
                wave=wave,
                algorithms=[selected_algorithm],
                config_path=exp_cfg_path,
            )
        effective_smoke_test = (
            smoke_test and _wave_algos_within_smoke_limits(cfg, wave, [selected_algorithm])
        ) or _is_smoke_budget_config(cfg, wave, config_path=config_path)
        _enforce_wave_freeze_gate(
            resolved_paths,
            allow_unfrozen=allow_unfrozen,
            effective_smoke_test=effective_smoke_test,
            config_dir=config_dir,
        )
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
                    validation_manifest_path=resolved_paths.validation_manifest_path,
                    test_manifest_path=resolved_paths.test_manifest_path,
                    scenarios_config_path=resolved_paths.scenarios_config_path,
                    experiments_config_path=exp_cfg_path,
                    freeze_record_path=resolved_paths.freeze_record_path,
                    calibration_report_path=resolved_paths.calibration_report_path,
                    output_root=output_root,
                    log_root=log_root,
                    tensorboard_log=tensorboard_log,
                    E_S_rounded_override=E_S_rounded_override,
                    allow_unfrozen=allow_unfrozen,
                    smoke_test=smoke_test,
                    environment_config_path=env_override_arg,
                    rewards_config_path=rew_override_arg,
                    config_dir=config_dir,
                )
            )
        return results

    raise ValueError(f"Invalid wave {wave}; expected 1, 2, or 3.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MediAlloc Wave 1-3 RL training or throughput benchmark.")
    parser.add_argument("--wave", type=int, choices=[1, 2, 3])
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark env, DQN, PPO, and (when present) Q-Learning steps/sec.",
    )
    parser.add_argument("--benchmark-steps", type=int, default=1_000)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--algorithms", nargs="+", choices=["q_learning", "dqn", "ppo"])
    parser.add_argument("--selected-algorithm", choices=["q_learning", "dqn", "ppo"], default="ppo")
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
    parser.add_argument("--smoke-test", action="store_true", help="Enable smoke-test mode / provisional defaults.")
    args = parser.parse_args()

    if args.benchmark:
        bench = benchmark_throughput(
            env_steps=args.benchmark_steps,
            dqn_steps=min(args.benchmark_steps, 500),
            ppo_steps=min(args.benchmark_steps, 512),
            ql_steps=min(args.benchmark_steps, 500),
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
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
