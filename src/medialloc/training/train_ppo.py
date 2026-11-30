"""MaskablePPO training loop with randomized episodes and validation selection."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from medialloc.agents._mask_utils import resolve_action_mask
from medialloc.agents.ppo import MaskablePPOAgent, PPOConfig
from medialloc.training._common import (
    CALIBRATION_ESTIMATOR_SEED,
    EpisodeSeedStream,
    annotate_validation_selection,
    append_csv_row,
    build_training_seed_stream,
    call_env_factory,
    ensure_freeze_gate,
    evaluate_fixed_priority_on_scenarios,
    evaluate_on_scenarios,
    export_training_seed_inventory,
    extract_sla_fractions,
    load_manifest_id,
    load_scenario_manifest,
    reset_with_optional_options,
    resolve_env_factory,
    resolve_training_paths,
    resolve_validation_manifest_for_scenarios,
    selection_score,
)
from medialloc.training.checkpoint import (
    build_checkpoint_metadata,
    mark_checkpoint_complete,
    save_checkpoint,
)


class RandomizedTrainingEnv(gym.Wrapper):
    """Gymnasium wrapper injecting fresh `(seed, B, rho)` per episode and logging returns."""

    def __init__(
        self,
        env: gym.Env,
        seed_stream: EpisodeSeedStream,
        reward_id: str,
        log_csv: Path | None = None,
    ) -> None:
        super().__init__(env)
        self.seed_stream = seed_stream
        self.reward_id = reward_id
        self.log_csv = log_csv
        self.episodes_completed = 0
        self.drawn_seeds: list[int] = []
        self._current_spec: dict[str, Any] = {}
        self._last_info: dict[str, Any] = {}
        self._ep_return = 0.0
        self._ep_steps = 0
        self._ep_start = time.perf_counter()

    def action_masks(self) -> np.ndarray:
        """Delegate valid-action mask lookup to the underlying environment or cached info."""
        return resolve_action_mask(self.env, info=self._last_info)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.seed_stream = EpisodeSeedStream(
                training_run_seed=int(seed),
                experiment=self.seed_stream.experiment,
                bed_choices=self.seed_stream.bed_choices,
                seed_min=self.seed_stream.seed_min,
                seed_max=self.seed_stream.seed_max,
                excluded_seeds=self.seed_stream.excluded_seeds,
            )
        spec = self.seed_stream.next_episode_spec()
        self.drawn_seeds.append(int(spec["seed"]))
        self._current_spec = spec
        self._ep_return = 0.0
        self._ep_steps = 0
        self._ep_start = time.perf_counter()

        merged_options = {
            "bed_capacity": spec["bed_capacity"],
            "rho": spec["rho"],
            "reward_id": self.reward_id,
            **(options or {}),
        }
        obs, info = reset_with_optional_options(
            self.env, seed=spec["seed"], options=merged_options
        )
        self._last_info = dict(info)
        return obs, info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_info = dict(info)
        self._ep_return += float(reward)
        self._ep_steps += 1
        if terminated or truncated:
            self.episodes_completed += 1
            if self.log_csv is not None:
                append_csv_row(
                    self.log_csv,
                    {
                        "episode": self.episodes_completed,
                        "seed": self._current_spec.get("seed", ""),
                        "bed_capacity": self._current_spec.get("bed_capacity", ""),
                        "rho": round(float(self._current_spec.get("rho", 0.0)), 6),
                        "episode_return": self._ep_return,
                        "steps": self._ep_steps,
                        "wall_time_sec": round(time.perf_counter() - self._ep_start, 6),
                    },
                )
        return obs, float(reward), terminated, truncated, info


class _ValidationCheckpointCallback(BaseCallback):
    """Periodically evaluate MaskablePPO on validation scenarios and save best checkpoint."""

    def __init__(
        self,
        agent: MaskablePPOAgent,
        train_env: RandomizedTrainingEnv,
        env_factory: Callable[..., gym.Env],
        validation_scenarios: list[dict[str, Any] | int],
        train_cfg: PPOTrainConfig,
        best_model_path: Path,
        *,
        val_manifest_id: str,
        test_manifest_id: str,
        val_eval_manifest_path: Path | None = None,
        val_seed_role: str | None = None,
        baseline_sla: dict[str, float] | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self.agent = agent
        self.train_env = train_env
        self.env_factory = env_factory
        self.validation_scenarios = validation_scenarios
        self.train_cfg = train_cfg
        self.best_model_path = best_model_path
        self.val_manifest_id = val_manifest_id
        self.test_manifest_id = test_manifest_id
        self.val_eval_manifest_path = val_eval_manifest_path
        self.val_seed_role = val_seed_role
        self.baseline_sla = baseline_sla
        self.best_score: tuple[int, float, float] | None = None
        self.best_val_summary: dict[str, Any] | None = None
        self._last_eval_step = 0

    def _evaluate_and_maybe_save(self) -> None:
        self._last_eval_step = self.num_timesteps
        val_summary = evaluate_on_scenarios(
            policy_fn=lambda o, m: self.agent.select_action(o, m, deterministic=True),
            env_factory=self.env_factory,
            scenarios=self.validation_scenarios,
            reward_id=self.train_cfg.reward_id,
            manifest_path=self.val_eval_manifest_path,
            seed_role=self.val_seed_role,
        )
        score = selection_score(val_summary, baseline_sla=self.baseline_sla)
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.best_val_summary = annotate_validation_selection(
                val_summary, baseline_sla=self.baseline_sla
            )
            meta = build_checkpoint_metadata(
                algorithm="ppo",
                reward_id=self.train_cfg.reward_id,
                experiment=self.train_cfg.experiment,
                training_run_seed=self.train_cfg.training_run_seed,
                training_episodes_completed=self.train_env.episodes_completed,
                training_steps=int(self.num_timesteps),
                model_path=self.best_model_path,
                validation_manifest_id=self.val_manifest_id,
                test_manifest_id=self.test_manifest_id,
                config_snapshot=self.train_cfg.freeze_record_path,
                training_complete=False,
            )
            save_checkpoint(self.agent, self.best_model_path, meta)

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval_step) < self.train_cfg.eval_freq_steps:
            return True
        self._evaluate_and_maybe_save()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_eval_step:
            self._evaluate_and_maybe_save()


@dataclass
class PPOTrainConfig:
    """Run-level configuration for training MaskablePPO."""

    experiment: Literal["A", "B"] = "A"
    reward_id: Literal["R1", "R2", "R3"] = "R1"
    training_run_seed: int = 123
    total_timesteps: int = 600_000
    eval_freq_steps: int = 25_000
    output_dir: str = "models/ppo"
    log_dir: str = "results/logs/ppo"
    freeze_record_path: str = "results/freeze_record.json"
    calibration_report_path: str = "results/calibration_report.json"
    scenarios_config_path: str = "configs/scenarios.yaml"
    validation_manifest_path: str = "data/scenario_manifests/validation_manifest.json"
    test_manifest_path: str = "data/scenario_manifests/test_manifest.json"
    validation_manifest_id: str = "val_manifest_v1"
    test_manifest_id: str = "test_manifest_v1"
    tensorboard_log: str | None = None
    E_S_rounded_override: float | None = None
    allow_unfrozen: bool = False
    experiments_config_path: str = "configs/experiments.yaml"
    environment_config_path: str | None = None
    rewards_config_path: str | None = None
    config_dir: str | None = None


def train_ppo(
    train_cfg: PPOTrainConfig,
    ppo_cfg: PPOConfig | None = None,
    *,
    env_factory: Callable[..., gym.Env] | None = None,
    validation_scenarios: list[dict[str, Any] | int] | None = None,
) -> dict[str, Any]:
    """Train MaskablePPO across randomized episodes and export checkpoints + metadata."""
    resolved_paths = resolve_training_paths(
        freeze_record_path=train_cfg.freeze_record_path,
        calibration_report_path=train_cfg.calibration_report_path,
        environment_config_path=train_cfg.environment_config_path,
        rewards_config_path=train_cfg.rewards_config_path,
        scenarios_config_path=train_cfg.scenarios_config_path,
        experiments_config_path=train_cfg.experiments_config_path,
        validation_manifest_path=train_cfg.validation_manifest_path,
        test_manifest_path=train_cfg.test_manifest_path,
        config_dir=train_cfg.config_dir,
    )
    ensure_freeze_gate(
        freeze_record_path=resolved_paths.freeze_record_path,
        allow_unfrozen=train_cfg.allow_unfrozen,
        is_smoke_test=(train_cfg.total_timesteps <= 2000),
        calibration_report_path=resolved_paths.calibration_report_path,
        environment_config_path=resolved_paths.environment_config_path,
        rewards_config_path=resolved_paths.rewards_config_path,
        scenarios_config_path=resolved_paths.scenarios_config_path,
        experiments_config_path=resolved_paths.experiments_config_path,
        validation_manifest_path=resolved_paths.validation_manifest_path,
        test_manifest_path=resolved_paths.test_manifest_path,
        config_dir=train_cfg.config_dir,
    )

    cfg = ppo_cfg or PPOConfig(seed=train_cfg.training_run_seed)
    if cfg.seed is None:
        cfg.seed = train_cfg.training_run_seed
    if train_cfg.tensorboard_log is not None and cfg.tensorboard_log is None:
        cfg.tensorboard_log = train_cfg.tensorboard_log

    factory = resolve_env_factory(
        env_factory,
        reward_id=train_cfg.reward_id,
        E_S_rounded_override=train_cfg.E_S_rounded_override,
        config_dir=train_cfg.config_dir,
        environment_config_path=resolved_paths.environment_config_path,
        rewards_config_path=resolved_paths.rewards_config_path,
        scenarios_config_path=resolved_paths.scenarios_config_path,
    )
    seed_stream, seed_min, seed_max = build_training_seed_stream(
        training_run_seed=train_cfg.training_run_seed,
        experiment=train_cfg.experiment,
        scenarios_config_path=resolved_paths.scenarios_config_path,
        validation_manifest_path=resolved_paths.validation_manifest_path,
        test_manifest_path=resolved_paths.test_manifest_path,
        freeze_record_path=resolved_paths.freeze_record_path,
        calibration_report_path=resolved_paths.calibration_report_path,
    )
    run_stem = f"exp{train_cfg.experiment}_{train_cfg.reward_id}_seed{train_cfg.training_run_seed}"
    log_csv = Path(train_cfg.log_dir) / f"{run_stem}_episodes.csv"
    seed_inv_path = Path(train_cfg.log_dir) / f"{run_stem}_seed_inventory.json"
    if log_csv.exists():
        log_csv.unlink()
    out_dir = Path(train_cfg.output_dir)
    best_model_path = out_dir / f"{run_stem}_best.zip"
    final_model_path = out_dir / f"{run_stem}.zip"

    val_scenarios = validation_scenarios
    val_path = resolved_paths.validation_manifest_path
    if val_scenarios is None and val_path.exists():
        val_scenarios = load_scenario_manifest(val_path)
    val_eval_manifest_path = resolve_validation_manifest_for_scenarios(val_scenarios, val_path)
    val_seed_role = "validation" if val_eval_manifest_path is not None else None

    val_manifest_id = load_manifest_id(val_path, train_cfg.validation_manifest_id)
    test_manifest_id = load_manifest_id(resolved_paths.test_manifest_path, train_cfg.test_manifest_id)

    fp_val_summary: dict[str, Any] | None = None
    baseline_sla: dict[str, float] | None = None
    if val_scenarios:
        fp_val_summary = evaluate_fixed_priority_on_scenarios(
            env_factory=factory,
            scenarios=val_scenarios,
            reward_id=train_cfg.reward_id,
            manifest_path=val_eval_manifest_path,
            seed_role=val_seed_role,
        )
        baseline_sla = extract_sla_fractions(fp_val_summary)

    wrapped_env = RandomizedTrainingEnv(
        call_env_factory(factory, seed_role="training"),
        seed_stream=seed_stream,
        reward_id=train_cfg.reward_id,
        log_csv=log_csv,
    )
    agent = MaskablePPOAgent(env=wrapped_env, config=cfg)
    callback = (
        _ValidationCheckpointCallback(
            agent=agent,
            train_env=wrapped_env,
            env_factory=factory,
            validation_scenarios=val_scenarios,
            train_cfg=train_cfg,
            best_model_path=best_model_path,
            val_manifest_id=val_manifest_id,
            test_manifest_id=test_manifest_id,
            val_eval_manifest_path=val_eval_manifest_path,
            val_seed_role=val_seed_role,
            baseline_sla=baseline_sla,
        )
        if val_scenarios
        else None
    )

    try:
        agent.learn(
            total_timesteps=train_cfg.total_timesteps,
            callback=callback,
            tb_log_name=run_stem,
        )
    finally:
        wrapped_env.close()

    if callback is not None and callback.best_val_summary is not None and best_model_path.exists():
        mark_checkpoint_complete(best_model_path)

    saved_inv = export_training_seed_inventory(
        wrapped_env.drawn_seeds,
        seed_inv_path,
        metadata={
            "algorithm": "ppo",
            "experiment": train_cfg.experiment,
            "reward_id": train_cfg.reward_id,
            "training_run_seed": train_cfg.training_run_seed,
            "seed_min": seed_min,
            "seed_max": seed_max,
            "calibration_estimator_seed_excluded": CALIBRATION_ESTIMATOR_SEED,
        },
    )

    final_meta = build_checkpoint_metadata(
        algorithm="ppo",
        reward_id=train_cfg.reward_id,
        experiment=train_cfg.experiment,
        training_run_seed=train_cfg.training_run_seed,
        training_episodes_completed=wrapped_env.episodes_completed,
        training_steps=int(agent.model.num_timesteps),
        model_path=final_model_path,
        validation_manifest_id=val_manifest_id,
        test_manifest_id=test_manifest_id,
        config_snapshot=train_cfg.freeze_record_path,
        training_complete=True,
    )
    saved_model, saved_meta = save_checkpoint(agent, final_model_path, final_meta)

    return {
        "algorithm": "ppo",
        "run_stem": run_stem,
        "episodes_completed": wrapped_env.episodes_completed,
        "training_steps": int(agent.model.num_timesteps),
        "training_seeds_count": len(wrapped_env.drawn_seeds),
        "seed_inventory_path": str(saved_inv),
        "final_model_path": str(saved_model),
        "final_metadata_path": str(saved_meta),
        "best_model_path": (
            str(best_model_path)
            if callback is not None and callback.best_val_summary is not None
            else None
        ),
        "best_validation_summary": (
            callback.best_val_summary if callback is not None else None
        ),
        "best_checkpoint_feasible": (
            callback.best_val_summary.get("is_feasible")
            if callback is not None and callback.best_val_summary is not None
            else None
        ),
        "selection_status": (
            callback.best_val_summary.get("selection_status")
            if callback is not None and callback.best_val_summary is not None
            else "no_validation"
        ),
        "fixed_priority_validation": (
            {k: v for k, v in fp_val_summary.items() if k != "episodes"}
            if fp_val_summary is not None
            else None
        ),
        "log_csv": str(log_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a MaskablePPO agent for MediAlloc.")
    parser.add_argument("--experiment", choices=["A", "B"], default="A")
    parser.add_argument("--reward", choices=["R1", "R2", "R3"], default="R1")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--timesteps", type=int, default=600_000)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--output-dir", default="models/ppo")
    parser.add_argument("--log-dir", default="results/logs/ppo")
    parser.add_argument("--freeze-record", default="results/freeze_record.json")
    parser.add_argument("--calibration-report", default="results/calibration_report.json")
    parser.add_argument("--val-manifest", default="data/scenario_manifests/validation_manifest.json")
    parser.add_argument("--test-manifest", default="data/scenario_manifests/test_manifest.json")
    parser.add_argument("--scenarios-config", default="configs/scenarios.yaml")
    parser.add_argument("--tb-log", default=None, help="Optional TensorBoard log directory.")
    parser.add_argument("--e-s-rounded-override", type=float, default=None, help="Smoke-test only E[S_rounded] override.")
    parser.add_argument("--allow-unfrozen", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Allow running while configs/experiments.yaml contains null TODO stubs.")
    parser.add_argument("--experiments-config", default="configs/experiments.yaml")
    args = parser.parse_args()

    resolved_exp_cfg = resolve_training_paths(
        experiments_config_path=args.experiments_config,
    ).experiments_config_path
    if resolved_exp_cfg.exists() and not args.smoke_test:
        from medialloc.training.run_wave import (
            _validate_resolved_wave_config,
            load_experiments_config,
        )

        exp_cfg = load_experiments_config(resolved_exp_cfg)
        _validate_resolved_wave_config(
            exp_cfg,
            wave=1,
            algorithms=["ppo"],
            config_path=resolved_exp_cfg,
        )

    result = train_ppo(
        PPOTrainConfig(
            experiment=args.experiment,
            reward_id=args.reward,
            training_run_seed=args.seed,
            total_timesteps=args.timesteps,
            eval_freq_steps=args.eval_freq,
            output_dir=args.output_dir,
            log_dir=args.log_dir,
            freeze_record_path=args.freeze_record,
            calibration_report_path=args.calibration_report,
            scenarios_config_path=args.scenarios_config,
            validation_manifest_path=args.val_manifest,
            test_manifest_path=args.test_manifest,
            experiments_config_path=args.experiments_config,
            tensorboard_log=args.tb_log,
            E_S_rounded_override=args.e_s_rounded_override,
            allow_unfrozen=args.allow_unfrozen,
        )
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
