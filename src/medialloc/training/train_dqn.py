"""Masked DQN training loop with randomized episodes and validation selection."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import gymnasium as gym
import numpy as np

from medialloc.agents.dqn import DQNAgent, DQNConfig
from medialloc.training._common import (
    CALIBRATION_ESTIMATOR_SEED,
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
    resolve_env_factory,
    resolve_training_paths,
    resolve_validation_manifest_for_scenarios,
    run_episode,
    selection_score,
)
from medialloc.training.checkpoint import (
    build_checkpoint_metadata,
    mark_checkpoint_complete,
    save_checkpoint,
)


@dataclass
class DQNTrainConfig:
    """Run-level configuration for training a masked DQN agent."""

    experiment: Literal["A", "B"] = "A"
    reward_id: Literal["R1", "R2", "R3"] = "R1"
    training_run_seed: int = 123
    num_episodes: int = 1_500
    eval_freq_episodes: int = 100
    output_dir: str = "models/dqn"
    log_dir: str = "results/logs/dqn"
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


def train_dqn(
    train_cfg: DQNTrainConfig,
    dqn_cfg: DQNConfig | None = None,
    *,
    env_factory: Callable[..., gym.Env] | None = None,
    validation_scenarios: list[dict[str, Any] | int] | None = None,
) -> dict[str, Any]:
    """Train a masked DQN agent over randomized episodes and select best on validation."""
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
        is_smoke_test=(train_cfg.num_episodes <= 20),
        calibration_report_path=resolved_paths.calibration_report_path,
        environment_config_path=resolved_paths.environment_config_path,
        rewards_config_path=resolved_paths.rewards_config_path,
        scenarios_config_path=resolved_paths.scenarios_config_path,
        experiments_config_path=resolved_paths.experiments_config_path,
        validation_manifest_path=resolved_paths.validation_manifest_path,
        test_manifest_path=resolved_paths.test_manifest_path,
        config_dir=train_cfg.config_dir,
    )

    cfg = dqn_cfg or DQNConfig(seed=train_cfg.training_run_seed)
    if cfg.seed is None:
        cfg.seed = train_cfg.training_run_seed

    agent = DQNAgent(cfg)
    seed_stream, seed_min, seed_max = build_training_seed_stream(
        training_run_seed=train_cfg.training_run_seed,
        experiment=train_cfg.experiment,
        scenarios_config_path=resolved_paths.scenarios_config_path,
        validation_manifest_path=resolved_paths.validation_manifest_path,
        test_manifest_path=resolved_paths.test_manifest_path,
        freeze_record_path=resolved_paths.freeze_record_path,
        calibration_report_path=resolved_paths.calibration_report_path,
    )
    factory = resolve_env_factory(
        env_factory,
        reward_id=train_cfg.reward_id,
        E_S_rounded_override=train_cfg.E_S_rounded_override,
        config_dir=train_cfg.config_dir,
        environment_config_path=resolved_paths.environment_config_path,
        rewards_config_path=resolved_paths.rewards_config_path,
        scenarios_config_path=resolved_paths.scenarios_config_path,
    )

    val_scenarios = validation_scenarios
    val_path = resolved_paths.validation_manifest_path
    if val_scenarios is None and val_path.exists():
        val_scenarios = load_scenario_manifest(val_path)
    val_eval_manifest_path = resolve_validation_manifest_for_scenarios(val_scenarios, val_path)
    val_seed_role = "validation" if val_eval_manifest_path is not None else None

    val_manifest_id = load_manifest_id(val_path, train_cfg.validation_manifest_id)
    test_manifest_id = load_manifest_id(resolved_paths.test_manifest_path, train_cfg.test_manifest_id)

    run_stem = f"exp{train_cfg.experiment}_{train_cfg.reward_id}_seed{train_cfg.training_run_seed}"
    log_csv = Path(train_cfg.log_dir) / f"{run_stem}_episodes.csv"
    seed_inv_path = Path(train_cfg.log_dir) / f"{run_stem}_seed_inventory.json"
    if log_csv.exists():
        log_csv.unlink()
    out_dir = Path(train_cfg.output_dir)
    best_model_path = out_dir / f"{run_stem}_best.pt"
    final_model_path = out_dir / f"{run_stem}.pt"

    best_score: tuple[int, float, float] | None = None
    best_val_summary: dict[str, Any] | None = None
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
    tb_writer: Any = None
    if train_cfg.tensorboard_log:
        from torch.utils.tensorboard import SummaryWriter

        tb_dir = Path(train_cfg.tensorboard_log) / run_stem
        tb_dir.mkdir(parents=True, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=str(tb_dir))

    def _on_step(
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        next_mask: np.ndarray,
        _info: dict[str, Any],
    ) -> None:
        agent.store_transition(obs, action, reward, next_obs, terminated, next_mask)
        step_metrics = agent.train_step()
        if step_metrics is not None:
            step_losses.append(step_metrics["loss"])

    train_env = call_env_factory(factory, seed_role="training")
    try:
        for ep_idx in range(1, train_cfg.num_episodes + 1):
            spec = seed_stream.next_episode_spec()
            step_losses: list[float] = []
            ep_summary = run_episode(
                train_env,
                policy_fn=lambda o, m: agent.select_action(o, m, deterministic=False),
                seed=spec["seed"],
                options={
                    "bed_capacity": spec["bed_capacity"],
                    "rho": spec["rho"],
                    "reward_id": train_cfg.reward_id,
                },
                on_step=_on_step,
            )

            mean_loss = float(np.mean(step_losses)) if step_losses else None
            append_csv_row(
                log_csv,
                {
                    "episode": ep_idx,
                    "seed": spec["seed"],
                    "bed_capacity": spec["bed_capacity"],
                    "rho": round(spec["rho"], 6),
                    "episode_return": ep_summary["episode_return"],
                    "steps": ep_summary["steps"],
                    "wait_steps": ep_summary["wait_steps"],
                    "env_steps_total": agent.env_steps,
                    "train_steps_total": agent.train_steps,
                    "epsilon": round(agent.epsilon, 6),
                    "mean_loss": mean_loss if mean_loss is not None else "",
                    "wall_time_sec": round(ep_summary["wall_time_sec"], 6),
                },
            )
            if tb_writer is not None:
                tb_writer.add_scalar("rollout/episode_return", ep_summary["episode_return"], ep_idx)
                tb_writer.add_scalar("rollout/episode_length", ep_summary["steps"], ep_idx)
                tb_writer.add_scalar("train/epsilon", agent.epsilon, ep_idx)
                if mean_loss is not None:
                    tb_writer.add_scalar("train/mean_loss", mean_loss, ep_idx)

            if val_scenarios and (
                ep_idx % train_cfg.eval_freq_episodes == 0
                or ep_idx == train_cfg.num_episodes
            ):
                val_summary = evaluate_on_scenarios(
                    policy_fn=lambda o, m: agent.select_action(o, m, deterministic=True),
                    env_factory=factory,
                    scenarios=val_scenarios,
                    reward_id=train_cfg.reward_id,
                    manifest_path=val_eval_manifest_path,
                    seed_role=val_seed_role,
                )
                if tb_writer is not None:
                    tb_writer.add_scalar("eval/val_mean_return", val_summary["mean_return"], ep_idx)
                    if "mean_war" in val_summary:
                        tb_writer.add_scalar("eval/val_mean_war", val_summary["mean_war"], ep_idx)
                score = selection_score(val_summary, baseline_sla=baseline_sla)
                if best_score is None or score > best_score:
                    best_score = score
                    best_val_summary = annotate_validation_selection(
                        val_summary, baseline_sla=baseline_sla
                    )
                    best_meta = build_checkpoint_metadata(
                        algorithm="dqn",
                        reward_id=train_cfg.reward_id,
                        experiment=train_cfg.experiment,
                        training_run_seed=train_cfg.training_run_seed,
                        training_episodes_completed=ep_idx,
                        training_steps=agent.env_steps,
                        model_path=best_model_path,
                        validation_manifest_id=val_manifest_id,
                        test_manifest_id=test_manifest_id,
                        config_snapshot=train_cfg.freeze_record_path,
                        training_complete=(ep_idx == train_cfg.num_episodes),
                    )
                    save_checkpoint(agent, best_model_path, best_meta)
    finally:
        train_env.close()
        if tb_writer is not None:
            tb_writer.close()

    if best_val_summary is not None and best_model_path.exists():
        mark_checkpoint_complete(best_model_path)

    saved_inv = export_training_seed_inventory(
        seed_stream.drawn_seeds,
        seed_inv_path,
        metadata={
            "algorithm": "dqn",
            "experiment": train_cfg.experiment,
            "reward_id": train_cfg.reward_id,
            "training_run_seed": train_cfg.training_run_seed,
            "seed_min": seed_min,
            "seed_max": seed_max,
            "calibration_estimator_seed_excluded": CALIBRATION_ESTIMATOR_SEED,
        },
    )

    final_meta = build_checkpoint_metadata(
        algorithm="dqn",
        reward_id=train_cfg.reward_id,
        experiment=train_cfg.experiment,
        training_run_seed=train_cfg.training_run_seed,
        training_episodes_completed=train_cfg.num_episodes,
        training_steps=agent.env_steps,
        model_path=final_model_path,
        validation_manifest_id=val_manifest_id,
        test_manifest_id=test_manifest_id,
        config_snapshot=train_cfg.freeze_record_path,
        training_complete=True,
    )
    saved_model, saved_meta = save_checkpoint(agent, final_model_path, final_meta)

    return {
        "algorithm": "dqn",
        "run_stem": run_stem,
        "episodes_completed": train_cfg.num_episodes,
        "training_steps": agent.env_steps,
        "training_seeds_count": len(seed_stream.drawn_seeds),
        "seed_inventory_path": str(saved_inv),
        "final_model_path": str(saved_model),
        "final_metadata_path": str(saved_meta),
        "best_model_path": str(best_model_path) if best_val_summary else None,
        "best_validation_summary": best_val_summary,
        "best_checkpoint_feasible": (
            best_val_summary.get("is_feasible") if best_val_summary else None
        ),
        "selection_status": (
            best_val_summary.get("selection_status") if best_val_summary else "no_validation"
        ),
        "fixed_priority_validation": (
            {k: v for k, v in fp_val_summary.items() if k != "episodes"}
            if fp_val_summary is not None
            else None
        ),
        "log_csv": str(log_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a masked DQN agent for MediAlloc.")
    parser.add_argument("--experiment", choices=["A", "B"], default="A")
    parser.add_argument("--reward", choices=["R1", "R2", "R3"], default="R1")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--episodes", type=int, default=1_500)
    parser.add_argument("--eval-freq", type=int, default=100)
    parser.add_argument("--output-dir", default="models/dqn")
    parser.add_argument("--log-dir", default="results/logs/dqn")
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
            algorithms=["dqn"],
            config_path=resolved_exp_cfg,
        )

    result = train_dqn(
        DQNTrainConfig(
            experiment=args.experiment,
            reward_id=args.reward,
            training_run_seed=args.seed,
            num_episodes=args.episodes,
            eval_freq_episodes=args.eval_freq,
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
