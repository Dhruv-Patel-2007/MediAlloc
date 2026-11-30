"""Masked Tabular Q-Learning training loop with randomized episodes and SLA-guarded selection."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import gymnasium as gym
import numpy as np
import yaml

from medialloc.agents.q_learning import QLearningAgent, QLearningConfig
from medialloc.evaluation.evaluate_q_learning import (
    evaluate_fixed_priority_baseline,
    evaluate_q_learning_scenarios,
)
from medialloc.training._common import (
    EpisodeSeedStream,
    append_csv_row,
    collect_calibration_seeds,
    collect_manifest_seeds,
    ensure_freeze_gate,
    export_training_seed_inventory,
    load_manifest_id,
    load_scenario_manifest,
    load_training_seed_bounds,
    resolve_env_factory,
    resolve_training_paths,
    resolve_validation_manifest_for_scenarios,
    run_episode,
)
from medialloc.training.checkpoint import (
    build_checkpoint_metadata,
    mark_checkpoint_complete,
    save_checkpoint,
)

MAX_SMOKE_TEST_EPISODES = 10


@dataclass
class QLearningTrainConfig:
    """Run-level configuration for training a masked tabular Q-Learning agent."""

    experiment: Literal["A", "B"] = "A"
    reward_id: Literal["R1", "R2", "R3"] = "R1"
    training_run_seed: int = 123
    num_episodes: int | None = None
    eval_freq_episodes: int = 100
    wave: int = 1
    output_dir: str = "models/q_learning"
    log_dir: str = "results/logs/q_learning"
    experiments_config_path: str = "configs/experiments.yaml"
    freeze_record_path: str = "results/freeze_record.json"
    calibration_report_path: str = "results/calibration_report.json"
    scenarios_config_path: str = "configs/scenarios.yaml"
    validation_manifest_path: str = "data/scenario_manifests/validation_manifest.json"
    test_manifest_path: str = "data/scenario_manifests/test_manifest.json"
    validation_manifest_id: str = "val_manifest_v1"
    test_manifest_id: str = "test_manifest_v1"
    E_S_rounded_override: float | None = None
    allow_unfrozen: bool = False
    smoke_test: bool = False
    environment_config_path: str | None = None
    rewards_config_path: str | None = None
    config_dir: str | None = None


def _parse_int_episode_budget(raw_budget: Any, *, label: str) -> int:
    """Parse an integer episode budget strictly, rejecting booleans and non-integers."""
    if isinstance(raw_budget, bool) or not isinstance(raw_budget, (int, np.integer)):
        raise ValueError(f"{label} must be an integer, got {raw_budget!r}.")
    return int(raw_budget)


def _is_valid_smoke_episode_budget(train_cfg: QLearningTrainConfig) -> bool:
    """Return True strictly when `smoke_test=True` has a valid bounded episode budget."""
    if not train_cfg.smoke_test:
        return False
    if train_cfg.num_episodes is None:
        return True
    raw = train_cfg.num_episodes
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        return False
    episodes = int(raw)
    return 1 <= episodes <= MAX_SMOKE_TEST_EPISODES


def _load_experiments_yaml(path: str | Path) -> dict[str, Any]:
    cfg_path = resolve_training_paths(experiments_config_path=path).experiments_config_path
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as handle:
        return dict(yaml.safe_load(handle) or {})


def _resolve_episode_budget_and_agent_cfg(
    train_cfg: QLearningTrainConfig,
    q_learning_cfg: QLearningConfig | None,
    *,
    experiments_config_path: str | Path | None = None,
) -> tuple[int, QLearningConfig]:
    resolved_exp_path = (
        experiments_config_path
        if experiments_config_path is not None
        else train_cfg.experiments_config_path
    )
    exp_yaml = _load_experiments_yaml(resolved_exp_path)
    yaml_ql = dict(exp_yaml.get("q_learning") or {})
    yaml_budget = exp_yaml.get(f"episode_budget_wave{train_cfg.wave}")

    if train_cfg.smoke_test:
        if train_cfg.num_episodes is None:
            episodes = 5
        else:
            episodes = _parse_int_episode_budget(
                train_cfg.num_episodes,
                label="Smoke test episode count",
            )
        if episodes <= 0 or episodes > MAX_SMOKE_TEST_EPISODES:
            raise ValueError(
                f"Smoke test episode count must be in [1, {MAX_SMOKE_TEST_EPISODES}], got {episodes}."
            )
        if q_learning_cfg is None:
            cfg = QLearningConfig.provisional_smoke_defaults(
                seed=train_cfg.training_run_seed,
                fallback_visit_threshold=int(yaml_ql.get("fallback_visit_threshold", 5)),
            )
        else:
            cfg = q_learning_cfg
            if cfg.seed is None:
                cfg.seed = train_cfg.training_run_seed
        cfg.require_training_hyperparameters()
        return episodes, cfg

    # Full-scale training: strictly require explicit budget & approved hyperparameters.
    resolved_budget = train_cfg.num_episodes if train_cfg.num_episodes is not None else yaml_budget
    if resolved_budget is None:
        raise ValueError(
            "Missing episode budget for full-scale Q-Learning training. "
            f"`episode_budget_wave{train_cfg.wave}` in `{resolved_exp_path}` is null "
            "and `num_episodes` was not provided. Use `--smoke-test` for bounded smoke tests."
        )
    episodes = _parse_int_episode_budget(resolved_budget, label="num_episodes")
    if episodes <= 0:
        raise ValueError(f"num_episodes must be positive, got {episodes}.")

    if q_learning_cfg is None:
        cfg = QLearningConfig(
            alpha=yaml_ql.get("alpha"),
            gamma=0.99,
            epsilon_start=yaml_ql.get("epsilon_start"),
            epsilon_min=yaml_ql.get("epsilon_min"),
            epsilon_decay=yaml_ql.get("epsilon_decay"),
            fallback_visit_threshold=int(yaml_ql.get("fallback_visit_threshold", 5)),
            seed=train_cfg.training_run_seed,
        )
    else:
        cfg = q_learning_cfg
        if cfg.seed is None:
            cfg.seed = train_cfg.training_run_seed
    cfg.require_training_hyperparameters()
    return episodes, cfg


def train_q_learning(
    train_cfg: QLearningTrainConfig,
    q_learning_cfg: QLearningConfig | None = None,
    *,
    env_factory: Callable[..., gym.Env] | None = None,
    validation_scenarios: list[dict[str, Any] | int] | None = None,
) -> dict[str, Any]:
    """Train masked tabular Q-Learning across fresh randomized episodes."""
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
        is_smoke_test=_is_valid_smoke_episode_budget(train_cfg),
        calibration_report_path=resolved_paths.calibration_report_path,
        environment_config_path=resolved_paths.environment_config_path,
        rewards_config_path=resolved_paths.rewards_config_path,
        scenarios_config_path=resolved_paths.scenarios_config_path,
        experiments_config_path=resolved_paths.experiments_config_path,
        validation_manifest_path=resolved_paths.validation_manifest_path,
        test_manifest_path=resolved_paths.test_manifest_path,
        config_dir=train_cfg.config_dir,
    )
    num_episodes, cfg = _resolve_episode_budget_and_agent_cfg(
        train_cfg,
        q_learning_cfg,
        experiments_config_path=resolved_paths.experiments_config_path,
    )

    agent = QLearningAgent(cfg)
    seed_min, seed_max = load_training_seed_bounds(resolved_paths.scenarios_config_path)
    excluded = (
        collect_manifest_seeds(
            resolved_paths.validation_manifest_path,
            resolved_paths.test_manifest_path,
        )
        | collect_calibration_seeds(
            resolved_paths.freeze_record_path,
            resolved_paths.calibration_report_path,
        )
        | {340_001}
    )
    seed_stream = EpisodeSeedStream(
        training_run_seed=train_cfg.training_run_seed,
        experiment=train_cfg.experiment,
        seed_min=seed_min,
        seed_max=seed_max,
        excluded_seeds=excluded,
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

    val_manifest_id = load_manifest_id(val_path, train_cfg.validation_manifest_id)
    test_manifest_id = load_manifest_id(resolved_paths.test_manifest_path, train_cfg.test_manifest_id)

    run_stem = f"exp{train_cfg.experiment}_{train_cfg.reward_id}_seed{train_cfg.training_run_seed}"
    log_dir = Path(train_cfg.log_dir)
    log_csv = log_dir / f"{run_stem}_episodes.csv"
    seed_inv_path = log_dir / f"{run_stem}_seed_inventory.json"
    val_history_path = log_dir / f"{run_stem}_val_history.json"
    if log_csv.exists():
        log_csv.unlink()

    out_dir = Path(train_cfg.output_dir)
    best_model_path = out_dir / f"{run_stem}_best.npz"
    final_model_path = out_dir / f"{run_stem}.npz"

    val_seed_role = "validation" if val_eval_manifest_path is not None else None
    fp_val_summary: dict[str, Any] | None = None
    fp_sla: dict[str, float] | None = None
    if val_scenarios:
        fp_val_summary = evaluate_fixed_priority_baseline(
            env_factory=factory,
            scenarios=val_scenarios,
            reward_id=train_cfg.reward_id,
            manifest_path=val_eval_manifest_path,
            seed_role=val_seed_role,
        )
        if fp_val_summary.get("cohort_metrics_available"):
            fp_sla = dict(fp_val_summary["pooled_sla_adherence_pct"])

    val_history: list[dict[str, Any]] = []
    best_feasible_key: tuple[float, float] | None = None
    best_val_summary: dict[str, Any] | None = None
    has_any_guardrail_eval = False

    train_env = factory()
    try:
        for ep_idx in range(1, num_episodes + 1):
            spec = seed_stream.next_episode_spec()
            ep_bed_capacity = int(spec["bed_capacity"])
            td_errors: list[float] = []

            def _on_step(
                obs: np.ndarray,
                action: int,
                reward: float,
                next_obs: np.ndarray,
                terminated: bool,
                next_mask: np.ndarray,
                _info: dict[str, Any],
                b_cap: int = ep_bed_capacity,
            ) -> None:
                metrics = agent.update(
                    obs,
                    action,
                    reward,
                    next_obs,
                    terminated,
                    next_mask,
                    bed_capacity=b_cap,
                )
                td_errors.append(metrics["abs_td_error"])

            ep_summary = run_episode(
                train_env,
                policy_fn=lambda o, m, b_cap=ep_bed_capacity: agent.select_action(
                    o, m, bed_capacity=b_cap, deterministic=False
                ),
                seed=spec["seed"],
                options={
                    "bed_capacity": ep_bed_capacity,
                    "rho": spec["rho"],
                    "reward_id": train_cfg.reward_id,
                },
                on_step=_on_step,
            )
            agent.decay_epsilon()

            append_csv_row(
                log_csv,
                {
                    "episode": ep_idx,
                    "seed": spec["seed"],
                    "bed_capacity": ep_bed_capacity,
                    "rho": round(spec["rho"], 6),
                    "episode_return": ep_summary["episode_return"],
                    "steps": ep_summary["steps"],
                    "wait_steps": ep_summary["wait_steps"],
                    "env_steps_total": agent.env_steps,
                    "unique_states_visited": int(np.count_nonzero(agent.state_visits)),
                    "epsilon": round(agent.epsilon, 6),
                    "mean_abs_td_error": float(np.mean(td_errors)) if td_errors else 0.0,
                    "wall_time_sec": round(ep_summary["wall_time_sec"], 6),
                },
            )

            if val_scenarios and (
                ep_idx % train_cfg.eval_freq_episodes == 0 or ep_idx == num_episodes
            ):
                agent.reset_inference_stats()
                val_summary = evaluate_q_learning_scenarios(
                    policy_selector=lambda o, m, b: agent.select_action(
                        o, m, bed_capacity=b, deterministic=True, use_fallback=True
                    ),
                    env_factory=factory,
                    scenarios=val_scenarios,
                    reward_id=train_cfg.reward_id,
                    manifest_path=val_eval_manifest_path,
                    seed_role=val_seed_role,
                )
                val_diag: dict[str, Any] = {
                    "episode": ep_idx,
                    "mean_return": val_summary["mean_return"],
                    "cohort_metrics_available": val_summary["cohort_metrics_available"],
                    **agent.inference_stats(),
                }

                if val_summary["cohort_metrics_available"] and fp_sla is not None:
                    has_any_guardrail_eval = True
                    from medialloc.metrics import check_sla_feasibility

                    cand_sla = dict(val_summary["pooled_sla_adherence_pct"])
                    is_feasible, per_class_pass = check_sla_feasibility(
                        cand_sla, fp_sla, margin=5.0
                    )
                    pooled_war = float(val_summary["pooled_war"])
                    val_diag.update(
                        {
                            "pooled_war": pooled_war,
                            "candidate_sla": cand_sla,
                            "fp_sla": fp_sla,
                            "is_feasible": is_feasible,
                            "per_class_pass": per_class_pass,
                        }
                    )
                    if is_feasible:
                        key = (-pooled_war, float(val_summary["mean_return"]))
                        if best_feasible_key is None or key > best_feasible_key:
                            best_feasible_key = key
                            best_val_summary = {
                                k: v for k, v in val_summary.items() if k != "episodes"
                            }
                            best_val_summary["is_feasible"] = True
                            best_val_summary["per_class_pass"] = per_class_pass
                            best_val_summary["selection_reason"] = (
                                "passed_sla_guardrail_min_pooled_war"
                            )
                            best_meta = build_checkpoint_metadata(
                                algorithm="q_learning",
                                reward_id=train_cfg.reward_id,
                                experiment=train_cfg.experiment,
                                training_run_seed=train_cfg.training_run_seed,
                                training_episodes_completed=ep_idx,
                                training_steps=agent.env_steps,
                                model_path=best_model_path,
                                validation_manifest_id=val_manifest_id,
                                test_manifest_id=test_manifest_id,
                                config_snapshot=train_cfg.freeze_record_path,
                                training_complete=(ep_idx == num_episodes),
                            )
                            save_checkpoint(agent, best_model_path, best_meta)
                else:
                    val_diag["guardrail_status"] = "unavailable_missing_patient_ledger"

                val_history.append(val_diag)
    finally:
        train_env.close()

    if best_val_summary is not None and best_model_path.exists():
        mark_checkpoint_complete(best_model_path)

    final_meta = build_checkpoint_metadata(
        algorithm="q_learning",
        reward_id=train_cfg.reward_id,
        experiment=train_cfg.experiment,
        training_run_seed=train_cfg.training_run_seed,
        training_episodes_completed=num_episodes,
        training_steps=agent.env_steps,
        model_path=final_model_path,
        validation_manifest_id=val_manifest_id,
        test_manifest_id=test_manifest_id,
        config_snapshot=train_cfg.freeze_record_path,
        training_complete=True,
    )
    saved_final_path, saved_final_meta_path = save_checkpoint(
        agent, final_model_path, final_meta
    )

    if best_val_summary is not None and best_model_path.exists():
        selection_status = "selected_feasible_best"
        selected_best_path: str | None = best_model_path.as_posix()
    elif has_any_guardrail_eval:
        selection_status = "no_feasible_checkpoint"
        selected_best_path = None
    else:
        selection_status = "no_guardrail_evaluation"
        selected_best_path = None

    log_dir.mkdir(parents=True, exist_ok=True)
    with val_history_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "selection_status": selection_status,
                "fixed_priority_validation": (
                    {k: v for k, v in fp_val_summary.items() if k != "episodes"}
                    if fp_val_summary is not None
                    else None
                ),
                "evaluations": val_history,
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    seed_inventory_path = export_training_seed_inventory(
        seed_stream.drawn_seeds,
        seed_inv_path,
        metadata={
            "algorithm": "q_learning",
            "experiment": train_cfg.experiment,
            "reward_id": train_cfg.reward_id,
            "training_run_seed": train_cfg.training_run_seed,
            "smoke_test": train_cfg.smoke_test,
        },
    )

    return {
        "algorithm": "q_learning",
        "experiment": train_cfg.experiment,
        "reward_id": train_cfg.reward_id,
        "training_run_seed": train_cfg.training_run_seed,
        "num_episodes": num_episodes,
        "smoke_test": train_cfg.smoke_test,
        "selection_status": selection_status,
        "best_checkpoint_path": selected_best_path,
        "final_checkpoint_path": saved_final_path.as_posix(),
        "final_metadata_path": saved_final_meta_path.as_posix(),
        "seed_inventory_path": seed_inventory_path.as_posix(),
        "val_history_path": val_history_path.as_posix(),
        "best_validation_summary": best_val_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MediAlloc masked tabular Q-Learning.")
    parser.add_argument("--experiment", choices=["A", "B"], default="A")
    parser.add_argument("--reward-id", choices=["R1", "R2", "R3"], default="R1")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--eval-freq", type=int, default=100)
    parser.add_argument("--wave", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--e-s-rounded-override", type=float, default=None)
    parser.add_argument("--allow-unfrozen", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    res = train_q_learning(
        QLearningTrainConfig(
            experiment=args.experiment,
            reward_id=args.reward_id,
            training_run_seed=args.seed,
            num_episodes=args.episodes,
            eval_freq_episodes=args.eval_freq,
            wave=args.wave,
            E_S_rounded_override=args.e_s_rounded_override,
            allow_unfrozen=args.allow_unfrozen,
            smoke_test=args.smoke_test,
        )
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
