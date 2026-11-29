"""Deterministic evaluation & unseen-seed inference for trained DQN checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import gymnasium as gym

from medialloc.agents.dqn import DQNAgent
from medialloc.training._common import (
    evaluate_on_scenarios,
    resolve_env_factory,
    resolve_eval_scenarios,
    write_eval_json,
)
from medialloc.training.checkpoint import load_checkpoint


def evaluate_dqn(
    checkpoint_path: str | Path,
    *,
    env_factory: Callable[..., gym.Env] | None = None,
    scenarios: Iterable[dict[str, Any] | int] | None = None,
    manifest_path: str | Path | None = None,
    unseen_seeds: Iterable[int] | None = None,
    device: str = "auto",
    require_training_complete: bool = False,
    E_S_rounded_override: float | None = None,
    seed_role: str | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Load a DQN checkpoint and run zero-retraining deterministic evaluation."""
    if (
        env_factory is None
        and scenarios is None
        and manifest_path is None
        and unseen_seeds is not None
    ):
        raise ValueError(
            "Direct `unseen_seeds` evaluation without `manifest_path` is incompatible "
            "with live ICUEnvironment's seed_role contract (without a manifest, "
            "ICUEnvironment defaults to seed_role='training' and rejects evaluation/test "
            "seeds outside [0, 99999]). Provide `manifest_path` (e.g., "
            "'data/scenario_manifests/test_manifest.json') or explicit `scenarios`."
        )

    agent, metadata = load_checkpoint(
        checkpoint_path,
        device=device,
        require_training_complete=require_training_complete,
    )
    if not isinstance(agent, DQNAgent):
        raise TypeError(f"Expected DQNAgent checkpoint, got {type(agent).__name__}.")

    scenario_list = resolve_eval_scenarios(scenarios, manifest_path, unseen_seeds)
    effective_seed_role = (
        seed_role
        if seed_role is not None
        else ("evaluation" if manifest_path is not None else None)
    )

    factory = resolve_env_factory(
        env_factory,
        reward_id=metadata.reward_id,
        E_S_rounded_override=E_S_rounded_override,
    )
    summary = evaluate_on_scenarios(
        policy_fn=lambda obs, mask: agent.select_action(obs, mask, deterministic=True),
        env_factory=factory,
        scenarios=scenario_list,
        reward_id=metadata.reward_id,
        manifest_path=manifest_path,
        seed_role=effective_seed_role,
    )
    summary["algorithm"] = "dqn"
    summary["reward_id"] = metadata.reward_id
    summary["experiment"] = metadata.experiment
    summary["training_run_seed"] = metadata.training_run_seed
    summary["model_path"] = metadata.model_path

    write_eval_json(summary, output_json)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MediAlloc DQN checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to DQN .pt or metadata.json.")
    parser.add_argument("--manifest", help="Path to validation/test scenario manifest JSON.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Unseen integer seeds to test.")
    parser.add_argument("--device", default="auto", help="Torch device (auto, cpu, cuda).")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--e-s-rounded-override", type=float, default=None, help="Smoke-test only E[S_rounded] override.")
    parser.add_argument(
        "--seed-role",
        choices=["training", "evaluation", "validation", "test", "calibration"],
        default=None,
        help="Optional explicit ICUEnvironment seed_role.",
    )
    parser.add_argument("--out", help="Optional output JSON path.")
    args = parser.parse_args()

    result = evaluate_dqn(
        args.checkpoint,
        manifest_path=args.manifest,
        unseen_seeds=args.seeds,
        device=args.device,
        require_training_complete=args.require_complete,
        E_S_rounded_override=args.e_s_rounded_override,
        seed_role=args.seed_role,
        output_json=args.out,
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "episodes"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
