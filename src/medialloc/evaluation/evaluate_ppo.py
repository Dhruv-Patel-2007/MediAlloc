"""Deterministic evaluation & unseen-seed inference for MaskablePPO checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import gymnasium as gym
import numpy as np

from medialloc.agents.ppo import MaskablePPOAgent
from medialloc.training._common import (
    evaluate_on_scenarios,
    resolve_env_factory,
    resolve_eval_scenarios,
    write_eval_json,
)
from medialloc.training.checkpoint import load_checkpoint


def evaluate_ppo(
    checkpoint_path: str | Path,
    *,
    env_factory: Callable[..., gym.Env] | None = None,
    scenarios: Iterable[dict[str, Any] | int] | None = None,
    manifest_path: str | Path | None = None,
    unseen_seeds: Iterable[int] | None = None,
    device: str = "auto",
    require_training_complete: bool = False,
    verify_zero_invalid_prob: bool = True,
    E_S_rounded_override: float | None = None,
    seed_role: str | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Load a MaskablePPO checkpoint and evaluate deterministically without retraining."""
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
    if not isinstance(agent, MaskablePPOAgent):
        raise TypeError(f"Expected MaskablePPOAgent checkpoint, got {type(agent).__name__}.")

    scenario_list = resolve_eval_scenarios(scenarios, manifest_path, unseen_seeds)
    effective_seed_role = (
        seed_role
        if seed_role is not None
        else ("evaluation" if manifest_path is not None else None)
    )

    max_invalid_prob = 0.0

    def _select_and_check(obs: np.ndarray, mask: np.ndarray) -> int:
        nonlocal max_invalid_prob
        if verify_zero_invalid_prob and np.any(~mask):
            probs = agent.action_probabilities(obs, mask)
            invalid_mass = float(np.max(probs[~mask]))
            max_invalid_prob = max(max_invalid_prob, invalid_mass)
            if invalid_mass > 1e-7:
                raise RuntimeError(
                    f"MaskablePPO assigned non-zero probability {invalid_mass} to invalid actions."
                )
        return agent.select_action(obs, mask, deterministic=True)

    factory = resolve_env_factory(
        env_factory,
        reward_id=metadata.reward_id,
        E_S_rounded_override=E_S_rounded_override,
    )
    summary = evaluate_on_scenarios(
        policy_fn=_select_and_check,
        env_factory=factory,
        scenarios=scenario_list,
        reward_id=metadata.reward_id,
        manifest_path=manifest_path,
        seed_role=effective_seed_role,
    )
    summary["algorithm"] = "ppo"
    summary["reward_id"] = metadata.reward_id
    summary["experiment"] = metadata.experiment
    summary["training_run_seed"] = metadata.training_run_seed
    summary["model_path"] = metadata.model_path
    summary["max_invalid_action_prob"] = max_invalid_prob

    write_eval_json(summary, output_json)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained MediAlloc MaskablePPO checkpoint."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to PPO .zip or metadata.json.")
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

    result = evaluate_ppo(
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
