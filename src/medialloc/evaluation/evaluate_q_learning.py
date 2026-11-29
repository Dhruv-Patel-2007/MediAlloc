"""Inference-only evaluation & unseen-seed testing for trained Q-Learning checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import gymnasium as gym
import numpy as np

from medialloc.agents.q_learning import QLearningAgent
from medialloc.baselines.fixed_priority import fixed_priority_select_action
from medialloc.training._common import (
    call_env_factory,
    resolve_env_factory,
    resolve_eval_scenarios,
    run_episode,
    write_eval_json,
)
from medialloc.training.checkpoint import load_metadata

try:
    import medialloc.metrics as _medialloc_metrics
except ModuleNotFoundError as exc:
    if exc.name not in ("medialloc.metrics", "medialloc"):
        raise
    compute_pooled_bed_utilization = None  # type: ignore[assignment]
    compute_pooled_cohort_metrics = None  # type: ignore[assignment]
else:
    compute_pooled_bed_utilization = _medialloc_metrics.compute_pooled_bed_utilization
    compute_pooled_cohort_metrics = _medialloc_metrics.compute_pooled_cohort_metrics


def _coerce_strict_int(value: Any, *, field_name: str) -> int:
    """Convert Python or NumPy integers to `int`, rejecting bools and non-integer numerics."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be an integer, got boolean {value!r}.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise ValueError(
        f"{field_name} must be an integer (int or numpy.integer), got {type(value).__name__} ({value!r})."
    )


def _extract_episode_patients(env: gym.Env) -> list[Any] | None:
    """Return episode patient ledger if exposed by the environment (Request M3-2)."""
    target = getattr(env, "unwrapped", env)
    for attr in ("get_episode_patients", "all_patients", "episode_patients"):
        val = getattr(target, attr, None)
        if callable(val):
            patients = val()
            if patients is not None:
                return list(patients)
        elif isinstance(val, (list, tuple)):
            return list(val)
    return None


def _extract_hourly_occupancies(env: gym.Env) -> list[int] | None:
    """Return 336-hour occupancy history if exposed by the environment (M1 0a5b891)."""
    target = getattr(env, "unwrapped", env)
    val = getattr(target, "hourly_occupancies", None)
    if callable(val):
        occ = val()
        return list(occ) if occ is not None else None
    if isinstance(val, (list, tuple)):
        return list(val)
    return None


def evaluate_q_learning_scenarios(
    policy_selector: Callable[[np.ndarray, np.ndarray, int], int],
    env_factory: Callable[..., gym.Env],
    scenarios: Iterable[dict[str, Any] | int],
    *,
    reward_id: str = "R1",
    manifest_path: str | Path | None = None,
    seed_role: str | None = None,
) -> dict[str, Any]:
    """Evaluate a capacity-aware policy across scenarios with a single reset per episode.

    Uses a closure referencing `env.unwrapped.B` so `run_episode()` performs the single
    authoritative reset before invoking `policy_selector(obs, mask, bed_capacity)`.
    """
    records: list[dict[str, Any]] = []
    episode_patients_list: list[list[Any]] = []
    scenario_occupancies: list[tuple[list[int] | None, int | None]] = []
    all_have_patient_ledger = True

    for item in scenarios:
        if isinstance(item, (int, np.integer)):
            seed: int | None = int(item)
            bed_capacity = None
            rho = None
            ep_reward_id = reward_id
            options: dict[str, Any] | None = {"reward_id": reward_id}
            scenario_meta: dict[str, Any] = {"seed": seed}
        else:
            scenario_meta = dict(item)
            raw_seed = scenario_meta.get("seed", scenario_meta.get("scenario_seed"))
            seed = int(raw_seed) if raw_seed is not None else None
            raw_b = scenario_meta.get("B", scenario_meta.get("bed_capacity"))
            bed_capacity = int(raw_b) if raw_b is not None else None
            raw_rho = scenario_meta.get("rho", scenario_meta.get("workload_rho"))
            rho = float(raw_rho) if raw_rho is not None else None
            ep_reward_id = str(scenario_meta.get("reward_id", reward_id))
            options = (
                {"reward_id": ep_reward_id}
                if manifest_path is not None
                else {**scenario_meta, "reward_id": ep_reward_id}
            )

        if manifest_path is not None:
            env = call_env_factory(
                env_factory,
                reward_id=ep_reward_id,
                manifest_path=manifest_path,
                seed_role=seed_role,
            )
        else:
            env = call_env_factory(
                env_factory,
                B=bed_capacity,
                rho=rho,
                reward_id=ep_reward_id,
                seed_role=seed_role,
            )

        try:
            def _policy_fn(obs: np.ndarray, mask: np.ndarray, e: gym.Env = env) -> int:
                b_val = getattr(e.unwrapped, "B", bed_capacity)
                if b_val is None:
                    raise RuntimeError("Environment does not expose `unwrapped.B` bed capacity.")
                return policy_selector(obs, mask, int(b_val))

            ep_summary = run_episode(env, _policy_fn, seed=seed, options=options)
            ep_patients = _extract_episode_patients(env)
            if ep_patients is None:
                all_have_patient_ledger = False
            else:
                episode_patients_list.append(ep_patients)
            ep_b = getattr(env.unwrapped, "B", bed_capacity)
            ep_b_int = (
                _coerce_strict_int(ep_b, field_name="bed_capacity")
                if ep_b is not None
                else None
            )
            scenario_occupancies.append((_extract_hourly_occupancies(env), ep_b_int))
        finally:
            env.close()

        records.append({**scenario_meta, **ep_summary})

    if not records:
        raise ValueError("Cannot evaluate on an empty scenario collection.")

    returns = [float(r["episode_return"]) for r in records]
    latencies = [float(r["ms_per_step"]) for r in records]
    aggregate: dict[str, Any] = {
        "num_scenarios": len(records),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_ms_per_step": float(np.mean(latencies)),
        "cohort_metrics_available": False,
        "episodes": records,
    }

    if compute_pooled_bed_utilization is not None:
        normalized_occ = [
            (
                [
                    _coerce_strict_int(x, field_name=f"scenario[{idx}].hourly_occupancies[{h_idx}]")
                    for h_idx, x in enumerate(occ)
                ]
                if occ is not None
                else None,
                _coerce_strict_int(cap, field_name=f"scenario[{idx}].bed_capacity")
                if cap is not None
                else None,
            )
            for idx, (occ, cap) in enumerate(scenario_occupancies)
        ]
        util_result = compute_pooled_bed_utilization(normalized_occ, measured_hours=336)
        aggregate["bed_utilization_available"] = util_result["available"]
        aggregate["pooled_bed_utilization_pct"] = util_result["pooled_bed_utilization_pct"]
        if util_result["available"]:
            aggregate["total_occupied_bed_hours"] = util_result["total_occupied_bed_hours"]
            aggregate["total_available_bed_hours"] = util_result["total_available_bed_hours"]
        else:
            aggregate["bed_utilization_unavailable_reason"] = util_result["reason"]
    else:
        aggregate["bed_utilization_available"] = False
        aggregate["pooled_bed_utilization_pct"] = None
        aggregate["bed_utilization_unavailable_reason"] = "medialloc_metrics_unavailable"

    if (
        all_have_patient_ledger
        and episode_patients_list
        and compute_pooled_cohort_metrics is not None
    ):
        pooled = compute_pooled_cohort_metrics(episode_patients_list)
        aggregate["cohort_metrics_available"] = True
        aggregate["mean_war"] = pooled["pooled_war"]
        aggregate["pooled_war"] = pooled["pooled_war"]
        aggregate["pooled_sla_adherence_pct"] = pooled["pooled_sla_adherence_pct"]
        aggregate["pooled_adverse_rates_pct"] = pooled["pooled_adverse_rates_pct"]
        aggregate["pooled_wait_times_hours"] = pooled["pooled_wait_times_hours"]
        aggregate["cohort_counts"] = pooled["cohort_counts"]
        aggregate["n_measured_arrivals"] = pooled["n_measured_arrivals"]

    return aggregate


def evaluate_fixed_priority_baseline(
    env_factory: Callable[..., gym.Env],
    scenarios: Iterable[dict[str, Any] | int],
    *,
    reward_id: str = "R1",
    manifest_path: str | Path | None = None,
    seed_role: str | None = None,
) -> dict[str, Any]:
    """Evaluate Member 2's Fixed Priority baseline on identical scenarios for SLA guardrails."""
    return evaluate_q_learning_scenarios(
        policy_selector=lambda _obs, mask, _b: fixed_priority_select_action(mask),
        env_factory=env_factory,
        scenarios=scenarios,
        reward_id=reward_id,
        manifest_path=manifest_path,
        seed_role=seed_role,
    )


def evaluate_q_learning(
    checkpoint_path: str | Path,
    *,
    env_factory: Callable[..., gym.Env] | None = None,
    scenarios: Iterable[dict[str, Any] | int] | None = None,
    manifest_path: str | Path | None = None,
    unseen_seeds: Iterable[int] | None = None,
    use_fallback: bool = True,
    require_training_complete: bool = False,
    E_S_rounded_override: float | None = None,
    seed_role: str | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Load a Q-Learning checkpoint and run zero-retraining deterministic evaluation.

    Official unseen-seed evaluation must use `manifest_path` (for example,
    `data/scenario_manifests/test_manifest.json` or `validation_manifest.json`)
    so `ICUEnvironment` operates in manifest evaluation/test mode. Calling with
    bare `unseen_seeds` and no `manifest_path` is rejected early to prevent
    routing evaluation/test seeds into a training-role environment.
    """
    if scenarios is None and manifest_path is None and unseen_seeds is not None:
        raise ValueError(
            "Direct `unseen_seeds` evaluation without `manifest_path` is incompatible "
            "with ICUEnvironment's seed_role contract (without a manifest, "
            "ICUEnvironment defaults to seed_role='training' and rejects evaluation/test "
            "seeds outside [0, 99999]). Provide `manifest_path` (e.g., "
            "'data/scenario_manifests/test_manifest.json') or explicit `scenarios`."
        )

    target = Path(checkpoint_path)
    metadata = load_metadata(target, require_training_complete=require_training_complete)
    if metadata.algorithm != "q_learning":
        raise TypeError(f"Expected 'q_learning' checkpoint, got {metadata.algorithm!r}.")

    model_file = Path(metadata.model_path)
    if not model_file.exists():
        meta_dir = target if target.is_dir() else target.parent
        if target.suffix == ".npz" and target.exists():
            model_file = target
        elif (meta_dir / model_file.name).exists():
            model_file = meta_dir / model_file.name

    agent = QLearningAgent.load(model_file)
    agent.reset_inference_stats()

    if scenarios is not None:
        scenario_list = resolve_eval_scenarios(scenarios, manifest_path, None)
    elif manifest_path is not None:
        manifest_scenarios = resolve_eval_scenarios(None, manifest_path, None)
        if unseen_seeds is not None:
            requested = [int(s) for s in unseen_seeds]
            by_seed = {
                int(sc.get("seed", sc.get("scenario_seed"))): sc
                for sc in manifest_scenarios
                if isinstance(sc, dict)
            }
            missing = [s for s in requested if s not in by_seed]
            if missing:
                raise ValueError(
                    f"Requested seeds {missing} were not found in manifest {manifest_path}."
                )
            scenario_list = [by_seed[s] for s in requested]
        else:
            scenario_list = manifest_scenarios
    else:
        scenario_list = resolve_eval_scenarios(None, None, unseen_seeds)

    effective_seed_role = seed_role
    if effective_seed_role is None and manifest_path is not None:
        effective_seed_role = "evaluation"

    factory = resolve_env_factory(
        env_factory,
        reward_id=metadata.reward_id,
        E_S_rounded_override=E_S_rounded_override,
    )

    summary = evaluate_q_learning_scenarios(
        policy_selector=lambda o, m, b: agent.select_action(
            o, m, bed_capacity=b, deterministic=True, use_fallback=use_fallback
        ),
        env_factory=factory,
        scenarios=scenario_list,
        reward_id=metadata.reward_id,
        manifest_path=manifest_path,
        seed_role=effective_seed_role,
    )
    summary["algorithm"] = "q_learning"
    summary["use_fallback"] = bool(use_fallback)
    summary.update(agent.inference_stats())
    summary["reward_id"] = metadata.reward_id
    summary["experiment"] = metadata.experiment
    summary["training_run_seed"] = metadata.training_run_seed
    summary["model_path"] = metadata.model_path

    write_eval_json(summary, output_json)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MediAlloc Q-Learning checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to Q-Learning .npz or metadata.json.")
    parser.add_argument(
        "--manifest",
        help="Path to validation/test scenario manifest JSON (required for official unseen-seed evaluation).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Optional subset of scenario seeds to evaluate from --manifest.",
    )
    parser.add_argument(
        "--seed-role",
        choices=["evaluation", "validation", "test"],
        default=None,
        help="Explicit ICUEnvironment seed_role when evaluating a manifest.",
    )
    parser.add_argument("--no-fallback", action="store_true", help="Disable Fixed Priority fallback ablation.")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--e-s-rounded-override", type=float, default=None, help="Smoke-test only E[S_rounded] override.")
    parser.add_argument("--out", help="Optional output JSON path.")
    args = parser.parse_args()

    result = evaluate_q_learning(
        args.checkpoint,
        manifest_path=args.manifest,
        unseen_seeds=args.seeds,
        use_fallback=not args.no_fallback,
        require_training_complete=args.require_complete,
        E_S_rounded_override=args.e_s_rounded_override,
        seed_role=args.seed_role,
        output_json=args.out,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
