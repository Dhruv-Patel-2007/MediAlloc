"""Inference-only evaluation & unseen-seed testing for trained Q-Learning checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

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

DEFAULT_CLASS_WEIGHTS: dict[int, float] = {0: 3.0, 1: 2.0, 2: 1.0}
DEFAULT_SLA_THRESHOLDS: dict[int, float] = {0: 2.0, 1: 6.0, 2: 12.0}
CLASS_INT_TO_NAME: dict[int, str] = {0: "critical", 1: "urgent", 2: "standard"}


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


def compute_pooled_bed_utilization(
    scenario_occupancies: Sequence[tuple[Sequence[int] | None, int | None]],
    *,
    measured_hours: int = 336,
) -> dict[str, Any]:
    """Compute pooled bed utilization percentage across scenarios.

    Formula:
        U_pooled = (sum_i sum_{t=1..336} O_{i,t}) / (sum_i 336 * B_i) * 100
    """
    if not scenario_occupancies:
        return {
            "available": False,
            "pooled_bed_utilization_pct": None,
            "reason": "no_scenarios",
        }

    total_occupied_bed_hours = 0
    total_available_bed_hours = 0

    for idx, (occupancies, bed_capacity) in enumerate(scenario_occupancies):
        if occupancies is None:
            return {
                "available": False,
                "pooled_bed_utilization_pct": None,
                "reason": "missing_hourly_occupancies",
            }
        if (
            bed_capacity is None
            or type(bed_capacity) is bool
            or not isinstance(bed_capacity, (int, np.integer))
            or int(bed_capacity) <= 0
        ):
            return {
                "available": False,
                "pooled_bed_utilization_pct": None,
                "reason": "invalid_or_missing_bed_capacity",
            }

        b_cap = int(bed_capacity)
        if len(occupancies) != measured_hours:
            raise ValueError(
                f"Scenario {idx} expected {measured_hours} hourly_occupancies, got {len(occupancies)}."
            )

        for hour_idx, occ in enumerate(occupancies):
            if type(occ) is bool or not isinstance(occ, (int, np.integer)):
                raise ValueError(
                    f"Scenario {idx} hour {hour_idx} occupancy must be an integer, got {occ!r}."
                )
            occ_int = int(occ)
            if occ_int < 0 or occ_int > b_cap:
                raise ValueError(
                    f"Scenario {idx} hour {hour_idx} occupancy {occ_int} out of bounds [0, {b_cap}]."
                )
            total_occupied_bed_hours += occ_int

        total_available_bed_hours += measured_hours * b_cap

    pooled_pct = (
        100.0 * float(total_occupied_bed_hours) / float(total_available_bed_hours)
        if total_available_bed_hours > 0
        else 0.0
    )
    return {
        "available": True,
        "pooled_bed_utilization_pct": pooled_pct,
        "total_occupied_bed_hours": total_occupied_bed_hours,
        "total_available_bed_hours": total_available_bed_hours,
        "reason": None,
    }


def _pool_cohort_counts(episode_patients_list: list[list[Any]]) -> dict[str, Any]:
    """Pool underlying cohort counts across scenarios without averaging percentages."""
    from medialloc.metrics import (
        _extract_patient_class,
        _get_waiting_time,
        _has_deteriorated,
        _is_admitted,
        filter_measured_cohort,
    )

    total_arrivals = 0
    weighted_adverse_burden = 0.0
    adverse_by_class = {0: 0, 1: 0, 2: 0}
    arrivals_by_class = {0: 0, 1: 0, 2: 0}
    adherent_by_class = {0: 0, 1: 0, 2: 0}
    breached_by_class = {0: 0, 1: 0, 2: 0}
    censored_by_class = {0: 0, 1: 0, 2: 0}

    for raw_patients in episode_patients_list:
        cohort = filter_measured_cohort(raw_patients, measured_start_hour=0, measured_end_hour=336)
        total_arrivals += len(cohort)
        for p in cohort:
            cls_idx = _extract_patient_class(p)
            arrivals_by_class[cls_idx] += 1
            t_sla = DEFAULT_SLA_THRESHOLDS[cls_idx]
            wait = _get_waiting_time(p)
            deteriorated = _has_deteriorated(p)
            admitted = _is_admitted(p)

            if deteriorated:
                adverse_by_class[cls_idx] += 1
                weighted_adverse_burden += DEFAULT_CLASS_WEIGHTS[cls_idx]
                breached_by_class[cls_idx] += 1
            elif admitted:
                if wait <= t_sla:
                    adherent_by_class[cls_idx] += 1
                else:
                    breached_by_class[cls_idx] += 1
            else:
                if wait > t_sla:
                    breached_by_class[cls_idx] += 1
                else:
                    censored_by_class[cls_idx] += 1

    pooled_war = (weighted_adverse_burden / total_arrivals) if total_arrivals > 0 else 0.0
    pooled_sla_pct: dict[str, float] = {}
    pooled_adverse_pct: dict[str, float] = {}
    for cls_idx, cls_name in CLASS_INT_TO_NAME.items():
        denom = adherent_by_class[cls_idx] + breached_by_class[cls_idx]
        pooled_sla_pct[cls_name] = (100.0 * adherent_by_class[cls_idx] / denom) if denom > 0 else 100.0
        cls_arr = arrivals_by_class[cls_idx]
        pooled_adverse_pct[cls_name] = (100.0 * adverse_by_class[cls_idx] / cls_arr) if cls_arr > 0 else 0.0

    total_adverse = sum(adverse_by_class.values())
    pooled_adverse_pct["overall"] = (100.0 * total_adverse / total_arrivals) if total_arrivals > 0 else 0.0

    return {
        "n_measured_arrivals": total_arrivals,
        "weighted_adverse_burden": weighted_adverse_burden,
        "pooled_war": pooled_war,
        "pooled_sla_adherence_pct": pooled_sla_pct,
        "pooled_adverse_rates_pct": pooled_adverse_pct,
        "counts": {
            "arrivals_by_class": {CLASS_INT_TO_NAME[k]: v for k, v in arrivals_by_class.items()},
            "adverse_by_class": {CLASS_INT_TO_NAME[k]: v for k, v in adverse_by_class.items()},
            "adherent_by_class": {CLASS_INT_TO_NAME[k]: v for k, v in adherent_by_class.items()},
            "breached_by_class": {CLASS_INT_TO_NAME[k]: v for k, v in breached_by_class.items()},
            "censored_by_class": {CLASS_INT_TO_NAME[k]: v for k, v in censored_by_class.items()},
        },
    }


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
                int(ep_b)
                if ep_b is not None and type(ep_b) is not bool and isinstance(ep_b, (int, np.integer))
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

    util_result = compute_pooled_bed_utilization(scenario_occupancies, measured_hours=336)
    aggregate["bed_utilization_available"] = util_result["available"]
    aggregate["pooled_bed_utilization_pct"] = util_result["pooled_bed_utilization_pct"]
    if util_result["available"]:
        aggregate["total_occupied_bed_hours"] = util_result["total_occupied_bed_hours"]
        aggregate["total_available_bed_hours"] = util_result["total_available_bed_hours"]
    else:
        aggregate["bed_utilization_unavailable_reason"] = util_result["reason"]

    if all_have_patient_ledger and episode_patients_list:
        try:
            pooled = _pool_cohort_counts(episode_patients_list)
            aggregate["cohort_metrics_available"] = True
            aggregate["mean_war"] = pooled["pooled_war"]
            aggregate["pooled_war"] = pooled["pooled_war"]
            aggregate["pooled_sla_adherence_pct"] = pooled["pooled_sla_adherence_pct"]
            aggregate["pooled_adverse_rates_pct"] = pooled["pooled_adverse_rates_pct"]
            aggregate["cohort_counts"] = pooled["counts"]
            aggregate["n_measured_arrivals"] = pooled["n_measured_arrivals"]
        except ImportError:
            aggregate["cohort_metrics_available"] = False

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
