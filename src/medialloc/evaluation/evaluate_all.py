"""
src/medialloc/evaluation/evaluate_all.py — MediAlloc v3.3.2

Unified evaluation runner for comparing all 8 policies:
- 5 Rule-Based Baselines: Random-Valid, FCFS, Fixed Priority, Severity-Weighted Greedy, Reservation
- 3 Masked RL Policies: Tabular Q-Learning, DQN, MaskablePPO

Execution Principles (README v3.3.2 §2.1, §10, §12 & Cross-Branch Review):
- Strict execution: Every policy is evaluated against identical scenario seeds in ICUEnvironment.
- Real checkpoint loading: Q-Learning (.npz), DQN (.pt), and PPO (.zip) load trained models
  and execute inference with action masking.
- No fabricated values: Missing checkpoints or environment execution failures produce explicit
  errors; fallback to pre-existing CSV or hard-coded benchmark values is strictly prohibited.
- Output: Structured CSV (results/tables/policy_comparison.csv) and JSON (eval_summary.json).
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from medialloc.metrics import (
    compute_pooled_cohort_metrics,
    compute_pooled_bed_utilization,
    check_sla_feasibility,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_all")

ALL_POLICIES = [
    "random_valid",
    "fcfs",
    "fixed_priority",
    "severity_greedy",
    "reservation",
    "q_learning",
    "dqn",
    "ppo",
]

BASELINE_POLICIES = [
    "random_valid",
    "fcfs",
    "fixed_priority",
    "severity_greedy",
    "reservation",
]

RL_POLICIES = [
    "q_learning",
    "dqn",
    "ppo",
]


def load_manifest(manifest_path: Path | str) -> list[dict[str, Any]]:
    """
    Load scenario manifest JSON file.
    Supports both Member 2's object schema {"manifest_id": ..., "scenarios": [...]}
    and legacy direct lists of scenarios.
    """
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "scenarios" in data and isinstance(data["scenarios"], list):
            return data["scenarios"]
        raise ValueError(f"Manifest JSON dictionary missing 'scenarios' list: keys={list(data.keys())}")
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(f"Expected dict or list in manifest, got {type(data)}")


def load_manifest_metadata(manifest_path: Path | str) -> dict[str, Any]:
    """Load top-level manifest metadata if present."""
    p = Path(manifest_path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return {k: v for k, v in data.items() if k != "scenarios"}
    return {"manifest_id": p.stem}


def _find_checkpoint_path(
    policy_name: str,
    explicit_path: str | Path | None = None,
    checkpoints_dir: str | Path | None = None,
) -> Path:
    """
    Resolve checkpoint path for an RL policy.
    Checks explicit path first, then searches within checkpoints_dir.
    Raises FileNotFoundError if no checkpoint file exists.
    """
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(
            f"Explicit checkpoint for RL policy '{policy_name}' not found at: {p}"
        )

    search_dirs: list[Path] = []
    if checkpoints_dir:
        search_dirs.append(Path(checkpoints_dir))
    else:
        search_dirs.extend([Path("models"), Path("checkpoints")])

    candidates: list[Path] = []

    # 1. Search for companion metadata JSON or model weights in policy subdirectories
    for b_dir in search_dirs:
        p_dir = b_dir / policy_name
        if p_dir.is_dir():
            # Check for *.meta.json files (e.g. expA_R1_seed42.meta.json)
            candidates.extend(sorted(p_dir.glob("*.meta.json")))
            # Check for metadata.json or *_metadata.json
            if (p_dir / "metadata.json").exists():
                candidates.append(p_dir / "metadata.json")
            candidates.extend(sorted(p_dir.glob("*_metadata.json")))

            # Check for model weights
            if policy_name == "q_learning":
                candidates.extend(sorted(p_dir.glob("*.npz")))
            elif policy_name == "dqn":
                candidates.extend(sorted(p_dir.glob("*.pt")))
            elif policy_name == "ppo":
                candidates.extend(sorted(p_dir.glob("*.zip")))

    # 2. Add static fallback candidate paths
    for b_dir in search_dirs:
        if policy_name == "q_learning":
            candidates.extend([
                b_dir / "q_learning" / "metadata.json",
                b_dir / "q_learning" / "checkpoint.npz",
                b_dir / "q_learning.npz",
                b_dir / "q_learning_checkpoint.npz",
                b_dir / "q_learning" / "q_table.npz",
            ])
        elif policy_name == "dqn":
            candidates.extend([
                b_dir / "dqn" / "metadata.json",
                b_dir / "dqn" / "model.pt",
                b_dir / "dqn" / "checkpoint.pt",
                b_dir / "dqn.pt",
                b_dir / "dqn_checkpoint.pt",
            ])
        elif policy_name == "ppo":
            candidates.extend([
                b_dir / "ppo" / "metadata.json",
                b_dir / "ppo" / "model.zip",
                b_dir / "ppo" / "checkpoint.zip",
                b_dir / "ppo.zip",
                b_dir / "ppo_checkpoint.zip",
            ])

    # De-duplicate while preserving order
    seen: set[Path] = set()
    unique_candidates: list[Path] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique_candidates.append(c)

    for c in unique_candidates:
        if c.exists():
            return c

    raise FileNotFoundError(
        f"Checkpoint for RL policy '{policy_name}' not found. Searched candidates: {[str(c) for c in unique_candidates[:10]]}. "
        f"A real trained checkpoint is strictly required for live evaluation; synthetic or fallback values are prohibited."
    )


def resolve_policy_action_fn(
    policy_name: str,
    checkpoint_path: str | Path | None = None,
    checkpoints_dir: str | Path | None = None,
    device: str = "auto",
    random_seed: int = 0,
) -> tuple[Callable[[np.ndarray, np.ndarray, int], int], dict[str, Any]]:
    """
    Resolve the real action selection function and metadata for any of the 8 policies.

    - Baselines: imports from medialloc.baselines.*
    - RL policies: loads real checkpoint and binds deterministic masked action selection.
    Raises FileNotFoundError or ImportError on missing dependencies or checkpoints.
    """
    meta: dict[str, Any] = {"policy": policy_name}

    # 1. Five Rule-Based Baselines
    if policy_name == "random_valid":
        try:
            from medialloc.baselines.random_valid import RandomValidPolicy

            policy = RandomValidPolicy(seed=random_seed)
            meta["random_seed"] = random_seed

            def _random_valid_action(
                obs: np.ndarray,
                mask: np.ndarray,
                b: int,
                info: dict[str, Any] | None = None,
                env: Any = None,
            ) -> int:
                return policy.select_action(obs, mask, info=info)

            return _random_valid_action, meta
        except ImportError as e:
            raise ImportError(f"Cannot import baseline policy '{policy_name}': {e}") from e

    elif policy_name == "fcfs":
        try:
            from medialloc.baselines.fcfs import FCFSPolicy

            policy = FCFSPolicy()

            def _fcfs_action(
                obs: np.ndarray,
                mask: np.ndarray,
                b: int,
                info: dict[str, Any] | None = None,
                env: Any = None,
            ) -> int:
                return policy.select_action(obs, mask, info=info, env=env)

            return _fcfs_action, meta
        except ImportError as e:
            raise ImportError(f"Cannot import baseline policy '{policy_name}': {e}") from e

    elif policy_name == "fixed_priority":
        try:
            from medialloc.baselines.fixed_priority import FixedPriorityPolicy

            policy = FixedPriorityPolicy()

            def _fixed_priority_action(
                obs: np.ndarray,
                mask: np.ndarray,
                b: int,
                info: dict[str, Any] | None = None,
                env: Any = None,
            ) -> int:
                return policy.select_action(obs, mask, info=info)

            return _fixed_priority_action, meta
        except ImportError as e:
            raise ImportError(f"Cannot import baseline policy '{policy_name}': {e}") from e

    elif policy_name == "severity_greedy":
        try:
            from medialloc.baselines.severity_greedy import severity_greedy_select_action
        except ImportError as e:
            raise ImportError(f"Cannot import baseline policy '{policy_name}': {e}") from e

        def _severity_greedy_action(
            obs: np.ndarray,
            mask: np.ndarray,
            b: int,
            info: dict[str, Any] | None = None,
            env: Any = None,
        ) -> int:
            """Invoke Severity-Weighted Greedy per README §8.1.4 with info and env."""
            return severity_greedy_select_action(obs, mask, info=info, env=env)

        return _severity_greedy_action, meta

    elif policy_name == "reservation":
        try:
            from medialloc.baselines.reservation import ReservationPolicy

            def _reservation_action(
                obs: np.ndarray,
                mask: np.ndarray,
                b: int,
                info: dict[str, Any] | None = None,
                env: Any = None,
            ) -> int:
                b_cap = int(b) if b is not None else None
                return ReservationPolicy(B=b_cap).select_action(obs, mask, info=info, env=env)

            return _reservation_action, meta
        except ImportError as e:
            raise ImportError(f"Cannot import baseline policy '{policy_name}': {e}") from e

    # 2. Tabular Q-Learning RL Policy
    elif policy_name == "q_learning":
        ckpt = _find_checkpoint_path("q_learning", checkpoint_path, checkpoints_dir)
        logger.info(f"Loading Q-Learning checkpoint from: {ckpt}")
        try:
            from medialloc.agents.q_learning import QLearningAgent
            from medialloc.training.checkpoint import load_metadata
        except ImportError as e:
            raise ImportError(f"Cannot import Q-Learning agent modules: {e}") from e

        # Determine model path vs metadata (including directory checkpoints)
        if ckpt.is_dir() or ckpt.suffix == ".json" or ckpt.name == "metadata.json":
            meta_obj = load_metadata(ckpt)
            model_file = Path(meta_obj.model_path)
            if not model_file.exists():
                meta_dir = ckpt if ckpt.is_dir() else ckpt.parent
                model_file = meta_dir / model_file.name
            agent = QLearningAgent.load(model_file)
            meta["training_run_seed"] = getattr(meta_obj, "training_run_seed", None)
            meta["algorithm"] = "q_learning"
        else:
            agent = QLearningAgent.load(ckpt)
            meta["algorithm"] = "q_learning"

        agent.reset_inference_stats()

        def _q_action(obs: np.ndarray, mask: np.ndarray, b: int, info=None, env=None) -> int:
            return agent.select_action(obs, mask, bed_capacity=b, deterministic=True, use_fallback=True)

        return _q_action, meta

    # 3. Deep Q-Network (DQN) RL Policy
    elif policy_name == "dqn":
        ckpt = _find_checkpoint_path("dqn", checkpoint_path, checkpoints_dir)
        logger.info(f"Loading DQN checkpoint from: {ckpt}")
        try:
            from medialloc.training.checkpoint import load_checkpoint
            from medialloc.agents.dqn import DQNAgent
        except ImportError as e:
            raise ImportError(f"Cannot import DQN modules: {e}") from e

        agent, meta_obj = load_checkpoint(ckpt, device=device)
        if not isinstance(agent, DQNAgent):
            raise TypeError(f"Loaded checkpoint is not DQNAgent: {type(agent).__name__}")

        meta["algorithm"] = "dqn"
        meta["training_run_seed"] = getattr(meta_obj, "training_run_seed", None)

        def _dqn_action(obs: np.ndarray, mask: np.ndarray, b: int, info=None, env=None) -> int:
            return agent.select_action(obs, mask, deterministic=True)

        return _dqn_action, meta

    # 4. MaskablePPO RL Policy
    elif policy_name == "ppo":
        ckpt = _find_checkpoint_path("ppo", checkpoint_path, checkpoints_dir)
        logger.info(f"Loading MaskablePPO checkpoint from: {ckpt}")
        try:
            from medialloc.training.checkpoint import load_checkpoint
            from medialloc.agents.ppo import MaskablePPOAgent
        except ImportError as e:
            raise ImportError(f"Cannot import MaskablePPO modules: {e}") from e

        agent, meta_obj = load_checkpoint(ckpt, device=device)
        if not isinstance(agent, MaskablePPOAgent):
            raise TypeError(f"Loaded checkpoint is not MaskablePPOAgent: {type(agent).__name__}")

        meta["algorithm"] = "ppo"
        meta["training_run_seed"] = getattr(meta_obj, "training_run_seed", None)

        def _ppo_action(obs: np.ndarray, mask: np.ndarray, b: int, info=None, env=None) -> int:
            return agent.select_action(obs, mask, deterministic=True)

        return _ppo_action, meta

    else:
        raise ValueError(f"Unknown policy '{policy_name}'. Valid policies: {ALL_POLICIES}")


def _extract_episode_patients(env: Any) -> list[Any]:
    """Extract full episode patient ledger from environment instance."""
    target = getattr(env, "unwrapped", env)
    for attr in ("all_patients", "episode_patients", "get_episode_patients"):
        val = getattr(target, attr, None)
        if callable(val):
            res = val()
            if res is not None:
                return list(res)
        elif isinstance(val, (list, tuple)):
            return list(val)
    raise RuntimeError(
        f"Environment {type(target).__name__} does not expose a patient ledger attribute "
        "('all_patients', 'episode_patients', or 'get_episode_patients()')."
    )


def _extract_hourly_occupancies(env: Any) -> list[int]:
    """Extract hourly occupancies history from environment instance."""
    target = getattr(env, "unwrapped", env)
    val = getattr(target, "hourly_occupancies", None)
    if callable(val):
        res = val()
        if res is not None:
            return list(res)
    elif isinstance(val, (list, tuple)):
        return list(val)
    raise RuntimeError(
        f"Environment {type(target).__name__} does not expose 'hourly_occupancies' history."
    )


def _instantiate_env(
    *,
    env_factory: Callable[..., Any] | None,
    icu_env_cls: type[Any],
    bed_capacity: int,
    rho: float,
    scenario_seed: int,
    manifest_path: str | Path | None = None,
    seed_role: str | None = None,
    reward_id: str = "R1",
    E_S_rounded_override: float | None = None,
) -> Any:
    """Instantiate ICUEnvironment or a custom env_factory using the M1 API contract."""
    if env_factory is None:
        if manifest_path is not None:
            return icu_env_cls(
                reward_id=reward_id,
                manifest_path=manifest_path,
                seed_role=seed_role or "evaluation",
                E_S_rounded_override=E_S_rounded_override,
            )
        return icu_env_cls(
            reward_id=reward_id,
            B=bed_capacity,
            rho=rho,
            seed_role=seed_role,
            E_S_rounded_override=E_S_rounded_override,
        )

    sig = inspect.signature(env_factory)
    param_names = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    # Build filtered kwargs — never pass both canonical and alias names simultaneously.
    # Priority order: M1 canonical first (B, rho), then alt names only if canonical absent.
    # For **kwargs factories use only canonical M1 names; never pass both B and bed_capacity, etc.
    filtered: dict[str, Any] = {}

    def _pick(canonical: str, alt: str, value: Any) -> None:
        """Add canonical or alt key (never both) if value is non-None and factory accepts it."""
        if value is None:
            return
        if accepts_var_kw or canonical in param_names:
            filtered[canonical] = value
        elif alt in param_names:
            filtered[alt] = value

    _pick("B", "bed_capacity", bed_capacity)
    _pick("rho", "workload_rho", rho)

    # scenario_seed: canonical for M1 is seed (passed via reset()), not a constructor param.
    # Only pass to factory if it explicitly declares a matching parameter name.
    if scenario_seed is not None:
        if "scenario_seed" in param_names:
            filtered["scenario_seed"] = scenario_seed
        elif "seed" in param_names:
            filtered["seed"] = scenario_seed
        # If factory accepts **kwargs, do NOT inject scenario_seed automatically —
        # ICUEnvironment does not take it as a constructor arg; it is used in reset().

    # Remaining shared params passed when factory accepts them or accepts **kwargs.
    for key, val in (
        ("manifest_path", manifest_path),
        ("seed_role", seed_role),
        ("reward_id", reward_id),
        ("E_S_rounded_override", E_S_rounded_override),
    ):
        if val is None and key not in ("manifest_path", "seed_role", "E_S_rounded_override"):
            continue  # skip None optionals
        if accepts_var_kw or key in param_names:
            if val is not None:
                filtered[key] = val

    return env_factory(**filtered)


def test_scenario_environment_instantiation() -> None:
    """
    Focused verification test proving that scenario bed capacity and workload
    reach the environment constructor unchanged and that seed handling
    and seed-role compatibility are strictly preserved.
    """
    class _MockICUEnv:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.B = kwargs.get("B")
            self.rho = kwargs.get("rho")
            self.seed_role = kwargs.get("seed_role")
            self.reward_id = kwargs.get("reward_id")
            self.manifest_path = kwargs.get("manifest_path")

    # 1. Direct instantiation without manifest (mapping bed_capacity -> B, workload_rho -> rho)
    test_cases = [
        {"b": 8, "rho": 0.85, "seed": 100001, "role": "validation"},
        {"b": 9, "rho": 0.90, "seed": 100002, "role": "validation"},
        {"b": 10, "rho": 1.00, "seed": 100003, "role": "validation"},
        {"b": 11, "rho": 1.10, "seed": 200001, "role": "test"},
        {"b": 12, "rho": 1.15, "seed": 200002, "role": "test"},
    ]

    for tc in test_cases:
        env = _instantiate_env(
            env_factory=None,
            icu_env_cls=_MockICUEnv,
            bed_capacity=tc["b"],
            rho=tc["rho"],
            scenario_seed=tc["seed"],
            manifest_path=None,
            seed_role=tc["role"],
            reward_id="R1",
        )
        assert env.B == tc["b"], f"Expected B={tc['b']}, got {env.B}"
        assert env.rho == tc["rho"], f"Expected rho={tc['rho']}, got {env.rho}"
        assert env.seed_role == tc["role"], f"Expected seed_role={tc['role']}, got {env.seed_role}"
        assert "bed_capacity" not in env.kwargs, "bed_capacity was passed instead of B"
        assert "workload_rho" not in env.kwargs, "workload_rho was passed instead of rho"

    # 2. Factory mapping with M1 signature and **kwargs (proves no duplicate aliases passed)
    def factory_m1(B: int, rho: float, seed_role: str | None = None, reward_id: str = "R1", **kwargs: Any) -> dict[str, Any]:
        return {"B": B, "rho": rho, "seed_role": seed_role, "reward_id": reward_id, "extra": kwargs}

    res_m1 = _instantiate_env(
        env_factory=factory_m1,
        icu_env_cls=_MockICUEnv,
        bed_capacity=11,
        rho=0.95,
        scenario_seed=100005,
        manifest_path=None,
        seed_role="validation",
    )
    assert res_m1["B"] == 11 and res_m1["rho"] == 0.95, f"Factory M1 failed: {res_m1}"
    assert "bed_capacity" not in res_m1["extra"], "bed_capacity duplicate alias leaked into **kwargs"
    assert "workload_rho" not in res_m1["extra"], "workload_rho duplicate alias leaked into **kwargs"
    assert "scenario_seed" not in res_m1["extra"], "scenario_seed leaked into **kwargs"
    assert "seed" not in res_m1["extra"], "seed leaked into **kwargs"

    # 3. Factory mapping accepting purely **kwargs (proves canonical M1 names only)
    def factory_generic(**kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    res_generic = _instantiate_env(
        env_factory=factory_generic,
        icu_env_cls=_MockICUEnv,
        bed_capacity=10,
        rho=1.00,
        scenario_seed=100006,
        manifest_path=None,
        seed_role="validation",
        reward_id="R2",
    )
    assert res_generic.get("B") == 10 and res_generic.get("rho") == 1.00
    assert "bed_capacity" not in res_generic, "duplicate bed_capacity passed to generic **kwargs factory"
    assert "workload_rho" not in res_generic, "duplicate workload_rho passed to generic **kwargs factory"
    assert "scenario_seed" not in res_generic and "seed" not in res_generic

    # 4. Factory mapping with alternative signature (bed_capacity, workload_rho, scenario_seed)
    def factory_alt(bed_capacity: int, workload_rho: float, scenario_seed: int) -> dict[str, Any]:
        return {"b": bed_capacity, "rho": workload_rho, "seed": scenario_seed}

    res_alt = _instantiate_env(
        env_factory=factory_alt,
        icu_env_cls=_MockICUEnv,
        bed_capacity=9,
        rho=1.05,
        scenario_seed=100010,
        manifest_path=None,
    )
    assert res_alt["b"] == 9 and res_alt["rho"] == 1.05 and res_alt["seed"] == 100010, f"Factory Alt failed: {res_alt}"

    # 5. Manifest-backed instantiation mapping (manifest governs B and rho; constructor receives manifest_path)
    env_manifest = _instantiate_env(
        env_factory=None,
        icu_env_cls=_MockICUEnv,
        bed_capacity=8,
        rho=0.85,
        scenario_seed=100001,
        manifest_path="data/scenario_manifests/validation_manifest.json",
        seed_role="validation",
        reward_id="R1",
    )
    assert env_manifest.manifest_path == "data/scenario_manifests/validation_manifest.json"
    assert env_manifest.seed_role == "validation"
    assert env_manifest.reward_id == "R1"
    assert env_manifest.B is None, "Constructor should not receive B when manifest_path is specified"
    assert env_manifest.rho is None, "Constructor should not receive rho when manifest_path is specified"


def evaluate_policy_on_scenarios(
    policy_name: str,
    scenarios: list[dict[str, Any]],
    checkpoint_path: str | Path | None = None,
    checkpoints_dir: str | Path | None = None,
    device: str = "auto",
    env_factory: Callable[..., Any] | None = None,
    *,
    manifest_path: str | Path | None = None,
    seed_role: str | None = None,
    reward_id: str = "R1",
    E_S_rounded_override: float | None = None,
    random_seed: int = 0,
) -> dict[str, Any]:
    """
    Execute real policy evaluation across all scenarios in the manifest.

    Guarantees:
    - Every scenario is evaluated under its exact seed, capacity, and offered load.
    - Invalid actions are strictly verified and trigger an immediate exception.
    - Patient ledgers and hourly occupancies are pooled across scenarios.
    - No fallback or simulated dummy metrics: raises explicit error on missing dependencies.
    """
    if not scenarios:
        raise ValueError("scenarios must not be empty.")

    measured_hours_set = {int(sc.get("measured_hours", 336)) for sc in scenarios}
    if len(measured_hours_set) != 1:
        raise ValueError(
            f"Inconsistent measured_hours across scenarios: {sorted(measured_hours_set)}."
        )
    measured_hours = next(iter(measured_hours_set))

    action_fn, meta = resolve_policy_action_fn(
        policy_name=policy_name,
        checkpoint_path=checkpoint_path,
        checkpoints_dir=checkpoints_dir,
        device=device,
        random_seed=random_seed,
    )

    try:
        from medialloc.environment import ICUEnvironment
    except ImportError as e:
        raise ImportError(
            f"Cannot import ICUEnvironment from medialloc.environment: {e}. "
            f"Real environment execution is mandatory; mock fallbacks are prohibited."
        ) from e

    logger.info(f"Executing real simulation for policy '{policy_name}' across {len(scenarios)} scenarios...")

    scenario_patients_list: list[list[Any]] = []
    scenario_occupancies: list[tuple[list[int] | None, int | None]] = []

    for idx, sc in enumerate(scenarios):
        b_cap = int(sc["bed_capacity"])
        rho = float(sc["workload_rho"])
        seed = int(sc["scenario_seed"] if "scenario_seed" in sc else sc["seed"])
        sc_seed_role = sc.get("seed_role", seed_role)

        env = None
        try:
            env = _instantiate_env(
                env_factory=env_factory,
                icu_env_cls=ICUEnvironment,
                bed_capacity=b_cap,
                rho=rho,
                scenario_seed=seed,
                manifest_path=manifest_path,
                seed_role=sc_seed_role,
                reward_id=reward_id,
                E_S_rounded_override=E_S_rounded_override,
            )
            obs, info = env.reset(seed=seed)
            done = False
            step_count = 0

            while not done:
                mask = info.get("action_mask")
                if mask is None:
                    raise RuntimeError(f"Scenario {idx} hour {info.get('hour')}: 'action_mask' missing from info.")

                act_int = int(action_fn(obs, mask, b_cap, info=info, env=env))
                if act_int < 0 or act_int >= len(mask) or not bool(mask[act_int]):
                    raise RuntimeError(
                        f"Policy '{policy_name}' selected invalid action {act_int} under mask {mask} at hour {info.get('hour')}."
                    )

                obs, reward, term, trunc, info = env.step(act_int)
                done = bool(term or trunc)
                step_count += 1

            patients = _extract_episode_patients(env)
            occupancies = _extract_hourly_occupancies(env)
            actual_b = getattr(getattr(env, "unwrapped", env), "B", None)
            effective_b = int(actual_b) if actual_b is not None else b_cap

            scenario_patients_list.append(patients)
            scenario_occupancies.append((occupancies, effective_b))

        finally:
            if env is not None and hasattr(env, "close"):
                env.close()

    pooled_metrics = compute_pooled_cohort_metrics(scenario_patients_list, total_measured_hours=measured_hours)
    bed_util = compute_pooled_bed_utilization(scenario_occupancies, measured_hours=measured_hours)
    bed_util_pct = bed_util.get("pooled_bed_utilization_pct")
    pooled_metrics["bed_utilization_available"] = bool(bed_util.get("available", False))
    pooled_metrics["pooled_bed_utilization_pct"] = bed_util_pct
    if not bed_util.get("available", False):
        pooled_metrics["bed_utilization_unavailable_reason"] = bed_util.get("reason")
    pooled_metrics["policy_metadata"] = meta
    pooled_metrics["n_scenarios_evaluated"] = len(scenarios)

    bed_util_str = f"{bed_util_pct:.2f}%" if bed_util_pct is not None else "N/A"
    logger.info(
        f"Completed '{policy_name}': arrivals={pooled_metrics['n_measured_arrivals']}, "
        f"WAR={pooled_metrics['pooled_war']:.4f}, BedUtil={bed_util_str}"
    )
    return pooled_metrics


def format_table_row(
    policy_name: str,
    metrics: dict[str, Any],
    is_feasible: bool | str | None = None,
) -> dict[str, Any]:
    """Format an evaluation metrics dict into a flat summary row for CSV/JSON."""
    adverse = metrics.get("pooled_adverse_rates_pct", metrics.get("adverse_rates_pct", {}))
    sla = metrics.get("pooled_sla_adherence_pct", metrics.get("sla_adherence_pct", {}))
    waits = metrics.get("pooled_wait_times_hours", metrics.get("wait_times_hours", {}))
    war_val = metrics.get("pooled_war", metrics.get("war", 0.0))

    if policy_name == "fixed_priority":
        guardrail_display = "Baseline"
    elif is_feasible is True:
        guardrail_display = "Passed"
    elif is_feasible is False:
        guardrail_display = "Failed"
    else:
        guardrail_display = "N/A"

    bed_util_val = metrics.get("pooled_bed_utilization_pct", metrics.get("bed_utilization_pct"))
    return {
        "policy": policy_name,
        "n_arrivals": metrics.get("n_measured_arrivals", 0),
        "war": round(float(war_val), 4),
        "sla_guardrail_pass": guardrail_display,
        "adverse_overall_pct": adverse.get("overall", 0.0),
        "adverse_crit_pct": adverse.get("critical", 0.0),
        "adverse_urg_pct": adverse.get("urgent", 0.0),
        "adverse_std_pct": adverse.get("standard", 0.0),
        "sla_overall_pct": sla.get("overall", 0.0),
        "sla_crit_pct": sla.get("critical", 0.0),
        "sla_urg_pct": sla.get("urgent", 0.0),
        "sla_std_pct": sla.get("standard", 0.0),
        "wait_mean_hours": waits.get("overall", {}).get("mean", 0.0),
        "wait_p95_hours": waits.get("overall", {}).get("p95", 0.0),
        "wait_crit_mean": waits.get("critical", {}).get("mean", 0.0),
        "wait_urg_mean": waits.get("urgent", {}).get("mean", 0.0),
        "wait_std_mean": waits.get("standard", {}).get("mean", 0.0),
        "n_right_censored": waits.get("n_right_censored", 0),
        "bed_utilization_pct": 0.0 if bed_util_val is None else bed_util_val,
    }


def write_summary_csv(output_path: Path, rows: list[dict[str, Any]]) -> None:
    """Save evaluation summary table as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Saved evaluation CSV summary to: {output_path}")


def write_summary_json(output_path: Path, data: Any) -> None:
    """Save evaluation summary data as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved evaluation JSON summary to: {output_path}")


def run_all_evaluations(
    manifest_path: Path | str,
    policies: list[str],
    out_dir: Path | str,
    checkpoints: dict[str, str | Path] | None = None,
    checkpoints_dir: str | Path | None = None,
    device: str = "auto",
    *,
    seed_role: str | None = None,
    reward_id: str = "R1",
    E_S_rounded_override: float | None = None,
    env_factory: Callable[..., Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Run real simulation evaluation across all requested policies over identical scenarios.

    1. Loads the manifest scenarios (guaranteeing identical evaluation conditions).
    2. Executes Fixed Priority first to calibrate reference SLA values for guardrails.
    3. Executes all candidate policies and records true pooled cohort metrics.
    4. Evaluates mandatory class-wise feasibility guardrails (SLA >= SLA_FP - 5.0 pp).
    5. Writes results to results/tables/policy_comparison.csv and eval_summary.json.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    scenarios = load_manifest(manifest_path)
    manifest_meta = load_manifest_metadata(manifest_path)
    ckpt_map = checkpoints or {}

    logger.info(f"Loaded {len(scenarios)} scenarios from {manifest_path}")

    # Ensure fixed_priority is evaluated first if other policies need guardrail comparison
    eval_order = list(policies)
    if "fixed_priority" in eval_order:
        eval_order.remove("fixed_priority")
        eval_order.insert(0, "fixed_priority")

    all_metrics: dict[str, dict[str, Any]] = {}
    for pol in eval_order:
        ckpt_path = ckpt_map.get(pol)
        all_metrics[pol] = evaluate_policy_on_scenarios(
            policy_name=pol,
            scenarios=scenarios,
            checkpoint_path=ckpt_path,
            checkpoints_dir=checkpoints_dir,
            device=device,
            env_factory=env_factory,
            manifest_path=manifest_path,
            seed_role=seed_role,
            reward_id=reward_id,
            E_S_rounded_override=E_S_rounded_override,
        )

    # Reference Fixed Priority SLA for guardrails
    fp_sla = {}
    if "fixed_priority" in all_metrics:
        fp_sla = all_metrics["fixed_priority"].get("pooled_sla_adherence_pct", {})

    rows: list[dict[str, Any]] = []
    guardrail_summary: dict[str, Any] = {}

    for pol in policies:
        m = all_metrics[pol]
        sla = m.get("pooled_sla_adherence_pct", {})
        if pol == "fixed_priority":
            is_feasible = True
            class_checks = {"critical": True, "urgent": True, "standard": True}
        elif fp_sla:
            is_feasible, class_checks = check_sla_feasibility(sla, fp_sla, margin=5.0)
        else:
            is_feasible = None
            class_checks = {}

        guardrail_summary[pol] = {
            "feasible": is_feasible,
            "per_class": class_checks,
        }
        row = format_table_row(pol, m, is_feasible=is_feasible if pol != "fixed_priority" else None)
        rows.append(row)

    csv_path = out_path / "policy_comparison.csv"
    write_summary_csv(csv_path, rows)

    summary_json = {
        "manifest": manifest_meta,
        "n_scenarios": len(scenarios),
        "policies_evaluated": policies,
        "guardrails": guardrail_summary,
        "rows": rows,
    }
    json_path = out_path / "eval_summary.json"
    write_summary_json(json_path, summary_json)

    return rows, summary_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MediAlloc v3.3.2 — Common Scenario Policy Evaluation Runner (Real Execution Only)"
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/scenario_manifests/test_manifest.json",
        help="Path to scenario manifest JSON (e.g. data/scenario_manifests/test_manifest.json)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/tables/",
        help="Output directory for CSV and JSON summary tables",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=ALL_POLICIES,
        help="List of policies to evaluate (e.g. --policies random_valid fcfs fixed_priority)",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default="checkpoints",
        help="Directory containing trained RL model checkpoints (metadata.json, .pt, .zip, .npz)",
    )
    parser.add_argument(
        "--q-learning-checkpoint",
        type=str,
        default=None,
        help="Explicit path to trained Q-Learning checkpoint (.npz or dir with metadata.json)",
    )
    parser.add_argument(
        "--dqn-checkpoint",
        type=str,
        default=None,
        help="Explicit path to trained DQN checkpoint (.pt or dir with metadata.json)",
    )
    parser.add_argument(
        "--ppo-checkpoint",
        type=str,
        default=None,
        help="Explicit path to trained MaskablePPO checkpoint (.zip or dir with metadata.json)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device for neural network inference (auto, cpu, cuda)",
    )
    parser.add_argument(
        "--seed-role",
        type=str,
        default=None,
        choices=["validation", "test", "evaluation"],
        help="Explicit ICUEnvironment seed_role for manifest evaluation (defaults to auto-detected evaluation role).",
    )
    parser.add_argument(
        "--reward-id",
        type=str,
        default="R1",
        choices=["R1", "R2", "R3"],
        help="Reward function identifier passed to ICUEnvironment (default: R1).",
    )
    parser.add_argument(
        "--verify-instantiation",
        action="store_true",
        help="Run focused verification test proving scenario capacity and workload reach ICUEnvironment unchanged.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.verify_instantiation:
        test_scenario_environment_instantiation()
        print("OK: test_scenario_environment_instantiation passed cleanly.")
        return
    out_dir = Path(args.out)
    manifest_path = Path(args.manifest)

    checkpoints = {}
    if args.q_learning_checkpoint:
        checkpoints["q_learning"] = args.q_learning_checkpoint
    if args.dqn_checkpoint:
        checkpoints["dqn"] = args.dqn_checkpoint
    if args.ppo_checkpoint:
        checkpoints["ppo"] = args.ppo_checkpoint

    logger.info("MediAlloc v3.3.2 Strict Evaluation Runner initialized.")
    logger.info(f"Target manifest: {manifest_path}")
    logger.info(f"Target policies: {args.policies}")
    logger.info(f"Output directory: {out_dir}")

    rows, summary = run_all_evaluations(
        manifest_path=manifest_path,
        policies=args.policies,
        out_dir=out_dir,
        checkpoints=checkpoints,
        checkpoints_dir=args.checkpoints_dir,
        device=args.device,
        seed_role=args.seed_role,
        reward_id=args.reward_id,
    )
    logger.info(f"Evaluation complete across {len(rows)} policies.")


if __name__ == "__main__":
    main()
