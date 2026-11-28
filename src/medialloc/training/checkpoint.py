"""Checkpoint save/load and metadata JSON validation for MediAlloc (Spec v3.3.2)."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import gymnasium as gym

from medialloc.agents.dqn import DQNAgent
from medialloc.agents.ppo import MaskablePPOAgent

EXPECTED_OBSERVATION_VERSION = "1.1"
EXPECTED_ACTION_VERSION = "1.1"
EXPECTED_ENVIRONMENT_VERSION = "3.3.2"

VALID_ALGORITHMS = ("q_learning", "dqn", "ppo")
VALID_REWARD_IDS = ("R1", "R2", "R3")
VALID_EXPERIMENTS = ("A", "B")

REQUIRED_METADATA_FIELDS = (
    "algorithm",
    "reward_id",
    "experiment",
    "training_run_seed",
    "episode_seed_strategy",
    "training_episodes_completed",
    "training_steps",
    "observation_version",
    "action_version",
    "environment_version",
    "gamma",
    "trained_beds",
    "validated_beds",
    "class_mix",
    "sla_threshold_hours",
    "validated_episode_hours",
    "burn_in_hours",
    "rho_train_min",
    "rho_train_max",
    "rho_validated_cells",
    "validation_manifest_id",
    "test_manifest_id",
    "training_complete",
    "model_path",
    "config_snapshot",
    "git_commit",
    "library_versions",
)


def get_git_commit(repo_root: str | Path | None = None) -> str:
    """Return the current Git commit SHA, or `'unknown'` if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root is not None else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = result.stdout.strip()
        return commit if commit else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def collect_library_versions() -> dict[str, str]:
    """Collect installed versions of core scientific and RL dependencies."""
    packages = (
        "numpy",
        "pandas",
        "scipy",
        "gymnasium",
        "torch",
        "stable-baselines3",
        "sb3-contrib",
        "pyyaml",
    )
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


@dataclass
class CheckpointMetadata:
    """Structured checkpoint provenance and generalization-boundary metadata."""

    algorithm: Literal["q_learning", "dqn", "ppo"]
    reward_id: Literal["R1", "R2", "R3"]
    experiment: Literal["A", "B"]
    training_run_seed: int
    training_episodes_completed: int
    training_steps: int
    model_path: str
    episode_seed_strategy: str = "SeedSequence_fresh_per_episode"
    observation_version: str = EXPECTED_OBSERVATION_VERSION
    action_version: str = EXPECTED_ACTION_VERSION
    environment_version: str = EXPECTED_ENVIRONMENT_VERSION
    gamma: float = 0.99
    trained_beds: list[int] = field(default_factory=lambda: [8, 10, 12])
    validated_beds: list[int] = field(default_factory=lambda: [8, 9, 10, 11, 12])
    class_mix: dict[str, float] = field(
        default_factory=lambda: {"critical": 0.2, "urgent": 0.3, "standard": 0.5}
    )
    sla_threshold_hours: dict[str, int] = field(
        default_factory=lambda: {"critical": 2, "urgent": 6, "standard": 12}
    )
    validated_episode_hours: int = 336
    burn_in_hours: int = 168
    rho_train_min: float = 0.5
    rho_train_max: float = 1.3
    rho_validated_cells: list[float] = field(default_factory=lambda: [0.6, 0.9, 1.2])
    validation_manifest_id: str = "val_manifest_v1"
    test_manifest_id: str = "test_manifest_v1"
    training_complete: bool = True
    config_snapshot: str = "results/freeze_record.json"
    git_commit: str = field(default_factory=get_git_commit)
    library_versions: dict[str, str] = field(default_factory=collect_library_versions)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a plain dictionary matching README Section 11.1."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointMetadata:
        """Validate required fields and construct a `CheckpointMetadata` instance."""
        missing = [k for k in REQUIRED_METADATA_FIELDS if k not in data]
        if missing:
            raise ValueError(f"Metadata JSON is missing required fields: {missing}")
        known_fields = {k: data[k] for k in REQUIRED_METADATA_FIELDS}
        return cls(**known_fields)


def build_checkpoint_metadata(
    algorithm: Literal["q_learning", "dqn", "ppo"],
    reward_id: Literal["R1", "R2", "R3"],
    experiment: Literal["A", "B"],
    training_run_seed: int,
    training_episodes_completed: int,
    training_steps: int,
    model_path: str | Path,
    *,
    validation_manifest_id: str = "val_manifest_v1",
    test_manifest_id: str = "test_manifest_v1",
    config_snapshot: str | Path = "results/freeze_record.json",
    training_complete: bool = True,
    repo_root: str | Path | None = None,
    **overrides: Any,
) -> CheckpointMetadata:
    """Create validated `CheckpointMetadata` with experiment-specific defaults."""
    default_rho_max = 1.3 if experiment == "A" else 1.0
    metadata = CheckpointMetadata(
        algorithm=algorithm,
        reward_id=reward_id,
        experiment=experiment,
        training_run_seed=int(training_run_seed),
        training_episodes_completed=int(training_episodes_completed),
        training_steps=int(training_steps),
        model_path=Path(model_path).as_posix(),
        rho_train_max=float(overrides.pop("rho_train_max", default_rho_max)),
        validation_manifest_id=validation_manifest_id,
        test_manifest_id=test_manifest_id,
        config_snapshot=Path(config_snapshot).as_posix(),
        training_complete=bool(training_complete),
        git_commit=overrides.pop("git_commit", get_git_commit(repo_root)),
        library_versions=overrides.pop("library_versions", collect_library_versions()),
        **overrides,
    )
    validate_metadata(metadata)
    return metadata


def validate_metadata(
    metadata: CheckpointMetadata | dict[str, Any],
    *,
    expected_obs_version: str = EXPECTED_OBSERVATION_VERSION,
    expected_action_version: str = EXPECTED_ACTION_VERSION,
    expected_env_version: str = EXPECTED_ENVIRONMENT_VERSION,
    require_training_complete: bool = False,
) -> CheckpointMetadata:
    """Validate schema, versions, and experiment invariants on checkpoint metadata."""
    meta = (
        metadata
        if isinstance(metadata, CheckpointMetadata)
        else CheckpointMetadata.from_dict(metadata)
    )

    if meta.algorithm not in VALID_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm {meta.algorithm!r}; expected {VALID_ALGORITHMS}.")
    if meta.reward_id not in VALID_REWARD_IDS:
        raise ValueError(f"Unsupported reward_id {meta.reward_id!r}; expected {VALID_REWARD_IDS}.")
    if meta.experiment not in VALID_EXPERIMENTS:
        raise ValueError(f"Unsupported experiment {meta.experiment!r}; expected {VALID_EXPERIMENTS}.")

    if meta.observation_version != expected_obs_version:
        raise ValueError(
            f"Observation version mismatch: {meta.observation_version!r} != {expected_obs_version!r}."
        )
    if meta.action_version != expected_action_version:
        raise ValueError(
            f"Action version mismatch: {meta.action_version!r} != {expected_action_version!r}."
        )
    if meta.environment_version != expected_env_version:
        raise ValueError(
            f"Environment version mismatch: {meta.environment_version!r} != {expected_env_version!r}."
        )

    expected_rho_max = 1.3 if meta.experiment == "A" else 1.0
    if abs(meta.rho_train_max - expected_rho_max) > 1e-6:
        raise ValueError(
            f"Experiment {meta.experiment} expects rho_train_max={expected_rho_max}, "
            f"got {meta.rho_train_max}."
        )
    if meta.rho_train_min > meta.rho_train_max:
        raise ValueError(
            f"Invalid rho range [{meta.rho_train_min}, {meta.rho_train_max}]."
        )
    if meta.training_episodes_completed < 0 or meta.training_steps < 0:
        raise ValueError("Training episode and step counts must be non-negative.")
    if not (0.0 < meta.gamma <= 1.0):
        raise ValueError(f"Discount factor gamma must be in (0, 1], got {meta.gamma}.")
    if require_training_complete and not meta.training_complete:
        raise ValueError("Checkpoint is marked `training_complete=False`.")

    return meta


def default_metadata_path(model_path: str | Path) -> Path:
    """Resolve the companion metadata JSON path for a model checkpoint file."""
    path = Path(model_path)
    if path.stem in ("model", "checkpoint"):
        return path.with_name("metadata.json")
    return path.with_name(f"{path.stem}_metadata.json")


def _resolve_metadata_path(path: str | Path) -> Path:
    target = Path(path)
    if target.is_dir():
        return target / "metadata.json"
    if target.suffix != ".json":
        candidate = default_metadata_path(target)
        return candidate if candidate.exists() else target.with_name("metadata.json")
    return target


def load_metadata(
    path: str | Path,
    *,
    expected_obs_version: str = EXPECTED_OBSERVATION_VERSION,
    expected_action_version: str = EXPECTED_ACTION_VERSION,
    expected_env_version: str = EXPECTED_ENVIRONMENT_VERSION,
    require_training_complete: bool = False,
) -> CheckpointMetadata:
    """Read and validate a checkpoint metadata JSON file."""
    target = _resolve_metadata_path(path)
    with target.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    return validate_metadata(
        raw,
        expected_obs_version=expected_obs_version,
        expected_action_version=expected_action_version,
        expected_env_version=expected_env_version,
        require_training_complete=require_training_complete,
    )


def mark_checkpoint_complete(path: str | Path) -> Path:
    """Mark an existing checkpoint's metadata JSON as `training_complete=True`."""
    meta_path = _resolve_metadata_path(path)
    metadata = load_metadata(meta_path)
    metadata.training_complete = True
    validate_metadata(metadata)
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata.to_dict(), handle, indent=2)
        handle.write("\n")
    return meta_path


def save_checkpoint(
    agent: DQNAgent | MaskablePPOAgent | Any,
    model_path: str | Path,
    metadata: CheckpointMetadata,
    metadata_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Save an RL agent checkpoint and its validated companion metadata JSON."""
    saved_model_path = Path(agent.save(model_path))
    metadata.model_path = saved_model_path.as_posix()
    validate_metadata(metadata)

    resolved_meta_path = (
        Path(metadata_path)
        if metadata_path is not None
        else default_metadata_path(saved_model_path)
    )
    resolved_meta_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata.to_dict(), handle, indent=2)
        handle.write("\n")

    return saved_model_path, resolved_meta_path


def load_checkpoint(
    path: str | Path,
    *,
    env: gym.Env | None = None,
    mask_fn: Callable[[gym.Env], Any] | None = None,
    device: str = "auto",
    require_training_complete: bool = False,
) -> tuple[DQNAgent | MaskablePPOAgent | Any, CheckpointMetadata]:
    """Load and validate metadata, then restore a DQN, PPO, or Q-Learning checkpoint."""
    target = Path(path)
    metadata = load_metadata(
        target, require_training_complete=require_training_complete
    )
    model_file = Path(metadata.model_path)
    if not model_file.exists():
        meta_dir = target if target.is_dir() else target.parent
        if target.suffix in (".pt", ".zip", ".npz") and target.exists():
            model_file = target
        elif (meta_dir / model_file.name).exists():
            model_file = meta_dir / model_file.name

    if not model_file.exists():
        raise FileNotFoundError(
            f"Model file referenced by metadata does not exist: {model_file}"
        )

    if metadata.algorithm == "dqn":
        agent: Any = DQNAgent.load(model_file, device=device)
    elif metadata.algorithm == "ppo":
        agent = MaskablePPOAgent.load(
            model_file, env=env, mask_fn=mask_fn, device=device
        )
    elif metadata.algorithm == "q_learning":
        try:
            from medialloc.agents.q_learning import QLearningAgent
        except ImportError as exc:
            raise RuntimeError(
                "Member 3's `medialloc.agents.q_learning` module is required to load "
                "`q_learning` checkpoints."
            ) from exc
        agent = QLearningAgent.load(model_file)
    else:
        raise ValueError(f"Unsupported algorithm {metadata.algorithm!r}.")

    return agent, metadata
