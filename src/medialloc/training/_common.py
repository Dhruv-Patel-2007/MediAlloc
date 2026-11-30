"""Shared training, seeding, freeze-gate, and rollout helpers for MediAlloc."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
import re
import subprocess
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterable

import gymnasium as gym
import numpy as np
import yaml

from medialloc.agents._mask_utils import resolve_action_mask
from medialloc.config_loader import (
    ConfigError,
    get_package_root,
    load_environment_config,
    load_rewards_config,
    load_scenarios_config,
    resolve_config_path,
)

DEFAULT_TRAIN_BEDS: tuple[int, ...] = (8, 10, 12)
DEFAULT_RHO_BOUNDS: dict[str, tuple[float, float]] = {
    "A": (0.5, 1.3),
    "B": (0.5, 1.0),
}
DEFAULT_TRAINING_SEED_MIN = 0
DEFAULT_TRAINING_SEED_MAX = 99_999
DEFAULT_CALIBRATION_SEED_MIN = 300_000
DEFAULT_CALIBRATION_SEED_MAX = 399_999
CALIBRATION_ESTIMATOR_SEED = 340_001

DEFAULT_FREEZE_RECORD_PATH = "results/freeze_record.json"
DEFAULT_CALIBRATION_REPORT_PATH = "results/calibration_report.json"
DEFAULT_CALIBRATION_MANIFEST_PATH = "data/scenario_manifests/calibration_manifest.json"
DEFAULT_VALIDATION_MANIFEST_PATH = "data/scenario_manifests/validation_manifest.json"
DEFAULT_TEST_MANIFEST_PATH = "data/scenario_manifests/test_manifest.json"
DEFAULT_ENVIRONMENT_CONFIG_PATH = "configs/environment.yaml"
DEFAULT_SCENARIOS_CONFIG_PATH = "configs/scenarios.yaml"
DEFAULT_REWARDS_CONFIG_PATH = "configs/rewards.yaml"
DEFAULT_EXPERIMENTS_CONFIG_PATH = "configs/experiments.yaml"


@dataclass(frozen=True)
class ResolvedTrainingPaths:
    """Resolved file paths shared between the freeze gate and training entrypoints."""

    freeze_record_path: Path
    calibration_report_path: Path
    environment_config_path: Path
    rewards_config_path: Path
    scenarios_config_path: Path
    experiments_config_path: Path
    validation_manifest_path: Path
    test_manifest_path: Path
    calibration_manifest_path: Path | None = None


def _is_default_relpath(raw_path: str | Path | None, default_relpath: str) -> bool:
    """Return True when `raw_path` is None or matches `default_relpath` (not an override)."""
    if raw_path is None:
        return True
    raw_str = str(raw_path)
    if PureWindowsPath(raw_str).is_absolute() or PurePosixPath(raw_str).is_absolute():
        return False
    return raw_str.replace("\\", "/") == default_relpath


def _default_repo_root() -> Path:
    """Return the package/repository root when present, falling back to `Path.cwd()`."""
    pkg_root = get_package_root()
    if (pkg_root / "configs").is_dir() or (pkg_root / "src").is_dir():
        return pkg_root
    return Path.cwd()


def _resolve_config_artifact_path(
    filename: str,
    raw_path: str | Path | None,
    *,
    default_relpath: str,
    repo_root: Path | None = None,
) -> Path:
    """Resolve a YAML config path identically for training loaders and freeze hashing."""
    if repo_root is not None:
        target = default_relpath if raw_path is None else raw_path
        return _resolve_repo_path(target, repo_root)
    if _is_default_relpath(raw_path, default_relpath):
        try:
            return resolve_config_path(filename, None)
        except ConfigError:
            return _default_repo_root() / default_relpath
    assert raw_path is not None
    return Path(raw_path)


def _resolve_repo_or_override_path(
    raw_path: str | Path | None,
    *,
    default_relpath: str,
    repo_root: Path | None = None,
) -> Path:
    """Resolve a non-YAML artifact/manifest path, preserving explicit overrides."""
    if repo_root is not None:
        target = default_relpath if raw_path is None else raw_path
        return _resolve_repo_path(target, repo_root)
    if _is_default_relpath(raw_path, default_relpath):
        pkg_candidate = _default_repo_root() / default_relpath
        if pkg_candidate.exists():
            return pkg_candidate
        cwd_candidate = Path.cwd() / default_relpath
        if cwd_candidate.exists():
            return cwd_candidate
        return pkg_candidate
    assert raw_path is not None
    return Path(raw_path)


def resolve_training_paths(
    *,
    freeze_record_path: str | Path = DEFAULT_FREEZE_RECORD_PATH,
    calibration_report_path: str | Path | None = DEFAULT_CALIBRATION_REPORT_PATH,
    calibration_manifest_path: str | Path | None = None,
    environment_config_path: str | Path | None = None,
    rewards_config_path: str | Path | None = None,
    scenarios_config_path: str | Path | None = DEFAULT_SCENARIOS_CONFIG_PATH,
    experiments_config_path: str | Path | None = DEFAULT_EXPERIMENTS_CONFIG_PATH,
    validation_manifest_path: str | Path | None = DEFAULT_VALIDATION_MANIFEST_PATH,
    test_manifest_path: str | Path | None = DEFAULT_TEST_MANIFEST_PATH,
    config_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> ResolvedTrainingPaths:
    """Resolve all config, manifest, and freeze artifact paths once for both gate and training."""
    resolved_root = Path(repo_root) if repo_root is not None else None
    env_arg = environment_config_path
    rew_arg = rewards_config_path
    sc_arg = scenarios_config_path
    if config_dir is not None:
        cfg_dir_path = Path(config_dir)
        if env_arg is None or _is_default_relpath(env_arg, DEFAULT_ENVIRONMENT_CONFIG_PATH):
            env_arg = cfg_dir_path / "environment.yaml"
        if rew_arg is None or _is_default_relpath(rew_arg, DEFAULT_REWARDS_CONFIG_PATH):
            rew_arg = cfg_dir_path / "rewards.yaml"
        if sc_arg is None or _is_default_relpath(sc_arg, DEFAULT_SCENARIOS_CONFIG_PATH):
            sc_arg = cfg_dir_path / "scenarios.yaml"

    cal_report_resolved = _resolve_repo_or_override_path(
        calibration_report_path,
        default_relpath=DEFAULT_CALIBRATION_REPORT_PATH,
        repo_root=resolved_root,
    )
    cal_manifest_resolved = (
        _resolve_repo_or_override_path(
            calibration_manifest_path,
            default_relpath=DEFAULT_CALIBRATION_MANIFEST_PATH,
            repo_root=resolved_root,
        )
        if calibration_manifest_path is not None
        else None
    )

    return ResolvedTrainingPaths(
        freeze_record_path=_resolve_repo_or_override_path(
            freeze_record_path,
            default_relpath=DEFAULT_FREEZE_RECORD_PATH,
            repo_root=resolved_root,
        ),
        calibration_report_path=cal_report_resolved,
        calibration_manifest_path=cal_manifest_resolved,
        environment_config_path=_resolve_config_artifact_path(
            "environment.yaml",
            env_arg,
            default_relpath=DEFAULT_ENVIRONMENT_CONFIG_PATH,
            repo_root=resolved_root,
        ),
        rewards_config_path=_resolve_config_artifact_path(
            "rewards.yaml",
            rew_arg,
            default_relpath=DEFAULT_REWARDS_CONFIG_PATH,
            repo_root=resolved_root,
        ),
        scenarios_config_path=_resolve_config_artifact_path(
            "scenarios.yaml",
            sc_arg,
            default_relpath=DEFAULT_SCENARIOS_CONFIG_PATH,
            repo_root=resolved_root,
        ),
        experiments_config_path=_resolve_config_artifact_path(
            "experiments.yaml",
            experiments_config_path,
            default_relpath=DEFAULT_EXPERIMENTS_CONFIG_PATH,
            repo_root=resolved_root,
        ),
        validation_manifest_path=_resolve_repo_or_override_path(
            validation_manifest_path,
            default_relpath=DEFAULT_VALIDATION_MANIFEST_PATH,
            repo_root=resolved_root,
        ),
        test_manifest_path=_resolve_repo_or_override_path(
            test_manifest_path,
            default_relpath=DEFAULT_TEST_MANIFEST_PATH,
            repo_root=resolved_root,
        ),
    )


def load_training_seed_bounds(
    scenarios_config_path: str | Path = DEFAULT_SCENARIOS_CONFIG_PATH,
) -> tuple[int, int]:
    """Read `(training_seed_min, training_seed_max)` from `configs/scenarios.yaml` if present."""
    path = _resolve_config_artifact_path(
        "scenarios.yaml",
        scenarios_config_path,
        default_relpath=DEFAULT_SCENARIOS_CONFIG_PATH,
    )
    if not path.exists():
        return DEFAULT_TRAINING_SEED_MIN, DEFAULT_TRAINING_SEED_MAX
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    s_min = data.get("training_seed_min", DEFAULT_TRAINING_SEED_MIN)
    s_max = data.get("training_seed_max", DEFAULT_TRAINING_SEED_MAX)
    return int(s_min), int(s_max)


def load_calibration_seed_bounds(
    scenarios_config_path: str | Path = DEFAULT_SCENARIOS_CONFIG_PATH,
) -> tuple[int, int]:
    """Read `(calibration_seed_min, calibration_seed_max)` from `configs/scenarios.yaml` if present."""
    path = _resolve_config_artifact_path(
        "scenarios.yaml",
        scenarios_config_path,
        default_relpath=DEFAULT_SCENARIOS_CONFIG_PATH,
    )
    if not path.exists():
        return DEFAULT_CALIBRATION_SEED_MIN, DEFAULT_CALIBRATION_SEED_MAX
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    c_min = data.get("calibration_seed_min", DEFAULT_CALIBRATION_SEED_MIN)
    c_max = data.get("calibration_seed_max", DEFAULT_CALIBRATION_SEED_MAX)
    return int(c_min), int(c_max)


def build_training_seed_stream(
    *,
    training_run_seed: int,
    experiment: str,
    scenarios_config_path: str | Path = DEFAULT_SCENARIOS_CONFIG_PATH,
    validation_manifest_path: str | Path | None = None,
    test_manifest_path: str | Path | None = None,
    freeze_record_path: str | Path | None = None,
    calibration_report_path: str | Path | None = None,
) -> tuple[EpisodeSeedStream, int, int]:
    """Construct a tier-isolated training `EpisodeSeedStream` excluding manifest and calibration seeds."""
    resolved_sc = _resolve_config_artifact_path(
        "scenarios.yaml",
        scenarios_config_path,
        default_relpath=DEFAULT_SCENARIOS_CONFIG_PATH,
    )
    resolved_val = (
        _resolve_repo_or_override_path(
            validation_manifest_path,
            default_relpath=DEFAULT_VALIDATION_MANIFEST_PATH,
        )
        if validation_manifest_path is not None
        else None
    )
    resolved_test = (
        _resolve_repo_or_override_path(
            test_manifest_path,
            default_relpath=DEFAULT_TEST_MANIFEST_PATH,
        )
        if test_manifest_path is not None
        else None
    )
    resolved_freeze = (
        _resolve_repo_or_override_path(
            freeze_record_path,
            default_relpath=DEFAULT_FREEZE_RECORD_PATH,
        )
        if freeze_record_path is not None
        else None
    )
    resolved_cal = (
        _resolve_repo_or_override_path(
            calibration_report_path,
            default_relpath=DEFAULT_CALIBRATION_REPORT_PATH,
        )
        if calibration_report_path is not None
        else None
    )
    seed_min, seed_max = load_training_seed_bounds(resolved_sc)
    cal_min, cal_max = load_calibration_seed_bounds(resolved_sc)
    if seed_min <= cal_max and cal_min <= seed_max:
        raise ValueError(
            f"Training seed range [{seed_min}, {seed_max}] overlaps "
            f"calibration seed range [{cal_min}, {cal_max}]."
        )
    excluded = (
        collect_manifest_seeds(resolved_val, resolved_test)
        | collect_calibration_seeds(resolved_freeze, resolved_cal)
        | {CALIBRATION_ESTIMATOR_SEED}
    )
    stream = EpisodeSeedStream(
        training_run_seed=training_run_seed,
        experiment=experiment,
        seed_min=seed_min,
        seed_max=seed_max,
        excluded_seeds=excluded,
    )
    return stream, seed_min, seed_max


def load_manifest_id(manifest_path: str | Path | None, default: str) -> str:
    """Read `"manifest_id"` from a manifest JSON object if available."""
    if manifest_path is None:
        return default
    path = Path(manifest_path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        manifest_id = payload.get("manifest_id")
        if isinstance(manifest_id, str) and manifest_id.strip():
            return manifest_id
    return default


def collect_manifest_seeds(*manifest_paths: str | Path | None) -> set[int]:
    """Collect all scenario seeds present across one or more manifest JSON files."""
    seeds: set[int] = set()
    for m_path in manifest_paths:
        if m_path is None:
            continue
        path = Path(m_path)
        if not path.exists():
            continue
        for item in load_scenario_manifest(path):
            raw_seed = item.get("seed", item.get("scenario_seed"))
            if raw_seed is not None and type(raw_seed) is not bool:
                seeds.add(int(raw_seed))
    return seeds


def resolve_validation_manifest_for_scenarios(
    val_scenarios: list[dict[str, Any] | int] | None,
    val_manifest_path: Path,
) -> Path | None:
    """Return `val_manifest_path` when `val_scenarios` come from that manifest."""
    if not val_scenarios or not val_manifest_path.exists():
        return None
    manifest_seeds = collect_manifest_seeds(val_manifest_path)
    scenario_seeds = {
        int(s)
        for s in (
            item if isinstance(item, (int, np.integer)) else item.get("seed", item.get("scenario_seed"))
            for item in val_scenarios
        )
        if s is not None and type(s) is not bool
    }
    if scenario_seeds and scenario_seeds.issubset(manifest_seeds):
        return val_manifest_path
    return None


def collect_calibration_seeds(*report_paths: str | Path | None) -> set[int]:
    """Collect any calibration seeds recorded in calibration or freeze JSON artifacts."""
    seeds: set[int] = set()
    for r_path in report_paths:
        if r_path is None:
            continue
        path = Path(r_path)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            continue
        for key in ("calibration_seeds", "seeds"):
            raw = payload.get(key)
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, int) and type(item) is not bool:
                        seeds.add(item)
    return seeds


def export_training_seed_inventory(
    seeds: Iterable[int],
    output_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write an auditable JSON inventory of drawn training-episode seeds."""
    seed_list = [int(s) for s in seeds]
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "count": len(seed_list),
        "unique_count": len(set(seed_list)),
        "min_seed": min(seed_list) if seed_list else None,
        "max_seed": max(seed_list) if seed_list else None,
        "seeds": seed_list,
    }
    if metadata:
        payload["metadata"] = metadata
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return out_path


def collect_training_seeds_from_logs(log_dir: str | Path) -> list[int]:
    """Aggregate all unique training-episode seeds from JSON inventories or episode CSVs."""
    root = Path(log_dir)
    if not root.exists():
        return []
    seeds: set[int] = set()
    for inv_path in sorted(root.rglob("*_seed_inventory.json")):
        with inv_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        for s in payload.get("seeds", []):
            if isinstance(s, int) and type(s) is not bool:
                seeds.add(s)
    if not seeds:
        for csv_path in sorted(root.rglob("*_episodes.csv")):
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    raw = row.get("seed")
                    if raw not in (None, ""):
                        seeds.add(int(raw))
    return sorted(seeds)


_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_PRIORITY_CLASSES: tuple[str, ...] = ("critical", "urgent", "standard")
_ARTIFACT_HASH_PATH_MAP: dict[str, str] = {
    "validation_manifest_sha256": DEFAULT_VALIDATION_MANIFEST_PATH,
    "test_manifest_sha256": DEFAULT_TEST_MANIFEST_PATH,
    "environment_config_sha256": DEFAULT_ENVIRONMENT_CONFIG_PATH,
    "scenarios_config_sha256": DEFAULT_SCENARIOS_CONFIG_PATH,
    "rewards_config_sha256": DEFAULT_REWARDS_CONFIG_PATH,
    "experiments_config_sha256": DEFAULT_EXPERIMENTS_CONFIG_PATH,
}


def _sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file_sha256(path: Path, expected_hash: str, label: str) -> None:
    """Verify exact raw-byte SHA-256 digest of a file."""
    raw_digest = _sha256_file(path)
    if raw_digest != expected_hash:
        raise ValueError(
            f"Mandatory Freeze Gate failed: SHA-256 mismatch for `{label}` (`{path}`) "
            f"(expected {expected_hash}, got {raw_digest})."
        )


def _normalize_repo_relpath(raw_path: str) -> Path:
    """Normalize a freeze-record path string (preserves absolute paths; converts relative separators)."""
    if PureWindowsPath(raw_path).is_absolute() or PurePosixPath(raw_path).is_absolute():
        return Path(raw_path)
    parts = [part for part in raw_path.replace("\\", "/").split("/") if part]
    return Path(*parts) if parts else Path(".")


def _resolve_repo_path(raw_path: str | Path, repo_root: Path) -> Path:
    """Use absolute paths directly; resolve relative paths against `repo_root`."""
    raw_str = str(raw_path)
    if PureWindowsPath(raw_str).is_absolute() or PurePosixPath(raw_str).is_absolute():
        return Path(raw_path)
    if isinstance(raw_path, Path):
        return raw_path if raw_path.is_absolute() else repo_root / raw_path
    normalized = _normalize_repo_relpath(raw_path)
    return normalized if normalized.is_absolute() else repo_root / normalized


def _validate_class_float_map(
    mapping: Any,
    label: str,
    *,
    positive: bool = True,
) -> dict[str, float]:
    """Validate a `{critical, urgent, standard}` numeric mapping."""
    if not isinstance(mapping, dict):
        raise ValueError(f"Mandatory Freeze Gate failed: `{label}` must be a mapping.")
    parsed: dict[str, float] = {}
    for cls_name in _REQUIRED_PRIORITY_CLASSES:
        if cls_name not in mapping:
            raise ValueError(
                f"Mandatory Freeze Gate failed: `{label}` missing class `{cls_name}`."
            )
        raw_val = mapping[cls_name]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(
                f"Mandatory Freeze Gate failed: `{label}.{cls_name}` must be numeric."
            )
        val = float(raw_val)
        if not math.isfinite(val) or (positive and val <= 0.0):
            raise ValueError(
                f"Mandatory Freeze Gate failed: `{label}.{cls_name}` must be finite and positive."
            )
        parsed[cls_name] = val
    return parsed


def _verify_git_commit_exists(commit_sha: str, repo_root: Path) -> None:
    """Verify `commit_sha` exists in git history when running inside a git repository."""
    if not (repo_root / ".git").exists():
        return
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"{commit_sha}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return
    if proc.returncode != 0:
        raise ValueError(
            "Mandatory Freeze Gate failed: `frozen_integration_commit_sha` "
            f"{commit_sha!r} does not resolve to a valid git commit in `{repo_root}`."
        )


def _validate_freeze_record_contents(
    record: dict[str, Any],
    *,
    freeze_path: Path,
    repo_root: Path | None = None,
    calibration_report_path: str | Path | None = None,
    calibration_manifest_path: str | Path | None = None,
    environment_config_path: str | Path | None = None,
    rewards_config_path: str | Path | None = None,
    scenarios_config_path: str | Path | None = None,
    experiments_config_path: str | Path | None = None,
    validation_manifest_path: str | Path | None = None,
    test_manifest_path: str | Path | None = None,
    config_dir: str | Path | None = None,
    verify_git_commit: bool = True,
) -> dict[str, Any]:
    """Validate freeze certification, commit SHA, calibration parity, config parity, and SHA-256 hashes."""
    if not isinstance(record, dict):
        raise ValueError("Mandatory Freeze Gate failed: freeze record must be a JSON object.")

    if record.get("freeze_certified") is not True:
        raise ValueError(
            "Mandatory Freeze Gate failed: `freeze_certified` must be strictly `true`."
        )

    commit_sha = record.get("frozen_integration_commit_sha")
    if not isinstance(commit_sha, str) or not _SHA1_RE.match(commit_sha):
        raise ValueError(
            "Mandatory Freeze Gate failed: `frozen_integration_commit_sha` must be a 40-char hex SHA-1."
        )

    base_root = repo_root if repo_root is not None else _default_repo_root()
    if verify_git_commit:
        _verify_git_commit_exists(commit_sha, base_root)

    isolation = record.get("seed_isolation")
    if not isinstance(isolation, dict) or isolation.get("fully_isolated") is not True:
        raise ValueError(
            "Mandatory Freeze Gate failed: `seed_isolation.fully_isolated` must be `true`."
        )

    e_s_raw = record.get("E_S_rounded")
    if isinstance(e_s_raw, bool) or not isinstance(e_s_raw, (int, float)) or not math.isfinite(float(e_s_raw)) or float(e_s_raw) <= 0.0:
        raise ValueError("Mandatory Freeze Gate failed: `E_S_rounded` must be a positive finite float.")
    freeze_e_s = float(e_s_raw)

    env_params = record.get("environment_parameters")
    if not isinstance(env_params, dict):
        raise ValueError("Mandatory Freeze Gate failed: missing `environment_parameters` object.")
    freeze_p0 = _validate_class_float_map(env_params.get("p0_k"), "environment_parameters.p0_k")
    freeze_thaz = _validate_class_float_map(env_params.get("T_haz_k"), "environment_parameters.T_haz_k")

    cal_results = record.get("calibration_results")
    if not isinstance(cal_results, dict) or not (cal_results.get("acceptance") or {}).get("passed") is True:
        raise ValueError(
            "Mandatory Freeze Gate failed: `calibration_results.acceptance.passed` must be `true`."
        )

    # Validate source_hashes (never silently skip missing files)
    source_hashes = record.get("source_hashes")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise ValueError("Mandatory Freeze Gate failed: missing non-empty `source_hashes` mapping.")
    for rel_path_str, expected_hash in source_hashes.items():
        if not isinstance(expected_hash, str) or not _SHA256_RE.match(expected_hash):
            raise ValueError(
                f"Mandatory Freeze Gate failed: invalid SHA-256 hex for source `{rel_path_str}`."
            )
        candidate = _resolve_repo_path(rel_path_str, base_root)
        if not candidate.exists():
            raise FileNotFoundError(
                f"Mandatory Freeze Gate failed: required source file `{rel_path_str}` (`{candidate}`) not found."
            )
        _verify_file_sha256(candidate, expected_hash, rel_path_str)

    # Validate artifact_hashes (never silently skip missing or unmapped artifacts)
    artifact_hashes = record.get("artifact_hashes")
    if not isinstance(artifact_hashes, dict) or not artifact_hashes:
        raise ValueError("Mandatory Freeze Gate failed: missing non-empty `artifact_hashes` mapping.")
    for key, expected_hash in artifact_hashes.items():
        if not isinstance(expected_hash, str) or not _SHA256_RE.match(expected_hash):
            raise ValueError(
                f"Mandatory Freeze Gate failed: invalid SHA-256 hex for artifact `{key}`."
            )

    env_override = environment_config_path
    rew_override = rewards_config_path
    sc_override = scenarios_config_path
    if config_dir is not None:
        cfg_dir_path = Path(config_dir)
        if env_override is None:
            env_override = cfg_dir_path / "environment.yaml"
        if rew_override is None:
            rew_override = cfg_dir_path / "rewards.yaml"
        if sc_override is None:
            sc_override = cfg_dir_path / "scenarios.yaml"

    raw_cal_report = (
        _resolve_repo_or_override_path(
            calibration_report_path,
            default_relpath=DEFAULT_CALIBRATION_REPORT_PATH,
            repo_root=repo_root,
        )
        if calibration_report_path is not None
        else _resolve_repo_path(
            str(record.get("calibration_report_path", DEFAULT_CALIBRATION_REPORT_PATH)),
            base_root,
        )
    )
    raw_cal_manifest = (
        _resolve_repo_or_override_path(
            calibration_manifest_path,
            default_relpath=DEFAULT_CALIBRATION_MANIFEST_PATH,
            repo_root=repo_root,
        )
        if calibration_manifest_path is not None
        else _resolve_repo_path(
            str(record.get("calibration_manifest_path", DEFAULT_CALIBRATION_MANIFEST_PATH)),
            base_root,
        )
    )
    env_cfg_path = _resolve_config_artifact_path(
        "environment.yaml",
        env_override,
        default_relpath=DEFAULT_ENVIRONMENT_CONFIG_PATH,
        repo_root=repo_root,
    )

    artifact_paths: dict[str, Path] = {
        "validation_manifest_sha256": _resolve_repo_or_override_path(
            validation_manifest_path,
            default_relpath=DEFAULT_VALIDATION_MANIFEST_PATH,
            repo_root=repo_root,
        ),
        "test_manifest_sha256": _resolve_repo_or_override_path(
            test_manifest_path,
            default_relpath=DEFAULT_TEST_MANIFEST_PATH,
            repo_root=repo_root,
        ),
        "environment_config_sha256": env_cfg_path,
        "scenarios_config_sha256": _resolve_config_artifact_path(
            "scenarios.yaml",
            sc_override,
            default_relpath=DEFAULT_SCENARIOS_CONFIG_PATH,
            repo_root=repo_root,
        ),
        "rewards_config_sha256": _resolve_config_artifact_path(
            "rewards.yaml",
            rew_override,
            default_relpath=DEFAULT_REWARDS_CONFIG_PATH,
            repo_root=repo_root,
        ),
        "experiments_config_sha256": _resolve_config_artifact_path(
            "experiments.yaml",
            experiments_config_path,
            default_relpath=DEFAULT_EXPERIMENTS_CONFIG_PATH,
            repo_root=repo_root,
        ),
        "calibration_report_sha256": raw_cal_report,
        "calibration_manifest_sha256": raw_cal_manifest,
    }

    for key, expected_hash in artifact_hashes.items():
        target = artifact_paths.get(key)
        if target is None:
            raise ValueError(
                f"Mandatory Freeze Gate failed: unrecognized artifact hash key `{key}`."
            )
        if not target.exists():
            raise FileNotFoundError(
                f"Mandatory Freeze Gate failed: required artifact `{key}` (`{target}`) not found."
            )
        _verify_file_sha256(target, expected_hash, key)

    # Validate calibration_report.json parity
    if not raw_cal_report.exists():
        raise FileNotFoundError(
            f"Mandatory Freeze Gate failed: required calibration report `{raw_cal_report}` not found."
        )
    with raw_cal_report.open("r", encoding="utf-8") as handle:
        cal_report = json.load(handle)
    if cal_report.get("status") != "passed" or (cal_report.get("acceptance") or {}).get("passed") is not True:
        raise ValueError(
            f"Mandatory Freeze Gate failed: calibration report `{raw_cal_report}` did not pass acceptance."
        )
    if cal_report.get("calibration_manifest_id") != record.get("calibration_manifest_id"):
        raise ValueError(
            "Mandatory Freeze Gate failed: `calibration_manifest_id` mismatch between freeze record and calibration report."
        )
    if cal_report.get("calibration_seeds") != record.get("calibration_seeds"):
        raise ValueError(
            "Mandatory Freeze Gate failed: `calibration_seeds` mismatch between freeze record and calibration report."
        )
    cal_params = cal_report.get("parameters") or {}
    cal_e_s = cal_params.get("E_S_rounded")
    if cal_e_s is None or not math.isclose(freeze_e_s, float(cal_e_s), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Mandatory Freeze Gate failed: `E_S_rounded` mismatch (freeze={freeze_e_s}, report={cal_e_s})."
        )
    cal_p0 = _validate_class_float_map(cal_params.get("calibrated_p0_k"), "calibration_report.parameters.calibrated_p0_k")
    cal_thaz = _validate_class_float_map(cal_params.get("T_haz_k"), "calibration_report.parameters.T_haz_k")
    for cls_name in _REQUIRED_PRIORITY_CLASSES:
        if not math.isclose(freeze_p0[cls_name], cal_p0[cls_name], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Mandatory Freeze Gate failed: calibrated `p0_k.{cls_name}` mismatch "
                f"(freeze={freeze_p0[cls_name]}, report={cal_p0[cls_name]})."
            )
        if not math.isclose(freeze_thaz[cls_name], cal_thaz[cls_name], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Mandatory Freeze Gate failed: `T_haz_k.{cls_name}` mismatch "
                f"(freeze={freeze_thaz[cls_name]}, report={cal_thaz[cls_name]})."
            )

    # Validate calibration_manifest.json parity
    if not raw_cal_manifest.exists():
        raise FileNotFoundError(
            f"Mandatory Freeze Gate failed: required calibration manifest `{raw_cal_manifest}` not found."
        )
    with raw_cal_manifest.open("r", encoding="utf-8") as handle:
        cal_manifest = json.load(handle)
    if cal_manifest.get("manifest_id") != record.get("calibration_manifest_id"):
        raise ValueError(
            "Mandatory Freeze Gate failed: `calibration_manifest_id` mismatch with calibration manifest."
        )
    manifest_seeds = [int(sc["scenario_seed"]) for sc in cal_manifest.get("scenarios", [])]
    record_seeds = [int(s) for s in (record.get("calibration_seeds") or [])]
    if manifest_seeds != record_seeds:
        raise ValueError(
            "Mandatory Freeze Gate failed: `calibration_seeds` do not match calibration manifest scenarios."
        )

    # Validate non-calibrated T_haz_k parity with environment.yaml when present or required
    if (environment_config_path is not None or "environment_config_sha256" in artifact_hashes) and not env_cfg_path.exists():
        raise FileNotFoundError(
            f"Mandatory Freeze Gate failed: required environment config `{env_cfg_path}` not found."
        )
    if env_cfg_path.exists():
        with env_cfg_path.open("r", encoding="utf-8") as handle:
            env_yaml = yaml.safe_load(handle) or {}
        if "T_haz_k" in env_yaml and isinstance(env_yaml["T_haz_k"], dict):
            yaml_thaz = _validate_class_float_map(env_yaml["T_haz_k"], "environment.yaml.T_haz_k")
            for cls_name in _REQUIRED_PRIORITY_CLASSES:
                if not math.isclose(freeze_thaz[cls_name], yaml_thaz[cls_name], rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(
                        f"Mandatory Freeze Gate failed: `T_haz_k.{cls_name}` mismatch with `{env_cfg_path}`."
                    )

    return record


def ensure_freeze_gate(
    freeze_record_path: str | Path = DEFAULT_FREEZE_RECORD_PATH,
    allow_unfrozen: bool = False,
    *,
    is_smoke_test: bool = False,
    calibration_report_path: str | Path | None = None,
    calibration_manifest_path: str | Path | None = None,
    environment_config_path: str | Path | None = None,
    rewards_config_path: str | Path | None = None,
    scenarios_config_path: str | Path | None = None,
    experiments_config_path: str | Path | None = None,
    validation_manifest_path: str | Path | None = None,
    test_manifest_path: str | Path | None = None,
    config_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    verify_git_commit: bool = True,
) -> dict[str, Any] | None:
    """Enforce the Phase 3 Mandatory Freeze Gate before RL training.

    Validates `freeze_certified = true`, commit SHA, seed isolation, calibrated
    parameters (`p0_k`, `T_haz_k`, `E_S_rounded`), calibration report/manifest parity,
    and SHA-256 hashes. `allow_unfrozen=True` is restricted to smoke tests only.
    """
    if allow_unfrozen and not is_smoke_test:
        raise ValueError(
            "Mandatory Freeze Gate blocked training: `--allow-unfrozen` / `allow_unfrozen=True` "
            "is restricted to smoke tests only and cannot be used for full-scale training."
        )

    if allow_unfrozen and is_smoke_test:
        return None

    resolved_root = Path(repo_root) if repo_root is not None else None
    path = _resolve_repo_or_override_path(
        freeze_record_path,
        default_relpath=DEFAULT_FREEZE_RECORD_PATH,
        repo_root=resolved_root,
    )
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        return _validate_freeze_record_contents(
            record,
            freeze_path=path,
            repo_root=resolved_root,
            calibration_report_path=calibration_report_path,
            calibration_manifest_path=calibration_manifest_path,
            environment_config_path=environment_config_path,
            rewards_config_path=rewards_config_path,
            scenarios_config_path=scenarios_config_path,
            experiments_config_path=experiments_config_path,
            validation_manifest_path=validation_manifest_path,
            test_manifest_path=test_manifest_path,
            config_dir=config_dir,
            verify_git_commit=verify_git_commit,
        )

    raise FileNotFoundError(
        f"Mandatory Freeze Gate blocked training: `{path}` not found. "
        "Wait for Member 1 & Member 2 to commit `results/freeze_record.json`, "
        "or pass `allow_unfrozen=True` with smoke-test mode for mock smoke tests."
    )


class EpisodeSeedStream:
    """Deterministic `SeedSequence`-backed sampler for randomized training episodes."""

    def __init__(
        self,
        training_run_seed: int,
        experiment: str = "A",
        bed_choices: tuple[int, ...] = DEFAULT_TRAIN_BEDS,
        seed_min: int = DEFAULT_TRAINING_SEED_MIN,
        seed_max: int = DEFAULT_TRAINING_SEED_MAX,
        excluded_seeds: Iterable[int] | None = None,
    ) -> None:
        if experiment not in DEFAULT_RHO_BOUNDS:
            raise ValueError(f"Unsupported experiment {experiment!r}; expected 'A' or 'B'.")
        if seed_min < 0 or seed_max < seed_min:
            raise ValueError(f"Invalid training seed range [{seed_min}, {seed_max}].")
        self.training_run_seed = int(training_run_seed)
        self.experiment = experiment
        self.bed_choices = tuple(int(b) for b in bed_choices)
        self.seed_min = int(seed_min)
        self.seed_max = int(seed_max)
        self.excluded_seeds = {int(s) for s in excluded_seeds} if excluded_seeds else set()
        self.rho_min, self.rho_max = DEFAULT_RHO_BOUNDS[experiment]
        self._seed_sequence = np.random.SeedSequence(self.training_run_seed)
        seed_child, param_child = self._seed_sequence.spawn(2)
        self._seed_rng = np.random.default_rng(seed_child)
        self._rng = np.random.default_rng(param_child)
        self._used_seeds: set[int] = set()
        self.drawn_seeds: list[int] = []

    def next_episode_spec(self) -> dict[str, Any]:
        """Sample a fresh `(episode_seed, bed_capacity, rho)` tuple strictly in training tier."""
        episode_seed = None
        for _ in range(10_000):
            candidate = int(self._seed_rng.integers(self.seed_min, self.seed_max + 1))
            if candidate not in self.excluded_seeds and candidate not in self._used_seeds:
                episode_seed = candidate
                break
        if episode_seed is None:
            raise RuntimeError(
                f"Failed to draw a unique disjoint training seed in [{self.seed_min}, {self.seed_max}]."
            )

        self._used_seeds.add(episode_seed)
        self.drawn_seeds.append(episode_seed)
        bed_capacity = int(self._rng.choice(self.bed_choices))
        rho = float(self._rng.uniform(self.rho_min, self.rho_max))
        return {
            "seed": episode_seed,
            "bed_capacity": bed_capacity,
            "rho": rho,
        }


def reset_with_optional_options(
    env: gym.Env,
    seed: int | None = None,
    options: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Call `env.reset(seed=..., options=...)`, falling back cleanly if `options` is unused."""
    if options is None:
        return env.reset(seed=seed)
    supports_options = False
    try:
        sig = inspect.signature(env.reset)
        supports_options = "options" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        supports_options = False

    if supports_options:
        return env.reset(seed=seed, options=options)
    return env.reset(seed=seed)


def call_env_factory(factory: Callable[..., gym.Env], **kwargs: Any) -> gym.Env:
    """Invoke `factory`, passing only kwargs accepted by its signature."""
    filtered = {k: v for k, v in kwargs.items() if v is not None}
    try:
        sig = inspect.signature(factory)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return factory(**filtered)
        accepted = {k: v for k, v in filtered.items() if k in sig.parameters}
        return factory(**accepted)
    except (TypeError, ValueError):
        return factory()


def resolve_env_factory(
    env_factory: Callable[..., gym.Env] | None = None,
    *,
    reward_id: str = "R1",
    E_S_rounded_override: float | None = None,
    manifest_path: str | Path | None = None,
    config_dir: str | Path | None = None,
    environment_config_path: str | Path | None = None,
    rewards_config_path: str | Path | None = None,
    scenarios_config_path: str | Path | None = None,
    seed_role: str | None = None,
) -> Callable[..., gym.Env]:
    """Return `env_factory` or lazily resolve Member 1's environment factory."""
    if env_factory is not None:
        return env_factory

    try:
        env_mod = __import__("medialloc.environment", fromlist=["*"])
    except ImportError as exc:
        raise RuntimeError(
            "Member 1's `medialloc.environment` module is not available yet. "
            "Pass an explicit `env_factory` for mock/unit tests, or merge `main` first."
        ) from exc

    for attr in ("make_env", "create_env", "ICUEnvironment", "ICUEnv", "MediAllocEnv"):
        candidate = getattr(env_mod, attr, None)
        if callable(candidate):
            def _factory(**kwargs: Any) -> gym.Env:
                defaults: dict[str, Any] = {
                    "reward_id": reward_id,
                    "E_S_rounded_override": E_S_rounded_override,
                    "manifest_path": manifest_path,
                    "config_dir": str(config_dir) if config_dir is not None else None,
                    "seed_role": seed_role,
                }
                if config_dir is None:
                    if environment_config_path is not None and "env_config" not in kwargs:
                        defaults["env_config"] = load_environment_config(Path(environment_config_path))
                    if rewards_config_path is not None and "rewards_config" not in kwargs:
                        defaults["rewards_config"] = load_rewards_config(Path(rewards_config_path))
                    if scenarios_config_path is not None and "scenarios_config" not in kwargs:
                        defaults["scenarios_config"] = load_scenarios_config(Path(scenarios_config_path))
                return call_env_factory(candidate, **{**defaults, **kwargs})

            return _factory

    raise RuntimeError(
        "`medialloc.environment` was imported, but none of "
        "`make_env`, `create_env`, `ICUEnvironment`, `ICUEnv`, or `MediAllocEnv` was found."
    )


def load_scenario_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load validation or test scenarios from a JSON manifest."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get("scenarios"), list):
        return [dict(item) for item in payload["scenarios"]]
    raise ValueError(
        f"Manifest `{path}` must be a JSON list or an object with a `scenarios` list."
    )


def _extract_scenario_seed(item: dict[str, Any]) -> int:
    raw_seed = item.get("seed", item.get("scenario_seed"))
    if raw_seed is None or isinstance(raw_seed, (bool, np.bool_)):
        raise ValueError(f"Manifest scenario missing valid integer seed: {item!r}")
    return int(raw_seed)


def resolve_eval_scenarios(
    scenarios: Iterable[dict[str, Any] | int] | None = None,
    manifest_path: str | Path | None = None,
    unseen_seeds: Iterable[int] | None = None,
) -> list[dict[str, Any] | int]:
    """Resolve evaluation scenarios from explicit scenarios, manifest JSON, or seeds."""
    if scenarios is not None:
        return list(scenarios)
    if manifest_path is not None:
        manifest_scenarios = load_scenario_manifest(manifest_path)
        if unseen_seeds is not None:
            requested: list[int] = []
            for raw_seed in unseen_seeds:
                if isinstance(raw_seed, (bool, np.bool_)) or not isinstance(
                    raw_seed, (int, np.integer)
                ):
                    raise ValueError(
                        f"unseen_seeds must contain integers, got {raw_seed!r}."
                    )
                requested.append(int(raw_seed))
            by_seed = {_extract_scenario_seed(sc): sc for sc in manifest_scenarios}
            missing = [s for s in requested if s not in by_seed]
            if missing:
                raise ValueError(
                    f"Requested seeds {missing} were not found in manifest `{manifest_path}`."
                )
            return [by_seed[s] for s in requested]
        return manifest_scenarios
    if unseen_seeds is not None:
        resolved: list[dict[str, Any] | int] = []
        for raw_seed in unseen_seeds:
            if isinstance(raw_seed, (bool, np.bool_)) or not isinstance(
                raw_seed, (int, np.integer)
            ):
                raise ValueError(
                    f"unseen_seeds must contain integers, got {raw_seed!r}."
                )
            resolved.append(int(raw_seed))
        return resolved
    raise ValueError(
        "Provide `scenarios`, `manifest_path`, or `unseen_seeds` for evaluation."
    )


def write_eval_json(summary: dict[str, Any], output_json: str | Path | None) -> None:
    """Write an evaluation summary dict to disk when `output_json` is given."""
    if output_json is None:
        return
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


def append_csv_row(csv_path: str | Path, row: dict[str, Any]) -> None:
    """Append a single flat dictionary row to a CSV log, writing headers if new."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def run_episode(
    env: gym.Env,
    policy_fn: Callable[[np.ndarray, np.ndarray], int],
    *,
    seed: int | None = None,
    options: dict[str, Any] | None = None,
    on_step: Callable[[np.ndarray, int, float, np.ndarray, bool, np.ndarray, dict[str, Any]], None]
    | None = None,
) -> dict[str, Any]:
    """Execute one full episode with strict action-mask resolution and timing."""
    start = time.perf_counter()
    obs, info = reset_with_optional_options(env, seed=seed, options=options)
    obs = np.asarray(obs, dtype=np.float32)

    episode_return = 0.0
    steps = 0
    admission_steps = 0
    wait_steps = 0
    done = False
    final_info: dict[str, Any] = dict(info)

    while not done:
        mask = resolve_action_mask(env, info=final_info)
        action = int(policy_fn(obs, mask))
        if not mask[action]:
            raise ValueError(f"Policy selected invalid action {action} under mask {mask}.")

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        is_terminated = bool(terminated)
        done = bool(is_terminated or truncated)
        next_info_dict = dict(next_info)
        next_mask = resolve_action_mask(env, info=next_info_dict)

        if on_step is not None:
            # Pass `is_terminated` (not `truncated`) so value-based agents still bootstrap on horizon truncation.
            on_step(obs, action, float(reward), next_obs, is_terminated, next_mask, next_info_dict)

        episode_return += float(reward)
        steps += 1
        if action == 3:
            wait_steps += 1
        else:
            admission_steps += 1
        obs = next_obs
        final_info = next_info_dict

    wall_time_sec = time.perf_counter() - start
    summary: dict[str, Any] = {
        "seed": seed,
        "episode_return": episode_return,
        "steps": steps,
        "admission_steps": admission_steps,
        "wait_steps": wait_steps,
        "wall_time_sec": wall_time_sec,
        "ms_per_step": (wall_time_sec * 1000.0 / steps) if steps > 0 else 0.0,
    }
    for key in (
        "war",
        "adverse_rate",
        "sla_critical",
        "sla_urgent",
        "sla_standard",
        "mean_wait",
        "p95_wait",
        "bed_utilization",
        "cohort_counts",
    ):
        if key in final_info:
            summary[key] = final_info[key]
    return summary


_CLASS_WEIGHTS_BY_INT: dict[int, float] = {0: 3.0, 1: 2.0, 2: 1.0}
_SLA_CLASS_NAMES: tuple[tuple[int, str], ...] = (
    (0, "critical"),
    (1, "urgent"),
    (2, "standard"),
)


def _lookup_class_count(mapping: dict[Any, Any], class_idx: int) -> int:
    return int(mapping.get(class_idx, mapping.get(str(class_idx), 0)))


def _pool_cohort_counts_from_episodes(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pool M1 `cohort_counts` across evaluation episodes into cohort WAR and per-class SLA."""
    if not records or not all(isinstance(r.get("cohort_counts"), dict) for r in records):
        return None

    total_arrivals = 0
    adverse_totals = {0: 0, 1: 0, 2: 0}
    adherent_totals = {0: 0, 1: 0, 2: 0}
    breached_totals = {0: 0, 1: 0, 2: 0}
    censored_totals = {0: 0, 1: 0, 2: 0}

    for rec in records:
        counts = rec["cohort_counts"]
        total_arrivals += int(counts.get("measured_arrivals", 0))
        adv = counts.get("adverse_by_class", {})
        adh = counts.get("adherent_by_class", {})
        bre = counts.get("breached_by_class", {})
        cen = counts.get("right_censored_by_class", {})
        for cls_idx, _ in _SLA_CLASS_NAMES:
            adverse_totals[cls_idx] += _lookup_class_count(adv, cls_idx)
            adherent_totals[cls_idx] += _lookup_class_count(adh, cls_idx)
            breached_totals[cls_idx] += _lookup_class_count(bre, cls_idx)
            censored_totals[cls_idx] += _lookup_class_count(cen, cls_idx)

    pooled_war = (
        float(sum(_CLASS_WEIGHTS_BY_INT[c] * adverse_totals[c] for c in (0, 1, 2)) / total_arrivals)
        if total_arrivals > 0
        else 0.0
    )
    pooled_sla: dict[str, float] = {}
    for cls_idx, cls_name in _SLA_CLASS_NAMES:
        denom = adherent_totals[cls_idx] + breached_totals[cls_idx]
        pooled_sla[cls_name] = float(adherent_totals[cls_idx] / denom) if denom > 0 else 1.0

    return {
        "n_measured_arrivals": total_arrivals,
        "pooled_war": pooled_war,
        "pooled_sla": pooled_sla,
        "cohort_counts": {
            "measured_arrivals": total_arrivals,
            "adverse_by_class": adverse_totals,
            "adherent_by_class": adherent_totals,
            "breached_by_class": breached_totals,
            "right_censored_by_class": censored_totals,
        },
    }


def extract_sla_fractions(summary: dict[str, Any]) -> dict[str, float] | None:
    """Return per-class SLA adherence fractions in `[0.0, 1.0]` when available."""
    pooled = summary.get("pooled_sla")
    if isinstance(pooled, dict) and all(k in pooled for _, k in _SLA_CLASS_NAMES):
        vals = {k: float(pooled[k]) for _, k in _SLA_CLASS_NAMES}
        if any(v > 1.0 for v in vals.values()):
            vals = {k: v / 100.0 for k, v in vals.items()}
        return vals

    keys = ("mean_sla_critical", "mean_sla_urgent", "mean_sla_standard")
    if all(k in summary for k in keys):
        vals = {
            "critical": float(summary["mean_sla_critical"]),
            "urgent": float(summary["mean_sla_urgent"]),
            "standard": float(summary["mean_sla_standard"]),
        }
        if any(v > 1.0 for v in vals.values()):
            vals = {k: v / 100.0 for k, v in vals.items()}
        return vals
    return None


def fixed_priority_select_fallback(action_mask: np.ndarray) -> int:
    """Select Fixed Priority valid action (`0 -> 1 -> 2 -> 3`), delegating to M2 when present."""
    try:
        from medialloc.baselines.fixed_priority import fixed_priority_select_action

        return int(fixed_priority_select_action(action_mask))
    except ImportError:
        mask = np.asarray(action_mask, dtype=bool)
        if mask.shape != (4,) or not bool(mask[3]):
            raise ValueError("Invalid action_mask; WAIT (action 3) must be valid.")
        for action in (0, 1, 2):
            if mask[action]:
                return action
        return 3


def check_sla_guardrail(
    candidate_summary: dict[str, Any],
    fixed_priority_sla: dict[str, float] | None,
    margin: float = 0.05,
) -> tuple[bool, dict[str, bool]] | None:
    """Check README §10.2 class-wise SLA guardrail (`SLA_cand,k >= SLA_FP,k - 0.05`)."""
    if fixed_priority_sla is None:
        return None
    cand_sla = extract_sla_fractions(candidate_summary)
    if cand_sla is None:
        return None

    per_class_pass: dict[str, bool] = {}
    all_passed = True
    for _, cls_name in _SLA_CLASS_NAMES:
        fp_val = float(fixed_priority_sla[cls_name])
        if fp_val > 1.0:
            fp_val /= 100.0
        passed = cand_sla[cls_name] >= (fp_val - margin - 1e-12)
        per_class_pass[cls_name] = passed
        if not passed:
            all_passed = False
    return all_passed, per_class_pass


def annotate_validation_selection(
    val_summary: dict[str, Any],
    *,
    baseline_sla: dict[str, float] | None = None,
    sla_margin: float = 0.05,
) -> dict[str, Any]:
    """Build a compact validation summary enriched with SLA feasibility provenance."""
    summary = {k: v for k, v in val_summary.items() if k != "episodes"}
    guardrail = check_sla_guardrail(val_summary, baseline_sla, margin=sla_margin)
    if guardrail is not None:
        is_feasible, per_class_pass = guardrail
        summary["is_feasible"] = is_feasible
        summary["per_class_sla_pass"] = per_class_pass
        summary["selection_status"] = (
            "selected_feasible_best" if is_feasible else "fallback_best_infeasible"
        )
    elif val_summary.get("pooled_war", val_summary.get("mean_war")) is not None:
        summary["selection_status"] = "selected_by_war"
    else:
        summary["selection_status"] = "selected_by_return"
    return summary


def _extract_hourly_occupancies(env: gym.Env) -> list[int] | None:
    """Return per-hour occupied bed counts if exposed by the environment."""
    target = getattr(env, "unwrapped", env)
    val = getattr(target, "hourly_occupancies", None)
    if callable(val):
        occ = val()
        return list(occ) if occ is not None else None
    if isinstance(val, (list, tuple)):
        return list(val)
    return None


def compute_pooled_bed_utilization(
    scenario_occupancies: list[tuple[list[int] | None, int | None]],
    *,
    measured_hours: int = 336,
) -> dict[str, Any]:
    """Compute capacity-weighted pooled bed utilization percentage across scenarios.

    Formula:
        U_pooled = (sum_i sum_{t=1..measured_hours} O_{i,t}) / (sum_i measured_hours * B_i) * 100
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
            or isinstance(bed_capacity, (bool, np.bool_))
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
            if isinstance(occ, (bool, np.bool_)) or not isinstance(occ, (int, np.integer)):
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


def evaluate_on_scenarios(
    policy_fn: Callable[[np.ndarray, np.ndarray], int],
    env_factory: Callable[..., gym.Env],
    scenarios: Iterable[dict[str, Any] | int],
    *,
    reward_id: str = "R1",
    manifest_path: str | Path | None = None,
    seed_role: str | None = None,
) -> dict[str, Any]:
    """Run deterministic evaluation across scenario dicts or integer seeds."""
    records: list[dict[str, Any]] = []
    scenario_occupancies: list[tuple[list[int] | None, int | None]] = []
    for item in scenarios:
        if isinstance(item, (int, np.integer)):
            seed = int(item)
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
            # Respect Member 1 Precedence Rule 1: manifest parameters are authoritative.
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
            ep_summary = run_episode(env, policy_fn, seed=seed, options=options)
            target = getattr(env, "unwrapped", env)
            ep_b = getattr(target, "B", getattr(target, "bed_capacity", bed_capacity))
            ep_b_int = (
                int(ep_b)
                if ep_b is not None
                and not isinstance(ep_b, (bool, np.bool_))
                and isinstance(ep_b, (int, np.integer))
                else None
            )
            scenario_occupancies.append((_extract_hourly_occupancies(env), ep_b_int))
        finally:
            env.close()

        records.append({**scenario_meta, **ep_summary})

    if not records:
        raise ValueError("Cannot evaluate on an empty scenario collection.")

    returns = [float(r["episode_return"]) for r in records]
    wars = [float(r["war"]) for r in records if "war" in r]
    latencies = [float(r["ms_per_step"]) for r in records]

    aggregate: dict[str, Any] = {
        "num_scenarios": len(records),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_ms_per_step": float(np.mean(latencies)),
        "cohort_metrics_available": False,
        "episodes": records,
    }
    if wars:
        aggregate["mean_war"] = float(np.mean(wars))
        aggregate["std_war"] = float(np.std(wars))

    for cls_key in ("sla_critical", "sla_urgent", "sla_standard"):
        vals = [float(r[cls_key]) for r in records if cls_key in r]
        if len(vals) == len(records):
            aggregate[f"mean_{cls_key}"] = float(np.mean(vals))

    util_result = compute_pooled_bed_utilization(scenario_occupancies, measured_hours=336)
    aggregate["bed_utilization_available"] = util_result["available"]
    aggregate["pooled_bed_utilization_pct"] = util_result["pooled_bed_utilization_pct"]
    if util_result["available"]:
        aggregate["total_occupied_bed_hours"] = util_result["total_occupied_bed_hours"]
        aggregate["total_available_bed_hours"] = util_result["total_available_bed_hours"]
    else:
        aggregate["bed_utilization_unavailable_reason"] = util_result["reason"]

    pooled = _pool_cohort_counts_from_episodes(records)
    if pooled is not None:
        aggregate["cohort_metrics_available"] = True
        aggregate.update(pooled)
        aggregate.setdefault("mean_war", pooled["pooled_war"])

    return aggregate


def evaluate_fixed_priority_on_scenarios(
    env_factory: Callable[..., gym.Env],
    scenarios: Iterable[dict[str, Any] | int],
    *,
    reward_id: str = "R1",
    manifest_path: str | Path | None = None,
    seed_role: str | None = None,
) -> dict[str, Any]:
    """Evaluate Fixed Priority on validation scenarios for the README §10.2 SLA guardrail."""
    return evaluate_on_scenarios(
        policy_fn=lambda _obs, mask: fixed_priority_select_fallback(mask),
        env_factory=env_factory,
        scenarios=scenarios,
        reward_id=reward_id,
        manifest_path=manifest_path,
        seed_role=seed_role,
    )


def selection_score(
    eval_summary: dict[str, Any],
    *,
    baseline_sla: dict[str, float] | None = None,
    sla_margin: float = 0.05,
) -> tuple[int, float, float]:
    """Ranking key for validation checkpoints: SLA-feasible first, then lower WAR / higher return."""
    guardrail = check_sla_guardrail(eval_summary, baseline_sla, margin=sla_margin)
    feasible_flag = 1 if (guardrail is None or guardrail[0]) else 0

    war = eval_summary.get("pooled_war", eval_summary.get("mean_war"))
    mean_return = float(eval_summary["mean_return"])
    if war is not None:
        return (feasible_flag, -float(war), mean_return)
    return (feasible_flag, mean_return, mean_return)
