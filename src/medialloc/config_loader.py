"""
config_loader.py — MediAlloc v3.3.2

Load, validate, and return read-only configuration objects from the four
YAML configuration files:
  configs/environment.yaml
  configs/rewards.yaml
  configs/scenarios.yaml
  configs/experiments.yaml

Rules:
- All validation is strict: missing keys, wrong types, or out-of-range values
  all raise ConfigError with a descriptive message.
- No hidden defaults that contradict the README.
- Works from both an installed package (src layout) and a repo checkout.
- Returns frozen (read-only) dataclass instances; callers must not mutate them.

Specification: README v3.3.2 §2.1, §4, §5, §7, §9.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class ConfigError(ValueError):
    """
    Raised when a config file is missing, cannot be parsed as YAML,
    or contains an invalid key, type, or out-of-range value.

    The message always identifies: the config file, the offending key (if any),
    and what was expected vs. what was found.
    """


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent.parent  # MediAlloc/
_CONFIG_DIR = _REPO_ROOT / "configs"


def _find_config_file(filename: str, explicit_path: Path | None) -> Path:
    """
    Resolve config file path in priority order:
      1. explicit_path (if provided and exists)
      2. <repo-root>/configs/<filename>
      3. <cwd>/configs/<filename>

    Raises ConfigError if the file cannot be found at any candidate location.
    """
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.is_file():
            return p
        raise ConfigError(
            f"Config file not found at explicit path: {explicit_path}"
        )

    candidates = [
        _CONFIG_DIR / filename,
        Path.cwd() / "configs" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise ConfigError(
        f"Config file '{filename}' not found. Searched:\n"
        + "\n".join(f"  {c}" for c in candidates)
    )


def get_package_root() -> Path:
    """Return the package/repository root directory configured for `config_loader`."""
    return _REPO_ROOT


def resolve_config_path(
    filename: str,
    explicit_path: str | Path | None = None,
) -> Path:
    """Resolve a named YAML config file using standard `config_loader` precedence."""
    explicit = Path(explicit_path) if explicit_path is not None else None
    return _find_config_file(filename, explicit)


def _load_yaml(path: Path) -> dict[str, Any]:
    """Read and parse a YAML file; raise ConfigError on parse failure."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(
            f"Expected a YAML mapping at the top level in {path}, "
            f"got {type(data).__name__}."
        )
    return data


def _require(data: dict, key: str, path: Path) -> Any:
    """Return data[key] or raise ConfigError with file and key info."""
    if key not in data:
        raise ConfigError(
            f"Required key '{key}' missing from {path}."
        )
    return data[key]


def _require_positive_float(data: dict, key: str, path: Path) -> float:
    val = _require(data, key, path)
    try:
        val = float(val)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Key '{key}' in {path} must be a positive float; got {val!r}."
        )
    if val <= 0:
        raise ConfigError(
            f"Key '{key}' in {path} must be > 0; got {val}."
        )
    return val


def _require_positive_int(data: dict, key: str, path: Path) -> int:
    val = _require(data, key, path)
    try:
        val = int(val)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Key '{key}' in {path} must be a positive integer; got {val!r}."
        )
    if val <= 0:
        raise ConfigError(
            f"Key '{key}' in {path} must be > 0; got {val}."
        )
    return val


def _require_nonneg_int(data: dict, key: str, path: Path) -> int:
    val = _require(data, key, path)
    try:
        val = int(val)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Key '{key}' in {path} must be a non-negative integer; got {val!r}."
        )
    if val < 0:
        raise ConfigError(
            f"Key '{key}' in {path} must be >= 0; got {val}."
        )
    return val


def _require_float_in_range(
    data: dict, key: str, path: Path, lo: float, hi: float, inclusive: bool = True
) -> float:
    val = _require(data, key, path)
    try:
        val = float(val)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Key '{key}' in {path} must be a float; got {val!r}."
        )
    ok = (lo <= val <= hi) if inclusive else (lo < val < hi)
    if not ok:
        bounds = f"[{lo}, {hi}]" if inclusive else f"({lo}, {hi})"
        raise ConfigError(
            f"Key '{key}' in {path} must be in {bounds}; got {val}."
        )
    return val


# ---------------------------------------------------------------------------
# EnvironmentConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvironmentConfig:
    """
    Read-only configuration parsed from configs/environment.yaml.
    All fields correspond directly to README v3.3.2 §4 and §5.
    """

    # Capacity
    bed_capacities: tuple[int, ...]   # e.g. (8, 9, 10, 11, 12)
    train_capacities: tuple[int, ...]  # (8, 10, 12) — trained beds
    heldout_capacities: tuple[int, ...]  # (9, 11) — held-out for interpolation

    # Time
    burn_in_hours: int    # 168
    measured_hours: int   # 336

    # Gamma parameters (§4.3)
    gamma_cv: float       # 0.6
    gamma_alpha: float    # 1 / cv**2 = 2.7778 (computed, not stored raw in YAML)
    mu_k: dict[str, float]  # {"critical":72.0,"urgent":48.0,"standard":24.0}

    # E[S_rounded] — null until Member 2 provides calibration (§4.3)
    E_S_rounded: float | None  # null in YAML → None in Python

    # Queue normalisation constant (§6.1)
    queue_norm_const: float   # 10.0

    # Class mix and weights (§4.2)
    class_mix: dict[str, float]   # {"critical":0.20,"urgent":0.30,"standard":0.50}
    class_weights: dict[str, int]  # {"critical":3,"urgent":2,"standard":1}

    # Hazard parameters (§5.1 — values from README table)
    p0_k: dict[str, float]    # {"critical":0.020,"urgent":0.010,"standard":0.005}
    T_haz_k: dict[str, float]  # {"critical":12.0,"urgent":24.0,"standard":48.0}

    # SLA thresholds (§5.2)
    T_SLA_k: dict[str, float]  # {"critical":2.0,"urgent":6.0,"standard":12.0}


_CLASS_KEYS = ("critical", "urgent", "standard")


def load_environment_config(path: Path | None = None) -> EnvironmentConfig:
    """
    Load and validate configs/environment.yaml.

    Raises ConfigError on any validation failure.
    Returns a frozen EnvironmentConfig.
    """
    resolved = _find_config_file("environment.yaml", path)
    data = _load_yaml(resolved)

    # --- Capacity ---
    bed_caps = _require(data, "bed_capacities", resolved)
    if not isinstance(bed_caps, list) or not all(isinstance(b, int) and b > 0 for b in bed_caps):
        raise ConfigError(
            f"'bed_capacities' in {resolved} must be a list of positive ints; got {bed_caps!r}."
        )
    train_caps = _require(data, "train_capacities", resolved)
    if not isinstance(train_caps, list) or not all(isinstance(b, int) and b > 0 for b in train_caps):
        raise ConfigError(
            f"'train_capacities' in {resolved} must be a list of positive ints."
        )
    heldout_caps = _require(data, "heldout_capacities", resolved)
    if not isinstance(heldout_caps, list) or not all(isinstance(b, int) and b > 0 for b in heldout_caps):
        raise ConfigError(
            f"'heldout_capacities' in {resolved} must be a list of positive ints."
        )

    # --- Time ---
    burn_in = _require_nonneg_int(data, "burn_in_hours", resolved)
    measured = _require_positive_int(data, "measured_hours", resolved)

    # --- Gamma ---
    gamma_cv = _require_positive_float(data, "gamma_cv", resolved)
    gamma_alpha = 1.0 / (gamma_cv ** 2)

    mu_k_raw = _require(data, "mu_k", resolved)
    if not isinstance(mu_k_raw, dict):
        raise ConfigError(f"'mu_k' in {resolved} must be a mapping.")
    for k in _CLASS_KEYS:
        if k not in mu_k_raw:
            raise ConfigError(f"'mu_k' in {resolved} missing key '{k}'.")
        if not isinstance(mu_k_raw[k], (int, float)) or float(mu_k_raw[k]) <= 0:
            raise ConfigError(f"'mu_k.{k}' in {resolved} must be a positive number.")
    mu_k: dict[str, float] = {k: float(mu_k_raw[k]) for k in _CLASS_KEYS}

    # --- E[S_rounded] — null is acceptable ---
    e_s_raw = data.get("E_S_rounded", None)
    if e_s_raw is not None:
        try:
            e_s_raw = float(e_s_raw)
        except (TypeError, ValueError):
            raise ConfigError(
                f"'E_S_rounded' in {resolved} must be a positive float or null; got {e_s_raw!r}."
            )
        if e_s_raw <= 0:
            raise ConfigError(
                f"'E_S_rounded' in {resolved} must be > 0; got {e_s_raw}."
            )

    # --- Queue normalisation ---
    queue_norm = _require_positive_float(data, "queue_norm_const", resolved)

    # --- Class mix ---
    mix_raw = _require(data, "class_mix", resolved)
    if not isinstance(mix_raw, dict):
        raise ConfigError(f"'class_mix' in {resolved} must be a mapping.")
    for k in _CLASS_KEYS:
        if k not in mix_raw:
            raise ConfigError(f"'class_mix' in {resolved} missing key '{k}'.")
    mix: dict[str, float] = {k: float(mix_raw[k]) for k in _CLASS_KEYS}
    total_mix = sum(mix.values())
    if abs(total_mix - 1.0) > 1e-6:
        raise ConfigError(
            f"'class_mix' in {resolved} must sum to 1.0; got {total_mix}."
        )

    # --- Class weights ---
    weights_raw = _require(data, "class_weights", resolved)
    if not isinstance(weights_raw, dict):
        raise ConfigError(f"'class_weights' in {resolved} must be a mapping.")
    weights: dict[str, int] = {}
    for k in _CLASS_KEYS:
        if k not in weights_raw:
            raise ConfigError(f"'class_weights' in {resolved} missing key '{k}'.")
        w = int(weights_raw[k])
        if w <= 0:
            raise ConfigError(f"'class_weights.{k}' must be a positive int; got {w}.")
        weights[k] = w

    # --- Hazard parameters (§5.1) ---
    p0_raw = _require(data, "p0_k", resolved)
    T_haz_raw = _require(data, "T_haz_k", resolved)
    p0: dict[str, float] = {}
    T_haz: dict[str, float] = {}
    for k in _CLASS_KEYS:
        if k not in p0_raw:
            raise ConfigError(f"'p0_k' in {resolved} missing key '{k}'.")
        pv = float(p0_raw[k])
        if not (0 < pv <= 1):
            raise ConfigError(f"'p0_k.{k}' must be in (0,1]; got {pv}.")
        p0[k] = pv
        if k not in T_haz_raw:
            raise ConfigError(f"'T_haz_k' in {resolved} missing key '{k}'.")
        tv = float(T_haz_raw[k])
        if tv <= 0:
            raise ConfigError(f"'T_haz_k.{k}' must be > 0; got {tv}.")
        T_haz[k] = tv

    # --- SLA thresholds (§5.2) ---
    T_SLA_raw = _require(data, "T_SLA_k", resolved)
    T_SLA: dict[str, float] = {}
    for k in _CLASS_KEYS:
        if k not in T_SLA_raw:
            raise ConfigError(f"'T_SLA_k' in {resolved} missing key '{k}'.")
        sv = float(T_SLA_raw[k])
        if sv <= 0:
            raise ConfigError(f"'T_SLA_k.{k}' must be > 0; got {sv}.")
        T_SLA[k] = sv

    return EnvironmentConfig(
        bed_capacities=tuple(bed_caps),
        train_capacities=tuple(train_caps),
        heldout_capacities=tuple(heldout_caps),
        burn_in_hours=burn_in,
        measured_hours=measured,
        gamma_cv=gamma_cv,
        gamma_alpha=gamma_alpha,
        mu_k=mu_k,
        E_S_rounded=e_s_raw,
        queue_norm_const=queue_norm,
        class_mix=mix,
        class_weights=weights,
        p0_k=p0,
        T_haz_k=T_haz,
        T_SLA_k=T_SLA,
    )


# ---------------------------------------------------------------------------
# RewardsConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardsConfig:
    """
    Read-only configuration parsed from configs/rewards.yaml.
    README v3.3.2 §7.
    """
    Z: float               # 100.0 — normalization scale
    gamma: float           # 0.99  — discount factor
    queue_cost_R1: float   # 1.0
    queue_cost_R2: float   # 0.1
    adverse_penalty: float  # 250.0
    sla_penalty_R3: float  # 1.0 (unweighted per-breach)


def load_rewards_config(path: Path | None = None) -> RewardsConfig:
    """
    Load and validate configs/rewards.yaml.
    Raises ConfigError on failure. Returns frozen RewardsConfig.
    """
    resolved = _find_config_file("rewards.yaml", path)
    data = _load_yaml(resolved)

    Z = _require_positive_float(data, "Z", resolved)
    gamma = _require_float_in_range(data, "gamma", resolved, lo=0.0, hi=1.0, inclusive=False)
    qc_R1 = _require_positive_float(data, "queue_cost_R1", resolved)
    qc_R2 = _require_positive_float(data, "queue_cost_R2", resolved)
    adv_pen = _require_positive_float(data, "adverse_penalty", resolved)
    sla_pen = _require_positive_float(data, "sla_penalty_R3", resolved)

    return RewardsConfig(
        Z=Z,
        gamma=gamma,
        queue_cost_R1=qc_R1,
        queue_cost_R2=qc_R2,
        adverse_penalty=adv_pen,
        sla_penalty_R3=sla_pen,
    )


# ---------------------------------------------------------------------------
# ScenariosConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenariosConfig:
    """
    Read-only configuration parsed from configs/scenarios.yaml.
    README v3.3.2 §4.4, §9.
    """
    workload_bands: dict[str, dict[str, float]]
    # e.g. {"low":{"min":0.5,"max":0.7},"medium":...,"high":...}

    exp_A_rho_min: float   # 0.5
    exp_A_rho_max: float   # 1.3
    exp_B_rho_min: float   # 0.5
    exp_B_rho_max: float   # 1.0

    # Seed range boundaries for 3-tier separation (§9.2)
    # TODO: agree exact numeric boundaries with Member 2 (Interface Request 5)
    training_seed_min: int
    training_seed_max: int
    validation_seed_min: int
    validation_seed_max: int
    test_seed_min: int
    test_seed_max: int

    validation_manifest_path: Path
    test_manifest_path: Path
    calibration_seed_min: int = 300000
    calibration_seed_max: int = 399999


def load_scenarios_config(path: Path | None = None) -> ScenariosConfig:
    """
    Load and validate configs/scenarios.yaml.
    Raises ConfigError on failure. Returns frozen ScenariosConfig.
    """
    resolved = _find_config_file("scenarios.yaml", path)
    data = _load_yaml(resolved)

    # Workload bands
    bands_raw = _require(data, "workload_bands", resolved)
    if not isinstance(bands_raw, dict):
        raise ConfigError(f"'workload_bands' in {resolved} must be a mapping.")
    bands: dict[str, dict[str, float]] = {}
    for band_name, band_data in bands_raw.items():
        if not isinstance(band_data, dict) or "min" not in band_data or "max" not in band_data:
            raise ConfigError(
                f"workload_bands.{band_name} in {resolved} must have 'min' and 'max' keys."
            )
        lo, hi = float(band_data["min"]), float(band_data["max"])
        if lo >= hi:
            raise ConfigError(
                f"workload_bands.{band_name}: min ({lo}) must be < max ({hi})."
            )
        bands[band_name] = {"min": lo, "max": hi}

    exp_A_min = _require_positive_float(data, "exp_A_rho_min", resolved)
    exp_A_max = _require_positive_float(data, "exp_A_rho_max", resolved)
    exp_B_min = _require_positive_float(data, "exp_B_rho_min", resolved)
    exp_B_max = _require_positive_float(data, "exp_B_rho_max", resolved)

    # Seed ranges — validate ordering & pairwise disjointness across all 4 tiers
    tr_min = _require_nonneg_int(data, "training_seed_min", resolved)
    tr_max = _require_nonneg_int(data, "training_seed_max", resolved)
    val_min = _require_nonneg_int(data, "validation_seed_min", resolved)
    val_max = _require_nonneg_int(data, "validation_seed_max", resolved)
    test_min = _require_nonneg_int(data, "test_seed_min", resolved)
    test_max = _require_nonneg_int(data, "test_seed_max", resolved)
    cal_min = _require_nonneg_int(data, "calibration_seed_min", resolved)
    cal_max = _require_nonneg_int(data, "calibration_seed_max", resolved)

    tiers = [
        ("training", tr_min, tr_max),
        ("validation", val_min, val_max),
        ("test", test_min, test_max),
        ("calibration", cal_min, cal_max),
    ]
    for t_name, t_lo, t_hi in tiers:
        if t_lo > t_hi:
            raise ConfigError(f"{t_name} seed min ({t_lo}) must be <= max ({t_hi}).")

    def _ranges_overlap(a_min: int, a_max: int, b_min: int, b_max: int) -> bool:
        return a_min <= b_max and b_min <= a_max

    for i in range(len(tiers)):
        for j in range(i + 1, len(tiers)):
            n1, lo1, hi1 = tiers[i]
            n2, lo2, hi2 = tiers[j]
            if _ranges_overlap(lo1, hi1, lo2, hi2):
                raise ConfigError(
                    f"{n1} seed range [{lo1},{hi1}] overlaps {n2} [{lo2},{hi2}]."
                )

    val_manifest_raw = _require(data, "validation_manifest_path", resolved)
    test_manifest_raw = _require(data, "test_manifest_path", resolved)

    return ScenariosConfig(
        workload_bands=bands,
        exp_A_rho_min=exp_A_min,
        exp_A_rho_max=exp_A_max,
        exp_B_rho_min=exp_B_min,
        exp_B_rho_max=exp_B_max,
        training_seed_min=tr_min,
        training_seed_max=tr_max,
        validation_seed_min=val_min,
        validation_seed_max=val_max,
        test_seed_min=test_min,
        test_seed_max=test_max,
        validation_manifest_path=Path(val_manifest_raw),
        test_manifest_path=Path(test_manifest_raw),
        calibration_seed_min=cal_min,
        calibration_seed_max=cal_max,
    )


# ---------------------------------------------------------------------------
# ExperimentsConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentsConfig:
    """
    Read-only configuration parsed from configs/experiments.yaml.
    README v3.3.2 §9.3.
    Hyperparameter values are stubs (TODO for Members 3/4).
    """
    wave1_training_run_seeds: tuple[int, ...]
    wave2_training_run_seeds: tuple[int, ...]
    wave3_training_run_seeds: tuple[int, ...]
    # Episode budgets — None means stub not yet set by Member 3/4
    episode_budget_wave1: int | None
    episode_budget_wave2: int | None
    episode_budget_wave3: int | None


def load_experiments_config(path: Path | None = None) -> ExperimentsConfig:
    """
    Load and validate configs/experiments.yaml.
    Raises ConfigError on failure. Returns frozen ExperimentsConfig.
    """
    resolved = _find_config_file("experiments.yaml", path)
    data = _load_yaml(resolved)

    def _load_seeds(key: str) -> tuple[int, ...]:
        raw = _require(data, key, resolved)
        if not isinstance(raw, list) or not raw:
            raise ConfigError(
                f"'{key}' in {resolved} must be a non-empty list of ints."
            )
        try:
            return tuple(int(s) for s in raw)
        except (TypeError, ValueError):
            raise ConfigError(
                f"'{key}' in {resolved} must contain only integers."
            )

    w1_seeds = _load_seeds("wave1_training_run_seeds")
    w2_seeds = _load_seeds("wave2_training_run_seeds")
    w3_seeds = _load_seeds("wave3_training_run_seeds")

    def _optional_budget(key: str) -> int | None:
        val = data.get(key)
        if val is None:
            return None
        try:
            v = int(val)
        except (TypeError, ValueError):
            raise ConfigError(f"'{key}' in {resolved} must be an int or null.")
        if v <= 0:
            raise ConfigError(f"'{key}' in {resolved} must be > 0; got {v}.")
        return v

    return ExperimentsConfig(
        wave1_training_run_seeds=w1_seeds,
        wave2_training_run_seeds=w2_seeds,
        wave3_training_run_seeds=w3_seeds,
        episode_budget_wave1=_optional_budget("episode_budget_wave1"),
        episode_budget_wave2=_optional_budget("episode_budget_wave2"),
        episode_budget_wave3=_optional_budget("episode_budget_wave3"),
    )


# ---------------------------------------------------------------------------
# Convenience: load all four
# ---------------------------------------------------------------------------


def load_all_configs(
    env_path: Path | None = None,
    rewards_path: Path | None = None,
    scenarios_path: Path | None = None,
    experiments_path: Path | None = None,
) -> tuple[EnvironmentConfig, RewardsConfig, ScenariosConfig, ExperimentsConfig]:
    """
    Load all four configuration files.

    Returns
    -------
    (env_cfg, rewards_cfg, scenarios_cfg, experiments_cfg)

    Raises ConfigError on the first failure encountered.
    Called by ICUEnvironment.__init__ when no configs are injected.
    """
    env_cfg = load_environment_config(env_path)
    rewards_cfg = load_rewards_config(rewards_path)
    scenarios_cfg = load_scenarios_config(scenarios_path)
    experiments_cfg = load_experiments_config(experiments_path)
    return env_cfg, rewards_cfg, scenarios_cfg, experiments_cfg
