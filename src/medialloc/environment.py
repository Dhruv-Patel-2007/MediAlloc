"""
environment.py — MediAlloc v3.3.2

Gymnasium ICU bed allocation environment with 6-step WAIT event order,
zero-time admission substeps, 168-hour burn-in under Fixed Priority,
strict 3-tier seed separation, and full baseline/agent integration contracts.
Specification: README v3.3.2 §2.1, §4, §5, §6, §7, §9.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from medialloc.config_loader import (
    EnvironmentConfig,
    RewardsConfig,
    ScenariosConfig,
    load_environment_config,
    load_rewards_config,
    load_scenarios_config,
    ConfigError,
)
from medialloc.patients import (
    Patient,
    PatientClass,
    tick_waiting,
    tick_treatment,
    admit_patient,
    is_ready_for_discharge,
)
from medialloc.arrivals import ArrivalGenerator
from medialloc.hazards import sample_adverse_events, evaluate_sla_breaches
from medialloc.rewards import compute_reward, RewardBreakdown
from medialloc.observations import build_observation
from medialloc.action_masks import compute_action_mask


CALIBRATION_ESTIMATOR_SEED = 340001
VALID_SEED_ROLES = frozenset({"training", "evaluation", "validation", "test", "calibration"})


class MaskedDiscrete(spaces.Discrete):
    """
    Subclass of Gymnasium Discrete space that samples uniformly among
    currently valid actions when no explicit mask is provided.
    Guarantees compliance with Gymnasium check_env and Random-Valid baseline (README §8.1).
    """

    def __init__(self, n: int, mask_fn: Any) -> None:
        super().__init__(n)
        self._mask_fn = mask_fn

    def sample(self, mask: np.ndarray | None = None) -> int:
        if mask is None:
            m = self._mask_fn()
            valid_indices = np.where(m)[0]
            return int(self.np_random.choice(valid_indices))
        return int(super().sample(mask))


class ICUEnvironment(gym.Env):
    """
    Gymnasium-compatible ICU bed allocation environment.
    Specification: MediAlloc v3.3.2.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        env_config: EnvironmentConfig | None = None,
        rewards_config: RewardsConfig | None = None,
        scenarios_config: ScenariosConfig | None = None,
        reward_id: str = "R1",
        B: int | None = None,
        rho: float | None = None,
        manifest_path: Path | str | None = None,
        E_S_rounded_override: float | None = None,
        config_dir: str | Path | None = None,
        seed_role: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        # Resolve config directory if provided
        env_path = (Path(config_dir) / "environment.yaml") if config_dir else None
        rewards_path = (Path(config_dir) / "rewards.yaml") if config_dir else None
        scenarios_path = (Path(config_dir) / "scenarios.yaml") if config_dir else None

        self.env_config = env_config or load_environment_config(env_path)
        self.rewards_config = rewards_config or load_rewards_config(rewards_path)
        self.scenarios_config = scenarios_config or load_scenarios_config(scenarios_path)

        valid_reward_ids = {"R1", "R2", "R3"}
        if reward_id not in valid_reward_ids:
            raise ValueError(f"reward_id must be in {valid_reward_ids}; got '{reward_id}'")
        self.reward_id = reward_id

        # Fixed overrides or None (for dynamic sampling)
        self._fixed_B = B
        self._fixed_rho = rho
        self._manifest_path = Path(manifest_path) if manifest_path is not None else None
        self._E_S_rounded_override = E_S_rounded_override

        if seed_role is not None and seed_role not in VALID_SEED_ROLES:
            raise ValueError(f"seed_role must be one of {sorted(VALID_SEED_ROLES)}; got {seed_role!r}")
        if self._manifest_path is not None:
            if seed_role in {"training", "calibration"}:
                raise ValueError(f"seed_role={seed_role!r} cannot be used when manifest_path is set.")
            self._seed_role: str = seed_role or "evaluation"
        else:
            if seed_role in {"evaluation", "validation", "test"}:
                raise ValueError(f"seed_role={seed_role!r} requires manifest_path to be set.")
            self._seed_role = seed_role or "training"

        # Gymnasium spaces (Decision J.4)
        self.observation_space = spaces.Box(
            low=0.0, high=3.0, shape=(13,), dtype=np.float32
        )
        self.action_space = MaskedDiscrete(4, self.action_masks)

        # Episode state variables
        self.rng: np.random.Generator = np.random.default_rng()
        self.arrival_rng: np.random.Generator = np.random.default_rng()
        self.hazard_rng: np.random.Generator = np.random.default_rng()
        self.B: int = self._fixed_B if self._fixed_B is not None else 10
        self.rho: float = self._fixed_rho if self._fixed_rho is not None else 1.0
        self._current_seed: int | None = None
        self.arrival_gen: ArrivalGenerator | None = None

        self.free_beds: int = self.B
        self.admitted_patients: list[Patient] = []
        self.queues: dict[str, list[Patient]] = {
            "critical": [],
            "urgent": [],
            "standard": [],
        }

        self.current_hour: int = 0
        self.measured_waits: int = 0
        self.next_patient_id: int = 1
        self.arrivals_ring: deque[int] = deque(maxlen=24)
        self._episode_patients: list[Patient] = []
        self._hourly_occupancies: list[int] = []

    def get_episode_patients(self) -> list[Patient]:
        """Return a list of all Patient objects generated in the current episode (burn-in + measured)."""
        return list(self._episode_patients)

    @property
    def all_patients(self) -> list[Patient]:
        """Alias for get_episode_patients() for M3/M5 evaluation compatibility."""
        return list(self._episode_patients)

    @property
    def hourly_occupancies(self) -> list[int]:
        """Return occupied bed count recorded at each measured WAIT transition (length <= 336)."""
        return list(self._hourly_occupancies)

    def action_masks(self) -> np.ndarray:
        """
        Return bool array shape (4,) of valid actions for ActionMasker.
        """
        q_counts = {k: len(v) for k, v in self.queues.items()}
        return compute_action_mask(self.free_beds, q_counts)

    def _check_seed_guard(self, seed: int | None, seed_role: str) -> None:
        """
        Strictly guard against cross-contamination of seed tiers (README §9.2).
        Enforces strict tier membership for training, calibration, validation, and test roles,
        and unconditionally rejects the reserved calibration estimator seed (340001).
        """
        if seed is None:
            if seed_role == "calibration":
                raise ValueError(
                    "Calibration seed_role requires an explicit integer seed in "
                    f"[{self.scenarios_config.calibration_seed_min}, "
                    f"{self.scenarios_config.calibration_seed_max}] (excluding {CALIBRATION_ESTIMATOR_SEED})."
                )
            return

        if isinstance(seed, (bool, np.bool_)):
            raise ValueError(
                f"Seed must be a valid integer, got boolean ({type(seed).__name__})."
            )
        if not isinstance(seed, (int, np.integer)):
            raise ValueError(f"Seed must be a valid integer, got {type(seed).__name__}.")

        seed_int = int(seed)
        if seed_int == CALIBRATION_ESTIMATOR_SEED:
            raise ValueError(
                f"Seed {CALIBRATION_ESTIMATOR_SEED} is reserved for the empirical E[S_rounded] "
                "estimator RNG namespace and cannot be used as an episode seed."
            )

        s_cfg = self.scenarios_config
        is_train = s_cfg.training_seed_min <= seed_int <= s_cfg.training_seed_max
        is_val = s_cfg.validation_seed_min <= seed_int <= s_cfg.validation_seed_max
        is_test = s_cfg.test_seed_min <= seed_int <= s_cfg.test_seed_max
        is_cal = s_cfg.calibration_seed_min <= seed_int <= s_cfg.calibration_seed_max

        if seed_role == "training":
            if not is_train:
                raise ValueError(
                    f"Seed {seed_int} is outside the training seed range "
                    f"[{s_cfg.training_seed_min}, {s_cfg.training_seed_max}] "
                    "and cannot be used for training episodes."
                )
        elif seed_role == "calibration":
            if not is_cal:
                raise ValueError(
                    f"Seed {seed_int} is outside the calibration seed range "
                    f"[{s_cfg.calibration_seed_min}, {s_cfg.calibration_seed_max}]."
                )
        elif seed_role == "validation":
            if not is_val:
                raise ValueError(
                    f"Seed {seed_int} is outside the validation seed range "
                    f"[{s_cfg.validation_seed_min}, {s_cfg.validation_seed_max}]."
                )
        elif seed_role == "test":
            if not is_test:
                raise ValueError(
                    f"Seed {seed_int} is outside the test seed range "
                    f"[{s_cfg.test_seed_min}, {s_cfg.test_seed_max}]."
                )
        elif seed_role == "evaluation":
            if not (is_val or is_test):
                raise ValueError(
                    f"Seed {seed_int} is outside the evaluation seed ranges "
                    f"(validation [{s_cfg.validation_seed_min}, {s_cfg.validation_seed_max}] "
                    f"or test [{s_cfg.test_seed_min}, {s_cfg.test_seed_max}])."
                )

    def _fixed_priority_action(self) -> int:
        """
        Burn-in decision rule: Critical -> Urgent -> Standard -> WAIT.
        Dynamically delegates to Member 2's fixed_priority_select_action when present,
        with pure local fallback if Member 2's module is not in PYTHONPATH.
        """
        try:
            from medialloc.baselines.fixed_priority import fixed_priority_select_action
            return fixed_priority_select_action(self.action_masks())
        except ImportError:
            mask = self.action_masks()
            for a in (0, 1, 2):
                if mask[a]:
                    return a
            return 3

    def _load_manifest_scenario(self, seed: int | None) -> dict[str, Any]:
        """
        Strictly load and validate a scenario from Member 2's manifest schema.
        Validates:
          - Top-level structure has 'scenarios' list
          - 'scenario_id' (str, unique)
          - 'bed_capacity' (int in {8, 9, 10, 11, 12}, strictly non-bool)
          - 'workload_rho' (float > 0)
          - 'scenario_seed' (int, strictly non-bool, in val/test range)
          - 'burn_in_hours' (int == 168)
          - 'measured_hours' (int == 336)
          - Rejects missing requested scenario seeds.
        """
        assert self._manifest_path is not None
        if not self._manifest_path.is_file():
            raise ConfigError(f"Scenario manifest not found at: {self._manifest_path}")

        try:
            with self._manifest_path.open("r", encoding="utf-8") as fh:
                manifest_data = json.load(fh)
        except Exception as exc:
            raise ConfigError(f"Failed to parse scenario manifest JSON at {self._manifest_path}: {exc}") from exc

        scenarios_raw = manifest_data.get("scenarios", manifest_data)
        if not isinstance(scenarios_raw, list) or len(scenarios_raw) == 0:
            raise ConfigError(f"Manifest at {self._manifest_path} must contain a non-empty 'scenarios' list.")

        # Determine expected manifest seed tier (role-specific validation)
        s_cfg = self.scenarios_config
        if self._seed_role in {"validation", "test"}:
            expected_manifest_tier = self._seed_role
        else:
            m_id = str(manifest_data.get("manifest_id", "")).lower() if isinstance(manifest_data, dict) else ""
            f_name = self._manifest_path.name.lower()
            is_val_hint = "validation" in m_id or "validation" in f_name
            is_test_hint = "test" in m_id or "test" in f_name
            if is_val_hint and not is_test_hint:
                expected_manifest_tier = "validation"
            elif is_test_hint and not is_val_hint:
                expected_manifest_tier = "test"
            else:
                expected_manifest_tier = "evaluation"

        seen_ids: set[str] = set()
        seen_seeds: set[int] = set()
        matched_scenario: dict[str, Any] | None = None

        allowed_capacities = set(self.env_config.bed_capacities)

        for idx, sc in enumerate(scenarios_raw):
            if not isinstance(sc, dict):
                raise ConfigError(f"Scenario entry at index {idx} in {self._manifest_path} is not a dictionary.")

            # Required keys
            for req_key in ("scenario_id", "bed_capacity", "workload_rho", "scenario_seed", "burn_in_hours", "measured_hours"):
                if req_key not in sc:
                    raise ConfigError(f"Scenario entry {sc.get('scenario_id', idx)} missing required key '{req_key}'.")

            sc_id = sc["scenario_id"]
            if not isinstance(sc_id, str) or not sc_id.strip():
                raise ConfigError(f"Scenario ID at index {idx} must be a non-empty string.")
            if sc_id in seen_ids:
                raise ConfigError(f"Duplicate scenario_id '{sc_id}' found in {self._manifest_path}.")
            seen_ids.add(sc_id)

            sc_seed = sc["scenario_seed"]
            if type(sc_seed) is bool or not isinstance(sc_seed, int):
                raise ConfigError(f"Scenario seed in '{sc_id}' must be an integer, got {type(sc_seed).__name__}.")
            if sc_seed == CALIBRATION_ESTIMATOR_SEED:
                raise ConfigError(
                    f"Reserved calibration estimator seed {CALIBRATION_ESTIMATOR_SEED} cannot appear in manifest '{sc_id}'."
                )
            if expected_manifest_tier == "validation":
                if not (s_cfg.validation_seed_min <= sc_seed <= s_cfg.validation_seed_max):
                    raise ConfigError(
                        f"Validation manifest scenario '{sc_id}' seed {sc_seed} is outside "
                        f"[{s_cfg.validation_seed_min}, {s_cfg.validation_seed_max}]."
                    )
            elif expected_manifest_tier == "test":
                if not (s_cfg.test_seed_min <= sc_seed <= s_cfg.test_seed_max):
                    raise ConfigError(
                        f"Test manifest scenario '{sc_id}' seed {sc_seed} is outside "
                        f"[{s_cfg.test_seed_min}, {s_cfg.test_seed_max}]."
                    )
            else:
                in_val = s_cfg.validation_seed_min <= sc_seed <= s_cfg.validation_seed_max
                in_test = s_cfg.test_seed_min <= sc_seed <= s_cfg.test_seed_max
                if not (in_val or in_test):
                    raise ConfigError(
                        f"Evaluation manifest scenario '{sc_id}' seed {sc_seed} must be in "
                        f"validation [{s_cfg.validation_seed_min}, {s_cfg.validation_seed_max}] "
                        f"or test [{s_cfg.test_seed_min}, {s_cfg.test_seed_max}]."
                    )
            if sc_seed in seen_seeds:
                raise ConfigError(f"Duplicate scenario_seed '{sc_seed}' found in {self._manifest_path}.")
            seen_seeds.add(sc_seed)

            # Validate bed capacity
            b_cap = sc["bed_capacity"]
            if type(b_cap) is bool or not isinstance(b_cap, int) or b_cap not in allowed_capacities:
                raise ConfigError(f"Invalid bed_capacity {b_cap} in '{sc_id}'; must be in {allowed_capacities}.")

            # Validate workload rho
            if type(sc["workload_rho"]) is bool or not isinstance(sc["workload_rho"], (int, float)):
                raise ConfigError(f"workload_rho in '{sc_id}' must be a float/int, got {type(sc['workload_rho']).__name__}.")
            rho_val = float(sc["workload_rho"])
            if rho_val <= 0:
                raise ConfigError(f"workload_rho must be positive in '{sc_id}'; got {rho_val}.")

            # Validate horizon
            burn_h = sc["burn_in_hours"]
            meas_h = sc["measured_hours"]
            if type(burn_h) is bool or burn_h != 168:
                raise ConfigError(f"burn_in_hours in '{sc_id}' must be 168; got {burn_h}.")
            if type(meas_h) is bool or meas_h != 336:
                raise ConfigError(f"measured_hours in '{sc_id}' must be 336; got {meas_h}.")

            # Match criteria
            if seed is not None and sc_seed == seed:
                matched_scenario = sc

        if seed is not None:
            if matched_scenario is None:
                raise ConfigError(f"Requested scenario seed {seed} not found in manifest {self._manifest_path}.")
            return matched_scenario

        return scenarios_raw[0]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Gymnasium reset: initializes episode, runs 168h burn-in,
        and generates initial arrivals for hour 0.
        Enforces strict precedence across manifest, pinned constructor, and options.
        """
        manifest_mode = self._manifest_path is not None
        self._check_seed_guard(seed, self._seed_role)
        seed_int = int(seed) if seed is not None else None
        super().reset(seed=seed_int)
        self._current_seed = seed_int

        seed_seq = np.random.SeedSequence(seed_int)
        arrival_seq, hazard_seq = seed_seq.spawn(2)
        self.rng = np.random.default_rng(seed_seq)
        self.arrival_rng = np.random.default_rng(arrival_seq)
        self.hazard_rng = np.random.default_rng(hazard_seq)

        opts = options or {}

        # Reject boolean values in numeric reset options explicitly
        for opt_key in ("bed_capacity", "B", "rho", "workload_rho"):
            if opt_key in opts and isinstance(opts[opt_key], (bool, np.bool_)):
                raise ValueError(
                    f"options['{opt_key}'] must be numeric, got boolean {opts[opt_key]!r}."
                )

        # -------------------------------------------------------------
        # PRECEDENCE RULE IMPLEMENTATION:
        # 1. Manifest Mode (Highest): manifest scenario defines B and rho.
        #    Options conflicting with manifest values raise ValueError.
        # 2. Pinned Constructor: if B or rho passed to __init__, conflicting
        #    options raise ValueError.
        # 3. Dynamic Mode: options["bed_capacity"] and options["rho"] apply.
        # -------------------------------------------------------------

        if manifest_mode:
            scenario = self._load_manifest_scenario(seed=seed_int)
            manifest_B = int(scenario["bed_capacity"])
            manifest_rho = float(scenario["workload_rho"])

            # Conflict checks with options
            if "bed_capacity" in opts and int(opts["bed_capacity"]) != manifest_B:
                raise ValueError(
                    f"options['bed_capacity']={opts['bed_capacity']} conflicts with "
                    f"manifest scenario bed_capacity={manifest_B}."
                )
            if "B" in opts and int(opts["B"]) != manifest_B:
                raise ValueError(
                    f"options['B']={opts['B']} conflicts with manifest scenario bed_capacity={manifest_B}."
                )
            if "rho" in opts and abs(float(opts["rho"]) - manifest_rho) > 1e-5:
                raise ValueError(
                    f"options['rho']={opts['rho']} conflicts with manifest scenario workload_rho={manifest_rho}."
                )
            if "workload_rho" in opts and abs(float(opts["workload_rho"]) - manifest_rho) > 1e-5:
                raise ValueError(
                    f"options['workload_rho']={opts['workload_rho']} conflicts with manifest workload_rho={manifest_rho}."
                )

            self.B = manifest_B
            self.rho = manifest_rho
        else:
            # Pinned constructor vs Options conflict check
            if self._fixed_B is not None:
                if "bed_capacity" in opts and int(opts["bed_capacity"]) != self._fixed_B:
                    raise ValueError(
                        f"options['bed_capacity']={opts['bed_capacity']} conflicts with "
                        f"constructor-pinned capacity B={self._fixed_B}."
                    )
                if "B" in opts and int(opts["B"]) != self._fixed_B:
                    raise ValueError(
                        f"options['B']={opts['B']} conflicts with constructor-pinned capacity B={self._fixed_B}."
                    )
                self.B = self._fixed_B
            elif "bed_capacity" in opts or "B" in opts:
                b_opt = opts.get("bed_capacity", opts.get("B"))
                b_val = int(b_opt)
                if b_val not in self.env_config.bed_capacities:
                    raise ValueError(f"options bed capacity {b_val} must be in {self.env_config.bed_capacities}.")
                self.B = b_val
            else:
                self.B = int(self.rng.choice(self.env_config.train_capacities))

            if self._fixed_rho is not None:
                if "rho" in opts and abs(float(opts["rho"]) - self._fixed_rho) > 1e-5:
                    raise ValueError(
                        f"options['rho']={opts['rho']} conflicts with constructor-pinned rho={self._fixed_rho}."
                    )
                if "workload_rho" in opts and abs(float(opts["workload_rho"]) - self._fixed_rho) > 1e-5:
                    raise ValueError(
                        f"options['workload_rho']={opts['workload_rho']} conflicts with constructor-pinned rho={self._fixed_rho}."
                    )
                self.rho = self._fixed_rho
            elif "rho" in opts or "workload_rho" in opts:
                r_opt = opts.get("rho", opts.get("workload_rho"))
                r_val = float(r_opt)
                if r_val <= 0:
                    raise ValueError(f"options rho {r_val} must be positive.")
                self.rho = r_val
            else:
                self.rho = float(self.rng.uniform(
                    self.scenarios_config.exp_A_rho_min,
                    self.scenarios_config.exp_A_rho_max,
                ))

        if "reward_id" in opts:
            r_opt = str(opts["reward_id"]).upper()
            if r_opt not in {"R1", "R2", "R3"}:
                raise ValueError(f"Invalid reward_id in options: '{r_opt}'")
            self.reward_id = r_opt

        self.arrival_gen = ArrivalGenerator(
            rng=self.arrival_rng,
            rho=self.rho,
            B=self.B,
            env_config=self.env_config,
            E_S_rounded_override=self._E_S_rounded_override,
        )

        # Reset episode state
        self.free_beds = self.B
        self.admitted_patients = []
        self.queues = {"critical": [], "urgent": [], "standard": []}
        self.current_hour = 0
        self.measured_waits = 0
        self.next_patient_id = 1
        self.arrivals_ring = deque(maxlen=24)
        self._episode_patients = []
        self._hourly_occupancies = []

        # Pre-fill arrivals_ring with 24 zeros
        for _ in range(24):
            self.arrivals_ring.append(0)

        # Execute 168-hour Fixed Priority burn-in
        self._run_burn_in()

        # At start of measured hour 0:
        self._discharge_ready_patients()
        new_arr = self._generate_arrivals(hour=0, is_burn_in=False)
        self.arrivals_ring.append(len(new_arr))

        obs = self._build_obs()
        info = self._build_info(
            event="reset",
            hour=0,
            time_advanced=False,
            truncated=False,
            arrivals_this_step=len(new_arr),
        )
        return obs, info

    def _run_burn_in(self) -> None:
        """
        Execute 168 hours of burn-in governed by Fixed Priority (README §4.1, §6.3).
        Maintains rolling 24-hour arrival history (Decision J.2).
        """
        burn_in_hours = self.env_config.burn_in_hours
        for h in range(burn_in_hours):
            burn_in_hour = -(burn_in_hours - h)

            # 1. Start of burn-in hour: Discharges & new arrivals
            self._discharge_ready_patients()
            new_arrivals = self._generate_arrivals(hour=burn_in_hour, is_burn_in=True)
            self.arrivals_ring.append(len(new_arrivals))

            # 2. Fixed Priority admissions until WAIT (action 3)
            while True:
                action = self._fixed_priority_action()
                if action == 3:
                    break
                class_keys = ["critical", "urgent", "standard"]
                class_key = class_keys[action]
                patient = self.queues[class_key].pop(0)
                admit_patient(patient)
                self.admitted_patients.append(patient)
                self.free_beds -= 1

            # 3. Step 3a: Deterioration on unadmitted queue
            all_waiting: list[Patient] = []
            for k in ("critical", "urgent", "standard"):
                all_waiting.extend(self.queues[k])
            surviving, deteriorated, _ = sample_adverse_events(
                all_waiting, self.hazard_rng, self.env_config
            )
            self.queues = {"critical": [], "urgent": [], "standard": []}
            for p in surviving:
                self.queues[p.patient_class.key].append(p)

            # 4. Step 3b: Progress clocks
            for p in surviving:
                tick_waiting(p)
            for p in self.admitted_patients:
                tick_treatment(p)

            # 5. Step 3c: SLA evaluation (no rewards during burn-in)
            for p in surviving:
                evaluate_sla_breaches([p], self.env_config)

    def _discharge_ready_patients(self) -> list[Patient]:
        still_in_bed: list[Patient] = []
        discharged: list[Patient] = []
        for p in self.admitted_patients:
            if is_ready_for_discharge(p):
                discharged.append(p)
                self.free_beds += 1
            else:
                still_in_bed.append(p)
        self.admitted_patients = still_in_bed
        return discharged

    def _generate_arrivals(self, hour: int, is_burn_in: bool) -> list[Patient]:
        assert self.arrival_gen is not None
        new_patients, next_id = self.arrival_gen.generate_hour(
            arrival_hour=hour,
            next_patient_id=self.next_patient_id,
            is_burn_in=is_burn_in,
        )
        self.next_patient_id = next_id
        self._episode_patients.extend(new_patients)
        for p in new_patients:
            self.queues[p.patient_class.key].append(p)
        return new_patients

    def _build_obs(self) -> np.ndarray:
        return build_observation(
            free_beds=self.free_beds,
            B=self.B,
            admitted_patients=self.admitted_patients,
            queues=self.queues,
            arrivals_last_24h=sum(self.arrivals_ring),
            env_config=self.env_config,
        )

    def _get_queue_heads(self) -> dict[int, dict[str, Any] | None]:
        """
        Return the head patient metadata for each class queue (FIFO order: oldest arrival).
        Enables Member 2 FCFS tie-breaking by lowest patient ID (README §8.1.2).
        Anti-leakage: sampled continuous stay duration is strictly hidden.
        """
        heads: dict[int, dict[str, Any] | None] = {}
        for class_int, class_key in enumerate(["critical", "urgent", "standard"]):
            q = self.queues[class_key]
            if len(q) > 0:
                p = q[0]
                heads[class_int] = {
                    "patient_id": p.patient_id,
                    "waiting_age": p.waiting_time,
                    "arrival_hour": p.arrival_hour,
                    "patient_class": int(p.patient_class),
                }
            else:
                heads[class_int] = None
        return heads

    def _get_raw_max_waits(self) -> dict[int, float]:
        """
        Return unclipped max waiting age in hours for each priority class.
        Required by Member 2 Severity-Weighted Greedy (README §8.1.4).
        """
        raw_waits: dict[int, float] = {}
        for class_int, class_key in enumerate(["critical", "urgent", "standard"]):
            q = self.queues[class_key]
            if len(q) > 0:
                raw_waits[class_int] = float(max(p.waiting_time for p in q))
            else:
                raw_waits[class_int] = 0.0
        return raw_waits

    def _build_info(
        self,
        event: str,
        hour: int,
        time_advanced: bool,
        reward: float = 0.0,
        reward_breakdown: RewardBreakdown | None = None,
        adverse_counts: dict[str, int] | None = None,
        sla_breach_counts: dict[str, int] | None = None,
        arrivals_this_step: int = 0,
        discharged_count: int = 0,
        truncated: bool = False,
        admission_patient: Patient | None = None,
        hour_closing: int | None = None,
    ) -> dict[str, Any]:
        """
        Unified info dictionary satisfying contracts for Members 2, 4, and 5.
        `episode_complete` strictly represents `bool(terminated or truncated)`.
        `hour` and `simulated_hour` represent the active decision hour.
        `hour_closing` preserves the closed hour evaluated during WAIT transitions.
        """
        q_counts_int = {
            0: len(self.queues["critical"]),
            1: len(self.queues["urgent"]),
            2: len(self.queues["standard"]),
        }
        adv_counts = adverse_counts or {"critical": 0, "urgent": 0, "standard": 0}
        adv_counts_int = {0: adv_counts["critical"], 1: adv_counts["urgent"], 2: adv_counts["standard"]}

        sla_counts = sla_breach_counts or {"critical": 0, "urgent": 0, "standard": 0}
        sla_counts_int = {0: sla_counts["critical"], 1: sla_counts["urgent"], 2: sla_counts["standard"]}

        effective_hour_closing = hour_closing if hour_closing is not None else hour

        info: dict[str, Any] = {
            # Standard diagnostics
            "event": event,
            "hour": hour,
            "simulated_hour": hour,
            "hour_closing": effective_hour_closing,
            "time_advanced": time_advanced,
            "measured_waits": self.measured_waits,
            "action_mask": self.action_masks(),
            "free_beds": self.free_beds,
            "occupied_beds": len(self.admitted_patients),
            "bed_capacity": self.B,
            "workload_rho": self.rho,
            "scenario_seed": self._current_seed,
            "episode_complete": bool(truncated),  # MediAlloc uses horizon truncation
            # Queue metadata
            "queue_counts": q_counts_int,
            "queue_counts_by_name": {k: len(v) for k, v in self.queues.items()},
            "queue_heads": self._get_queue_heads(),
            "raw_max_wait_hours": self._get_raw_max_waits(),
            # Transition outcomes
            "arrivals_this_step": arrivals_this_step,
            "discharged_count": discharged_count,
            "adverse_counts": adv_counts,
            "adverse_counts_by_class": adv_counts_int,
            "sla_breach_counts": sla_counts,
            "sla_breach_counts_by_class": sla_counts_int,
            # Reward details
            "reward": reward,
            "reward_id": self.reward_id,
            "reward_breakdown": reward_breakdown,
            "arrivals_last_24h": sum(self.arrivals_ring),
            "truncated": truncated,
        }

        if admission_patient is not None:
            info["patient_id"] = admission_patient.patient_id
            info["patient_class"] = int(admission_patient.patient_class)

        if truncated:
            info.update(self._compute_final_cohort_metrics())

        return info

    def _compute_final_cohort_metrics(self) -> dict[str, Any]:
        """
        Compute measured-cohort metrics (excluding burn-in carryover patients)
        using README §10.1 / §10.3 and Member 5 metrics.py conventions.
        Fractions (adverse_rate, sla_*, bed_utilization) are returned in [0.0, 1.0].
        """
        cohort = [p for p in self._episode_patients if not p.is_burn_in_patient]
        n_measured = len(cohort)

        adverse_by_class: dict[int, int] = {0: 0, 1: 0, 2: 0}
        adherent_by_class: dict[int, int] = {0: 0, 1: 0, 2: 0}
        breached_by_class: dict[int, int] = {0: 0, 1: 0, 2: 0}
        censored_by_class: dict[int, int] = {0: 0, 1: 0, 2: 0}

        class_keys = ("critical", "urgent", "standard")
        weights_by_int = {
            idx: float(self.env_config.class_weights[key])
            for idx, key in enumerate(class_keys)
        }
        thresholds_by_int = {
            idx: float(self.env_config.T_SLA_k[key])
            for idx, key in enumerate(class_keys)
        }

        for p in cohort:
            c_int = int(p.patient_class)
            t_sla = thresholds_by_int[c_int]
            if p.has_deteriorated:
                adverse_by_class[c_int] += 1
                breached_by_class[c_int] += 1
            elif p.is_admitted:
                if p.waiting_time <= t_sla:
                    adherent_by_class[c_int] += 1
                else:
                    breached_by_class[c_int] += 1
            else:
                if p.waiting_time > t_sla:
                    breached_by_class[c_int] += 1
                else:
                    censored_by_class[c_int] += 1

        if n_measured > 0:
            weighted_adverse = sum(weights_by_int[c] * adverse_by_class[c] for c in (0, 1, 2))
            war = float(weighted_adverse / n_measured)
            adverse_rate = float(sum(adverse_by_class.values()) / n_measured)
        else:
            war = 0.0
            adverse_rate = 0.0

        sla_fracs: dict[int, float] = {}
        for c in (0, 1, 2):
            denom = adherent_by_class[c] + breached_by_class[c]
            sla_fracs[c] = float(adherent_by_class[c] / denom) if denom > 0 else 1.0

        if self._hourly_occupancies and self.B > 0:
            bed_utilization = float(
                (sum(self._hourly_occupancies) / len(self._hourly_occupancies)) / self.B
            )
        else:
            bed_utilization = 0.0

        return {
            "war": war,
            "adverse_rate": adverse_rate,
            "sla_critical": sla_fracs[0],
            "sla_urgent": sla_fracs[1],
            "sla_standard": sla_fracs[2],
            "bed_utilization": bed_utilization,
            "cohort_counts": {
                "measured_arrivals": n_measured,
                "adverse_by_class": adverse_by_class,
                "adherent_by_class": adherent_by_class,
                "breached_by_class": breached_by_class,
                "right_censored_by_class": censored_by_class,
            },
        }

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """
        Execute one action:
          0, 1, 2: Zero-time admission substeps
          3: WAIT (advances simulated hour through 6-step event sequence)
        """
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise ValueError(
                f"Action must be an integer in {{0, 1, 2, 3}}; got {action!r} ({type(action).__name__})."
            )

        action_int = int(action)
        n_actions = int(self.action_space.n)
        if action_int < 0 or action_int >= n_actions:
            raise ValueError(
                f"Action {action_int} is out of bounds for Discrete({n_actions}); must be in {{0, 1, 2, 3}}."
            )

        mask = self.action_masks()
        if not mask[action_int]:
            raise ValueError(
                f"Action {action_int} is invalid in current state. Mask: {mask.tolist()}"
            )

        # Zero-time admission substep (action in {0, 1, 2})
        if action_int in (0, 1, 2):
            class_keys = ["critical", "urgent", "standard"]
            class_key = class_keys[action_int]
            patient = self.queues[class_key].pop(0)  # Oldest first
            admit_patient(patient)
            self.admitted_patients.append(patient)
            self.free_beds -= 1

            obs = self._build_obs()
            info = self._build_info(
                event="admission",
                hour=self.current_hour,
                time_advanced=False,
                reward=0.0,
                truncated=False,
                admission_patient=patient,
            )
            return obs, 0.0, False, False, info

        # WAIT (action == 3) — Corrected 6-step sequence (README §6.3)
        hour_closing = self.current_hour

        # Step 3a: Deterioration on unadmitted queue
        all_waiting: list[Patient] = []
        for k in ("critical", "urgent", "standard"):
            all_waiting.extend(self.queues[k])

        surviving, deteriorated, adverse_counts = sample_adverse_events(
            all_waiting, self.hazard_rng, self.env_config
        )
        self.queues = {"critical": [], "urgent": [], "standard": []}
        for p in surviving:
            self.queues[p.patient_class.key].append(p)

        # Step 3b: Progress clocks
        for p in surviving:
            tick_waiting(p)
        for p in self.admitted_patients:
            tick_treatment(p)

        # Step 3c: SLA & Reward
        sla_breach_counts = evaluate_sla_breaches(surviving, self.env_config)
        queue_counts = {k: len(v) for k, v in self.queues.items()}

        reward_breakdown: RewardBreakdown = compute_reward(
            reward_id=self.reward_id,
            queue_counts=queue_counts,
            adverse_counts=adverse_counts,
            sla_breach_counts=sla_breach_counts,
            class_weights=self.env_config.class_weights,
            rewards_config=self.rewards_config,
        )
        step_reward = reward_breakdown["total"]

        # Step 3d: Advance clock & check truncation
        self._hourly_occupancies.append(len(self.admitted_patients))
        self.measured_waits += 1
        self.current_hour += 1

        if self.measured_waits == self.env_config.measured_hours:
            obs = self._build_obs()
            info = self._build_info(
                event="wait",
                hour=self.current_hour,
                hour_closing=hour_closing,
                time_advanced=True,
                reward=step_reward,
                reward_breakdown=reward_breakdown,
                adverse_counts=adverse_counts,
                sla_breach_counts=sla_breach_counts,
                arrivals_this_step=0,
                discharged_count=0,
                truncated=True,
            )
            return obs, step_reward, False, True, info

        # Step 3e: Start of Hour t+1 — Discharge & New Arrivals
        discharged = self._discharge_ready_patients()
        new_arrivals = self._generate_arrivals(hour=self.current_hour, is_burn_in=False)
        self.arrivals_ring.append(len(new_arrivals))

        # Step 3f: Return Next Decision Observation
        obs = self._build_obs()
        info = self._build_info(
            event="wait",
            hour=self.current_hour,
            hour_closing=hour_closing,
            time_advanced=True,
            reward=step_reward,
            reward_breakdown=reward_breakdown,
            adverse_counts=adverse_counts,
            sla_breach_counts=sla_breach_counts,
            arrivals_this_step=len(new_arrivals),
            discharged_count=len(discharged),
            truncated=False,
        )
        return obs, step_reward, False, False, info


# ---------------------------------------------------------------------------
# Factory Functions & Standard Aliases
# Compatible with Member 4's resolve_env_factory() in training/_common.py
# ---------------------------------------------------------------------------


def make_env(
    reward_id: str = "R1",
    B: int | None = None,
    rho: float | None = None,
    manifest_path: Path | str | None = None,
    config_dir: str | Path | None = None,
    E_S_rounded_override: float | None = None,
    seed_role: str | None = None,
    **kwargs: Any,
) -> ICUEnvironment:
    """
    Stable environment factory compatible with Member 4's resolve_env_factory().
    """
    return ICUEnvironment(
        reward_id=reward_id,
        B=B,
        rho=rho,
        manifest_path=manifest_path,
        config_dir=config_dir,
        E_S_rounded_override=E_S_rounded_override,
        seed_role=seed_role,
        **kwargs,
    )


create_env = make_env
ICUEnv = ICUEnvironment
MediAllocEnv = ICUEnvironment
