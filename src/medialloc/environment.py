"""
environment.py — MediAlloc v3.3.2

Gymnasium ICU bed allocation environment with 6-step WAIT event order,
zero-time admission substeps, 168-hour burn-in under Fixed Priority,
and strict 3-tier seed separation.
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
    ) -> None:
        super().__init__()

        # Configs
        self.env_config = env_config or load_environment_config()
        self.rewards_config = rewards_config or load_rewards_config()
        self.scenarios_config = scenarios_config or load_scenarios_config()

        valid_reward_ids = {"R1", "R2", "R3"}
        if reward_id not in valid_reward_ids:
            raise ValueError(f"reward_id must be in {valid_reward_ids}; got '{reward_id}'")
        self.reward_id = reward_id

        # Fixed overrides or None (for dynamic sampling)
        self._fixed_B = B
        self._fixed_rho = rho
        self._manifest_path = Path(manifest_path) if manifest_path is not None else None
        self._E_S_rounded_override = E_S_rounded_override

        # Gymnasium spaces (Decision J.4)
        self.observation_space = spaces.Box(
            low=0.0, high=3.0, shape=(13,), dtype=np.float32
        )
        self.action_space = MaskedDiscrete(4, self.action_masks)

        # Episode state variables
        self.rng: np.random.Generator = np.random.default_rng()
        self.B: int = 10
        self.rho: float = 1.0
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

    def action_masks(self) -> np.ndarray:
        """
        Return bool array shape (4,) of valid actions for ActionMasker.
        """
        q_counts = {k: len(v) for k, v in self.queues.items()}
        return compute_action_mask(self.free_beds, q_counts)

    def _check_seed_guard(self, seed: int | None, manifest_mode: bool) -> None:
        """
        Guard against cross-contamination of seed tiers (README §9.2).
        """
        if seed is None:
            return

        s_cfg = self.scenarios_config
        is_val = s_cfg.validation_seed_min <= seed <= s_cfg.validation_seed_max
        is_test = s_cfg.test_seed_min <= seed <= s_cfg.test_seed_max
        is_train = s_cfg.training_seed_min <= seed <= s_cfg.training_seed_max

        if manifest_mode:
            if is_train:
                raise ValueError(
                    f"Seed {seed} belongs to the training seed range "
                    f"[{s_cfg.training_seed_min}, {s_cfg.training_seed_max}], "
                    "cannot be used in manifest evaluation mode."
                )
        else:
            if is_val or is_test:
                raise ValueError(
                    f"Seed {seed} belongs to evaluation seed range (validation/test), "
                    "cannot be used for training episodes."
                )

    def _fixed_priority_action(self) -> int:
        """
        Private Fixed Priority policy helper for burn-in.
        Admit Critical -> Urgent -> Standard -> WAIT.
        """
        mask = self.action_masks()
        for a in (0, 1, 2):
            if mask[a]:
                return a
        return 3

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Gymnasium reset: initializes episode, runs 168h burn-in,
        and generates initial arrivals for hour 0.
        """
        super().reset(seed=seed)
        manifest_mode = self._manifest_path is not None
        self._check_seed_guard(seed, manifest_mode)

        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng()

        # Determine B and rho
        if manifest_mode:
            assert self._manifest_path is not None
            with self._manifest_path.open("r", encoding="utf-8") as fh:
                manifest_data = json.load(fh)
            # Manifest can be a list of scenarios or dict
            scenario = None
            if isinstance(manifest_data, list):
                if seed is not None:
                    for item in manifest_data:
                        if item.get("seed") == seed:
                            scenario = item
                            break
                if scenario is None and manifest_data:
                    scenario = manifest_data[0]
            elif isinstance(manifest_data, dict):
                scenario = manifest_data

            if scenario is None:
                raise ConfigError(f"Could not load scenario from {self._manifest_path}")

            self.B = int(scenario["B"])
            self.rho = float(scenario["rho"])
        else:
            if self._fixed_B is not None:
                self.B = self._fixed_B
            else:
                self.B = int(self.rng.choice(self.env_config.train_capacities))

            if self._fixed_rho is not None:
                self.rho = self._fixed_rho
            else:
                self.rho = float(self.rng.uniform(
                    self.scenarios_config.exp_A_rho_min,
                    self.scenarios_config.exp_A_rho_max,
                ))

        self.arrival_gen = ArrivalGenerator(
            rng=self.rng,
            rho=self.rho,
            B=self.B,
            env_config=self.env_config,
            E_S_rounded_override=self._E_S_rounded_override,
        )

        # Reset state
        self.free_beds = self.B
        self.admitted_patients = []
        self.queues = {"critical": [], "urgent": [], "standard": []}
        self.current_hour = 0
        self.measured_waits = 0
        self.next_patient_id = 1
        self.arrivals_ring = deque(maxlen=24)

        # Pre-fill arrivals_ring with 24 zeros
        for _ in range(24):
            self.arrivals_ring.append(0)

        # Execute 168-hour Fixed Priority burn-in
        self._run_burn_in()

        # At start of measured hour 0:
        # Process scheduled discharges from final burn-in tick
        discharged = self._discharge_ready_patients()

        # Generate initial arrivals for measured hour 0
        new_arr = self._generate_arrivals(hour=0, is_burn_in=False)
        self.arrivals_ring.append(len(new_arr))

        obs = self._build_obs()
        info = {
            "event": "reset",
            "B": self.B,
            "rho": self.rho,
            "reward_id": self.reward_id,
            "measured_waits": 0,
            "queue_counts": {k: len(v) for k, v in self.queues.items()},
            "bed_count": len(self.admitted_patients),
            "free_beds": self.free_beds,
            "arrivals_last_24h": sum(self.arrivals_ring),
        }
        return obs, info

    def _run_burn_in(self) -> None:
        """
        Execute 168 hours of burn-in governed by Fixed Priority (README §4.1, §6.3).
        Maintains rolling 24-hour arrival history (Decision J.2).
        """
        burn_in_hours = self.env_config.burn_in_hours
        for h in range(burn_in_hours):
            # 1. Fixed Priority admissions until WAIT (action 3)
            while True:
                action = self._fixed_priority_action()
                if action == 3:
                    break
                # Admit oldest waiting patient of class action
                class_keys = ["critical", "urgent", "standard"]
                class_key = class_keys[action]
                patient = self.queues[class_key].pop(0)
                admit_patient(patient)
                self.admitted_patients.append(patient)
                self.free_beds -= 1

            # 2. Step 3a: Deterioration on unadmitted queue
            all_waiting: list[Patient] = []
            for k in ("critical", "urgent", "standard"):
                all_waiting.extend(self.queues[k])
            surviving, deteriorated, _ = sample_adverse_events(
                all_waiting, self.rng, self.env_config
            )
            self.queues = {"critical": [], "urgent": [], "standard": []}
            for p in surviving:
                self.queues[p.patient_class.key].append(p)

            # 3. Step 3b: Progress clocks
            for p in surviving:
                tick_waiting(p)
            for p in self.admitted_patients:
                tick_treatment(p)

            # 4. Step 3c: SLA evaluation (no rewards during burn-in)
            for p in surviving:
                evaluate_sla_breaches([p], self.env_config)

            # 5. Step 3e: Discharges & new arrivals
            self._discharge_ready_patients()
            new_arrivals = self._generate_arrivals(hour=-(burn_in_hours - h), is_burn_in=True)
            self.arrivals_ring.append(len(new_arrivals))

    def _discharge_ready_patients(self) -> list[Patient]:
        """
        Discharge in-bed patients whose treatment is complete.
        """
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
        """
        Generate Poisson arrivals and place in respective queues.
        """
        assert self.arrival_gen is not None
        new_patients, next_id = self.arrival_gen.generate_hour(
            arrival_hour=hour,
            next_patient_id=self.next_patient_id,
            is_burn_in=is_burn_in,
        )
        self.next_patient_id = next_id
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

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """
        Execute one action:
          0, 1, 2: Zero-time admission substeps
          3: WAIT (advances simulated hour through 6-step event sequence)
        """
        mask = self.action_masks()
        if not mask[action]:
            raise ValueError(
                f"Action {action} is invalid in current state. Mask: {mask.tolist()}"
            )

        # Zero-time admission substep (action in {0, 1, 2})
        if action in (0, 1, 2):
            class_keys = ["critical", "urgent", "standard"]
            class_key = class_keys[action]
            patient = self.queues[class_key].pop(0)  # Oldest first
            admit_patient(patient)
            self.admitted_patients.append(patient)
            self.free_beds -= 1

            obs = self._build_obs()
            info = {
                "event": "admission",
                "patient_id": patient.patient_id,
                "patient_class": int(patient.patient_class),
                "simulated_hour": self.current_hour,
                "time_advanced": False,
            }
            return obs, 0.0, False, False, info

        # WAIT (action == 3) — Corrected 6-step sequence (README §6.3)
        hour_closing = self.current_hour

        # Step 3a: Deterioration on unadmitted queue
        all_waiting: list[Patient] = []
        for k in ("critical", "urgent", "standard"):
            all_waiting.extend(self.queues[k])

        surviving, deteriorated, adverse_counts = sample_adverse_events(
            all_waiting, self.rng, self.env_config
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
        self.measured_waits += 1
        self.current_hour += 1

        if self.measured_waits == self.env_config.measured_hours:
            obs = self._build_obs()
            info = {
                "event": "wait",
                "simulated_hour": hour_closing,
                "time_advanced": True,
                "measured_waits": self.measured_waits,
                "B": self.B,
                "rho": self.rho,
                "reward_id": self.reward_id,
                "reward": step_reward,
                "reward_breakdown": reward_breakdown,
                "queue_counts": queue_counts,
                "bed_count": len(self.admitted_patients),
                "free_beds": self.free_beds,
                "adverse_counts": adverse_counts,
                "sla_breach_counts": sla_breach_counts,
                "arrivals_this_step": 0,
                "discharged_count": 0,
                "arrivals_last_24h": sum(self.arrivals_ring),
                "truncated": True,
            }
            return obs, step_reward, False, True, info

        # Step 3e: Start of Hour t+1 — Discharge & New Arrivals
        discharged = self._discharge_ready_patients()
        new_arrivals = self._generate_arrivals(hour=self.current_hour, is_burn_in=False)
        self.arrivals_ring.append(len(new_arrivals))

        # Step 3f: Return Next Decision Observation
        obs = self._build_obs()
        info = {
            "event": "wait",
            "simulated_hour": hour_closing,
            "time_advanced": True,
            "measured_waits": self.measured_waits,
            "B": self.B,
            "rho": self.rho,
            "reward_id": self.reward_id,
            "reward": step_reward,
            "reward_breakdown": reward_breakdown,
            "queue_counts": {k: len(v) for k, v in self.queues.items()},
            "bed_count": len(self.admitted_patients),
            "free_beds": self.free_beds,
            "adverse_counts": adverse_counts,
            "sla_breach_counts": sla_breach_counts,
            "arrivals_this_step": len(new_arrivals),
            "discharged_count": len(discharged),
            "arrivals_last_24h": sum(self.arrivals_ring),
            "truncated": False,
        }
        return obs, step_reward, False, False, info
