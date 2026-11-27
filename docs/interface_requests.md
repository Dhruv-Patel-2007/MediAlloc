# Interface Requests & Cross-Member Contracts
**Initiated by:** Member 1 (Environment & Integration Lead)  
**Specification:** MediAlloc v3.3.2

---

### Request 1: Fixed Priority Policy Sharing
- **Date:** 2026-11-27
- **Target:** Member 2 (`src/medialloc/baselines/fixed_priority.py`)
- **Context:** `ICUEnvironment._run_burn_in()` implements private Fixed Priority logic (Critical -> Urgent -> Standard -> WAIT, oldest first).
- **Proposal:** Member 2's baseline should wrap or match this exact logic so that burn-in dynamics and baseline evaluation share identical transition characteristics.
- **Integration Impact:** Ensures zero distribution shift between burn-in steady-state and baseline policy execution.

---

### Request 2: Calibration of $E[S_{\text{rounded}}]$ and Hazard Parameters
- **Date:** 2026-11-27
- **Target:** Member 2 (`src/medialloc/evaluation/calibrate.py`, `results/freeze_record.json`)
- **Context:** `configs/environment.yaml` holds `E_S_rounded: null`. `arrivals.py` raises `ConfigError` unless an explicit smoke-test override is supplied.
- **Proposal:** Member 2 runs calibration to measure empirical $E[S_{\text{rounded}}]$ and calibrate $(p_{0,k}, T_{\text{haz},k})$ to 5–15% adverse rate at $\rho \ge 1.0$, writing to `freeze_record.json`. Member 1 will then populate the config before final training.
- **Integration Impact:** Mandatory freeze gate for RL training.

---

### Request 3: Step Info Dictionary Schema
- **Date:** 2026-11-27
- **Target:** Members 2 & 5 (`tests/test_environment_contract.py`, `src/medialloc/metrics.py`)
- **Context:** The environment returns raw quantities in `info`:
  - On admission: `{"event": "admission", "patient_id": int, "patient_class": int, "simulated_hour": int, "time_advanced": False}`
  - On WAIT: `{"event": "wait", "simulated_hour": int, "time_advanced": True, "measured_waits": int, "B": int, "rho": float, "reward_id": str, "reward": float, "reward_breakdown": dict, "queue_counts": dict, "bed_count": int, "free_beds": int, "adverse_counts": dict, "sla_breach_counts": dict, "arrivals_this_step": int, "discharged_count": int, "arrivals_last_24h": int, "truncated": bool}`
- **Proposal:** Members 2 and 5 use these standardized keys. Raw quantities only; Member 5 computes cohort metrics (WAR, SLA) in `metrics.py`.
- **Integration Impact:** Stable interface for testing and evaluation pipelines.

---

### Request 4: Scenario Manifest JSON Schema
- **Date:** 2026-11-27
- **Target:** Member 2 (`data/scenario_manifests/*.json`)
- **Context:** `ICUEnvironment.reset()` with `manifest_path` parses scenario entries.
- **Proposal:** Format manifests as a JSON list of dictionaries:
  ```json
  [
    {"seed": 100001, "B": 10, "rho": 0.9, "episode_id": "val_001"}
  ]
  ```
- **Integration Impact:** Allows deterministic evaluation runs across all 8 policies.

---

### Request 5: Seed Range Agreement
- **Date:** 2026-11-27
- **Target:** Members 2, 3, 4 (`configs/scenarios.yaml`)
- **Context:** 3-tier seed separation guards in `ICUEnvironment.reset()` require agreed non-overlapping intervals:
  - Training: `[0, 99999]`
  - Validation: `[100000, 149999]`
  - Test: `[150000, 199999]`
- **Proposal:** Confirm these boundaries before environment freeze.

---

### Request 6: Exclusion of Carryover Patients from Metrics
- **Date:** 2026-11-27
- **Target:** Member 5 (`src/medialloc/metrics.py`)
- **Context:** Patients arriving during the 168-hour burn-in are flagged with `is_burn_in_patient=True`.
- **Proposal:** Member 5's metric aggregators must filter out burn-in carryover patients from cohort numerators and denominators.

---

### Request 7: Requirements.txt Synchronization
- **Date:** 2026-11-27
- **Target:** Team
- **Context:** Dependencies defined in `pyproject.toml`.
- **Proposal:** Keep `requirements.txt` strictly in sync with `pyproject.toml`.

---

### Request 8: Do Not Wrap ICUEnvironment with TimeLimit
- **Date:** 2026-11-27
- **Target:** Member 4 (`src/medialloc/agents/ppo.py`, `src/medialloc/agents/dqn.py`)
- **Context:** `ICUEnvironment` natively terminates at step 336 with `truncated=True`.
- **Proposal:** Do not use `gymnasium.wrappers.TimeLimit` on `ICUEnvironment` to prevent double-truncation conflicts with `MaskablePPO`.
