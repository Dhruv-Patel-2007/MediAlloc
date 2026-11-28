# Interface Requests & Cross-Member Contracts
**Initiated by:** Member 1 (Environment & Integration Lead)  
**Specification:** MediAlloc v3.3.2

---

### Request 1: Fixed Priority Policy Sharing
- **Date:** 2026-11-27
- **Target:** Member 2 (`src/medialloc/baselines/fixed_priority.py`)
- **Status:** **ADOPTED BY MEMBER 1**
- **Resolution:** Member 1's `ICUEnvironment._fixed_priority_action()` now imports and delegates to Member 2's `fixed_priority_select_action(action_mask)`. Burn-in execution and Member 2's baseline policy now share identical transition dynamics.

---

### Request 2: Calibration of $E[S_{\text{rounded}}]$ and Hazard Parameters
- **Date:** 2026-11-27
- **Target:** Member 2 (`src/medialloc/evaluation/calibrate.py`, `results/freeze_record.json`)
- **Status:** OPEN (Mandatory Phase 3 Freeze Gate)
- **Context:** `configs/environment.yaml` holds `E_S_rounded: null`. `arrivals.py` raises `ConfigError` unless an explicit smoke-test override is supplied.
- **Proposal:** Member 2 runs calibration to measure empirical $E[S_{\text{rounded}}]$ and calibrate $(p_{0,k}, T_{\text{haz},k})$ to 5–15% adverse rate at $\rho \ge 1.0$, writing to `freeze_record.json`. Member 1 will then populate the config before final training.

---

### Request 3: Step Info Dictionary Schema
- **Date:** 2026-11-27
- **Target:** Members 2 & 5 (`tests/test_environment_contract.py`, `src/medialloc/metrics.py`)
- **Status:** **IMPLEMENTED BY MEMBER 1**
- **Resolution:** `ICUEnvironment` outputs unified `info` dictionary containing `hour`, `action_mask`, `free_beds`, `occupied_beds`, `bed_capacity`, `workload_rho`, `queue_counts` (with integer class keys), `queue_heads` (for FCFS tie-breaking), `raw_max_wait_hours` (for Severity-Weighted Greedy), and `episode_complete` (`bool(terminated or truncated)`).

---

### Request 4: Scenario Manifest JSON Schema
- **Date:** 2026-11-27
- **Target:** Member 2 (`data/scenario_manifests/*.json`)
- **Status:** **ADOPTED BY MEMBER 1**
- **Resolution:** Member 1's `_load_manifest_scenario()` strictly parses Member 2's schema: top-level `"scenarios"` list with `scenario_id`, `bed_capacity`, `workload_rho`, `scenario_seed`, `burn_in_hours=168`, `measured_hours=336`, enforcing boolean rejection and duplicate detection.

---

### Request 5: Seed Range Agreement & Manifest Alignment
- **Date:** 2026-11-27
- **Target:** Members 2, 3, 4 (`configs/scenarios.yaml`)
- **Status:** **ALIGNED IN CONFIG**
- **Resolution:** Member 1's `scenarios.yaml` has been updated to match Member 2's manifest seeds:
  - Validation: `[100000, 199999]` (encloses `[100001..100075]`)
  - Test: `[200000, 299999]` (encloses `[200001..200075]`)
  - Training: `[0, 99999]`

---

### Request 1.5: Training Seed Stream Isolation & Inventory
- **Date:** 2026-11-27
- **Target:** Member 4 (`src/medialloc/training/_common.py`)
- **Status:** **ALIGNED WITH MEMBER 4 (`feat/dqn-ppo` @ `234c3a5` / `044ff13`)**
- **Resolution:** Member 4 implemented `EpisodeSeedStream` with `seed_max=99999`, `excluded_seeds`, calibration seed exclusion, and training seed inventory export/verification.

---

### Request 1.6: Episode Patient Ledger, Occupancy History & Terminal `final_info` Cohort Metrics
- **Date:** 2026-11-28
- **Target:** Members 3, 4, 5 (`evaluate_q_learning.py`, `training/_common.py`, `metrics.py`)
- **Status:** **IMPLEMENTED BY MEMBER 1 (`feat/env`)**
- **Resolution:** `ICUEnvironment` now exposes `get_episode_patients()`, `all_patients`, and `hourly_occupancies` (recorded at each of the 336 measured `WAIT` transitions after admissions and before next-hour discharges). At `truncated=True`, `final_info` includes `war`, `adverse_rate`, `sla_critical`, `sla_urgent`, `sla_standard`, `bed_utilization` (fractions in `[0.0, 1.0]`), and `cohort_counts` (excluding burn-in carryover patients).
- **Unit Conversion Requirement (M4/M5):** `final_info` reports `adverse_rate`, `sla_critical`, `sla_urgent`, `sla_standard`, and `bed_utilization` as unitless fractions in `[0.0, 1.0]`, whereas Member 5's `metrics.py` reports percentages in `[0.0, 100.0]` (e.g., `sla_adherence_pct`). Member 4/5 consumers comparing or displaying `final_info` alongside `metrics.py` percentage outputs must multiply those fraction fields by `100.0` (or compute directly from `cohort_counts` / `get_episode_patients()`).

---

### Request 1.7: Calibration Seed Tier (`[300000, 399999]`), `E_S_rounded: 41.301977` & Permanent M2 Regression Tests
- **Date:** 2026-11-28
- **Target:** Member 2 (`src/medialloc/evaluation/calibrate.py`, `tests/`)
- **Status:** **IMPLEMENTED BY MEMBER 1 (`feat/env`); COORDINATION PENDING M2**
- **Resolution:**
  - `configs/scenarios.yaml` and `ScenariosConfig` now enforce 4-tier disjoint seed ranges: `training [0, 99999]`, `validation [100000, 199999]`, `test [200000, 299999]`, and `calibration [300000, 399999]`.
  - `ICUEnvironment` supports `seed_role="calibration"`, rejects reserved estimator seed `340001` across all episode-seed and manifest paths, and enforces role-specific manifest seed ranges.
  - `configs/environment.yaml` sets `E_S_rounded: 41.301977` (M2 empirical estimate, N=1,000,000, estimator seed `340001`); hazard parameters remain at README starting values pending M2's hazard calibration and `freeze_record.json`.
  - **Test Coordination:** Member 1's scratch regression coverage (`scratch/test_calibration_seed_tier.py`, `scratch/test_p0_ledger_metrics.py`, `scratch/test_action_validation_regression.py`, `scratch/test_burnin_timestamp_regression.py`, `scratch/test_wait_hour_regression.py`) should be migrated into M2-owned `tests/` upon branch integration.

---

### Request 6: Exclusion of Carryover Patients from Metrics
- **Date:** 2026-11-27
- **Target:** Member 5 (`src/medialloc/metrics.py`)
- **Status:** PENDING MEMBER 5
- **Context:** Patients arriving during the 168-hour burn-in are flagged with `is_burn_in_patient=True`.
- **Proposal:** Member 5's metric aggregators must filter out burn-in carryover patients from cohort numerators and denominators.

---

### Request 7: Requirements.txt Synchronization
- **Date:** 2026-11-27
- **Target:** Team
- **Status:** ACKNOWLEDGED

---

### Request 8: Do Not Wrap ICUEnvironment with TimeLimit
- **Date:** 2026-11-27
- **Target:** Member 4 (`src/medialloc/agents/ppo.py`, `src/medialloc/agents/dqn.py`)
- **Status:** CONFIRMED COMPATIBLE WITH MEMBER 4
- **Resolution:** Member 4's `run_episode` uses native Gymnasium `truncated` signal without adding `TimeLimit`.
