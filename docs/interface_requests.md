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
- **Status:** OPEN (Required for Freeze Gate Certification)
- **Context:** Member 2's freeze-gate requirement `validate_manifest_disjointness(..., require_full_isolation=True)` raises `ValueError` unless an explicit inventory of training episode seeds is verified disjoint from validation and test manifests.
- **Proposal:**
  1. Member 4 ensures `EpisodeSeedStream.next_episode_spec()` generates seeds within $[0, 99999]$ or applies rejection filtering against validation/test sets.
  2. Member 4 exports an inventory of drawn training episode seeds so Member 2 can certify `fully_isolated=True`.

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
