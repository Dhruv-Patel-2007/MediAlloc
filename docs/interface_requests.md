# MediAlloc — Member 2 Interface Requests & Cross-Member Coordination
**Role:** Member 2 — Testing, Baselines & Calibration Lead  
**Specification:** Master Blueprint v3.3.2 & Mutual Contract  
**Branch:** `feat/tests-baselines`  
**Date:** 2026-11-27  
**Status:** Open Requests — Awaiting Confirmation from Members 1, 3, 4, 5

---

## 1. Overview and Purpose

This document formally records all cross-member interface requirements, schema agreements, and coordination proposals owned or requested by Member 2.

In accordance with Section A1 of the MediAlloc Mutual Contract and Master README v3.3.2:
- No member may silently invent missing interfaces or assume cross-member adoption without written confirmation.
- Files owned by other members must never be modified directly.
- Shared interfaces must be documented, agreed upon, and verified against tests.

---

## 2. Interface Requests to Member 1 (Environment & Integration Lead)

### Request 1.1: `Patient` Data Structure & Tracking Attributes
**Target File:** `src/medialloc/patients.py`  
**Purpose:** Enable exact cohort membership filtering, SLA breach evaluation, wait-time computation, and adverse-exit tracking across baselines and metrics.

**Requested Class Attributes:**
```python
class Patient:
    id: int                         # Unique patient identifier within the scenario/episode
    patient_class: int              # Priority class: 0 (Critical), 1 (Urgent), 2 (Standard)
    arrival_hour: int               # Simulated hour of arrival (-168..335)
    waiting_age: int                # Accumulated hours in queue (w)
    sampled_stay: int               # Sampled treatment duration in bed hours: max(1, ceil(S))
    elapsed_treatment: int          # Accumulated hours in ICU bed (e)
    
    # State tracking attributes (Required):
    admission_hour: int | None      # Simulated hour admitted to bed, or None if not admitted
    adverse_exit: bool              # True if patient experienced adverse deterioration exit
    adverse_exit_hour: int | None   # Simulated hour of adverse exit, or None if did not deteriorate
    sla_breached: bool              # True if waiting_age > T_SLA,k at any point
```

**Justification:**
- `arrival_hour` is strictly required to determine measured cohort membership ($0 \le \text{arrival\_hour} < 336$) vs. burn-in carryover ($\text{arrival\_hour} < 0$).
- `admission_hour` and `adverse_exit_hour` are required to compute true wait times without guessing.
- `adverse_exit` is required to compute class-specific adverse counts for WAR without conflating with discharges.

---

### Request 1.2: Environment `info` Dictionary Contract & Queue-Head Inspection
**Target File:** `src/medialloc/environment.py`  
**Purpose:** Enable First-Come, First-Served (FCFS) tie-breaking and exact Severity-Weighted Greedy evaluation.

**Required `info` Keys:**
```python
info = {
    "hour": int,                    # Current measured hour (0..336)
    "action_mask": np.ndarray,      # bool array of shape (4,)
    "free_beds": int,               # Current unoccupied bed count
    "occupied_beds": int,           # Current occupied bed count
    "bed_capacity": int,            # B in {8, 9, 10, 11, 12}
    "workload_rho": float,          # Offered load rho
    "queue_counts": dict[int, int], # {0: n_crit, 1: n_urg, 2: n_std}
    "scenario_seed": int | None,
    "episode_complete": bool,
    
    # Critical additions requested by Member 2:
    "queue_heads": dict[int, dict[str, Any] | None],
    "raw_max_wait_hours": dict[int, float],
}
```

**Detail on `queue_heads`:**
Each class queue is managed in FIFO order (oldest arrival first). Therefore, the globally oldest waiting patient across the entire ICU is guaranteed to be among the heads of the non-empty queues.
```python
info["queue_heads"] = {
    0: {"patient_id": int, "waiting_age": int, "arrival_hour": int, "patient_class": int} | None,
    1: {"patient_id": int, "waiting_age": int, "arrival_hour": int, "patient_class": int} | None,
    2: {"patient_id": int, "waiting_age": int, "arrival_hour": int, "patient_class": int} | None,
}
```
*Rationale:* README Section 8.1.2 mandates that FCFS selects the globally oldest waiting patient, breaking ties using the **lowest patient ID**. Without `patient_id` and exact `waiting_age` / `arrival_hour` at the queue heads, deterministic tie-breaking cannot be implemented.

**Detail on `raw_max_wait_hours`:**
```python
info["raw_max_wait_hours"] = {
    0: float,  # Unclipped max waiting age in hours for Critical (0.0 if empty)
    1: float,  # Unclipped max waiting age in hours for Urgent (0.0 if empty)
    2: float,  # Unclipped max waiting age in hours for Standard (0.0 if empty)
}
```
*Rationale:* Observation features `obs[5], obs[6], obs[7]` are normalized and capped: $f = \min(3, w_{\max, k} / T_{\text{SLA}, k})$. In congested conditions where $w_{\max} \ge 3 \cdot T_{\text{SLA}}$, the observation is saturated at $3.0$ and cannot be inverted to recover the true waiting age. README Section 8.1.4 requires Severity-Weighted Greedy to use $p_k(w_{\max, k})$. Supplying `raw_max_wait_hours` prevents approximation error.

---

### Request 1.3: Production Gamma Stay Sampler Function Export
**Target File:** `src/medialloc/patients.py` or `src/medialloc/arrivals.py`  
**Purpose:** Accurate measurement of empirical rounded stay $E[S_{\text{rounded}}]$.

**Requested Function Signature:**
```python
def sample_treatment_duration(
    patient_class: int,
    rng: np.random.Generator
) -> int:
    """
    Samples continuous stay S ~ Gamma(alpha, theta_k) with CV=0.6,
    alpha = 1 / CV^2 = 2.77778, theta_k = nominal_mean[k] / alpha.
    Applies ceiling rounding: max(1, ceil(S)).
    Returns ceiled integer hours.
    """
```
*Rationale:* README Section 4.3 mandates: *"Member 2 must empirically measure $E[S_{\text{rounded}}]$ from the exact sampler during calibration... and use that empirical mean for all arrival rate calculations."* To prevent discrepancies between simulation and calibration, Member 2 will not implement a parallel production sampler and requests this exact function from Member 1.

---

### Request 1.4: Proposal for Shared Fixed Priority Action Selector
**Target File:** `src/medialloc/baselines/fixed_priority.py`  
**Proposed Interface:**
```python
def fixed_priority_select_action(action_mask: np.ndarray) -> int:
    """
    Evaluates action_mask in strict priority order:
    Critical (0) -> Urgent (1) -> Standard (2) -> WAIT (3).
    Returns chosen action index (0, 1, 2, or 3).
    """
```
**Status:** **PROPOSED — Awaiting Confirmation from Member 1 and Member 3**  
- Member 2 provides this function within `src/medialloc/baselines/fixed_priority.py`.
- **Request to Member 1:** Confirm if Member 1 will import this function for the 168-hour burn-in phase.
- **Request to Member 3:** Confirm if Member 3 will import this function for the Q-Learning fallback when state visit count $< 5$.
- *Note:* Adoption is optional. If Member 1 or Member 3 prefer an internal implementation, Member 2 will maintain this strictly within `FixedPriorityPolicy`.

---

## 3. Interface Requests to Member 5 (Evaluation, Dashboard & Report Lead)

### Request 2.1: `src/medialloc/metrics.py` Public Interface
**Target File:** `src/medialloc/metrics.py`  
**Purpose:** Contract verification for `tests/test_metrics.py`.

**Requested Public Functions:**
```python
def calculate_war(
    measured_arrivals: list[Any],
    adverse_exits: list[Any]
) -> float:
    """
    WAR = sum_k (omega_k * N_adverse,k) / N_measured_arrivals
    omega = {0: 3, 1: 2, 2: 1}
    Excludes burn-in carryover patients (arrival_hour < 0).
    """

def calculate_sla_adherence(
    measured_arrivals: list[Any],
    current_hour: int = 336
) -> dict[str, float]:
    """
    Returns {'critical': float, 'urgent': float, 'standard': float, 'overall': float}
    Adherent: admitted <= T_SLA,k
    Breached: adverse exit or waiting > T_SLA,k
    Right-censored: waiting at hour 336 with w <= T_SLA,k (excluded from denominator).
    """

def calculate_wait_times(
    measured_arrivals: list[Any],
    current_hour: int = 336
) -> dict[str, Any]:
    """
    Returns wait time summary and right-censored counts based on agreed estimator.
    """

def check_sla_feasibility(
    candidate_sla: dict[str, float],
    fixed_priority_sla: dict[str, float],
    margin: float = 0.05
) -> tuple[bool, dict[str, bool]]:
    """
    Verifies SLA_candidate,k >= SLA_FixedPriority,k - 0.05 for all k in {0, 1, 2}.
    """
```

---

### Request 2.2: Right-Censored Wait-Time Estimator Methodology Alignment
**Context:** README v3.3.2 Section 10.3 mandates reporting mean and p95 wait times along with the count of right-censored patients, but does not prescribe the exact estimator.

**Proposed Methodologies for Member 5 Review:**
- **Proposal A (Recommended — Completed Waits Only + Censored Count):**  
  Compute mean and 95th percentile wait times over all patients in the measured cohort who completed their queue wait (admitted or adverse exit) during the 336h window. Explicitly report the count of right-censored patients ($N_{\text{censored}}$) in all tables.
  $$\text{MeanWait} = \frac{1}{|C_{\text{completed}}|} \sum_{i \in C_{\text{completed}}} w_i, \qquad N_{\text{censored}} = |C_{\text{unresolved}}|$$
- **Proposal B (Kaplan-Meier Survival Estimator):**  
  Fit a Kaplan-Meier time-to-event curve treating hour-336 unresolved waits as censored observations, estimating median and 95th percentile wait times.
- **Proposal C (Truncated Elapsed Wait at Hour 336):**  
  Include unresolved patients evaluated at their elapsed wait time at hour 336 ($w_{336}$).

**Action Requested from Member 5:** Confirm which proposal `metrics.py` will implement. Member 2 will implement `tests/test_metrics.py` to match the agreed selection.

---

## 4. Coordination with Members 3 & 4 (RL Leads)

### Request 3.1: Policy Action-Selection Contract
**Target Files:** `src/medialloc/agents/{q_learning.py, dqn.py, ppo.py}`  
**Requested Standard Signature:**
```python
def select_action(
    self,
    obs: np.ndarray,
    action_mask: np.ndarray,
    deterministic: bool = False
) -> int:
    """
    Selects valid action in {0, 1, 2, 3}.
    Must never select an action where action_mask[action] == False.
    """
```

### Request 3.2: RL Test Hooks for `tests/test_gymnasium.py`
To avoid premature freeze claims, Member 2 will coordinate integration tests for:
- Q-Learning & DQN: Masked Bellman target function excluding invalid next actions.
- MaskablePPO: Zero probability on masked actions during rollout and inference.
- Checkpoint round-trip utility (`save_checkpoint`, `load_checkpoint`).

---

## 5. Summary of Sign-Off Requirements

| Request ID | Target Member | Topic | Required Action | Status |
| :--- | :--- | :--- | :--- | :--- |
| **REQ-1.1** | Member 1 | `Patient` attributes | Confirm attribute names and types | Pending |
| **REQ-1.2** | Member 1 | `info` queue-heads & raw wait | Confirm presence of `queue_heads` and `raw_max_wait_hours` | Pending |
| **REQ-1.3** | Member 1 | Duration sampler | Confirm public export of duration sampler | Pending |
| **REQ-1.4** | Member 1 & 3 | Fixed Priority helper | Confirm adoption or separate internal implementations | Proposed |
| **REQ-2.1** | Member 5 | Metrics signatures | Confirm function names and return dictionaries | Pending |
| **REQ-2.2** | Member 5 | Wait-time estimator | Agree on Proposal A, B, or C | Pending |
| **REQ-3.1** | Members 3 & 4 | Agent inference API | Confirm `select_action(obs, action_mask, deterministic)` | Pending |

---

# Part II — Member 1 Interface Confirmations & Cross-Member Contracts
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

---

# Part III — Member 3 Interface & Integration Requests
**Initiated by:** Member 3 (Q-Learning Lead)
**Specification:** MediAlloc v3.3.2
**Branch:** `feat/q-learning`
**Status:** Integrated Reference — Requests M3-2 & M3-4 Fulfilled; M3-1, M3-3, M3-5 Tracked

---

### Request M3-1: Approved Q-Learning Hyperparameters & Wave Episode Budgets
- **Target:** Member 1 (`configs/experiments.yaml`)
- **Context:** `configs/experiments.yaml` currently sets `q_learning.{alpha, epsilon_start, epsilon_min, epsilon_decay}` and `episode_budget_wave{1,2,3}` to `null`. Member 3 must not modify `configs/experiments.yaml` or invent full-scale training values.
- **Request:** Once post-freeze throughput benchmarking is complete, populate and approve `q_learning.{alpha, epsilon_start, epsilon_min, epsilon_decay}` and `episode_budget_wave{1,2,3}` in `configs/experiments.yaml` so full-scale Q-Learning Wave runs can execute without provisional overrides.

---

### Request M3-2: Episode Patient Ledger & Occupancy History Exposure
- **Target:** Member 1 (`src/medialloc/environment.py`)
- **Context:** `ICUEnvironment` currently discards discharged and deteriorated `Patient` objects from `self.admitted_patients` and `self.queues`, and `step()` / `info` does not return `all_patients` or `hourly_occupancies`. Member 5's `compute_cohort_metrics(all_patients, bed_capacity, total_measured_hours=336, hourly_occupancies=...)` requires full episode patient records and hourly occupancy counts to compute exact `WAR` and right-censored per-class `SLA_k`.
- **Request:** Expose `env.all_patients` (or `env.get_episode_patients()`) and `env.hourly_occupancies` (or include them in final `info` at `truncated=True`) without breaking existing `ICUEnvironment` contracts.

---

### Request M3-3: Shared Pooled Cohort Metric & SLA Guardrail Helper
- **Target:** Member 5 (`src/medialloc/metrics.py`, `src/medialloc/evaluation/evaluate_all.py`)
- **Context:** Multi-scenario validation and test evaluation must pool underlying cohort counts (`n_measured_arrivals`, `weighted_adverse_burden`, per-class `n_adherent`, `n_breached`, `n_censored`, `n_adverse`) across scenarios rather than blindly averaging scenario-level percentages when cohort sizes differ.
- **Request:** Expose a shared multi-scenario aggregation helper in `src/medialloc/metrics.py` that returns pooled `war`, pooled per-class `sla_adherence_pct`, and the underlying pooled counts compatible with `check_sla_feasibility(..., margin=5.0)`.

---

### Request M3-4: Shared Wave Runner & Checkpoint Loader Integration
- **Target:** Member 4 (`src/medialloc/training/run_wave.py`, `src/medialloc/training/checkpoint.py`)
- **Context:**
  - `run_wave.py` currently restricts `algorithms`, `--algorithms`, and `--selected-algorithm` to `("dqn", "ppo")` and raises `ValueError` for `"q_learning"`.
  - `checkpoint.py:load_checkpoint()` raises `NotImplementedError` for `metadata.algorithm == "q_learning"`.
- **Exact Integration Request:**
  1. In `src/medialloc/training/run_wave.py`:
     - Add `"q_learning"` to `algorithms`, `--algorithms`, `--selected-algorithm`, and Wave 1 default `("q_learning", "dqn", "ppo")`.
     - In `_train_single_run(...)`, dispatch `algorithm == "q_learning"` to `medialloc.training.train_q_learning.train_q_learning(QLearningTrainConfig(...), q_learning_cfg=QLearningConfig.from_dict(...), env_factory=env_factory, validation_scenarios=validation_scenarios)` with `output_dir=Path(output_root)/"q_learning"` and `log_dir=Path(log_root)/"q_learning"`.
     - Preserve all existing DQN and PPO behavior.
  2. In `src/medialloc/training/checkpoint.py`:
     - Import `QLearningAgent` from `medialloc.agents.q_learning`.
     - Support `.npz` suffix in `load_checkpoint()` and dispatch `elif metadata.algorithm == "q_learning": agent = QLearningAgent.load(model_file)`.
  3. **Contract Note on `run_episode()` `on_step` callback:** `QLearningAgent.update(obs, action, reward, next_obs, terminated, next_mask, *, bed_capacity)` aligns directly with `_common.py:run_episode()`'s `on_step(obs, action, reward, next_obs, is_terminated, next_mask, info)` signature (which validates `action` against the current mask before stepping and passes `is_terminated = bool(terminated)` so horizon truncation at hour 336 still bootstraps).

---

### Request M3-5: Q-Learning Unit & Integration Test Coverage
- **Target:** Member 2 (`tests/`)
- **Request:** Add Q-Learning test coverage verifying:
  1. Exact 2,304-state discretizer (`[0, 2303]`), collision-free bijection, `free_beds` reconstruction across `B in {8, 9, 10, 11, 12}`, queue/wait/arrival boundaries, and shape/`NaN`/`Inf` rejection.
  2. Valid-action-only exploration and greedy selection, `WAIT`-only states, `gamma = 0.99`, `terminated=True` (no bootstrap) vs. `terminated=False, truncated=True` (masked bootstrap), and seed reproducibility.
  3. Fixed Priority fallback for `state_visits[s] < 5`, no-fallback ablation (`use_fallback=False`), and zero Q-table / visit-count mutation during inference.
  4. `.npz` + `metadata.json` save/load round-trip, SLA-guarded validation-only checkpoint selection (`margin=5.0` and `no_feasible_checkpoint` behavior), and unseen-seed inference without retraining.

---

# Part IV — Member 2 Cross-Member Interface Request to Member 5
**Initiated by:** Member 2 (Testing, Baselines & Calibration Lead)
**Target:** Member 5 (`src/medialloc/evaluation/evaluate_all.py`)
**Specification:** MediAlloc v3.3.2 Section 8.1.4 & Member 1 `info` Dictionary Contract

---

### Request M2-M5-1: Pass `info` and `env` to `severity_greedy_select_action` in Scenario Evaluation
- **Target File:** `src/medialloc/evaluation/evaluate_all.py` (`resolve_policy_action_fn` and `evaluate_policy_on_scenarios`)
- **Context:**
  - M5's `resolve_policy_action_fn` imports `severity_greedy_select_action` from `medialloc.baselines.severity_greedy` (which M2 now explicitly provides and exports from `medialloc.baselines.severity_greedy`, `medialloc.baselines.greedy`, and `medialloc.baselines`).
  - However, M5's current `resolve_policy_action_fn` wraps `severity_greedy` as `(lambda obs, mask, b: severity_greedy_select_action(obs, mask))` without forwarding `info` or `env`, and `evaluate_policy_on_scenarios` invokes `action_fn(obs, mask, b_cap)` without `info` or `env`.
  - Per README Section 8.1.4 and Request 1.2, `severity_greedy_select_action` must never infer waiting ages from saturated normalized observation features `obs[5..7]`; instead it requires raw unclipped wait times via `info["raw_max_wait_hours"]`, `info["queue_heads"]`, or `env.queues`, and uses runtime `env_config` parameters (`p0_k`, `T_haz_k`, `class_weights`, `mu_k`). Calling it without `info` or `env` raises `ValueError` whenever two or more classes are eligible.
- **Required Change in Member 5 (`evaluate_all.py`):**
  Update the `action_fn` contract and `evaluate_policy_on_scenarios` loop so Severity-Weighted Greedy receives the current `info` dictionary and `env` instance (or calibrated `env_config`):
  ```python
  severity_greedy_select_action(
      obs,
      mask,
      info=info,
      env=env,
  )
  ```
- **Compatibility Guarantee from Member 2:**
  Member 2 exposes `severity_greedy_select_action(obs, action_mask, info=None, env=None, env_config=None)` accepting both keyword (`info=info, env=env`) and positional invocation cleanly.
