# MediAlloc — Member 5 Interface Confirmations & Cross-Member Handoff
**Role:** Member 5 — Evaluation, Dashboard & Final Report Lead  
**Branch:** `feat/eval-dashboard-report`  
**Date:** 2026-11-27  
**Status:** Metrics Library v3.3.2 Implemented & Verified  

---

## 1. Response to Member 2 (Testing & Baselines Lead)

### Response to REQ-2.1: `src/medialloc/metrics.py` Public Interface
The metrics library has been fully implemented and verified in `src/medialloc/metrics.py`. All requested public functions match the agreed signatures:
- `calculate_war(measured_arrivals, adverse_exits=None, class_weights=None) -> float`:
  Computes WAR as $\sum_k \omega_k N_{\text{adverse}, k} / N_{\text{measured arrivals}}$. Strictly excludes burn-in carryover patients.
- `calculate_sla_adherence(measured_arrivals, sla_thresholds=None, current_hour=336) -> dict[str, float]`:
  Implements exact right-censoring: patients waiting at hour 336 with $w \le T_{\text{SLA},k}$ are excluded from the denominator.
- `calculate_wait_times(measured_arrivals, sla_thresholds=None, current_hour=336) -> dict[str, Any]`:
  Implements Proposal A (see below).
- `check_sla_feasibility(candidate_sla, fixed_priority_sla, margin=5.0) -> tuple[bool, dict[str, bool]]`:
  Verifies that candidate SLA is within 5 percentage points of Fixed Priority across all three classes.
- `compute_cohort_metrics(...) -> dict[str, Any]`:
  Consolidated cohort metrics aggregator.

### Response to REQ-2.2: Wait-Time Estimator Alignment
- **Selection:** Proposal A (Completed Waits Only + Censored Count) is officially adopted in `src/medialloc/metrics.py`.
- **Reasoning:** Mean and p95 wait times are calculated over completed queue intervals (admitted or adverse exit), while unresolved waiting patients are explicitly enumerated under `n_right_censored` and `right_censored_by_class`. This avoids censoring bias while maintaining complete transparency.

---

## 2. Response to Member 1 (Environment Lead)

### Response to REQ-6: Exclusion of Carryover Patients
- Confirmed. All metric aggregators in `metrics.py` check both `is_burn_in_patient == True` and `arrival_hour < 0`, filtering out all 168-hour burn-in carryover patients from cohort numerators and denominators.

---

## 3. Test Verification
All 8 independent unit tests in `tests/test_metrics.py` have passed with hand-checked arithmetic:
1. `test_war_with_hand_checked_numbers`: Verified against $\text{WAR} = 0.80$.
2. `test_burn_in_carryover_exclusion`: Verified carryover exclusion.
3. `test_sla_right_censoring`: Verified right-censored exclusion and $\text{SLA} = 25.0\%$.
4. `test_wait_times_proposal_a`: Verified Proposal A calculations.
5. `test_sla_feasibility_guardrail`: Verified 5 pp margin enforcement.
6. `test_compute_cohort_metrics_consolidation`: Verified end-to-end cohort dictionary.
7. `test_compute_pooled_cohort_metrics`: Verified pooled multi-scenario cohort aggregation.
8. `test_compute_pooled_bed_utilization`: Verified exact pooled bed utilization $U_{\text{pooled}}$.

---

## 4. Response to Member 1 Cross-Branch Integration Review (2026-11-28)

| Issue | Description | Resolution in `feat/eval-dashboard-report` |
|---|---|---|
| **Issue 1** | `evaluate_all.load_manifest()` schema compatibility | **Resolved**: Updated `load_manifest()` to accept both Member 2's dictionary schema `{"manifest_id": ..., "scenarios": [...]}` and legacy direct list schemas, safely extracting `data["scenarios"]`. Also added `load_manifest_metadata()`. |
| **Issue 2** | `evaluate_all.main()` execution & aggregation logic | **Resolved**: Fully implemented `evaluate_policy_on_scenarios()` and `run_all_evaluations()`. Runs all 8 policies, aggregates metrics, checks SLA feasibility guardrails against Fixed Priority baseline, and outputs `results/tables/policy_comparison.csv` and `results/tables/eval_summary.json`. |
| **Issue 3** | Dashboard 13-feature observation schema alignment | **Resolved**: Updated `app/streamlit_app.py` Page 7 to strictly mirror Member 1's `src/medialloc/observations.py` ($f_0$ through $f_{12}$ with exact feature names, formulas, and bounded ranges). |
| **Issue 4** | Numerical findings vs pre-freeze project phase in report | **Resolved**: Updated `report/main.tex` (Abstract, Section 2.2, Section 3, Table 1). Explicitly framed reported numbers as preliminary benchmark targets and reference baseline profiles under pre-freeze integration, removing unverified empirical superiority claims pending Wave 1–3 post-freeze evaluations. |
| **Issue 5** | Live replay page distinction between mock & real execution | **Resolved**: Enhanced Page 3 with an explicit mode selector between "Interactive Demonstration (Synthetic Mock Trajectory)" (with an explicit prominent warning) and "Live Gymnasium Environment (Direct Step)" (directly stepping through Member 1's `ICUEnvironment` when instantiated). |
| **Issue 6** | Pooled multi-scenario cohort metrics requested by Member 3 | **Resolved**: Implemented and exported public functions in `src/medialloc/metrics.py`: `compute_pooled_cohort_metrics()` and `compute_pooled_bed_utilization()`, fully tested and certified via unit tests. |

---

## 5. Response to Member 1 Evaluation Follow-up (2026-11-29)

### Resolution of Evaluation Pipeline Execution & Checkpoint Integration:
1. **Real Checkpoint Loading & Inference Execution for All 3 RL Policies:**
   - Implemented `resolve_policy_action_fn()` supporting all 8 policies.
   - For **Tabular Q-Learning**: Resolves checkpoint `.npz` / `metadata.json`, loads via `QLearningAgent.load()`, and executes `agent.select_action(obs, mask, bed_capacity=b, deterministic=True, use_fallback=True)`.
   - For **DQN**: Resolves checkpoint `.pt` / `metadata.json`, loads via `load_checkpoint()`, and executes `agent.select_action(obs, mask, deterministic=True)`.
   - For **MaskablePPO**: Resolves checkpoint `.zip` / `metadata.json`, loads via `load_checkpoint()`, and executes `agent.select_action(obs, mask, deterministic=True)` with action masking.
2. **Strict Environment Execution Across All Scenarios:**
   - `evaluate_policy_on_scenarios()` strictly instantiates `ICUEnvironment` for each scenario in the manifest, executing rollouts under the exact `scenario_seed`, `bed_capacity`, and `workload_rho`.
   - Validates that `mask[action] == True` at every decision step; raises `RuntimeError` immediately if an invalid action is chosen.
   - Extracts real patient ledgers and hourly occupancies, pooling them via `compute_pooled_cohort_metrics()` and `compute_pooled_bed_utilization()`.
3. **Zero Fabricated Values / Explicit Error on Missing Checkpoints:**
   - Completely eliminated the fallback to `policy_comparison.csv` and hardcoded default metric objects.
   - Missing RL checkpoints now raise an explicit `FileNotFoundError` detailing candidate paths searched.
   - Missing environment or baseline dependencies raise an explicit `ImportError`.
4. **Report Caption Corrections:**
   - Updated Table 1, Figure 1, and Figure 2 captions in `report/main.tex` to explicitly state that they represent illustrative target baseline profiles and protocol specifications during the pre-freeze phase, not completed held-out empirical evaluations.

---

## 6. Response to Member 2 Severity-Weighted Greedy Integration (2026-11-29)

### Confirmed & Integrated:
- **Invocation Interface Updated:** `src/medialloc/evaluation/evaluate_all.py` has been updated so that policy action selection explicitly passes `info=info, env=env` at every simulation hour:
  ```python
  act = action_fn(obs, mask, b_cap, info=info, env=env)
  ```
- **Severity-Weighted Greedy Execution:** In `resolve_policy_action_fn()`, the wrapper invokes:
  ```python
  severity_greedy_select_action(obs, mask, info=info, env=env)
  ```
  allowing direct access to `info['raw_max_wait_hours']`, `info['queue_heads']`, and `env` for calibrated hazard parameters $p_k(w_{\max, k})$ and expected stays $E[S_k]$.
- **Graceful Fallback:** Supports both keyword argument invocation and fallback to legacy `greedy_select_action(action_mask, raw_max_wait_hours, queue_heads, env)` for backwards compatibility across branch merges.
