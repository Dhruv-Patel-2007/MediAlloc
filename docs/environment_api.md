# MediAlloc Environment API Specification
**Version:** 3.3.2  
**Owner:** Member 1 (Environment & Integration Lead)

## 1. Overview
`ICUEnvironment` is a standard Gymnasium environment representing a synthetic single-ICU bed allocation and triage Markov Decision Process (MDP).

- **Observation Space:** `gymnasium.spaces.Box(low=0.0, high=3.0, shape=(13,), dtype=np.float32)`
- **Action Space:** `gymnasium.spaces.Discrete(4)` (implemented as `MaskedDiscrete` for uniform random-valid sampling)
  - `0`: Admit one waiting Critical patient (oldest first)
  - `1`: Admit one waiting Urgent patient (oldest first)
  - `2`: Admit one waiting Standard patient (oldest first)
  - `3`: `WAIT` (closes simulated hour, applies deterioration, advances clock, evaluates SLA and rewards, discharges recovered patients, generates new arrivals)

## 2. Instantiation & Factory Functions
The environment can be created directly or resolved via standard factory methods compatible with Member 4's `resolve_env_factory()`:

```python
from medialloc import make_env, create_env, ICUEnv, MediAllocEnv, ICUEnvironment

# Standard factory creation:
env = make_env(
    reward_id="R1",                # "R1", "R2", or "R3"
    B=10,                          # Optional explicit capacity; if None, sampled from {8, 10, 12}
    rho=1.0,                       # Optional explicit offered load; if None, sampled uniformly
    manifest_path=None,            # Path to validation or test scenario manifest
    E_S_rounded_override=None,     # Optional smoke-test override; configs/environment.yaml provides 41.301977
    seed_role=None,                # Optional: "training", "evaluation", "validation", "test", or "calibration"
)

# Standard class aliases:
# ICUEnv is an alias for ICUEnvironment
# MediAllocEnv is an alias for ICUEnvironment
```

## 3. Reset Options & Explicit Precedence Rules
The environment supports dynamic episode configuration through Gymnasium's `options` argument in `reset()`:

```python
obs, info = env.reset(seed=42, options={"bed_capacity": 12, "rho": 1.1, "reward_id": "R3"})
```

### Precedence Hierarchy:
1. **Manifest Precedence (Highest):** If `manifest_path` is set, the manifest scenario parameters are the authoritative ground truth. Supplying conflicting `bed_capacity` or `rho` in `options` raises `ValueError`.
2. **Pinned Constructor Precedence:** If $B$ or $\rho$ was explicitly pinned during `__init__` (e.g., `make_env(B=10)`), passing conflicting `bed_capacity` or `rho` in `options` raises `ValueError`.
3. **Dynamic Training Mode Precedence:** When $B$ and $\rho$ are unpinned and no manifest is active, `options["bed_capacity"]` and `options["rho"]` override default uniform random sampling.

## 4. Action Masks
For integration with `sb3-contrib`'s `ActionMasker`:
```python
mask = env.action_masks()  # np.ndarray shape (4,), dtype=bool
# mask[3] is ALWAYS True.
# mask[k] is True iff free_beds > 0 and queue[k] > 0.
```

> **Gymnasium `check_env()` Note:** `ICUEnvironment.step()` strictly enforces state-dependent action masks by raising `ValueError` on invalid admission actions (README §6.2). In `gymnasium.utils.env_checker.check_env()`, `check_step_determinism()` samples `env.action_space.sample()` *before* `env.reset(seed=123)`, which can intermittently raise `ValueError` if the preceding unseeded `check_reset_seed_determinism()` state had a different valid mask. All independent Gymnasium checks (`check_action_space`, `check_observation_space`, `check_reset_seed_determinism`, `check_reset_options`, passive checkers, and state-aware step determinism) pass.

## 5. Info Dictionary Contract
Every call to `reset()` and `step()` returns an enriched `info` dictionary satisfying cross-member baseline and agent requirements:
- `hour` / `simulated_hour`: Current measured simulated hour ($0 \le t \le 336$) representing the active decision state (e.g. $t+1$ after a WAIT transition advances the clock).
- `hour_closing`: The hour that just closed during a WAIT transition ($0 \le t < 336$), evaluated for deterioration, SLA, and rewards.
- `action_mask`: Boolean array of shape `(4,)`.
- `free_beds`, `occupied_beds`, `bed_capacity`, `workload_rho`: Current capacity metrics.
- `queue_counts`: Dictionary mapping class integers `{0: n_C, 1: n_U, 2: n_S}`.
- `queue_heads`: Dictionary mapping `{0: head_p_C, 1: head_p_U, 2: head_p_S}` with `patient_id`, `waiting_age`, `arrival_hour`, `patient_class` (enables FCFS tie-breaking by lowest ID without leaking treatment durations).
- `raw_max_wait_hours`: Dictionary `{0: w_max_C, 1: w_max_U, 2: w_max_S}` unclipped waiting hours (enables Severity-Weighted Greedy).
- `episode_complete`: Strictly represents `bool(terminated or truncated)`.
- `reward_breakdown`: Detailed component costs.

### Terminal `final_info` Cohort Metrics (`truncated == True`)
When `episode_complete` (`truncated`) is `True` at hour `336`, `info` additionally includes measured-cohort metrics (excluding `is_burn_in_patient=True`):
- `war` (`float`): Weighted adverse-event burden per measured arrival ($\sum_k \omega_k N_{\text{adverse},k} / N_{\text{measured\_arrivals}}$).
- `adverse_rate` (`float` in `[0.0, 1.0]`): Unweighted overall adverse-event fraction.
- `sla_critical`, `sla_urgent`, `sla_standard` (`float` in `[0.0, 1.0]`): Right-censored SLA adherence fractions per class ($N_{\text{adherent},k} / (N_{\text{adherent},k} + N_{\text{breached},k})$).
- `bed_utilization` (`float` in `[0.0, 1.0]`): Mean occupied-bed fraction across the 336 measured hours.
- `cohort_counts` (`dict`): Underlying integer counts (`measured_arrivals`, `adverse_by_class`, `adherent_by_class`, `breached_by_class`, `right_censored_by_class`).

## 6. Episode Patient Ledger & Occupancy History
`ICUEnvironment` retains every generated `Patient` (without duplication across queue/bed transitions) and records hourly bed occupancy:
- `env.get_episode_patients() -> list[Patient]` / `env.all_patients`: Returns all `Patient` objects generated in the episode (both burn-in and measured).
- `env.hourly_occupancies -> list[int]`: Returns occupied bed counts (`len(admitted_patients)`) recorded at each of the 336 measured `WAIT` transitions (after hour $t$'s zero-time admissions and before hour $t+1$'s discharges).
