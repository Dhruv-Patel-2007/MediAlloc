# MediAlloc Environment API Specification
**Version:** 3.3.2  
**Owner:** Member 1 (Environment & Integration Lead)

## 1. Overview
`ICUEnvironment` is a standard Gymnasium environment representing a synthetic single-ICU bed allocation and triage Markov Decision Process (MDP).

- **Observation Space:** `gymnasium.spaces.Box(low=0.0, high=3.0, shape=(13,), dtype=np.float32)`
- **Action Space:** `gymnasium.spaces.Discrete(4)`
  - `0`: Admit one waiting Critical patient (oldest first)
  - `1`: Admit one waiting Urgent patient (oldest first)
  - `2`: Admit one waiting Standard patient (oldest first)
  - `3`: `WAIT` (closes simulated hour, applies deterioration, advances clock, evaluates SLA and rewards, discharges recovered patients, generates new arrivals)

## 2. Instantiation & Configuration
```python
from medialloc.environment import ICUEnvironment

env = ICUEnvironment(
    reward_id="R1",                # "R1", "R2", or "R3"
    B=10,                          # Optional explicit capacity; if None, sampled from {8, 10, 12}
    rho=1.0,                       # Optional explicit offered load; if None, sampled uniformly
    manifest_path=None,            # Path to validation or test scenario manifest
    E_S_rounded_override=41.3,     # Smoke-test only override when E_S_rounded is null in config
)
```

## 3. Action Masks
For integration with `sb3-contrib`'s `ActionMasker`:
```python
mask = env.action_masks()  # np.ndarray shape (4,), dtype=bool
# mask[3] is ALWAYS True.
# mask[k] is True iff free_beds > 0 and queue[k] > 0.
```

## 4. Reset & Step Signatures
```python
obs, info = env.reset(seed=42)
# obs: shape (13,), float32
# info: {"event": "reset", "B": 10, "rho": 1.0, ...}

obs, reward, terminated, truncated, info = env.step(action)
# Admission substeps (action in 0, 1, 2):
#   reward == 0.0, terminated == False, truncated == False
#   info: {"event": "admission", "patient_id": ..., "time_advanced": False, ...}
#
# WAIT (action == 3):
#   Executes 6-step sequence (3a-3f).
#   reward == R(t)
#   truncated == True on the 336th measured WAIT step (terminated is always False).
```

## 5. Event Order (6 Sub-Steps of WAIT)
1. **Step 3a:** Deterioration draws on unadmitted waiting queue using pre-increment age $w$.
2. **Step 3b:** Clock progression ($w \leftarrow w + 1$ for waiting, $e \leftarrow e + 1$ for admitted).
3. **Step 3c:** Strict SLA evaluation ($w > T_{\text{SLA}}$) and reward computation ($R_1, R_2, R_3$).
4. **Step 3d:** Increment measured hour; if $t == 336$, return `truncated=True`.
5. **Step 3e:** Discharge in-bed patients whose $e \ge S$, generate new Poisson arrivals for $t+1$.
6. **Step 3f:** Return next decision observation.
