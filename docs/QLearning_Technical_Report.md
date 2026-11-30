# MediAlloc v3.3.2 — Tabular Q-Learning Technical Report (Wave 1)

**Author Role:** Member 3 (Q-Learning Lead)  
**Certified Code Commit:** `867cb9eca71ae00c8dcb1df93cac6b1f60a10de8`  
**Integration / Artifact Commit:** `c1cb3486fa845cccc9707ed42f81698355876e9a`  
**Active Freeze Record:** `results/freeze_record_v3_3_2_resealed.json`  

---

## 1. Q-Learning Algorithm Overview

MediAlloc implements **Masked Tabular Q-Learning** (`QLearningAgent` in `src/medialloc/agents/q_learning.py`) over a **2,304-state discrete abstraction** of the 13-dimensional continuous ICU observation space. To handle sparse or unvisited states safely during deterministic inference, the agent includes a **visit-count-gated Fixed Priority fallback** (`state_visits[s] < fallback_visit_threshold`, with threshold `5`), alongside an ablation flag (`use_fallback=False`) and inference-only diagnostic tracking (`inference_steps`, `fallback_count`, `fallback_rate`, `eval_unique_states_visited`).

---

## 2. Gymnasium Environment Interaction

The agent interacts with `ICUEnvironment` (`src/medialloc/environment.py`) through the shared rollout helper `run_episode()` (`src/medialloc/training/_common.py`):
- Each episode begins with `env.reset(seed=..., options={"bed_capacity": B, "rho": rho, "reward_id": "R1"})`, which executes a **168-hour Fixed Priority burn-in** (`burn_in_hours: 168`) before entering the **336-hour measured episode** (`measured_hours: 336`).
- Admission decisions (`0, 1, 2`) execute as **zero-time substeps** within the current simulated hour; selecting `WAIT` (`3`) closes the current hour and advances time by 1 hour.
- At the end of 336 `WAIT` transitions, the environment sets `truncated=True, terminated=False`.

---

## 3. Exact State Representation and Observation Dimensions

`ICUEnvironment` emits a zero-based 13-feature `float32` observation vector (`src/medialloc/observations.py:build_observation`):

| Index | Feature | Formula / Bounds |
|---:|---|---|
| `0` | Free Bed Ratio | `free_beds / B` in `[0, 1]` |
| `1` | Occupied Bed Ratio | `len(admitted_patients) / B` in `[0, 1]` |
| `2` | Normalized Critical Queue | `min(1.0, q_Critical / q_norm)` (`q_norm = 10.0`) |
| `3` | Normalized Urgent Queue | `min(1.0, q_Urgent / q_norm)` |
| `4` | Normalized Standard Queue | `min(1.0, q_Standard / q_norm)` |
| `5` | Critical Max Wait Ratio | `min(3.0, w_max,C / T_SLA,C)` (`T_SLA,C = 2.0` h) |
| `6` | Urgent Max Wait Ratio | `min(3.0, w_max,U / T_SLA,U)` (`T_SLA,U = 6.0` h) |
| `7` | Standard Max Wait Ratio | `min(3.0, w_max,S / T_SLA,S)` (`T_SLA,S = 12.0` h) |
| `8` | Critical Mean Wait Ratio | `min(3.0, w_mean,C / T_SLA,C)` |
| `9` | Urgent Mean Wait Ratio | `min(3.0, w_mean,U / T_SLA,U)` |
| `10` | Standard Mean Wait Ratio | `min(3.0, w_mean,S / T_SLA,S)` |
| `11` | Mean Elapsed Bed Progress | `(1 / N_occupied) * sum(min(1.0, e_i / mu_k_i))` |
| `12` | 24h Arrival-History Proxy | `min(1.0, arrivals_last_24h / B)` |

`discretize_observation()` maps `obs` + `bed_capacity` into a collision-free mixed-radix state index in `[0, 2303]`:
- **Free beds** (reconstructed via `round(obs[0] * bed_capacity)`): 4 bins (`0`, `1`, `2`, `3+`).
- **Critical, Urgent, Standard queue counts** (reconstructed via `round(obs[2..4] * 10.0)`): 4 bins each (`0`, `1`, `2–3`, `4+`) $\to 4^3 = 64$.
- **Critical max wait ratio** (`obs[5]`): 3 bins (`< 0.5`, `0.5–1.0`, `> 1.0`).
- **24h arrival proxy** (`obs[12]`): 3 bins (`< 0.40`, `0.40–0.60`, `> 0.60`).
- **Total states:** $4 \times 4 \times 4 \times 4 \times 3 \times 3 = \mathbf{2,304}$.

---

## 4. Discrete Action Space and Action Meanings

Verified from `src/medialloc/action_masks.py:compute_action_mask`:
- `0`: **Admit Critical** — valid iff `free_beds > 0` and `queue_counts["critical"] > 0`
- `1`: **Admit Urgent** — valid iff `free_beds > 0` and `queue_counts["urgent"] > 0`
- `2`: **Admit Standard** — valid iff `free_beds > 0` and `queue_counts["standard"] > 0`
- `3`: **WAIT** — **always valid**

---

## 5. Action Masking and `WAIT`-Action Invariant

`validate_action_mask()` delegates shape/non-empty checks to M4's shared `_mask_utils.validate_action_mask` when present and strictly enforces `bool(arr[WAIT_ACTION])` (`index 3`). Invalid masks (including any mask with `WAIT` disabled) raise `ValueError` in `select_action()` and `update()`. During both exploratory (`deterministic=False`) and greedy (`deterministic=True`) selection, only indices in `np.flatnonzero(mask)` are considered.

---

## 6. Q-Table Representation and Bellman Update

- **Q-table:** `np.zeros((2304, 4), dtype=np.float64)` (`self.q_table`).
- **Visit counter:** `np.zeros((2304,), dtype=np.int64)` (`self.state_visits`).
- **Masked Bellman update:**
  $$y = \begin{cases} r, & \text{if } \text{terminated} = \text{True} \\ r + \gamma \max_{a' \in \mathcal{A}_{\text{valid}}(s')} Q(s', a'), & \text{otherwise} \end{cases}$$
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \big(y - Q(s, a)\big)$$

---

## 7. Terminal versus Truncation Handling

`run_episode()` passes `is_terminated = bool(terminated)` to `on_step`, and `QLearningAgent.update()` bootstraps whenever `terminated=False`. Consequently, hour-336 horizon truncations (`truncated=True, terminated=False`) **still bootstrap** from $\gamma \max_{a' \in \mathcal{A}_{\text{valid}}(s')} Q(s', a')$, avoiding artificial end-of-horizon value distortion.

---

## 8. Epsilon-Greedy Exploration and Episode-Based Decay

- During training (`deterministic=False`), `select_action()` explores uniformly over valid actions `np.flatnonzero(mask)` with probability $\varepsilon$, and acts greedily over valid actions with probability $1 - \varepsilon$.
- `decay_epsilon()` is called **once per completed training episode**:
  $$\varepsilon \leftarrow \max(\varepsilon_{\min}, \varepsilon \cdot \varepsilon_{\text{decay}})$$
- With $\varepsilon_{\text{start}} = 1.00$, $\varepsilon_{\min} = 0.05$, and $\varepsilon_{\text{decay}} = 0.995$, $\varepsilon$ reaches `0.05` at episode `598` and remains at `0.05` for episodes `598–1500`.

---

## 9. `R1` Reward Mechanism

Executed on `WAIT` steps using normalization scale `Z = 100.0`, `queue_cost_R1 = 1.0`, `adverse_penalty = 250.0`, and class weights $\omega_C = 3, \omega_U = 2, \omega_S = 1$:
$$R_1(t) = -\frac{1}{100}\left[ \sum_k \omega_k q_k(t) + 250 \sum_k \omega_k A_k(t) \right]$$

---

## 10. Training Methodology and Approved Hyperparameters

- **Wave 1 Run Matrix:** Experiment `A` (`B ~ Uniform{8, 10, 12}`, `rho ~ Uniform[0.5, 1.3]`), Reward `R1`, Algorithm `q_learning`, Seeds `[42, 123, 7]`, `1,500` episodes/run (`4,500` total).
- **Approved Hyperparameters:** `alpha = 0.10`, `gamma = 0.99`, `epsilon_start = 1.00`, `epsilon_min = 0.05`, `epsilon_decay = 0.995`, `fallback_visit_threshold = 5`.
- **Validation & Guardrail:** Every `100` episodes, evaluated across all `75` scenarios in `validation_manifest.json`. Selection requires passing the class-wise SLA guardrail ($\text{SLA}_k \ge \text{SLA}_{\text{FP},k} - 5.0$ pp) and minimizing pooled WAR.

---

## 11. Per-Seed Wave 1 Validation Results

*(Validation results on `validation_manifest.json`, not held-out test results.)*

| Seed | Episodes | Env Steps | Unique States | Final Eval Pooled WAR | Final Eval SLA (`C / U / S / Overall`) | Fallback Rate | Selection Status |
|---:|---:|---:|---:|---:|---|---:|---|
| **42** | 1,500 | 599,314 | 1,257 | 0.2119 | `43.79% / 47.81% / 47.46% / 46.82%` | 0.0024 | `no_feasible_checkpoint` |
| **123** | 1,500 | 599,284 | 1,285 | 0.2236 | `37.26% / 46.71% / 41.53% / 42.21%` | 0.0019 | `no_feasible_checkpoint` |
| **7** | 1,500 | 598,830 | 1,269 | 0.1831 | `38.88% / 50.59% / 40.93% / 43.40%` | 0.0018 | `no_feasible_checkpoint` |

---

## 12. Fixed Priority Baseline Comparison

On `validation_manifest.json`:
- **Fixed Priority Baseline:** Pooled WAR = `0.1058`, Pooled Bed Utilization = `82.46%`, Mean Return = `-43.5080`, Pooled SLA = `63.18%` (Critical), `65.38%` (Urgent), `44.16%` (Standard), **`54.35%` (Overall)**.
- **Comparison:** All three Q-Learning seeds underperformed Fixed Priority on both Pooled WAR (`0.1831–0.2236` vs `0.1058`) and Overall SLA (`42.21%–46.82%` vs `54.35%`). Best Q-Learning WAR was `0.1831` (seed `7`).

---

## 13. Checkpoint-Selection Outcome

- **Completed runs:** `3 / 3` (`4,500` total episodes).
- **Feasible selected checkpoints:** **`0 / 3`** (`selection_status: "no_feasible_checkpoint"` across all 3 seeds; no `_best.npz` files written).
- Violated the mandatory class-wise SLA guardrail on both `critical` (`>= 58.18%`) and `urgent` (`>= 60.38%`).

---

## 14. Key Findings and Limitations

1. **Coarse 2,304-state abstraction:** Omits wait-time ratios for Urgent/Standard, elapsed bed treatment progress, and counts above 4, preventing fine-grained clinical triage.
2. **Underperformance vs Fixed Priority:** Fixed Priority's strict deterministic rule dominates tabular Q-Learning in high-acuity protection.
3. **Formal Closure:** Q-Learning Wave 1 is formally closed; no Wave 2 or Wave 3 runs will be conducted for Q-Learning.
