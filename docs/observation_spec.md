# MediAlloc Observation Specification
**Specification:** v3.3.2  
**Shape:** `(13,)`  
**Dtype:** `np.float32`  
**Space:** `Box(low=0.0, high=3.0, shape=(13,), dtype=np.float32)`

| Index | Symbol | Feature Name | Normalization & Formula | Range | Leak-Free Guarantee |
|:---:|:---:|:---|:---|:---:|:---|
| `0` | $f_0$ | Free Bed Ratio | $b_{\text{free}} / B$ | $[0, 1]$ | Observable state |
| `1` | $f_1$ | Occupied Bed Ratio | $N_{\text{occupied}} / B$ | $[0, 1]$ | Observable state |
| `2` | $f_2$ | Norm. Critical Queue | $\min(1.0, q_{\text{Critical}} / 10.0)$ | $[0, 1]$ | Observable count |
| `3` | $f_3$ | Norm. Urgent Queue | $\min(1.0, q_{\text{Urgent}} / 10.0)$ | $[0, 1]$ | Observable count |
| `4` | $f_4$ | Norm. Standard Queue | $\min(1.0, q_{\text{Standard}} / 10.0)$ | $[0, 1]$ | Observable count |
| `5` | $f_5$ | Critical Max Wait Ratio | $\min(3.0, w_{\max, C} / 2.0)$ ($0$ if empty) | $[0, 3]$ | Historical elapsed wait only |
| `6` | $f_6$ | Urgent Max Wait Ratio | $\min(3.0, w_{\max, U} / 6.0)$ ($0$ if empty) | $[0, 3]$ | Historical elapsed wait only |
| `7` | $f_7$ | Standard Max Wait Ratio | $\min(3.0, w_{\max, S} / 12.0)$ ($0$ if empty) | $[0, 3]$ | Historical elapsed wait only |
| `8` | $f_8$ | Critical Mean Wait Ratio | $\min(3.0, \bar{w}_{C} / 2.0)$ ($0$ if empty) | $[0, 3]$ | Historical elapsed wait only |
| `9` | $f_9$ | Urgent Mean Wait Ratio | $\min(3.0, \bar{w}_{U} / 6.0)$ ($0$ if empty) | $[0, 3]$ | Historical elapsed wait only |
| `10` | $f_{10}$ | Standard Mean Wait Ratio | $\min(3.0, \bar{w}_{S} / 12.0)$ ($0$ if empty) | $[0, 3]$ | Historical elapsed wait only |
| `11` | $f_{11}$ | Mean Elapsed Bed Progress | $\frac{1}{N_{\text{occupied}}} \sum_{i} \min(1.0, e_i / \mu_{k_i})$ ($0$ if empty) | $[0, 1]$ | Elapsed treatment vs nominal mean $\mu_k$. Sampled stay $S$ is NEVER exposed! |
| `12` | $f_{12}$ | 24h Arrival-History Proxy | $\min(1.0, N_{\text{arr}, 24} / B)$ | $[0, 1]$ | Rolling past 24h arrivals. True $\lambda$ or $\rho$ is NEVER exposed! |

## Leakage Prevention Notes
1. **Sampled Stay ($S$):** Sampled continuous stay is generated at arrival and stored internally, but neither $S$ nor remaining stay ($S - e$) is ever observable for waiting or admitted patients. Feature 11 uses only nominal class mean $\mu_k \in \{72, 48, 24\}$.
2. **Offered Load ($\rho$) & Arrival Rate ($\lambda$):** Never passed in observation. Only empirical past 24h arrival count is exposed in $f_{12}$.
