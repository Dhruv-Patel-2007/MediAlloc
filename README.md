# MediAlloc: Reinforcement Learning–Based Decision Support System for Optimal ICU Bed Allocation and Patient Prioritization

## Master A-to-Z Project Blueprint & Execution Guide — Specification v3.3.2 (Generalization-Ready)

**Project Name:** MediAlloc  
**Specification Version:** v3.3.2 (Incorporates Event-Order Fix, Randomized Training Episodes, 3-Tier Seed Separation, and 5-Member Execution Plan)  
**Status:** Implementation-ready blueprint; **not yet frozen or experimentally validated**  
**Project Type:** Synthetic single-ICU resource-allocation simulation  
**Team Size:** 5 Members | **Indicative Sprint Target:** 48–72 Hours (benchmarked against compute throughput)  
**Primary Objective:** Compare three masked reinforcement-learning policies (Tabular Q-Learning, DQN, PPO) and five rule-based baselines under identical simulated conditions, with reproducible evaluation, unseen-seed generalization, a validated 7-page Streamlit dashboard, and a defensible 12+ page LaTeX technical report (`rlreport.cls`).

---

## Contents

1. [Project Overview & Scope](#1-project-overview--scope-boundaries)
2. [Team Roles & Execution Plan](#2-team-roles-deliverables--execution-plan)
3. [Repository Structure](#3-repository-structure)
4. [Environment Parameters](#4-environment-parameters--stochastic-mechanics)
5. [Hazard & SLA Definitions](#5-patient-deterioration-hazard--sla-definitions)
6. [MDP Formulation & Event Order](#6-formal-mdp-formulation--corrected-event-order-report-section-ii-b)
7. [Rewards & Bellman Optimality](#7-reward-functions--bellman-optimality-report-sections-ii-c--ii-d)
8. [Baselines & RL Algorithms](#8-baseline-policies--rl-algorithms-report-section-ii-e)
9. [Generalization & Seed Separation](#9-generalization-architecture-randomized-training-episodes--seed-separation)
10. [Evaluation Metrics](#10-evaluation-metrics--feasibility-guardrails)
11. [Metadata Schema & Dashboard](#11-model-metadata-schema--7-page-streamlit-dashboard)
12. [Quickstart](#12-quickstart--package-installation-commands)
13. [Testing & Freeze Gates](#13-testing-freeze-gates--freeze_recordjson)
14. [Report Structure](#14-report-structure--assignment-compliance-rlreportcls)
15. [Limitations & Acceptance Checklist](#15-honest-limitations--final-acceptance-checklist)

---

## 1. Project Overview & Scope Boundaries

**MediAlloc** models a single Intensive Care Unit (ICU) with a fixed number of beds ($B \in \{8, 9, 10, 11, 12\}$). Patients arrive stochastically over time and belong to one of three priority classes: **Critical**, **Urgent**, or **Standard**. At each hourly decision phase, while free beds and waiting patients exist, an agent decides which waiting class to admit (via zero-time admission substeps) or whether to execute `WAIT` to close the current simulated hour and advance time.

> **Clinical & Research Safety Disclaimer:** MediAlloc is a synthetic operations-research and educational decision-support simulation using synthetically generated patients and explicit mathematical assumptions. It is **not a clinical decision-support system**, does not use real patient records, and must **not** be used to allocate real ICU beds or prioritize real patients. Strong simulation performance does not establish clinical effectiveness or patient safety.

The project systematically compares three masked RL algorithms:
* **Tabular Q-Learning** (with 2,304-state abstraction and Fixed Priority fallback)
* **Deep Q-Network (DQN)** (with experience replay, target network, and masked Bellman targets)
* **Proximal Policy Optimization (PPO)** (using `sb3-contrib`'s `MaskablePPO`)

Against five rule-based and random baselines:
1. **Random-Valid** (uniformly samples among currently valid actions, including `WAIT`)
2. **FCFS** (First-Come, First-Served: selects the class containing the globally oldest waiting patient)
3. **Fixed Priority** (Critical $\to$ Urgent $\to$ Standard; oldest first within each class)
4. **Severity-Weighted Greedy** (maximizes urgency-weighted instantaneous hazard divided by expected stay)
5. **Reservation** (reserves $r$ beds exclusively for Critical arrivals when free beds $\le r$)

All eight policies interact with the exact same Gymnasium environment contract, valid-action mask, scenario manifests, random-number conventions, and cohort metric definitions.

### 1.1 Scope & Boundaries (Target Freeze Configuration)

| Item | Specification |
| :--- | :--- |
| **Hospitals** | One simulated single-unit ICU |
| **Patient Data** | Synthetic only (zero real patient records) |
| **ICU Bed Capacity** | $B \in \{8, 9, 10, 11, 12\}$ beds (`{8, 10, 12}` trained; `{9, 11}` held out for interpolation) |
| **Patient Classes** | Critical ($\omega_C=3$), Urgent ($\omega_U=2$), Standard ($\omega_S=1$) |
| **Time Resolution** | One simulated hour per `WAIT` action |
| **Burn-in Period** | 168 hours (7 days) executed under Fixed Priority |
| **Measured Episode** | 336 `WAIT` transitions (14 days immediately following burn-in) |
| **RL Algorithms** | Tabular Q-Learning, DQN, MaskablePPO |
| **Baselines** | Random-Valid, FCFS, Fixed Priority, Severity-Weighted Greedy, Reservation |
| **Dashboard** | 7-page Streamlit application (inference-only on saved checkpoints) |
| **Model Training** | Offline; dashboard validates metadata JSON and never retrains on app launch |
| **Generalization Requirement** | Saved models must execute inference on completely unseen random seeds without retraining |

The values below are the **target configuration**. The capacity and workload splits become frozen only after the team records the actual freeze timestamp, git commit hash, software versions, passing `pytest` suite, and calibration outputs in `results/freeze_record.json`.

### 1.2 Notation Quick Reference

| Symbol | Meaning |
| :--- | :--- |
| $B$ | ICU bed capacity (number of beds) |
| $k \in \{C, U, S\}$ | Patient class: Critical, Urgent, Standard |
| $\omega_k$ | Priority weight of class $k$ (3, 2, 1) |
| $\rho,\ \lambda$ | Offered load; hourly Poisson arrival rate |
| $\mu_k = E[S_k]$ | Nominal mean stay of class $k$ (72 / 48 / 24 h) |
| $E[S_{\text{rounded}}]$ | Empirical class-mixed mean stay after ceiling rounding (measured by Member 2) |
| $\alpha,\ \theta_k$ | Gamma shape and class-specific scale |
| $w,\ e$ | Waiting age (h); elapsed treatment time (h) |
| $p_{0,k},\ T_{\text{haz},k}$ | Baseline hazard; hazard escalation scale |
| $T_{\text{SLA},k}$ | SLA waiting threshold of class $k$ |
| $q_k(t),\ q_{\text{norm}}$ | Queue count at end of hour $t$; queue normalization constant (10.0) |
| $A_k(t),\ \beta_k(t)$ | Adverse events; newly triggered SLA breaches in hour $t$ |
| $\gamma,\ Z$ | Discount factor (0.99); reward normalization scale (100) |
| WAR | Weighted adverse-event burden per measured arrival (lower is better) |
| SLA | Service-level adherence (right-censored, per class) |

---

## 2. Team Roles, Deliverables & Execution Plan

Responsibilities are partitioned across **5 team members** with strict ownership boundaries and explicit handoff protocols:

| Member | Role | Primary Responsibility & Core Deliverables |
| :--- | :--- | :--- |
| **Member 1** | **Environment & Integration Lead** | Build ICU simulator (`src/medialloc/`), `pyproject.toml` (`pip install -e .`), 6-step `WAIT` event order, 13-feature `float32` observations, action masks, randomized episode generator, and API docs. |
| **Member 2** | **Testing, Baselines & Calibration Lead** | Build `pytest` suite (8 test modules), implement all 5 baseline policies, measure empirical $E[S_{\text{rounded}}]$, calibrate hazards to 5–15% adverse rate, and generate `freeze_record.json`. |
| **Member 3** | **Q-Learning Lead** | Implement 2,304-state discretizer, masked tabular Q-Learning agent, training loop across randomized episodes, validation checkpointing, fallback tracking & no-fallback ablation, and unseen-seed evaluation. |
| **Member 4** | **DQN and PPO Lead** | Implement masked PyTorch DQN (replay buffer, target network, masked max) and `sb3-contrib` `MaskablePPO`, multi-seed Wave 1–3 training runner, validation checkpointing, and metadata JSON exporter. |
| **Member 5** | **Evaluation, Dashboard & Report Lead** | Implement cohort metrics (`WAR`, censored `SLA`, wait times), coordinate common-scenario & unseen-seed evaluation across all 8 policies, generate 400–600 DPI PNG plots, build 7-page Streamlit app, and assemble the 12+ page LaTeX report. |

### 2.1 Detailed Member Deliverables & Owned Files

#### Member 1 — ICU Environment and Integration
* **Tasks in order:**
  1. Create repository structure and `pyproject.toml` so the package installs cleanly via `pip install -e .`.
  2. Implement `Patient` data structure (ID, class, arrival hour, waiting time $w$, sampled stay $S$, elapsed treatment $e$, deterioration status, SLA breach status).
  3. Implement banded Poisson arrival generator ($\lambda = \rho B / E[S_{\text{rounded}}]$) and class-mix sampler.
  4. Implement Gamma treatment-duration sampler ($CV=0.6$) with ceiling rounding $\max(1, \lceil S \rceil)$.
  5. Implement ICU bed tracking, queues, zero-time admission substeps, and the corrected 6-step `WAIT` transition order (Section 6.3).
  6. Implement zero-based 13-feature `float32` observation vector (Section 6.1) and valid-action mask.
  7. Ensure `reset(seed=...)` generates a fresh stochastic scenario (including fresh 168-hour burn-in) when given a training episode seed, or loads a deterministic scenario manifest for validation/test evaluation.
* **Files owned:** `pyproject.toml`, `configs/*.yaml`, `src/medialloc/{environment.py, patients.py, arrivals.py, hazards.py, rewards.py, observations.py, action_masks.py, config_loader.py}`, `docs/{environment_api.md, observation_spec.md}`.

#### Member 2 — Testing, Baselines, and Calibration
* **Tasks in order:**
  1. Write `pytest` modules alongside Member 1's environment code covering contracts, event order, action masks, rewards, abandonment bounds, metrics, reproducibility, and Gymnasium compliance.
  2. Implement all 5 baseline policies (`random_valid.py`, `fcfs.py`, `fixed_priority.py`, `severity_greedy.py`, `reservation.py`) using the exact same action mask.
  3. Empirically estimate $E[S_{\text{rounded}}]$ from the exact Gamma sampler and calibrate hazard parameters $(p_{0,k}, T_{\text{haz},k})$ under Fixed Priority at $\rho \ge 1.0$ to achieve a **5–15% unweighted overall adverse-event rate**.
  4. Verify reproducibility, generate disjoint validation and test scenario manifests, and produce `results/freeze_record.json`.
* **Files owned:** `tests/test_*.py`, `src/medialloc/baselines/*.py`, `src/medialloc/evaluation/calibrate.py`, `data/scenario_manifests/`, `results/{calibration_report.json, freeze_record.json}`.

#### Member 3 — Q-Learning Lead
* **Tasks in order:**
  1. Implement the 2,304-state discretizer over the 13D observation (Section 8.2).
  2. Implement masked tabular Q-Learning with $\epsilon$-greedy exploration and Fixed Priority fallback for states with visit count $< 5$.
  3. Train across 3 independent training-run seeds using fresh randomized training episodes per run; log episode returns, visit counts, and fallback rates.
  4. Select best checkpoint using **validation scenarios only**; run unseen-seed inference test without retraining.
* **Files owned:** `src/medialloc/agents/q_learning.py`, `src/medialloc/training/train_q_learning.py`, `src/medialloc/evaluation/evaluate_q_learning.py`, `models/q_learning/`, `results/logs/q_learning/`.

#### Member 4 — DQN and PPO Lead
* **Tasks in order:**
  1. Implement PyTorch DQN with experience replay, target network $\theta^-$, $\epsilon$-greedy exploration over $\mathcal{A}_{\text{valid}}(s)$, and masked next-state target maximization.
  2. Configure `sb3-contrib` `MaskablePPO` with action-mask wrapper (`ActionMasker`), verifying invalid actions have strictly $0.0$ probability during training and inference.
  3. Benchmark environment steps/sec first, then execute Wave 1, Wave 2, and Wave 3 multi-seed training runs with fresh randomized episodes.
  4. Select checkpoints using **validation scenarios only**; export model weights + `metadata.json`; verify unseen-seed inference without retraining.
* **Files owned:** `src/medialloc/agents/{dqn.py, ppo.py}`, `src/medialloc/training/{train_dqn.py, train_ppo.py, run_wave.py, checkpoint.py}` (`checkpoint.py` shared with Member 3), `src/medialloc/evaluation/{evaluate_dqn.py, evaluate_ppo.py}`, `models/{dqn, ppo}/`, `results/logs/{dqn, ppo}/`.

#### Member 5 — Evaluation, Dashboard, and Final Report Lead
* **Tasks in order:**
  1. Implement exact cohort metrics (`WAR`, per-class adverse rates, right-censored `SLA`, mean/p95 wait times, bed utilization, inference latency).
  2. Run common-scenario evaluation across all 8 policies on held-out test manifests, held-out interpolation capacities ($B \in \{9, 11\}$), high-load surge scenarios ($\rho \ge 1.1$), and unseen-seed acceptance tests.
  3. Generate all 400–600 DPI `.png` plots and numerical tables directly from saved evaluation CSV/JSON logs.
  4. Build the 7-page Streamlit dashboard (`app/streamlit_app.py`) with strict `metadata.json` verification.
  5. Coordinate and compile the 12+ page LaTeX report (`report/main.tex` with `rlreport.cls` and `ref.bib`) with all 5 members' sections and Appendix code.
* **Files owned:** `src/medialloc/metrics.py`, `src/medialloc/evaluation/{evaluate_all.py, plot_results.py}`, `results/{tables, figures}/`, `app/streamlit_app.py`, `report/{main.tex, ref.bib, rlreport.cls}`.

### 2.2 Phased Execution Plan & Dependency Gates

> **Scheduling Note:** Day markers below are indicative sprint targets for a 2–3 day intensive execution, not rigid guarantees. Full-scale RL training must never begin before Phase 3 (Environment Freeze) passes, and compute budgets must be calibrated after benchmarking steps/sec.

* **Phase 1 — Project Setup & Specification Agreement (Target: Day 1 Morning)**
  * All members review v3.3.2 spec, confirm zero-based 13D observation schema, queue normalization constant, $R_3$ SLA counting rule, and corrected `WAIT` event order.
  * Member 1 initializes repository and `pyproject.toml` (`pip install -e .`); Member 2 initializes `pytest`; Members 3 & 4 build agent stubs against the API contract; Member 5 initializes `report/main.tex` and Streamlit wireframe.
* **Phase 2 — Core Simulator & Test Suite in Parallel (Target: Day 1 Afternoon)**
  * Member 1 implements simulator modules; Member 2 writes unit tests alongside implementation.
  * *Exit Gate:* Environment API runs end-to-end and core unit tests execute.
* **Phase 3 — Baselines, Calibration & Environment Freeze (Target: Day 1 Evening)**
  * Member 2 completes all 5 baselines, measures empirical $E[S_{\text{rounded}}]$, tunes hazard parameters to 5–15% adverse rate at $\rho \ge 1.0$, generates disjoint validation/test manifests, and locks `results/freeze_record.json`.
  * **MANDATORY FREEZE GATE:** Zero full-scale RL training runs start until all 8 `pytest` test modules pass and `freeze_record.json` is committed.
* **Phase 4 — RL Implementation & Smoke Tests (Target: Day 2 Morning)**
  * Members 3 & 4 benchmark environment steps/sec, verify Q-Learning, DQN, and MaskablePPO on single-scenario smoke tests, and validate checkpoint save/load round-trips.
* **Phase 5 — Multi-Seed Training Waves 1–3 (Target: Day 2 Afternoon–Night)**
  * Execute Wave 1 (Exp A, $R_1$, 3 algorithms $\times$ 3 training-run seeds), Wave 2 (best feasible algorithm on $R_2, R_3$ $\times$ 3 seeds), and Wave 3 (Exp B workload generalization). Select checkpoints strictly on validation scenarios.
* **Phase 6 — Common-Scenario Evaluation & Unseen-Seed Generalization (Target: Day 3 Morning)**
  * Evaluate all 8 policies on common held-out test scenarios, enforce the class-wise SLA feasibility guardrail, and verify unseen-seed inference without retraining.
* **Phase 7 — Plots, Streamlit Dashboard & 12+ Page Report (Target: Day 3 Afternoon–Evening)**
  * Generate 400–600 DPI plots from saved logs, verify Streamlit metadata checks, capture live screenshots, compile `report/main.tex` ($\ge 12$ pages), and verify clean-environment reproduction.

### 2.3 Governance, Git Workflow & Handoff Rules
* **Branching:** Keep `main` stable; each member works on a feature branch (`feat/env`, `feat/tests-baselines`, `feat/q-learning`, `feat/dqn-ppo`, `feat/eval-dashboard-report`) and merges via pull request after running `pytest`.
* **Integration Lock:** If Member 1 modifies environment mechanics, observations, masks, or rewards after freeze, Members 2–5 must be notified immediately and affected checkpoints rerun.
* **Handoff Checklist:** Every cross-member handoff must specify exact file paths, CLI command, config file used, expected output, and any known limitations.

---

## 3. Repository Structure

```text
MediAlloc/
├── pyproject.toml                # Package configuration enabling `pip install -e .`
├── requirements.txt              # Mirrors pyproject.toml: gymnasium, numpy, scipy, torch, sb3-contrib, pyyaml, pytest, streamlit, plotly, matplotlib
├── README.md                     # Master v3.3.2 specification & execution guide
├── .gitignore
├── configs/
│   ├── environment.yaml          # Capacities, Gamma stay params, hazard & SLA thresholds, queue_norm_const
│   ├── rewards.yaml              # Coefficients for R1, R2, R3 and exact R3 SLA counting rule
│   ├── scenarios.yaml            # Workload bands, burn-in (168h), measured (336h), seed ranges
│   └── experiments.yaml          # Wave 1-3 training-run seeds, episode budgets, hyperparameters
├── data/
│   ├── scenario_manifests/       # Disjoint validation_manifest.json & test_manifest.json
│   └── synthetic_metadata/       # Calibration outputs (the freeze record itself lives in results/)
├── docs/
│   ├── environment_api.md
│   └── observation_spec.md
├── src/
│   └── medialloc/
│       ├── __init__.py
│       ├── environment.py        # Gymnasium ICU environment (corrected 6-step event order)
│       ├── patients.py           # Patient entity & Gamma treatment duration sampler
│       ├── arrivals.py           # Banded Poisson arrival generator
│       ├── hazards.py            # Linear deterioration hazard & strict SLA breach evaluator
│       ├── rewards.py            # R1, R2, R3 reward calculators
│       ├── observations.py       # Versioned zero-based 13-feature float32 builder (leak-free)
│       ├── action_masks.py       # Valid-action mask generator
│       ├── metrics.py            # Cohort WAR (burden/arrival), censored SLA, wait-time aggregator
│       ├── config_loader.py
│       ├── baselines/
│       │   ├── random_valid.py
│       │   ├── fcfs.py
│       │   ├── fixed_priority.py
│       │   ├── severity_greedy.py
│       │   └── reservation.py
│       ├── agents/
│       │   ├── q_learning.py
│       │   ├── dqn.py
│       │   └── ppo.py
│       ├── training/
│       │   ├── train_q_learning.py
│       │   ├── train_dqn.py
│       │   ├── train_ppo.py
│       │   ├── run_wave.py
│       │   └── checkpoint.py
│       └── evaluation/
│           ├── calibrate.py
│           ├── evaluate_q_learning.py
│           ├── evaluate_dqn.py
│           ├── evaluate_ppo.py
│           ├── evaluate_all.py
│           └── plot_results.py
├── models/
│   ├── q_learning/               # Saved Q-tables + metadata.json
│   ├── dqn/                      # Saved DQN weights + metadata.json
│   └── ppo/                      # Saved MaskablePPO zip + metadata.json
├── app/
│   ├── streamlit_app.py          # 7-page interactive dashboard (metadata-validated)
│   └── components/               # Live bed/queue visualizers & comparison charts
├── tests/
│   ├── test_environment_contract.py
│   ├── test_event_order.py
│   ├── test_action_mask.py
│   ├── test_rewards.py
│   ├── test_abandonment.py
│   ├── test_metrics.py
│   ├── test_reproducibility.py
│   └── test_gymnasium.py
├── results/
│   ├── logs/                     # Per-episode training logs (CSV)
│   ├── tables/                   # Common-scenario evaluation summaries (CSV/JSON)
│   ├── figures/                  # 400-600 DPI PNG figures (generated; copied to report/figures/)
│   ├── calibration_report.json
│   └── freeze_record.json
└── report/
    ├── rlreport.cls              # Professor's custom LaTeX class
    ├── main.tex                  # 12+ page technical report
    ├── ref.bib                   # BibTeX citations
    └── figures/                  # Hand-made diagrams + copies of results/figures/ used by main.tex
```

---

## 4. Environment Parameters & Stochastic Mechanics

### 4.1 Capacity and Horizon
* **Bed Capacity:** $B \in \{8, 9, 10, 11, 12\}$.
* **Burn-in Period:** 168 hourly transitions (7 days) governed by Fixed Priority to reach realistic steady-state occupancy before measurement begins.
* **Measured Period:** 336 hourly transitions (14 days) immediately following burn-in.
* **Episode End:** The environment ends immediately after the 336th measured `WAIT` transition (`terminated=False, truncated=True`).

### 4.2 Patient Class Mix
Synthetic arrival class probabilities and priority weights (simulation design parameters, not clinical severity scores):

| Class ($k$) | Index | Arrival Probability | Priority Weight ($\omega_k$) |
| :--- | :---: | :---: | :---: |
| **Critical** | `0` | $0.20$ | $3$ |
| **Urgent** | `1` | $0.30$ | $2$ |
| **Standard** | `2` | $0.50$ | $1$ |

### 4.3 Treatment Duration (Gamma Distribution)
Class-specific nominal mean treatment durations ($\mu_k$):

| Class ($k$) | Nominal Mean Stay ($\mu_k$) |
| :--- | :---: |
| **Critical** | $72\text{ hours}$ |
| **Urgent** | $48\text{ hours}$ |
| **Standard** | $24\text{ hours}$ |

Treatment duration is sampled from a Gamma distribution with coefficient of variation $CV = 0.6$. Parameterized by shape $\alpha$ and scale $\theta_k$:

$$
\alpha = \frac{1}{CV^2} \approx 2.7778, \qquad \theta_k = \frac{\mu_k}{\alpha}
$$

Sampled continuous duration is ceiling-rounded to an integer number of hourly bed ticks:

$$
S_{\text{hours}} = \max\left(1, \lceil S_{\text{sampled}} \rceil\right)
$$

Throughout this document, $E[S_k] = \mu_k$ denotes the **nominal class mean** (used by baselines and feature $f_{11}$), whereas $E[S_{\text{rounded}}]$ denotes the **empirical class-mixed mean after rounding** (used only for $\lambda$). The nominal weighted mean before rounding is $E[S] = 0.2(72) + 0.3(48) + 0.5(24) = 40.8\text{ hours}$ (planning estimate after ceiling rounding $\approx 41.3\text{ hours}$). Member 2 must empirically measure $E[S_{\text{rounded}}]$ from the exact sampler during calibration, record it in `freeze_record.json`, and use that empirical mean for all arrival rate calculations.

### 4.4 Offered Load ($\rho$) and Poisson Arrivals ($\lambda$)

$$
\rho = \frac{\lambda \, E[S_{\text{rounded}}]}{B} \implies \lambda = \frac{\rho \, B}{E[S_{\text{rounded}}]}
$$

Arrivals per hour are drawn from $\text{Poisson}(\lambda)$, and each arriving patient receives a class sampled from the class mix above.

| Workload Band | Offered-Load Range ($\rho$) | Illustrative $\lambda$ at $B=10$, nominal $E[S]=40.8$ |
| :--- | :---: | :---: |
| **Low** | $0.5 \le \rho \le 0.7$ | $\approx 0.1471\text{ patients/hr}$ ($\rho=0.6$) |
| **Medium** | $0.8 \le \rho \le 1.0$ | $\approx 0.2206\text{ patients/hr}$ ($\rho=0.9$) |
| **High** | $1.1 \le \rho \le 1.3$ | $\approx 0.2941\text{ patients/hr}$ ($\rho=1.2$) |

*(Illustrative values only; the actual $\lambda$ uses the empirical $E[S_{\text{rounded}}]$ recorded in `freeze_record.json`.)*

---

## 5. Patient Deterioration Hazard & SLA Definitions

### 5.1 Deterioration Hazard Function
While waiting in queue, a patient can experience an adverse event (deterioration exit from the queue). The class-specific hourly hazard probability is:

$$
p_k(w) = \min\left(1, \; p_{0,k}\left(1 + \frac{w}{T_{\text{haz},k}}\right)\right)
$$

where $k$ is the patient class, $w$ is waiting age in hours **before** the current hourly increment, $p_{0,k}$ is the baseline hourly hazard at $w=0$, and $T_{\text{haz},k}$ controls linear risk escalation.

| Class ($k$) | Initial Hazard ($p_{0,k}$) | Hazard Escalation Scale ($T_{\text{haz},k}$) |
| :--- | :---: | :---: |
| **Critical** | $0.020$ | $12\text{ hours}$ |
| **Urgent** | $0.010$ | $24\text{ hours}$ |
| **Standard** | $0.005$ | $48\text{ hours}$ |

**Calibration Target:** Under Fixed Priority at $\rho \ge 1.0$, calibrate $(p_{0,k}, T_{\text{haz},k})$ to produce an **unweighted overall adverse-event rate of 5–15%** on calibration scenarios, and explicitly log both weighted burden and per-class adverse rates.

### 5.2 SLA Waiting Thresholds

| Class ($k$) | SLA Waiting Threshold ($T_{\text{SLA},k}$) |
| :--- | :---: |
| **Critical** | $2\text{ hours}$ |
| **Urgent** | $6\text{ hours}$ |
| **Standard** | $12\text{ hours}$ |

A patient breaches their SLA when waiting age is **strictly greater than** the class threshold:

$$
\text{breach}_i = \mathbb{I}\left[w_i > T_{\text{SLA},k}\right]
$$

---

## 6. Formal MDP Formulation & Corrected Event Order (Report Section II-B)

The environment is modeled as a Markov Decision Process $\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, R, \gamma)$ with discount factor $\gamma = 0.99$ applied per agent decision consistently across Q-Learning, DQN, and PPO.

### 6.1 Zero-Based 13-Feature Observation Space ($\mathcal{S} \subset \mathbb{R}^{13}$)
The environment returns a 13-dimensional `float32` vector of shape `(13,)` using **zero-based indexing (`obs[0]` through `obs[12]`)**.

**Strict Anti-Leakage Rules:** Never expose true offered load ($\rho$), true arrival rate ($\lambda$), future arrivals, sampled future stay, or realized remaining stay.  
**Design Note on Scale Invariance:** Capacity features (`obs[0]`, `obs[1]`) and queue normalizations use relative ratios so neural policies generalize smoothly across trained capacities $B \in \{8, 10, 12\}$ and held-out interpolation capacities $B \in \{9, 11\}$.

| Index | Symbol | Feature Name | Mathematical Definition & Normalization |
| :---: | :---: | :--- | :--- |
| **`0`** | $f_0$ | Free Bed Ratio | $b_{\text{free}} / B \in [0, 1]$ |
| **`1`** | $f_1$ | Occupied Bed Ratio | $N_{\text{occupied}} / B \in [0, 1]$ |
| **`2`** | $f_2$ | Norm. Critical Queue | $\min(1, \; q_{\text{Critical}} / q_{\text{norm}})$ where $q_{\text{norm}} = 10.0$ |
| **`3`** | $f_3$ | Norm. Urgent Queue | $\min(1, \; q_{\text{Urgent}} / q_{\text{norm}})$ where $q_{\text{norm}} = 10.0$ |
| **`4`** | $f_4$ | Norm. Standard Queue | $\min(1, \; q_{\text{Standard}} / q_{\text{norm}})$ where $q_{\text{norm}} = 10.0$ |
| **`5`** | $f_5$ | Critical Max Wait Ratio | $\min(3, \; w_{\max, C} / T_{\text{SLA}, C})$ ($0$ if queue empty) |
| **`6`** | $f_6$ | Urgent Max Wait Ratio | $\min(3, \; w_{\max, U} / T_{\text{SLA}, U})$ ($0$ if queue empty) |
| **`7`** | $f_7$ | Standard Max Wait Ratio | $\min(3, \; w_{\max, S} / T_{\text{SLA}, S})$ ($0$ if queue empty) |
| **`8`** | $f_8$ | Critical Mean Wait Ratio | $\min(3, \; \bar{w}_{C} / T_{\text{SLA}, C})$ ($0$ if queue empty) |
| **`9`** | $f_9$ | Urgent Mean Wait Ratio | $\min(3, \; \bar{w}_{U} / T_{\text{SLA}, U})$ ($0$ if queue empty) |
| **`10`** | $f_{10}$ | Standard Mean Wait Ratio | $\min(3, \; \bar{w}_{S} / T_{\text{SLA}, S})$ ($0$ if queue empty) |
| **`11`** | $f_{11}$ | Mean Elapsed Bed Progress | $\frac{1}{N_{\text{occupied}}}\sum_{i \in \text{beds}} \min\left(1, \frac{e_i}{E[S_{k_i}]}\right)$ ($0$ if $N_{\text{occupied}}=0$) |
| **`12`** | $f_{12}$ | 24h Arrival-History Proxy | $\min\left(1, \; \frac{N_{\text{arr},24}}{B}\right)$ where $N_{\text{arr},24}$ is arrivals observed in past 24h |

*(Note: `q_norm = 10.0` is stored as `queue_norm_const` in `configs/environment.yaml` and locked in `freeze_record.json` so queue features have an unambiguous, bounded scale across all capacities.)*

### 6.2 Action Space ($\mathcal{A} = \{0, 1, 2, 3\}$) & Zero-Time Admission Substeps

| Action ID | Action Description | Validity Condition |
| :---: | :--- | :--- |
| `0` | **Admit one waiting Critical patient** (oldest first) | $b_{\text{free}} > 0$ and $q_{\text{Critical}} > 0$ |
| `1` | **Admit one waiting Urgent patient** (oldest first) | $b_{\text{free}} > 0$ and $q_{\text{Urgent}} > 0$ |
| `2` | **Admit one waiting Standard patient** (oldest first) | $b_{\text{free}} > 0$ and $q_{\text{Standard}} > 0$ |
| `3` | **`WAIT`: close current simulated hour** | Always valid |

* **Zero-Time Substeps:** Admission actions (`0, 1, 2`) immediately move the oldest waiting patient of that class into a free bed, do **not** advance the simulated hour, and return `reward = 0.0`. The agent can execute multiple admission substeps within the same hour before choosing `WAIT`.
* **Explicit Querying:** The agent is queried at every decision point, including `WAIT`-only states (no silent auto-`WAIT`). Invalid admission actions raise `ValueError`.

### 6.3 Corrected Single-Call `step(action)` & `WAIT` Event Order (v3.3.2 Fix; Six Sub-Steps 3a–3f)
To ensure Gymnasium API consistency—and guarantee that newly arriving patients are **always observed by the agent before facing a deterioration draw**—the environment follows this exact sequence:

1. **At `reset(seed)` (Initialization of Hour $t=0$):**
   * Execute the 168-hour Fixed Priority burn-in.
   * At the start of measured hour $t=0$, process scheduled discharges from the final burn-in tick and generate initial arrivals for hour $t=0$ (with waiting age $w=0$).
   * Return the initial decision-phase observation `obs` so the agent can admit hour-$0$ patients.
2. **If `action in {0, 1, 2}` (Zero-Time Admission Substep):**
   * Admit the oldest waiting patient of class `action` into a bed (`elapsed_treatment = 0`).
   * Return `(obs, 0.0, False, False, info)` without advancing the hour.
3. **If `action == 3` (`WAIT` — Closes Hour $t$ and Opens Hour $t+1$):**
   * **Step 3a (Deterioration on Unadmitted Queue):** Draw adverse events for all patients still waiting at the end of hour $t$'s decision phase, using their current waiting age $w$ **before** increment. Remove deteriorated patients from the queue and record adverse exits.
   * **Step 3b (Progress Clocks):** Increment waiting age $w_i \leftarrow w_i + 1$ for all remaining waiting patients, and increment elapsed treatment $e_j \leftarrow e_j + 1$ for all in-bed patients (including those admitted during hour $t$'s decision phase).
   * **Step 3c (SLA & Reward):** Evaluate strict SLA breaches ($w_i > T_{\text{SLA},k}$) and compute the hourly reward $R(t)$ for hour $t$.
   * **Step 3d (Advance Clock & Check Truncation):** Increment measured hour $t \leftarrow t + 1$. If $t == 336$, return `(obs, reward, False, True, info)`.
   * **Step 3e (Start of Hour $t+1$ — Discharge & New Arrivals):** If $t < 336$, discharge in-bed patients whose elapsed treatment $e_j == S_j$, then generate new $\text{Poisson}(\lambda)$ arrivals for hour $t+1$ (with $w=0$).
   * **Step 3f (Return Next Decision Observation):** Return `(obs, reward, False, False, info)` so the agent observes the newly freed beds and new arrivals before making hour $t+1$ admissions.

---

## 7. Reward Functions & Bellman Optimality (Report Sections II-C & II-D)

Common constants: normalization scale $Z = 100$, class weights $\omega_C = 3,\ \omega_U = 2,\ \omega_S = 1$, and discount $\gamma = 0.99$. Per-hour quantities:

* $q_k(t)$ — waiting queue count of class $k$ at the end of hour $t$.
* $A_k(t)$ — adverse events of class $k$ drawn in Step 3a.
* $\beta_k(t)$ — **newly triggered SLA breach transitions** of class $k$ in Steps 3b/3c, counted **once per patient** at the hour their waiting age moves from $w_i = T_{\text{SLA},k}$ to $T_{\text{SLA},k} + 1$. This prevents unbounded scale distortion during sustained congestion.

### 7.1 Reward Variants ($R_1, R_2, R_3$)

* **$R_1$ — Reference Reward** (Queue $= 1.0$, Adverse $= 250$, SLA $= 0$):
  $$
  R_1(t) = -\frac{1}{100}\left[ \sum_k \omega_k q_k(t) + 250 \sum_k \omega_k A_k(t) \right]
  $$

* **$R_2$ — Reduced Queue-Cost Reward** (Queue $= 0.1$, Adverse $= 250$, SLA $= 0$):
  $$
  R_2(t) = -\frac{1}{100}\left[ 0.1 \sum_k \omega_k q_k(t) + 250 \sum_k \omega_k A_k(t) \right]
  $$
  *(Differs from $R_1$ solely in the queue holding coefficient to isolate congestion-penalty sensitivity.)*

* **$R_3$ — SLA-Aware Reward** (Queue $= 1.0$, Adverse $= 250$, SLA $= 1.0$ unweighted once-per-breach):
  $$
  R_3(t) = -\frac{1}{100}\left[ \sum_k \omega_k q_k(t) + 250 \sum_k \omega_k A_k(t) + \sum_k \beta_k(t) \right]
  $$
  *(Differs from $R_1$ solely by adding an unweighted SLA-breach event penalty for clean single-factor ablation.)*

### 7.2 Reward Validation & Bellman Optimality
* `test_abandonment.py` verifies across every class and reward variant that exiting the queue via an adverse event is strictly worse than waiting under tested conditions.
* Value-based agents optimize the masked Bellman optimality equation:
  $$
  Q^*(s, a) = \mathbb{E}\left[ R_{t+1} + \gamma \max_{a' \in \mathcal{A}_{\text{valid}}(s')} Q^*(s', a') \;\middle\vert\; S_t = s, A_t = a \right]
  $$

---

## 8. Baseline Policies & RL Algorithms (Report Section II-E)

### 8.1 Five Rule-Based & Random Baselines
1. **Random-Valid:** Uniformly samples from $\mathcal{A}_{\text{valid}}(s)$ (including `WAIT`).
2. **FCFS:** Identifies the single earliest-arriving waiting patient across all queues (tie-breaking by lowest patient ID) and selects that patient's class action (`0, 1, or 2`).
3. **Fixed Priority:** Admits Critical (`0`), then Urgent (`1`), then Standard (`2`); oldest waiting patient first within each class.
4. **Severity-Weighted Greedy:** Selects the waiting class maximizing instantaneous urgency-adjusted risk per unit expected bed time (with deterministic class-priority tie-breaking):
   $$
   \text{score}_k = \frac{\omega_k \, p_k(w_{\max,k})}{E[S_k]}
   $$
5. **Reservation:** If $b_{\text{free}} \le r$ (with threshold $r$ tuned exclusively on validation scenarios), admits Critical patients (`0`) only or chooses `WAIT`; otherwise follows Fixed Priority.

### 8.2 Three Masked RL Algorithms
1. **Tabular Q-Learning:**
   * **State Abstraction ($2,304$ states):** Discretizes the 13D observation into: Free beds (`0`, `1`, `2`, `3+` $\to 4$), per-class queue counts (`0`, `1`, `2–3`, `4+` $\to 4^3 = 64$), oldest Critical wait ratio $w_{\max,C}/T_{\text{SLA},C}$ (`<0.5`, `0.5–1.0`, `>1.0` $\to 3$), and 24h arrival proxy $f_{12}$ (`<0.40`, `0.40–0.60`, `>0.60` $\to 3$), yielding $4 \times 64 \times 3 \times 3 = \mathbf{2,304}$ states.
   * **Update & Fallback:** Uses masked next-state max $\max_{a' \in \mathcal{A}_{\text{valid}}(s')} Q(s', a')$. At inference, if state visit count $< 5$, falls back to **Fixed Priority** and logs the exact fallback rate (plus a no-fallback ablation).
2. **Deep Q-Network (DQN):**
   * Multi-layer perceptron (`13 -> 128 -> 128 -> 4`) with experience replay buffer, periodic target network $\theta^-$, $\epsilon$-greedy exploration over $\mathcal{A}_{\text{valid}}(s)$, and masked Bellman targets $y = r + \gamma \max_{a' \in \mathcal{A}_{\text{valid}}(s')} Q(s', a'; \theta^-)$.
3. **Proximal Policy Optimization (`MaskablePPO`):**
   * Uses `sb3-contrib`'s `MaskablePPO` with an `ActionMasker` wrapper so invalid admission actions receive $-\infty$ logits (strictly $0.0$ probability) during both rollout collection and inference.

---

## 9. Generalization Architecture, Randomized Training Episodes & Seed Separation

To prevent overfitting to fixed arrival trajectories and guarantee strong generalization on unseen random seeds, MediAlloc enforces **randomized episode generation** and **strict 3-tier seed separation**:

```text
[Randomized Scenario Generator] (Fresh Episode Seed per Training Episode)
   │  ├── Experiment A: B ~ Uniform{8, 10, 12}, rho ~ Uniform[0.5, 1.3]  (9 & 11 beds HELD OUT)
   │  └── Experiment B: B ~ Uniform{8, 10, 12}, rho ~ Uniform[0.5, 1.0]  (rho >= 1.1 HELD OUT)
   ▼
[168-Hour Burn-In] (Fresh stochastic realization under Fixed Priority)
   ▼
[336-Hour Measured Episode] (Agent makes masked admission decisions; Replay / Policy Update)
   ▼
[Disjoint Validation Manifest] ──► Checkpoint Selection & SLA Feasibility Guardrail
   ▼
[Disjoint Held-Out Test Manifest + Unseen Instructor Seeds] ──► Final Evaluation (Zero Retraining)
```

### 9.1 Mandatory Randomized Training Episode Rule
Every single training episode must independently sample a fresh training-episode seed and generate a completely new stochastic realization:

| Parameter | Training Episode Behavior |
| :--- | :--- |
| **Bed Capacity ($B$)** | Randomly sampled uniformly from $\{8, 10, 12\}$ (`9` and `11` strictly excluded from training) |
| **Workload ($\rho$)** | Sampled uniformly from $[0.5, 1.3]$ (Exp A) or $[0.5, 1.0]$ (Exp B) |
| **Patient Arrivals** | Fresh $\text{Poisson}(\lambda)$ realization |
| **Patient Classes** | Fresh multinomial class assignments |
| **Treatment Durations** | Fresh Gamma samples ($CV=0.6$) |
| **Deterioration Draws** | Fresh stochastic hazard realizations |
| **Burn-In Period** | Fresh 168-hour Fixed Priority realization |
| **Patient IDs** | Fresh sequential IDs within the episode |

### 9.2 Strict 3-Tier Seed Separation
1. **Training-Run Seeds (3 per algorithm):** Control neural network weight initialization, Q-table tie-breaking, exploration schedules, and the master `SeedSequence` stream for each independent run (to measure training stability: mean $\pm$ std).
2. **Training-Episode Seeds (Thousands per run):** Generated sequentially from each training run's `SeedSequence` so every episode encounters a unique scenario (e.g., 1,200–10,000 unique episodes depending on benchmarked steps/sec).
3. **Validation & Test Seed Manifests (Disjoint & Frozen):** Pre-generated scenario manifests (`data/scenario_manifests/validation_manifest.json` and `test_manifest.json`) completely disjoint from all training-episode seeds. Validation seeds select checkpoints; test seeds are evaluated **once** at the end and never used for training or tuning.

### 9.3 Staged Run Matrix (Waves 1–3)
* **Wave 1 (Algorithm Comparison):** Experiment A, Reward $R_1$, all 3 RL algorithms $\times$ 3 training-run seeds = **9 runs**.
* **Wave 2 (Reward Ablation):** Select the best feasible RL algorithm on validation scenarios; train on $R_2$ and $R_3$ $\times$ 3 training-run seeds each = **6 runs**.
* **Wave 3 (Workload Surge Generalization):** Train the selected algorithm on Experiment B ($\rho \le 1.0$, 1–3 seeds) and test on unseen high-load surge scenarios ($\rho \ge 1.1$).

---

## 10. Evaluation Metrics & Feasibility Guardrails

Only patients whose arrival hour falls within the **336-hour measured window** belong to the evaluation cohort (burn-in carryover patients are excluded from all numerators and denominators).

### 10.1 Primary Metric: Weighted Adverse-Event Burden per Arrival (WAR)

$$
\text{WAR} = \frac{\sum_k \omega_k N_{\text{adverse}, k}}{N_{\text{measured arrivals}}}
$$

* **Terminology & Interpretation:** Because the numerator weights adverse events by class priority ($\omega_C=3, \omega_U=2, \omega_S=1$), $\text{WAR}$ represents the **weighted adverse-event burden per measured arrival** (not bounded in $[0, 1]$ and never described as an ordinary percentage). **Lower is better.**
* **Cohort Rules:** Denominator includes all measured-window arrivals (including patients still waiting at hour 336); numerator counts adverse exits of **cohort patients** (those who arrived in the measured window) occurring on or before hour 336; adverse exits of burn-in carryover patients are excluded.

### 10.2 Mandatory Class-Wise SLA Feasibility Guardrail
On validation scenarios, for **every patient class** $k \in \{\text{Critical}, \text{Urgent}, \text{Standard}\}$ **separately**, a candidate policy's SLA adherence must be no more than 5 percentage points below Fixed Priority:

$$
\text{SLA}_{\text{candidate}, k} \ge \text{SLA}_{\text{FixedPriority}, k} - 0.05 \quad \forall k
$$

Any RL agent violating this constraint for even one class is disqualified from primary selection regardless of how low its WAR is.

### 10.3 Censored SLA Adherence & Secondary Metrics
* **SLA Adherence:** Admitted at or before $T_{\text{SLA},k}$ $\to$ adherent; adverse exit or waiting $> T_{\text{SLA},k}$ $\to$ breached; still waiting at hour 336 before $T_{\text{SLA},k}$ $\to$ right-censored and excluded from the SLA denominator:
  $$
  \text{SLA}_k = \frac{N_{\text{adherent}, k}}{N_{\text{adherent}, k} + N_{\text{breached}, k}} \times 100\%
  $$
* **Secondary Metrics:** Unweighted overall adverse-event rate ($\%$), per-class adverse-event rate ($\%$), per-class SLA adherence ($\%$), mean and p95 wait times (reporting right-censored count), weighted queue cost, ICU bed utilization ($\%$), unresolved patient count, training wall-clock time, inference latency (ms/step), Q-Learning fallback rate ($\%$), and multi-seed convergence curves (mean $\pm$ std).

---

## 11. Model Metadata Schema & 7-Page Streamlit Dashboard

### 11.1 Mandatory Checkpoint Metadata JSON Schema
Every saved model checkpoint in `models/` must include a companion `metadata.json` recording training provenance and generalization boundaries:

```json
{
  "algorithm": "dqn",
  "reward_id": "R1",
  "experiment": "A",
  "training_run_seed": 123,
  "episode_seed_strategy": "SeedSequence_fresh_per_episode",
  "training_episodes_completed": 1500,
  "training_steps": 615000,
  "observation_version": "1.1",
  "action_version": "1.1",
  "environment_version": "3.3.2",
  "gamma": 0.99,
  "trained_beds": [8, 10, 12],
  "validated_beds": [8, 9, 10, 11, 12],
  "class_mix": {"critical": 0.2, "urgent": 0.3, "standard": 0.5},
  "sla_threshold_hours": {"critical": 2, "urgent": 6, "standard": 12},
  "validated_episode_hours": 336,
  "burn_in_hours": 168,
  "rho_train_min": 0.5,
  "rho_train_max": 1.3,
  "rho_validated_cells": [0.6, 0.9, 1.2],
  "validation_manifest_id": "val_manifest_v1",
  "test_manifest_id": "test_manifest_v1",
  "training_complete": true,
  "model_path": "models/dqn/expA_R1_seed123.pt",
  "config_snapshot": "results/freeze_record.json",
  "git_commit": "<actual_git_hash>",
  "library_versions": {}
}
```

*(Example shown is an Experiment A DQN run. Experiment B checkpoints record `"experiment": "B"` and `"rho_train_max": 1.0`. `<actual_git_hash>` and `library_versions` are filled by the exporter at save time.)*

### 11.2 7-Page Streamlit Dashboard (`app/streamlit_app.py`)
1. **Overview:** Project purpose, synthetic simulation safety disclaimer, configuration summary, and checkpoint provenance.
2. **Simulation Setup:** Interactive selection of capacity $B$, workload $\rho$, reward ID, and policy—strictly validated against `metadata.json` (blocking version mismatches and labeling $B \in \{9, 11\}$ as *"interpolated, validated in Experiment A"*).
3. **Live / Replay Simulation:** Hourly playback of bed occupancy, waiting queues, zero-time admissions, discharges, adverse exits, and arbitrary unseen-seed testing without retraining.
4. **Policy Comparison:** Side-by-side comparison of all 3 RL agents and 5 baselines on identical test scenarios.
5. **Performance Metrics:** WAR burden, per-class adverse rates, SLA adherence, mean/p95 wait times, utilization, and censored counts.
6. **Training Results:** Multi-seed convergence curves (mean $\pm$ std), training wall-clock time, and checkpoint metadata details.
7. **Methodology & Limitations:** MDP equations, 6-step `WAIT` event order, $R_1/R_2/R_3$ formulas, and honest limitations.

---

## 12. Quickstart & Package Installation Commands

Because the codebase uses a `src/medialloc/` package layout, install the repository in editable mode first so all `python -m` entrypoints resolve cleanly:

```bash
# 1. Create virtual environment & install MediAlloc in editable mode
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -e .                 # Installs package & dependencies from pyproject.toml

# 2. Run all 8 `pytest` test modules (freeze gate)
pytest tests/ -v

# 3. Calibrate empirical E[S_rounded] & hazards, then generate freeze_record.json
python -m medialloc.evaluation.calibrate --output results/freeze_record.json

# 4. Execute Wave 1 (Exp A, R1, Q-Learning + DQN + PPO x 3 training-run seeds = 9 runs)
python -m medialloc.training.run_wave --wave 1 --config configs/experiments.yaml

# 5. Execute Wave 2 (Best feasible algo on R2 & R3) and Wave 3 (Exp B workload generalization)
python -m medialloc.training.run_wave --wave 2 --config configs/experiments.yaml
python -m medialloc.training.run_wave --wave 3 --config configs/experiments.yaml

# 6. Evaluate all 8 policies on common held-out test manifests & unseen seeds
python -m medialloc.evaluation.evaluate_all --out results/tables/

# 7. Generate 400-600 DPI PNG figures (then copy needed ones into report/figures/)
python -m medialloc.evaluation.plot_results --results results/tables/ --out results/figures/

# 8. Launch the 7-page Streamlit Dashboard
streamlit run app/streamlit_app.py
```

---

## 13. Testing, Freeze Gates & `freeze_record.json`

No full-scale RL training begins until all 8 `pytest` test modules pass:
1. `test_environment_contract.py`: `(13,)` `float32` finite obs, zero-time admissions returning `0.0` reward, `ValueError` on invalid actions, `WAIT`-only querying, `truncated=True` at hour 336.
2. `test_event_order.py`: Verifies the exact v3.3.2 `WAIT` sequence (deterioration on unadmitted queue $\to$ clock increment $\to$ SLA & reward $\to$ hour advance $\to$ new-hour discharge & arrivals $\to$ decision observation) so new arrivals never face deterioration before being seen by the agent.
3. `test_action_mask.py`: Mask correctness across free/full beds and empty/non-empty queues.
4. `test_rewards.py`: Hand-calculated unit tests for $R_1, R_2, R_3$ and once-per-breach $\beta_k(t)$ counting.
5. `test_abandonment.py`: Verifies leaving the queue via adverse event is strictly worse than waiting across every class and reward variant.
6. `test_metrics.py`: Verifies WAR burden formula, burn-in carryover exclusion, right-censoring at hour 336, and class-wise SLA adherence.
7. `test_reproducibility.py`: Deterministic RNG keyed by scenario seed, patient ID, event type, and waiting age; immutable cached burn-in copies across evaluation policies; fresh scenario randomization across training episode seeds.
8. `test_gymnasium.py`: Official `gymnasium.utils.env_checker.check_env`, masked Bellman targets in Q-Learning/DQN, zero probability on invalid actions in `MaskablePPO`, checkpoint save/load round-trip, and unseen-seed inference without retraining.

---

## 14. Report Structure & Assignment Compliance (`rlreport.cls`)

The final report in `report/main.tex` must satisfy every requirement of the professor's template (`RL_Project_Report_Title.pdf`):
* **LaTeX Template Compliance:** Preserve `\displayStyle{article}` immediately after `\begin{document}` (if undefined in `rlreport.cls`, document the verification/resolution). Total length must be **at least 12 pages**.
* **Abstract (200–300 words):** Motive (3–4 lines), Method (4 lines), Key Results (3–4 lines), Conclusion (2 lines), written strictly from measured logs.
* **Section I — Introduction ($\ge 2$ pages):** Clinical/operational motivation, literature review cited via `ref.bib`, research gaps, synthetic-simulation disclaimer, and explicit contributions.
* **Section II — Methodology ($4\text{--}5$ pages):**
  * *II-A:* Synthetic data generation & arrival/duration distributions.
  * *II-B:* Formal MDP $(\mathcal{S}, \mathcal{A}, \mathcal{P}, R, \gamma)$ with a custom **400–600 DPI** agent–environment diagram (`8–12 px` internal fonts), mathematical justifications for States, Actions, Transition Dynamics, and Episode Termination, plus exact hardware/software specs.
  * *II-C:* Mathematical derivation of $R_1, R_2, R_3$ and once-per-breach SLA accounting.
  * *II-D:* Value functions and masked Bellman optimality equation.
  * *II-E:* Theory, pseudocode, network architectures, and justifications for Q-Learning, DQN, and MaskablePPO.
* **Section III — Results ($3\text{--}4$ pages):**
  * Convergence comparison of all 3 RL algorithms + comparison against all 5 baselines.
  * Selection and justification of the best feasible algorithm on **at least two criteria** (e.g., timesteps to converge, capacity/workload generalization robustness across Exp A & B, or computational complexity).
  * Reward ablation ($R_1$ vs. $R_2$ vs. $R_3$).
  * Numerical tables, convergence curves, and live Streamlit screenshots saved as `.png` at **400–600 DPI**.
* **Section IV — Conclusion:** Summary of measured findings, assumptions, limitations, future work, and explicit contributor roles for all 5 team members.
* **References & Appendix:** Complete `ref.bib`, full project source code in **Appendix A**, and supplementary figures/tables in **Appendix B**.

---

## 15. Honest Limitations & Final Acceptance Checklist

### 15.1 Limitations to State Explicitly
1. Synthetic arrivals, classes, treatment durations, and adverse-event hazards do not represent real clinical populations.
2. Modeling a single ICU omits hospital-wide step-down transfers, nursing ratios, and equipment constraints.
3. Three patient classes simplify continuous physiological acuity.
4. Non-preemptive treatment and fixed bed capacity are simplifying assumptions.
5. The 13D observation is an engineered summary and may not be strictly Markovian.
6. Feature `obs[12]` ($f_{12}$) is a noisy 24-hour arrival proxy, not true offered load $\rho$.
7. Q-Learning relies on a 2,304-state discretization and Fixed Priority fallback for sparsely visited states.
8. Fixed Priority burn-in shapes initial episode states at hour 0.
9. Discount factor $\gamma = 0.99$ is applied per agent decision rather than per elapsed simulated hour, so zero-time admission substeps also incur discounting.
10. Quantitative outcomes depend on chosen reward coefficients, SLA thresholds, hazard calibration, and workload ranges.
11. Strong simulation performance does not establish clinical effectiveness or real-world safety.

### 15.2 Final Submission Acceptance Checklist
* [ ] `pyproject.toml` installs cleanly via `pip install -e .` and all four YAML configs are version-controlled.
* [ ] Environment implements the corrected v3.3.2 6-step `WAIT` event order (no deterioration before arrival observation).
* [ ] Zero-based 13-feature schema (`obs[0..12]`) is documented, leak-free, normalized, and tested.
* [ ] Training episodes generate fresh randomized realizations while training-run, episode, validation, and test seeds remain strictly disjoint.
* [ ] All 3 RL agents (Q-Learning, DQN, MaskablePPO) train and load checkpoints with complete `metadata.json`.
* [ ] All 5 baselines run on the identical environment and common test manifests.
* [ ] All 8 `pytest` test modules pass and `results/freeze_record.json` is recorded prior to Wave 1 training.
* [ ] Primary metric (`WAR` weighted burden per arrival) and class-wise SLA feasibility guardrail are enforced.
* [ ] **Unseen-Seed Generalization Acceptance Test:** Saved models execute inference on a completely new random seed without retraining or test-time learning.
* [ ] 7-page Streamlit dashboard validates `metadata.json` and blocks unsupported configurations.
* [ ] All report plots are generated from saved logs at 400–600 DPI, and `report/main.tex` meets the 12+ page minimum, 200–300 word abstract, code appendix, bibliography, and 5-member contribution breakdown with zero fabricated claims.