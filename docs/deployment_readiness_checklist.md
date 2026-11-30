# MediAlloc v3.3.2 — Deployment Readiness Checklist

**Author:** M1 — Environment & Integration Lead  
**Branch:** `integration/v3.3.2` | **HEAD:** `c1cb3486fa845cccc9707ed42f81698355876e9a`  
**Inspection date:** 2026-11-30 | **Status:** READ-ONLY audit — no files modified

---

## 1. `pyproject.toml` Dependency Declarations

Inspected: `pyproject.toml` (47 lines, fully read).

### 1A. Core runtime dependencies (always installed)

| Package | Constraint | Installed version | Status |
|---------|-----------|-------------------|--------|
| `gymnasium` | `>=0.29,<2.0` | 1.4.0 | ✅ |
| `numpy` | `>=1.24` | 1.26.4 | ✅ |
| `scipy` | `>=1.10` | 1.16.3 | ✅ |
| `pyyaml` | `>=6.0` | 6.0.4 | ✅ |
| `torch` | `>=2.0` | 2.15.0 | ✅ |
| `stable-baselines3` | `>=2.3` | 2.9.2 | ✅ |
| `sb3-contrib` | `>=2.3` | 2.9.2 | ✅ |

### 1B. Optional `[dashboard]` dependencies

| Package | Constraint | Installed version | Status |
|---------|-----------|-------------------|--------|
| `streamlit` | `>=1.28` | 1.49.1 | ✅ |
| `plotly` | `>=5.0` | — | ❌ **NOT INSTALLED** |
| `matplotlib` | `>=3.7` | 3.10.1 | ✅ |
| `pandas` | `>=2.0` | 2.2.3 | ✅ |

### 1C. Optional `[dev]` dependencies (not needed for deployment)

| Package | Constraint |
|---------|-----------|
| `pytest` | `>=7.4` |
| `pytest-cov` | `>=4.0` |

**Python requirement:** `>=3.10` — **local: 3.12.5** ✅

---

## 2. `app/streamlit_app.py` Dependency Analysis

### 2A. Direct top-level imports

```python
import json          # stdlib ✅
import random        # stdlib ✅
from pathlib import Path   # stdlib ✅
from typing import Any     # stdlib ✅
import streamlit as st     # dashboard dep ✅ installed
import pandas as pd        # dashboard dep ✅ installed
```

### 2B. Conditional / deferred imports (inside functions)

| Import | Location | Used for | Fallback if missing |
|--------|----------|----------|---------------------|
| `from medialloc.environment import ICUEnvironment` | Line 256, inside `create_live_environment()` | Page 3 — Live Gymnasium mode | No fallback — Live mode fails |
| `import plotly.graph_objects as go` | Lines 830, 866, inside `try/except ImportError` | Page 4 WAR chart & SLA chart | ⚠️ Falls back to `st.bar_chart()` with warning |

### 2C. Plotly usage scope (Pages 4 and 5)

Plotly is used **only** in two `try/except ImportError` blocks:

- **Page 4, WAR tab** (line 830): interactive horizontal bar chart with hover, reference line.  
  Fallback: `st.bar_chart(df.set_index("Policy")["war"])` — renders, no interactivity.
- **Page 4, SLA tab** (line 866): grouped bar chart per patient class (Critical/Urgent/Standard).  
  Fallback: `st.warning("Install plotly for interactive charts.")` — **no chart rendered**.

> **Impact:** Page 5 (Performance Metrics) uses no plotly — only DataFrames and LaTeX cards.  
> Page 6 (Training Results) uses `st.image()` only — no plotly.

### 2D. Data files referenced by the app

| Variable | Resolved path | Purpose | Present? |
|----------|--------------|---------|---------|
| `TABLES_DIR / "policy_comparison.csv"` | `results/tables/policy_comparison.csv` | Pages 4, 5, 6 — metric table | ❌ `results/tables/` dir does not exist |
| `TABLES_DIR / "eval_summary.json"` | `results/tables/eval_summary.json` | (not directly loaded by app) | ❌ |
| `FIGURES_DIR / "fig_policy_war_comparison.png"` | `results/figures/fig_policy_war_comparison.png` | Page 6 — WAR comparison figure | ❌ `results/figures/` dir does not exist |
| `FIGURES_DIR / "fig_class_sla_comparison.png"` | `results/figures/fig_class_sla_comparison.png` | Page 6 — SLA class figure | ❌ |
| `MANIFESTS_DIR / "validation_manifest.json"` | `data/scenario_manifests/validation_manifest.json` | Page 3 — manifest mode | ✅ 15,475 B |
| `MANIFESTS_DIR / "test_manifest.json"` | `data/scenario_manifests/test_manifest.json` | Page 3 — manifest mode | ✅ 15,548 B |
| Checkpoint metadata JSONs | `models/{algo}/expA_R1_seed*_metadata.json` | Page 2 — metadata validation | ✅ (9 files present) |

---

## 3. Missing Deployment Dependencies

### 3A. Missing: `requirements.txt` at repository root

**Status:** ❌ File does not exist.  
**Impact:** Streamlit Community Cloud **cannot install dependencies** without either `requirements.txt` or a `packages.txt`. The alternative path (`pip install -e .`) requires `pyproject.toml` to be listed as the packages file in Streamlit Cloud settings — this is non-standard.

**Resolution required:** Create `requirements.txt` at repo root before deploying.  
**Owner:** M4 (the pinned version exists in `feat/dqn-ppo`) — pending cherry-pick authorization.

Minimum correct content for `requirements.txt`:

```
# MediAlloc v3.3.2 — Streamlit Community Cloud deployment
medialloc @ git+https://github.com/Dhruv-Patel-2007/MediAlloc.git@integration/v3.3.2
# OR if deploying from same repo (editable install not available on Cloud):
gymnasium>=0.29,<2.0
numpy>=1.24
scipy>=1.10
pyyaml>=6.0
torch>=2.0
stable-baselines3>=2.3
sb3-contrib>=2.3
streamlit>=1.28
plotly>=5.0
matplotlib>=3.7
pandas>=2.0
```

> **Note:** Streamlit Community Cloud does **not** support `pip install -e .`. All packages must be listed flat in `requirements.txt` or the app repo must be a proper installable package listed with its full dependency tree.

### 3B. Missing: `plotly` in local environment

**Status:** ❌ Not installed locally.  
**Impact:** Page 4 SLA tab renders only a warning (no chart). Page 4 WAR tab falls back to `st.bar_chart()`.  
**Fix:** `pip install -e ".[dashboard]"` — no file changes needed.  
**On Streamlit Cloud:** Will be automatically installed once `plotly>=5.0` appears in `requirements.txt`.

### 3C. Missing: `results/tables/` directory and `policy_comparison.csv`

**Status:** ❌ Directory and file do not exist in `integration/v3.3.2`.  
**Impact:** Pages 4, 5, 6 render `st.info("Run evaluate_all.py …")` placeholder — no metric tables.  
**Fix:** Either (a) run `evaluate_all.py` to generate the CSV, or (b) cherry-pick `results/tables/policy_comparison.csv` from `feat/eval-dashboard-report` (placeholder data).

### 3D. Missing: `results/figures/` directory and PNG figures

**Status:** ❌ Directory does not exist.  
**Impact:** Page 6 renders `st.info("WAR comparison figure will appear here…")` — no charts.  
**Fix:** Bring from `feat/eval-dashboard-report`: `fig_policy_war_comparison.png`, `fig_class_sla_comparison.png`.

### 3E. Missing: `.streamlit/config.toml`

**Status:** ❌ No `.streamlit/` directory.  
**Impact:** Streamlit uses defaults. For production deployment, it is recommended (not required) to pin the theme and server settings.  
**Optional content:**

```toml
[server]
headless = true
port = 8501

[theme]
base = "dark"
```

### 3F. Missing: `.gitignore` at repository root

**Status:** ❌ File does not exist in `integration/v3.3.2`.  
**Impact:** `models/*.pt`, `models/*.zip`, `models/*.npy`, `models/*.npz` (large binary files) may be accidentally committed. M4's `.gitignore` from `feat/dqn-ppo` already handles this.

---

## 4. Streamlit Community Cloud Settings

| Setting | Value |
|---------|-------|
| **Repository** | `Dhruv-Patel-2007/MediAlloc` |
| **Deployment branch** | `integration/v3.3.2` |
| **Main file path** | `app/streamlit_app.py` |
| **Python version** | `3.12` (matches local: 3.12.5; `pyproject.toml` requires `>=3.10`) |
| **Secrets** | None required — no environment variables or API keys used |
| **Packages file** | `requirements.txt` (must be created at repo root) |

> **Working directory:** The app resolves all paths relative to `REPO_ROOT = Path(__file__).resolve().parent.parent`.  
> On Streamlit Cloud, `__file__` will be `/mount/src/medialloc/app/streamlit_app.py`, so `REPO_ROOT` = `/mount/src/medialloc/`. All relative paths (`results/`, `data/`, `models/`, `configs/`) must exist in the deployed repository.

### 4A. Secrets/environment variables

None required. Confirmed by full source inspection:
- No `os.environ` calls in `streamlit_app.py`.
- No API keys, tokens, or external service calls.
- No `st.secrets` references.

---

## 5. Local Installation and Startup Commands

### 5A. First-time setup

```bash
# 1. Clone repository
git clone https://github.com/Dhruv-Patel-2007/MediAlloc.git
cd MediAlloc
git checkout integration/v3.3.2

# 2. Install medialloc package + all dashboard dependencies
pip install -e ".[dashboard]"
# This installs: gymnasium, numpy, scipy, pyyaml, torch, stable-baselines3,
# sb3-contrib, streamlit, plotly, matplotlib, pandas

# 3. Verify installation
python -c "import medialloc; print(medialloc.__version__)"
# Expected: 3.3.2 (or no __version__ — package imports cleanly)
```

### 5B. Launch dashboard

```bash
# From repository root (required for path resolution)
cd /path/to/MediAlloc
streamlit run app/streamlit_app.py
# Default URL: http://localhost:8501
```

### 5C. Quick import smoke test

```bash
python -c "
import streamlit
import pandas
import plotly
from medialloc.environment import ICUEnvironment
from medialloc.config_loader import load_all_configs
env = ICUEnvironment(B=10, rho=1.0, reward_id='R1')
obs, info = env.reset(seed=42)
print('obs shape:', obs.shape)
print('All imports OK')
"
# Expected: obs shape: (13,), All imports OK
```

---

## 6. Files Required to be Present in GitHub for Deployment

The following files and directories **must exist** in the `integration/v3.3.2` branch on GitHub for the deployed app to function correctly:

### 6A. Required for core app function

| Path | Purpose | Present in branch? |
|------|---------|-------------------|
| `app/streamlit_app.py` | Main application entry point | ✅ |
| `src/medialloc/` | Full Python package | ✅ |
| `configs/environment.yaml` | Environment configuration | ✅ |
| `configs/experiments.yaml` | Experiment configuration | ✅ |
| `configs/calibration.yaml` | Calibration configuration | ✅ |
| `configs/training.yaml` | Training configuration | ✅ |
| `pyproject.toml` | Package metadata and build config | ✅ |
| `requirements.txt` | Dependency list for Streamlit Cloud | ❌ **MISSING** |
| `data/scenario_manifests/validation_manifest.json` | Page 3 manifest mode | ✅ |
| `data/scenario_manifests/test_manifest.json` | Page 3 manifest mode | ✅ |

### 6B. Required for metric pages (4, 5, 6)

| Path | Purpose | Present in branch? |
|------|---------|-------------------|
| `results/tables/policy_comparison.csv` | Metric table (all pages using `load_policy_table()`) | ❌ **MISSING** |
| `results/figures/fig_policy_war_comparison.png` | Page 6 WAR chart | ❌ **MISSING** |
| `results/figures/fig_class_sla_comparison.png` | Page 6 SLA class chart | ❌ **MISSING** |

> **Note:** Pages 4–6 have graceful fallbacks (`st.info()`) when these files are absent. The app will not crash, but metric visualisations will not render.

### 6C. Required for Page 2 — Checkpoint Metadata Validation

| Path pattern | Algo | Present locally? | Committed to branch? |
|---|---|---|---|
| `models/q_learning/expA_R1_seed42.npz` | Q-Learning | ✅ | ⚠️ Check `.gitignore` |
| `models/q_learning/expA_R1_seed42_metadata.json` | Q-Learning | ✅ | ✅ |
| `models/dqn/expA_R1_seed42.pt` | DQN | ✅ | ⚠️ Check `.gitignore` |
| `models/dqn/expA_R1_seed42_metadata.json` | DQN | ✅ | ✅ |
| `models/ppo/expA_R1_seed42.zip` | PPO | ✅ | ⚠️ Check `.gitignore` |
| `models/ppo/expA_R1_seed42_metadata.json` | PPO | ✅ | ✅ |

> **Risk:** If `.gitignore` from `feat/dqn-ppo` is cherry-picked, model binary files (`.pt`, `.zip`, `.npz`) will be ignored and **not pushed to GitHub**. Streamlit Cloud will then fail to load checkpoints on Page 2 (agent inference). Consider whether binary model files should be tracked via Git LFS or hosted externally.

### 6D. Optional but recommended

| Path | Purpose |
|------|---------|
| `.gitignore` | Prevent accidental large-file commits |
| `.streamlit/config.toml` | Pin theme and server settings |
| `report/` | LaTeX source (not needed by app) |
| `README.md` | Already present ✅ |

---

## 7. Manual Verification Checklist — All 7 Dashboard Pages

Run `streamlit run app/streamlit_app.py` from repo root, then verify each page:

### Page 1 — Overview & Clinical Safety Disclaimer

- [ ] Page loads without error
- [ ] MediAlloc heading and version displayed in blue
- [ ] Clinical safety disclaimer banner visible
- [ ] Project description text renders correctly
- [ ] Sidebar navigation shows all 7 pages

### Page 2 — Simulation Setup & Metadata Validation

- [ ] Page loads without error
- [ ] Checkpoint metadata upload widget displays
- [ ] Upload a `metadata.json` from `models/q_learning/` → validation should PASS
- [ ] Upload an invalid JSON → validation should FAIL with a clear error message
- [ ] Seed role and reward_id fields shown correctly

### Page 3 — Live / Replay Simulation

- [ ] Demo mode renders scenario playback without error
- [ ] Live Gymnasium mode: "Initialize Environment" button appears
- [ ] Select `seed_role=training`, `reward_id=R1`, seed in range 0–99999
- [ ] Click Initialize → environment creates, hour=0, observation displayed
- [ ] Select action WAIT (action 3) → step executes, hour advances to 1
- [ ] Select Admit Critical (action 0) → step executes correctly
- [ ] Environment closes cleanly on page switch

### Page 4 — Policy Comparison (RL vs. 5 Baselines)

- [ ] Page loads without error
- [ ] If `results/tables/policy_comparison.csv` absent → `st.info()` placeholder renders (not an error)
- [ ] If CSV present → metric table renders with styled WAR column
- [ ] If `plotly` installed → WAR interactive bar chart renders
- [ ] If `plotly` not installed → `st.bar_chart()` fallback renders with warning
- [ ] SLA tab: grouped bar chart or warning renders

### Page 5 — Comprehensive Performance Metrics

- [ ] Page loads without error
- [ ] WAR formula renders as LaTeX
- [ ] SLA Feasibility Guardrail formula renders as LaTeX
- [ ] If CSV absent → `st.info()` placeholder
- [ ] If CSV present → Best Policy metric cards, guardrail table, wait-time table all render

### Page 6 — Training Convergence & Generalization Results

- [ ] Page loads without error
- [ ] "WAR Comparison" tab: if PNG absent → `st.info()` placeholder; if present → image renders
- [ ] "SLA by Class" tab: if PNG absent → `st.info()` placeholder; if present → image renders
- [ ] Experiment Summary section renders (or info box if no CSV)

### Page 7 — MDP Methodology, Event Order & Limitations

- [ ] Page loads without error
- [ ] 6-step WAIT sequence explanation renders
- [ ] MDP state space / action space specifications render
- [ ] Limitations section renders

---

## 8. Summary of Gaps — Prioritised Action List

| # | Gap | Blocking deployment? | Owner | Action |
|---|-----|---------------------|-------|--------|
| 1 | `requirements.txt` missing | 🔴 **YES** — Streamlit Cloud cannot install deps | M4 | Cherry-pick from `feat/dqn-ppo` or create manually |
| 2 | `plotly` not installed locally | 🟡 Partial — SLA tab renders no chart | M1 (local) | `pip install -e ".[dashboard]"` |
| 3 | `results/tables/` missing | 🟡 Pages 4–6 show placeholder only | M5/M2 | Bring from `feat/eval-dashboard-report` or run `evaluate_all.py` |
| 4 | `results/figures/*.png` missing | 🟡 Page 6 shows placeholder only | M5 | Bring from `feat/eval-dashboard-report` |
| 5 | `.gitignore` missing | 🟡 Risk of large binary commits | M4 | Cherry-pick from `feat/dqn-ppo` |
| 6 | Model binary files vs `.gitignore` | 🟡 Binaries may not deploy to Cloud | M1/M4 | Decide: Git LFS, external hosting, or keep tracked |
| 7 | `.streamlit/config.toml` absent | 🟢 Optional | M5 | Create after M5 dashboard PR |
| 8 | `streamlit_app.py` `use_container_width` deprecation | 🟢 Cosmetic only | M5 | Fix before 2025-12-31 |

---

*Document prepared by M1 (read-only inspection) — 2026-11-30. No files were modified during this audit.*
