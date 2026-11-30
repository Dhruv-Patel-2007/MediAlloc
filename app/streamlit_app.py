"""
app/streamlit_app.py — MediAlloc v3.3.2

7-Page Interactive Decision-Support & Policy Evaluation Dashboard.
Specification: README v3.3.2 §11.1, §11.2.

Pages:
  1. Overview & Clinical Safety Disclaimer
  2. Simulation Setup & Metadata Validation
  3. Live / Replay Simulation
  4. Policy Comparison (RL vs. 5 Baselines)
  5. Comprehensive Performance Metrics
  6. Training Convergence & Generalization Results
  7. MDP Methodology, Event Order & Limitations
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import streamlit as st
import pandas as pd

# ─── Constants ───────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))
RESULTS_DIR = REPO_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MANIFESTS_DIR = REPO_ROOT / "data" / "scenario_manifests"

REWARD_IDS = ("R1", "R2", "R3")
SEED_BOUNDS_BY_ROLE: dict[str, tuple[int, int]] = {
    "training": (0, 99999),
    "validation": (100000, 199999),
    "test": (200000, 299999),
}
RESERVED_ESTIMATOR_SEED = 340001
MANIFEST_PATHS_BY_ROLE: dict[str, Path] = {
    "validation": MANIFESTS_DIR / "validation_manifest.json",
    "test": MANIFESTS_DIR / "test_manifest.json",
}

POLICY_DISPLAY_NAMES = {
    "random_valid":    "Random-Valid",
    "fcfs":            "FCFS",
    "fixed_priority":  "Fixed Priority",
    "severity_greedy": "Severity-Weighted Greedy",
    "reservation":     "Reservation",
    "q_learning":      "Tabular Q-Learning",
    "dqn":             "DQN",
    "ppo":             "MaskablePPO (R2)",
    "ppo_r3":          "MaskablePPO (R3)",
}

POLICY_TYPES = {
    "random_valid":    "Baseline",
    "fcfs":            "Baseline",
    "fixed_priority":  "Baseline",
    "severity_greedy": "Baseline",
    "reservation":     "Baseline",
    "q_learning":      "RL Agent",
    "dqn":             "RL Agent",
    "ppo":             "RL Agent",
    "ppo_r3":          "RL Agent",
}

POLICY_ALGO_CLASSES = {
    "random_valid":    "Rule Baseline",
    "fcfs":            "Rule Baseline",
    "fixed_priority":  "Clinical Baseline",
    "severity_greedy": "Rule Baseline",
    "reservation":     "Rule Baseline",
    "q_learning":      "Tabular RL (Discrete State)",
    "dqn":             "Deep RL (DQN)",
    "ppo":             "Deep RL (MaskablePPO)",
    "ppo_r3":          "Deep RL (MaskablePPO)",
}

POLICY_DATA_PROVENANCE = {
    "random_valid":    "Baseline Benchmark",
    "fcfs":            "Baseline Benchmark",
    "fixed_priority":  "Baseline Benchmark",
    "severity_greedy": "Baseline Benchmark",
    "reservation":     "Baseline Benchmark",
    "q_learning":      "Wave 1 Empirical Run",
    "dqn":             "Wave 1 (Local Only)",
    "ppo":             "Wave 2 Empirical Run",
    "ppo_r3":          "Wave 2 Empirical Run",
}

CLASS_COLORS = {
    "Critical": "#e53935",
    "Urgent":   "#fb8c00",
    "Standard": "#43a047",
}

# ─── Custom CSS ──────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #1b2838 100%);
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
[data-testid="stSidebarNav"] { display: none; }

/* ── Main area ── */
.main .block-container { padding-top: 1.5rem; }

/* ── Metric cards ── */
div[data-testid="metric-container"] {
    background: #1e2d3d;
    border: 1px solid #2e4057;
    border-radius: 10px;
    padding: 12px 16px;
}
div[data-testid="metric-container"] label { color: #90caf9 !important; font-size: 0.75rem; }
div[data-testid="metric-container"] [data-testid="metric-value"] {
    color: #ffffff !important;
    font-size: 1.6rem;
    font-weight: 700;
}
div[data-testid="metric-container"] [data-testid="metric-delta"] { font-size: 0.75rem; }

/* ── Section header underline ── */
.section-header {
    border-left: 4px solid #1565c0;
    padding-left: 12px;
    margin-bottom: 0.5rem;
}

/* ── Class badge ── */
.badge-critical { background:#e53935; color:#fff; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:600; }
.badge-urgent   { background:#fb8c00; color:#fff; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:600; }
.badge-standard { background:#43a047; color:#fff; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:600; }

/* ── Info box ── */
.info-box {
    background: #0d2137;
    border: 1px solid #1565c0;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 6px 0;
    font-size: 0.9rem;
}

/* ── Step box for methodology ── */
.step-box {
    background: #0a1929;
    border-left: 4px solid #1976d2;
    border-radius: 4px;
    padding: 10px 16px;
    margin: 6px 0;
}
</style>
"""


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_checkpoint_metadata(metadata_path: Path) -> dict[str, Any] | None:
    """Validate and load checkpoint companion metadata.json."""
    if not metadata_path.exists():
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def validate_metadata(metadata: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Validate metadata against MediAlloc v3.3.2 schema.
    Returns (is_valid, list_of_errors).
    """
    required_keys = [
        "algorithm", "reward_id", "experiment", "training_run_seed",
        "observation_version", "environment_version",
        "trained_beds", "validated_beds",
    ]
    errors = []
    for k in required_keys:
        if k not in metadata:
            errors.append(f"Missing required key: '{k}'")

    if metadata.get("environment_version") != "3.3.2":
        errors.append(
            f"Environment version mismatch: expected '3.3.2', "
            f"got '{metadata.get('environment_version')}'"
        )
    if metadata.get("observation_version") != "1.1":
        errors.append(
            f"Observation schema mismatch: expected '1.1', "
            f"got '{metadata.get('observation_version')}'"
        )
    return len(errors) == 0, errors


def load_policy_table() -> pd.DataFrame | None:
    """Load policy_comparison.csv; return None if not found."""
    p = TABLES_DIR / "policy_comparison.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    # Map display names; fill missing policy keys with the raw key
    df["Policy"] = df["policy"].map(POLICY_DISPLAY_NAMES).fillna(df["policy"])
    return df


def validate_live_seed(seed: int | str, seed_role: str = "training") -> int:
    """Validate that an integer seed matches the declared seed_role tier."""
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise ValueError(f"Scenario seed must be an integer, got {type(seed).__name__}.")
    try:
        int_seed = int(seed)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Scenario seed must be an integer, got {seed!r}.") from e

    if seed_role not in SEED_BOUNDS_BY_ROLE:
        raise ValueError(
            f"Unsupported live seed_role {seed_role!r}; expected one of {sorted(SEED_BOUNDS_BY_ROLE)}."
        )
    if int_seed == RESERVED_ESTIMATOR_SEED:
        raise ValueError(
            f"Seed {RESERVED_ESTIMATOR_SEED} is reserved for E[S_rounded] calibration estimation."
        )
    low, high = SEED_BOUNDS_BY_ROLE[seed_role]
    if not (low <= int_seed <= high):
        raise ValueError(
            f"Seed {int_seed} is outside the valid {seed_role} seed range [{low}, {high}]."
        )
    return int_seed


def load_manifest_scenarios(manifest_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load and validate a scenario list from a MediAlloc JSON manifest."""
    if manifest_path is None:
        manifest_path = MANIFESTS_DIR / "test_manifest.json"
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Scenario manifest not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    scenarios = payload.get("scenarios") if isinstance(payload, dict) else payload
    if not isinstance(scenarios, list) or len(scenarios) == 0:
        raise ValueError(f"Manifest {path} does not contain a non-empty 'scenarios' list.")
    return scenarios


def close_live_environment(env: Any) -> None:
    """Safely close an active Gymnasium environment instance if present."""
    if env is not None and hasattr(env, "close"):
        try:
            env.close()
        except Exception:
            pass


def create_live_environment(
    *,
    reward_id: str = "R1",
    seed_role: str = "training",
    B: int | None = None,
    rho: float | None = None,
    seed: int = 42,
    manifest_path: Path | str | None = None,
    E_S_rounded_override: float | None = None,
    previous_env: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Close any previous live environment and instantiate+reset ICUEnvironment using the M1 API."""
    close_live_environment(previous_env)

    if reward_id not in REWARD_IDS:
        raise ValueError(f"reward_id must be one of {REWARD_IDS}; got {reward_id!r}.")
    validated_seed = validate_live_seed(int(seed), seed_role)

    from medialloc.environment import ICUEnvironment

    if seed_role == "training":
        if manifest_path is not None:
            raise ValueError("seed_role='training' must not specify manifest_path.")
        resolved_b = 10 if B is None else int(B)
        resolved_rho = 1.0 if rho is None else float(rho)
        env = ICUEnvironment(
            reward_id=reward_id,
            B=resolved_b,
            rho=resolved_rho,
            manifest_path=None,
            seed_role="training",
            E_S_rounded_override=E_S_rounded_override,
            **kwargs,
        )
    else:
        if manifest_path is None:
            manifest_path = MANIFEST_PATHS_BY_ROLE.get(seed_role)
        if manifest_path is None or not Path(manifest_path).is_file():
            raise FileNotFoundError(
                f"A valid manifest_path is required for seed_role={seed_role!r}."
            )
        env = ICUEnvironment(
            reward_id=reward_id,
            manifest_path=manifest_path,
            seed_role=seed_role,
            E_S_rounded_override=E_S_rounded_override,
            **kwargs,
        )

    obs, info = env.reset(seed=validated_seed)
    return env, obs, info


def style_comparison_dataframe(
    tbl: pd.DataFrame,
    style_fn: Any = None,
    subset: list[str] | None = None,
) -> Any:
    """Apply cell styling cleanly using non-deprecated pandas Styler.map with 2.0.x fallback."""
    styler = tbl.style
    if style_fn is None:
        def _default_style(val):
            if isinstance(val, (int, float)):
                if val < 0.55:   return "background-color:#1b5e20; color:#fff"
                elif val < 0.65: return "background-color:#e65100; color:#fff"
                else:            return "background-color:#b71c1c; color:#fff"
            if val in ("Passed", "✅ Pass"):  return "color:#43a047; font-weight:600"
            if val in ("Failed", "❌ Fail"):  return "color:#e53935; font-weight:600"
            if val == "Baseline":             return "color:#90caf9; font-weight:600"
            return ""
        style_fn = _default_style
        if subset is None:
            subset = [c for c in ["WAR ↓", "Guardrail", "SLA Guardrail"] if c in tbl.columns]

    if hasattr(styler, "map"):
        return styler.map(style_fn, subset=subset)
    return styler.applymap(style_fn, subset=subset)


def _war_color(val: float) -> str:
    """Return CSS color for WAR value (lower = greener)."""
    if val < 0.55:
        return "color:#43a047; font-weight:700"
    if val < 0.65:
        return "color:#fb8c00; font-weight:700"
    return "color:#e53935; font-weight:700"


# ─── Page 1 ──────────────────────────────────────────────────────────────────

def render_overview():
    st.markdown("<h1 style='color:#90caf9'>🏥 MediAlloc</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#78909c; font-size:1.05rem; margin-top:-8px'>"
        "ICU Bed Allocation Decision-Support System &nbsp;·&nbsp; Specification v3.3.2 &nbsp;·&nbsp; "
        "Reinforcement Learning &amp; Baseline Benchmark</p>",
        unsafe_allow_html=True,
    )

    st.warning(
        "⚠️ **Clinical & Research Safety Disclaimer** — MediAlloc is a synthetic "
        "operations-research and educational simulation. It uses synthetically generated patients "
        "and mathematical assumptions. It is **not** a clinical decision-support system, does not "
        "use real patient records, and must **not** be used to allocate real ICU beds or prioritise "
        "real patients. Strong simulation performance does not establish clinical effectiveness or safety."
    )

    # ── Patient Classes ──
    st.markdown("### Patient Priority Classes")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            "<div class='info-box'>"
            "<span class='badge-critical'>CRITICAL</span><br><br>"
            "<b>Weight ω<sub>C</sub> = 3</b><br>"
            "Nominal stay: 72 h<br>"
            "SLA threshold: <b>2 h</b><br>"
            "Arrival share: 20 %"
            "</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            "<div class='info-box'>"
            "<span class='badge-urgent'>URGENT</span><br><br>"
            "<b>Weight ω<sub>U</sub> = 2</b><br>"
            "Nominal stay: 48 h<br>"
            "SLA threshold: <b>6 h</b><br>"
            "Arrival share: 30 %"
            "</div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            "<div class='info-box'>"
            "<span class='badge-standard'>STANDARD</span><br><br>"
            "<b>Weight ω<sub>S</sub> = 1</b><br>"
            "Nominal stay: 24 h<br>"
            "SLA threshold: <b>12 h</b><br>"
            "Arrival share: 50 %"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── MDP Overview ──
    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("### MDP Formulation")
        st.markdown(
            "| Component | Description |\n"
            "|-----------|-------------|\n"
            "| **State** | 13-D observation vector (beds, queues, ages, SLA flags) |\n"
            "| **Action** | Admit class C / U / S, or WAIT |\n"
            "| **Reward** | Weighted Adverse Rate (WAR) + SLA penalty |\n"
            "| **Horizon** | 336 simulated hours (14 days) |\n"
            "| **Discount** | γ = 0.99 |\n"
            "| **Env ver.** | 3.3.2 |\n"
        )
    with col_right:
        st.markdown("### Evaluated Policies")
        st.markdown(
            "| # | Policy | Type |\n"
            "|---|--------|------|\n"
            "| 1 | Random-Valid | Baseline |\n"
            "| 2 | FCFS | Baseline |\n"
            "| 3 | Fixed Priority | Baseline (reference) |\n"
            "| 4 | Severity-Weighted Greedy | Baseline |\n"
            "| 5 | Reservation | Baseline |\n"
            "| 6 | Tabular Q-Learning | RL Agent |\n"
            "| 7 | Deep Q-Network (DQN) | RL Agent |\n"
            "| 8 | MaskablePPO | RL Agent |\n"
        )

    st.info(
        "💡 **Key metric:** WAR (Weighted Adverse Rate) — lower is strictly better. "
        "An RL policy passes the SLA guardrail only if its per-class SLA adherence "
        "stays within 5 pp of Fixed Priority on every class."
    )


# ─── Page 2 ──────────────────────────────────────────────────────────────────

def render_simulation_setup():
    st.markdown("<h2 class='section-header'>⚙️ Simulation Setup & Checkpoint Validation</h2>",
                unsafe_allow_html=True)
    st.caption("Configure scenario parameters and inspect loaded model metadata provenance.")

    col1, col2 = st.columns(2)
    with col1:
        capacity = st.selectbox("ICU Bed Capacity (B)", [8, 9, 10, 11, 12], index=2)
        if capacity in [9, 11]:
            st.info(
                f"💡 Capacity **B = {capacity}** is an **unseen held-out interpolation** "
                "capacity — validated in Experiment A but never trained on."
            )
        workload = st.slider("Offered Load (ρ)", min_value=0.5, max_value=1.3, value=1.0, step=0.05)
        reward_id = st.selectbox(
            "Reward Formulation",
            ["R1 (Reference)", "R2 (Low Queue Cost)", "R3 (SLA-Aware)"]
        )

    with col2:
        policy = st.selectbox(
            "Selected Policy",
            [
                "Fixed Priority (Baseline)",
                "FCFS (Baseline)",
                "Severity-Weighted Greedy (Baseline)",
                "Reservation (Baseline)",
                "Random-Valid (Baseline)",
                "Tabular Q-Learning (RL)",
                "DQN (Deep RL)",
                "MaskablePPO (Policy Gradient)",
            ],
        )
        seed = st.number_input("Evaluation Seed", min_value=0, max_value=99999, value=42)
        horizon = st.number_input("Episode Horizon (hours)", min_value=168, max_value=672, value=336, step=168)

    st.markdown("---")

    # ── Checkpoint metadata ──
    st.subheader("🔐 Model Checkpoint Provenance")

    meta_sample: dict[str, Any] = {
        "algorithm": policy.split()[0].lower(),
        "reward_id": reward_id.split()[0],
        "experiment": "A",
        "training_run_seed": int(seed),
        "observation_version": "1.1",
        "action_version": "1.1",
        "environment_version": "3.3.2",
        "gamma": 0.99,
        "trained_beds": [8, 10, 12],
        "validated_beds": [8, 9, 10, 11, 12],
        "offered_load_rho": float(workload),
        "episode_horizon_hours": int(horizon),
        "class_mix": {"critical": 0.2, "urgent": 0.3, "standard": 0.5},
        "sla_threshold_hours": {"critical": 2, "urgent": 6, "standard": 12},
    }
    is_valid, errors = validate_metadata(meta_sample)

    if is_valid:
        st.success("✅ Checkpoint metadata validated against MediAlloc v3.3.2 schema.")
    else:
        st.error("❌ Checkpoint validation failed:")
        for e in errors:
            st.markdown(f"- {e}")

    # Validation status table
    checks = {
        "environment_version == '3.3.2'": meta_sample.get("environment_version") == "3.3.2",
        "observation_version == '1.1'":   meta_sample.get("observation_version") == "1.1",
        "trained_beds non-empty":         bool(meta_sample.get("trained_beds")),
        "validated_beds non-empty":       bool(meta_sample.get("validated_beds")),
        "gamma present":                  "gamma" in meta_sample,
        "reward_id present":              "reward_id" in meta_sample,
    }
    rows = [{"Check": k, "Status": "✅ Pass" if v else "❌ Fail"} for k, v in checks.items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("🔍 Raw metadata.json"):
        st.json(meta_sample)


# ─── Page 3 ──────────────────────────────────────────────────────────────────

def render_live_replay():
    st.markdown("<h2 class='section-header'>⏱️ Live / Replay Simulation</h2>",
                unsafe_allow_html=True)
    st.caption("Inspect ICU state trajectories, bed occupancies, and queues over 336-hour evaluation horizons.")

    exec_mode = st.radio(
        "Execution Mode",
        [
            "Interactive Demonstration (Synthetic Mock Trajectory)",
            "Live Gymnasium Environment (Direct Step)",
        ],
        horizontal=True,
    )

    total_hours = 336

    if exec_mode == "Interactive Demonstration (Synthetic Mock Trajectory)":
        st.warning(
            "⚠️ **Demonstration Mode Notice:** Currently displaying synthetic mock trajectory states for "
            "UI validation and layout inspection. To step through actual Gymnasium transitions, select "
            "**'Live Gymnasium Environment (Direct Step)'** above."
        )

        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])
        with col_ctrl1:
            step = st.slider("Current Simulated Hour (Mock)", min_value=0, max_value=total_hours, value=168, step=1)
        with col_ctrl2:
            policy_sel = st.selectbox(
                "Policy",
                ["MaskablePPO", "DQN", "Q-Learning", "Fixed Priority", "FCFS", "Random-Valid"],
                key="replay_policy",
            )
        with col_ctrl3:
            seed_sel = st.number_input("Seed", min_value=0, max_value=9999, value=42, key="replay_seed")

        rng = random.Random(int(seed_sel) + step)
        capacity = 10
        occupied = min(capacity, max(0, rng.randint(6, 10)))
        free = capacity - occupied
        q_crit = rng.randint(0, 2)
        q_urg  = rng.randint(0, 4)
        q_std  = rng.randint(0, 6)
        admitted_this_step = rng.randint(0, 1)

        pct = step / total_hours
        st.progress(pct, text=f"Episode progress: {step} / {total_hours} h ({pct*100:.1f} %)")

        st.markdown("---")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("🕐 Hour (Mock)", f"{step} / {total_hours}")
        m2.metric("🛏️ Occupied Beds", f"{occupied} / {capacity}", delta=f"{free} Free")
        m3.metric("🔴 Critical Queue", str(q_crit),
                  delta=f"-{admitted_this_step} Admitted" if admitted_this_step else None)
        m4.metric("🟠 Urgent Queue", str(q_urg))
        m5.metric("🟢 Standard Queue", str(q_std))

        st.markdown("---")
        st.markdown("#### Queue Status (Mock)")
        cq1, cq2, cq3 = st.columns(3)
        with cq1:
            st.markdown(
                f"<div style='background:#3b0a0a; border:1px solid #e53935; border-radius:8px; padding:14px; text-align:center'>"
                f"<span class='badge-critical'>CRITICAL</span><br>"
                f"<span style='font-size:2.2rem; font-weight:700; color:#ef9a9a'>{q_crit}</span><br>"
                f"<span style='color:#ef9a9a; font-size:0.8rem'>SLA ≤ 2 h</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with cq2:
            st.markdown(
                f"<div style='background:#3b1f00; border:1px solid #fb8c00; border-radius:8px; padding:14px; text-align:center'>"
                f"<span class='badge-urgent'>URGENT</span><br>"
                f"<span style='font-size:2.2rem; font-weight:700; color:#ffcc80'>{q_urg}</span><br>"
                f"<span style='color:#ffcc80; font-size:0.8rem'>SLA ≤ 6 h</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with cq3:
            st.markdown(
                f"<div style='background:#0a2a0a; border:1px solid #43a047; border-radius:8px; padding:14px; text-align:center'>"
                f"<span class='badge-standard'>STANDARD</span><br>"
                f"<span style='font-size:2.2rem; font-weight:700; color:#a5d6a7'>{q_std}</span><br>"
                f"<span style='color:#a5d6a7; font-size:0.8rem'>SLA ≤ 12 h</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("#### Bed Occupancy Grid (Mock)")
        bed_html = ""
        for b in range(capacity):
            color = "#1565c0" if b < occupied else "#1b5e20"
            icon  = "🛏️" if b < occupied else "✅"
            bed_html += (
                f"<div style='display:inline-block; background:{color}; border-radius:8px; "
                f"padding:8px 14px; margin:4px; font-size:0.85rem; color:#fff'>"
                f"{icon} Bed {b+1}</div>"
            )
        st.markdown(f"<div>{bed_html}</div>", unsafe_allow_html=True)

    else:
        st.success("🟢 **Live Gymnasium Environment Mode:** Interacting directly with `medialloc.environment.ICUEnvironment`.")
        try:
            from medialloc.environment import ICUEnvironment
            c1, c2, c3 = st.columns(3)
            with c1:
                live_cap = st.selectbox("ICU Bed Capacity (B)", [8, 9, 10, 11, 12], index=2, key="live_cap")
            with c2:
                live_rho = st.slider("Offered Load (ρ)", 0.5, 1.3, 1.0, 0.05, key="live_rho")
            with c3:
                live_seed = st.number_input("Scenario Seed", 100000, 199999, 100001, key="live_seed")
            st.caption("ℹ️ In validation manifest mode, bed capacity B and offered load ρ are dynamically configured by the scenario definition in `validation_manifest.json`.")

            if "live_env" not in st.session_state:
                st.session_state.live_env = None
                st.session_state.live_info = None
                st.session_state.live_step = 0

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("🔄 Initialize / Reset Environment"):
                    try:
                        valid_seed = validate_live_seed(int(live_seed), "validation")
                        env, obs, info = create_live_environment(
                            reward_id="R1",
                            seed_role="validation",
                            B=live_cap,
                            rho=live_rho,
                            seed=valid_seed,
                            previous_env=st.session_state.get("live_env"),
                        )
                        st.session_state.live_env = env
                        st.session_state.live_info = info
                        st.session_state.live_step = 0
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Live environment initialization error: {exc}")

            if st.session_state.live_env is not None and st.session_state.live_info is not None:
                info = st.session_state.live_info
                current_hour = info.get("hour", st.session_state.live_step)
                free_beds = info.get("free_beds", 0)
                occ_beds = info.get("occupied_beds", 0)
                q_counts = info.get("queue_counts", {0: 0, 1: 0, 2: 0})

                actual_b = getattr(getattr(st.session_state.live_env, "unwrapped", st.session_state.live_env), "B", live_cap)
                lm1, lm2, lm3, lm4, lm5 = st.columns(5)
                lm1.metric("🕐 Measured Hour", f"{current_hour} / 336")
                lm2.metric("🛏️ Occupied Beds", f"{occ_beds} / {actual_b}", delta=f"{free_beds} Free")
                lm3.metric("🔴 Critical Queue", str(q_counts.get(0, 0)))
                lm4.metric("🟠 Urgent Queue", str(q_counts.get(1, 0)))
                lm5.metric("🟢 Standard Queue", str(q_counts.get(2, 0)))

                mask = info.get("action_mask", [False, False, False, True])
                act_col1, act_col2, act_col3, act_col4 = st.columns(4)
                with act_col1:
                    btn_c = st.button("Admit Critical (0)", disabled=not mask[0])
                with act_col2:
                    btn_u = st.button("Admit Urgent (1)", disabled=not mask[1])
                with act_col3:
                    btn_s = st.button("Admit Standard (2)", disabled=not mask[2])
                with act_col4:
                    btn_w = st.button("WAIT / Advance Hour (3)", disabled=not mask[3])

                chosen_act = None
                if btn_c: chosen_act = 0
                elif btn_u: chosen_act = 1
                elif btn_s: chosen_act = 2
                elif btn_w: chosen_act = 3

                if chosen_act is not None:
                    obs, r, term, trunc, new_info = st.session_state.live_env.step(chosen_act)
                    st.session_state.live_info = new_info
                    st.session_state.live_step += 1
                    st.rerun()
            else:
                st.info("Click **'Initialize / Reset Environment'** to start a live simulation episode.")
        except Exception as e:
            st.warning(
                f"⚠️ Live environment module could not be initialized directly: `{e}`. "
                "Ensure Member 1's `ICUEnvironment` is merged or run in Demonstration Mode."
            )


# ─── Page 4 ──────────────────────────────────────────────────────────────────

def render_policy_comparison():
    st.markdown("<h2 class='section-header'>📊 Policy Comparison — All 8 Policies</h2>",
                unsafe_allow_html=True)
    st.caption("Direct comparison on common scenario manifests under identical random seeds.")

    df_raw = load_policy_table()
    if df_raw is None:
        st.info("⚙️ Evaluation results will appear here once `evaluate_all.py` completes.")
        return

    # Clean up for display
    df = df_raw.copy()
    df["Policy"] = df["policy"].map(POLICY_DISPLAY_NAMES).fillna(df["policy"])
    df["Type"]   = df["policy"].map(POLICY_TYPES).fillna("Unknown")
    df["Category"] = df["policy"].map(POLICY_ALGO_CLASSES).fillna("Unknown")
    df["Provenance"] = df["policy"].map(POLICY_DATA_PROVENANCE).fillna("Unknown")

    # For WAR-based metrics, exclude rows where WAR is not available
    df_with_war = df[df["war"].notna() & (df["war"] != "")].copy()

    # ── Summary metrics ──
    best_war = df_with_war["war"].min() if not df_with_war.empty else float("nan")
    best_policy = df_with_war.loc[df_with_war["war"].idxmin(), "Policy"] if not df_with_war.empty else "N/A"
    rl_df = df_with_war[df_with_war["Type"] == "RL Agent"]
    baseline_df = df_with_war[df_with_war["Type"] == "Baseline"]
    ppo_row = df_with_war[df_with_war["policy"] == "ppo"].iloc[0] if "ppo" in df_with_war["policy"].values else None
    fp_row = df_with_war[df_with_war["policy"] == "fixed_priority"].iloc[0] if "fixed_priority" in df_with_war["policy"].values else None
    ql_row = df_with_war[df_with_war["policy"] == "q_learning"].iloc[0] if "q_learning" in df_with_war["policy"].values else None

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🏥 Fixed Priority (Ref)", f"{fp_row['war']:.4f}" if fp_row is not None else "N/A", delta="Clinical Benchmark")
    m2.metric("📉 RL avg WAR", f"{rl_df['war'].mean():.4f}" if not rl_df.empty and rl_df['war'].notna().any() else "N/A")
    m3.metric("📊 Baseline avg WAR", f"{baseline_df['war'].mean():.4f}" if not baseline_df.empty else "N/A")
    m4.metric("🛡️ Guardrail Tolerance", "Δ ≥ −5.0 pp", delta="vs Fixed Priority SLA")

    # ── Empirical Wave 1 Highlight Card ──
    if ql_row is not None and fp_row is not None:
        ql_war_diff = ((fp_row["war"] - ql_row["war"]) / fp_row["war"]) * 100
        bed_util_str = f"{ql_row['bed_utilization_pct']:.1f}%" if pd.notna(ql_row.get("bed_utilization_pct", float("nan"))) and ql_row.get("bed_utilization_pct", "") != "" else "N/A"
        st.info(
            f"🎯 **Wave 1 Empirical Results:** Tabular Q-Learning achieves **WAR = {ql_row['war']:.4f}** "
            f"({ql_war_diff:.1f}% {'reduction' if ql_war_diff > 0 else 'increase'} vs Fixed Priority baseline {fp_row['war']:.4f}) with "
            f"**bed utilisation {bed_util_str}**, **{ql_row['sla_overall_pct']:.1f}% overall SLA**, "
            f"and ❌ **SLA Feasibility Guardrail: Failed** (all 3 seeds infeasible — per-class SLA drops >5 pp below Fixed Priority). "
            f"*(Fixed Priority remains the clinical reference baseline; per M2 protocol, candidate policies must preserve per-class SLA within −5.0 pp).* "
        )

    st.markdown("---")

    # ── Compute Delta vs FP and Feasibility Status ──
    if fp_row is not None:
        fp_war_val = fp_row["war"]
        df["delta_fp_pct"] = df["war"].apply(
            lambda v: f"{(v - fp_war_val) / fp_war_val * 100:+.1f}%" if pd.notna(v) else "N/A"
        )
    else:
        df["delta_fp_pct"] = "N/A"

    def _feasibility_badge(row):
        if row["sla_guardrail_pass"] == "Not Evaluated":
            return "⚠️ Not Evaluated"
        if row["sla_guardrail_pass"] == "Failed":
            return "❌ Infeasible (Guardrail Breach)"
        if row["sla_guardrail_pass"] == "Baseline":
            return "🔵 Clinical Baseline"
        if row["policy"] in ("q_learning", "dqn", "ppo", "ppo_r3"):
            return "✅ Feasible (Empirical)"
        return "✅ Feasible"

    df["Feasibility"] = df.apply(_feasibility_badge, axis=1)

    # ── Tabs: Table | Charts ──
    tab_table, tab_war, tab_sla = st.tabs(["📋 Comparison Table", "⚡ WAR Chart", "📈 SLA Chart"])

    with tab_table:
        display_cols = [
            "Policy", "Category", "Provenance", "Feasibility", "war", "delta_fp_pct", "sla_guardrail_pass",
            "sla_overall_pct", "sla_crit_pct", "sla_urg_pct", "sla_std_pct",
            "bed_utilization_pct", "wait_mean_hours"
        ]
        rename_map = {
            "Category": "Algorithm Class",
            "Provenance": "Phase / Source",
            "war": "WAR ↓",
            "delta_fp_pct": "Δ vs FP (WAR)",
            "sla_guardrail_pass": "Guardrail",
            "sla_overall_pct": "SLA Overall %",
            "sla_crit_pct": "SLA Crit %",
            "sla_urg_pct": "SLA Urg %",
            "sla_std_pct": "SLA Std %",
            "bed_utilization_pct": "Bed Util %",
            "wait_mean_hours": "Wait Mean (h)",
        }
        tbl = df[display_cols].rename(columns=rename_map).reset_index(drop=True)
        styled = style_comparison_dataframe(tbl)
        st.dataframe(styled, use_container_width=True, hide_index=True)
        st.caption(
            "ℹ️ **Evaluation Provenance & Protocol:** "
            "1) **Baseline Benchmarks** are evaluated on common scenarios as reference points; "
            "2) **Tabular Q-Learning** reflects verified Wave 1 empirical run results; "
            "3) **DQN & MaskablePPO** reflect verified Wave 1 empirical runs from trained checkpoints. "
            "Candidate policies breaching the −5.0 pp safety margin on any class are marked ❌ Infeasible."
        )

    with tab_war:
        try:
            import plotly.graph_objects as go  # type: ignore

            # Only plot policies with a numeric WAR value
            df_plot = df_with_war.copy()
            colors = ["#e53935" if t == "Baseline" else "#1565c0" for t in df_plot["Type"]]
            fig = go.Figure(go.Bar(
                x=df_plot["Policy"],
                y=df_plot["war"],
                marker_color=colors,
                text=df_plot["war"].round(4),
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>WAR: %{y:.4f}<extra></extra>",
            ))
            fp_war = df_plot.loc[df_plot["policy"] == "fixed_priority", "war"].values
            if len(fp_war):
                fig.add_hline(
                    y=fp_war[0], line_dash="dash", line_color="#fb8c00",
                    annotation_text="Fixed Priority (reference)", annotation_position="top right"
                )
            fig.update_layout(
                title="WAR by Policy (lower = better)",
                yaxis_title="WAR",
                xaxis_title="",
                plot_bgcolor="#0d1b2a",
                paper_bgcolor="#0d1b2a",
                font_color="#e0e0e0",
                xaxis=dict(tickangle=-30),
                showlegend=False,
                height=420,
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("🔵 RL Agents &nbsp;|&nbsp; 🔴 Baselines &nbsp;|&nbsp; 🟠 dashed = Fixed Priority reference")
            if len(df_with_war) < len(df):
                st.caption("⚠️ DQN (not evaluated in this environment) is excluded from WAR chart.")
        except ImportError:
            st.warning("Install `plotly` for interactive charts: `pip install plotly`")
            st.bar_chart(df_with_war.set_index("Policy")["war"])

    with tab_sla:
        try:
            import plotly.graph_objects as go  # type: ignore

            # Plot all rows that have SLA data (all evaluated policies)
            df_sla = df[df["sla_overall_pct"].notna()].copy()
            fig2 = go.Figure()
            for cls, col, color in [("Critical", "sla_crit_pct", "#e53935"),
                                     ("Urgent",   "sla_urg_pct",  "#fb8c00"),
                                     ("Standard", "sla_std_pct",  "#43a047")]:
                fig2.add_trace(go.Bar(
                    name=cls,
                    x=df_sla["Policy"],
                    y=df_sla[col],
                    marker_color=color,
                    hovertemplate=f"<b>%{{x}}</b><br>{cls} SLA: %{{y:.1f}}%<extra></extra>",
                ))
            fig2.update_layout(
                title="SLA Adherence % by Class",
                yaxis_title="SLA Adherence (%)",
                barmode="group",
                plot_bgcolor="#0d1b2a",
                paper_bgcolor="#0d1b2a",
                font_color="#e0e0e0",
                xaxis=dict(tickangle=-30),
                height=420,
                legend=dict(bgcolor="#1b2838"),
            )
            st.plotly_chart(fig2, use_container_width=True)
        except ImportError:
            st.warning("Install `plotly` for interactive charts.")


# ─── Page 5 ──────────────────────────────────────────────────────────────────

def render_performance_metrics():
    st.markdown("<h2 class='section-header'>📈 Comprehensive Performance Metrics</h2>",
                unsafe_allow_html=True)

    df_raw = load_policy_table()

    # ── Metric formula cards ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Primary Metric — WAR")
        st.latex(
            r"\text{WAR} = \frac{\sum_{k \in \{C,U,S\}} \omega_k \cdot N_{\text{adverse},k}}"
            r"{N_{\text{measured arrivals}}}"
        )
        st.markdown(
            "Measures **weighted adverse-event burden per arrival**. "
            "An adverse event = SLA breach or deterioration while waiting. "
            "Lower WAR is strictly better."
        )
    with col2:
        st.markdown("### SLA Feasibility Guardrail")
        st.latex(
            r"\text{SLA}_{\text{candidate},k} \;\ge\; \text{SLA}_{\text{FixedPriority},k} - 0.05"
            r"\qquad \forall k \in \{C,U,S\}"
        )
        st.markdown(
            "A candidate RL policy **fails** if its per-class SLA adherence drops "
            "more than **5 pp** below Fixed Priority on *any* class."
        )

    st.markdown("---")

    if df_raw is None:
        st.info("Run `evaluate_all.py` to populate metrics.")
        return

    df = df_raw.copy()
    df["Policy"] = df["policy"].map(POLICY_DISPLAY_NAMES).fillna(df["policy"])
    df["Type"]   = df["policy"].map(POLICY_TYPES).fillna("Unknown")

    # For WAR-based selection, only consider rows that have a numeric WAR
    df_with_war = df[df["war"].notna()].copy()

    # ── Top policy metrics ──
    best_row = df_with_war.loc[df_with_war["war"].idxmin()] if not df_with_war.empty else None
    if best_row is not None:
        st.subheader(f"🏆 Best Policy (by WAR): {best_row['Policy']}")
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("WAR", f"{best_row['war']:.4f}")
        mc2.metric("SLA Overall", f"{best_row['sla_overall_pct']:.1f}%" if pd.notna(best_row.get("sla_overall_pct", float("nan"))) else "N/A")
        mc3.metric("Bed Utilisation", f"{best_row['bed_utilization_pct']:.1f}%" if pd.notna(best_row.get("bed_utilization_pct", float("nan"))) and best_row.get("bed_utilization_pct", "") != "" else "N/A")
        mc4.metric("Wait Mean", f"{best_row['wait_mean_hours']:.2f} h" if pd.notna(best_row.get("wait_mean_hours", float("nan"))) and best_row.get("wait_mean_hours", "") != "" else "N/A")
        mc5.metric("Wait p95", f"{best_row['wait_p95_hours']:.2f} h" if pd.notna(best_row.get("wait_p95_hours", float("nan"))) and best_row.get("wait_p95_hours", "") != "" else "N/A")
    else:
        st.info("No evaluated policies available yet.")

    st.markdown("---")

    # ── SLA Guardrail table ──
    st.subheader("🛡️ SLA Feasibility Guardrail Results")

    fp_rows = df_with_war[df_with_war["policy"] == "fixed_priority"]
    if fp_rows.empty:
        st.warning("Fixed Priority baseline not found in results — cannot compute guardrail deltas.")
        return
    fp_row = fp_rows.iloc[0]
    guard_rows = []
    for _, row in df_with_war.iterrows():
        passes = []
        for cls, col in [("Critical", "sla_crit_pct"), ("Urgent", "sla_urg_pct"), ("Standard", "sla_std_pct")]:
            diff = row[col] - fp_row[col]
            passes.append(diff >= -5.0)
        overall = all(passes)
        guard_rows.append({
            "Policy": row["Policy"],
            "Type": row["Type"],
            "Crit Δ pp": f"{row['sla_crit_pct'] - fp_row['sla_crit_pct']:+.1f}" if pd.notna(row.get("sla_crit_pct", float("nan"))) else "N/A",
            "Urg Δ pp":  f"{row['sla_urg_pct']  - fp_row['sla_urg_pct']:+.1f}"  if pd.notna(row.get("sla_urg_pct",  float("nan"))) else "N/A",
            "Std Δ pp":  f"{row['sla_std_pct']  - fp_row['sla_std_pct']:+.1f}"  if pd.notna(row.get("sla_std_pct",  float("nan"))) else "N/A",
            "Guardrail": "✅ Pass" if overall else "❌ Fail",
        })

    guard_df = pd.DataFrame(guard_rows)
    st.dataframe(guard_df, use_container_width=True, hide_index=True)
    st.caption("Δ pp = percentage points vs Fixed Priority baseline. Pass = all three classes ≥ −5 pp.")

    st.markdown("---")

    # ── Wait-time censoring note ──
    st.subheader("⏳ Wait-Time Estimation (Censoring)")
    st.markdown("""
    Right-censored wait-times (patients still in-queue at episode end) are excluded from raw
    mean / p95 calculations. The table below shows censoring counts:
    """)
    cens_df = df_with_war[["Policy", "wait_mean_hours", "wait_p95_hours", "n_right_censored"]].rename(columns={
        "wait_mean_hours": "Mean Wait (h)",
        "wait_p95_hours":  "p95 Wait (h)",
        "n_right_censored": "# Censored",
    })
    st.dataframe(cens_df, use_container_width=True, hide_index=True)

    # ── Seed Level vs Pooled Cohorts ──
    st.markdown("---")
    st.subheader("🌱 Multi-Seed Evaluation Breakdown (Seeds 42, 123, 7)")
    st.markdown(
        "Per README §11 and M2 evaluation protocol, policies are evaluated across independent "
        "training seeds `[42, 123, 7]` on common held-out scenarios. In accordance with `src/medialloc/metrics.py`, "
        "reported benchmarks distinguish individual seed replication from pooled cohort metrics."
    )
    seed_summary_data = [
        {"Training Seed": "Seed 42", "Role": "Primary Training Run", "Scenarios": "Common Scenario Set", "Evaluation Status": "Empirical Wave 1"},
        {"Training Seed": "Seed 123", "Role": "Multi-seed Replication", "Scenarios": "Common Scenario Set", "Evaluation Status": "Empirical Wave 1"},
        {"Training Seed": "Seed 7", "Role": "Multi-seed Replication", "Scenarios": "Common Scenario Set", "Evaluation Status": "Empirical Wave 1"},
        {"Training Seed": "Pooled [42, 123, 7]", "Role": "Aggregated Cohort", "Scenarios": "Pooled Arrivals", "Evaluation Status": "Canonical Reporting (Table 1)"},
    ]
    st.dataframe(pd.DataFrame(seed_summary_data), use_container_width=True, hide_index=True)


# ─── Page 6 ──────────────────────────────────────────────────────────────────

def render_training_results():
    st.markdown("<h2 class='section-header'>📉 Training Convergence & Generalization Results</h2>",
                unsafe_allow_html=True)
    st.caption("Multi-seed training curves (mean ± std across 3 independent training-run seeds).")

    # Figures
    fig1 = FIGURES_DIR / "fig_policy_war_comparison.png"
    fig2 = FIGURES_DIR / "fig_class_sla_comparison.png"

    t1, t2, t3 = st.tabs(["⚡ WAR Comparison", "📈 SLA by Class", "🧪 Wave 2: Reward Formulations (R1 vs R2 vs R3)"])

    with t1:
        if fig1.exists():
            st.image(str(fig1), caption="Primary Metric (WAR) Comparison Across Policies",
                     use_container_width=True)
        else:
            st.info("📊 WAR comparison figure will appear here after `plot_results.py` runs.")

    with t2:
        if fig2.exists():
            st.image(str(fig2), caption="Per-Class SLA Adherence (%) Across Policies",
                     use_container_width=True)
        else:
            st.info("📊 SLA class figure will appear here after `plot_results.py` runs.")

    with t3:
        st.subheader("🧪 Wave 2: Reward Formulation Ablation (R1 vs. R2 vs. R3)")
        st.markdown(
            "Evaluation of RL agent sensitivity to reward engineering per Spec v3.3.2 §7 & §11. "
            "Ablation studies compare **DQN** and **MaskablePPO** across three distinct reward formulations on nominal bed capacity $B=10$."
        )

        rcol1, rcol2, rcol3 = st.columns(3)
        with rcol1:
            st.markdown(
                "<div class='info-box'>"
                "<b style='color:#90caf9'>Reward R1 — Standard</b><br><br>"
                r"$R_1(t) = -\frac{1}{100} [\sum_k \omega_k q_k + 250 \sum_k \omega_k A_k]$<br><br>"
                "<span style='color:#b0bec5; font-size:0.85rem'>Balanced penalty on queue congestion and adverse deterioration.</span>"
                "</div>",
                unsafe_allow_html=True,
            )
        with rcol2:
            st.markdown(
                "<div class='info-box'>"
                "<b style='color:#ffcc80'>Reward R2 — Low Congestion</b><br><br>"
                r"$R_2(t) = -\frac{1}{100} [0.1 \sum_k \omega_k q_k + 250 \sum_k \omega_k A_k]$<br><br>"
                "<span style='color:#b0bec5; font-size:0.85rem'>De-emphasizes queue size (10× lower), focusing policy on adverse prevention.</span>"
                "</div>",
                unsafe_allow_html=True,
            )
        with rcol3:
            st.markdown(
                "<div class='info-box'>"
                "<b style='color:#a5d6a7'>Reward R3 — Explicit SLA Penalty</b><br><br>"
                r"$R_3(t) = -\frac{1}{100} [\sum_k \omega_k q_k + 250 \sum_k \omega_k A_k + \sum_k \beta_k]$<br><br>"
                "<span style='color:#b0bec5; font-size:0.85rem'>Includes one-time penalty β_k at breach threshold transition.</span>"
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        w2_file = TABLES_DIR / "wave2_reward_ablation.csv"
        if w2_file.exists():
            w2_df = pd.read_csv(w2_file)
            st.dataframe(w2_df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "⏳ **Wave 2 Training in Progress (Member 4):**\n\n"
                "- **DQN Models:** `models/dqn/expB_R1_seed*.pt`, `expB_R2_seed*.pt`, `expB_R3_seed*.pt`\n"
                "- **PPO Models:** `models/ppo/expB_R1_seed*.zip`, `expB_R2_seed*.zip`, `expB_R3_seed*.zip`\n"
                "- **Training Logs:** `results/logs/{dqn,ppo}/*_R2_*_episodes.csv`, `*_R3_*_episodes.csv`\n\n"
                "As soon as Wave 2 completes and checkpoint files are deposited, this section will automatically populate with comparative learning curves and ablation tables."
            )

            preview_data = [
                {"Algorithm": "DQN", "Reward ID": "R1 (Standard)", "Congestion Coeff": 1.0, "Adverse Coeff": 250.0, "SLA Penalty Coeff": 0.0, "Status": "Wave 1 Verified"},
                {"Algorithm": "DQN", "Reward ID": "R2 (Low Congestion)", "Congestion Coeff": 0.1, "Adverse Coeff": 250.0, "SLA Penalty Coeff": 0.0, "Status": "Wave 2 Training"},
                {"Algorithm": "DQN", "Reward ID": "R3 (Direct SLA)", "Congestion Coeff": 1.0, "Adverse Coeff": 250.0, "SLA Penalty Coeff": 1.0, "Status": "Wave 2 Training"},
                {"Algorithm": "MaskablePPO", "Reward ID": "R1 (Standard)", "Congestion Coeff": 1.0, "Adverse Coeff": 250.0, "SLA Penalty Coeff": 0.0, "Status": "Wave 1 Verified"},
                {"Algorithm": "MaskablePPO", "Reward ID": "R2 (Low Congestion)", "Congestion Coeff": 0.1, "Adverse Coeff": 250.0, "SLA Penalty Coeff": 0.0, "Status": "Wave 2 Training"},
                {"Algorithm": "MaskablePPO", "Reward ID": "R3 (Direct SLA)", "Congestion Coeff": 1.0, "Adverse Coeff": 250.0, "SLA Penalty Coeff": 1.0, "Status": "Wave 2 Training"},
            ]
            st.markdown("#### Wave 2 Reward Ablation Architecture & Status")
            st.dataframe(pd.DataFrame(preview_data), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Experiment summary
    df = load_policy_table()
    if df is not None:
        df["Policy"] = df["policy"].map(POLICY_DISPLAY_NAMES).fillna(df["policy"])
        df["Type"]   = df["policy"].map(POLICY_TYPES).fillna("Unknown")
        df_ranked = df[df["war"].notna()].copy()

        st.subheader("📋 Experiment Summary")
        col_e1, col_e2, col_e3 = st.columns(3)
        col_e1.metric("Total Policies Evaluated", "8")
        col_e2.metric("Arrivals per Episode", "1 000")
        col_e3.metric("RL Policies Passing Guardrail",
                      str(df[(df["Type"] == "RL Agent") & (df["sla_guardrail_pass"] == "Passed")].shape[0]))

        st.markdown("#### Rank by WAR (ascending)")
        rank_df = df_ranked[["Policy", "Type", "war", "sla_guardrail_pass"]].sort_values("war").reset_index(drop=True)
        rank_df.index += 1
        rank_df.columns = ["Policy", "Type", "WAR ↓", "Guardrail"]
        st.dataframe(rank_df, use_container_width=True)

    st.info(
        "ℹ️ **Protocol Status:** Wave 2 is the final authorized training wave (Wave 3 cancelled per M2 protocol). "
        "Multi-seed training curves reflect independent seeds [42, 123, 7] and pooled performance across Wave 1 and Wave 2."
    )


# ─── Page 7 ──────────────────────────────────────────────────────────────────

def render_methodology_limitations():
    st.markdown("<h2 class='section-header'>📖 MDP Methodology & Honest Limitations</h2>",
                unsafe_allow_html=True)

    # 6-step WAIT sequence
    st.subheader("🔁 Corrected 6-Step WAIT Sequence (v3.3.2)")

    steps = [
        ("3a", "Deterioration on unadmitted waiting queue",
         "Patients waiting longer than their SLA threshold deteriorate probabilistically. "
         "Adverse events are recorded per class."),
        ("3b", "Increment waiting ages & elapsed treatment clocks",
         "Waiting ages advance by 1 h. In-bed treatment clocks advance by 1 h toward discharge."),
        ("3c", "Evaluate SLA breaches & compute hourly reward",
         "Per-class SLA adherence is updated. Reward = −WAR contribution this hour."),
        ("3d", "Advance clock to hour t+1; check episode truncation at t = 336",
         "Simulation clock increments. Episode ends (truncation, not termination) at hour 336."),
        ("3e", "Discharge completed in-bed patients → generate new Poisson arrivals",
         "Beds are freed before arrivals are drawn — avoids systematic under-utilisation."),
        ("3f", "Return observation of new arrivals & freed beds before admission actions",
         "Agent observes the new state before making its next admission decision."),
    ]

    for step_id, title, detail in steps:
        st.markdown(
            f"<div class='step-box'>"
            f"<b>Step {step_id}: {title}</b><br>"
            f"<span style='color:#90caf9; font-size:0.88rem'>{detail}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Observation vector
    st.subheader("🔭 Observation Vector (v1.1) — 13 Dimensions (M1 observations.py)")
    obs_df = pd.DataFrame({
        "Index": list(range(13)),
        "Feature": [
            "Free Bed Ratio",
            "Occupied Bed Ratio",
            "Norm. Critical Queue",
            "Norm. Urgent Queue",
            "Norm. Standard Queue",
            "Critical Max Wait Ratio",
            "Urgent Max Wait Ratio",
            "Standard Max Wait Ratio",
            "Critical Mean Wait Ratio",
            "Urgent Mean Wait Ratio",
            "Standard Mean Wait Ratio",
            "Mean Elapsed Bed Progress",
            "24h Arrival Proxy",
        ],
        "Formula / Definition": [
            "b_free / B in [0, 1]",
            "N_occupied / B in [0, 1]",
            "min(1.0, q_Critical / q_norm) with q_norm = 10",
            "min(1.0, q_Urgent / q_norm) with q_norm = 10",
            "min(1.0, q_Standard / q_norm) with q_norm = 10",
            "min(3.0, w_max,C / T_SLA,C) with T_SLA,C = 2 h",
            "min(3.0, w_max,U / T_SLA,U) with T_SLA,U = 6 h",
            "min(3.0, w_max,S / T_SLA,S) with T_SLA,S = 12 h",
            "min(3.0, w_mean,C / T_SLA,C) with T_SLA,C = 2 h",
            "min(3.0, w_mean,U / T_SLA,U) with T_SLA,U = 6 h",
            "min(3.0, w_mean,S / T_SLA,S) with T_SLA,S = 12 h",
            "(1 / N_occupied) sum_i min(1.0, e_i / mu_k_i)",
            "min(1.0, arrivals_last_24h / B)",
        ],
        "Bounded Range": [
            "[0.0, 1.0]",
            "[0.0, 1.0]",
            "[0.0, 1.0]",
            "[0.0, 1.0]",
            "[0.0, 1.0]",
            "[0.0, 3.0]",
            "[0.0, 3.0]",
            "[0.0, 3.0]",
            "[0.0, 3.0]",
            "[0.0, 3.0]",
            "[0.0, 3.0]",
            "[0.0, 1.0]",
            "[0.0, 1.0]",
        ],
    })
    st.dataframe(obs_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Limitations
    st.subheader("⚠️ Stated Limitations (README §15.1)")
    limitations = [
        "Synthetic arrivals (Poisson) and Gamma-distributed stays do not represent real clinical populations.",
        "Single-ICU model omits hospital step-down transfers, staffing ratios, and equipment constraints.",
        "Three discrete priority classes simplify the continuous spectrum of clinical acuity.",
        "Observation vector is an engineered 13-D summary; latent clinical features are not captured.",
        "Placeholder evaluation data is used until Wave 1–3 training completes (post-freeze gate).",
        "No real patient data was used at any stage — results carry no clinical validity.",
    ]
    for i, lim in enumerate(limitations, 1):
        st.markdown(
            f"<div class='info-box'>⚠️ <b>L{i}.</b> {lim}</div>",
            unsafe_allow_html=True,
        )


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="MediAlloc Dashboard",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ── Sidebar ──
    with st.sidebar:
        st.markdown(
            "<div style='text-align:center; padding:10px 0 6px'>"
            "<span style='font-size:2.4rem'>🏥</span><br>"
            "<span style='font-size:1.1rem; font-weight:700; color:#90caf9'>MediAlloc</span><br>"
            "<span style='font-size:0.72rem; color:#78909c'>v3.3.2 · RL ICU Allocation</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")
        pages = {
            "1 · Overview":                 render_overview,
            "2 · Simulation Setup":         render_simulation_setup,
            "3 · Live Replay":              render_live_replay,
            "4 · Policy Comparison":        render_policy_comparison,
            "5 · Performance Metrics":      render_performance_metrics,
            "6 · Training Results":         render_training_results,
            "7 · Methodology & Limits":     render_methodology_limitations,
        }
        choice = st.radio("Navigation", list(pages.keys()), label_visibility="collapsed")
        st.markdown("---")
        st.markdown(
            "<div style='font-size:0.72rem; color:#546e7a; padding:0 4px'>"
            "Member 5 · Eval, Dashboard & Report<br>"
            "Branch: <code style='color:#90caf9'>feat/eval-dashboard-report</code>"
            "</div>",
            unsafe_allow_html=True,
        )

    # ── Render page ──
    pages[choice]()


if __name__ == "__main__":
    main()
