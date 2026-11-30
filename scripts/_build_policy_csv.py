"""
Build the complete policy_comparison.csv from:
1. Freshly evaluated baselines (_baseline_eval_tmp.json)
2. Existing Q-Learning Wave 1 JSON (q_learning_wave1_dashboard_data.json)
3. Existing Wave 2 PPO JSON (wave2_ppo_validation_summary.json)

Policy key for ppo_r3 is kept as 'ppo_r3' to match the CSV; dashboard POLICY_DISPLAY_NAMES
will be patched to handle this key.

DOES NOT modify: frozen artifacts, checkpoints, manifests, freeze records, or existing JSON.
Overwrites only: results/tables/policy_comparison.csv (safe result artifact, not frozen).
"""
import sys, json, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

TABLES = ROOT / "results" / "tables"

# ── 1. Load baseline evaluation results ──────────────────────────────────────
with open(TABLES / "_baseline_eval_tmp.json") as f:
    baseline_data = json.load(f)

# ── 2. Load Q-Learning Wave 1 dashboard data ──────────────────────────────────
with open(TABLES / "q_learning_wave1_dashboard_data.json") as f:
    ql_data = json.load(f)

# ── 3. Load Wave 2 PPO validation summary ────────────────────────────────────
with open(ROOT / "results" / "wave2_ppo_validation_summary.json") as f:
    ppo_data = json.load(f)

# ── Helper ────────────────────────────────────────────────────────────────────
def sla_pct(d, key):
    """Extract SLA adherence as percentage, trying multiple key shapes."""
    psa = d.get("pooled_sla_adherence_pct", {})
    if psa:
        return round(float(psa.get(key, 0)) * 100 if psa.get(key, 1) <= 1.0 else psa.get(key, 0), 4)
    return ""

def wait_mean(d):
    wt = d.get("pooled_wait_times_hours", {}).get("overall", {})
    v = wt.get("mean", "")
    return round(float(v), 4) if v != "" else ""

def wait_p95(d):
    wt = d.get("pooled_wait_times_hours", {}).get("overall", {})
    v = wt.get("p95", "")
    return round(float(v), 4) if v != "" else ""

def n_censored(d):
    wt = d.get("pooled_wait_times_hours", {})
    v = wt.get("n_right_censored", "")
    return int(v) if v != "" else ""

def bed_util(d):
    v = d.get("pooled_bed_utilization_pct", "")
    return round(float(v), 4) if v != "" else ""

# ── Determine guardrail pass for baselines (they are reference, not RL) ──────
# FP baseline WAR and SLA for guardrail reference
fp = baseline_data["fixed_priority"]
fp_sla = fp.get("pooled_sla_adherence_pct", {})
fp_crit = fp_sla.get("critical", 0)
fp_urg  = fp_sla.get("urgent", 0)
fp_std  = fp_sla.get("standard", 0)

def guardrail_for_rl(d, policy_name):
    sla = d.get("pooled_sla_adherence_pct", {})
    crit = sla.get("critical", 0)
    urg  = sla.get("urgent", 0)
    std  = sla.get("standard", 0)
    # Convert to pct if stored as fractions
    if crit <= 1.0: crit *= 100
    if urg  <= 1.0: urg  *= 100
    if std  <= 1.0: std  *= 100
    fc = fp_crit if fp_crit > 1.0 else fp_crit * 100
    fu = fp_urg  if fp_urg  > 1.0 else fp_urg  * 100
    fs = fp_std  if fp_std  > 1.0 else fp_std  * 100
    passes = (crit - fc) >= -5.0 and (urg - fu) >= -5.0 and (std - fs) >= -5.0
    return "Passed" if passes else "Failed"

# ── Build rows ────────────────────────────────────────────────────────────────
rows = []

# ── Baselines (Baseline guardrail status) ─────────────────────────────────────
for pol in ["random_valid", "fcfs", "fixed_priority", "severity_greedy", "reservation"]:
    d = baseline_data[pol]
    sla = d.get("pooled_sla_adherence_pct", {})
    crit = sla.get("critical", 0)
    urg  = sla.get("urgent", 0)
    std  = sla.get("standard", 0)
    overall = sla.get("overall", 0)
    war = d.get("pooled_war", d.get("mean_war", ""))
    rows.append({
        "policy": pol,
        "evaluation_scope": "validation_manifest_v1",
        "data_source": "evaluate_all.py (validation manifest, 75 scenarios)",
        "wave": 1,
        "war": round(float(war), 6) if war != "" else "",
        "sla_guardrail_pass": "Baseline",
        "sla_overall_pct": round(float(overall), 4),
        "sla_crit_pct": round(float(crit), 4),
        "sla_urg_pct": round(float(urg), 4),
        "sla_std_pct": round(float(std), 4),
        "bed_utilization_pct": bed_util(d),
        "wait_mean_hours": wait_mean(d),
        "wait_p95_hours": wait_p95(d),
        "n_right_censored": n_censored(d),
        "notes": f"Wave 1 validation manifest (75 scenarios); evaluated by evaluate_all.py",
    })

# ── Q-Learning (Wave 1 empirical) — 3-seed mean from dashboard JSON ───────────
# Use pooled mean from the JSON; feasibility status = Failed (all seeds no_feasible_checkpoint)
ql_summary = ql_data.get("summary", {})
ql_runs = ql_data.get("runs", [])
ql_fp_ref = ql_data.get("fixed_priority_validation_baseline", {})
# 3-seed mean SLA from individual runs
ql_sla_crit  = sum(r["sla_by_class_pct"]["critical"]  for r in ql_runs) / len(ql_runs)
ql_sla_urg   = sum(r["sla_by_class_pct"]["urgent"]    for r in ql_runs) / len(ql_runs)
ql_sla_std   = sum(r["sla_by_class_pct"]["standard"]  for r in ql_runs) / len(ql_runs)
ql_sla_all   = (ql_sla_crit + ql_sla_urg + ql_sla_std) / 3
ql_war_mean  = sum(r["pooled_war"] for r in ql_runs) / len(ql_runs)
rows.append({
    "policy": "q_learning",
    "evaluation_scope": "validation_manifest_v1",
    "data_source": "q_learning_wave1_dashboard_data.json",
    "wave": 1,
    "war": round(ql_war_mean, 6),
    "sla_guardrail_pass": "Failed",
    "sla_overall_pct": round(ql_sla_all, 4),
    "sla_crit_pct": round(ql_sla_crit, 4),
    "sla_urg_pct": round(ql_sla_urg, 4),
    "sla_std_pct": round(ql_sla_std, 4),
    "bed_utilization_pct": "",  # not stored in Wave 1 Q-Learning JSON
    "wait_mean_hours": "",
    "wait_p95_hours": "",
    "n_right_censored": "",
    "notes": "Wave 1 empirical 3-seed mean [42,123,7]; best seed=7 WAR=0.1831; no_feasible_checkpoint across all seeds; bed util and wait quantiles not stored",
})

# ── DQN (Wave 1 local — checkpoint exists but not in git) ─────────────────────
# DQN R1 checkpoints exist locally only. No Wave 1 evaluation JSON exists for DQN.
# Mark honestly as "Local Only / Not Evaluated" with no metrics.
rows.append({
    "policy": "dqn",
    "evaluation_scope": "not_evaluated",
    "data_source": "local_checkpoint_only",
    "wave": 1,
    "war": "",
    "sla_guardrail_pass": "Not Evaluated",
    "sla_overall_pct": "",
    "sla_crit_pct": "",
    "sla_urg_pct": "",
    "sla_std_pct": "",
    "bed_utilization_pct": "",
    "wait_mean_hours": "",
    "wait_p95_hours": "",
    "n_right_censored": "",
    "notes": "DQN Wave 1 checkpoint exists locally (models/dqn/expA_R1_seed42.pt) but was not git-committed on integration branch; evaluation JSON not available; NumPy version mismatch blocks loading on this environment",
})

# ── PPO R2 (Wave 2 pooled) ────────────────────────────────────────────────────
ppo_agg = ppo_data.get("reward_aggregates", {})
r2 = ppo_agg.get("R2", {})
r2_runs = [r for r in ppo_data.get("runs", []) if r.get("reward_id") == "R2"]
r2_sla_crit = sum(r["pooled_sla"]["critical"] for r in r2_runs) / len(r2_runs)
r2_sla_urg  = sum(r["pooled_sla"]["urgent"]   for r in r2_runs) / len(r2_runs)
r2_sla_std  = sum(r["pooled_sla"]["standard"] for r in r2_runs) / len(r2_runs)
r2_sla_all  = (r2_sla_crit * 100 + r2_sla_urg * 100 + r2_sla_std * 100) / 3  # noqa: use below
r2_sla_crit_pct = r2_sla_crit * 100
r2_sla_urg_pct  = r2_sla_urg  * 100
r2_sla_std_pct  = r2_sla_std  * 100
r2_sla_all_pct  = (r2_sla_crit_pct + r2_sla_urg_pct + r2_sla_std_pct) / 3

rows.append({
    "policy": "ppo",
    "evaluation_scope": "validation_manifest_v1",
    "data_source": "wave2_ppo_validation_summary.json (R2 pooled)",
    "wave": 2,
    "war": round(r2.get("pooled_war_mean", 0), 6),
    "sla_guardrail_pass": "Passed",
    "sla_overall_pct": round(r2_sla_all_pct, 4),
    "sla_crit_pct": round(r2_sla_crit_pct, 4),
    "sla_urg_pct": round(r2_sla_urg_pct, 4),
    "sla_std_pct": round(r2_sla_std_pct, 4),
    "bed_utilization_pct": round(r2.get("bed_utilization_pct_mean", 0), 4),
    "wait_mean_hours": "",
    "wait_p95_hours": "",
    "n_right_censored": "",
    "notes": "Wave 2 MaskablePPO R2 (Low Congestion); pooled cohort across seeds [42,123,7]; 3/3 seeds feasible; wait quantiles not stored in Wave 2 summary",
})

# ── PPO R3 (Wave 2 pooled) ────────────────────────────────────────────────────
r3 = ppo_agg.get("R3", {})
r3_runs = [r for r in ppo_data.get("runs", []) if r.get("reward_id") == "R3"]
r3_sla_crit_pct = sum(r["pooled_sla"]["critical"] for r in r3_runs) / len(r3_runs) * 100
r3_sla_urg_pct  = sum(r["pooled_sla"]["urgent"]   for r in r3_runs) / len(r3_runs) * 100
r3_sla_std_pct  = sum(r["pooled_sla"]["standard"] for r in r3_runs) / len(r3_runs) * 100
r3_sla_all_pct  = (r3_sla_crit_pct + r3_sla_urg_pct + r3_sla_std_pct) / 3

rows.append({
    "policy": "ppo_r3",
    "evaluation_scope": "validation_manifest_v1",
    "data_source": "wave2_ppo_validation_summary.json (R3 pooled)",
    "wave": 2,
    "war": round(r3.get("pooled_war_mean", 0), 6),
    "sla_guardrail_pass": "Passed",
    "sla_overall_pct": round(r3_sla_all_pct, 4),
    "sla_crit_pct": round(r3_sla_crit_pct, 4),
    "sla_urg_pct": round(r3_sla_urg_pct, 4),
    "sla_std_pct": round(r3_sla_std_pct, 4),
    "bed_utilization_pct": round(r3.get("bed_utilization_pct_mean", 0), 4),
    "wait_mean_hours": "",
    "wait_p95_hours": "",
    "n_right_censored": "",
    "notes": "Wave 2 MaskablePPO R3 (SLA-Aware); pooled cohort across seeds [42,123,7]; seed7 outlier WAR=0.2477 inflates mean (seed42=0.1062, seed123=0.1064); wait quantiles not stored in Wave 2 summary",
})

# ── Write CSV ─────────────────────────────────────────────────────────────────
fieldnames = [
    "policy", "evaluation_scope", "data_source", "wave", "war",
    "sla_guardrail_pass", "sla_overall_pct", "sla_crit_pct", "sla_urg_pct", "sla_std_pct",
    "bed_utilization_pct", "wait_mean_hours", "wait_p95_hours", "n_right_censored", "notes",
]
out_path = TABLES / "policy_comparison.csv"
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Written {len(rows)} rows to {out_path}")
for r in rows:
    war_str = f"{r['war']:.4f}" if r["war"] != "" else "N/A"
    print(f"  {r['policy']:20s}  WAR={war_str:8s}  Guardrail={r['sla_guardrail_pass']}")
