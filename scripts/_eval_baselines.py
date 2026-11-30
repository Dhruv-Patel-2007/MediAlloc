"""
Evaluate the 5 rule-based baselines + fixed_priority on the validation manifest.
Writes results to results/tables/_baseline_eval_tmp.json.
READ-ONLY w.r.t. frozen artifacts – baselines are pure rule-based, no checkpoints.
"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from medialloc.evaluation.evaluate_all import evaluate_policy_on_scenarios, load_manifest

manifest_path = ROOT / "data" / "scenario_manifests" / "validation_manifest.json"
scenarios = load_manifest(str(manifest_path))
print(f"Loaded {len(scenarios)} validation scenarios")

baselines = ["random_valid", "fcfs", "fixed_priority", "severity_greedy", "reservation"]
results = {}
for pol in baselines:
    print(f"Evaluating {pol}...")
    try:
        r = evaluate_policy_on_scenarios(
            pol, scenarios,
            manifest_path=str(manifest_path),
            seed_role="validation",
            reward_id="R1",
            random_seed=0,
        )
        war = r.get("pooled_war", r.get("mean_war", "?"))
        sla = r.get("pooled_sla_adherence_pct", {}).get("overall", "?")
        bed = r.get("pooled_bed_utilization_pct", "?")
        print(f"  WAR={war:.4f}  SLA_overall={sla}  BedUtil={bed}")
        results[pol] = r
    except Exception as exc:
        print(f"  ERROR: {exc}")
        results[pol] = {"error": str(exc)}

out = ROOT / "results" / "tables" / "_baseline_eval_tmp.json"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out}")
