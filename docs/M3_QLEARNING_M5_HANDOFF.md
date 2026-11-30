# M3 Q-Learning Wave 1 Results Handoff for M5

> **Important Scope Notice:** All metrics below are **Wave 1 validation results** computed on `data/scenario_manifests/validation_manifest.json` (`75` scenarios, `seed_role="validation"`). They are **not** held-out test-set results (`test_manifest.json`).

## Provenance
- **Algorithm:** `q_learning`
- **Experiment / Reward:** Experiment `A`, Reward `R1`
- **Wave:** `1` (Q-Learning Wave 1 workstream formally closed by M2; not selected for Wave 2/3)
- **Certified Code Commit:** `867cb9eca71ae00c8dcb1df93cac6b1f60a10de8`
- **Integration / Artifact Commit:** `c1cb3486fa845cccc9707ed42f81698355876e9a`
- **Active Freeze Record:** `results/freeze_record_v3_3_2_resealed.json`
- **Structured Dashboard Data:** `results/tables/q_learning_wave1_dashboard_data.json`

---

## Wave 1 Validation Summary
- **Completed runs:** `3 / 3`
- **Total episodes:** `4,500` (`1,500` per seed)
- **Feasible selected checkpoints:** `0 / 3` (`no_feasible_checkpoint` across all 3 seeds)
- **Best Q-Learning Pooled WAR:** `0.1831` (seed `7`)
- **Baseline comparison:** All Q-Learning seeds underperformed the Fixed Priority baseline on both Pooled WAR (`0.1831–0.2236` vs `0.1058`) and Overall SLA (`42.21%–46.82%` vs `54.35%`).

---

## Per-Seed Validation Results (Final Evaluation at Episode 1,500)

| Seed | Episodes | Environment steps | Pooled WAR | Overall SLA | Selection |
|---|---:|---:|---:|---:|---|
| 42 | 1500 | 599314 | 0.2119 | 46.82% | no_feasible_checkpoint |
| 123 | 1500 | 599284 | 0.2236 | 42.21% | no_feasible_checkpoint |
| 7 | 1500 | 598830 | 0.1831 | 43.40% | no_feasible_checkpoint |

### Per-Class Validation SLA & Fallback Details (Episode 1,500)

| Seed | Critical SLA (%) | Urgent SLA (%) | Standard SLA (%) | Overall SLA (%) | Fallback Rate | Unique States Visited |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 43.79 | 47.81 | 47.46 | 46.82 | 0.0024 | 1,257 |
| 123 | 37.26 | 46.71 | 41.53 | 42.21 | 0.0019 | 1,285 |
| 7 | 38.88 | 50.59 | 40.93 | 43.40 | 0.0018 | 1,269 |

---

## Fixed Priority Validation Baseline (`validation_manifest.json`)

- **Pooled WAR:** `0.1058`
- **Overall SLA:** `54.35%`
- **Per-Class SLA:** Critical `63.18%`, Urgent `65.38%`, Standard `44.16%`
- **Pooled Bed Utilization:** `82.46%`

---

## Artifact References (Audit Package)
- Final checkpoints (`.npz` + `_metadata.json`): `models/q_learning/expA_R1_seed{42,123,7}{.npz,_metadata.json}` (no `_best.npz` generated due to `no_feasible_checkpoint`)
- Episode logs, seed inventories, and validation histories: `results/logs/q_learning/expA_R1_seed{42,123,7}_{episodes.csv,seed_inventory.json,val_history.json}`
