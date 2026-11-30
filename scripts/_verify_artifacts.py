import pandas as pd, json, sys, pathlib
sys.path.insert(0,'src')

df = pd.read_csv('results/tables/policy_comparison.csv')
print(f'Rows: {len(df)}')
print(df[['policy','war','sla_guardrail_pass','sla_overall_pct','bed_utilization_pct']].to_string())
print()
print('NaN war count:', df['war'].isna().sum(), '(only DQN should be NaN)')
print('NaN sla_overall count:', df['sla_overall_pct'].isna().sum())

# Verify Q-Learning checkpoint discovery
from medialloc.evaluation.evaluate_all import resolve_policy_action_fn
ckpt = pathlib.Path('models/q_learning')
files = list(ckpt.glob('*.npz'))
print(f'\nQ-Learning checkpoints: {[f.name for f in files]}')

# Check PPO metadata versions
for seed in [42, 123, 7]:
    p = pathlib.Path(f'models/ppo/R2/expA_R2_seed{seed}_best_metadata.json')
    if p.exists():
        m = json.loads(p.read_text())
        ev = m.get('environment_version')
        ov = m.get('observation_version')
        nv = m.get('numpy_version', '?')
        pv = m.get('python_version', '?')
        print(f'PPO R2 seed{seed}: env_ver={ev} obs_ver={ov} numpy={nv} python={pv}')
