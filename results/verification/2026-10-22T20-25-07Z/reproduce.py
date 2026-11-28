from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
import time
import numpy as np
from src.evaluation.metrics import compute_experiment_metrics

root=Path.cwd()
started=datetime.now(timezone.utc)
stamp=started.strftime('%Y-%m-%dT%H-%M-%SZ')
audit=root/'results'/'verification'/stamp
audit.mkdir(parents=True,exist_ok=False)
child_code='import os, sys; sys.path.insert(0, '+repr(str(root))+'); os.chdir('+repr(str(audit))+'); from src.experiments.run_priority_suite import main; main()'
cmd=[sys.executable,'-u','-c',child_code]
env=os.environ.copy()
env['PYTHONDONTWRITEBYTECODE']='1'
env['MPLBACKEND']='Agg'
env['MPLCONFIGDIR']=str(Path('/tmp/marl_output_audit')/stamp)
print('Audit directory:',audit,flush=True)
print('Running original priority suite with isolated output directory.',flush=True)
begin=time.perf_counter()
with (audit/'benchmark_output.txt').open('w') as log:
    log.write('Command: '+shlex.join(cmd)+'\n\n')
    proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in proc.stdout:
        log.write(line); log.flush(); print(line,end='',flush=True)
    code=proc.wait()
elapsed=time.perf_counter()-begin
scalar_keys=['mean_return','max_return','convergence_episode','instability_index','adaptation_latency','shock_drop','avg_communication_cost']
checks=[]
for relative in sorted((audit/'results').glob('priority*/*/metrics.json')):
    rel=relative.relative_to(audit/'results')
    saved=json.loads((root/'results'/rel).read_text())
    fresh=json.loads(relative.read_text())
    recomputed=compute_experiment_metrics(saved['returns'],saved.get('shock_step'),saved.get('comm_costs'))
    expected=compute_experiment_metrics(fresh['returns'],fresh.get('shock_step'),fresh.get('comm_costs'))
    left=np.array(saved['returns']); right=np.array(fresh['returns'])
    same_shape=left.shape==right.shape
    scalar_differences={k:{'saved':saved[k],'fresh':fresh[k]} for k in scalar_keys if not np.isclose(saved[k],fresh[k],rtol=1e-7,atol=1e-7)}
    item={'file':str(rel),'episode_count_saved':len(left),'episode_count_fresh':len(right),'saved_metrics_recompute':all(np.isclose(saved[k],v) for k,v in recomputed.items()),'fresh_metrics_recompute':all(np.isclose(fresh[k],v) for k,v in expected.items()),'returns_identical':bool(same_shape and np.array_equal(left,right)),'returns_close_1e_7':bool(same_shape and np.allclose(left,right,rtol=1e-7,atol=1e-7)),'max_return_difference':float(np.max(np.abs(left-right))) if same_shape else None,'scalar_differences':scalar_differences}
    for key in ['comm_costs','pre_shock_mask','post_shock_mask']:
        if key in saved and key in fresh:
            a=np.array(saved[key]);b=np.array(fresh[key])
            item[key+'_identical']=bool(a.shape==b.shape and np.array_equal(a,b))
            item[key+'_max_abs_diff']=float(np.max(np.abs(a-b))) if a.shape==b.shape else None
    checks.append(item)
    print('Compared',rel,'identical_returns=',item['returns_identical'],'scalar_differences=',scalar_differences,flush=True)
old_path=root/'results/run_latest/metrics.json'
old=json.loads(old_path.read_text())
current=compute_experiment_metrics(old['returns'],old.get('shock_step'),old.get('comm_costs'))
legacy_diff={k:{'saved':old[k],'recomputed':v} for k,v in current.items() if not np.isclose(old[k],v,rtol=1e-10,atol=1e-10)}
summary_consistency=[]
for folder in ['priority2_no_shock','priority3_random_shock','priority3_hub_vs_periphery']:
    suite=json.loads((root/'results'/folder/'summary.json').read_text())
    for label,data in suite.items():
        name=label.lower().replace(' ','_').replace('(','').replace(')','') if folder=='priority3_hub_vs_periphery' else label
        individual=json.loads((root/'results'/folder/name/'metrics.json').read_text())
        summary_consistency.append({'group':folder,'label':label,'summary_equals_individual':data==individual})
packages={p:importlib.metadata.version(p) for p in ['torch','numpy','scipy','networkx','matplotlib','pyyaml']}
report={'started_at_utc':started.isoformat(),'started_at_local':started.astimezone(ZoneInfo('Asia/Kolkata')).isoformat(),'finished_at_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':elapsed,'suite_exit_code':code,'python_executable':sys.executable,'package_versions':packages,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'command':cmd,'source_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'src').rglob('*.py'))},'experiments':checks,'summary_consistency':summary_consistency,'run_latest_differences':legacy_diff,'run_latest_missing_metadata':[key for key in ['algorithm','topology','num_agents','comm_costs'] if key not in old]}
(audit/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Saved-output verification','',f'Started (Asia/Kolkata): {report["started_at_local"]}',f'Suite exit code: {code}',f'Fresh benchmark duration: {elapsed:.2f} seconds','', 'The original priority suite was executed on CPU from the current checkout. Its relative output paths were isolated under this verification directory; existing benchmark artifacts were not overwritten. The suite uses seed 42 and its source-defined hyperparameters.','', '## Fresh training compared with saved results','', '| Saved result | Return arrays identical | Scalar metrics differing | Maximum per-episode return difference |','|---|---|---:|---:|']
for item in checks:
    lines.append(f'| {item["file"]} | {item["returns_identical"]} | {len(item["scalar_differences"])} | {item["max_return_difference"]} |')
lines += ['', '## Internal consistency','',f'- Saved summary/individual pairs matching: {sum(c["summary_equals_individual"] for c in summary_consistency)}/{len(summary_consistency)}.',f'- Saved main-run metrics matching current metric calculations: {sum(c["saved_metrics_recompute"] for c in checks)}/{len(checks)}.',f'- Fresh-run metrics matching current metric calculations: {sum(c["fresh_metrics_recompute"] for c in checks)}/{len(checks)}.','', '## Legacy run_latest artifact','',f'Current metric differences: `{json.dumps(legacy_diff)}`.',f'Missing metadata: {", ".join(report["run_latest_missing_metadata"])}.','This file cannot be assigned confidently to an algorithm from its saved metadata. Communication cost cannot be independently checked because per-episode communication costs were not saved.','', '## Interpretation','', 'Passing pytest checks software behavior covered by the tests. Benchmark correspondence requires separate comparison of saved training data, summaries, and plots. Fresh reproduction results are listed above; differences do not by themselves identify a code bug.','', 'comparison.json contains exact values and environment details. benchmark_output.txt contains the full fresh-suite output. Fresh JSON and plots are inside results/ in this verification directory.']
(audit/'README.md').write_text('\n'.join(lines)+'\n')
print('Saved verification report:',audit/'README.md',flush=True)
sys.exit(code)
