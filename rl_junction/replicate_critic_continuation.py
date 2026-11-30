#!/usr/bin/env python3
"""Two bounded independent replications of a completed critic/PPO pilot."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
from phase_junction_bc import digest
from progress_io import read_json_retry, write_json_atomic


def summarize(runs, output):
    rows=[]
    for run in runs:
        result=read_json_retry(Path(run)/'comparison.json')
        if not result['complete'] or result['steps_per_arm']!=2048:
            raise ValueError('Expected completed 2048-step comparisons')
        rows.append(result)
    if len({r['seed'] for r in rows})!=len(rows):raise ValueError('Duplicate replication seed')
    summary=dict(complete=len(rows)==3,seeds=[r['seed'] for r in rows],replications_completed=len(rows),
        steps_per_arm_per_seed=2048,arms={},paired_differences={},production_model_changed=False,
        interpretation='Three training seeds on eight fixed validation cases, not unseen-task generalization. Critic metrics are on-policy and come from different learned trajectories. Seeds share the same original actor checkpoint, not independently trained BC models.')
    for name in ('original','calibrated'):
        keys=('success','exit_offset_m','motion_sim_seconds','fsm_fraction','blocked_fraction','projection_fraction')
        means={key:float(np.mean([r['arms'][name]['summary'][key] for r in rows])) for key in keys}
        critics={key:float(np.mean([r['arms'][name]['critic']['global'][key] for r in rows]))
                 for key in ('mse','bias','explained_variance')}
        summary['arms'][name]=dict(mean_validation=means,mean_on_policy_critic=critics,
            validation={str(r['seed']):r['arms'][name]['summary'] for r in rows})
    for key in ('success','exit_offset_m','motion_sim_seconds','fsm_fraction','projection_fraction'):
        values=[r['arms']['calibrated']['summary'][key]-r['arms']['original']['summary'][key] for r in rows]
        summary['paired_differences'][key]=dict(calibrated_minus_original_by_seed=dict(zip(map(str,summary['seeds']),values)),
            mean=float(np.mean(values)),sample_std=None if len(values)<2 else float(np.std(values,ddof=1)))
    write_json_atomic(Path(output)/'three_seed_comparison.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Requires isolated domain47 / partition4wd_env_47')
    pilot=read_json_retry(a.pilot/'progress.json');comparison=read_json_retry(a.pilot/'comparison.json')
    if pilot['status']!='complete' or comparison['seed']!=45 or comparison['steps_per_arm']!=2048:
        raise ValueError('Expected completed seed45 pilot')
    source_root=Path(__file__).parent
    hashes=dict(pilot['sources'])
    for name,expected in hashes.items():
        if digest(source_root/name)!=expected:raise RuntimeError('Pilot source changed: '+name)
    parent=Path(pilot['parent']);calibrated=Path(pilot['calibrated_parent'])
    if digest(parent)!=pilot['parent_sha256'] or digest(calibrated)!=pilot['calibrated_parent_sha256']:
        raise RuntimeError('Parent checkpoint changed')
    bc=Path('logs/residual_phase/20261117/bc/model.pt').resolve()
    if digest(bc)!=pilot['bc_sha256']:raise RuntimeError('Frozen BC changed')
    a.output.mkdir(parents=True,exist_ok=False)
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    hashes[Path(__file__).name]=digest(Path(__file__))
    for name in hashes:(snapshot/name).write_bytes((source_root/name).read_bytes())
    state=dict(pid=os.getpid(),status='starting',started=time.time(),seeds=[46,47],completed_seeds=[],
        pilot=str(a.pilot.resolve()),starting_steps=pilot['starting_steps'],steps_per_arm=2048,
        source_sha256=hashes,completed_runs=[str(a.pilot.resolve())],
        scope='Independent restarts from the SAME two 22016-step parents, not additional training stacked on the seed45 outputs.',
        global_budget_seconds=10800,seed_budget_seconds=5400)
    def save():write_json_atomic(a.output/'progress.json',state)
    child=None;stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    save();summarize(state['completed_runs'],a.output)
    try:
        for seed in (46,47):
            if stopping:raise InterruptedError('Stop requested')
            for name,expected in hashes.items():
                if digest(source_root/name)!=expected:raise RuntimeError('Replication source changed: '+name)
            folder=a.output/f'seed_{seed}'
            state.update(status='running',current_seed=seed,current_output=str(folder));save()
            command=[sys.executable,'-u',str(source_root/'run_fresh_critic_comparison.py'),
                '--bc',str(bc),'--parent',str(parent),'--calibrated-parent',str(calibrated),
                '--output',str(folder),'--seed',str(seed),'--steps','2048']
            remaining=10800-(time.time()-state['started'])
            if remaining<=0:raise TimeoutError('Three-hour replication budget exhausted')
            with (a.output/f'seed_{seed}.console.log').open('w') as stream:
                child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                state['child_pid']=child.pid;save()
                try:code=child.wait(timeout=min(5400,remaining))
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:child.wait(timeout=20)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    raise TimeoutError('Replication exceeded bounded time budget')
            if stopping:raise InterruptedError('Stop requested')
            if code:raise RuntimeError(f'Seed {seed} failed; inspect seed console/progress')
            state['completed_seeds'].append(seed);state['completed_runs'].append(str(folder.resolve()));save()
            summarize(state['completed_runs'],a.output)
        state['status']='complete'
    except InterruptedError as exc:state.update(status='stopped',error=str(exc))
    except Exception as exc:state.update(status='failed',error=str(exc));raise
    finally:
        state['finished']=time.time();save()


if __name__=='__main__':main()
