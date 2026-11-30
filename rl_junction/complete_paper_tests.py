#!/usr/bin/env python3
"""Finish only missing sealed-test episodes, preserving every prior outcome."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from torch.utils.tensorboard import SummaryWriter
from phase_junction_bc import digest
from progress_io import read_json_retry,write_json_atomic
from residual_scene import ExperimentScene,server_alive
from continue_sac_overnight import watch_failure,terminate
from continue_residual_training import recoverable_error
from run_paper_abcd import summarize,SEEDS


def merge_prefix(previous,new,expected):
    rows=[*previous,*new]
    if len(rows)>len(expected):raise ValueError('Too many test outcomes')
    for index,row in enumerate(rows):
        if row['case']!=expected[index]:raise ValueError('Test case order/content changed')
        if row['reason']=='running':raise ValueError('Partial episode is not a test outcome')
    return rows


def result_summary(rows):
    import statistics
    keys=('success','final_stationary','exit_offset_m','motion_sim_seconds','reward',
          'projection_fraction','blocked_fraction','fsm_correction_fraction','inference_per_step_mean_ms')
    return {key:float(statistics.mean(row[key] for row in rows)) for key in keys}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.experiment.resolve();output=a.output.resolve()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':p.error('Isolated domain47 required')
    previous=read_json_retry(root/'progress.json');protocol=read_json_retry(root/'protocol.json')
    selection=read_json_retry(root/'frozen_selection.json');cases=read_json_retry(root/'sealed_test_cases.json')
    if previous['status']=='running':raise ValueError('Original experiment is still running')
    if digest(root/'protocol.json')!=selection['protocol_sha256']:raise ValueError('Protocol changed')
    for name,expected in protocol['case_file_sha256'].items():
        if digest(root/name)!=expected:raise ValueError('Case manifest changed')
    scripts=Path(__file__).parent
    for name,expected in previous['sources'].items():
        if digest(scripts/name)!=expected:raise ValueError('Frozen source changed: '+name)
    lock=open('/tmp/4wd_residual_training47.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(root/'progress.json',output/'original_progress.json')
    shutil.copy2(Path(__file__),output/'source_snapshot.py')
    pins={root/'protocol.json':digest(root/'protocol.json'),
          root/'frozen_selection.json':digest(root/'frozen_selection.json'),
          root/'sealed_test_cases.json':digest(root/'sealed_test_cases.json')}
    for name,path in selection['bc_models'].items():
        file=Path(path);meta=read_json_retry(file.with_suffix('.json'))
        if digest(file)!=meta['weights_sha256']:raise ValueError('Corrupt BC weights')
        pins[file]=digest(file);pins[file.with_suffix('.json')]=digest(file.with_suffix('.json'))
    for name,path in selection['selected_ppo'].items():
        file=Path(path);meta=read_json_retry(file.with_name('training.json'))
        if digest(file)!=meta['model_sha256']:raise ValueError('Corrupt selected PPO weights')
        pins[file]=digest(file);pins[file.with_name('training.json')]=digest(file.with_name('training.json'))
    anchor=Path('logs/residual_phase/20261117/bc/model.pt').resolve()
    if digest(anchor)!=protocol['anchor_bc_sha256']:raise ValueError('Anchor BC changed')
    pins[anchor]=digest(anchor)
    state=dict(status='starting',pid=os.getpid(),started=time.time(),
        protocol_sha256=selection['protocol_sha256'],original_status=previous['status'],
        expected_cases=16*4*len(SEEDS),retained_complete_cases=0,new_complete_cases=0,
        blocks=list(previous['test_results']),recoveries=[],training_enabled=False,
        selection_changed=False,completed_new_segments=[],
        pinned_files={str(k):v for k,v in pins.items()},
        restart_rule='Only missing cases in fresh identical nominal scenes; incomplete trajectories retained and excluded, completed successes AND failures never rerun')
    writer=SummaryWriter(str(output/'tensorboard/test_completion'))
    scene=ExperimentScene('logs/residual_phase/20261117');child=None;stopping=False
    deadline=time.monotonic()+4*3600
    def save():
        write_json_atomic(output/'progress.json',state)
        write_json_atomic(root/'active_test_completion.json',dict(status=state['status'],
            output=str(output),progress=str(output/'progress.json'),pid=state['pid'],
            stage=state.get('stage'),updated=time.time()))
    def frozen():
        if any(digest(path)!=sha for path,sha in pins.items()):raise ValueError('Frozen checkpoint/selection changed')
        for name,sha in previous['sources'].items():
            if digest(scripts/name)!=sha:raise ValueError('Frozen source changed')
    def stop(*_):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    completed={(e['group'],e['seed']):e for e in state['blocks']}
    def validate_saved(data,group,seed):
        base='A' if group in 'AC' else 'B'
        bc=Path(selection['bc_models'][f'{base}_{seed}'])
        ppo=None if group in 'AB' else Path(selection['selected_ppo'][f'{group}_{seed}'])
        if data['bc_sha256']!=digest(bc) or data['ppo_sha256']!=(None if ppo is None else digest(ppo)):
            raise ValueError('Saved test outcomes refer to different frozen models')
    for entry in completed.values():
        data=read_json_retry(Path(entry['folder'])/'evaluation.json')
        validate_saved(data,entry['group'],entry['seed'])
        if not data['complete'] or len(data['episodes'])!=len(cases):raise ValueError('Invalid completed block')
        merge_prefix([],data['episodes'],cases)
        state['retained_complete_cases']+=len(cases)
    save()
    try:
        for index,seed in enumerate(SEEDS):
            order=list('ABCD');order=order[index:]+order[:index]
            for group in order:
                if (group,seed) in completed:continue
                base='A' if group in 'AC' else 'B'
                bc=Path(selection['bc_models'][f'{base}_{seed}'])
                ppo=None if group in 'AB' else Path(selection['selected_ppo'][f'{group}_{seed}'])
                old=root/f'test_{group}_seed_{seed}'/'evaluation.json'
                prior=read_json_retry(old) if old.exists() else None
                if prior is not None:validate_saved(prior,group,seed)
                rows=[] if prior is None else merge_prefix([],prior['episodes'],cases)
                provenance=[] if prior is None else [dict(file=str(old),sha256=digest(old),retained_cases=len(rows))]
                if rows:state['retained_complete_cases']+=len(rows)
                save()
                for attempt in range(3):
                    if len(rows)==len(cases):break
                    if stopping:raise InterruptedError('Stop requested')
                    if time.monotonic()>deadline:raise TimeoutError('Four-hour completion budget reached')
                    frozen();folder=output/f'test_{group}_seed_{seed}_segment_{attempt}'
                    plan_file=output/f'{folder.name}_cases.json';write_json_atomic(plan_file,cases[len(rows):])
                    state.update(status='running',stage=folder.name,stage_output=str(folder),
                        current_group=group,current_seed=seed,remaining_current_cases=len(cases)-len(rows));save()
                    reason=None
                    try:
                        simulation=scene.start('paper_completion_'+folder.name+'_'+str(time.time_ns()),seed=12345)
                        # Same world and robot definitions as the original run.
                        for key in ('world_sha256','sha256'):
                            if simulation[key]!=previous['simulation'][key]:raise ValueError('Simulation definition changed: '+key)
                        state['simulation']=simulation;server=read_json_retry(scene.state);save()
                        args=[sys.executable,'-u',str(scripts/'paper_abcd_evaluate.py'),
                            '--anchor',str(anchor),'--bc',str(bc),'--cases',str(plan_file),'--output',str(folder)]
                        if ppo is not None:args+=['--ppo',str(ppo)]
                        with folder.with_suffix('.console.log').open('w') as log:
                            child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                            state['child_pid']=child.pid;save();start=heartbeat=time.monotonic();last=None
                            while child.poll() is None:
                                trace=folder/'rollout/transitions.jsonl'
                                token=(trace.stat().st_mtime_ns,trace.stat().st_size) if trace.exists() else None
                                if token!=last:heartbeat=time.monotonic();last=token
                                reason='stop_requested' if stopping else watch_failure(False,server_alive(server),
                                    time.monotonic()-heartbeat,time.monotonic()-start,deadline-time.monotonic())
                                if reason:terminate(child);break
                                time.sleep(1)
                            code=child.wait()
                        fresh=read_json_retry(folder/'evaluation.json') if (folder/'evaluation.json').exists() else None
                        if fresh is not None:
                            added=fresh['episodes'];rows=merge_prefix(rows,added,cases)
                            state['new_complete_cases']+=len(added)
                            provenance.append(dict(file=str(folder/'evaluation.json'),sha256=digest(folder/'evaluation.json'),retained_cases=len(added)))
                            state['completed_new_segments'].append(dict(group=group,seed=seed,folder=str(folder),cases=len(added)));save()
                        if stopping:raise InterruptedError('Stop requested')
                        if len(rows)==len(cases):break
                        text=folder.with_suffix('.console.log').read_text()
                        if reason is None and not recoverable_error(text):
                            raise ValueError('Nonrecoverable evaluation error: '+text[-2000:])
                        reason=reason or 'transport_exception'
                    except (RuntimeError,subprocess.TimeoutExpired) as exc:
                        reason=repr(exc)
                    state['recoveries'].append(dict(stage=folder.name,reason=reason));save()
                    if attempt==2:raise RuntimeError('Test segment retry budget exhausted')
                if len(rows)!=len(cases):raise ValueError('Incomplete merged test block')
                frozen();merged=output/f'merged_test_{group}_seed_{seed}';merged.mkdir()
                data=dict(complete=True,episodes=rows,cases=cases,summary=result_summary(rows),
                    bc_sha256=digest(bc),ppo_sha256=None if ppo is None else digest(ppo),
                    original_outcomes_preserved=True,segments=provenance,
                    resumption='Unfinished case restarted in a fresh nominal scene; completed cases unchanged')
                write_json_atomic(merged/'evaluation.json',data)
                entry=dict(group=group,seed=seed,bc=str(bc),ppo=None if ppo is None else str(ppo),folder=str(merged),summary=data['summary'])
                state['blocks'].append(entry);completed[(group,seed)]=entry
                for k,v in data['summary'].items():writer.add_scalar(f'test/{group}/seed_{seed}/{k}',v,0)
                writer.flush();save();print('COMPLETED',group,seed,json.dumps(data['summary']),flush=True)
        frozen()
        if len(completed)!=12:raise ValueError('Missing group/seed blocks')
        rows,summary=summarize(state['blocks'])
        if len(rows)!=192:raise ValueError('Wrong total episode count')
        seen=set()
        for row in rows:
            key=(row['group'],row['seed'],row['case']['seed'])
            if key in seen:raise ValueError('Duplicate final test outcome')
            seen.add(key)
        steps={name:read_json_retry(Path(path).with_name('training.json'))['steps'] for name,path in selection['selected_ppo'].items()}
        result=dict(complete=True,summary=summary,protocol_sha256=selection['protocol_sha256'],
            selection_frozen_before_test=True,selected_ppo_steps=steps,completion_run=str(output),
            expected_cases=192,completed_cases=len(rows),
            limitation='Three paired training seeds on fixed same-range simulation cases; selected zero-step residuals must not be interpreted as learned PPO gains')
        write_json_atomic(output/'results.json',result);write_json_atomic(root/'results.json',result)
        keys=['group','seed','task','case_seed','success','reason','final_stationary','exit_offset_m',
            'motion_sim_seconds','reward','projection_fraction','blocked_fraction','fsm_correction_fraction','inference_per_step_mean_ms']
        for dest in (output/'test_episodes.csv',root/'test_episodes.csv'):
            with dest.open('w',newline='') as f:
                out=csv.DictWriter(f,fieldnames=keys);out.writeheader()
                for row in rows:out.writerow({k:row['case']['task'] if k=='task' else row['case']['seed'] if k=='case_seed' else row[k] for k in keys})
        updated=dict(previous,status='complete',stage='test_completion_complete',error=None,
            original_run_status=previous['status'],original_run_error=previous.get('error'),
            original_run_progress_archive=str(output/'original_progress.json'),
            test_results=state['blocks'],completion_run=str(output),finished=time.time())
        write_json_atomic(root/'progress.json',updated)
        state.update(status='complete',completed_cases=192)
    except BaseException as exc:
        state.update(status='stopped' if isinstance(exc,InterruptedError) else 'failed',error=repr(exc));raise
    finally:
        if child is not None and child.poll() is None:terminate(child)
        state['finished']=time.time();save();writer.flush();writer.close()
        try:
            subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control',
                '--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean',
                '--timeout','2000','--req','pause: true'],capture_output=True,timeout=5)
        except subprocess.TimeoutExpired:pass
        lock.close()


if __name__=='__main__':main()
