#!/usr/bin/env python3
"""Immutable three-seed ABCD experiment, bounded Gazebo recovery, sealed final test."""
import argparse
from dataclasses import asdict
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
from torch.utils.tensorboard import SummaryWriter
from phase_junction_bc import contract,digest,ROOT
from rough_demo_common import Case,TASKS
from evaluate_residual_validation import validation_cases
from residual_scene import ExperimentScene,server_alive
from continue_sac_overnight import watch_failure,terminate
from continue_residual_training import recoverable_error
from progress_io import read_json_retry,write_json_atomic


SEEDS=(11,22,33)
SOURCES=('logs/residual_phase/20261117/clean_base','logs/residual_phase/20261117/clean_fsm')


def plans():
    import numpy as np
    train={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        train[str(seed)]=[asdict(Case(TASKS[i%4],45000000+seed*1000+i,'train','paper_original_range',
            (-6.18,0.,6.18)[i%3],float(rng.uniform(-.06,.06)),float(rng.uniform(-.1,.1)),.3)) for i in range(512)]
    patterns=[(-.025,.045),(.035,-.065),(-.045,-.085),(.055,.095)]
    test=[asdict(Case(task,46000000+4*j+i,'test','paper_fixed_range_sealed_test',
        (-6.18,0.,6.18)[(i+j)%3],lateral,yaw,.3))
        for j,(lateral,yaw) in enumerate(patterns) for i,task in enumerate(TASKS)]
    val=[asdict(c) for c in validation_cases()]
    def signature(c):return (c['task'],c['junction_y'],round(c['lateral_m'],10),round(c['yaw_offset_rad'],10))
    tests={signature(c) for c in test};vals={signature(c) for c in val}
    if tests&vals or any(tests&{signature(c) for c in rows} for rows in train.values()):
        raise ValueError('Overlapping training/validation/test cases')
    return train,val,test


def score(result):
    rows=result['episodes'];good=[r for r in rows if r['success']]
    return (result['summary']['success'],result['summary']['final_stationary'],
        -statistics.mean(r['exit_offset_m'] for r in good) if good else -float('inf'),
        -statistics.mean(r['motion_sim_seconds'] for r in good) if good else -float('inf'))


def summarize(results):
    rows=[];summary={}
    for entry in results:
        data=read_json_retry(Path(entry['folder'])/'evaluation.json')
        for row in data['episodes']:rows.append(dict(group=entry['group'],seed=entry['seed'],**row))
    for group in 'ABCD':
        by_seed=[]
        for seed in SEEDS:
            current=[r for r in rows if r['group']==group and r['seed']==seed]
            good=[r for r in current if r['success']]
            by_seed.append(dict(seed=seed,episodes=len(current),success_rate=statistics.mean(r['success'] for r in current),
                stationary_rate=statistics.mean(r['final_stationary'] for r in current),
                successful_offset_m=statistics.mean(r['exit_offset_m'] for r in good) if good else None,
                successful_sim_seconds=statistics.mean(r['motion_sim_seconds'] for r in good) if good else None,
                reward=statistics.mean(r['reward'] for r in current),
                fsm_correction_fraction=statistics.mean(r['fsm_correction_fraction'] for r in current),
                inference_per_step_mean_ms=statistics.mean(r['inference_per_step_mean_ms'] for r in current),
                failures=[dict(case=r['case'],reason=r['reason']) for r in current if not r['success']]))
        metrics={}
        for key in ('success_rate','stationary_rate','successful_offset_m','successful_sim_seconds','reward','fsm_correction_fraction','inference_per_step_mean_ms'):
            values=[r[key] for r in by_seed if r[key] is not None]
            metrics[key]=dict(mean=statistics.mean(values) if values else None,
                seed_sample_std=statistics.stdev(values) if len(values)>1 else None,n_seeds=len(values))
        summary[group]=dict(by_seed=by_seed,metrics=metrics)
    return rows,summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--anchor',type=Path,default=Path('logs/residual_phase/20261117/bc/model.pt'))
    a=p.parse_args();a.output=a.output.resolve();a.anchor=a.anchor.resolve()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':p.error('Isolated domain47 required')
    lock=open('/tmp/4wd_residual_training47.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.output.mkdir(parents=True,exist_ok=False);root=Path(__file__).parent
    train,val,test=plans()
    write_json_atomic(a.output/'training_cases.json',train)
    write_json_atomic(a.output/'validation_cases.json',val)
    write_json_atomic(a.output/'sealed_test_cases.json',test)
    protocol=dict(schema='paper_abcd_protocol_v1',seeds=list(SEEDS),bc_epochs=400,
        ppo_steps_per_seed_per_arm=6144,ppo_rollout_steps=256,ppo_validation_interval=2048,
        groups=dict(A='Structured MLP BC',B='Structured temporal Transformer BC',
            C='A + zero-initialized MLP residual PPO',D='B + zero-initialized temporal Transformer residual PPO'),
        observation='Same 8x168 causal history and ownership flag; cached actor history, fresh critic history; no world pose input',
        common_decoder='Both BC encoders learn the same five feedback gains; fixed geometric action decoder and FSM/safety shared',
        training_randomization='Existing range +/-0.06m and +/-0.1rad only; no added generalization/domain randomization',
        terrain='Existing rough terrain/ramps/posts, nominal friction1 and payload0 for all groups',
        selection='BC best epoch by offline validation MSE within each seed; PPO checkpoint by closed-loop validation success, stop, offset, time; no cross-seed selection',
        final_test='16 predeclared fresh same-range cases, all seeds/arms, only after all checkpoint selections are frozen',
        prior_data='Existing legacy test results are development data, not unseen formal test evidence',
        capacity='Architectures have different parameter counts; report counts and runtime, do not claim exact parameter matching',
        scope='Budget-limited paired three-seed study; does not by itself establish convergence or real-robot reliability',
        case_file_sha256={name:digest(a.output/name) for name in ('training_cases.json','validation_cases.json','sealed_test_cases.json')},
        anchor_bc_sha256=digest(a.anchor),runtime_contract=contract())
    write_json_atomic(a.output/'protocol.json',protocol)
    for file in ('protocol.json','training_cases.json','validation_cases.json','sealed_test_cases.json'):(a.output/file).chmod(0o444)
    names=['run_paper_abcd.py','paper_abcd_models.py','paper_abcd_env.py','paper_abcd_train.py',
        'paper_abcd_evaluate.py','diagnostic_sac_env.py','residual_phase_env.py','fresh_critic.py',
        'train_residual_diagnostics.py','train_residual_phase.py','critic_diagnostics.py',
        'residual_scene.py','continue_sac_overnight.py','continue_residual_training.py']
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    sources={name:digest(root/name) for name in names}
    for name in names:shutil.copy2(root/name,snapshot/name)
    for name,sha in protocol['runtime_contract']['hashes'].items():
        dest=a.output/'runtime_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    state=dict(status='starting',pid=os.getpid(),started=time.time(),protocol_sha256=digest(a.output/'protocol.json'),
        sources=sources,bc_models={},ppo_models={},validation=[],test_results=[],recoveries=[],
        selected={},production_model_changed=False,formal_test_opened=False)
    writer=SummaryWriter(str(a.output/'tensorboard/experiment'));scene=ExperimentScene('logs/residual_phase/20261117')
    child=None;stopping=False;deadline=time.monotonic()+24*3600
    def save():write_json_atomic(a.output/'progress.json',state)
    def stop(*_):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def frozen():
        if digest(a.anchor)!=protocol['anchor_bc_sha256'] or digest(a.output/'protocol.json')!=state['protocol_sha256']:
            raise ValueError('Frozen experiment inputs changed')
        if any(digest(root/n)!=h for n,h in sources.items()):raise ValueError('Experiment source changed')
        if any(digest(a.output/n)!=h for n,h in protocol['case_file_sha256'].items()):raise ValueError('Case manifest changed')
    def run(name,script,args,physical=False,expected_cases=None):
        nonlocal child
        for attempt in range(3):
            if stopping:raise InterruptedError('Stop requested')
            if time.monotonic()>deadline:raise TimeoutError('24-hour experiment budget reached')
            if shutil.disk_usage(a.output).free<6*1024**3:raise RuntimeError('Disk reserve reached')
            frozen();folder=a.output/(name if not attempt else name+f'_retry_{attempt}')
            state.update(status='running',stage=name,stage_output=str(folder),attempt=attempt);save()
            reason=None
            try:
                if physical:
                    state['simulation']=scene.start('paper_'+name.replace('/','_')+'_'+str(time.time_ns()),seed=12345)
                    server=read_json_retry(scene.state);save()
                with folder.with_suffix('.console.log').open('w') as log:
                    child=subprocess.Popen([sys.executable,'-u',str(root/script),*map(str,args),'--output',str(folder)],
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    state['child_pid']=child.pid;save();start=heartbeat=time.monotonic();token=None
                    while child.poll() is None:
                        paths=[folder/'progress.json',folder/'evaluation.json',folder/'rollout/transitions.jsonl']
                        current=tuple((f.stat().st_mtime_ns,f.stat().st_size) if f.exists() else None for f in paths)
                        if current!=token:heartbeat=time.monotonic();token=current
                        if physical:
                            reason=watch_failure(False,server_alive(server),time.monotonic()-heartbeat,time.monotonic()-start,deadline-time.monotonic())
                        elif time.monotonic()-start>7200:reason='offline_stage_timeout'
                        if stopping:reason='stop_requested'
                        if reason:terminate(child);break
                        time.sleep(1)
                    code=child.wait()
                if reason is None and code==0:
                    if expected_cases is not None:
                        data=read_json_retry(folder/'evaluation.json')
                        if not data['complete'] or len(data['episodes'])!=expected_cases:raise ValueError('Incomplete evaluation')
                    return folder
                text=folder.with_suffix('.console.log').read_text()
                recoverable=physical and (reason is not None or recoverable_error(text))
                if not recoverable:raise ValueError('Worker failed; '+text[-2500:])
            except (subprocess.TimeoutExpired,RuntimeError) as exc:
                if not physical:raise
                reason=repr(exc)
            if stopping:raise InterruptedError('Stop requested')
            # Resume only a complete optimizer boundary, never an ambiguous physics step.
            if script=='paper_abcd_train.py' and args[0]=='ppo':
                candidates=list(folder.glob('checkpoints/step_*/training.json'))
                if candidates:
                    cp=max(candidates,key=lambda f:read_json_retry(f)['steps'])
                    meta=read_json_retry(cp);zipfile=cp.with_name('residual_ppo.zip')
                    if digest(zipfile)!=meta['model_sha256']:raise ValueError('Corrupt recovery boundary')
                    original_target=state['training_target']
                    args=list(args)
                    if '--resume' in args:args[args.index('--resume')+1]=str(zipfile)
                    else:args+=['--resume',str(zipfile)]
                    args[args.index('--steps')+1]=str(original_target-meta['steps'])
            state['recoveries'].append(dict(stage=name,attempt=attempt+1,reason=reason));save()
            if attempt==2:raise RuntimeError('Recovery budget exhausted')
        raise AssertionError('unreachable')
    def evaluate(group,seed,bc,ppo,cases_path,role,name):
        args=['--anchor',a.anchor,'--bc',bc,'--cases',cases_path]
        if ppo is not None:args+=['--ppo',ppo]
        n=len(read_json_retry(cases_path))
        folder=run(name,'paper_abcd_evaluate.py',args,True,n)
        data=read_json_retry(folder/'evaluation.json')
        entry=dict(group=group,seed=seed,bc=str(bc),ppo=None if ppo is None else str(ppo),folder=str(folder),summary=data['summary'])
        state['test_results' if role=='test' else 'validation'].append(entry)
        for k,v in data['summary'].items():writer.add_scalar(f'{role}/{group}/seed_{seed}/{k}',v,data['steps'])
        writer.flush();save();return data,entry
    save()
    try:
        run('data','paper_abcd_train.py',['prepare',*sum((['--source',s] for s in SOURCES),[])])
        for seed in SEEDS:
            for architecture,group in [('mlp','A'),('transformer','B')]:
                name=f'{group}_seed_{seed}_bc'
                folder=run(name,'paper_abcd_train.py',['bc','--data',a.output/'data','--architecture',architecture,
                    '--seed',seed,'--epochs',400])
                bc=folder/'model.pt';state['bc_models'][f'{group}_{seed}']=str(bc);save()
                evaluate(group,seed,bc,None,a.output/'validation_cases.json','validation',name+'_validation')
        for seed in SEEDS:
            order=[('mlp','A','C'),('transformer','B','D')]
            if seed==22:order.reverse()
            for architecture,base,group in order:
                bc=Path(state['bc_models'][f'{base}_{seed}']);current=None;best=None;best_score=None
                for target in (2048,4096,6144):
                    state['training_target']=target;save()
                    args=['ppo','--anchor',a.anchor,'--bc',bc,'--architecture',architecture,
                        '--seed',seed,'--cases',a.output/'training_cases.json','--steps',2048]
                    if current is not None:args+=['--resume',current]
                    name=f'{group}_seed_{seed}_train_{target}'
                    folder=run(name,'paper_abcd_train.py',args,True)
                    current=folder/'final/residual_ppo.zip';meta=read_json_retry(current.with_name('training.json'))
                    if meta['steps']!=target:raise ValueError('Unequal PPO step budget')
                    state['ppo_models'][f'{group}_{seed}']=str(current);save()
                    if target==2048:
                        initials=sorted(a.output.glob(name+'*/initial/residual_ppo.zip'))
                        initial=initials[0] if initials else folder/'initial/residual_ppo.zip'
                        # C/D may select zero residual if RL never improves validation.
                        if initial.exists():
                            data,_=evaluate(group,seed,bc,initial,a.output/'validation_cases.json','validation',name+'_initial_validation')
                            best=initial;best_score=score(data)
                    data,_=evaluate(group,seed,bc,current,a.output/'validation_cases.json','validation',name+'_validation')
                    if best_score is None or score(data)>best_score:best=current;best_score=score(data)
                state['selected'][f'{group}_{seed}']=str(best);save()
        # Freeze every selection before opening any fresh final test trajectory.
        selection=dict(bc_models=state['bc_models'],selected_ppo=state['selected'],protocol_sha256=state['protocol_sha256'])
        write_json_atomic(a.output/'frozen_selection.json',selection);(a.output/'frozen_selection.json').chmod(0o444)
        state['formal_test_opened']=True;save()
        for index,seed in enumerate(SEEDS):
            groups=list('ABCD');groups=groups[index:]+groups[:index]
            for group in groups:
                base='A' if group in 'AC' else 'B'
                bc=Path(state['bc_models'][f'{base}_{seed}'])
                ppo=None if group in 'AB' else Path(state['selected'][f'{group}_{seed}'])
                evaluate(group,seed,bc,ppo,a.output/'sealed_test_cases.json','test',f'test_{group}_seed_{seed}')
        rows,summary=summarize(state['test_results'])
        write_json_atomic(a.output/'results.json',dict(complete=True,summary=summary,protocol_sha256=state['protocol_sha256'],
            limitation=protocol['scope'],selection_frozen_before_test=True))
        keys=['group','seed','task','case_seed','success','reason','final_stationary','exit_offset_m',
            'motion_sim_seconds','reward','projection_fraction','blocked_fraction','fsm_correction_fraction','inference_per_step_mean_ms']
        with (a.output/'test_episodes.csv').open('w',newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=keys);out.writeheader()
            for row in rows:out.writerow({k:row['case']['task'] if k=='task' else row['case']['seed'] if k=='case_seed' else row[k] for k in keys})
        state['status']='complete'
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
