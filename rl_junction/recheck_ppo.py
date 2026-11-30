#!/usr/bin/env python3
"""Repeated frozen PPO evaluation with physics diagnostics and bounded recovery."""
import argparse
from dataclasses import asdict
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
import numpy as np
import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
from evaluate_residual_validation import validation_cases
from diagnostic_sac_env import DiagnosticSACEnv
from phase_junction_bc import digest
from progress_io import read_json_retry, write_json_atomic
from train_residual_phase import validate_parent
from residual_scene import ExperimentScene, server_alive
from continue_sac_overnight import watch_failure, terminate
from continue_residual_training import recoverable_error
from recheck_sac import aggregate, paired_comparison, physics_failures


def validate_model(checkpoint, bc):
    meta=validate_parent(checkpoint,bc)
    if meta.get('critic_mode')!='fresh':raise ValueError('Expected fresh-critic observation contract')
    expected=meta.get('sources',{}).get('residual_phase_env.py')
    if expected and digest(Path(__file__).with_name('residual_phase_env.py'))!=expected:
        raise ValueError('Current residual environment differs from training source')
    return meta


def evaluate(bc, checkpoint, output, plan=None):
    meta=validate_model(checkpoint,bc)
    model=PPO.load(checkpoint,device='cpu');torch.set_num_threads(1)
    if model.num_timesteps!=meta['steps']:raise ValueError('PPO step counter mismatch')
    hashes=dict(model=digest(checkpoint),bc=digest(bc))
    output.mkdir(parents=True,exist_ok=False)
    plan=validation_cases() if plan is None else plan
    rows=[];env=None
    result=dict(mode='ppo',steps=meta['steps'],checkpoint=str(checkpoint),
        bc_sha256=hashes['bc'],model_sha256=hashes['model'],
        plan=[asdict(c) for c in plan],episodes=rows,complete=False,
        policy_mode='frozen deterministic inference; no optimizer or replay updates')
    writer=SummaryWriter(str(output/'tensorboard'))
    def save():write_json_atomic(output/'evaluation.json',result)
    save()
    def stop(*_):raise InterruptedError('PPO validation stopped')
    old={s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        # Same checked residual environment/telemetry as the SAC recheck.
        env=DiagnosticSACEnv(bc,output/'rollout',cases=plan,critic_mode='fresh')
        for index,case in enumerate(plan):
            print('START',meta['steps'],case.task,case.seed,flush=True)
            obs,_=env.reset();records=[];rewards=[];done=truncated=False
            while not(done or truncated):
                action=model.predict(obs,deterministic=True)[0]
                if np.asarray(action).shape!=(2,) or not np.isfinite(action).all():
                    raise RuntimeError('Invalid PPO action')
                obs,reward,done,truncated,info=env.step(action)
                records.append(info);rewards.append(float(reward))
            pose=info['world_pose_privileged']
            row=dict(case=asdict(case),success=info['success'],reason=info['reason'],
                final_stationary=info['final_stationary'],steps=len(records),
                motion_sim_seconds=.2*len(records),reward=sum(rewards),
                exit_offset_m=abs(pose[1]-case.junction_y) if case.task.endswith('ENTER') else abs(pose[0]),
                **{key+'_fraction':float(np.mean([r[key] for r in records]))
                   for key in ('projection','blocked','fsm_correction')})
            rows.append(row);save()
            for key in ('success','final_stationary','exit_offset_m','motion_sim_seconds','reward'):
                writer.add_scalar('cases/'+key,float(row[key]),index+1)
            writer.flush();print('END',json.dumps(row),flush=True)
        result['summary']={key:float(np.mean([r[key] for r in rows])) for key in
            ('success','final_stationary','exit_offset_m','motion_sim_seconds','reward',
             'projection_fraction','blocked_fraction','fsm_correction_fraction')}
        for key,value in result['summary'].items():writer.add_scalar('validation/'+key,value,meta['steps'])
        result['complete']=True;save()
        return result
    finally:
        try:
            if env is not None:env.close()
        finally:
            writer.flush();writer.close()
            for sig,handler in old.items():signal.signal(sig,handler)
        if digest(checkpoint)!=hashes['model'] or digest(bc)!=hashes['bc']:
            raise RuntimeError('Frozen model changed during evaluation')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True)
    p.add_argument('--early',type=Path,required=True)
    p.add_argument('--recent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--worker',type=Path)
    a=p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Requires isolated ROS domain47 / partition4wd_env_47')
    a.bc=a.bc.resolve();a.early=a.early.resolve();a.recent=a.recent.resolve()
    if a.worker:
        evaluate(a.bc,a.worker.resolve(),a.output);return
    if not 3<=a.repeats<=5:p.error('Use three to five bounded repeats')
    models=dict(ppo_26112=a.early,ppo_37120=a.recent)
    for cp in models.values():validate_model(cp,a.bc)
    lock=open('/tmp/4wd_residual_training47.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='starting',pid=os.getpid(),started=time.time(),repeats=a.repeats,
        expected_episodes=16*a.repeats,evaluations=[],recoveries=[],training_enabled=False,
        production_model_changed=False,bc_sha256=digest(a.bc),
        model_sha256={name:digest(cp) for name,cp in models.items()},
        original_checkpoints={name:str(cp) for name,cp in models.items()},
        protocol='Same fixed eight cases and requested world seed within repeat; alternate model order. Frozen deterministic PPO; physics is not assumed bitwise deterministic.')
    archive=a.output/'models';archive.mkdir()
    for name,cp in list(models.items()):
        folder=archive/name;folder.mkdir()
        for file in (cp,cp.with_name('training.json')):
            shutil.copy2(file,folder/file.name);(folder/file.name).chmod(0o444)
        models[name]=(folder/cp.name).resolve()
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    names=['recheck_ppo.py','diagnostic_sac_env.py','residual_phase_env.py',
        'fresh_critic.py','sac_residual.py','residual_scene.py',
        'evaluate_residual_validation.py','continue_sac_overnight.py','recheck_sac.py']
    state['sources']={name:digest(Path(__file__).with_name(name)) for name in names}
    for name in names:shutil.copy2(Path(__file__).with_name(name),snapshot/name)
    writer=SummaryWriter(str(a.output/'tensorboard/comparison'))
    scene=ExperimentScene('logs/residual_phase/20261117');child=None;stopping=False
    deadline=time.monotonic()+3*3600
    def save():write_json_atomic(a.output/'progress.json',state)
    def check_frozen():
        if digest(a.bc)!=state['bc_sha256'] or any(digest(cp)!=state['model_sha256'][n] for n,cp in models.items()):
            raise ValueError('Frozen checkpoints changed')
        if any(digest(Path(__file__).with_name(n))!=h for n,h in state['sources'].items()):
            raise ValueError('Evaluation source changed during run')
    def stop(*_):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    entries={n:[] for n in models};save()
    try:
        for repeat in range(a.repeats):
            order=list(models)
            if repeat%2:order.reverse()
            for name in order:
                complete=None
                for attempt in range(3):
                    if stopping:raise InterruptedError('Stop requested')
                    if time.monotonic()>deadline:raise TimeoutError('Three-hour evaluation budget reached')
                    check_frozen()
                    folder=a.output/f'repeat_{repeat+1}_{name}_attempt_{attempt}'
                    state.update(status='running',stage=folder.name,attempt=attempt);save()
                    reason=None
                    try:
                        state['simulation']=scene.start('ppo_recheck_'+folder.name+'_'+str(time.time_ns()),seed=240000+repeat)
                        server=read_json_retry(scene.state);save()
                        args=[sys.executable,'-u',str(Path(__file__).resolve()),'--bc',str(a.bc),
                            '--early',str(a.early),'--recent',str(a.recent),'--worker',str(models[name]),'--output',str(folder)]
                        with folder.with_suffix('.console.log').open('w') as log:
                            child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                            state['child_pid']=child.pid;save();start=heartbeat=time.monotonic();token=None
                            while child.poll() is None:
                                f=folder/'rollout/transitions.jsonl'
                                current=(f.stat().st_mtime_ns,f.stat().st_size) if f.exists() else None
                                if current!=token:heartbeat=time.monotonic();token=current
                                reason='stop_requested' if stopping else watch_failure(False,server_alive(server),
                                    time.monotonic()-heartbeat,time.monotonic()-start,deadline-time.monotonic())
                                if reason:terminate(child);break
                                time.sleep(1)
                            code=child.wait()
                        if reason is None and code==0:
                            complete=read_json_retry(folder/'evaluation.json')
                            if not complete['complete'] or len(complete['episodes'])!=8:raise ValueError('Incomplete eight-case validation')
                            break
                        text=folder.with_suffix('.console.log').read_text()
                        if reason is None and not recoverable_error(text):raise ValueError('Nonrecoverable worker failure: '+text[-2000:])
                        reason=reason or 'transport_exception'
                    except (RuntimeError,subprocess.TimeoutExpired) as exc:
                        reason=repr(exc)
                    if stopping:raise InterruptedError('Stop requested')
                    state['recoveries'].append(dict(stage=folder.name,reason=reason,time=time.time()));save()
                    if attempt==2:raise RuntimeError('Evaluation retry budget exhausted: '+str(reason))
                entries[name].append(complete)
                entry=dict(model=name,repeat=repeat+1,folder=str(folder),summary=complete['summary'],
                    tilt_diagnostics=physics_failures(folder))
                state['evaluations'].append(entry)
                for key,value in entry['summary'].items():writer.add_scalar(name+'/'+key,value,repeat+1)
                writer.flush();save();print('COMPLETED',name,repeat+1,json.dumps(entry['summary']),flush=True)
        check_frozen()
        summary={name:aggregate(values) for name,values in entries.items()}
        ranking=sorted(summary,key=lambda n:(summary[n]['success_rate'],summary[n]['stationary_rate'],
            -(summary[n]['successful_offset_m'] if summary[n]['successful_offset_m'] is not None else float('inf')),
            -(summary[n]['successful_sim_seconds'] or float('inf'))),reverse=True)
        result=dict(complete=True,summary=summary,
            paired=paired_comparison(entries,'ppo_37120','ppo_26112'),
            ranked_models=ranking,candidate=ranking[0],
            limitation='24 fixed-suite episodes per model; repeated validation, not unseen testing or proof of convergence. No automatic deployment or training.')
        write_json_atomic(a.output/'comparison.json',result)
        keys=['model','episodes','successes','success_rate','stationary_rate','successful_offset_m','successful_sim_seconds','reward']
        with (a.output/'comparison.csv').open('w',newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=keys);out.writeheader()
            for n,s in summary.items():out.writerow(dict(model=n,**{k:s[k] for k in keys[1:]}))
        state.update(status='complete',comparison=result)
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
