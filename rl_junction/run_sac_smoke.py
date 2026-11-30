#!/usr/bin/env python3
"""Isolated 512-step BC+SAC pipeline followed by four-case BC/SAC validation."""
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from evaluate_residual_validation import validation_cases
from phase_junction_bc import digest
from progress_io import read_json_retry,write_json_atomic
from residual_scene import ExperimentScene
from sac_residual import CheckedSACEnv,ResidualSAC


def evaluate(bc, checkpoint, output, mode, steps,variant='legacy',plan=None):
    output.mkdir(parents=True,exist_ok=False)
    plan=validation_cases()[:4] if plan is None else plan
    rows=[];env=None
    result=dict(mode=mode,steps=steps,bc_sha256=digest(bc),complete=False,
        plan=[asdict(c) for c in plan],episodes=rows)
    writer=SummaryWriter(str(output/'tensorboard'))
    if variant=='stabilized':
        from stabilized_residual_sac import StabilizedResidualSAC
        model=StabilizedResidualSAC.load(checkpoint,device='cpu')
    else:model=ResidualSAC.load(checkpoint,device='cpu')
    torch.set_num_threads(1)
    def save():write_json_atomic(output/'evaluation.json',result)
    save()
    try:
        env=CheckedSACEnv(bc,output/'rollout',cases=plan,critic_mode='fresh')
        for index,case in enumerate(plan):
            print('START',mode,case.task,case.seed,flush=True)
            obs,_=env.reset();records=[];reward_sum=0.;done=truncated=False
            while not(done or truncated):
                action=np.zeros(2,np.float32) if mode=='bc' else model.predict(obs,deterministic=True)[0]
                if not np.isfinite(action).all():raise RuntimeError('Nonfinite SAC evaluation action')
                obs,reward,done,truncated,info=env.step(action)
                records.append(info);reward_sum+=float(reward)
            pose=info['world_pose_privileged']
            row=dict(case=asdict(case),success=info['success'],reason=info['reason'],
                final_stationary=info['final_stationary'],steps=len(records),
                motion_sim_seconds=.2*len(records),reward=reward_sum,
                exit_offset_m=abs(pose[1]-case.junction_y) if case.task.endswith('ENTER') else abs(pose[0]),
                **{key+'_fraction':float(np.mean([r[key] for r in records])) for key in ('projection','blocked','fsm_correction')})
            rows.append(row);save();print('END',mode,json.dumps(row),flush=True)
            for key in ('success','final_stationary','exit_offset_m','motion_sim_seconds'):
                writer.add_scalar('cases/'+key,float(row[key]),index+1)
            writer.flush()
        keys=('success','final_stationary','exit_offset_m','motion_sim_seconds','reward',
              'projection_fraction','blocked_fraction','fsm_correction_fraction')
        result['summary']={key:float(np.mean([r[key] for r in rows])) for key in keys}
        for key,value in result['summary'].items():writer.add_scalar('validation/'+key,value,steps)
        result['complete']=True;save()
        return result
    finally:
        writer.flush();writer.close()
        if env is not None:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=512)
    p.add_argument('--variant',choices=('legacy','stabilized'),default='legacy')
    a=p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Requires isolated domain47 / partition4wd_env_47')
    if a.steps<128 or a.steps%128:p.error('steps must be a positive multiple of 128')
    lock=open('/tmp/4wd_residual_training47.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(pid=os.getpid(),status='starting',started=time.time(),requested_steps=a.steps,
        variant=a.variant,
        bc_sha256=digest(a.bc),production_model_changed=False,
        limitation='Single-seed four-case smoke test; not convergence or proof SAC beats PPO.')
    def save():write_json_atomic(a.output/'progress.json',state)
    scene=ExperimentScene('logs/residual_phase/20261117');child=None
    def stop(*_):
        if child is not None and child.poll() is None:child.terminate()
        raise KeyboardInterrupt('Stop requested')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    save()
    try:
        for name in ('sac_residual.py','stabilized_residual_sac.py','train_residual_sac.py','run_sac_smoke.py'):
            folder=a.output/'source_snapshot';folder.mkdir(exist_ok=True)
            (folder/name).write_bytes((Path(__file__).parent/name).read_bytes())
        state['simulation']=scene.start('sac_smoke_train_'+str(time.time_ns()))
        state['status']='training';save()
        with (a.output/'training.console.log').open('w') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('train_residual_sac.py')),
                '--bc',str(a.bc.resolve()),'--output',str(a.output/'training'),'--steps',str(a.steps),'--variant',a.variant],
                stdout=log,stderr=subprocess.STDOUT)
            state['child_pid']=child.pid;save()
            try:code=child.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                raise RuntimeError('SAC training stage timeout')
        if code:raise RuntimeError('SAC trainer failed; see training.console.log')
        meta=read_json_retry(a.output/'training/training.json')
        if not meta['complete'] or meta['updates']<=0:raise RuntimeError('No completed SAC updates')
        checkpoint=Path(meta['checkpoint']);state['checkpoint']=str(checkpoint);state['updates']=meta['updates']
        results={}
        for mode in ('bc','sac'):
            state.update(status='validation',mode=mode);save()
            state['simulation']=scene.start('sac_smoke_'+mode+'_'+str(time.time_ns()));save()
            results[mode]=evaluate(a.bc,checkpoint,a.output/('validation_'+mode),mode,a.steps,a.variant)
        baseline=results['bc']['summary'];candidate=results['sac']['summary']
        report=dict(bc=baseline,sac=candidate,
            success_delta=candidate['success']-baseline['success'],
            exit_offset_delta_m=candidate['exit_offset_m']-baseline['exit_offset_m'],
            sim_time_delta_s=candidate['motion_sim_seconds']-baseline['motion_sim_seconds'],
            finite_and_residual_contract_checks_passed=True,
            smoke_gate_passed=candidate['success']==1. and candidate['final_stationary']==1.,
            limitation=state['limitation'],checkpoint=str(checkpoint))
        if a.variant=='stabilized':
            diagnostics=read_json_retry(a.output/'training/actor_diagnostics_final.json')
            report['actor_diagnostics']=diagnostics
            report['smoke_gate_passed']=report['smoke_gate_passed'] and diagnostics['near_limit_fraction']<.05
        write_json_atomic(a.output/'comparison.json',report)
        state.update(status='complete',result=report)
    except BaseException as exc:
        state.update(status='stopped' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc));raise
    finally:
        state['finished']=time.time();save()
        subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control',
            '--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean',
            '--timeout','2000','--req','pause: true'],capture_output=True,timeout=5)
        lock.close()


if __name__=='__main__':main()
