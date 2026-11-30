#!/usr/bin/env python3
"""Bounded baseline/fix regression in Gazebo; frozen actor, no fitting."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
from bounded_alignment import AlignmentResidualEnv
from fresh_critic import FreshCriticEnv
from collect_critic_recovery import recovery_plan
from residual_scene import ExperimentScene
from phase_junction_bc import digest
from progress_io import write_json_atomic


def json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,set):return sorted(value)
    raise TypeError(type(value).__name__)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--ppo',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Isolated domain 47 required')
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    model=PPO.load(a.ppo,device='cpu');cases=[recovery_plan()[i] for i in (21,1)]
    state=dict(status='starting',complete=False,pid=os.getpid(),started=time.time(),episodes=[],
        bc_sha256=digest(a.bc),ppo_sha256=digest(a.ppo),
        limitation='Four-case regression only. WorldControl seed requested, bitwise physics repeatability not assumed. Bounded alignment is experimental; angular braking assumption 0.6 rad/s^2 requires hardware validation before deployment.')
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    for name in ('test_alignment_gazebo.py','bounded_alignment.py','residual_phase_env.py','fresh_critic.py'):
        source=Path(__file__).parent/name;(snapshot/name).write_bytes(source.read_bytes())
    def save():write_json_atomic(a.output/'evaluation.json',state)
    save();lock=open('/tmp/4wd_residual_training47.lock','w');writer=SummaryWriter(str(a.output/'tensorboard'))
    env=None;owned=False
    def stop(*_):raise InterruptedError('Regression stopped or exceeded 30-minute budget')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(1800)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);owned=True
        scene=ExperimentScene('logs/residual_phase/20261117')
        for variant,cls in [('baseline',FreshCriticEnv),('bounded',AlignmentResidualEnv)]:
            state.update(status='running',variant=variant);save()
            state['simulation']=scene.start('alignment_'+variant+'_'+str(time.time_ns()),seed=31000020)
            env=cls(a.bc,a.output/variant/'rollout',cases=cases,critic_mode='fresh')
            for case in cases:
                obs,_=env.reset();done=truncated=False;rows=[];path=a.output/(variant+'_'+str(case.seed)+'.jsonl')
                state['case_seed']=case.seed;save()
                with path.open('w',buffering=1) as trace:
                    while not(done or truncated):
                        command=env.command.copy()
                        obs,reward,done,truncated,info=env.step(model.predict(obs,deterministic=True)[0])
                        row=dict(reward=float(reward),prepared_command=command.tolist(),**info,
                            obstacle=env.c.obstacle,diagnostics=dict(env.c.diagnostics),
                            execution_guard=getattr(env,'last_execution_guard',dict(mode='original')))
                        rows.append(row);trace.write(json.dumps(row,default=json_default)+'\n')
                last=rows[-1];pose=last['world_pose_privileged']
                result=dict(variant=variant,case=case.__dict__,success=last['success'],reason=last['reason'],
                    steps=len(rows),final_stationary=last['final_stationary'],
                    alignment_frames=sum(r['execution_guard']['mode']=='bounded_alignment' for r in rows),
                    held_frames=sum(r['obstacle'] is not None for r in rows),
                    exit_offset_m=abs(pose[0]),trace=path.name)
                state['episodes'].append(result);save();print(json.dumps(result),flush=True)
                for key in ('success','alignment_frames','held_frames','steps','exit_offset_m'):
                    writer.add_scalar('alignment_regression/'+variant+'/'+key,float(result[key]),len(state['episodes']))
                writer.flush()
            env.close();env=None
        state.update(status='complete',complete=True)
    except BaseException as exc:
        state.update(status='failed',error=str(exc));raise
    finally:
        signal.alarm(0)
        if env is not None:env.close()
        if owned:
            import subprocess
            try:subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control','--reqtype',
                'ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean','--timeout','2000','--req','pause: true'],capture_output=True,timeout=5)
            except subprocess.TimeoutExpired:pass
        state['finished']=time.time();save();writer.flush();writer.close();lock.close()


if __name__=='__main__':main()
