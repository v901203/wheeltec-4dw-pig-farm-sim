#!/usr/bin/env python3
"""Frozen, deterministic closed-loop evaluation for all four paper arms."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
from paper_abcd_env import PaperEnv
from phase_junction_bc import digest
from progress_io import write_json_atomic
from rough_demo_common import Case


def evaluate(anchor,bc,ppo,cases,output):
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    model=None
    if ppo is not None:
        meta=json.loads(ppo.with_name('training.json').read_text())
        if meta['paper_bc_sha256']!=digest(bc) or digest(ppo)!=meta['model_sha256']:
            raise ValueError('PPO/BC checkpoint mismatch')
        model=PPO.load(ppo,device='cpu')
    writer=SummaryWriter(str(output/'tensorboard'));env=None;rows=[]
    result=dict(complete=False,bc_sha256=digest(bc),ppo_sha256=None if ppo is None else digest(ppo),
        cases=[asdict(c) for c in cases],episodes=rows,
        split=cases[0].split,policy='frozen deterministic inference',steps=0 if model is None else model.num_timesteps)
    def save():write_json_atomic(output/'evaluation.json',result)
    save()
    try:
        env=PaperEnv(anchor,bc,output/'rollout',cases=cases)
        for i,case in enumerate(cases):
            print('START',case.task,case.seed,flush=True)
            obs,_=env.reset();records=[];rewards=[];latencies=[];done=truncated=False
            while not(done or truncated):
                n=len(env.bc.inference_ms);start=time.perf_counter()
                action=np.zeros(2,np.float32) if model is None else model.predict(obs,deterministic=True)[0]
                policy_ms=(time.perf_counter()-start)*1000
                if not np.isfinite(action).all():raise RuntimeError('Nonfinite evaluation action')
                obs,reward,done,truncated,info=env.step(action)
                latencies.append(policy_ms+sum(env.bc.inference_ms[n:]))
                records.append(info);rewards.append(float(reward))
            pose=info['world_pose_privileged']
            row=dict(case=asdict(case),success=info['success'],reason=info['reason'],
                final_stationary=info['final_stationary'],steps=len(records),
                motion_sim_seconds=.2*len(records),reward=sum(rewards),
                exit_offset_m=abs(pose[1]-case.junction_y) if case.task.endswith('ENTER') else abs(pose[0]),
                inference_per_step_mean_ms=float(np.mean(latencies)),
                inference_per_step_p95_ms=float(np.percentile(latencies,95)),
                **{k+'_fraction':float(np.mean([r[k] for r in records]))
                   for k in ('projection','blocked','fsm_correction')})
            rows.append(row);save()
            for key in ('success','final_stationary','motion_sim_seconds','reward','exit_offset_m','inference_per_step_mean_ms'):
                writer.add_scalar('cases/'+key,float(row[key]),i+1)
            writer.flush();print('END',json.dumps(row),flush=True)
        result['summary']={key:float(np.mean([r[key] for r in rows])) for key in
            ('success','final_stationary','exit_offset_m','motion_sim_seconds','reward',
             'projection_fraction','blocked_fraction','fsm_correction_fraction','inference_per_step_mean_ms')}
        result['complete']=True;save()
        for k,v in result['summary'].items():writer.add_scalar('summary/'+k,v,result['steps'])
        return result
    finally:
        writer.flush();writer.close()
        if env is not None:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anchor',type=Path,required=True);p.add_argument('--bc',type=Path,required=True)
    p.add_argument('--ppo',type=Path);p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cases=[Case(**c) for c in json.loads(a.cases.read_text())]
    evaluate(a.anchor,a.bc,a.ppo,cases,a.output)
