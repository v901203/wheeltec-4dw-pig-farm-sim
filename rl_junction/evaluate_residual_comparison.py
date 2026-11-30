#!/usr/bin/env python3
"""BC-only / PPO validation, with finite-episode critic diagnostics."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
from residual_phase_env import ResidualPhaseEnv
from evaluate_residual_validation import validation_cases
from train_residual_phase import validate_parent
from critic_diagnostics import grouped_metrics,discounted_returns,value_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--ppo',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=('bc','ppo'),required=True)
    a=p.parse_args();meta=validate_parent(a.ppo,a.bc);a.output.mkdir(parents=True,exist_ok=False)
    writer=SummaryWriter(str(a.output/'tensorboard'));rows=[];env=None
    result=dict(mode=a.mode,steps=meta['steps'],bc_sha256=meta['bc_sha256'],
                checkpoint=str(a.ppo.resolve()),plan=[asdict(c) for c in validation_cases()],episodes=rows,complete=False)
    path=a.output/'evaluation.json'
    def save():path.write_text(json.dumps(result,indent=2)+'\n')
    save();model=PPO.load(a.ppo,device='cpu');torch.set_num_threads(1)
    targets=[];predictions=[];tasks=[];phases=[];outcomes=[]
    try:
        if 'critic_mode' in meta:
            from fresh_critic import FreshCriticEnv
            env=FreshCriticEnv(a.bc,a.output/'rollout',cases=validation_cases(),critic_mode=meta['critic_mode'])
        else:
            env=ResidualPhaseEnv(a.bc,a.output/'rollout',cases=validation_cases())
        for case in validation_cases():
            obs,_=env.reset();records=[];done=truncated=False
            print('START',a.mode,case.task,case.seed,flush=True)
            while not(done or truncated):
                # For BC mode this value prediction is a counterfactual critic
                # diagnostic; it is never used for action selection.
                with torch.no_grad():
                    tensors=model.policy.obs_to_tensor(obs)[0]
                    value=float(model.policy.predict_values(tensors).cpu().item())
                action=np.zeros(2,np.float32) if a.mode=='bc' else model.predict(obs,deterministic=True)[0]
                obs,reward,done,truncated,info=env.step(action)
                records.append(dict(value=value,reward=float(reward),**info))
            pose=info['world_pose_privileged']
            row=dict(case=asdict(case),success=info['success'],reason=info['reason'],
                final_stationary=info['final_stationary'],steps=len(records),motion_sim_seconds=.2*len(records),
                reward=sum(r['reward'] for r in records),
                exit_offset_m=abs(pose[1]-case.junction_y) if case.task.endswith('ENTER') else abs(pose[0]),
                projection_fraction=float(np.mean([r['projection'] for r in records])),
                fsm_fraction=float(np.mean([r['fsm_correction'] for r in records])),
                blocked_fraction=float(np.mean([r['blocked'] for r in records])))
            # Complete terminated episodes: actual discounted reward, no critic
            # bootstrap. Truncated episodes are excluded from this diagnostic.
            if done:
                target=discounted_returns([r['reward'] for r in records],model.gamma)
                row['critic']=value_metrics(target,[r['value'] for r in records])
                targets.extend(target);predictions.extend(r['value'] for r in records)
                tasks.extend([case.task]*len(records));phases.extend(r['phase'] for r in records)
                outcomes.extend(['success' if info['success'] else 'failure']*len(records))
            else:target=np.full(len(records),np.nan)
            row['trace']=f'case_{case.seed}.npz'
            np.savez_compressed(a.output/row['trace'],returns=target,values=[r['value'] for r in records],
                rewards=[r['reward'] for r in records],phases=[r['phase'] for r in records],terminated=done,truncated=truncated)
            rows.append(row);save();print('END',row,flush=True)
        result['summary']={key:float(np.mean([r[key] for r in rows])) for key in
            ('success','final_stationary','motion_sim_seconds','reward','exit_offset_m',
             'projection_fraction','fsm_fraction','blocked_fraction')}
        result['critic_target_type']='finite_terminated_episode_discounted_rewards_no_bootstrap'
        result['critic_interpretation']='on-policy deterministic PPO' if a.mode=='ppo' else 'counterfactual PPO critic on BC-only trajectories'
        result['critic']=grouped_metrics(targets,predictions,tasks,phases) if targets else {}
        for outcome in set(outcomes):
            mask=np.asarray(outcomes)==outcome
            result['critic']['outcome/'+outcome]=value_metrics(np.asarray(targets)[mask],np.asarray(predictions)[mask])
        for key,value in result['summary'].items():writer.add_scalar('comparison/'+a.mode+'/'+key,value,meta['steps'])
        for group,values in result['critic'].items():
            for key,value in values.items():
                if value is not None:writer.add_scalar('critic_validation/'+group+'/'+key,float(value),meta['steps'])
        result['complete']=True;save()
    finally:
        writer.flush();writer.close()
        if env is not None:env.close()


if __name__=='__main__':main()
