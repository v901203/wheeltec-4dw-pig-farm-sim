#!/usr/bin/env python3
"""Fixed validation-only suite for continued PPO; no gradient updates."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
from residual_phase_env import ResidualPhaseEnv
from rough_demo_common import Case, TASKS
from train_residual_phase import validate_parent


def validation_cases():
    return [Case(task,21200000+4*j+i,'validation','continued_fixed_validation',
                 (-6.18,0.,6.18)[(i+j)%3],(.04 if j==0 else -.04),
                 (.07 if j==0 else -.07),.3)
            for j in range(2) for i,task in enumerate(TASKS)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--ppo',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    meta=validate_parent(a.ppo,a.bc);a.output.mkdir(parents=True,exist_ok=False)
    writer=SummaryWriter(str(a.output/'tensorboard'))
    plan=validation_cases();rows=[]
    result=dict(split='validation',steps=meta['steps'],checkpoint=str(a.ppo.resolve()),
                bc_sha256=meta['bc_sha256'],plan=[asdict(c) for c in plan],episodes=rows,complete=False)
    path=a.output/'validation.json'
    def save():path.write_text(json.dumps(result,indent=2)+'\n')
    save();model=PPO.load(a.ppo,device='cpu');env=None
    try:
        env=ResidualPhaseEnv(a.bc,a.output/'rollout',cases=plan)
        for case in plan:
            print('VALIDATE',meta['steps'],case.task,case.seed,flush=True)
            obs,_=env.reset();infos=[];rewards=[]
            done=truncated=False
            while not(done or truncated):
                obs,reward,done,truncated,info=env.step(model.predict(obs,deterministic=True)[0])
                infos.append(info);rewards.append(float(reward))
            pose=info['world_pose_privileged']
            offset=abs(pose[1]-case.junction_y) if case.task.endswith('ENTER') else abs(pose[0])
            rows.append(dict(case=asdict(case),success=info['success'],reason=info['reason'],
                final_stationary=info['final_stationary'],steps=len(infos),reward=sum(rewards),
                exit_offset_m=offset,projection_fraction=float(np.mean([i['projection'] for i in infos])),
                fsm_fraction=float(np.mean([i['fsm_correction'] for i in infos])),
                blocked_fraction=float(np.mean([i['blocked'] for i in infos]))))
            save();writer.add_scalar('validation/progress_cases',len(rows),meta['steps']);writer.flush()
            print('RESULT',rows[-1],flush=True)
        result['summary']=dict(success_rate=float(np.mean([r['success'] for r in rows])),
            mean_exit_offset_m=float(np.mean([r['exit_offset_m'] for r in rows])),
            mean_reward=float(np.mean([r['reward'] for r in rows])),
            final_stationary_rate=float(np.mean([r['final_stationary'] for r in rows])),
            projection_fraction=float(np.mean([r['projection_fraction'] for r in rows])),
            fsm_fraction=float(np.mean([r['fsm_fraction'] for r in rows])),
            blocked_fraction=float(np.mean([r['blocked_fraction'] for r in rows])))
        for key,value in result['summary'].items():writer.add_scalar('validation/'+key,value,meta['steps'])
        result.update(complete=True,finished_wall_time=time.time());save()
    finally:
        writer.flush();writer.close()
        if env is not None:env.close()


if __name__=='__main__':main()
