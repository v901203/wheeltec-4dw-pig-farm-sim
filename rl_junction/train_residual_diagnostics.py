#!/usr/bin/env python3
"""Separate rollout-length experiment; existing production trainer is unchanged."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from residual_phase_env import ResidualPhaseEnv,RESIDUAL_LIMIT
from train_residual_phase import validate_parent,SafetyMetrics,BoundaryCheckpoints
from phase_junction_bc import digest
from critic_diagnostics import grouped_metrics


class LabelledEnv(ResidualPhaseEnv):
    def step(self,action):
        task=self.case.task
        obs,reward,done,truncated,info=super().step(action)
        return obs,reward,done,truncated,dict(info,diagnostic_task=task)


class Labels(BaseCallback):
    def _on_rollout_start(self):self.rows=[]
    def _on_step(self):
        if len(self.locals['infos'])!=1:raise ValueError('Single-environment experiment required')
        info=self.locals['infos'][0]
        self.rows.append((info.get('diagnostic_task','UNKNOWN'),info.get('phase','UNKNOWN')))
        return True
    def _on_rollout_end(self):self.model.diagnostic_labels=list(self.rows)


class DiagnosticPPO(PPO):
    def _excluded_save_params(self):
        return super()._excluded_save_params()+['diagnostic_writer','diagnostic_log','diagnostic_labels','diagnostic_output']

    def train(self):
        buffer=self.rollout_buffer
        target=buffer.returns.reshape(-1).copy();before=buffer.values.reshape(-1).copy()
        labels=self.diagnostic_labels
        if len(labels)!=len(target):raise ValueError('Missing causal rollout labels')
        tasks,phases=zip(*labels)
        super().train()
        # Same observations and fixed GAE targets before/after this update.
        if isinstance(buffer.observations,dict):
            observations={key:value.reshape((-1,*self.observation_space[key].shape))
                          for key,value in buffer.observations.items()}
            tensors={key:torch.as_tensor(value,device=self.device) for key,value in observations.items()}
            saved_observations={'observations_'+key:value for key,value in observations.items()}
        else:
            observations=buffer.observations.reshape((-1,*self.observation_space.shape))
            tensors=torch.as_tensor(observations,device=self.device)
            saved_observations=dict(observations=observations)
        training=self.policy.training;self.policy.set_training_mode(False)
        with torch.no_grad():
            after=self.policy.predict_values(tensors).cpu().numpy().reshape(-1)
            features=self.policy.extract_features(tensors)
            vf_features=features[1] if isinstance(features,tuple) else features
            latent=self.policy.mlp_extractor.forward_critic(vf_features)
            network_metrics=dict(last_latent_abs_gt_099_fraction=float((latent.abs()>.99).float().mean()),
                last_latent_mean_variance=float(latent.var(dim=0,unbiased=False).mean()),
                value_prediction_std=float(np.std(after)))
        self.policy.set_training_mode(training)
        output=self.diagnostic_output;step=self.num_timesteps
        np.savez_compressed(output/f'update_{step:06d}.npz',returns=target,value_pre=before,value_post=after,
                            tasks=np.asarray(tasks),phases=np.asarray(phases),**saved_observations)
        for timing,predictions in [('pre',before),('post',after)]:
            groups=grouped_metrics(target,predictions,tasks,phases)
            self.diagnostic_log.write(json.dumps(dict(steps=step,timing=timing,target_type='GAE_bootstrapped_return',groups=groups))+'\n')
            for group,values in groups.items():
                for metric,value in values.items():
                    if value is not None:self.diagnostic_writer.add_scalar(f'critic/{timing}/{group}/{metric}',float(value),step)
        for metric,value in network_metrics.items():
            self.diagnostic_writer.add_scalar('critic/network/'+metric,value,step)
        self.diagnostic_log.write(json.dumps(dict(steps=step,network=network_metrics))+'\n')
        self.diagnostic_writer.flush()


def set_rollout_length(model,length):
    if length not in (64,256):raise ValueError('Only 64/256 comparison is supported')
    model.n_steps=length
    model.rollout_buffer=model.rollout_buffer_class(length,model.observation_space,model.action_space,
        device=model.device,gamma=model.gamma,gae_lambda=model.gae_lambda,n_envs=model.n_envs,
        **model.rollout_buffer_kwargs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--rollout',type=int,choices=(64,256),required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=2048)
    a=p.parse_args()
    if a.steps<256 or a.steps%256:p.error('Equal data budget must be a multiple of 256')
    parent=validate_parent(a.resume,a.bc);a.output.mkdir(parents=True,exist_ok=False)
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    sources={}
    for name in ('train_residual_diagnostics.py','critic_diagnostics.py','residual_phase_env.py','train_residual_phase.py'):
        source=Path(__file__).parent/name;(snapshot/name).write_bytes(source.read_bytes());sources[name]=digest(source)
    torch.set_num_threads(1);raw=LabelledEnv(a.bc,a.output/'rollout',a.seed)
    env=Monitor(raw,str(a.output/'episodes'));model=None
    writer=SummaryWriter(str(a.output/'critic_tensorboard'))
    details=(a.output/'critic.jsonl').open('w',buffering=1)
    try:
        model=DiagnosticPPO.load(a.resume,env=env,device='cpu',seed=a.seed,force_reset=True)
        if model.num_timesteps!=parent['steps']:raise ValueError('Parent step mismatch')
        set_rollout_length(model,a.rollout)
        model.diagnostic_output=a.output/'critic_arrays';model.diagnostic_output.mkdir()
        model.diagnostic_writer=writer;model.diagnostic_log=details
        model.set_logger(configure(str(a.output/'metrics'),['stdout','csv','json','tensorboard']))
        start=model.num_timesteps
        metadata=dict(bc_sha256=raw.bc_hash,residual_limits=RESIDUAL_LIMIT.tolist(),seed=a.seed,
                      starting_steps=start,sources=sources,rollout_steps=a.rollout)
        model.learn(a.steps,reset_num_timesteps=False,
                    callback=[Labels(),SafetyMetrics(),BoundaryCheckpoints(a.output,metadata)])
        model.logger.dump(step=model.num_timesteps)
        arrays=[]
        for path in sorted(model.diagnostic_output.glob('*.npz')):
            with np.load(path) as data:
                arrays.append({key:data[key].copy() for key in ('returns','value_pre','value_post','tasks','phases')})
        pooled={key:np.concatenate([r[key] for r in arrays]) for key in arrays[0]}
        summary={timing:grouped_metrics(pooled['returns'],pooled['value_'+timing],pooled['tasks'],pooled['phases'])
                 for timing in ('pre','post')}
        (a.output/'critic_summary.json').write_text(json.dumps(dict(target_type='pooled_training_GAE_returns',metrics=summary),indent=2)+'\n')
        # Diagnostic writer handles are runtime-only, never serialized in checkpoints.
        model.save(a.output/'residual_ppo',exclude=['diagnostic_writer','diagnostic_log','diagnostic_labels','diagnostic_output'])
        metadata.update(steps=model.num_timesteps,additional_steps=model.num_timesteps-start,complete=True,
            resume=dict(path=str(a.resume.resolve()),sha256=digest(a.resume)),
            note='Same frozen BC, parent weights/optimizer and data budget; only rollout length varies within each seed pair.')
        (a.output/'training.json').write_text(json.dumps(metadata,indent=2)+'\n')
    finally:
        writer.flush();writer.close();details.close()
        if model is not None and getattr(model,'_logger',None):model.logger.close()
        env.close()


if __name__=='__main__':main()
