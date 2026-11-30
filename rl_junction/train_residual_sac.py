#!/usr/bin/env python3
"""Small standalone SAC test with live TensorBoard and replay checkpoints."""
import argparse
import json
from pathlib import Path
import signal
import math
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure,TensorBoardOutputFormat
from stable_baselines3.common.monitor import Monitor
from phase_junction_bc import digest
from progress_io import write_json_atomic
from residual_phase_env import RESIDUAL_LIMIT
from sac_residual import CheckedSACEnv, make_model
from train_residual_phase import SafetyMetrics


def save_checkpoint(model, folder, metadata, complete=False):
    if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
        raise RuntimeError('Nonfinite SAC parameters; refusing checkpoint')
    folder.mkdir(parents=True, exist_ok=False)
    model.save(folder/'residual_sac')
    model.save_replay_buffer(folder/'replay_buffer.pkl')
    write_json_atomic(folder/'training.json', dict(metadata, steps=model.num_timesteps,
        updates=model._n_updates, complete=complete, checkpoint_kind='optimizer_boundary',
        replay_buffer_saved=True,model_sha256=digest(folder/'residual_sac.zip'),
        replay_sha256=digest(folder/'replay_buffer.pkl')))


def validate_sac_checkpoint(checkpoint,bc,variant='stabilized'):
    checkpoint=Path(checkpoint)
    metadata=json.loads(checkpoint.with_name('training.json').read_text())
    if metadata.get('variant')!=variant or metadata.get('bc_sha256')!=digest(bc):
        raise ValueError('SAC variant or frozen BC mismatch')
    if not metadata.get('complete') and metadata.get('checkpoint_kind')!='optimizer_boundary':
        raise ValueError('SAC checkpoint is not an optimizer boundary')
    if metadata.get('residual_limits')!=RESIDUAL_LIMIT.tolist():raise ValueError('SAC residual limits changed')
    for name,key in [('residual_sac.zip','model_sha256'),('replay_buffer.pkl','replay_sha256')]:
        path=checkpoint.with_name(name)
        if not path.is_file():raise ValueError('Missing SAC model/replay file: '+str(path))
        if key in metadata and digest(path)!=metadata[key]:raise ValueError('Corrupt SAC checkpoint: '+str(path))
    return metadata


class Records(BaseCallback):
    def __init__(self, output, metadata):
        super().__init__(); self.output=output; self.metadata=metadata

    def _on_rollout_start(self):
        # Off-policy callback runs BEFORE collection, after the previous SAC update.
        step=self.model.num_timesteps
        if step and step % 128 == 0:
            save_checkpoint(self.model, self.output/'checkpoints'/f'step_{step:06d}', self.metadata)
        if step and step%32==0 and self.metadata.get('variant')=='stabilized':
            from stabilized_residual_sac import policy_diagnostics
            values=policy_diagnostics(self.model)
            for key,value in values.items():self.logger.record('actor_diagnostics/'+key,value)
            with (self.output/'actor_diagnostics.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(steps=step,**values))+'\n')
            self.logger.dump(step)

    def _on_step(self):
        if self.num_timesteps % 32 == 0:
            self.logger.record('time/total_timesteps',self.num_timesteps)
            self.logger.record('replay/size',self.model.replay_buffer.size())
            self.logger.dump(self.num_timesteps)
            write_json_atomic(self.output/'progress.json',dict(status='training',
                steps=self.num_timesteps,updates=self.model._n_updates))
        return True


def train(bc, output, steps=512, seed=20261123, env_factory=CheckedSACEnv,variant='legacy',resume=None,shared_tensorboard=None,refine=False):
    if steps < 128 or steps % 128:raise ValueError('Use a positive multiple of 128, at least 128')
    if variant not in ('legacy','stabilized'):raise ValueError('Unknown SAC variant')
    if variant=='stabilized' and steps<512 and resume is None:raise ValueError('Stabilized smoke test needs at least 512 steps for delayed actor updates')
    parent=validate_sac_checkpoint(resume,bc,variant) if resume else None
    if refine and (parent is None or variant!='stabilized'):
        raise ValueError('Refinement requires a stabilized SAC checkpoint')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    metadata=dict(algorithm='SAC',bc_sha256=digest(bc),seed=seed,requested_steps=steps,
        variant=variant,
        residual_limits=RESIDUAL_LIMIT.tolist(),critic_mode='fresh',
        architecture='MLP actor [64,64]; twin Q [64,64]; Tanh; no LSTM',
        warmup='64 transitions; small-noise zero-centred policy, not uniform actions',
        entropy_coefficient=.001,learning_rate=.0001,replay_capacity=4096,
        actor_initialization='new zero-mean residual; frozen BC reused; no PPO weight transfer',
        safety='unchanged BC/FSM, projection, LiDAR guard, pure-rotation contract',
        replay_action='normalized requested residual; supervisor is part of unchanged environment',
        complete=False)
    metadata['starting_steps']=parent['steps'] if parent else 0
    metadata['resume']=None if resume is None else str(Path(resume).resolve())
    if variant=='stabilized':
        metadata.update(architecture='MLP [64,64] with LayerNorm+SiLU; twin Q; no LSTM',
            warmup='128 transitions before Q updates; actor starts at 256, every two Q updates',
            actor_learning_rate=.00003,train_freq=4,gradient_steps=1,anchor_coef=1.,
            actor_objective='SAC objective + mean squared deterministic normalized residual',
            actor_initialization='new zero-mean residual; saturated legacy SAC not resumed')
    if refine:
        metadata.update(refinement=True, actor_learning_rate=1e-5,
            exploration_anchor_coef=.01, exploration_log_std_target=-2.3,
            actor_initialization='resume actor, Q, targets, replay and optimizer moments',
            refinement_reason='Test exploration regularization and smaller actor updates; reward and guards unchanged')
    snapshot=output/'source_snapshot';snapshot.mkdir()
    metadata['sources']={}
    for name in ('sac_residual.py','stabilized_residual_sac.py','train_residual_sac.py','residual_phase_env.py','fresh_critic.py'):
        f=Path(__file__).parent/name
        (snapshot/name).write_bytes(f.read_bytes());metadata['sources'][name]=digest(f)
    write_json_atomic(output/'training.json',metadata)
    raw=env_factory(bc,output/'rollout',seed,critic_mode='fresh')
    env=Monitor(raw,str(output/'episodes'));model=None
    def interrupt(*_):raise KeyboardInterrupt('SAC interrupted; retain optimizer-boundary checkpoints')
    handlers={s:signal.signal(s,interrupt) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        if resume:
            if variant=='stabilized':
                from stabilized_residual_sac import StabilizedResidualSAC
                cls=StabilizedResidualSAC
            else:
                from sac_residual import ResidualSAC
                cls=ResidualSAC
            model=cls.load(resume,env=env,device='cpu')
            model.load_replay_buffer(Path(resume).with_name('replay_buffer.pkl'))
            if model.num_timesteps!=parent['steps'] or model._n_updates!=parent['updates']:
                raise ValueError('SAC checkpoint counters disagree')
            if model.replay_buffer.size()!=min(parent['steps'],model.buffer_size):
                raise ValueError('SAC replay buffer size disagrees with step count')
            model.set_random_seed(seed)
        elif variant=='stabilized':
            from stabilized_residual_sac import make_stabilized_model
            model=make_stabilized_model(env,seed)
        else:model=make_model(env,seed)
        if refine:
            model.actor_learning_rate=1e-5
            model.exploration_anchor_coef=.01
            for group in model.actor.optimizer.param_groups:group['lr']=model.actor_learning_rate
        model.set_logger(configure(str(output/'metrics'),['stdout','csv','json','tensorboard']))
        if shared_tensorboard:model.logger.output_formats.append(TensorBoardOutputFormat(str(Path(shared_tensorboard)/'training')))
        model.learn(steps,reset_num_timesteps=resume is None,callback=[SafetyMetrics(),Records(output,metadata)],log_interval=1)
        for key in ('train/actor_loss','train/critic_loss'):
            if not math.isfinite(float(model.logger.name_to_value.get(key,float('nan')))):
                raise RuntimeError('Missing or nonfinite SAC loss: '+key)
        model.logger.dump(model.num_timesteps)
        if variant=='stabilized':
            from stabilized_residual_sac import policy_diagnostics
            values=policy_diagnostics(model)
            for key,value in values.items():model.logger.record('actor_diagnostics/'+key,value)
            model.logger.dump(model.num_timesteps)
            write_json_atomic(output/'actor_diagnostics_final.json',dict(steps=model.num_timesteps,**values))
        save_checkpoint(model,output/'final',metadata,complete=True)
        write_json_atomic(output/'training.json',dict(metadata,steps=model.num_timesteps,
            updates=model._n_updates,complete=True,checkpoint=str((output/'final/residual_sac.zip').resolve())))
        write_json_atomic(output/'progress.json',dict(status='complete',steps=model.num_timesteps,updates=model._n_updates))
        return output/'final/residual_sac.zip'
    finally:
        if model is not None and getattr(model,'_logger',None):model.logger.close()
        env.close()
        for s,h in handlers.items():signal.signal(s,h)
        if digest(bc)!=metadata['bc_sha256']:raise RuntimeError('Frozen BC changed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=512);p.add_argument('--seed',type=int,default=20261123)
    p.add_argument('--variant',choices=('legacy','stabilized'),default='legacy')
    p.add_argument('--resume',type=Path);p.add_argument('--shared-tensorboard',type=Path)
    p.add_argument('--refine',action='store_true')
    a=p.parse_args()
    factory=CheckedSACEnv
    if a.refine:
        from diagnostic_sac_env import DiagnosticSACEnv
        factory=DiagnosticSACEnv
    train(a.bc,a.output,a.steps,a.seed,env_factory=factory,variant=a.variant,resume=a.resume,shared_tensorboard=a.shared_tensorboard,refine=a.refine)
