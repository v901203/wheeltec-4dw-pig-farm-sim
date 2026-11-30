#!/usr/bin/env python3
"""Matched cached/fresh critic experiment with identical initial actor/optimizer."""
import argparse
import json
import signal
from pathlib import Path
import torch
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure,TensorBoardOutputFormat
from fresh_critic import FreshCriticEnv, migrate_parent, reset_critic_optimizer
from train_residual_diagnostics import DiagnosticPPO, Labels
from train_residual_phase import validate_parent, SafetyMetrics, BoundaryCheckpoints
from residual_phase_env import RESIDUAL_LIMIT
from phase_junction_bc import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc', type=Path, required=True)
    p.add_argument('--resume', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--critic-mode', choices=('cached', 'fresh'), required=True)
    p.add_argument('--seed', type=int, default=44)
    p.add_argument('--steps', type=int, default=2048)
    p.add_argument('--reset-critic-optimizer', action='store_true',
                   help='Clear critic moments in both matched arms; preserve actor moments')
    p.add_argument('--shared-tensorboard',type=Path,
                   help='Append continuous global-step training/critic curves across chunks')
    a = p.parse_args()
    if a.steps < 256 or a.steps % 256:
        p.error('Step budget must be a positive multiple of 256')
    parent = validate_parent(a.resume, a.bc)
    a.output.mkdir(parents=True, exist_ok=False)
    snapshot = a.output/'source_snapshot'; snapshot.mkdir()
    sources = {}
    for name in ('fresh_critic.py', 'train_fresh_critic.py', 'train_residual_diagnostics.py',
                 'critic_diagnostics.py', 'residual_phase_env.py', 'train_residual_phase.py'):
        source = Path(__file__).parent/name
        (snapshot/name).write_bytes(source.read_bytes()); sources[name] = digest(source)
    torch.set_num_threads(1)
    raw = FreshCriticEnv(a.bc, a.output/'rollout', a.seed, critic_mode=a.critic_mode)
    env = Monitor(raw, str(a.output/'episodes'))
    writer = SummaryWriter(str(a.shared_tensorboard/'critic' if a.shared_tensorboard else a.output/'critic_tensorboard'))
    details = (a.output/'critic.jsonl').open('w', buffering=1)
    model = None
    def interrupt(*_): raise KeyboardInterrupt('Training interrupted; retaining optimizer-boundary checkpoints')
    handlers={sig:signal.signal(sig,interrupt) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
        model = migrate_parent(a.resume, env, a.seed, algorithm=DiagnosticPPO)
        if model.num_timesteps != parent['steps']:
            raise ValueError('Parent checkpoint step mismatch')
        if a.reset_critic_optimizer: reset_critic_optimizer(model)
        model.diagnostic_output = a.output/'critic_arrays'; model.diagnostic_output.mkdir()
        model.diagnostic_writer = writer; model.diagnostic_log = details
        model.set_logger(configure(str(a.output/'metrics'), ['stdout', 'csv', 'json', 'tensorboard']))
        if a.shared_tensorboard:
            model.logger.output_formats.append(TensorBoardOutputFormat(str(a.shared_tensorboard/'training')))
        start = model.num_timesteps
        metadata = dict(starting_steps=start, bc_sha256=raw.bc_hash,
            residual_limits=RESIDUAL_LIMIT.tolist(), seed=a.seed, rollout_steps=256,
            critic_mode=a.critic_mode, sources=sources, complete=False,
            critic_optimizer_reset=a.reset_critic_optimizer,
            shared_tensorboard=None if a.shared_tensorboard is None else str(a.shared_tensorboard.resolve()),
            resume=dict(path=str(a.resume.resolve()), sha256=digest(a.resume)),
            actor_contract='Original cached history; identical initial weights and optimizer',
            critic_contract='Current causal controller history' if a.critic_mode=='fresh' else 'Original cached actor history')
        (a.output/'training.json').write_text(json.dumps(metadata, indent=2)+'\n')
        model.learn(a.steps, reset_num_timesteps=False,
                    callback=[Labels(), SafetyMetrics(), BoundaryCheckpoints(a.output, metadata)])
        model.logger.dump(step=model.num_timesteps)
        model.save(a.output/'residual_ppo')
        metadata.update(steps=model.num_timesteps, additional_steps=model.num_timesteps-start, complete=True)
        (a.output/'training.json').write_text(json.dumps(metadata, indent=2)+'\n')
    finally:
        writer.flush(); writer.close(); details.close()
        if model is not None and getattr(model, '_logger', None):
            model.logger.close()
        env.close()
        for sig,handler in handlers.items():signal.signal(sig,handler)


if __name__ == '__main__':
    main()
