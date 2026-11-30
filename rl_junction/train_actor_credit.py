#!/usr/bin/env python3
"""Bounded pilot of the explicit actor-credit revision; logs before learning."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import signal
import numpy as np
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from torch.utils.tensorboard import SummaryWriter
from actor_credit import CreditEnv, CreditPolicy
from paper_abcd_env import PaperEnv
from paper_abcd_train import PPORecords
from train_residual_diagnostics import DiagnosticPPO, Labels
from train_residual_phase import SafetyMetrics
from progress_io import write_json_atomic
from phase_junction_bc import digest
from rough_demo_common import Case


def train(anchor, bc, parent, cases, seed, output, steps=512, objective=False, pilot=True):
    if steps < 256 or steps % 256:
        raise ValueError('Use complete 256-step rollouts')
    meta = json.loads(parent.with_name('training.json').read_text())
    if digest(parent) != meta['model_sha256'] or digest(bc) != meta['paper_bc_sha256']:
        raise ValueError('Parent or BC hash mismatch')
    if meta['architecture'] != 'mlp':
        raise ValueError('Pilot is C only')
    torch.set_num_threads(1); output.mkdir(parents=True, exist_ok=False)
    writer = SummaryWriter(str(output/'critic_tensorboard'))
    details = (output/'critic.jsonl').open('w', buffering=1)
    env = None; model = None
    previous = {s:signal.signal(s, lambda *_:(_ for _ in ()).throw(InterruptedError('Training interrupted')))
                for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        # Mask-only trials use exactly the original environment implementation;
        # extra reward diagnostics must not confound a likelihood-only ablation.
        raw = (CreditEnv(anchor, bc, output/'rollout', seed, cases=cases, objective=True)
               if objective else PaperEnv(anchor, bc, output/'rollout', seed, cases=cases))
        env = Monitor(raw, str(output/'episodes'))
        model = DiagnosticPPO.load(parent, env=env, device='cpu', force_reset=True,
                                   custom_objects=dict(policy_class=CreditPolicy))
        raw.episode = meta['case_cursor']; model.set_random_seed(seed)
        metadata = dict(meta, schema='actor_credit_ppo_v1', complete=False, starting_steps=model.num_timesteps, resume=str(parent.resolve()),
            parent_sha256=digest(parent), actor_credit_version='v1',
            objective='causal_exit_alignment_and_incremental_projection' if objective else 'legacy_reward_mask_only',
            environment='CreditEnv' if objective else 'PaperEnv (identical to original arm)',
            pilot=pilot, case_plan=[asdict(c) for c in cases],
            policy_credit='No likelihood/entropy or sampled control for unowned dimensions or turn translation',
            source_sha256=digest(Path(__file__)), actor_credit_sha256=digest(Path(__file__).with_name('actor_credit.py')))
        write_json_atomic(output/'training.json', metadata)
        model.diagnostic_output = output/'critic_arrays'; model.diagnostic_output.mkdir()
        model.diagnostic_writer = writer; model.diagnostic_log = details
        model.set_logger(configure(str(output/'metrics'), ['stdout','csv','json','tensorboard']))
        records = PPORecords(output, metadata)
        records.init_callback(model); records.save(output/'initial', complete=True)
        model.learn(steps, reset_num_timesteps=False, callback=[Labels(),SafetyMetrics(),records])
        model.logger.dump(model.num_timesteps); records.save(output/'final', complete=True)
        write_json_atomic(output/'progress.json', dict(status='complete', steps=model.num_timesteps))
        return output/'final/residual_ppo.zip'
    finally:
        writer.flush(); writer.close(); details.close()
        if model is not None and getattr(model, '_logger', None):
            model.logger.close()
        if env is not None:
            env.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('anchor','bc','parent','cases','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',type=int,default=22);p.add_argument('--steps',type=int,default=512)
    p.add_argument('--controlled-study',action='store_true',help='Label a preregistered controlled continuation rather than an integration pilot')
    variant=p.add_mutually_exclusive_group()
    variant.add_argument('--mask-only',dest='objective',action='store_false')
    variant.add_argument('--experimental-exit-objective',dest='objective',action='store_true')
    p.set_defaults(objective=False);a=p.parse_args()
    cases=[Case(**c) for c in json.loads(a.cases.read_text())[str(a.seed)]]
    train(a.anchor,a.bc,a.parent,cases,a.seed,a.output,a.steps,a.objective,not a.controlled_study)
