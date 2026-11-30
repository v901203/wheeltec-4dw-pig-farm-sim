#!/usr/bin/env python3
"""Prospective BC/PPO workers; all metrics live, all test data withheld."""
import argparse
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import signal
import shutil
import time
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from torch.utils.tensorboard import SummaryWriter
from phase_junction_bc import load_sources,weighted_arrays,contract,digest,SCALE
from paper_abcd_models import bc_network,PaperActorCritic
from paper_abcd_env import PaperEnv
from train_residual_diagnostics import DiagnosticPPO,Labels
from train_residual_phase import SafetyMetrics
from progress_io import write_json_atomic
from rough_demo_common import Case
from residual_phase_env import RESIDUAL_LIMIT


def prepare(sources,output):
    output.mkdir(parents=True,exist_ok=False)
    groups,provenance=load_sources(sources)
    # Preserve the original demonstrations as well as the encoded frame arrays.
    for index,source in enumerate(sources):
        folder=output/'raw_sources'/str(index);folder.mkdir(parents=True)
        meta=json.loads((source/'dataset.json').read_text())
        for name in ('dataset.json','split_index.json','validation.json'):
            if (source/name).is_file():shutil.copy2(source/name,folder/name)
        for episode in meta['episodes']:
            if episode.get('file'):
                dest=folder/episode['file'];dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source/episode['file'],dest)
    arrays={}
    for split in ('train','validation'):
        x,y,w=weighted_arrays(groups[split]);w=w/w.mean()
        path=output/(split+'.npz');np.savez_compressed(path,x=x,y=y,w=w)
        arrays[split]=dict(path=str(path.resolve()),sha256=digest(path),frames=len(x))
    raw=np.concatenate([e['all_x'] for e in groups['train']])
    np.savez(output/'normalization.npz',mean=raw.mean(0),std=np.maximum(raw.std(0),.05))
    report=dict(schema='paper_abcd_dataset_v1',sources=provenance,arrays=arrays,
        normalization_sha256=digest(output/'normalization.npz'),
        normalization='Only training episodes; identical values for all architectures',
        runtime_contract=contract(),
        episodes={split:[{k:e[k] for k in ('task','seed','file','sha256')} for e in episodes]
                  for split,episodes in groups.items()},
        legacy_test='Previously used development episodes; excluded from formal test claims and training/selection',
        new_closed_loop_test='Sealed in experiment protocol; not loaded by BC/PPO training workers')
    write_json_atomic(output/'dataset.json',report)
    return report


def bc_train(data,architecture,seed,epochs,output):
    output.mkdir(parents=True,exist_ok=False)
    dataset=json.loads((data/'dataset.json').read_text())
    for split in ('train','validation'):
        if digest(data/(split+'.npz'))!=dataset['arrays'][split]['sha256']:raise ValueError('BC arrays changed')
    if digest(data/'normalization.npz')!=dataset['normalization_sha256']:raise ValueError('Normalization changed')
    tensors={}
    for split in ('train','validation'):
        with np.load(data/(split+'.npz')) as a:
            tensors[split]=tuple(torch.from_numpy(a[k].copy()) for k in ('x','y','w'))
    torch.set_num_threads(1);torch.manual_seed(seed);model=bc_network(architecture)
    with np.load(data/'normalization.npz') as a:
        model.mean.copy_(torch.from_numpy(a['mean']));model.std.copy_(torch.from_numpy(a['std']))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=1e-4)
    generator=torch.Generator().manual_seed(seed+100000)
    writer=SummaryWriter(str(output/'tensorboard'));start=time.monotonic()
    best=float('inf');best_epoch=0;batch_size=256
    def score(split):
        x,y,w=tensors[split];total=0.;absolute=torch.zeros(2)
        with torch.inference_mode():
            for i in range(0,len(x),batch_size):
                error=model(x[i:i+batch_size])-y[i:i+batch_size]
                total+=float((error.square().mean(-1)*w[i:i+batch_size]).sum())
                absolute+=(error.abs()*torch.from_numpy(SCALE)).sum(0)
        return dict(mse=total/float(w.sum()),linear_mae=float(absolute[0]/len(x)),angular_mae=float(absolute[1]/len(x)))
    try:
        with (output/'metrics.csv').open('w',newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=['epoch','train_mse','validation_mse','linear_mae','angular_mae','elapsed_seconds']);out.writeheader()
            x,y,w=tensors['train']
            for epoch in range(1,epochs+1):
                model.train();indices=torch.randperm(len(x),generator=generator)
                for batch in indices.split(batch_size):
                    error=model(x[batch])-y[batch]
                    loss=(error.square().mean(-1)*w[batch]).mean()
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite BC loss')
                    optimizer.zero_grad();loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                scheduler.step();model.eval();train_score=score('train');val=score('validation')
                if val['mse']<best:
                    best=val['mse'];best_epoch=epoch;torch.save(model.state_dict(),output/'model.pt')
                row=dict(epoch=epoch,train_mse=train_score['mse'],validation_mse=val['mse'],
                    linear_mae=val['linear_mae'],angular_mae=val['angular_mae'],elapsed_seconds=time.monotonic()-start)
                out.writerow(row);stream.flush()
                for k,v in row.items():
                    if k!='epoch':writer.add_scalar('bc/'+k,v,epoch)
                writer.flush();write_json_atomic(output/'progress.json',dict(status='training',**row))
            # Preserve the last optimizer state as well as validation-selected weights.
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),epoch=epochs,generator=generator.get_state()),output/'last_training_state.pt')
        report=dict(schema='paper_abcd_bc_v1',architecture=architecture,seed=seed,epochs=epochs,
            best_epoch=best_epoch,best_validation_mse=best,weights_sha256=digest(output/'model.pt'),
            runtime_contract=contract(),dataset_sha256=digest(data/'dataset.json'),
            parameter_count=sum(p.numel() for p in model.parameters()),
            structured_decoder='Identical learned feedback-gain decoder; only history encoder differs',
            history_frames=8,observation_size=168,test_used=False,
            optimizer='AdamW lr1e-3 weight_decay1e-4; cosine minimum1e-4; batch256; gradient_clip1',
            elapsed_seconds=time.monotonic()-start)
        write_json_atomic(output/'model.json',report)
        write_json_atomic(output/'progress.json',dict(status='complete',**report))
        return output/'model.pt'
    finally:writer.flush();writer.close()


class PPORecords(BaseCallback):
    def __init__(self,output,metadata):
        super().__init__();self.output=output;self.metadata=metadata

    def _on_step(self):
        if self.num_timesteps%32==0:
            write_json_atomic(self.output/'progress.json',dict(status='training',steps=self.num_timesteps))
        return True

    def save(self,folder,complete=False):
        folder.mkdir(parents=True,exist_ok=False)
        self.model.save(folder/'residual_ppo')
        raw=self.training_env.envs[0].unwrapped
        value=dict(self.metadata,steps=self.model.num_timesteps,complete=complete,
            checkpoint_kind='optimizer_boundary',case_cursor=raw.episode,
            model_sha256=digest(folder/'residual_ppo.zip'),updates=self.model._n_updates)
        write_json_atomic(folder/'training.json',value)

    def _on_rollout_start(self):
        # Only after an optimizer update; incomplete rollout data is never resumed.
        if self.model.num_timesteps>self.metadata['starting_steps']:
            self.save(self.output/'checkpoints'/f'step_{self.model.num_timesteps:06d}')


def ppo_train(anchor,bc,architecture,seed,cases,steps,output,resume=None):
    if steps<256 or steps%256:raise ValueError('PPO budgets must be multiples of 256')
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    raw=PaperEnv(anchor,bc,output/'rollout',seed,cases=cases)
    env=Monitor(raw,str(output/'episodes'));writer=SummaryWriter(str(output/'critic_tensorboard'))
    details=(output/'critic.jsonl').open('w',buffering=1);model=None
    previous={s:signal.signal(s,lambda *_:(_ for _ in ()).throw(InterruptedError('PPO interrupted'))) for s in (signal.SIGTERM,signal.SIGINT)}
    metadata=dict(schema='paper_abcd_ppo_v1',architecture=architecture,seed=seed,
        paper_bc=str(bc.resolve()),paper_bc_sha256=digest(bc),bc_sha256=digest(anchor),
        residual_limits=RESIDUAL_LIMIT.tolist(),critic_mode='fresh',complete=False,
        rollout_steps=256,batch_size=64,n_epochs=4,learning_rate=1e-4,
        training_cases_sha256=hashlib.sha256(json.dumps([asdict(c) for c in cases],sort_keys=True).encode()).hexdigest())
    try:
        if resume:
            parent=json.loads(resume.with_name('training.json').read_text())
            if parent['paper_bc_sha256']!=digest(bc) or parent['architecture']!=architecture:raise ValueError('Resume mismatch')
            if digest(resume)!=parent['model_sha256']:raise ValueError('Corrupt PPO checkpoint')
            model=DiagnosticPPO.load(resume,env=env,device='cpu',force_reset=True)
            raw.episode=parent['case_cursor'];model.set_random_seed(seed)
        else:
            torch.manual_seed(seed)
            model=DiagnosticPPO(PaperActorCritic,env,device='cpu',seed=seed,
                n_steps=256,batch_size=64,n_epochs=4,learning_rate=1e-4,
                gamma=.99,gae_lambda=.95,clip_range=.1,ent_coef=0.,target_kl=.02,
                policy_kwargs=dict(architecture=architecture,mean=raw.bc.model.mean.tolist(),
                    std=raw.bc.model.std.tolist(),net_arch=dict(pi=[64],vf=[64]),log_std_init=-2.))
            # Composite C/D starts with exactly its own A/B deterministic action.
            torch.nn.init.zeros_(model.policy.action_net.weight);torch.nn.init.zeros_(model.policy.action_net.bias)
        metadata.update(starting_steps=model.num_timesteps,resume=None if resume is None else str(resume),
            parameter_count=sum(p.numel() for p in model.policy.parameters()),
            sources={'residual_phase_env.py':digest(Path(__file__).with_name('residual_phase_env.py'))})
        write_json_atomic(output/'training.json',metadata)
        model.diagnostic_output=output/'critic_arrays';model.diagnostic_output.mkdir()
        model.diagnostic_writer=writer;model.diagnostic_log=details
        model.set_logger(configure(str(output/'metrics'),['stdout','csv','json','tensorboard']))
        records=PPORecords(output,metadata)
        if resume is None:
            records.init_callback(model);records.save(output/'initial',complete=True)
        model.learn(steps,reset_num_timesteps=False,callback=[Labels(),SafetyMetrics(),records])
        model.logger.dump(model.num_timesteps);records.save(output/'final',complete=True)
        write_json_atomic(output/'progress.json',dict(status='complete',steps=model.num_timesteps))
        return output/'final/residual_ppo.zip'
    finally:
        writer.flush();writer.close();details.close()
        if model is not None and getattr(model,'_logger',None):model.logger.close()
        env.close()
        for sig,handler in previous.items():signal.signal(sig,handler)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','bc','ppo'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--data',type=Path)
    p.add_argument('--source',type=Path,action='append');p.add_argument('--architecture',choices=('mlp','transformer'))
    p.add_argument('--seed',type=int,default=11);p.add_argument('--epochs',type=int,default=400)
    p.add_argument('--anchor',type=Path);p.add_argument('--bc',type=Path);p.add_argument('--cases',type=Path)
    p.add_argument('--steps',type=int,default=2048);p.add_argument('--resume',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.source,a.output)
    elif a.mode=='bc':bc_train(a.data,a.architecture,a.seed,a.epochs,a.output)
    else:
        cases=[Case(**x) for x in json.loads(a.cases.read_text())[str(a.seed)]]
        ppo_train(a.anchor,a.bc,a.architecture,a.seed,cases,a.steps,a.output,resume=a.resume)
