"""Offline critic ablation; fixed complete-episode returns, no actor updates."""
import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3 import PPO
from critic_diagnostics import discounted_returns, value_metrics
from phase_junction_bc import digest


def load_episodes(root, gamma):
    rows = [json.loads(line) for line in (root/'rollout/transitions.jsonl').read_text().splitlines()]
    files = sorted((root/'critic_arrays').glob('*.npz'))
    arrays = []
    phases = []
    for path in files:
        with np.load(path) as d:
            arrays.append(d['observations_critic'].copy()); phases.extend(d['phases'].tolist())
    x = np.concatenate(arrays)
    if len(x) != len(rows) or phases != [r['phase'] for r in rows]:
        raise ValueError('Observation/transition alignment failed')
    episodes = []
    for episode in sorted(set(r['episode'] for r in rows)):
        indices = np.array([i for i, row in enumerate(rows) if row['episode'] == episode])
        selected = [rows[i] for i in indices]
        # A partial final episode or a time limit needs a bootstrap; do not
        # fabricate one. Include terminated failures, not only successes.
        if selected[-1]['reason'] in ('running', 'time_limit'):
            continue
        if [r['step'] for r in selected] != list(range(1, len(selected)+1)):
            raise ValueError('Incomplete episode prefix')
        rewards = [sum(r['reward_components'].values()) for r in selected]
        episodes.append(dict(id=episode, task=selected[0]['case']['task'],
            x=x[indices], y=discounted_returns(rewards, gamma),
            failure=not selected[-1]['success']))
    return episodes


def split_episodes(episodes):
    # Hold out the second complete episode of every task. No transition from
    # those episodes enters normalization or optimization. This is validation,
    # used for selection, not an independent final test.
    tasks = sorted(set(e['task'] for e in episodes)); held = []
    for task in tasks:
        group = [e for e in episodes if e['task'] == task]
        if len(group) < 3:
            raise ValueError('Need at least three complete episodes per task')
        held.append(group[1]['id'])
    return [e for e in episodes if e['id'] not in held], [e for e in episodes if e['id'] in held]


class CalibratedValue(nn.Module):
    """Physical-return value with fixed train-only input/target statistics."""
    def __init__(self, trunk, head, mean, scale, target_mean, target_scale):
        super().__init__()
        self.trunk = copy.deepcopy(trunk); self.head = copy.deepcopy(head)
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer('target_mean', torch.tensor(float(target_mean)))
        self.register_buffer('target_scale', torch.tensor(float(target_scale)))

    def normalized(self, x):
        return self.head(self.trunk(torch.clamp((x-self.mean)/self.scale, -5., 5.))).squeeze(-1)

    def forward(self, x):
        return self.normalized(x)*self.target_scale+self.target_mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--seed', type=int, default=44)
    a = p.parse_args()
    if a.epochs <= 0: p.error('Epoch count must be positive')
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    parent_path = a.source/'residual_ppo.zip'; parent_hash = digest(parent_path)
    parent = PPO.load(parent_path, device='cpu')
    train, val = split_episodes(load_episodes(a.source, parent.gamma))
    x = torch.tensor(np.concatenate([e['x'] for e in train]), dtype=torch.float32)
    y = torch.tensor(np.concatenate([e['y'] for e in train]), dtype=torch.float32)
    vx = torch.tensor(np.concatenate([e['x'] for e in val]), dtype=torch.float32)
    vy = np.concatenate([e['y'] for e in val])
    mean = x.mean(0); scale = x.std(0, unbiased=False).clamp_min(.1)
    ym = y.mean().item(); ys = max(y.std(unbiased=False).item(), 1.)
    actor_before = {k:v.clone() for k,v in parent.policy.state_dict().items()}
    with torch.no_grad():
        frozen = parent.policy.value_net(parent.policy.mlp_extractor.value_net(vx)).squeeze(-1).numpy()
    result = dict(complete=False, parent=str(parent_path), parent_sha256=parent_hash,
        target='Actual discounted rewards of complete terminated episodes; no bootstrap',
        train_episodes=[e['id'] for e in train], validation_episodes=[e['id'] for e in val],
        train_failures=sum(e['failure'] for e in train), validation_failures=sum(e['failure'] for e in val),
        train_samples=len(x), validation_samples=len(vx), seed=a.seed,
        frozen_critic=value_metrics(vy, frozen), constant_baseline=value_metrics(vy, np.full_like(vy, ym)),
        source_sha256=digest(Path(__file__)),
        interpretation='Offline calibration and model selection only; no evidence of improved PPO or unseen-task performance.',
        variants={})
    writer = SummaryWriter(str(a.output/'tensorboard'))
    table = (a.output/'metrics.csv').open('w', newline=''); csv_writer = csv.DictWriter(table,
        fieldnames=['variant','epoch','train_mse','validation_mse','validation_ev','saturated_fraction'])
    csv_writer.writeheader()
    try:
        for normalized, reset, normalize_target in ((False,False,False),(False,False,True),
                (True,False,True),(False,True,True),(True,True,True)):
            name = ('standardized' if normalized else 'raw')+('_reset' if reset else '_continued')
            if not normalize_target: name += '_physical_target'
            target_mean, target_scale = (ym, ys) if normalize_target else (0., 1.)
            torch.manual_seed(a.seed)
            model = CalibratedValue(parent.policy.mlp_extractor.value_net, parent.policy.value_net,
                mean if normalized else torch.zeros_like(mean), scale if normalized else torch.ones_like(scale), target_mean, target_scale)
            if reset:
                for layer in model.trunk:
                    if isinstance(layer, nn.Linear): nn.init.orthogonal_(layer.weight, gain=1.); nn.init.zeros_(layer.bias)
                nn.init.orthogonal_(model.head.weight, gain=.01); nn.init.zeros_(model.head.bias)
            else:
                # Preserve original physical output at epoch zero for raw arm.
                with torch.no_grad(): model.head.weight.div_(target_scale); model.head.bias.sub_(target_mean).div_(target_scale)
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
            generator = torch.Generator().manual_seed(a.seed)
            best = None; best_state = None
            for epoch in range(a.epochs+1):
                if epoch:
                    model.train()
                    for batch in torch.randperm(len(x), generator=generator).split(128):
                        loss = (model.normalized(x[batch])-(y[batch]-target_mean)/target_scale).square().mean()
                        optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
                model.eval()
                with torch.no_grad():
                    prediction = model(vx).numpy(); train_prediction = model(x).numpy()
                    latent = model.trunk(torch.clamp((vx-model.mean)/model.scale,-5.,5.))
                    saturation = (latent.abs()>.99).float().mean().item()
                metrics = value_metrics(vy, prediction); tm = value_metrics(y.numpy(), train_prediction)
                row = dict(variant=name, epoch=epoch, train_mse=tm['mse'], validation_mse=metrics['mse'],
                           validation_ev=metrics['explained_variance'], saturated_fraction=saturation)
                csv_writer.writerow(row); table.flush()
                for key, value in row.items():
                    if key not in ('variant','epoch') and value is not None: writer.add_scalar(name+'/'+key, value, epoch)
                if best is None or metrics['mse'] < best['validation']['mse']:
                    best = dict(epoch=epoch, validation=metrics, train=tm, saturated_fraction=saturation)
                    best_state = copy.deepcopy(model.state_dict())
            torch.save(dict(state_dict=best_state, variant=name, input_size=x.shape[1],
                parent_sha256=parent_hash, target_type=result['target'], deployment_ready=False), a.output/(name+'.pt'))
            result['variants'][name] = best
            (a.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
            writer.flush(); print(name, json.dumps(best), flush=True)
        if any(not torch.equal(v, parent.policy.state_dict()[k]) for k,v in actor_before.items()):
            raise RuntimeError('Parent weights changed')
        if digest(parent_path) != parent_hash: raise RuntimeError('Parent checkpoint changed')
        result['complete'] = True
        (a.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    finally:
        writer.flush(); writer.close(); table.close()


if __name__ == '__main__': main()
