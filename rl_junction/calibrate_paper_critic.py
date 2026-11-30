#!/usr/bin/env python3
"""Paper-policy critic-only warm start, selected on whole held-out episodes."""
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
from calibrate_critic import load_episodes, split_episodes
from critic_diagnostics import value_metrics
from phase_junction_bc import digest
from progress_io import write_json_atomic


CRITIC_PREFIXES = ('vf_features_extractor.', 'mlp_extractor.value_net.', 'value_net.')


class CriticCopy(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.encoder = copy.deepcopy(policy.vf_features_extractor)
        self.trunk = copy.deepcopy(policy.mlp_extractor.value_net)
        self.head = copy.deepcopy(policy.value_net)

    def forward(self, x):
        return self.head(self.trunk(self.encoder({'critic': x}))).flatten()


def export_critic(parent, fitted, variant):
    """Native policy layout; preserve actor weights and actor Adam moments."""
    actor = {k: v.clone() for k, v in parent.policy.state_dict().items()
             if not k.startswith(CRITIC_PREFIXES)}
    modules = [(parent.policy.value_net, fitted.head)]
    if variant == 'full_critic':
        modules += [(parent.policy.vf_features_extractor, fitted.encoder),
                    (parent.policy.mlp_extractor.value_net, fitted.trunk)]
    elif variant != 'head_only':
        raise ValueError('Unknown calibration variant')
    for target, source in modules:
        target.load_state_dict(source.state_dict())
        for parameter in target.parameters():
            parent.policy.optimizer.state.pop(parameter, None)
    if any(not torch.equal(v, parent.policy.state_dict()[k]) for k, v in actor.items()):
        raise RuntimeError('Actor changed during critic-only export')


def calibrate(source, output, epochs=80, seed=11):
    if epochs < 1:
        raise ValueError('Positive epoch budget required')
    source = source.resolve(); output.mkdir(parents=True, exist_ok=False)
    checkpoint = source/'final/residual_ppo.zip'
    metadata = json.loads(checkpoint.with_name('training.json').read_text())
    if digest(checkpoint) != metadata['model_sha256'] or metadata['architecture'] != 'mlp':
        raise ValueError('Expected intact paper MLP parent')
    torch.set_num_threads(1)
    parent = PPO.load(checkpoint, device='cpu')
    train, val = split_episodes(load_episodes(source, parent.gamma))
    x = torch.tensor(np.concatenate([e['x'] for e in train]), dtype=torch.float32)
    y = torch.tensor(np.concatenate([e['y'] for e in train]), dtype=torch.float32)
    vx = torch.tensor(np.concatenate([e['x'] for e in val]), dtype=torch.float32)
    vy = np.concatenate([e['y'] for e in val])
    # Normalize the loss, not the observation or native physical-value output.
    scale = max(float(y.std(unbiased=False)), 1.)
    with torch.inference_mode():
        frozen = parent.policy.predict_values({'critic': vx, 'actor': vx}).flatten().numpy()
    result = dict(schema='paper_critic_calibration_v1', complete=False,
        parent=str(checkpoint), parent_sha256=digest(checkpoint), seed=seed, epochs=epochs,
        source_sha256=digest(Path(__file__)),
        data=dict(source=str(source), training_episodes=[e['id'] for e in train],
            validation_episodes=[e['id'] for e in val], training_samples=len(x), validation_samples=len(vx),
            split='Second complete episode per task held out; no transition-level shuffle across split',
            target='Discounted actual rewards of complete terminated episodes in last 2048-step chunk; excludes partial/time-limit episodes; near-policy offline warm start, not exact final-policy value truth'),
        frozen=value_metrics(vy, frozen), constant=value_metrics(vy, np.full_like(vy, float(y.mean()))),
        criterion='Prefer head_only if held-out MSE beats frozen by >=10% and constant baseline; otherwise full_critic under same gate; otherwise unchanged',
        limitation='Validation used for epoch/variant selection; no independent test or closed-loop improvement claim', variants={})
    writer = SummaryWriter(str(output/'tensorboard'))
    stream = (output/'metrics.csv').open('w', newline='')
    table = csv.DictWriter(stream, fieldnames=['variant', 'epoch', 'train_mse', 'validation_mse', 'validation_ev'])
    table.writeheader()
    write_json_atomic(output/'results.json', result)
    selected_models = {}
    try:
        for variant in ('head_only', 'full_critic'):
            torch.manual_seed(seed)
            model = CriticCopy(parent.policy)
            for p in model.parameters():
                p.requires_grad_(variant == 'full_critic')
            for p in model.head.parameters():
                p.requires_grad_(True)
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
            generator = torch.Generator().manual_seed(seed)
            best = None; best_state = None
            for epoch in range(epochs+1):
                if epoch:
                    model.train()
                    for batch in torch.randperm(len(x), generator=generator).split(128):
                        loss = ((model(x[batch])-y[batch])/scale).square().mean()
                        optimizer.zero_grad(); loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
                model.eval()
                with torch.inference_mode():
                    tm = value_metrics(y.numpy(), model(x).numpy())
                    vm = value_metrics(vy, model(vx).numpy())
                row = dict(variant=variant, epoch=epoch, train_mse=tm['mse'],
                           validation_mse=vm['mse'], validation_ev=vm['explained_variance'])
                table.writerow(row); stream.flush()
                for k, v in row.items():
                    if k not in ('variant', 'epoch') and v is not None:
                        writer.add_scalar(variant+'/'+k, v, epoch)
                if best is None or vm['mse'] < best['validation']['mse']:
                    best = dict(epoch=epoch, validation=vm, train=tm)
                    best_state = copy.deepcopy(model.state_dict())
                if epoch % 10 == 0 or epoch == epochs:
                    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        generator=generator.get_state(), epoch=epoch, best=best, best_state=best_state),
                        output/(variant+'_last.pt'))
                    writer.flush()
                    write_json_atomic(output/'progress.json', dict(status='calibrating', variant=variant, epoch=epoch))
                if epoch % 20 == 0:
                    print(variant, epoch, json.dumps(vm), flush=True)
            model.load_state_dict(best_state); selected_models[variant] = model
            result['variants'][variant] = best
            torch.save(dict(state_dict=best_state, metrics=best, parent_sha256=digest(checkpoint)), output/(variant+'_best.pt'))
            write_json_atomic(output/'results.json', result)
        choice = 'unchanged'
        threshold = min(.9*result['frozen']['mse'], result['constant']['mse'])
        for variant in ('head_only', 'full_critic'):
            if result['variants'][variant]['validation']['mse'] < threshold:
                choice = variant; break
        # Verify actor actions before/after export on all observed calibration states.
        all_x = np.concatenate([e['x'] for e in train+val])
        obs = dict(actor=all_x, critic=all_x)
        before = parent.predict(obs, deterministic=True)[0]
        if choice != 'unchanged':
            export_critic(parent, selected_models[choice], choice)
            with torch.inference_mode():
                actual = parent.policy.predict_values(parent.policy.obs_to_tensor(obs)[0]).flatten()
                expected = selected_models[choice](torch.tensor(all_x))
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        if not np.array_equal(before, parent.predict(obs, deterministic=True)[0]):
            raise RuntimeError('Calibration changed deterministic actor actions')
        folder = output/'export'; folder.mkdir()
        parent.save(folder/'residual_ppo')
        exported = dict(metadata, model_sha256=digest(folder/'residual_ppo.zip'),
            critic_calibration=dict(selection=choice, parent=str(checkpoint), parent_sha256=digest(checkpoint),
                results=str((output/'results.json').resolve()), action_equivalence_samples=len(all_x),
                optimizer='Preserve actor moments; clear only refitted critic parameter moments'))
        write_json_atomic(folder/'training.json', exported)
        if digest(checkpoint) != result['parent_sha256']:
            raise RuntimeError('Original checkpoint changed')
        result.update(complete=True, selected=choice, exported_checkpoint=str((folder/'residual_ppo.zip').resolve()),
                      action_equivalence_samples=len(all_x))
        write_json_atomic(output/'results.json', result)
        write_json_atomic(output/'progress.json', dict(status='complete', selected=choice))
        return result
    finally:
        writer.flush(); writer.close(); stream.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--epochs', type=int, default=80)
    a = p.parse_args(); calibrate(a.source, a.output, a.epochs, a.seed)
