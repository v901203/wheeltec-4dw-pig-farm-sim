"""Export a critic-only warm start; actor and its optimizer moments stay intact."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from calibrate_critic import CalibratedValue, load_episodes
from phase_junction_bc import digest


def apply_calibration(model, artifact):
    if artifact['variant'] != 'raw_continued':
        raise ValueError('Only the minimal raw continued critic is exportable')
    state = artifact['state_dict']
    if not torch.equal(state['mean'], torch.zeros_like(state['mean'])) or not torch.equal(state['scale'], torch.ones_like(state['scale'])):
        raise ValueError('Export would change input preprocessing')
    actor = {k:v.clone() for k,v in model.policy.state_dict().items()
             if not k.startswith(('mlp_extractor.value_net.', 'value_net.'))}
    model.policy.mlp_extractor.value_net.load_state_dict(
        {k[len('trunk.'):]:v for k,v in state.items() if k.startswith('trunk.')})
    # Fold fixed target normalization back into the native physical-value head.
    with torch.no_grad():
        model.policy.value_net.weight.copy_(state['head.weight']*state['target_scale'])
        model.policy.value_net.bias.copy_(state['head.bias']*state['target_scale']+state['target_mean'])
    for param in list(model.policy.mlp_extractor.value_net.parameters())+list(model.policy.value_net.parameters()):
        model.policy.optimizer.state.pop(param, None)
    for key, value in actor.items():
        if not torch.equal(value, model.policy.state_dict()[key]):
            raise RuntimeError('Critic calibration changed actor parameters')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    artifact = torch.load(a.calibration, map_location='cpu', weights_only=True)
    if digest(a.parent) != artifact['parent_sha256']:
        raise ValueError('Calibration belongs to a different parent checkpoint')
    model = PPO.load(a.parent, device='cpu'); torch.set_num_threads(1)
    episodes = load_episodes(a.parent.parent, model.gamma)
    x = np.concatenate([e['x'] for e in episodes]).astype(np.float32)
    if np.max(np.abs(x)) > 5.:
        raise ValueError('Raw calibration clipping would change observed inputs')
    obs = dict(actor=x, critic=x)
    before = model.predict(obs, deterministic=True)[0]
    reference = CalibratedValue(model.policy.mlp_extractor.value_net, model.policy.value_net,
        np.zeros(x.shape[1]), np.ones(x.shape[1]), 0., 1.)
    reference.load_state_dict(artifact['state_dict'])
    apply_calibration(model, artifact)
    if not np.array_equal(before, model.predict(obs, deterministic=True)[0]):
        raise RuntimeError('Action outputs changed during critic-only export')
    with torch.no_grad():
        expected = reference(torch.tensor(x))
        actual = model.policy.predict_values(model.policy.obs_to_tensor(obs)[0]).flatten()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    a.output.mkdir(parents=True, exist_ok=False)
    model.save(a.output/'residual_ppo')
    metadata = json.loads(a.parent.with_name('training.json').read_text())
    metadata.update(starting_steps=model.num_timesteps, steps=model.num_timesteps,
        additional_steps=0, complete=True, experimental=True,
        training_method='Offline critic-only calibration; no additional PPO steps',
        critic_calibration=dict(artifact=str(a.calibration.resolve()), sha256=digest(a.calibration),
            parent=str(a.parent.resolve()), parent_sha256=digest(a.parent),
            optimizer='Actor moments preserved; critic moments cleared after fitting',
            action_equivalence_samples=len(x)),
        source_sha256=digest(Path(__file__)))
    (a.output/'training.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(dict(output=str(a.output), action_equivalence_samples=len(x), steps=model.num_timesteps)), flush=True)


if __name__ == '__main__': main()
