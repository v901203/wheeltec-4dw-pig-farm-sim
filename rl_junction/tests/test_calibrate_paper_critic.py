import copy
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stable_baselines3 import PPO
from test_paper_abcd import Toy
from paper_abcd_models import PaperActorCritic
from phase_junction_bc import OBS_SIZE
from calibrate_paper_critic import CriticCopy, export_critic, CRITIC_PREFIXES


class Checks(unittest.TestCase):
    def test_export_preserves_actor_actions_and_adam_moments(self):
        torch.set_num_threads(1)
        for variant in ('head_only', 'full_critic'):
            model = PPO(PaperActorCritic, Toy(), n_steps=32, batch_size=16, n_epochs=1,
                policy_kwargs=dict(architecture='mlp', mean=[0.]*OBS_SIZE, std=[1.]*OBS_SIZE,
                                   net_arch=dict(pi=[16], vf=[16])))
            model.learn(32)
            actor = [(n, p) for n, p in model.policy.named_parameters() if not n.startswith(CRITIC_PREFIXES)]
            weights = {n:p.clone() for n,p in actor}
            moments = {n:copy.deepcopy(model.policy.optimizer.state[p]) for n,p in actor}
            obs = np.random.default_rng(4).normal(size=(8, 1345)).astype(np.float32)
            inputs = dict(actor=obs, critic=obs.copy())
            actions = model.predict(inputs, deterministic=True)[0]
            fitted = CriticCopy(model.policy)
            with torch.no_grad():
                fitted.head.bias.add_(2.)
                if variant == 'full_critic':
                    next(fitted.encoder.parameters()).add_(.01)
            export_critic(model, fitted, variant)
            np.testing.assert_array_equal(actions, model.predict(inputs, deterministic=True)[0])
            for n,p in actor:
                torch.testing.assert_close(weights[n], p, rtol=0, atol=0)
                for k,v in moments[n].items():
                    torch.testing.assert_close(v, model.policy.optimizer.state[p][k], rtol=0, atol=0)
            with torch.no_grad():
                torch.testing.assert_close(model.policy.predict_values(model.policy.obs_to_tensor(inputs)[0]).flatten(), fitted(torch.tensor(obs)))
            self.assertTrue(all(p not in model.policy.optimizer.state for p in model.policy.value_net.parameters()))


if __name__ == '__main__':
    unittest.main()
