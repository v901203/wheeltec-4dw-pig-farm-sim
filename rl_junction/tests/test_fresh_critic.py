"""Real SB3 migration, branch isolation, continuation and diagnostic checks."""
import sys
import tempfile
import unittest
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fresh_critic import split_observation, migrate_parent, reset_critic_optimizer
from train_residual_diagnostics import DiagnosticPPO, Labels
from test_residual_resume import TinyEnv


class DictTiny(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Dict(dict(actor=env.observation_space, critic=env.observation_space))

    def reset(self, **kwargs):
        x, info = self.env.reset(**kwargs)
        return dict(actor=x, critic=x.copy()), info

    def step(self, action):
        x, r, d, t, info = self.env.step(action)
        return dict(actor=x, critic=x.copy()), r, d, t, dict(info, diagnostic_task='RIGHT_ENTER', phase='MAIN')


class Checks(unittest.TestCase):
    def test_live_history_changes_only_critic_and_reset_has_no_shared_storage(self):
        actor = np.zeros(9, np.float32)
        a = split_observation(actor, np.ones((2, 4)), False, 'fresh')
        b = split_observation(actor, np.full((2, 4), 2.), False, 'fresh')
        np.testing.assert_array_equal(a['actor'], b['actor'])
        self.assertFalse(np.array_equal(a['critic'], b['critic']))
        a['critic'][0] = 9
        self.assertEqual(actor[0], 0)
        np.testing.assert_array_equal(split_observation(actor, [], False, 'cached')['critic'], actor)
        with self.assertRaises(ValueError):
            split_observation(actor, [], False, 'fresh')

    def test_policy_and_optimizer_migration_dict_training_and_reload(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bc = root/'bc'; bc.write_bytes(b'fixed')
            parent = PPO('MlpPolicy', TinyEnv(bc, root), n_steps=64, batch_size=32,
                         n_epochs=1, policy_kwargs=dict(net_arch=[16]), seed=7)
            parent.learn(64); parent.save(root/'parent')
            env = DictTiny(TinyEnv(bc, root))
            model = migrate_parent(root/'parent.zip', env, 44, DiagnosticPPO)
            x = np.random.default_rng(0).normal(size=(12, 8)).astype(np.float32)
            tensors = dict(actor=torch.tensor(x), critic=torch.tensor(x))
            np.testing.assert_array_equal(parent.predict(x, deterministic=True)[0], model.predict(dict(actor=x, critic=x), deterministic=True)[0])
            with torch.no_grad():
                torch.testing.assert_close(parent.policy.predict_values(torch.tensor(x)), model.policy.predict_values(tensors), rtol=0, atol=0)
                expected = model.policy.get_distribution(tensors).distribution.mean.clone()
                tensors['critic'] = torch.tensor(x+3.)
                torch.testing.assert_close(expected, model.policy.get_distribution(tensors).distribution.mean, rtol=0, atol=0)
                self.assertFalse(torch.equal(parent.policy.predict_values(torch.tensor(x)), model.policy.predict_values(tensors)))
            old = parent.policy.optimizer.state_dict(); new = model.policy.optimizer.state_dict()
            self.assertEqual(old['param_groups'], new['param_groups'])
            for key, state in old['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, new['state'][key][name], rtol=0, atol=0)
            actor_states={p:{k:v.clone() for k,v in s.items()} for p,s in model.policy.optimizer.state.items()
                          if any(p is q for q in list(model.policy.action_net.parameters())+[model.policy.log_std])}
            reset_critic_optimizer(model)
            for p in list(model.policy.mlp_extractor.value_net.parameters())+list(model.policy.value_net.parameters()):
                self.assertNotIn(p,model.policy.optimizer.state)
            for p,state in actor_states.items():
                for key,value in state.items():torch.testing.assert_close(value,model.policy.optimizer.state[p][key],rtol=0,atol=0)
            self.assertEqual(model.num_timesteps, 64)
            model.diagnostic_output = root/'arrays'; model.diagnostic_output.mkdir()
            model.diagnostic_writer = SummaryWriter(str(root/'tensorboard'))
            model.diagnostic_log = (root/'critic.jsonl').open('w')
            try:
                model.learn(256, reset_num_timesteps=False, callback=Labels())
                with np.load(next(model.diagnostic_output.glob('*.npz'))) as data:
                    self.assertEqual(data['observations_critic'].shape, (256, 8))
                    self.assertTrue(np.isfinite(data['value_post']).all())
                model.save(root/'new')
                loaded = PPO.load(root/'new.zip', env=env)
                np.testing.assert_array_equal(loaded.predict(dict(actor=x, critic=x), deterministic=True)[0], model.predict(dict(actor=x, critic=x), deterministic=True)[0])
            finally:
                model.diagnostic_writer.close(); model.diagnostic_log.close()


if __name__ == '__main__':
    unittest.main()
