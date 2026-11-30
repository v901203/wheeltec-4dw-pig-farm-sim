import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_paired_critics import paired_rollout


class Model:
    def __init__(self, value, action=0.):
        self.action=action
        self.policy=SimpleNamespace(obs_to_tensor=lambda obs:(obs,False),
            predict_values=lambda obs:torch.tensor(float(obs['critic'][0]+value)))
    def predict(self, obs, deterministic=True):return np.array([self.action,0.]),None


class Env:
    def reset(self):self.n=0;return self.obs(),{}
    def obs(self):return dict(actor=np.array([self.n]),critic=np.array([self.n]))
    def step(self, action):
        self.n+=1
        return self.obs(),float(self.n),self.n==2,False,dict(phase='CENTER',success=self.n==2)


class Checks(unittest.TestCase):
    def test_values_use_identical_pre_action_observations(self):
        rows,actor,critic,done,truncated=paired_rollout(Env(),Model(1),Model(5))
        self.assertEqual([r['value_before'] for r in rows],[1.,2.])
        self.assertEqual([r['value_after'] for r in rows],[5.,6.])
        np.testing.assert_array_equal(critic,[[0],[1]])
        self.assertTrue(done);self.assertFalse(truncated)
    def test_action_change_rejects_comparison(self):
        with self.assertRaisesRegex(RuntimeError,'different deterministic actions'):
            paired_rollout(Env(),Model(1),Model(5,action=.1))


if __name__ == '__main__':unittest.main()
