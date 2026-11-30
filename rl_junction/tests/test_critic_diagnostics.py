import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3 import PPO
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from critic_diagnostics import value_metrics,grouped_metrics,discounted_returns
from train_residual_diagnostics import DiagnosticPPO,Labels,set_rollout_length
from train_residual_phase import BoundaryCheckpoints,RESIDUAL_LIMIT,digest
from test_residual_resume import TinyEnv


class LabelledTiny(TinyEnv):
    def step(self,action):
        obs,r,d,t,info=super().step(action)
        return obs,r,d,t,dict(info,diagnostic_task='RIGHT_ENTER',phase='CENTER' if self.n<8 else 'TURN_LEFT')


class CriticChecks(unittest.TestCase):
    def test_metrics_distinguish_bias_from_explained_variance(self):
        m=value_metrics([1,2,3],[11,12,13])
        self.assertAlmostEqual(m['explained_variance'],1)
        self.assertAlmostEqual(m['mse'],100)
        self.assertAlmostEqual(m['bias'],10)
        self.assertIsNone(value_metrics([2,2],[1,3])['explained_variance'])
        self.assertLess(value_metrics([1,2,3],[3,2,1])['explained_variance'],0)

    def test_labels_and_discounted_returns(self):
        np.testing.assert_allclose(discounted_returns([1,2,3],.5),[2.75,3.5,3])
        m=grouped_metrics([1,2,3],[1,2,3],['A','A','B'],['CENTER','TURN','TURN'])
        self.assertEqual(m['task/A']['samples'],2)
        self.assertEqual(m['phase/TURN']['samples'],2)
        self.assertEqual(m['task_phase/B/TURN']['samples'],1)

    def test_same_parent_optimizer_and_diagnostic_arrays_for_both_rollouts(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc';bc.write_bytes(b'fixed')
            parent=PPO('MlpPolicy',LabelledTiny(bc,root),n_steps=64,batch_size=32,n_epochs=1,
                       policy_kwargs=dict(net_arch=[16]),verbose=0)
            parent.learn(64);parent.save(root/'parent')
            expected=parent.policy.action_net.weight.detach().clone()
            for length in (64,256):
                folder=root/str(length);folder.mkdir()
                model=DiagnosticPPO.load(root/'parent.zip',env=LabelledTiny(bc,root),device='cpu',seed=41)
                self.assertTrue(torch.equal(expected,model.policy.action_net.weight))
                optimizer_before=model.policy.optimizer.state_dict()
                set_rollout_length(model,length)
                self.assertEqual(len(optimizer_before['state']),len(model.policy.optimizer.state_dict()['state']))
                self.assertEqual(model.rollout_buffer.buffer_size,length)
                model.diagnostic_output=folder/'arrays';model.diagnostic_output.mkdir()
                model.diagnostic_writer=SummaryWriter(str(folder/'tensorboard'))
                model.diagnostic_log=(folder/'critic.jsonl').open('w')
                meta=dict(starting_steps=64,bc_sha256=digest(bc),residual_limits=RESIDUAL_LIMIT.tolist())
                try:
                    model.learn(512,reset_num_timesteps=False,callback=[Labels(),BoundaryCheckpoints(folder,meta)])
                    self.assertEqual(model.num_timesteps,576)
                    arrays=sorted(model.diagnostic_output.glob('*.npz'))
                    self.assertEqual(len(arrays),512//length)
                    with np.load(arrays[0]) as a:
                        self.assertEqual(len(a['returns']),length)
                        self.assertEqual(set(a['phases']),{'CENTER','TURN_LEFT'})
                        self.assertTrue(np.isfinite(a['value_post']).all())
                    checkpoint=sorted((folder/'checkpoints').glob('*/residual_ppo.zip'))[-1]
                    loaded=PPO.load(checkpoint,device='cpu')
                    self.assertTrue(loaded.policy.optimizer.state_dict()['state'])
                finally:
                    model.diagnostic_writer.close();model.diagnostic_log.close()


if __name__=='__main__':unittest.main()
