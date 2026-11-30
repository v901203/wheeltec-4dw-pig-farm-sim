import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_residual_resume import TinyEnv
from test_fresh_critic import DictTiny
from stabilized_residual_sac import make_stabilized_model,StabilizedResidualSAC,zero_residual_cost,policy_diagnostics
from train_residual_sac import train


class Checks(unittest.TestCase):
    def test_anchor_gradient_pulls_both_signs_towards_zero(self):
        mean=torch.tensor([[.5,-.5]],requires_grad=True)
        zero_residual_cost(mean).backward()
        self.assertGreater(float(mean.grad[0,0]),0.)
        self.assertLess(float(mean.grad[0,1]),0.)
        before=float(zero_residual_cost(mean).detach())
        self.assertLess(float(zero_residual_cost(mean-.1*mean.grad).detach()),before)

    def test_normalized_branches_and_target_are_independent(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc';bc.write_bytes(b'fixed')
            env=DictTiny(TinyEnv(bc,root));model=make_stabilized_model(env,1)
            self.assertTrue(any(isinstance(m,torch.nn.LayerNorm) for m in model.actor.latent_pi.modules()))
            self.assertFalse(any(isinstance(m,torch.nn.Tanh) for m in model.actor.latent_pi.modules()))
            self.assertEqual(model.actor.features_extractor.key,'actor')
            self.assertEqual(model.critic.features_extractor.key,'critic')
            for a,b in zip(model.critic.parameters(),model.critic_target.parameters()):
                self.assertNotEqual(a.data_ptr(),b.data_ptr());torch.testing.assert_close(a,b)
            obs,_=env.reset();np.testing.assert_allclose(model.predict(obs,deterministic=True)[0],0.,atol=1e-7)

    def test_real_updates_delays_optimizer_roundtrip_and_live_diagnostics(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc';bc.write_bytes(b'fixed')
            def factory(bc,output,*args,**kwargs):return DictTiny(TinyEnv(bc,output))
            with contextlib.redirect_stdout(io.StringIO()):
                checkpoint=train(bc,root/'run',512,1,env_factory=factory,variant='stabilized')
            model=StabilizedResidualSAC.load(checkpoint,env=factory(bc,root),device='cpu')
            model.load_replay_buffer(checkpoint.parent/'replay_buffer.pkl')
            self.assertEqual(model._n_updates,96);self.assertEqual(model.actor_updates,33)
            self.assertEqual(model.replay_buffer.size(),512)
            self.assertAlmostEqual(model.actor.optimizer.param_groups[0]['lr'],3e-5)
            self.assertTrue(model.actor.optimizer.state);self.assertTrue(model.critic.optimizer.state)
            self.assertTrue(all(p.requires_grad for p in model.critic.parameters()))
            self.assertEqual(model.anchor_coef,1.)
            diagnostics=policy_diagnostics(model)
            self.assertEqual(diagnostics['near_limit_fraction'],0.)
            events=EventAccumulator(str(root/'run/metrics'));events.Reload()
            for tag in ('train/anchor_cost','train/actor_updates','actor_diagnostics/near_limit_fraction'):
                self.assertTrue(events.Scalars(tag))
            model.learn(8,reset_num_timesteps=False)
            self.assertEqual(model._n_updates,98);self.assertEqual(model.actor_updates,34)
            self.assertEqual(model.num_timesteps,520)
            self.assertEqual(bc.read_bytes(),b'fixed')


if __name__=='__main__':unittest.main()
