import json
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
from sac_residual import make_model, ResidualSAC, check_transition
from train_residual_sac import train


class Checks(unittest.TestCase):
    def test_branches_zero_initial_mean_and_small_noise_warmup(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc';bc.write_bytes(b'fixed')
            env=DictTiny(TinyEnv(bc,root));model=make_model(env,1)
            obs,_=env.reset()
            np.testing.assert_allclose(model.predict(obs,deterministic=True)[0],0.,atol=1e-7)
            tensors=model.policy.obs_to_tensor(obs)[0]
            tensors['critic'].fill_(.8)
            np.testing.assert_allclose(model.actor.features_extractor(tensors).numpy(),0.)
            np.testing.assert_allclose(model.critic.features_extractor(tensors).numpy(),.8)
            self.assertEqual(model.critic_target.features_extractor.key,'critic')
            model._last_obs={k:v[None] for k,v in obs.items()}
            draws=np.array([model._sample_action(64)[0][0] for _ in range(128)])
            self.assertLess(float(np.std(draws)),.2)
            self.assertTrue(np.isfinite(draws).all())

    def test_real_sac_updates_replay_roundtrip_and_live_tensorboard(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc';bc.write_bytes(b'fixed')
            def factory(bc,output,*args,**kwargs):return DictTiny(TinyEnv(bc,output))
            path=train(bc,root/'run',128,1,env_factory=factory)
            model=ResidualSAC.load(path,env=factory(bc,root),device='cpu')
            model.load_replay_buffer(path.parent/'replay_buffer.pkl')
            self.assertEqual(model.num_timesteps,128)
            self.assertEqual(model.replay_buffer.size(),128)
            self.assertEqual(model._n_updates,64)
            self.assertTrue(model.actor.optimizer.state)
            self.assertTrue(model.critic.optimizer.state)
            before=model._n_updates
            model.learn(1,reset_num_timesteps=False)
            self.assertEqual(model._n_updates,before+1)
            events=EventAccumulator(str(root/'run/metrics'));events.Reload()
            for tag in ('train/actor_loss','train/critic_loss','train/ent_coef'):
                values=events.Scalars(tag)
                self.assertTrue(values)
                self.assertTrue(all(np.isfinite(v.value) for v in values))
            self.assertEqual(bc.read_bytes(),b'fixed')

    def test_external_safety_contract_rejects_bad_transitions(self):
        good=dict(residual=[.03,.12],executed=[.1,.2],phase='CENTER',blocked=False)
        check_transition(good)
        for update in (dict(residual=[.04,0.]),dict(phase='TURN_LEFT'),dict(blocked=True),dict(executed=[float('nan'),0.])):
            with self.assertRaises(RuntimeError):check_transition(dict(good,**update))


if __name__=='__main__':unittest.main()
