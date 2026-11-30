import sys
from pathlib import Path
import tempfile
import json
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paper_abcd_models import bc_network,PaperActorCritic
from phase_junction_bc import HISTORY,OBS_SIZE
from run_paper_abcd import plans


class Toy(gym.Env):
    def __init__(self):
        self.action_space=gym.spaces.Box(-1.,1.,(2,),np.float32)
        box=gym.spaces.Box(-np.inf,np.inf,(HISTORY*OBS_SIZE+1,),np.float32)
        self.observation_space=gym.spaces.Dict(actor=box,critic=box)
        self.i=0;self.episode=0
        self.bc=SimpleNamespace(model=SimpleNamespace(mean=torch.zeros(OBS_SIZE),std=torch.ones(OBS_SIZE)))

    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self.i=0;self.episode+=1
        return self.obs(),{}

    def obs(self):
        x=np.zeros(HISTORY*OBS_SIZE+1,np.float32);x[-1]=1
        return dict(actor=x,critic=x.copy())

    def step(self,action):
        self.i+=1
        return self.obs(),-float(np.square(action).sum()),False,self.i>=16,{}


class Checks(unittest.TestCase):
    def test_fixed_range_plans_and_disjoint_test_geometries(self):
        train,val,test=plans()
        self.assertEqual(len(train),3);self.assertEqual(len(test),16)
        self.assertTrue(all(abs(c['lateral_m'])<=.06 and abs(c['yaw_offset_rad'])<=.1
                            for rows in train.values() for c in rows))
        def sig(c):return (c['task'],c['junction_y'],c['lateral_m'],c['yaw_offset_rad'])
        held={sig(c) for c in test}
        self.assertFalse(held&{sig(c) for c in val})
        self.assertFalse(held&{sig(c) for rows in train.values() for c in rows})

    def test_shared_decoder_pure_rotation_and_temporal_gradient(self):
        torch.set_num_threads(1)
        x=torch.randn(3,HISTORY,OBS_SIZE)*.02
        x[:,:,144:148]=0;x[:,:,144]=1
        x[:,:,150]=-.1;x[:,:,151]=.995
        x[:,:,159:165]=0;x[:,:,161]=1
        for architecture in ('mlp','transformer'):
            model=bc_network(architecture)
            y=model(x)
            self.assertEqual(y.shape,(3,2));torch.testing.assert_close(y[:,0],torch.zeros(3))
            self.assertTrue(torch.isfinite(y).all());self.assertTrue((y.abs()<=1.).all())
            y.square().mean().backward()
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None),0.)
            self.assertEqual(model(x[0]).shape,(2,))

    def test_ppo_fresh_critic_encoder_optimizer_and_save_load(self):
        torch.set_num_threads(1)
        for architecture in ('mlp','transformer'):
            env=Toy()
            model=PPO(PaperActorCritic,env,n_steps=32,batch_size=16,n_epochs=1,seed=1,
                policy_kwargs=dict(architecture=architecture,mean=[0.]*OBS_SIZE,std=[1.]*OBS_SIZE,
                    net_arch=dict(pi=[16],vf=[16])))
            self.assertEqual(model.policy.pi_features_extractor.key,'actor')
            self.assertEqual(model.policy.vf_features_extractor.key,'critic')
            owned={id(p) for group in model.policy.optimizer.param_groups for p in group['params']}
            self.assertTrue(all(id(p) in owned for p in model.policy.vf_features_extractor.parameters()))
            obs,_=env.reset();changed={k:v.copy() for k,v in obs.items()};changed['critic'][:168]=1.
            np.testing.assert_allclose(model.predict(obs,deterministic=True)[0],model.predict(changed,deterministic=True)[0])
            model.learn(32)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'model';model.save(path)
                restored=PPO.load(path,device='cpu')
                np.testing.assert_array_equal(model.predict(obs,deterministic=True)[0],restored.predict(obs,deterministic=True)[0])
                self.assertTrue(restored.policy.optimizer.state)

    def test_real_training_worker_boundaries_and_resume(self):
        from paper_abcd_train import ppo_train
        from run_paper_abcd import plans
        from rough_demo_common import Case
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);anchor=root/'anchor';anchor.write_bytes(b'anchor')
            bc=root/'bc';bc.write_bytes(b'paper-bc')
            cases=[Case(**x) for x in plans()[0]['11']]
            with patch('paper_abcd_train.PaperEnv',side_effect=lambda *a,**k:Toy()),contextlib.redirect_stdout(io.StringIO()):
                first=ppo_train(anchor,bc,'transformer',11,cases,256,root/'first')
                second=ppo_train(anchor,bc,'transformer',11,cases,256,root/'second',resume=first)
            a=json.loads(first.with_name('training.json').read_text())
            b=json.loads(second.with_name('training.json').read_text())
            self.assertEqual(a['steps'],256);self.assertEqual(b['steps'],512)
            self.assertGreater(b['case_cursor'],a['case_cursor'])
            self.assertGreater(b['updates'],a['updates'])
            self.assertEqual(a['training_cases_sha256'],b['training_cases_sha256'])
            self.assertTrue((root/'first/initial/residual_ppo.zip').exists())
            self.assertTrue(list((root/'second/metrics').glob('events.out.tfevents.*')))


if __name__=='__main__':unittest.main()
