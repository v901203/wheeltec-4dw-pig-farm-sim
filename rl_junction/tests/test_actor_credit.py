import sys
import tempfile
import unittest
import contextlib
import io
import json
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stable_baselines3 import PPO
from test_paper_abcd import Toy
from actor_credit import CreditPolicy, CreditGaussian, CreditEnv, alignment_cost, residual_projection_cost, projected_command
from phase_junction_bc import OBS_SIZE
from phase_junction_bc import digest


class Checks(unittest.TestCase):
    def test_inactive_control_has_no_score_or_gradient(self):
        dist = CreditGaussian(2)
        means = torch.tensor([[.1, .2], [.3, .4], [.5, .6]], requires_grad=True)
        log_std = torch.tensor([-2., -2.], requires_grad=True)
        dist.mask = torch.tensor([[False,False],[False,True],[True,True]])
        dist.proba_distribution(means, log_std)
        actions = torch.tensor([[100.,-100.],[100.,.1],[.1,.1]])
        a = dist.log_prob(actions)
        self.assertEqual(a[0].item(), 0.)
        self.assertEqual(dist.entropy()[0].item(), 0.)
        a.sum().backward()
        self.assertTrue(torch.equal(means.grad[0], torch.zeros(2)))
        self.assertEqual(means.grad[1,0].item(), 0.)
        self.assertNotEqual(means.grad[1,1].item(), 0.)
        self.assertTrue(torch.equal(dist.mode()[0], torch.zeros(2)))

    def test_native_update_save_load_and_turn_mask(self):
        torch.set_num_threads(1)
        kwargs = dict(architecture='mlp',mean=[0.]*OBS_SIZE,std=[1.]*OBS_SIZE,net_arch=dict(pi=[16],vf=[16]))
        model = PPO(CreditPolicy,Toy(),n_steps=32,batch_size=16,n_epochs=1,policy_kwargs=kwargs)
        obs,_ = model.env.envs[0].unwrapped.reset()
        obs['actor'][7*OBS_SIZE+161] = 1.;obs['actor'][-1]=1.
        action = model.predict(obs,deterministic=True)[0]
        self.assertEqual(action[0], 0.)
        inactive = {k:v.copy() for k,v in obs.items()};inactive['actor'][-1]=0.
        np.testing.assert_array_equal(model.predict(inactive)[0], [0.,0.])
        model.learn(32)
        with tempfile.TemporaryDirectory() as tmp:
            model.save(Path(tmp)/'model')
            restored = PPO.load(Path(tmp)/'model',device='cpu')
            np.testing.assert_array_equal(model.predict(obs,deterministic=True)[0], restored.predict(obs,deterministic=True)[0])

    def test_projection_penalty_is_incremental_not_baseline(self):
        base=np.array([.1,.2]);projected=np.array([.07,0.])
        self.assertEqual(residual_projection_cost(base,np.zeros(2),projected,projected),0.)
        delta=np.array([.01,.02])
        self.assertAlmostEqual(residual_projection_cost(base,delta,projected,projected+delta),0.)
        self.assertLess(residual_projection_cost(base,delta,projected,projected),0.)

    def test_projected_command_keeps_existing_limits(self):
        c=SimpleNamespace(cfg=SimpleNamespace(turn_speed=.6,cruise_speed=.3,confirm_frames=3),
            turn_reposition_attempts=0,ENTRY_STATES=('ENTRY_LEFT',),exit_stable_frames=0,
            project_local=lambda x:x)
        np.testing.assert_allclose(projected_command(c,[.4,.9],'ENTRY_LEFT'),[.07,.6])
        c.exit_stable_frames=3
        np.testing.assert_allclose(projected_command(c,[.4,.9],'ENTRY_LEFT'),[.12,.6])

    def test_alignment_uses_valid_geometry_and_bounded_cost(self):
        self.assertIsNone(alignment_cost(None))
        self.assertEqual(alignment_cost((0.,0.)),0.)
        self.assertGreater(alignment_cost((.05,.06)),alignment_cost((.01,.01)))
        self.assertEqual(alignment_cost((10.,10.)),4.)
        with self.assertRaises(ValueError):alignment_cost((float('nan'),0.))

    def test_worker_native_resume_and_live_records(self):
        from paper_abcd_models import PaperActorCritic
        from train_actor_credit import train
        from rough_demo_common import Case
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);bc=r/'bc';bc.write_bytes(b'frozen');anchor=r/'anchor';anchor.write_bytes(b'anchor')
            p=PPO(PaperActorCritic,Toy(),n_steps=32,batch_size=16,n_epochs=1,
                  policy_kwargs=dict(architecture='mlp',mean=[0.]*OBS_SIZE,std=[1.]*OBS_SIZE,net_arch=dict(pi=[16],vf=[16])))
            p.learn(32);p.save(r/'parent')
            (r/'training.json').write_text(json.dumps(dict(model_sha256=digest(r/'parent.zip'),
                paper_bc_sha256=digest(bc),architecture='mlp',case_cursor=0)))
            case=Case('RIGHT_ENTER',1,'train','toy',0.,0.,0.,.3)
            with patch('train_actor_credit.PaperEnv',side_effect=lambda *a,**kw:Toy()),contextlib.redirect_stdout(io.StringIO()):
                cp=train(anchor,bc,r/'parent.zip',[case],22,r/'run',256,pilot=False)
            meta=json.loads(cp.with_name('training.json').read_text())
            self.assertEqual(meta['steps'],288)
            self.assertFalse(meta['pilot'])
            self.assertEqual(meta['environment'],'PaperEnv (identical to original arm)')
            restored=PPO.load(cp,device='cpu')
            self.assertIsInstance(restored.policy,CreditPolicy)
            self.assertTrue(list((r/'run/metrics').glob('events.out.tfevents.*')))
            self.assertTrue(list((r/'run/critic_arrays').glob('*.npz')))

    def test_reward_wrapper_uses_wall_fit_not_privileged_pose(self):
        from paper_abcd_env import PaperEnv
        from rough_demo_common import Case
        env=CreditEnv.__new__(CreditEnv)
        env.phase='ENTRY_LEFT';env.owned=True;env.objective=True
        env.last_history=np.zeros((8,OBS_SIZE),np.float32);env.bc=lambda _:np.zeros(2)
        env.episode=1;env.steps=1;env.case=Case('RIGHT_ENTER',1,'train','toy',0.,0.,0.,.3)
        env.credit_log=io.StringIO();env.features=object()
        env.c=SimpleNamespace(cfg=SimpleNamespace(turn_speed=.6,cruise_speed=.3,confirm_frames=3),
            turn_reposition_attempts=0,ENTRY_STATES=('ENTRY_LEFT',),exit_stable_frames=0,
            project_local=lambda x:x,relocalization=None,obstacle=None,entry_phase='WALL_CONFIRM')
        info=dict(reward_components=dict(progress=0.,time=0.,projection=0.,terminal=20.),
                  blocked=False,success=True,world_pose_privileged=[999.,999.,999.])
        with patch.object(PaperEnv,'step',return_value=({},20.,True,False,info)),patch('actor_credit.incoming_corridor',return_value=(.02,.06)):
            _,reward,_,_,result=env.step(np.zeros(2))
        expected=alignment_cost((.02,.06))
        self.assertAlmostEqual(reward,20.-2.01*expected)
        self.assertEqual(result['legacy_reward'],20.)
        self.assertEqual(json.loads(env.credit_log.getvalue())['reward_components'],result['reward_components'])

    def test_blocked_step_gets_no_new_projection_or_alignment_penalty(self):
        from paper_abcd_env import PaperEnv
        from rough_demo_common import Case
        env=CreditEnv.__new__(CreditEnv);env.phase='TURN_MAIN';env.owned=False;env.objective=True
        env.episode=1;env.steps=1;env.case=Case('RIGHT_RETURN',1,'train','toy',0.,0.,0.,.3)
        env.credit_log=io.StringIO();env.c=SimpleNamespace(relocalization=None,obstacle='WAIT')
        info=dict(reward_components=dict(progress=0.,time=0.,projection=0.,terminal=0.),blocked=True,success=False)
        with patch.object(PaperEnv,'step',return_value=({},0.,False,False,info)),patch('actor_credit.incoming_corridor') as walls:
            _,reward,_,_,result=env.step(np.zeros(2))
        walls.assert_not_called();self.assertEqual(reward,0.)
        self.assertEqual(result['reward_components']['exit_alignment'],0.)


if __name__ == '__main__':unittest.main()
