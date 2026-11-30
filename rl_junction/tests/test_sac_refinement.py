import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_residual_resume import TinyEnv
from test_fresh_critic import DictTiny
from stabilized_residual_sac import exploration_anchor,StabilizedResidualSAC
from train_residual_sac import train
from recheck_sac import aggregate,continuation_gate


class Checks(unittest.TestCase):
    def test_exploration_anchor_gradient_and_resume_persistence(self):
        torch.set_num_threads(1)
        log_std=torch.tensor([[-.8,-3.]],requires_grad=True)
        exploration_anchor(log_std).backward()
        self.assertGreater(log_std.grad[0,0],0.)
        self.assertLess(log_std.grad[0,1],0.)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);bc=p/'bc';bc.write_bytes(b'fixed')
            def factory(bc,output,*args,**kwargs):return DictTiny(TinyEnv(bc,output))
            with contextlib.redirect_stdout(io.StringIO()):
                parent=train(bc,p/'parent',512,1,env_factory=factory,variant='stabilized')
                child=train(bc,p/'child',128,2,env_factory=factory,variant='stabilized',resume=parent,refine=True)
            a=StabilizedResidualSAC.load(parent,device='cpu')
            b=StabilizedResidualSAC.load(child,device='cpu')
            self.assertEqual(b.num_timesteps,640)
            self.assertGreater(b.actor_updates,a.actor_updates)
            self.assertEqual(b.exploration_anchor_coef,.01)
            self.assertEqual(b.actor_learning_rate,1e-5)
            self.assertTrue(b.actor.optimizer.state)
            self.assertTrue(b.critic.optimizer.state)
            self.assertEqual(b.actor.optimizer.param_groups[0]['lr'],1e-5)
            self.assertTrue(json.loads(child.with_name('training.json').read_text())['refinement'])

    def test_failure_endpoint_not_counted_as_exit_accuracy_and_gate_blocks_tilt(self):
        good=dict(success=True,final_stationary=True,exit_offset_m=.03,
                  motion_sim_seconds=25.,reward=35.,case=dict(task='RIGHT_RETURN',seed=1),reason='success')
        bad=dict(good,success=False,exit_offset_m=.56,reason='excessive_tilt')
        data=aggregate([dict(episodes=[good,bad],summary=dict(success=.5))])
        self.assertEqual(data['successful_offset_m'],.03)
        self.assertEqual(data['success_rate'],.5)
        gate=continuation_gate(dict(bc=dict(data,success_rate=1.),best=data))
        self.assertFalse(gate['passed'])
        self.assertIn('candidate_tilt_requires_investigation',gate['reasons'])


if __name__=='__main__':unittest.main()
