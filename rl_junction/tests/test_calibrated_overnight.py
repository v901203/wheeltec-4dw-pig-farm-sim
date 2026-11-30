import sys
import unittest
import contextlib
import io
import json
import tempfile
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from continue_calibrated_overnight import can_start_chunk,validation_regressed,rank_validation


def entry(success=1.,stationary=1.,offset=.02):
    return dict(summary=dict(success=success,final_stationary=stationary,exit_offset_m=offset,
        fsm_fraction=0.,motion_sim_seconds=26.))


class Checks(unittest.TestCase):
    def test_reserves_validation_and_cleanup_before_deadline(self):
        self.assertTrue(can_start_chunk(0,2400,600,600))
        self.assertFalse(can_start_chunk(0,1600,600,600))
        self.assertFalse(can_start_chunk(2400,2400,1,1))
    def test_single_noisy_failure_does_not_abort_but_repeated_decline_does(self):
        self.assertFalse(validation_regressed([entry(),entry(.875)]))
        self.assertFalse(validation_regressed([entry(),entry(.75)]))
        self.assertTrue(validation_regressed([entry(),entry(.75),entry(.75)]))
        self.assertTrue(validation_regressed([entry(),entry(stationary=.875)]))
    def test_checkpoint_selection_prioritizes_success_and_verified_stop(self):
        self.assertGreater(rank_validation(entry(offset=.03)),rank_validation(entry(.875,offset=.001)))
        self.assertGreater(rank_validation(entry()),rank_validation(entry(stationary=.875,offset=.001)))

    def test_two_chunks_preserve_optimizer_and_shared_tensorboard_global_steps(self):
        import torch
        from stable_baselines3 import PPO
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from test_residual_resume import TinyEnv
        from test_fresh_critic import DictTiny
        import train_fresh_critic as trainer
        from phase_junction_bc import digest
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc';bc.write_bytes(b'fixed')
            parent=PPO('MlpPolicy',TinyEnv(bc,root),n_steps=64,batch_size=32,n_epochs=1,
                policy_kwargs=dict(net_arch=[16]),seed=1)
            parent.learn(64);parent.save(root/'residual_ppo')
            (root/'training.json').write_text(json.dumps(dict(complete=True,steps=64,
                bc_sha256=digest(bc),residual_limits=trainer.RESIDUAL_LIMIT.tolist())))
            checkpoint=root/'residual_ppo.zip';last_step=64
            def factory(bc,output,*args,**kwargs):
                env=DictTiny(TinyEnv(bc,output));env.bc_hash=digest(bc);return env
            for index in range(2):
                folder=root/f'chunk{index}'
                args=['trainer','--bc',str(bc),'--resume',str(checkpoint),'--output',str(folder),
                    '--critic-mode','fresh','--steps','256','--shared-tensorboard',str(root/'shared')]
                with patch.object(sys,'argv',args),patch.object(trainer,'FreshCriticEnv',factory),contextlib.redirect_stdout(io.StringIO()):
                    trainer.main()
                checkpoint=folder/'residual_ppo.zip';loaded=PPO.load(checkpoint,device='cpu')
                self.assertEqual(loaded.num_timesteps,last_step+256);last_step+=256
                metadata=json.loads((folder/'training.json').read_text())
                self.assertFalse(metadata['critic_optimizer_reset'])
                actor_steps=[float(loaded.policy.optimizer.state[p]['step']) for p in loaded.policy.action_net.parameters()]
                self.assertTrue(all(s>0 for s in actor_steps))
            values=EventAccumulator(str(root/'shared/critic'));values.Reload()
            self.assertEqual({v.step for v in values.Scalars('critic/post/global/mse')},{320,576})
            train=EventAccumulator(str(root/'shared/training'));train.Reload()
            self.assertTrue({320,576}.issubset({v.step for v in train.Scalars('train/value_loss')}))


if __name__=='__main__':unittest.main()
