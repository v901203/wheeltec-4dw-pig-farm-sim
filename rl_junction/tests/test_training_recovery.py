"""Offline recovery checks. Never retries an uncertain simulator command."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from stable_baselines3 import PPO
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from continue_residual_training import recoverable_error,recovery_checkpoint
from train_residual_phase import BoundaryCheckpoints,RESIDUAL_LIMIT,digest,validate_parent
from test_residual_resume import TinyEnv


class RecoveryChecks(unittest.TestCase):
    def test_only_transport_failures_are_retryable(self):
        self.assertTrue(recoverable_error('RuntimeError: Gazebo service timed out: /world/x/control'))
        self.assertFalse(recoverable_error('Resume requires the same frozen BC'))
        self.assertFalse(recoverable_error('RuntimeError: Invalid residual'))

    def test_optimizer_boundary_is_saved_and_loadable(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc.pt';bc.write_bytes(b'fixed-bc')
            model=PPO('MlpPolicy',TinyEnv(bc,root),n_steps=64,batch_size=32,n_epochs=1,
                      policy_kwargs=dict(net_arch=[16]),verbose=0)
            metadata=dict(starting_steps=0,bc_sha256=digest(bc),seed=1,
                          residual_limits=RESIDUAL_LIMIT.tolist())
            model.learn(192,callback=BoundaryCheckpoints(root,metadata))
            checkpoint=root/'checkpoints/step_000128/residual_ppo.zip'
            value=validate_parent(checkpoint,bc)
            self.assertEqual(value['steps'],128);self.assertFalse(value['chunk_complete'])
            loaded=PPO.load(checkpoint,device='cpu')
            self.assertEqual(loaded.num_timesteps,128)
            self.assertTrue(loaded.policy.optimizer.state_dict()['state'])
            self.assertEqual(model.num_timesteps,192)

    def test_recovery_uses_latest_valid_save_below_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc.pt';bc.write_bytes(b'fixed-bc')
            def save(folder,steps,complete=True):
                folder.mkdir(parents=True);p=folder/'residual_ppo.zip';p.write_bytes(b'test')
                (folder/'training.json').write_text(json.dumps(dict(steps=steps,complete=complete,
                    bc_sha256=digest(bc),residual_limits=RESIDUAL_LIMIT.tolist())))
                return p
            parent=save(root/'parent',512)
            chunk=root/'failed_chunk'
            best=save(chunk/'checkpoints/step_000768',768)
            save(chunk/'checkpoints/step_001024',1024)
            save(chunk/'checkpoints/step_000896',896,False)
            checkpoint,steps=recovery_checkpoint(chunk,bc,parent,1024)
            self.assertEqual(checkpoint,best.resolve());self.assertEqual(steps,768)


if __name__=='__main__':unittest.main()
