import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_residual_resume import TinyEnv
from test_fresh_critic import DictTiny
from train_residual_sac import train,validate_sac_checkpoint
from stabilized_residual_sac import StabilizedResidualSAC
from continue_sac_overnight import choose_checkpoint,watch_failure
from residual_scene import isolated_training_bridge,SENSOR_BRIDGE


class Checks(unittest.TestCase):
    def test_watchdog_separates_crash_hang_deadline_and_normal_exit(self):
        self.assertEqual(watch_failure(False,False,0,0,900),'gazebo_process_exit')
        self.assertEqual(watch_failure(False,True,181,200,900),'no_transition_heartbeat')
        self.assertEqual(watch_failure(False,True,0,1900,900),'stage_watchdog')
        self.assertEqual(watch_failure(False,True,0,0,20),'deadline')
        self.assertIsNone(watch_failure(True,False,1900,2000,0))

    def test_sensor_recovery_is_scoped_to_domain_and_partition(self):
        args=[b'/opt/ros/humble/lib/ros_gz_bridge/parameter_bridge',SENSOR_BRIDGE.encode()]
        self.assertTrue(isolated_training_bridge(args,[b'ROS_DOMAIN_ID=47',b'IGN_PARTITION=4wd_env_47']))
        self.assertFalse(isolated_training_bridge(args,[b'ROS_DOMAIN_ID=48',b'IGN_PARTITION=4wd_env_47']))

    def test_real_resume_preserves_weights_moments_replay_and_global_tb_steps(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bc=root/'bc';bc.write_bytes(b'fixed')
            def factory(bc,output,*args,**kwargs):return DictTiny(TinyEnv(bc,output))
            with contextlib.redirect_stdout(io.StringIO()):
                first=train(bc,root/'first',512,1,env_factory=factory,variant='stabilized')
            parent=StabilizedResidualSAC.load(first,device='cpu')
            old_learn=StabilizedResidualSAC.learn;observed=[]
            def check(model,*args,**kwargs):
                self.assertEqual(model.num_timesteps,512);self.assertEqual(model.replay_buffer.size(),512)
                self.assertEqual(model._n_updates,parent._n_updates);self.assertEqual(model.actor_updates,parent.actor_updates)
                for a,b in zip(model.policy.parameters(),parent.policy.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
                for which in ('actor','critic'):
                    a=getattr(model,which).optimizer.state_dict();b=getattr(parent,which).optimizer.state_dict()
                    self.assertEqual(a['param_groups'],b['param_groups'])
                    for key,state in a['state'].items():
                        for field,value in state.items():torch.testing.assert_close(value,b['state'][key][field],rtol=0,atol=0)
                self.assertFalse(kwargs['reset_num_timesteps']);observed.append(True)
                return old_learn(model,*args,**kwargs)
            from unittest.mock import patch
            with patch.object(StabilizedResidualSAC,'learn',check),contextlib.redirect_stdout(io.StringIO()):
                second=train(bc,root/'second',128,2,env_factory=factory,variant='stabilized',resume=first,shared_tensorboard=root/'shared')
            self.assertTrue(observed)
            value=validate_sac_checkpoint(second,bc);self.assertEqual(value['steps'],640);self.assertEqual(value['updates'],128)
            loaded=StabilizedResidualSAC.load(second,device='cpu');loaded.load_replay_buffer(second.with_name('replay_buffer.pkl'))
            self.assertEqual(loaded.replay_buffer.size(),640)
            cp,steps=choose_checkpoint(root/'second',bc,first,640);self.assertEqual(cp,second.resolve());self.assertEqual(steps,640)
            events=EventAccumulator(str(root/'shared/training'));events.Reload()
            self.assertIn(640,{v.step for v in events.Scalars('train/critic_loss')})
            replay=second.with_name('replay_buffer.pkl');replay.write_bytes(b'partial corrupt save')
            with self.assertRaisesRegex(ValueError,'Corrupt'):validate_sac_checkpoint(second,bc)
            cp,steps=choose_checkpoint(root/'second',bc,first,640);self.assertEqual(steps,512)


if __name__=='__main__':unittest.main()
