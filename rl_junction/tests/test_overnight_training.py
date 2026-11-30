import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_residual_overnight import selection,can_start


class OvernightChecks(unittest.TestCase):
    def plan(self,root,offset256,success256=1.,projection256=.6):
        def write(name,offset,success=1.,projection=.6):
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
            value=dict(complete=True,checkpoint='original.zip',summary=dict(success=success,
                final_stationary=1.,exit_offset_m=offset,projection_fraction=projection,motion_sim_seconds=25.))
            p.write_text(json.dumps(value));return str(p)
        parent=write('parent.json',.03)
        arms=[]
        for seed in (41,42,43):
            for length in (64,256):
                evaluation=write(f'{seed}_{length}/evaluation.json',.03 if length==64 else offset256,
                                 1. if length==64 else success256,.6 if length==64 else projection256)
                arms.append(dict(seed=seed,rollout=length,evaluation=evaluation,
                                 training=str(root/f'{seed}_{length}/training.json')))
        return dict(arms=arms,baseline=dict(ppo=parent))

    def test_keep64_for_noise_and_adopt256_only_for_clear_safe_gain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(selection(self.plan(root,.028))['rollout'],64)
            self.assertEqual(selection(self.plan(root,.02))['rollout'],256)
            self.assertEqual(selection(self.plan(root,.02,success256=.875))['rollout'],64)
            self.assertEqual(selection(self.plan(root,.02,projection256=.8))['rollout'],64)

    def test_incomplete_experiment_not_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan=self.plan(Path(tmp),.02);plan['arms'].pop()
            with self.assertRaises(ValueError):selection(plan)

    def test_reserve_validation_time_before_deadline(self):
        self.assertFalse(can_start(1000,2000,600,600))
        self.assertTrue(can_start(1000,4000,600,600))


if __name__=='__main__':unittest.main()
