import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collect_critic_recovery import recovery_plan,supervisor_snapshot,audit_episode
from evaluate_residual_validation import validation_cases


class Checks(unittest.TestCase):
    def test_plan_has_separate_training_and_diagnostic_cases(self):
        cases=recovery_plan()
        self.assertEqual(len(cases),24)
        self.assertEqual(sum(c.split=='train' for c in cases),16)
        self.assertEqual(sum(c.split=='diagnostic' for c in cases),8)
        self.assertEqual(cases,recovery_plan())
        self.assertFalse(set(c.seed for c in cases)&set(c.seed for c in validation_cases()))
        self.assertEqual(len(set(cases)),24)
        self.assertTrue(all(c.turn_disturbance_m==0 for c in cases))

    def test_snapshot_uses_current_supervisor_and_keeps_missing_timers_missing(self):
        c=SimpleNamespace(state='CENTER',full_owner='FSM_CORRECTION',correction_count=1,
            correction_started=12.,progress_stamp=11.,measured_stamp=19.95,turn_reposition_attempts=2,
            exit_stable_frames=0,progress_best=.05,relocalization=None,obstacle=None,external_paused=False,
            progress_metric=lambda:(.07,.015))
        before=dict(vars(c));s=supervisor_snapshot(c,20.)
        self.assertEqual(s['correction_elapsed_s'],8.)
        self.assertAlmostEqual(s['measured_age_s'],.05)
        self.assertEqual(vars(c),before)
        c.correction_started=None
        self.assertIsNone(supervisor_snapshot(c,20.)['correction_elapsed_s'])

    def test_failure_overestimation_uses_actual_returns_not_value_bootstrap(self):
        rows=[dict(reward=0.,value_before=15.,value_after=12.),
              dict(reward=-10.,value_before=15.,value_after=12.)]
        audit,target=audit_episode(rows,.5,True)
        np.testing.assert_array_equal(target,[-5.,-10.])
        self.assertEqual(audit['after']['negative_return_high_prediction_count'],2)
        self.assertGreater(audit['before']['full']['bias'],audit['after']['full']['bias'])
        audit,target=audit_episode(rows,.5,False)
        self.assertEqual(audit,{})
        self.assertTrue(np.isnan(target).all())


if __name__=='__main__':unittest.main()
