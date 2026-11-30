import math
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bounded_alignment import BoundedAlignmentController,rotation_sweep_mask,AlignmentResidualEnv
from navigation import load_config,safe_command


def points(*xy):
    xy=np.asarray(xy,dtype=float)
    return SimpleNamespace(ranges=np.linalg.norm(xy,axis=1),angles=np.arctan2(xy[:,1],xy[:,0]))


class Checks(unittest.TestCase):
    def controller(self):
        cfg=replace(load_config(Path(__file__).resolve().parents[2]/'rl_pig_pen/patrol_config_right_then_left.json'),control_dt=.5)
        c=BoundedAlignmentController(cfg,lambda x:np.zeros(2))
        c.state='RETURN_CENTER';c.last_stamp=2.;c.observation_stamp=1.75
        c.measured_stamp=2.;c.measured=np.zeros(2)
        # Incoming alignment error 18 degrees, well outside turn centre.
        a=math.radians(18)
        c.tracker=SimpleNamespace(stamp=2.,incoming_axis=a,
            geometry=SimpleNamespace(centre=-1.2*np.array([math.cos(a),math.sin(a)])))
        return c

    def test_small_alignment_allows_clear_sweep_inside_full_circle(self):
        c=self.controller();f=points((0.,.316))
        self.assertTrue(safe_command((0.,.3),f,c.cfg,allow_reverse=True)[1])
        out,blocked=c.guard_command((0.,.3),f)
        self.assertFalse(blocked);np.testing.assert_array_equal(out,[0.,.3])
        self.assertGreater(abs(c.diagnostics['alignment_sweep_rad']),math.radians(18))

    def test_corner_sweep_and_current_body_contact_still_stop(self):
        c=self.controller()
        self.assertTrue(c.guard_command((0.,.3),points((.22,.25)))[1])
        self.assertTrue(c.guard_command((0.,.3),points((.1,.1)))[1])

    def test_inner_and_execution_guards_agree_including_float32_limit(self):
        c=self.controller();f=points((0.,.316));command=np.array([0.,.3],np.float32)
        inner=c._safe(command,f)
        env=AlignmentResidualEnv.__new__(AlignmentResidualEnv);env.c=c;env.features=f
        outer,blocked=env._guard_command(command)
        self.assertFalse(blocked);np.testing.assert_array_equal(inner,outer)
        self.assertEqual(env.last_execution_guard['mode'],'bounded_alignment')

    def test_full_turn_probe_at_center_and_stale_or_opposing_motion_keep_circle(self):
        f=points((0.,.316))
        for modify in (lambda c:setattr(c,'state','TURN_MAIN'),
                       lambda c:setattr(c.tracker.geometry,'centre',np.zeros(2)),
                       lambda c:setattr(c,'measured_stamp',1.),
                       lambda c:setattr(c.tracker,'stamp',1.),
                       lambda c:setattr(c,'measured',np.array([.02,0.])),
                       lambda c:setattr(c,'measured',np.array([0.,-.1]))):
            c=self.controller();modify(c)
            self.assertIsNone(c.alignment_envelope((0.,.3)))
            self.assertTrue(c.guard_command((0.,.3),f)[1])

    def test_signed_sweep_and_geometry_padding_cover_dense_intermediate_angles(self):
        c=self.controller();rng=np.random.default_rng(5);xy=rng.uniform(-.4,.4,(1000,2));f=points(*xy)
        for angle in (.35,-.35):
            mask,_=rotation_sweep_mask(f,c.cfg,angle);truth=np.zeros(len(xy),bool)
            for theta in np.linspace(0.,angle,2001):
                co,si=math.cos(theta),math.sin(theta)
                truth|=(np.abs(co*xy[:,0]+si*xy[:,1])<=c.cfg.half_length+c.cfg.collision_margin)&(np.abs(-si*xy[:,0]+co*xy[:,1])<=c.cfg.half_width+c.cfg.collision_margin)
            self.assertTrue(np.all(mask[truth]))
        with self.assertRaises(ValueError):rotation_sweep_mask(f,c.cfg,math.pi/2)


if __name__=='__main__':unittest.main()
