"""Read-only physics diagnostics around the unchanged residual environment."""
import json
import numpy as np
from sac_residual import CheckedSACEnv


class DiagnosticSACEnv(CheckedSACEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.physics_log = (self.output/'physics.jsonl').open('w', buffering=1)

    def snapshot(self):
        e = self.env
        v = e.odom.twist.twist
        return dict(pose=e.pose.tolist(), z=float(e.pose_z), roll=float(e.roll),
                    pitch=float(e.pitch), pose_stamp=float(e.pose_stamp),
                    scan_stamp=float(e.scan_stamp), sim_time=float(e.sim_time),
                    measured=[float(v.linear.x), float(v.angular.z)])

    def _prepare(self):
        result = super()._prepare()
        # Capture before the terminal zero-command/settling steps overwrite tilt.
        self.decision_physics = self.snapshot()
        return result

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.physics_log.write(json.dumps(dict(event='reset', episode=self.episode,
            task=self.case.task, **self.decision_physics))+'\n')
        return result

    def step(self, action):
        before = self.decision_physics.copy()
        base = self.bc(self.last_history).tolist() if self.owned else None
        result = super().step(action)
        info = result[4]
        row = dict(event='step', episode=self.episode, step=self.steps,
            task=self.case.task, case_seed=self.case.seed, before=before,
            decision=self.decision_physics.copy(), after_settle=self.snapshot(),
            requested_action=np.asarray(action).tolist(), base_command=base,
            **{k:info[k] for k in ('phase','next_phase','residual','executed',
                'projection','blocked','reason','reward_components')})
        self.physics_log.write(json.dumps(row)+'\n')
        return result

    def close(self):
        try:
            super().close()
        finally:
            self.physics_log.close()
