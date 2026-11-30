"""Opt-in small centering alignment; original full-turn safety stays unchanged."""
import math
import numpy as np
from fresh_critic import FreshCriticEnv
from navigation import command_clearance_masks, safe_command, wrap_angle
from phase_junction_recovery import RecoveringPhaseJunctionController


def rotation_sweep_mask(features, cfg, signed_angle):
    if not math.isfinite(signed_angle) or abs(signed_angle)>math.pi/4:
        raise ValueError('Bounded alignment sweep must be finite and <=45 degrees')
    x=features.ranges*np.cos(features.angles); y=features.ranges*np.sin(features.angles)
    count=max(1,int(math.ceil(abs(signed_angle)/math.radians(1.))))
    step=abs(signed_angle)/count
    length=cfg.half_length+cfg.collision_margin; width=cfg.half_width+cfg.collision_margin
    # Every point of the padded body moves <= radius*delta between samples.
    # This padding covers intermediate orientations, not just the sampled ones.
    padding=math.hypot(length,width)*step/2+1e-6
    mask=np.zeros(features.ranges.shape,dtype=bool)
    for theta in np.linspace(0.,signed_angle,count+1):
        c,s=math.cos(theta),math.sin(theta)
        bx=c*x+s*y; by=-s*x+c*y
        mask|=(np.abs(bx)<=length+padding)&(np.abs(by)<=width+padding)
    return mask,padding


class BoundedAlignmentController(RecoveringPhaseJunctionController):
    MAX_ALIGNMENT=math.radians(25.)
    MAX_SWEEP=math.pi/4
    ANGULAR_BRAKE=.6  # Explicit experimental assumption, rad/s^2.
    ANGLE_MARGIN=math.radians(2.)

    def alignment_envelope(self,command):
        v,w=map(float,command)
        if (self.state not in ('CENTER','RETURN_CENTER') or self.tracker is None
            or self.obstacle is not None or self.relocalization is not None or self.external_paused
            or self.failure or self.centre_retreat or v!=0. or not 0.<abs(w)<=.3+1e-6):return None
        # Parent command() updates last_stamp before its internal safety call;
        # observation_stamp is updated later when the BC history is built.
        stamp=self.last_stamp
        if (stamp is None or self.measured_stamp is None or abs(stamp-self.measured_stamp)>.15
            or abs(self.tracker.stamp-stamp)>.15 or abs(self.measured[0])>.008
            or abs(self.measured[1])>.35 or float(self.measured[1])*w < -1e-4):return None
        incoming=self.tracker.incoming_axis
        centre=np.asarray(self.tracker.geometry.centre)
        distance=float(np.linalg.norm(centre))
        # A guard probe at the actual turn centre must still test a full turn.
        if distance<=self.cfg.junction_centre_tolerance:return None
        along=float(centre@np.array([math.cos(incoming),math.sin(incoming)]))
        lateral=float(centre@np.array([-math.sin(incoming),math.cos(incoming)]))
        sign=-1 if along<0 else 1
        heading=wrap_angle(incoming+sign*np.clip(math.atan2(lateral,max(abs(along),.08)),-.55,.55))
        if not 0.<abs(heading)<=self.MAX_ALIGNMENT or heading*w<=0.:return None
        # Cover target alignment plus reaction time, stopping angle and margin.
        speed=max(abs(w),abs(float(self.measured[1])))
        reaction=speed*self.cfg.control_dt
        braking=speed**2/(2*self.ANGULAR_BRAKE)
        sweep=abs(heading)+reaction+braking+self.ANGLE_MARGIN
        if sweep>self.MAX_SWEEP:return None
        return dict(alignment_target_rad=float(heading),alignment_sweep_rad=math.copysign(sweep,w),
            alignment_reaction_rad=reaction,alignment_braking_rad=braking,
            alignment_angular_brake_rad_s2=self.ANGULAR_BRAKE)

    def guard_command(self,command,features):
        envelope=self.alignment_envelope(command)
        if envelope is None:
            output,blocked=safe_command(command,features,self.cfg,allow_reverse=True)
            self.last_guard=dict(mode='original',blocked=blocked,
                details=super()._clearance_details(command,features))
            return output,blocked
        masks,_=command_clearance_masks(command,features,self.cfg,check_turn_clearance=False)
        masks['alignment_sweep'],padding=rotation_sweep_mask(features,self.cfg,envelope['alignment_sweep_rad'])
        blocked=any(np.any(mask) for mask in masks.values())
        self.diagnostics.update(envelope,alignment_sample_padding_m=padding,
            clearance_mode='bounded_alignment',alignment_blocked=bool(blocked))
        self.last_guard=dict(mode='bounded_alignment',blocked=bool(blocked),
            details=self._clearance_details(command,features))
        return (np.zeros(2) if blocked else np.asarray(command,dtype=float)),bool(blocked)

    def _safe(self,command,features):
        output,blocked=self.guard_command(command,features)
        if blocked:return self.stop_for_obstacle(command,features)
        return output

    def _clearance_details(self,command,features):
        envelope=self.alignment_envelope(command)
        if envelope is None:return super()._clearance_details(command,features)
        masks,metrics=command_clearance_masks(command,features,self.cfg,check_turn_clearance=False)
        masks['alignment_sweep'],padding=rotation_sweep_mask(features,self.cfg,envelope['alignment_sweep_rad'])
        hits=[]
        for name,mask in masks.items():
            indices=np.flatnonzero(mask)
            if len(indices):
                i=int(indices[np.argmin(features.ranges[indices])]);r=float(features.ranges[i]);a=float(features.angles[i])
                hits.append(dict(guard=name,ray_index=i,range_m=r,angle_deg=math.degrees(a),x_m=r*math.cos(a),y_m=r*math.sin(a)))
        return dict(requested_v=float(command[0]),requested_w=float(command[1]),**metrics,**envelope,
            alignment_sample_padding_m=padding,clearance_mode='bounded_alignment',
            footprint_half_length_m=self.cfg.half_length+self.cfg.collision_margin,
            footprint_half_width_m=self.cfg.half_width+self.cfg.collision_margin,clearance_hits=hits)


class AlignmentResidualEnv(FreshCriticEnv):
    def _make_controller(self):return BoundedAlignmentController(self.env.cfg,self.bc)
    def _guard_command(self,command):
        result=self.c.guard_command(command,self.features)
        self.last_execution_guard=dict(self.c.last_guard)
        return result
