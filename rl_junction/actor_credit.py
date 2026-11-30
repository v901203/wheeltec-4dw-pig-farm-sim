"""Experimental causal action credit and alignment objective; old study untouched."""
from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution
from paper_abcd_models import PaperActorCritic
from paper_abcd_env import PaperEnv
from residual_phase_env import RESIDUAL_LIMIT, bounded_residual
from phase_junction_bc import HISTORY, OBS_SIZE
from lidar_patrol_right_then_left import incoming_corridor


def action_mask(observations):
    raw = observations['actor']
    history = raw[..., :-1].reshape(-1, HISTORY, OBS_SIZE)
    owned = raw[..., -1] > .5
    turning = (history[:, -1, 161:163] > .5).any(-1)
    return torch.stack((owned & ~turning, owned), dim=-1)


class CreditGaussian(DiagGaussianDistribution):
    """Product density over actual stochastic controls; dummy controls have no score."""
    mask = None

    def log_prob(self, actions):
        return torch.where(self.mask, self.distribution.log_prob(actions), 0.).sum(-1)

    def entropy(self):
        return torch.where(self.mask, self.distribution.entropy(), 0.).sum(-1)

    def sample(self):
        return torch.where(self.mask, self.distribution.rsample(), 0.)

    def mode(self):
        return torch.where(self.mask, self.distribution.mean, 0.)


class CreditPolicy(PaperActorCritic):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_dist = CreditGaussian(2)

    def forward(self, obs, deterministic=False):
        self.action_dist.mask = action_mask(obs)
        return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        self.action_dist.mask = action_mask(obs)
        return super().evaluate_actions(obs, actions)

    def get_distribution(self, obs):
        self.action_dist.mask = action_mask(obs)
        return super().get_distribution(obs)


def projected_command(controller, request, phase):
    """Same existing projection and bounds; no removed safety checks."""
    angular = min(controller.cfg.turn_speed, .25) if controller.turn_reposition_attempts else controller.cfg.turn_speed
    bounded = np.clip(request, [-min(.4, controller.cfg.cruise_speed), -angular],
                      [min(.4, controller.cfg.cruise_speed), angular])
    result = controller.project_local(bounded)
    if phase in controller.ENTRY_STATES:
        limit = .12 if controller.exit_stable_frames >= controller.cfg.confirm_frames else .07
        result[0] = np.clip(result[0], -limit, limit)
    return result


def residual_projection_cost(base, delta, projected_base, projected_request):
    # Penalize only the residual lost at projection. Zero residual has zero cost,
    # even when BC itself requires projection. No penalty for a safety wait.
    lost = (np.asarray(base)+delta-projected_request)-(np.asarray(base)-projected_base)
    return -.02*float(np.mean(np.minimum(np.square(lost/RESIDUAL_LIMIT), 1.)))


def alignment_cost(corridor):
    if corridor is None:
        return None
    yaw, doubled_lateral = corridor
    if not np.isfinite([yaw, doubled_lateral]).all():
        raise ValueError('Nonfinite wall geometry')
    return float(np.clip((doubled_lateral/2/.07)**2+(yaw/.1)**2, 0., 4.))


class CreditEnv(PaperEnv):
    def __init__(self, *args, objective=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.objective = objective
        # Legacy logs remain verbatim; final transitions contain the actual
        # training objective returned by this wrapper, aligned to critic_arrays.
        self.log.close()
        (self.output/'transitions.jsonl').rename(self.output/'legacy_transitions.jsonl')
        self.log = (self.output/'legacy_transitions.jsonl').open('a', buffering=1)
        self.credit_log = (self.output/'transitions.jsonl').open('w', buffering=1)

    def step(self, action):
        phase = self.phase; owned = self.owned
        zero_projected = request_projected = base = delta = None
        if owned:
            base = self.bc(self.last_history)
            request, delta = bounded_residual(base, action, phase)
            zero_projected = projected_command(self.c, base, phase)
            request_projected = projected_command(self.c, request, phase)
        obs, legacy_reward, done, truncated, info = super().step(action)
        info = dict(info)
        components = dict(info['reward_components'])
        valid = owned and not info['blocked'] and self.c.relocalization is None and self.c.obstacle is None
        cost = None
        # Fitted opposite walls must describe the exit corridor. Junction
        # cross-walls before WALL_CONFIRM must never provide this reward.
        if valid and phase in ('ENTRY_LEFT', 'EXIT_MAIN') and (
                self.c.entry_phase == 'WALL_CONFIRM' or info['success']):
            cost = alignment_cost(incoming_corridor(self.features, self.c.cfg))
        if self.objective:
            components['projection'] = residual_projection_cost(base, delta, zero_projected, request_projected) if valid else 0.
            components['exit_alignment'] = -.01*cost if cost is not None else 0.
            components['terminal_alignment'] = -2.*cost if info['success'] and cost is not None else 0.
        info.update(reward_components=components, legacy_reward=float(legacy_reward),
                    legacy_reward_components=dict(info['reward_components']),
                    active_action_mask=[bool(owned and not phase.startswith('TURN')), bool(owned)],
                    exit_alignment_cost=cost, objective_version='actor_credit_v1' if self.objective else 'legacy_reward_mask_only',
                    projected_bc=None if zero_projected is None else zero_projected.tolist(),
                    projected_request=None if request_projected is None else request_projected.tolist())
        reward = float(sum(components.values()))
        self.credit_log.write(json.dumps(dict(episode=self.episode, step=self.steps, case=asdict(self.case), **info))+'\n')
        return obs, reward, done, truncated, info

    def close(self):
        try:
            super().close()
        finally:
            self.credit_log.close()
