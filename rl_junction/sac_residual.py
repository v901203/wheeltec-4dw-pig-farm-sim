"""SAC residual experiment; retain the frozen BC, observations and external guards."""
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.sac.policies import SACPolicy
from stable_baselines3.common.policies import ContinuousCritic
from fresh_critic import BranchExtractor, FreshCriticEnv
from residual_phase_env import RESIDUAL_LIMIT


class ResidualSACPolicy(SACPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.update(features_extractor_class=BranchExtractor,
                      features_extractor_kwargs=dict(key='actor'),
                      share_features_extractor=False)
        super().__init__(*args, **kwargs)

    def make_critic(self, features_extractor=None):
        # Q(s,a) gets fresh causal history; actor keeps the PPO observation contract.
        extractor = BranchExtractor(self.observation_space, key='critic')
        kwargs = self._update_features_extractor(self.critic_kwargs, extractor)
        return ContinuousCritic(**kwargs).to(self.device)


class ResidualSAC(SAC):
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # Standard SAC uses uniform random actions before learning_starts.
        # Use the small-noise zero-residual actor from the very first step instead.
        return super()._sample_action(0, action_noise, n_envs)


def make_model(env, seed=20261123):
    model = ResidualSAC(ResidualSACPolicy, env, seed=seed, device='cpu',
        learning_rate=1e-4, buffer_size=4096, learning_starts=64,
        batch_size=64, train_freq=1, gradient_steps=1, gamma=.99,
        tau=.005, ent_coef=.001,
        policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh))
    with torch.no_grad():
        model.actor.mu.weight.zero_(); model.actor.mu.bias.zero_()
        model.actor.log_std.weight.zero_(); model.actor.log_std.bias.fill_(-2.3)
    return model


def check_transition(info):
    delta = np.asarray(info['residual'], dtype=float)
    executed = np.asarray(info['executed'], dtype=float)
    if delta.shape != (2,) or executed.shape != (2,) or not np.isfinite([*delta, *executed]).all():
        raise RuntimeError('Invalid SAC residual/executed command')
    if np.any(np.abs(delta) > RESIDUAL_LIMIT + 1e-7):
        raise RuntimeError('SAC exceeded residual contract')
    if info['phase'] in ('TURN_LEFT', 'TURN_MAIN') and abs(delta[0]) > 1e-7:
        raise RuntimeError('SAC violated pure-rotation contract')
    if info['blocked'] and np.any(np.abs(executed) > 1e-7):
        raise RuntimeError('Blocked command was executed')


class CheckedSACEnv(FreshCriticEnv):
    def step(self, action):
        result = super().step(action)
        check_transition(result[4])
        return result
