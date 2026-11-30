"""Critic-only observation experiment; frozen BC and actor contract stay intact."""
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from residual_phase_env import ResidualPhaseEnv


def split_observation(actor, history, owned, mode):
    actor = np.asarray(actor, dtype=np.float32)
    if mode not in ('cached', 'fresh'):
        raise ValueError('Unknown critic mode')
    critic = actor.copy()
    if mode == 'fresh':
        live = np.asarray(history, dtype=np.float32).ravel()
        if live.size != actor.size - 1 or not np.isfinite(live).all():
            raise ValueError('Missing or invalid current controller history')
        critic = np.r_[live, float(owned)].astype(np.float32)
    return dict(actor=actor.copy(), critic=critic)


class FreshCriticEnv(ResidualPhaseEnv):
    def __init__(self, *args, critic_mode='fresh', **kwargs):
        if critic_mode not in ('cached', 'fresh'):
            raise ValueError('Unknown critic mode')
        self.critic_mode = critic_mode
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Dict(dict(
            actor=self.observation_space, critic=self.observation_space))

    def _prepare(self):
        actor = super()._prepare()
        # command() builds this history from current LiDAR/odometry even when
        # FSM owns control. Never use world pose, terminal reward or future data.
        if self.c.observation_stamp != self.env.scan_stamp:
            raise RuntimeError('Controller history does not match current scan')
        return split_observation(actor, self.c.history, self.owned, self.critic_mode)

    def step(self, action):
        task = self.case.task
        obs, reward, done, truncated, info = super().step(action)
        return obs, reward, done, truncated, dict(info, diagnostic_task=task)


class BranchExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, key='actor'):
        super().__init__(observation_space, int(np.prod(observation_space[key].shape)))
        self.key = key

    def forward(self, observations):
        return observations[self.key]


class AsymmetricPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.update(features_extractor_class=BranchExtractor,
                      features_extractor_kwargs=dict(key='actor'),
                      share_features_extractor=False)
        super().__init__(*args, **kwargs)
        # Parameter-free routing: trainable names, shapes and order stay equal.
        self.vf_features_extractor = BranchExtractor(self.observation_space, 'critic').to(self.device)


def reset_critic_optimizer(model):
    """Matched experiment: clear only critic moments, preserve actor continuity."""
    parameters = list(model.policy.mlp_extractor.value_net.parameters())+list(model.policy.value_net.parameters())
    for parameter in parameters:
        model.policy.optimizer.state.pop(parameter, None)


def migrate_parent(path, env, seed, algorithm=PPO):
    parent = PPO.load(path, device='cpu')
    model = algorithm(AsymmetricPolicy, env, seed=seed, device='cpu',
        learning_rate=parent.learning_rate, n_steps=256, batch_size=parent.batch_size,
        n_epochs=parent.n_epochs, gamma=parent.gamma, gae_lambda=parent.gae_lambda,
        clip_range=parent.clip_range, clip_range_vf=parent.clip_range_vf,
        normalize_advantage=parent.normalize_advantage, ent_coef=parent.ent_coef,
        vf_coef=parent.vf_coef, max_grad_norm=parent.max_grad_norm,
        use_sde=parent.use_sde, sde_sample_freq=parent.sde_sample_freq,
        target_kl=parent.target_kl, policy_kwargs=parent.policy_kwargs)
    old = list(parent.policy.named_parameters())
    new = list(model.policy.named_parameters())
    if [(k, tuple(v.shape)) for k, v in old] != [(k, tuple(v.shape)) for k, v in new]:
        raise ValueError('Cannot preserve optimizer: parameter layout differs')
    model.policy.load_state_dict(parent.policy.state_dict(), strict=True)
    model.policy.optimizer.load_state_dict(parent.policy.optimizer.state_dict())
    model.num_timesteps = parent.num_timesteps
    model._n_updates = parent._n_updates
    for (_, expected), (_, actual) in zip(old, new):
        if not torch.equal(expected, actual):
            raise RuntimeError('Migration changed trainable weights')
    return model
