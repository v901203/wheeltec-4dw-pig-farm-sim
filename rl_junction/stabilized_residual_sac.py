"""Conservative SAC variant: normalized hidden layers and a zero-residual actor anchor.

The anchor is an actor regularizer, not a change to environment rewards or guards.
The fixed-alpha Bellman target remains SB3 SAC's entropy-regularized target.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3.common.utils import polyak_update
from sac_residual import ResidualSAC, ResidualSACPolicy


def hidden_network(size):
    return nn.Sequential(nn.Linear(size,64),nn.LayerNorm(64),nn.SiLU(),
                         nn.Linear(64,64),nn.LayerNorm(64),nn.SiLU())


class StabilizedSACPolicy(ResidualSACPolicy):
    def make_actor(self, features_extractor=None):
        actor=super().make_actor(features_extractor)
        actor.latent_pi=hidden_network(actor.features_dim).to(self.device)
        return actor

    def make_critic(self, features_extractor=None):
        critic=super().make_critic(features_extractor)
        networks=[]
        for i in range(critic.n_critics):
            q=nn.Sequential(hidden_network(critic.features_extractor.features_dim+2),nn.Linear(64,1)).to(self.device)
            setattr(critic,f'qf{i}',q);networks.append(q)
        critic.q_networks=networks
        return critic


def zero_residual_cost(mean):
    # Normalize by existing residual limits: both axes have equal anchor weight.
    return torch.tanh(mean).square().sum(dim=1).mean()


def exploration_anchor(log_std, target=-2.3):
    """Optional experiment: discourage stochastic noise drifting from small BC residuals."""
    return (log_std-target).square().mean()


class StabilizedResidualSAC(ResidualSAC):
    def __init__(self,*args,anchor_coef=1.,actor_start_steps=256,
                 actor_update_interval=2,actor_learning_rate=3e-5,**kwargs):
        self.anchor_coef=anchor_coef;self.actor_start_steps=actor_start_steps
        self.actor_update_interval=actor_update_interval;self.actor_learning_rate=actor_learning_rate
        self.actor_updates=0
        super().__init__(*args,**kwargs)

    def _setup_model(self):
        super()._setup_model()
        for group in self.actor.optimizer.param_groups:group['lr']=self.actor_learning_rate

    def train(self,gradient_steps,batch_size=64):
        # Keep SB3's replay, timeout handling, entropy target and Polyak update.
        # This variant deliberately supports fixed alpha only.
        if self.ent_coef_optimizer is not None:raise ValueError('Stabilized experiment requires fixed entropy coefficient')
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.critic.optimizer])
        for group in self.actor.optimizer.param_groups:group['lr']=self.actor_learning_rate
        critic_losses=[];actor_losses=[];anchor_costs=[];q_terms=[];grad_norms=[];std_costs=[]
        for index in range(gradient_steps):
            data=self.replay_buffer.sample(batch_size,env=self._vec_normalize_env)
            discounts=getattr(data,'discounts',None)
            if discounts is None:discounts=self.gamma
            alpha=self.ent_coef_tensor
            with torch.no_grad():
                action,log_prob=self.actor.action_log_prob(data.next_observations)
                next_q=torch.cat(self.critic_target(data.next_observations,action),dim=1).min(dim=1,keepdim=True).values
                target=data.rewards+(1-data.dones)*discounts*(next_q-alpha*log_prob.reshape(-1,1))
            current=self.critic(data.observations,data.actions)
            critic_loss=.5*sum(F.mse_loss(q,target) for q in current)
            if not torch.isfinite(critic_loss):raise RuntimeError('Nonfinite stabilized SAC critic loss')
            self.critic.optimizer.zero_grad();critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(),1.,error_if_nonfinite=True)
            self.critic.optimizer.step();critic_losses.append(float(critic_loss.detach()))
            update_number=self._n_updates+index+1
            if self.num_timesteps>=self.actor_start_steps and update_number%self.actor_update_interval==0:
                # Q weights stay fixed in actor optimization; dQ/da still flows.
                for parameter in self.critic.parameters():parameter.requires_grad_(False)
                try:
                    action,log_prob=self.actor.action_log_prob(data.observations)
                    minimum_q=torch.cat(self.critic(data.observations,action),dim=1).min(dim=1,keepdim=True).values
                    mean,log_std,_=self.actor.get_action_dist_params(data.observations)
                    anchor=zero_residual_cost(mean)
                    std_cost=exploration_anchor(log_std)
                    q_loss=(alpha*log_prob.reshape(-1,1)-minimum_q).mean()
                    actor_loss=(q_loss+self.anchor_coef*anchor+
                        getattr(self,'exploration_anchor_coef',0.)*std_cost)
                    if not torch.isfinite(actor_loss):raise RuntimeError('Nonfinite stabilized SAC actor loss')
                    self.actor.optimizer.zero_grad();actor_loss.backward()
                    norm=nn.utils.clip_grad_norm_(self.actor.parameters(),.5,error_if_nonfinite=True)
                    self.actor.optimizer.step();self.actor_updates+=1
                    actor_losses.append(float(actor_loss.detach()));anchor_costs.append(float(anchor.detach()))
                    q_terms.append(float(q_loss.detach()));grad_norms.append(float(norm))
                    std_costs.append(float(std_cost.detach()))
                finally:
                    for parameter in self.critic.parameters():parameter.requires_grad_(True)
            if index%self.target_update_interval==0:
                polyak_update(self.critic.parameters(),self.critic_target.parameters(),self.tau)
                polyak_update(self.batch_norm_stats,self.batch_norm_stats_target,1.)
        self._n_updates+=gradient_steps
        self.logger.record('train/n_updates',self._n_updates)
        self.logger.record('train/actor_updates',self.actor_updates)
        self.logger.record('train/actor_learning_rate',self.actor_learning_rate)
        self.logger.record('train/ent_coef',float(self.ent_coef_tensor))
        self.logger.record('train/critic_loss',np.mean(critic_losses))
        if actor_losses:
            for key,values in [('actor_loss',actor_losses),('anchor_cost',anchor_costs),
                               ('actor_sac_term',q_terms),('actor_gradient_norm',grad_norms),
                               ('exploration_anchor_cost',std_costs)]:
                self.logger.record('train/'+key,np.mean(values))


def make_stabilized_model(env,seed=20261123):
    model=StabilizedResidualSAC(StabilizedSACPolicy,env,seed=seed,device='cpu',
        learning_rate=1e-4,buffer_size=4096,learning_starts=128,batch_size=64,
        train_freq=4,gradient_steps=1,gamma=.99,tau=.005,ent_coef=.001,
        policy_kwargs=dict(net_arch=[64,64],activation_fn=nn.SiLU))
    with torch.no_grad():
        model.actor.mu.weight.zero_();model.actor.mu.bias.zero_()
        model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-2.3)
    return model


def policy_diagnostics(model):
    """Use only collected TRAIN replay observations; no RNG or validation data."""
    size=model.replay_buffer.size()
    if not size:return {}
    indices=np.linspace(0,size-1,min(size,256),dtype=int)
    observations={k:v[indices,0].copy() for k,v in model.replay_buffer.observations.items()}
    active=observations['actor'][:,-1]>.5
    if not active.any():active=np.ones(len(indices),dtype=bool)
    observations={k:v[active] for k,v in observations.items()}
    with torch.no_grad():
        obs=model.policy.obs_to_tensor(observations)[0]
        mean,log_std,_=model.actor.get_action_dist_params(obs)
        deterministic=torch.tanh(mean)
        return dict(samples=len(deterministic),
            near_limit_fraction=float((deterministic.abs()>.95).float().mean()),
            pre_tanh_abs_gt_2_fraction=float((mean.abs()>2).float().mean()),
            mean_squared_normalized_residual=float(deterministic.square().sum(1).mean()),
            mean_policy_std=float(log_std.exp().mean()),
            max_abs_linear_residual=float(deterministic[:,0].abs().max())*.03,
            max_abs_angular_residual=float(deterministic[:,1].abs().max())*.12,
            conditional_action_std=float(deterministic.std(0,unbiased=False).mean()))
