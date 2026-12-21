"""History velocity estimator plus current-proprioception Actor.

Architecture follows Fudan's ActorCriticSequence at commit 8204e853: detached
three-dimensional velocity estimate in the Actor and a separate supervised
encoder optimizer. Linear-velocity truth is confined to the privileged Critic
and encoder training targets. External inference accepts sensor history only.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.distributions import Normal

from rsl_rl.modules.actor_critic import ActorCritic, get_activation
from omniloco.core.observations.spatial import SPATIAL_FRAME_SIZE, SPATIAL_OBSERVATION_SIZE


class SpatialSequenceActorCritic(ActorCritic):
    is_sequence = True
    critic_uses_latent = False
    policy_schema = "mylegwheel_spatial_sequence_v1"

    def __init__(self, num_actor_obs, num_critic_obs, num_actions,
                 encoder_hidden_dims=(128, 64), latent_dim=3, release_signal=False, **kwargs):
        if type(release_signal) is not bool or num_actor_obs != SPATIAL_OBSERVATION_SIZE + release_signal or latent_dim != 3:
            raise ValueError("Spatial sequence schema requires 5x25 inputs, an optional release signal and a 3D velocity latent")
        super().__init__(SPATIAL_FRAME_SIZE + latent_dim, num_critic_obs, num_actions, **kwargs)
        if release_signal:
            first_layer = self.actor[0]
            first_layer.weight = nn.Parameter(nn.functional.pad(first_layer.weight.detach(), (0, 1)))
            first_layer.in_features += 1
        self.release_signal = release_signal
        self.latent_dim = latent_dim
        self.num_actor_obs, self.num_critic_obs = num_actor_obs, num_critic_obs
        dims = [SPATIAL_OBSERVATION_SIZE, *encoder_hidden_dims, latent_dim]
        if len(dims) < 3 or any(type(d) is not int or d < 1 for d in dims):
            raise ValueError("Encoder dimensions must be positive integers")
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(get_activation(kwargs.get("activation", "elu")))
        self.encoder = nn.Sequential(*layers)
        self.latent = None

    def encode(self, observation_history, **kwargs):
        if observation_history.shape[-1] != self.num_actor_obs:
            raise ValueError("Sequence encoder received the wrong observation size")
        return self.encoder(observation_history[:, :SPATIAL_OBSERVATION_SIZE])

    def actor_input(self, observations, latent):
        current = observations[:, SPATIAL_OBSERVATION_SIZE - SPATIAL_FRAME_SIZE:SPATIAL_OBSERVATION_SIZE]
        inputs = (current, latent, observations[:, SPATIAL_OBSERVATION_SIZE:]) if self.release_signal else (current, latent)
        return torch.cat(inputs, -1)

    def update_distribution(self, observations, observation_history=None):
        history = observations if observation_history is None else observation_history
        self.latent = self.encode(history)
        mean = self.actor(self.actor_input(observations, self.latent.detach()))
        self.distribution = Normal(mean, mean * 0. + self.std)

    def act(self, observations, observation_history=None, **kwargs):
        self.update_distribution(observations, observation_history)
        return self.distribution.sample()

    def get_latent(self):
        return self.latent

    def act_inference(self, observations, observation_history=None):
        # Do not return any truth or require an environment/critic object.
        history = observations if observation_history is None else observation_history
        latent = self.encode(history)
        return self.actor(self.actor_input(observations, latent))


def expand_release_signal_checkpoint(state, policy):
    """Preserve the original network and Adam moments, adding one zeroed Actor input."""
    name = 'actor.0.weight'
    weights = dict(state['model_state_dict'])
    original = weights[name]
    expanded = nn.functional.pad(original, (0, 1))
    if not policy.release_signal or policy.state_dict()[name].shape != expanded.shape:
        raise ValueError("Release signal transfer requires exactly one new Actor input")
    weights[name] = expanded
    optimizer = deepcopy(state['optimizer_state_dict'])
    actor_group = optimizer['param_groups'][0]['params']
    if len(actor_group) != len(list(policy.actor.parameters())):
        raise ValueError("Release signal transfer requires the matching Actor optimizer group")
    for key, value in optimizer['state'].get(actor_group[0], {}).items():
        if isinstance(value, torch.Tensor) and value.shape == original.shape:
            optimizer['state'][actor_group[0]][key] = nn.functional.pad(value, (0, 1))
    return weights, optimizer


def fold_standing_release(state, policy):
    """Fold a constant motion_target_zero=1 into the bias for a grid-to-motion resume."""
    audit = state['scenario_coverage_audit']
    columns = audit['counter_columns']
    if (not audit['counters'] or any(row[columns.index(k)] for row in audit['counters']
                                     for k in ('command_steps', 'stop_steps'))):
        raise ValueError('Folding requires a standing-only source')
    weights = dict(state['model_state_dict'])
    w = weights['actor.0.weight']
    if policy.release_signal or w.shape != (policy.actor[0].out_features, policy.actor[0].in_features+1):
        raise ValueError('Expected only the final release feature to be removed')
    weights['actor.0.weight'] = w[:, :-1].contiguous()
    weights['actor.0.bias'] = weights['actor.0.bias'] + w[:, -1]
    opt = deepcopy(state['optimizer_state_dict'])
    group = opt['param_groups'][0]['params']
    if len(group) != len(list(policy.actor.parameters())):
        raise ValueError('Mismatched Actor Adam group')
    moments = opt['state'][group[0]]
    for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
        if key == 'max_exp_avg_sq' and key not in moments:
            continue
        if moments[key].shape != w.shape:
            raise ValueError('Unexpected optimizer tensor')
        moments[key] = moments[key][:, :-1].contiguous()
    return weights, opt
