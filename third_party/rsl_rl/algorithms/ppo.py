#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import warnings
from copy import deepcopy
import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage


class PPO:
    actor_critic: ActorCritic

    def __init__(
        self,
        actor_critic,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        extra_learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        kl_decay=0,
        device="cpu",
        max_learning_rate=1e-2,
        critic_learning_rate=None,
        max_actor_kl=None,
    ):
        self.device = device

        self.desired_kl = desired_kl
        self.kl_decay = max(kl_decay, 0)
        self.schedule = schedule
        if not math.isfinite(max_learning_rate) or max_learning_rate < 1e-5:
            raise ValueError("max_learning_rate must be finite and at least 1e-5")
        self.max_learning_rate = float(max_learning_rate)
        self.learning_rate = min(learning_rate, self.max_learning_rate)
        if critic_learning_rate is not None and (
            not math.isfinite(critic_learning_rate) or critic_learning_rate <= 0
        ):
            raise ValueError("critic_learning_rate must be finite and positive")
        self.critic_learning_rate = critic_learning_rate
        if max_actor_kl is not None:
            if (isinstance(max_actor_kl, bool) or not isinstance(max_actor_kl, (int, float))
                    or not math.isfinite(max_actor_kl) or max_actor_kl <= 0):
                raise ValueError("max_actor_kl must be None or a finite positive number")
            self._validate_actor_guard_model(actor_critic)
        self.max_actor_kl = None if max_actor_kl is None else float(max_actor_kl)
        self.last_update_guard_stats = None
        self.last_gradient_stats = {}
        self.last_policy_stats = {}

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None  # initialized later
        self.optimizer = optim.Adam(
            [
                {"params": self.actor_critic.actor.parameters()},
                {"params": self.actor_critic.critic.parameters(),
                 "lr": critic_learning_rate or self.learning_rate},
                {"params": self.actor_critic.std},
            ],
            lr=self.learning_rate,
        )
        self.extra_optimizer = None
        if self.actor_critic.is_sequence:
            self.extra_optimizer = optim.Adam(
                [
                    {"params": self.actor_critic.encoder.parameters()},
                ],
                lr=extra_learning_rate,
            )
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

    def init_storage(
        self,
        num_envs,
        num_transitions_per_env,
        actor_obs_shape,
        critic_obs_shape,
        obs_history_shape,
        action_shape,
    ):
        self.storage = RolloutStorage(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            obs_history_shape,
            action_shape,
            self.device,
        )

    def test_mode(self):
        self.actor_critic.test()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, obs_history, critic_obs):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        if self.actor_critic.is_sequence:
            self.transition.actions = self.actor_critic.act(obs, obs_history).detach()
            if getattr(self.actor_critic, "critic_uses_latent", True):
                latent = self.actor_critic.get_latent()
                critic_obs = torch.cat((critic_obs, latent), dim=-1)
        else:
            self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(
            self.transition.actions
        ).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs.clone()
        self.transition.observation_history = obs_history.clone()
        self.transition.critic_observations = critic_obs.clone()
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos, next_obs=None):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # A time limit truncates a continuing task. Bootstrap the terminal
        # state, before the vector environment replaces it with a reset state.
        if "time_outs" in infos:
            timeout_mask = infos["time_outs"].to(self.device).bool().reshape(-1)
            timeout_mask = timeout_mask & dones.to(self.device).bool().reshape(-1)
            if bool(timeout_mask.any()):
                values = self._timeout_values(infos, timeout_mask)
                self.transition.rewards += self.gamma * values * timeout_mask

        # Record the transition
        self.transition.next_observations = next_obs
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def _timeout_values(self, infos, timeout_mask):
        """Evaluate pre-reset terminal observations for normal time limits.

        Sparse observations use ``terminal_env_ids`` to identify their rows;
        without IDs, a full batch in environment order is required. Old
        environments without terminal observations retain the previous
        V(s_t) approximation with a warning. Autoreset ``next_obs`` must never
        be used as the terminal state.
        """
        values = self.transition.values.detach().reshape(-1).clone()
        terminal = infos.get("terminal_critic_observation", infos.get("terminal_observation"))
        if terminal is None:
            warnings.warn(
                "Timeout terminal observations missing; falling back to V(s_t) "
                "for legacy compatibility. Provide pre-reset terminal_observation "
                "and terminal_env_ids for correct timeout bootstrapping.",
                RuntimeWarning,
                stacklevel=2,
            )
            return values
        terminal = terminal.to(self.device)
        ids = infos.get("terminal_env_ids")
        if ids is None:
            if terminal.shape[0] != values.numel():
                raise ValueError("Sparse terminal observations require terminal_env_ids")
            ids = torch.arange(values.numel(), device=self.device)
        else:
            ids = torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(-1)
            if terminal.shape[0] != ids.numel():
                raise ValueError("terminal_env_ids must match terminal observation rows")
            if bool(((ids < 0) | (ids >= values.numel())).any()) or ids.unique().numel() != ids.numel():
                raise ValueError("terminal_env_ids must be unique valid environment indices")
        selected = timeout_mask[ids]
        if int(selected.sum()) != int(timeout_mask.sum()):
            raise ValueError("Terminal observations must cover every timed-out environment")
        timeout_ids = ids[selected]
        with torch.no_grad():
            terminal_values = self.actor_critic.evaluate(terminal[selected]).reshape(-1)
        if terminal_values.numel() != timeout_ids.numel():
            raise ValueError("Critic must return one value per terminal observation")
        values[timeout_ids] = terminal_values
        return values

    def compute_returns(self, last_critic_obs):
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def set_learning_rate(self, learning_rate):
        """Actor/std follow the PPO schedule; an explicit critic rate stays fixed."""
        self.learning_rate = learning_rate
        for index, group in enumerate(self.optimizer.param_groups):
            group["lr"] = (self.critic_learning_rate
                           if index == 1 and self.critic_learning_rate is not None
                           else learning_rate)

    @staticmethod
    def _validate_actor_guard_model(policy):
        """The opt-in guard supports independent, deterministic feed-forward MLPs."""
        if policy.is_recurrent or policy.is_sequence:
            raise ValueError("max_actor_kl does not support recurrent or sequence policies")
        mlp_types = (nn.Sequential, nn.Linear, nn.ELU, nn.SELU, nn.ReLU,
                     nn.LeakyReLU, nn.Tanh, nn.Sigmoid)
        if (not isinstance(policy.actor, nn.Sequential)
                or not isinstance(policy.critic, nn.Sequential)
                or any(not isinstance(layer, mlp_types)
                       for model in (policy.actor, policy.critic) for layer in model.modules())):
            raise ValueError("max_actor_kl requires deterministic Actor/Critic MLPs")
        actor_ids = {id(p) for p in policy.actor.parameters()} | {id(policy.std)}
        critic_ids = {id(p) for p in policy.critic.parameters()}
        if (not isinstance(policy.std, nn.Parameter)
                or actor_ids & critic_ids
                or actor_ids | critic_ids != {id(p) for p in policy.parameters()}):
            raise ValueError("max_actor_kl requires independent Actor/std and critic parameters")

    def _actor_guard_parameters(self):
        return list(self.actor_critic.actor.parameters()) + [self.actor_critic.std]

    def _actor_guard_snapshot(self, parameters):
        return [(p, p.detach().clone(), deepcopy(self.optimizer.state.get(p)))
                for p in parameters]

    def _actor_guard_restore(self, snapshot):
        with torch.no_grad():
            for parameter, value, state in snapshot:
                parameter.copy_(value)
                if state is None:
                    self.optimizer.state.pop(parameter, None)
                else:
                    self.optimizer.state[parameter] = state
                # A zero gradient would still let Adam momentum move this parameter.
                parameter.grad = None

    def _full_rollout_actor_kl(self, cached_inputs=None):
        """Empirical mean KL(old || current), without sampling or distribution mutation."""
        if getattr(self, 'sequence_guard', False):
            return self._full_rollout_policy_kl(cached_inputs)
        if self.storage.step != self.storage.num_transitions_per_env:
            raise ValueError("max_actor_kl requires a complete rollout")
        with torch.inference_mode():
            parameters = self._actor_guard_parameters()
            if any(not bool(torch.isfinite(p).all()) for p in parameters):
                return float('inf')
            sigma = self.actor_critic.std.double()
            if not bool((sigma > 0).all()):
                return float('inf')
            observations = self.storage.observations.flatten(0, 1)
            old_mu = self.storage.mu.flatten(0, 1)
            old_sigma = self.storage.sigma.flatten(0, 1)
            total = sigma.new_zeros(())
            for start in range(0, observations.shape[0], 4096):
                mean = self.actor_critic.actor(observations[start:start + 4096]).double()
                previous_mean = old_mu[start:start + 4096].double()
                previous_sigma = old_sigma[start:start + 4096].double()
                if (not bool(torch.isfinite(mean).all() & torch.isfinite(previous_mean).all()
                             & torch.isfinite(previous_sigma).all() & (previous_sigma > 0).all())):
                    return float('inf')
                kl = (torch.log(sigma) - torch.log(previous_sigma)
                      + (previous_sigma.square() + (previous_mean - mean).square())
                      / (2.0 * sigma.square()) - 0.5).sum(-1)
                total += kl.clamp_min(0).sum()
            return (total / observations.shape[0]).item()

    def _full_rollout_policy_kl(self, cached_inputs=None):
        """Read-only KL(old || final), including the updated history encoder.

        This is a diagnostic after *both* optimizers have run, not an update
        guard. Inference uses saved sensor histories and does not resample an
        action or replace the policy's current Normal distribution.
        """
        if self.storage.step != self.storage.num_transitions_per_env:
            raise ValueError("Full policy KL requires a complete rollout")
        if self.actor_critic.is_recurrent:
            raise ValueError("Full policy KL requires a feed-forward or history-encoder policy")
        with torch.inference_mode():
            sigma = self.actor_critic.std.double()
            if not bool(torch.isfinite(sigma).all() & (sigma > 0).all()):
                return float('inf')
            observations = self.storage.observations.flatten(0, 1)
            history = self.storage.observation_history.flatten(0, 1)
            old_mu = self.storage.mu.flatten(0, 1)
            old_sigma = self.storage.sigma.flatten(0, 1)
            total = sigma.new_zeros(())
            for start in range(0, observations.shape[0], 65536):
                current = observations[start:start + 65536]
                if cached_inputs is not None:
                    if start not in cached_inputs:
                        latent = self.actor_critic.encode(history[start:start + 65536])
                        cached_inputs[start] = self.actor_critic.actor_input(current, latent)
                    mean = self.actor_critic.actor(cached_inputs[start])
                elif self.actor_critic.is_sequence:
                    mean = self.actor_critic.act_inference(current, history[start:start + 65536])
                else:
                    mean = self.actor_critic.act_inference(current)
                if isinstance(mean, tuple):
                    mean = mean[0]
                mean = mean.double()
                previous_mean, previous_sigma = old_mu[start:start + 65536].double(), old_sigma[start:start + 65536].double()
                if not bool(torch.isfinite(mean).all() & torch.isfinite(previous_mean).all()
                            & torch.isfinite(previous_sigma).all() & (previous_sigma > 0).all()):
                    return float('inf')
                kl = (torch.log(sigma) - torch.log(previous_sigma)
                    + (previous_sigma.square() + (previous_mean - mean).square())
                    / (2. * sigma.square()) - .5).sum(-1)
                total += kl.clamp_min(0).sum()
            return (total / observations.shape[0]).item()

    def _sequence_encoder_step(self, limit, attempts):
        """Retry the same Adam step at lower LR, restoring moments on rejection."""
        params = list(self.actor_critic.encoder.parameters())
        saved = [p.detach().clone() for p in params]
        opt = self.extra_optimizer
        state = deepcopy(opt.state_dict())
        rate = opt.param_groups[0]['lr']
        for attempt in range(attempts):
            opt.param_groups[0]['lr'] = rate
            opt.step()
            measured = self._full_rollout_policy_kl()
            if math.isfinite(measured) and measured <= limit:
                return attempt, True
            with torch.no_grad():
                for param, old in zip(params, saved):
                    param.copy_(old)
            opt.load_state_dict(deepcopy(state))
            rate = max(1.e-7, rate * .25)
        return attempts, False

    def update(self):
        self.last_policy_stats = {}
        ppo_gradient_norms, encoder_gradient_norms = [], []
        actor_guard_stopped = False
        guard_stats = None
        sequence_guard = getattr(self, 'sequence_guard', False)
        critic_only = getattr(self, 'critic_only', False)
        mirror_enabled = getattr(self, 'mirror_enabled', False)
        mirror_cfg = getattr(self, 'mirror_config', None)
        actor_limit = 1.5 * self.desired_kl if sequence_guard else self.max_actor_kl
        if actor_limit is not None and not critic_only:
            cls = type(self.actor_critic)
            cacheable = (sequence_guard and cls.__module__ == 'omniloco.learning.sequence_policy'
                         and cls.__name__ == 'SpatialSequenceActorCritic'
                         and all(type(m) in (nn.Sequential, nn.Linear, nn.ELU)
                                 for m in self.actor_critic.encoder.modules()))
            cached_inputs = {} if cacheable else None
            initial_kl = self._full_rollout_actor_kl(cached_inputs)
            if not math.isfinite(initial_kl) or initial_kl > actor_limit:
                raise ValueError("Rollout policy already exceeds max_actor_kl before update")
            guard_stats = dict(max_actor_kl=actor_limit, initial_full_kl=initial_kl,
                               actor_steps_attempted=0, actor_steps_accepted=0,
                               actor_steps_rejected=0, actor_steps_skipped=0, critic_steps=0,
                               max_attempted_full_kl=None, final_full_kl=initial_kl,
                               nonfinite_candidates=0, actor_stopped=False,
                               rejection_reason=None, actor_lr_before=self.learning_rate,
                               actor_lr_after=self.learning_rate)
        self.last_update_guard_stats = guard_stats
        if self.kl_decay != 0:
            self.desired_kl = max(self.desired_kl - self.kl_decay, 0.001)
        num_updates = 0
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_kl = 0
        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        for (
            obs_batch,
            obs_history_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in generator:
            if self.actor_critic.is_sequence:
                self.actor_critic.act(
                    obs_batch,
                    obs_history_batch,
                    masks=masks_batch,
                    hidden_states=hid_states_batch[0],
                )
            else:
                self.actor_critic.act(
                    obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0]
                )
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(
                actions_batch
            )
            value_batch = self.actor_critic.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            # KL
            with torch.inference_mode():
                kl = torch.sum(
                    torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                    + (
                        torch.square(old_sigma_batch)
                        + torch.square(old_mu_batch - mu_batch)
                    )
                    / (2.0 * torch.square(sigma_batch))
                    - 0.5,
                    axis=-1,
                )
                kl_mean = torch.mean(kl)

                if (self.desired_kl is not None and self.schedule == "adaptive"
                        and not actor_guard_stopped and not critic_only):
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif (kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0
                          and (guard_stats is None or guard_stats['actor_steps_attempted'] > 0)):
                        self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)

                    self.set_learning_rate(self.learning_rate)

            # Surrogate loss
            ratio = torch.exp(
                actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            )
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (
                    value_batch - target_values_batch
                ).clamp(-self.clip_param, self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
            )
            if actor_guard_stopped or critic_only:
                loss = self.value_loss_coef * value_loss
            elif getattr(self, "teacher_protection", None) is not None:
                loss = loss + self.teacher_protection.loss(self.actor_critic)

            if sequence_guard and not actor_guard_stopped and not critic_only and mirror_enabled:
                from omniloco.learning.mirror_symmetry import mirror_loss
                penalty = mirror_loss(self.actor_critic, obs_batch, mu_batch, mirror_cfg)
                if hasattr(self, "mirror_stats"):
                    self.mirror_stats.append(penalty.detach())
                loss = loss + penalty
            elif not actor_guard_stopped and not critic_only and getattr(self, "generic_mirror_loss_fn", None) is not None:
                loss = loss + self.generic_mirror_loss_fn(self.actor_critic, obs_batch, mu_batch)

            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            snapshot = None
            if guard_stats is not None:
                actor_parameters = self._actor_guard_parameters()
                if actor_guard_stopped:
                    for parameter in actor_parameters:
                        parameter.grad = None
                if any(p.grad is not None for p in actor_parameters):
                    snapshot = self._actor_guard_snapshot(actor_parameters)
                    guard_stats['actor_steps_attempted'] += 1
                else:
                    guard_stats['actor_steps_skipped'] += 1
            gradient_norm = nn.utils.clip_grad_norm_(
                list(self.actor_critic.actor.parameters()) + list(self.actor_critic.critic.parameters())
                + [self.actor_critic.std], self.max_grad_norm, error_if_nonfinite=True)
            ppo_gradient_norms.append(float(gradient_norm))
            self.optimizer.step()
            if guard_stats is not None:
                guard_stats['critic_steps'] += 1
                if snapshot is not None:
                    candidate_kl = self._full_rollout_actor_kl(cached_inputs)
                    if math.isfinite(candidate_kl):
                        previous_max = guard_stats['max_attempted_full_kl']
                        guard_stats['max_attempted_full_kl'] = max(
                            candidate_kl, previous_max if previous_max is not None else candidate_kl)
                    else:
                        guard_stats['nonfinite_candidates'] += 1
                    if not math.isfinite(candidate_kl) or candidate_kl > actor_limit:
                        self._actor_guard_restore(snapshot)
                        actor_guard_stopped = True
                        guard_stats['actor_steps_rejected'] += 1
                        guard_stats['actor_stopped'] = True
                        guard_stats['rejection_reason'] = (
                            'nonfinite_or_invalid_distribution' if not math.isfinite(candidate_kl)
                            else 'max_actor_kl')
                        # Preserve critic learning/state, including its current rate.
                        # Keep the existing 1e-5 floor; never raise an already lower rate.
                        self.learning_rate = min(self.learning_rate, max(1e-5, self.learning_rate / 1.5))
                        for index in (0, 2):
                            self.optimizer.param_groups[index]['lr'] = self.learning_rate
                    else:
                        guard_stats['actor_steps_accepted'] += 1

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_kl += kl_mean.item()
            num_updates += 1

        num_updates_extra = 0
        mean_extra_loss = 0
        retries = accepted = 0
        if sequence_guard:
            before_encoder = self._full_rollout_policy_kl(None if critic_only else cached_inputs)
            cached_inputs = None
            if not critic_only and self.extra_optimizer is not None:
                group = self.extra_optimizer.param_groups[0]
                group['lr'] = min(self.max_learning_rate, group['lr'] * 1.25)
        if self.extra_optimizer is not None and not critic_only:
            generator = self.storage.encoder_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
            for next_obs_batch, critic_obs_batch, obs_history_batch in generator:
                if self.actor_critic.is_sequence:
                    latent_batch = self.actor_critic.encode(obs_history_batch)
                    vel_est_loss = (
                        (latent_batch[:, :3] - critic_obs_batch[:, :3]).pow(2).mean()
                    )
                    if self.actor_critic.latent_dim > 3:
                        obs_denoise_loss = (
                            (
                                latent_batch[:, 3 : self.actor_critic.latent_dim]
                                - critic_obs_batch[:, 3 : self.actor_critic.latent_dim]
                            )
                            .pow(2)
                            .mean()
                        )
                        extra_loss = vel_est_loss + obs_denoise_loss
                    else:
                        extra_loss = vel_est_loss
                    if mirror_enabled:
                        from omniloco.learning.mirror_symmetry import encoder_mirror_loss
                        extra_loss = extra_loss + encoder_mirror_loss(
                            self.actor_critic, obs_history_batch, latent_batch, mirror_cfg
                        )

                self.extra_optimizer.zero_grad()
                extra_loss.backward()
                # Encoder training must not clip stale Actor/Critic gradients
                # left by PPO; it has a separate optimizer and detached latent.
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.actor_critic.encoder.parameters(), 0.1, error_if_nonfinite=True)
                encoder_gradient_norms.append(float(gradient_norm))
                if sequence_guard:
                    count, ok = self._sequence_encoder_step(2 * self.desired_kl, 6 if not accepted else 1)
                    retries += count
                    if not ok:
                        if not accepted:
                            group = self.extra_optimizer.param_groups[0]
                            group["lr"] = max(1.e-7, group["lr"] * .25)
                        break
                    accepted += 1
                else:
                    self.extra_optimizer.step()

                mean_extra_loss += extra_loss.item()
                num_updates_extra += 1

        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_kl /= num_updates
        if num_updates_extra > 0:
            mean_extra_loss /= num_updates_extra
        if guard_stats is not None:
            guard_stats['final_full_kl'] = self._full_rollout_actor_kl()
            guard_stats['actor_lr_after'] = self.learning_rate
        self.last_gradient_stats = {}
        for prefix, norms, limit in (("ppo", ppo_gradient_norms, self.max_grad_norm),
                                     ("encoder", encoder_gradient_norms, .1)):
            if norms:
                self.last_gradient_stats.update({prefix + "_preclip_norm_mean": sum(norms) / len(norms),
                    prefix + "_preclip_norm_max": max(norms),
                    prefix + "_clip_fraction": sum(x > limit for x in norms) / len(norms)})
        if self.actor_critic.is_sequence:
            final_kl = (guard_stats['final_full_kl'] if sequence_guard and guard_stats is not None
                        else self._full_rollout_policy_kl())
            final_policy_stats = dict(final_full_policy_kl=final_kl,
                std_min=self.actor_critic.std.detach().min().item(),
                std_max=self.actor_critic.std.detach().max().item())
            if (not all(math.isfinite(value) for value in final_policy_stats.values())
                    or final_policy_stats['std_min'] <= 0):
                raise RuntimeError('Invalid final sequence action distribution: non-finite KL/mean/std or non-positive std')
            if sequence_guard:
                if final_policy_stats['final_full_policy_kl'] > 2 * self.desired_kl:
                    raise RuntimeError("Final KL outside trust region")
                final_policy_stats.update(
                    pre_encoder_kl=before_encoder,
                    encoder_retries=retries,
                    encoder_accepted=accepted,
                    encoder_lr=self.extra_optimizer.param_groups[0]['lr'] if self.extra_optimizer is not None else 0.0,
                )
            self.last_policy_stats = final_policy_stats
        self.storage.clear()

        return (mean_value_loss, mean_surrogate_loss, mean_kl, mean_extra_loss)
