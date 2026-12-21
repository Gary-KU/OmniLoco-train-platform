"""CPU-only optimizer/rollout checks; no robot simulator or training run."""
from copy import deepcopy
import contextlib
import importlib.util
import io
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.distributions import Normal, kl_divergence

from wheelleg.learning.policy import make_policy
from rsl_rl.algorithms import PPO


class PPOActorGuardTest(unittest.TestCase):
    def policy(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return make_policy(4, 2, 'cpu', dict(actor_hidden_dims=[8], critic_hidden_dims=[8],
                                               activation='elu', init_noise_std=[.04, .06]))

    def algorithm(self, limit=.02, policy=None, **kwargs):
        settings = dict(num_learning_epochs=2, num_mini_batches=2,
                        learning_rate=3e-5, max_learning_rate=3e-5,
                        critic_learning_rate=3e-4, use_clipped_value_loss=False,
                        value_loss_coef=.1, schedule='fixed')
        settings.update(kwargs)
        return PPO(policy or self.policy(), max_actor_kl=limit, **settings)

    def fill(self, algorithm, steps=4, envs=4):
        algorithm.init_storage(envs, steps, [4], [4], [4], [2])
        storage = algorithm.storage
        with torch.no_grad():
            storage.observations.copy_(torch.randn_like(storage.observations))
            storage.privileged_observations.copy_(storage.observations)
            storage.observation_history.copy_(storage.observations)
            flat = storage.observations.flatten(0, 1)
            mean = algorithm.actor_critic.actor(flat).reshape(steps, envs, 2)
            sigma = algorithm.actor_critic.std.expand_as(mean)
            storage.mu.copy_(mean)
            storage.sigma.copy_(sigma)
            storage.actions.copy_(mean + sigma * torch.randn_like(mean))
            storage.actions_log_prob.copy_(Normal(mean, sigma).log_prob(storage.actions).sum(-1, keepdim=True))
            values = algorithm.actor_critic.critic(flat).reshape(steps, envs, 1)
            storage.values.copy_(values)
            storage.returns.copy_(values + 1.0 + torch.randn_like(values) * .1)
            storage.advantages.copy_(((storage.actions - mean) / sigma)[..., :1])
            storage.step = steps

    def assert_tree_equal(self, left, right):
        self.assertEqual(type(left), type(right))
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_tree_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for x, y in zip(left, right):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(left, right)

    def actor_state(self, algorithm):
        return [(p.detach().clone(), deepcopy(algorithm.optimizer.state.get(p)))
                for p in list(algorithm.actor_critic.actor.parameters()) + [algorithm.actor_critic.std]]

    def assert_actor_state(self, algorithm, expected):
        self.assert_tree_equal(self.actor_state(algorithm), expected)

    def test_none_matches_unmodified_backup_bitwise_including_rng_and_adam(self):
        source = os.environ.get('WHEELLEG_PPO_BASELINE')
        if not source or not Path(source).is_file():
            self.skipTest('Set WHEELLEG_PPO_BASELINE to an unmodified PPO snapshot')
        spec = importlib.util.spec_from_file_location('ppo_before_actor_guard', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for explicit_none in (False, True):
            with self.subTest(explicit_none=explicit_none):
                torch.manual_seed(102)
                template = self.policy()
                settings = dict(num_learning_epochs=2, num_mini_batches=2,
                                learning_rate=.0002, max_learning_rate=.0002,
                                critic_learning_rate=.0003, schedule='adaptive',
                                desired_kl=.01, use_clipped_value_loss=False)
                legacy = module.PPO(deepcopy(template), **settings)
                current = PPO(deepcopy(template), **settings,
                              **({'max_actor_kl': None} if explicit_none else {}))
                for iteration in range(3):
                    torch.manual_seed(200 + iteration)
                    self.fill(legacy)
                    current.storage = deepcopy(legacy.storage)
                    rng = torch.get_rng_state().clone()
                    expected = legacy.update()
                    expected_rng = torch.get_rng_state().clone()
                    torch.set_rng_state(rng)
                    actual = current.update()
                    self.assert_tree_equal(actual, expected)
                    self.assert_tree_equal(current.actor_critic.state_dict(), legacy.actor_critic.state_dict())
                    self.assert_tree_equal(current.optimizer.state_dict(), legacy.optimizer.state_dict())
                    self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                    self.assertEqual(current.learning_rate, legacy.learning_rate)
                    self.assertIsNone(current.last_update_guard_stats)

    def test_accepts_small_steps_and_keeps_four_return_values(self):
        torch.manual_seed(103)
        algorithm = self.algorithm(limit=1.)
        self.fill(algorithm)
        before = [p.detach().clone() for p in algorithm.actor_critic.actor.parameters()]
        result = algorithm.update()
        self.assertEqual(len(result), 4)
        self.assertTrue(all(math.isfinite(x) for x in result))
        stats = algorithm.last_update_guard_stats
        self.assertEqual(stats['actor_steps_accepted'], 4)
        self.assertEqual(stats['actor_steps_rejected'], 0)
        self.assertEqual(stats['critic_steps'], 4)
        self.assertLessEqual(stats['final_full_kl'], 1.)
        self.assertTrue(any(not torch.equal(p, x) for p, x in zip(algorithm.actor_critic.actor.parameters(), before)))

    def test_deterministic_full_rollout_check_has_no_rng_or_distribution_side_effect(self):
        torch.manual_seed(104)
        algorithm = self.algorithm()
        self.fill(algorithm, steps=4101, envs=1)
        with torch.no_grad():
            algorithm.storage.mu[:4096].add_(.01)
            algorithm.storage.mu[4096:].add_(.4)
        state = torch.get_rng_state().clone()
        distribution = algorithm.actor_critic.distribution
        value = algorithm._full_rollout_actor_kl()
        with torch.no_grad():
            st = algorithm.storage
            current = algorithm.actor_critic.actor(st.observations.flatten(0, 1)).double()
            expected = kl_divergence(Normal(st.mu.flatten(0, 1).double(), st.sigma.flatten(0, 1).double()),
                                     Normal(current, algorithm.actor_critic.std.double())).sum(-1).mean().item()
        # A different GEMM batch shape can change float32 MLP rounding slightly.
        self.assertAlmostEqual(value, expected, delta=1e-8)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIs(distribution, algorithm.actor_critic.distribution)

    def force_rejection(self, target=1, change='mean', populated_state=False):
        torch.manual_seed(105)
        algorithm = self.algorithm(limit=1.)
        if populated_state:
            self.fill(algorithm)
            algorithm.update()
        self.fill(algorithm)
        critic_before = [p.detach().clone() for p in algorithm.actor_critic.critic.parameters()]
        original_step = algorithm.optimizer.step
        record = {}
        calls = [0]

        def step(*args, **kwargs):
            calls[0] += 1
            if calls[0] == target:
                record['state_before_rejected_step'] = self.actor_state(algorithm)
            result = original_step(*args, **kwargs)
            if calls[0] == target:
                with torch.no_grad():
                    if change == 'mean':
                        algorithm.actor_critic.actor[-1].bias.add_(500.)
                    elif change == 'std':
                        algorithm.actor_critic.std.mul_(10.)
                    elif change == 'zero':
                        algorithm.actor_critic.std.zero_()
                    else:
                        algorithm.actor_critic.std.fill_(float('nan'))
            return result

        algorithm.optimizer.step = step
        algorithm.update()
        self.assertEqual(calls[0], 4)
        self.assert_actor_state(algorithm, record['state_before_rejected_step'])
        self.assertTrue(all(p.grad is None for p in algorithm._actor_guard_parameters()))
        self.assertTrue(any(not torch.equal(p, x) for p, x in zip(algorithm.actor_critic.critic.parameters(), critic_before)))
        expected_critic_steps = 8 if populated_state else 4
        for p in algorithm.actor_critic.critic.parameters():
            self.assertEqual(int(algorithm.optimizer.state[p]['step']), expected_critic_steps)
        stats = algorithm.last_update_guard_stats
        self.assertEqual(stats['actor_steps_attempted'], target)
        self.assertEqual(stats['actor_steps_accepted'], target - 1)
        self.assertEqual(stats['actor_steps_rejected'], 1)
        self.assertEqual(stats['actor_steps_skipped'], 4 - target)
        self.assertEqual(stats['critic_steps'], 4)
        self.assertTrue(stats['actor_stopped'])
        self.assertLessEqual(stats['final_full_kl'], 1.)
        self.assertEqual(algorithm.optimizer.param_groups[1]['lr'], 3e-4)
        self.assertLess(algorithm.learning_rate, 3e-5)
        return algorithm

    def test_first_step_rollback_removes_new_actor_adam_state_and_keeps_critic(self):
        algorithm = self.force_rejection()
        self.assertTrue(all(p not in algorithm.optimizer.state for p in algorithm._actor_guard_parameters()))

    def test_last_step_is_checked_without_waiting_for_another_minibatch(self):
        self.force_rejection(target=4)

    def test_rollback_restores_existing_adam_moments_and_freeze_prevents_momentum_drift(self):
        algorithm = self.force_rejection(populated_state=True)
        for p in algorithm._actor_guard_parameters():
            self.assertEqual(int(algorithm.optimizer.state[p]['step']), 4)

    def test_std_only_overshoot_is_rolled_back(self):
        self.force_rejection(change='std')

    def test_invalid_std_candidates_are_rolled_back_before_next_forward(self):
        for change in ('zero', 'nan'):
            with self.subTest(change=change):
                algorithm = self.force_rejection(change=change)
                self.assertEqual(algorithm.last_update_guard_stats['nonfinite_candidates'], 1)
                self.assertEqual(algorithm.last_update_guard_stats['rejection_reason'],
                                 'nonfinite_or_invalid_distribution')
                self.assertTrue(bool(torch.isfinite(algorithm.actor_critic.std).all()
                                     & (algorithm.actor_critic.std > 0).all()))

    def test_checks_held_out_rollout_states_not_only_current_minibatch(self):
        torch.manual_seed(106)
        policy = self.policy()
        policy.actor = torch.nn.Sequential(torch.nn.Linear(4, 2, bias=False))
        with torch.no_grad():
            policy.actor[0].weight.zero_()
        algorithm = self.algorithm(limit=1., policy=policy, num_learning_epochs=1)
        self.fill(algorithm, steps=1, envs=4)
        with torch.no_grad():
            st = algorithm.storage
            st.observations.zero_()
            st.observations[0, 2:, 0] = 1.
            st.mu.zero_()
            st.actions_log_prob.copy_(Normal(st.mu, st.sigma).log_prob(st.actions).sum(-1, keepdim=True))
        original_step = algorithm.optimizer.step
        current_batch_kl = []

        def step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            if not current_batch_kl:
                with torch.no_grad():
                    policy.actor[0].weight[0, 0].add_(10.)
                    old = Normal(st.mu[0, :2], st.sigma[0, :2])
                    new = Normal(policy.actor(st.observations[0, :2]), policy.std)
                    current_batch_kl.append(kl_divergence(old, new).sum(-1).mean().item())
            return result

        algorithm.optimizer.step = step
        with patch('torch.randperm', return_value=torch.arange(4)):
            algorithm.update()
        self.assertLess(current_batch_kl[0], 1.)
        self.assertEqual(algorithm.last_update_guard_stats['actor_steps_rejected'], 1)
        self.assertGreater(algorithm.last_update_guard_stats['max_attempted_full_kl'], 1.)

    def test_reduced_rate_is_used_for_next_rollouts_first_actor_step(self):
        torch.manual_seed(107)
        algorithm = self.algorithm(limit=1., schedule='adaptive', num_learning_epochs=1, num_mini_batches=1)
        self.fill(algorithm)
        original_step = algorithm.optimizer.step

        def reject(*args, **kwargs):
            result = original_step(*args, **kwargs)
            with torch.no_grad():
                algorithm.actor_critic.std.mul_(10.)
            return result

        algorithm.optimizer.step = reject
        algorithm.update()
        reduced = algorithm.learning_rate
        self.assertLess(reduced, 3e-5)
        self.fill(algorithm)
        rates = []

        def record(*args, **kwargs):
            rates.append(algorithm.optimizer.param_groups[0]['lr'])
            return original_step(*args, **kwargs)

        algorithm.optimizer.step = record
        algorithm.update()
        self.assertEqual(rates, [reduced])

    def test_frozen_actor_warmup_preserves_actor_and_std(self):
        torch.manual_seed(108)
        algorithm = self.algorithm()
        for p in algorithm._actor_guard_parameters():
            p.requires_grad_(False)
        self.fill(algorithm)
        before = self.actor_state(algorithm)
        algorithm.update()
        self.assert_actor_state(algorithm, before)
        self.assertEqual(algorithm.last_update_guard_stats['actor_steps_attempted'], 0)
        self.assertEqual(algorithm.last_update_guard_stats['actor_steps_skipped'], 4)
        self.assertEqual(algorithm.last_update_guard_stats['critic_steps'], 4)

    def test_rejection_never_raises_an_actor_rate_already_below_legacy_floor(self):
        torch.manual_seed(109)
        algorithm = self.algorithm(limit=1., learning_rate=1e-6)
        self.fill(algorithm)
        original_step = algorithm.optimizer.step

        def step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            if not algorithm.last_update_guard_stats['actor_stopped']:
                with torch.no_grad():
                    algorithm.actor_critic.std.mul_(10.)
            return result

        algorithm.optimizer.step = step
        algorithm.update()
        self.assertEqual(algorithm.learning_rate, 1e-6)
        self.assertEqual(algorithm.optimizer.param_groups[0]['lr'], 1e-6)
        self.assertEqual(algorithm.optimizer.param_groups[2]['lr'], 1e-6)

    def test_invalid_limits_are_rejected(self):
        for value in (True, False, 0, -1, float('nan'), float('inf'), '0.02'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.algorithm(limit=value)

    def test_unsupported_or_shared_models_are_rejected_only_when_enabled(self):
        for modification in ('recurrent', 'sequence', 'shared', 'dropout', 'extra'):
            policy = self.policy()
            if modification == 'recurrent':
                policy.is_recurrent = True
            elif modification == 'sequence':
                policy.is_sequence = True
            elif modification == 'shared':
                policy.critic[0].weight = policy.actor[0].weight
            elif modification == 'dropout':
                policy.actor.add_module('dropout', torch.nn.Dropout(.1))
            else:
                policy.extra = torch.nn.Parameter(torch.ones(1))
            with self.subTest(modification=modification), self.assertRaises(ValueError):
                self.algorithm(policy=policy)

    def test_incomplete_or_already_mismatched_rollouts_fail_before_updates(self):
        algorithm = self.algorithm()
        self.fill(algorithm)
        algorithm.storage.step -= 1
        with self.assertRaisesRegex(ValueError, 'complete rollout'):
            algorithm.update()
        algorithm.storage.step += 1
        with torch.no_grad():
            algorithm.actor_critic.actor[-1].bias.add_(1.)
        before = deepcopy(algorithm.actor_critic.state_dict())
        with self.assertRaisesRegex(ValueError, 'before update'):
            algorithm.update()
        self.assert_tree_equal(algorithm.actor_critic.state_dict(), before)


if __name__ == '__main__':
    unittest.main()
