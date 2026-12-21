"""Fudan-style action differences retain policy units and episode isolation."""
import unittest

import torch

from wheelleg.core.rewards.action_regularization import (
    ActionRegularization, action_regularization_terms,
)


class ActionRegularizationTest(unittest.TestCase):
    def test_first_difference_all_actions_second_difference_legs_only(self):
        previous = torch.tensor([[1., 2., 3., 4., 5., 6.]])
        second_previous = torch.tensor([[0., 0., 0., 0., -100., 100.]])
        current = torch.tensor([[3., 4., 5., 6., 10., -4.]])
        rate, smooth = action_regularization_terms(current, previous, second_previous)
        # Six first differences: [2,2,2,2,5,-10].
        torch.testing.assert_close(rate, torch.tensor([141.]))
        # Four leg second differences: [1,0,-1,-2]; wheel spikes are excluded.
        torch.testing.assert_close(smooth, torch.tensor([6.]))

    def test_constant_increment_has_zero_second_difference(self):
        older = torch.tensor([[.2, -.3, .4, -.5, 10., 10.]])
        increment = torch.tensor([[.1, -.1, .1, -.1, 3., -4.]])
        rate, smooth = action_regularization_terms(older + 2 * increment, older + increment, older)
        torch.testing.assert_close(rate, torch.tensor([25.04]))
        torch.testing.assert_close(smooth, torch.zeros(1), atol=1e-12, rtol=0)

    def test_reward_uses_clipped_policy_commands_and_preserves_inputs(self):
        history = ActionRegularization(1, 'cpu', action_rate_weight=.001, action_smooth_weight=.002)
        raw = torch.tensor([[3., -3., 3., -3., 120., -120.]], requires_grad=True)
        applied_policy = torch.cat((raw[:, :4].clamp(-1, 1), raw[:, 4:].clamp(-100, 100)), -1)
        expected = -.001 * (4 + 2 * 100**2) - .002 * 4
        torch.testing.assert_close(history.reward(applied_policy), torch.tensor([expected]))
        torch.testing.assert_close(history.previous_actions, applied_policy.detach())
        torch.testing.assert_close(raw.detach(), torch.tensor([[3., -3., 3., -3., 120., -120.]]))
        self.assertFalse(history.previous_actions.requires_grad)
        self.assertFalse(history.last_action_rate.requires_grad)

    def test_partial_reset_does_not_leak_episodes_or_change_continuing_rows(self):
        history = ActionRegularization(2, 'cpu', action_rate_weight=1., action_smooth_weight=1.)
        first = torch.tensor([[1., 2., 3., 4., 5., 6.], [-1., -2., -3., -4., -5., -6.]])
        history.reward(first)
        history.reward(2 * first)
        continuing_previous = history.previous_actions[1].clone()
        continuing_older = history.second_previous_actions[1].clone()
        history.reset(torch.tensor([0]))
        torch.testing.assert_close(history.previous_actions[0], torch.zeros(6))
        torch.testing.assert_close(history.second_previous_actions[0], torch.zeros(6))
        torch.testing.assert_close(history.previous_actions[1], continuing_previous)
        torch.testing.assert_close(history.second_previous_actions[1], continuing_older)
        current = torch.zeros_like(first)
        current[1] = 3 * first[1]
        reward = history.reward(current)
        # Reset row has no prior episode cost. Continuing row follows a linear
        # action ramp: first difference only, no second difference.
        torch.testing.assert_close(reward, torch.tensor([0., -91.]))

    def test_default_weights_preserve_existing_reward_exactly(self):
        history = ActionRegularization(2, 'cpu')
        for action in (torch.ones(2, 6), -torch.ones(2, 6), torch.zeros(2, 6)):
            torch.testing.assert_close(history.reward(action), torch.zeros(2), rtol=0, atol=0)

    def test_weights_reject_negative_nonfinite_and_boolean(self):
        for field in ('action_rate_weight', 'action_smooth_weight'):
            for value in (-.001, float('nan'), float('inf'), True, '0.01'):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    ActionRegularization(1, 'cpu', **{field: value})

    def test_history_validation_rejects_broadcasting_and_integer_inputs(self):
        good = torch.zeros(2, 6)
        for value in (torch.zeros(1, 6), torch.zeros(2, 5), torch.zeros(2, 6, dtype=torch.int64),
                      torch.zeros(2, 6, dtype=torch.float64), torch.empty(2, 6, device='meta'), None):
            with self.subTest(value_type=type(value)), self.assertRaisesRegex(ValueError, 'Action history'):
                action_regularization_terms(good, good, value)


if __name__ == '__main__':
    unittest.main()
