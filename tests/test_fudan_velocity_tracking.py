import math
import unittest

import torch

from wheelleg.config import load_experiment_config
from wheelleg.core.rewards.standing import fudan_velocity_tracking_reward, locomotion_reward


class FudanVelocityTrackingTests(unittest.TestCase):
    def test_matches_reference_main_and_broad_terms_for_both_axes(self):
        vx = torch.tensor([0.0, -0.1, 0.0, 3.0], dtype=torch.float64)
        yaw = torch.tensor([0.0, 0.0, 0.2, -2.0], dtype=torch.float64)
        for dt in (0.01, 0.02):
            expected = torch.tensor([
                dt * sum(math.exp(-e**2 / 0.25) + math.exp(-e**2 / 2.5) - 1 for e in pair)
                for pair in zip(vx.tolist(), yaw.tolist())
            ], dtype=vx.dtype)
            torch.testing.assert_close(fudan_velocity_tracking_reward(vx, yaw, dt), expected)

    def test_replaces_local_tracking_only(self):
        zeros = torch.zeros(2)
        angles = torch.zeros(2, 2)
        linear = torch.tensor([[0.1, 0.0, 0.0], [0.1, 0.2, 0.0]])
        angular = torch.tensor([[0.0, 0.0, 0.2], [0.0, 0.0, 0.2]])
        displacement = torch.tensor([[0.04, 0.0], [0.04, 0.0]])
        failed = torch.tensor([False, True])
        args = (angles, linear, angular, displacement, zeros, failed, zeros, zeros)
        actual = locomotion_reward(*args, fudan_tracking_dt=0.01)
        tracking = fudan_velocity_tracking_reward(linear[:, 0], angular[:, 2], 0.01)
        torch.testing.assert_close(actual, tracking + 0.1 * (
            2.0 + math.exp(-1.0) + 1.2 - 25.0 * failed.float()
        ))
        self.assertNotEqual(locomotion_reward(*args)[0].item(), actual[0].item())

    def test_only_new_recipe_opts_in(self):
        new = load_experiment_config('fudan_smooth_001_resume_100hz')['env']
        baseline = load_experiment_config('fudan_smooth_007_resume_100hz')['env']
        self.assertIs(new['fudan_velocity_tracking'], True)
        self.assertFalse(baseline.get('fudan_velocity_tracking', False))
        self.assertEqual(new['action_regularization'], {
            'action_rate_weight': 0.01, 'action_smooth_weight': 0.01,
        })

    def test_narrow_forward_term_distinguishes_low_speed_error_without_changing_stop_reward(self):
        zeros = torch.zeros(5)
        command = torch.tensor([0.04, -0.04, 0.0, 0.04, -0.04])
        linear = torch.zeros(5, 3)
        linear[:, 0] = torch.tensor([0.02, -0.02, 0.02, 0.04, -0.04])
        args = (torch.zeros(5, 2), linear, torch.zeros(5, 3), torch.zeros(5, 2),
                zeros, zeros.bool(), command, zeros)
        original = locomotion_reward(*args, fudan_tracking_dt=0.01)
        candidate = locomotion_reward(*args, fudan_tracking_dt=0.01,
                                      fudan_forward_tracking_width_m_s=0.04)
        self.assertTrue(torch.equal(candidate[2:], original[2:]))
        expected_change = 0.01 * (math.exp(-0.02**2 / 0.04**2) - math.exp(-0.02**2 / 0.25))
        torch.testing.assert_close(candidate[:2] - original[:2], torch.full((2,), expected_change))

    def test_weight_quadruples_forward_deficit_only_with_a_motion_target(self):
        zeros = torch.zeros(5, dtype=torch.float64)
        command = torch.tensor([.25, -.25, .25, -.25, .25], dtype=zeros.dtype)
        target = torch.tensor([.25, -.25, 0., -.25, .25], dtype=zeros.dtype)
        linear = torch.zeros(5, 3, dtype=zeros.dtype)
        linear[3, 0] = -.25
        angular = torch.zeros_like(linear)
        angular[4, 2] = .4
        args = (torch.zeros(5, 2, dtype=zeros.dtype), linear, angular,
                torch.zeros(5, 2, dtype=zeros.dtype), zeros, zeros.bool(), command, zeros)
        original = locomotion_reward(*args, fudan_tracking_dt=.01, fudan_forward_tracking_width_m_s=.25)
        candidate = locomotion_reward(*args, fudan_tracking_dt=.01, fudan_forward_tracking_width_m_s=.25,
                                      fudan_forward_tracking_weight=4., forward_target=target)
        deficit = .01 * (math.exp(-1.) - 1. + math.expm1(-.25**2 / 2.5))
        expected = zeros.clone()
        expected[[0, 1, 4]] = 3. * deficit
        torch.testing.assert_close(candidate - original, expected)
        self.assertTrue(torch.equal(candidate[2:4], original[2:4]))

    def test_bounded_high_speed_bonus_preserves_low_speed_and_release_rewards(self):
        target = torch.tensor([2., -2., 2., -2., .25, -.25, 0.])
        command = torch.tensor([2., -2., 2., -2., .25, -.25, .2])
        error = torch.tensor([-2., 2., 0., 0., -.1, .1, -.1])
        opts = dict(forward_huber_weight=1.8, motion_forward=target.abs() >= .02)
        baseline = fudan_velocity_tracking_reward(error, torch.zeros_like(error), .01, **opts)
        bounded = fudan_velocity_tracking_reward(
            error, torch.zeros_like(error), .01, high_speed_target=target,
            high_speed_tracking_bonus=.38, **opts)
        torch.testing.assert_close(bounded[4:], baseline[4:], rtol=0., atol=0.)
        torch.testing.assert_close(bounded[2:4], torch.full((2,), .39))
        self.assertTrue(bool((bounded[:2] > .01).all()))
        self.assertTrue(bool((bounded[:2] < bounded[2:4]).all()))

    def test_high_speed_pitch_cost_distinguishes_pitch_growth_from_recovery(self):
        targets = torch.tensor([2., -2., .25, 0.])
        zeros = torch.zeros_like(targets)
        angles = torch.tensor([[.15, 0.], [-.15, 0.], [.15, 0.], [.15, 0.]])
        angular = torch.tensor([[0., .5, 0.], [0., .5, 0.], [0., .5, 0.], [0., .5, 0.]])
        args = (angles, torch.zeros_like(angular), angular, torch.zeros_like(angles),
                zeros, zeros.bool(), targets, zeros)
        options = dict(fudan_tracking_dt=.01, forward_target=targets,
                       fudan_forward_huber_weight=1.8, fudan_high_speed_tracking_bonus=.38)
        baseline = locomotion_reward(*args, **options)
        result = locomotion_reward(*args, **options, high_speed_pitch_cost_weight=.8)
        torch.testing.assert_close(result - baseline, torch.tensor([-.8 * .07, 0., 0., 0.]))

    def test_near_target_pitch_cost_only_affects_fast_motion_in_target_direction(self):
        target = torch.tensor([.5, -.5, .5, -.5, .25, 0., 1., -2.])
        vx = torch.tensor([.4, -.4, .399, .5, .3, .6, .79, -1.65])
        zero = torch.zeros_like(vx)
        linear = torch.stack([vx, zero, zero], 1)
        angles = torch.stack([torch.full_like(vx, .12), zero], 1)
        args = (angles, linear, linear * 0, angles * 0, zero, zero.bool(), target, zero)
        kw = dict(fudan_tracking_dt=.01, forward_target=target, fudan_forward_huber_weight=1.8,
                  fudan_high_speed_tracking_bonus=.6, high_speed_pitch_cost_weight=.8)
        baseline = locomotion_reward(*args, **kw)
        trial = locomotion_reward(*args, **kw, near_target_pitch_cost_start_rad=.10)
        torch.testing.assert_close(baseline - trial, torch.tensor([.016, .016, 0., 0., 0., 0., 0., .016]))

    def test_reverse_pitch_cost_keeps_forward_and_parking_unchanged(self):
        target = torch.tensor([.5, -.5, -.5, -.5, -.25, 0., 1., -2.])
        vx = torch.tensor([.45, -.4, -.399, .5, -.3, .6, .99, -1.65])
        zero = torch.zeros_like(vx)
        linear = torch.stack([vx, zero, zero], 1)
        angles = torch.stack([torch.full_like(vx, .19), zero], 1)
        args = (angles, linear, linear * 0, angles * 0, zero, zero.bool(), target, zero)
        kw = dict(fudan_tracking_dt=.01, forward_target=target, fudan_forward_huber_weight=1.8,
                  fudan_high_speed_tracking_bonus=.6, high_speed_pitch_cost_weight=.8)
        baseline = locomotion_reward(*args, **kw)
        trial = locomotion_reward(*args, **kw, near_target_pitch_cost_start_rad=.10,
                                  near_target_pitch_reverse_only=True)
        torch.testing.assert_close(baseline - trial, torch.tensor([0., .032, 0., 0., 0., 0., 0., .032]))

    def test_pitch_conflict_cost_skips_recovery_parking_and_same_direction(self):
        from wheelleg.core.rewards.standing import moving_pitch_torque_conflict_cost

        actor = torch.tensor([[-.06, -.02], [.06, .02], [-.06, -.02], [-.06, -.02],
                              [-.06, -.02], [.06, .02], [-.06, -.02]])
        correction = torch.tensor([.08, -.08, .08, .08, .08, .08, .02])
        pitch = torch.tensor([.25, -.25, .25, .25, .25, .25, .18])
        rate = torch.tensor([.4, -.4, -.4, .4, .4, .4, .4])
        target = torch.tensor([1., -1., 1., .25, 0., 1., 1.])
        result = moving_pitch_torque_conflict_cost(actor, correction, pitch, rate, target)
        torch.testing.assert_close(result, torch.tensor([.04, .04, 0., 0., 0., 0., .01]))

    def test_high_speed_blend_preserves_idle_and_endpoints_and_smooths_the_transition(self):
        target = torch.tensor([0., .25, .45, .4999, .5001, .65, -2.], dtype=torch.float64)
        error = torch.full_like(target, .2)
        options = dict(forward_huber_weight=1.8, motion_forward=target >= .02,
                       high_speed_target=target, high_speed_tracking_bonus=.38)
        options['motion_forward'] = target.abs() >= .02
        old = fudan_velocity_tracking_reward(error, torch.zeros_like(target), .01, **options)
        blended = fudan_velocity_tracking_reward(
            error, torch.zeros_like(target), .01, high_speed_blend_width=.4, **options)
        torch.testing.assert_close(blended[[0,1,5,6]], old[[0,1,5,6]], rtol=0., atol=1e-12)
        self.assertGreater(float(blended[2]), float(old[2]))
        self.assertLess(float((blended[4]-blended[3]).abs()), .001)
        self.assertGreater(float((old[4]-old[3]).abs()), .1)

    def test_huber_replaces_only_moving_forward_deficit(self):
        zeros = torch.zeros(5, dtype=torch.float64)
        command = torch.tensor([.25, -.25, .10, 0., .25], dtype=zeros.dtype)
        target = torch.tensor([.25, -.25, 0., 0., .25], dtype=zeros.dtype)
        linear = torch.zeros(5, 3, dtype=zeros.dtype)
        linear[4, 0] = .25
        args = (torch.zeros(5, 2, dtype=zeros.dtype), linear, torch.zeros_like(linear),
                torch.zeros(5, 2, dtype=zeros.dtype), zeros, zeros.bool(), command, zeros)
        options = dict(fudan_tracking_dt=.01, fudan_forward_tracking_width_m_s=.25,
                       fudan_forward_tracking_weight=4., forward_target=target)
        baseline = locomotion_reward(*args, **options)
        candidate = locomotion_reward(*args, **options, fudan_forward_huber_weight=.4)
        self.assertTrue(torch.equal(candidate[2:], baseline[2:]))
        expected = baseline[4] - .4 * (math.hypot(.25, .05) - .05)
        torch.testing.assert_close(candidate[:2], expected.expand(2))

        directional = locomotion_reward(*args, **options, fudan_forward_huber_weight=.4,
                                        fudan_positive_forward_huber_weight=.8)
        torch.testing.assert_close(directional - candidate, torch.tensor([
            -.4 * (math.hypot(.25, .05) - .05), 0., 0., 0., 0.
        ], dtype=zeros.dtype))
