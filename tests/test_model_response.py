"""Trial gains are explicit and never change actuator protection or source models."""
from copy import deepcopy
import unittest

from omniloco.core.rewards.model_response import (motor_model_for_trial, apply_trial_damping,
    apply_startup_balance_candidate, apply_startup_assistance_profile)


class ModelResponseTest(unittest.TestCase):
    def test_low_speed_reward_prefers_tracking_over_overshoot_and_stopping(self):
        import torch
        from omniloco.core.rewards.standing import low_speed_tracking_reward

        for direction in (1, -1):
            speed = direction * torch.tensor([0.10, 0.20, 0.00])
            command = torch.full_like(speed, direction * 0.10)
            linear = torch.stack((speed, torch.zeros_like(speed)), dim=1)
            reward = low_speed_tracking_reward(
                torch.zeros(3, 2), linear, torch.zeros(3, 3), torch.zeros(3, 2),
                torch.zeros(3), torch.zeros(3, dtype=torch.bool), command,
            )
            self.assertGreater(reward[0].item(), reward[1].item())
            self.assertGreater(reward[0].item(), reward[2].item())

    def test_parked_wheel_target_is_soft_and_only_after_startup(self):
        import torch
        from omniloco.core.rewards.startup import StationaryWheelSpeedCost

        class Env:
            num_envs = 3
            device = 'cpu'

            def step(self, actions):
                speeds = torch.zeros(3, 6)
                speeds[:, 4] = torch.tensor([3., 3., 1.])
                return None, None, torch.ones(3), torch.zeros(3, dtype=torch.bool), {
                    'balance': {'speed_peak': speeds},
                    'rainforce': {'elapsed_s': torch.tensor([5., 8., 8.])},
                }

        _, _, reward, done, _ = StationaryWheelSpeedCost(
            Env(), parked_target=2., startup_cost=False).step(None)
        self.assertEqual(reward[0].item(), 1.)
        self.assertLess(reward[1].item(), reward[2].item())
        self.assertLess(reward[2].item(), 1.)
        self.assertFalse(done.any())

    def test_parked_cost_ramps_in_and_tracks_jitter_only_when_parked(self):
        import torch
        from omniloco.core.rewards.startup import StationaryWheelSpeedCost, StartupWheelMetrics

        class Env:
            num_envs = 5
            device = 'cpu'

            def step(self, actions):
                speed = torch.zeros(5, 6)
                speed[:, 4] = torch.tensor([3., 3., 3., 4., 1.])
                return None, None, torch.ones(5), torch.zeros(5, dtype=torch.bool), {
                    'balance': {'speed_peak': speed},
                    'rainforce': {'elapsed_s': torch.tensor([5., 6., 7., 8., 8.])},
                    'parked_command': torch.tensor([True, True, True, False, True]),
                }

        _, _, reward, done, info = StationaryWheelSpeedCost(
            Env(), parked_target=1.5, parked_ramp_s=2., startup_cost=False).step(None)
        self.assertEqual(reward[0].item(), 1.)
        self.assertEqual(reward[3].item(), 1.)
        self.assertAlmostEqual(reward[1].item(), (1. + reward[2].item()) / 2., places=6)
        metrics = StartupWheelMetrics()
        metrics.reset()
        metrics.update(None, reward, done, info)
        report = metrics.compute(1)
        self.assertEqual(report['Parked/scored_samples'], 2)
        self.assertAlmostEqual(report['Parked/wheel_interval_peak_rms_rad_s'], 5. ** .5)
        self.assertEqual(report['Parked/wheel_over_2_rad_s_fraction'], .5)

    def test_synchronous_can_keeps_period_and_delays_all_six(self):
        from omniloco.config import standing_config
        from omniloco.core.control.base_execution import make_execution
        import torch
        cfg = standing_config(.09)
        cfg['simulation_can_sync_delay_s'] = .0005
        execution = make_execution(cfg, 1, .0005)
        execution.pending_iq[:] = 1.
        execution.apply_substep()
        self.assertTrue(torch.equal(execution.wire_iq, torch.zeros(1, 6)))
        execution.apply_substep()
        self.assertTrue(torch.equal(execution.wire_iq, torch.ones(1, 6)))
        execution.pending_iq[:] = .5
        for _ in range(3):
            execution.apply_substep()
        self.assertTrue(torch.equal(execution.wire_iq, torch.ones(1, 6)))
        execution.apply_substep()
        self.assertTrue(torch.equal(execution.wire_iq, torch.full((1, 6), .5)))
        cfg['simulation_can_sync_delay_s'] = .002
        with self.assertRaises(ValueError):
            make_execution(cfg, 1, .0005)

    def test_preserve_saved_channels_when_overriding_one(self):
        source = {'hip_tau_s': .003, 'wheel_tau_s': .002}
        override = motor_model_for_trial(source, .001669)
        self.assertEqual(override, {'hip_tau_s': .001669, 'wheel_tau_s': .002})
        self.assertEqual(source, {'hip_tau_s': .003, 'wheel_tau_s': .002})
        self.assertEqual(motor_model_for_trial({}), {'hip_tau_s': 0., 'wheel_tau_s': 0.})

    def test_invalid_lag_rejected(self):
        for value in [-1., float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                motor_model_for_trial({}, value)

    def test_only_damping_changes(self):
        original = {'control': {'leg_kd': .08, 'leg_differential_kd': .08},
                    'rainforce': {'hip_damping_filter_s': .004, 'wheel_guard_rad_s': 10.,
                                  'hip_iq_limit_a': 2.3, 'wheel_budget_end_nm': .1}}
        candidate = deepcopy(original)
        self.assertEqual(apply_trial_damping(candidate, .01, .01),
                         {'leg_kd': .01, 'leg_differential_kd': .01})
        self.assertEqual(candidate['rainforce'], original['rainforce'])
        before = deepcopy(candidate)
        with self.assertRaises(ValueError):
            apply_trial_damping(candidate, .005, float('nan'))
        self.assertEqual(before, candidate)

    def test_startup_profile_keeps_limits(self):
        from omniloco.config import standing_config
        source=standing_config(.08)
        candidate=deepcopy(source)
        apply_startup_balance_candidate(candidate,startup_height_m=.08)
        self.assertEqual(candidate['rainforce']['hip_target_length_m'],.08)
        self.assertEqual(candidate['control']['leg_kd'],.008)
        for k in ('wheel_guard_rad_s','wheel_budget_end_nm','hip_iq_limit_a',
                  'hip_iq_slew_a_s','wheel_slew_nm_s','neutral_diff_cap_nm'):
            self.assertEqual(candidate['rainforce'][k],source['rainforce'][k])
        self.assertNotIn('startup_balance',source['control'])

    def test_direct_stage_only_removes_balance_feedback(self):
        from omniloco.config import standing_config
        full=standing_config(.09)
        direct=deepcopy(full)
        apply_startup_assistance_profile(full,'full',.09)
        apply_startup_assistance_profile(direct,'direct',.09)
        self.assertIn('startup_balance',full['control'])
        self.assertNotIn('startup_balance',direct['control'])
        self.assertEqual(full['rainforce'],direct['rainforce'])
        self.assertEqual({k:v for k,v in full['control'].items() if k!='startup_balance'},direct['control'])


if __name__ == '__main__':
    unittest.main()
