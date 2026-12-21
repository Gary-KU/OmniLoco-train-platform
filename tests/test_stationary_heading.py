"""Fast safety and sign regressions for the optional parked heading feedback."""
import math
import unittest

import torch

from wheelleg.core.control.encoder_hold import EncoderHold
from wheelleg.core.control.execution import RainForceExecution
from wheelleg.core.control.rainforce import RainForceActuators, RainForceConfig
from wheelleg.core.observations.odometry import StationaryCalibratedGyroHeading
from wheelleg.core.observations.sensors import SensorSampler
from wheelleg.config import standing_config


class StationaryHeadingTest(unittest.TestCase):
    def test_zero_position_gain_keeps_odometry_heading_and_height_trim(self):
        hold = EncoderHold(2, 'cpu', .09, 0., 6., .08, .2, -.67)
        hold.available[:] = True
        hold.odometry.distance[:] = torch.tensor([.04, -.05])
        hold.odometry.yaw[:] = torch.tensor([.01, -.02])
        commands = torch.zeros(2, 4)
        commands[:, 3] = .09
        forward, yaw = hold.corrections(commands, commands)
        torch.testing.assert_close(forward, torch.zeros(2), rtol=0, atol=0)
        torch.testing.assert_close(yaw, torch.tensor([-.06, .12]))
        torch.testing.assert_close(hold.position_error_m(), torch.tensor([.04, -.05]))
        commands[:, 3] = .10
        forward, _ = hold.corrections(commands, commands)
        torch.testing.assert_close(forward, torch.full((2,), -.0067), atol=1e-7, rtol=0)
        hold.reset(torch.tensor([0]))
        self.assertEqual(float(hold.odometry.distance[0]), 0.)
        self.assertAlmostEqual(float(hold.odometry.distance[1]), -.05)
        self.assertTrue(bool(hold.available[1]))

    def test_negative_position_gain_is_rejected(self):
        for gain in (-.01, float('nan'), float('inf')):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                EncoderHold(1, 'cpu', .09, gain, 6., .08, .2, -.67)

    def test_prearm_heading_observes_slip_at_very_low_wheel_speed(self):
        dt = .002
        old = StationaryCalibratedGyroHeading(1, "cpu", dt)
        calibrated = StationaryCalibratedGyroHeading(1, "cpu", dt)
        calibrated.calibrate_at_rest(torch.full((500, 1), .005))
        still_wheel = torch.zeros(1)
        stopped = torch.zeros(1, 4)
        ready = torch.ones(1, dtype=torch.bool)
        sensors = torch.zeros(1, 13)
        sensors[:, 2] = .008  # .005 bias + .003 physical yaw; wheels report zero
        for _ in range(500):
            old.update(sensors, still_wheel, stopped, stopped, ready, ready)
            calibrated.update(sensors, still_wheel, stopped, stopped, ready, ready)
        torch.testing.assert_close(old.heading, torch.zeros(1))
        torch.testing.assert_close(calibrated.heading, torch.tensor([.003]))
        calibrated.reset(torch.tensor([0]))
        self.assertFalse(bool(calibrated.prearm_calibrated[0]))

    def test_prearm_capture_does_not_advance_trial_noise(self):
        sampler = SensorSampler(2, "cpu", 1, [0.] * 13, [.01] * 13, 17)
        sampler.reset(torch.arange(2), torch.zeros(2, 13))
        rng = sampler.generator.get_state().clone()
        samples = sampler.simulated_stationary_yaw_samples(500, 123)
        torch.testing.assert_close(samples, sampler.bias[:, 2].expand(500, 2))
        self.assertTrue(torch.equal(rng, sampler.generator.get_state()))

    def test_prearm_trim_keeps_trained_policy_reference_unchanged(self):
        baseline, trimmed = (EncoderHold(1, "cpu", .09, .8, 6., .08, .2, -.67, gyro_heading=True)
                             for _ in range(2))
        trimmed.calibrate_trim_heading_at_rest(torch.full((500, 1), .005))
        sensors = torch.zeros(1, 13)
        sensors[:, 5:7] = .09
        sensors[:, 2] = .008
        wheels = torch.zeros(1, 2)
        commands = torch.zeros(1, 4)
        commands[:, 3] = .09
        for _ in range(50):
            for hold in (baseline, trimmed):
                hold.update(sensors, wheels, commands, commands, torch.ones(1, dtype=torch.bool))
        torch.testing.assert_close(trimmed.corrections(commands, commands),
                                   baseline.corrections(commands, commands), rtol=0, atol=0)
        self.assertGreater(trimmed.heading_error_rad()[0].item(), 0.)
        trimmed.reset(torch.tensor([0]))
        torch.testing.assert_close(trimmed.heading_error_rad(), torch.zeros(1))

    def test_wrap_and_estimator_unavailable(self):
        hold = EncoderHold(2, "cpu", .09, .8, 6., .08, .2, -.67)
        hold.odometry.yaw[:] = torch.tensor([-math.pi + .01, .2])
        hold.heading_reference[:] = torch.tensor([math.pi - .01, 0.])
        hold.available[:] = torch.tensor([True, False])
        torch.testing.assert_close(hold.heading_error_rad(), torch.tensor([.02, 0.]))

    def test_trim_never_spends_balance_budget(self):
        cfg = RainForceConfig()
        original = RainForceActuators(4, config=cfg)
        adjusted = RainForceActuators(4, config=cfg)
        original.elapsed[:] = adjusted.elapsed[:] = 1.
        requested = torch.tensor([[.02, .02], [.102, .102], [.025, .03], [.02, .02]])
        rates = torch.zeros_like(requested)
        neutral = torch.tensor([True, True, False, True])
        trim = torch.tensor([-.003, -.003, -.003, 0.])
        baseline = original.allocate_wheels(requested, rates, neutral)
        result = adjusted.allocate_wheels(requested, rates, neutral, trim)
        torch.testing.assert_close(result["allocated_common_nm"], baseline["allocated_common_nm"], rtol=0, atol=0)
        torch.testing.assert_close(result["allocated_diff_nm"][0], torch.tensor(-.003))
        torch.testing.assert_close(result["allocated_diff_nm"][1:], baseline["allocated_diff_nm"][1:], rtol=0, atol=0)
        self.assertTrue(bool((result["allocated_forward_nm"].abs() <= cfg.wheel_budget_end_nm + 1e-7).all()))
        self.assertTrue(bool((result["slew_limited_forward_nm"].abs() <= cfg.wheel_slew_nm_s * cfg.dt + 1e-7).all()))

    def test_trim_sign_and_parked_startup_gating(self):
        config = standing_config()
        execution = RainForceExecution(5, .0005, config["rainforce"])
        execution.warmup[:] = 6
        execution.first_commit[:] = False
        execution.contract.elapsed[:] = torch.tensor([10., 0., 10., 10., 10.])
        targets = torch.zeros(5, 4)
        targets[:, 3] = .09
        targets[2, 0] = .3               # driving forward
        targets[3, 2] = .3               # turning on command
        sensed = torch.zeros(5, 6)
        control = dict(config["control"], stationary_heading_kp_nm_rad=.03)
        execution.prepare(sensed, torch.zeros(5, 13), sensed, sensed, control,
                          torch.zeros(5, 4, dtype=torch.bool), targets,
                          heading_error_rad=torch.tensor([.2, .2, .2, .2, float("nan")]))
        torch.testing.assert_close(execution.last["stationary_heading_trim_request_nm"],
                                   torch.tensor([-.003, 0., 0., 0., 0.]))
        torch.testing.assert_close(execution.last["allocated_diff_nm"], torch.tensor([-.003, 0., 0., 0., 0.]))

    def test_extra_trim_is_bounded_by_neutral_limit_and_remaining_headroom(self):
        core = RainForceActuators(2)
        core.elapsed[:] = 2.
        torque = torch.tensor([[0., 0.], [.098, .098]])
        result = core.allocate_wheels(torque, torch.zeros_like(torque),
                                      torch.ones(2, dtype=torch.bool), torch.full((2,), .03))
        torch.testing.assert_close(result["allocated_common_nm"], torque.mean(-1))
        torch.testing.assert_close(result["allocated_diff_nm"], torch.tensor([.012, .002]))
        self.assertTrue(bool((result["allocated_forward_nm"].abs() <= .1000001).all()))

    def test_parked_pitch_trim_is_common_bounded_and_disabled_during_motion(self):
        cfg = standing_config()
        execution = RainForceExecution(5, .0005, cfg["rainforce"])
        execution.warmup[:] = 6
        execution.first_commit[:] = False
        execution.contract.elapsed[:] = torch.tensor([10., 10., 10., 10., 1.])
        commands = torch.zeros(5, 4)
        commands[:, 3] = .08
        commands[2, 0], commands[3, 2] = .3, .3
        sensors = torch.zeros(5, 13)
        sensors[:, 0] = torch.tensor([.10, .03, .10, .10, .10])
        zeros = torch.zeros(5, 6)
        control = dict(cfg["control"], stationary_pitch_kp_nm_rad=.6, stationary_pitch_target_rad=.04)
        execution.prepare(zeros, sensors, zeros, zeros, control,
                          torch.zeros(5, 4, dtype=torch.bool), commands)
        torch.testing.assert_close(execution.last["allocated_common_nm"],
                                   torch.tensor([.02, -.006, 0., 0., 0.]))
        torch.testing.assert_close(execution.last["allocated_diff_nm"], torch.zeros(5))

    def test_position_to_pitch_has_return_sign_and_bounds(self):
        cfg = standing_config()
        execution = RainForceExecution(4, .0005, cfg["rainforce"])
        execution.warmup[:] = 6
        execution.first_commit[:] = False
        execution.contract.elapsed[:] = 6.
        commands = torch.zeros(4, 4)
        commands[:, 3] = .08
        sensors = torch.zeros(4, 13)
        sensors[:, 0] = .04
        zeros = torch.zeros(4, 6)
        control = dict(cfg["control"], stationary_pitch_kp_nm_rad=.6, stationary_pitch_target_rad=.04,
                       stationary_position_to_pitch_rad_m=.4)
        execution.prepare(zeros, sensors, zeros, zeros, control,
                          torch.zeros(4, 4, dtype=torch.bool), commands,
                          position_error_m=torch.tensor([.01, -.01, .20, float("nan")]))
        torch.testing.assert_close(execution.last["allocated_common_nm"],
                                   torch.tensor([.0024, -.0024, .015, 0.]))
        torch.testing.assert_close(execution.last["allocated_diff_nm"], torch.zeros(4))

if __name__ == "__main__":
    unittest.main()
