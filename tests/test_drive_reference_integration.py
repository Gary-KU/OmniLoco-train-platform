"""Exercise Gym command refresh and reset paths without creating a simulator."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

GYM_AVAILABLE = False
if importlib.util.find_spec('isaacgym') is not None:
    try:
        import isaacgym  # noqa: F401
        GYM_AVAILABLE = True
    except ImportError:
        pass

import torch

from wheelleg.core.control.drive_velocity_reference import DriveVelocityReference
from wheelleg.core.control.encoder_hold import EncoderHold
from wheelleg.core.control.parking_pitch_trim import ParkingPitchTrim
from wheelleg.core.observations.sensors import COMMAND_SLICE, COMMAND_SCALES, build_sensor_frame


@unittest.skipUnless(GYM_AVAILABLE, 'Isaac Gym runtime is required for adapter tests')
class GymDriveReferenceIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from wheelleg.backends.isaacgym.environment import IsaacGymBalance
        from wheelleg.backends.isaacgym.sensor_task import SensorWheelLegged
        cls.adapter, cls.sensor_adapter = IsaacGymBalance, SensorWheelLegged

    def state(self, kp=1.):
        s = self.adapter.__new__(self.adapter)
        s.num_envs, s.device, s.dt = 3, 'cpu', .01
        s.commands = torch.zeros(3, 4)
        s.commands[:, 0] = torch.tensor([.08, -.08, .04])
        s.commands[:, 3] = .09
        s.command_targets = s.commands.clone()
        s.actions = torch.arange(18, dtype=torch.float32).reshape(3, 6)*.01
        sensors = torch.zeros(3, 13)
        sensors[:, 5:7] = .09
        s.sensor_sampler = SimpleNamespace(sample=sensors.clone(), queue=sensors[:, None].clone())
        s.sensor_sampler.reset = Mock()
        s.sensor_sampler.advance = Mock()
        s.wheel_sensor = SimpleNamespace(sample=torch.zeros(3, 2), queue=torch.zeros(3, 1, 2), reset=Mock(), advance=Mock())
        s.execution = SimpleNamespace(feedback_sensors=sensors.clone(), feedback_q=torch.zeros(3, 6), reset=Mock())
        s.dof_state = torch.zeros(3, 6, 2)
        s.action_indices = list(range(6))
        s.sensor_reset_pending = torch.zeros(3, dtype=torch.bool)
        s.episode_length_buf = torch.full((3,), 500, dtype=torch.long)
        s.hold = EncoderHold(3, 'cpu', .09, .8, 6., .08, .2, -.67)
        s.hold.available[:] = True
        s.hold.odometry.initialized[:] = True
        s.parking_pitch_trim = ParkingPitchTrim(3, 'cpu', .01, kp=.5, ki=.1, kd=.2,
            limit=.05236, rate=.035, velocity_source='kinematic')
        s.parking_pitch_trim.velocity[:] = torch.tensor([.04, -.04, .02])
        s.parking_pitch_trim.was_ready[:] = True
        s.drive_velocity_reference = None if kp is None else DriveVelocityReference(3, 'cpu', kp=kp)
        s.history = torch.arange(3*5*22, dtype=torch.float32).reshape(3, 5, 22)*.001
        s.slice_obs = build_sensor_frame(sensors, s.commands, s.actions)
        s.obs_buf = torch.cat((s.history.reshape(3, -1), s.slice_obs), -1)
        s._sensor_truth = Mock(side_effect=AssertionError('reference update must not read simulator truth'))
        return s

    def assert_reference(self, s, expected):
        expected = expected[:, [0, 2, 3]] * s.commands.new_tensor(COMMAND_SCALES)
        for actual in (s.slice_obs[:, COMMAND_SLICE], s.obs_buf[:, -9:-6], s.history[:, -1, COMMAND_SLICE]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_refresh_preserves_p_and_does_not_advance_sensor_or_history(self):
        s = self.state()
        older = s.history[:, :-1].clone()
        reference = s.commands.clone()
        reference[:, 0] += torch.tensor([.04, -.04, .02])
        for _ in range(3):
            s._refresh_command_observations()
            self.assert_reference(s, reference)
        torch.testing.assert_close(s.history[:, :-1], older, rtol=0, atol=0)
        s.sensor_sampler.advance.assert_not_called()
        s.wheel_sensor.advance.assert_not_called()
        s._sensor_truth.assert_not_called()

    def test_target_release_refresh_removes_p_while_slew_still_nonzero(self):
        s = self.state()
        s._refresh_command_observations()
        s.command_targets[:, 0] = 0
        s._refresh_command_observations()
        self.assert_reference(s, s.commands)
        torch.testing.assert_close(s.drive_velocity_reference.correction, torch.zeros(3), rtol=0, atol=0)
        self.assertFalse(bool(s.drive_velocity_reference.active.any()))

    def test_set_commands_recomputes_drive_release_and_turn_immediately(self):
        s = self.state()
        s.set_commands(s.commands.clone())
        self.assertTrue(bool(s.drive_velocity_reference.active.all()))
        zero = s.commands.clone()
        zero[:, :3] = 0
        s.set_commands(zero)
        self.assert_reference(s, zero)
        self.assertFalse(bool(s.drive_velocity_reference.active.any()))
        turning = zero.clone()
        turning[:, 0] = .08
        turning[:, 2] = .1
        s.set_commands(turning)
        self.assert_reference(s, turning)
        self.assertFalse(bool(s.drive_velocity_reference.active.any()))

    def test_random_command_end_of_step_refresh_uses_new_slew_and_target(self):
        s = self.state()
        s.random_commands, s.motion_start_steps = True, 0
        s.command_resample_steps = 0
        s.linear_acceleration, s.yaw_acceleration, s.leg_length_rate = .8, 2.5, .01
        s.command_targets[0, 0] = 0
        s.command_targets[1, 0] = -.1
        older = s.history[:, :-1].clone()
        resamples = s._advance_random_commands(torch.zeros(3, dtype=torch.bool))
        self.assertEqual(resamples, 0)
        self.assertAlmostEqual(float(s.commands[0, 0]), .072, places=6)
        self.assertAlmostEqual(float(s.commands[1, 0]), -.088, places=6)
        reference = s.commands.clone()
        reference[1, 0] -= .04
        reference[2, 0] += .02
        self.assert_reference(s, reference)
        self.assertEqual(s.drive_velocity_reference.active.tolist(), [False, True, True])
        torch.testing.assert_close(s.history[:, :-1], older, rtol=0, atol=0)
        s.sensor_sampler.advance.assert_not_called()

    def test_partial_reset_keeps_survivor_frames_filter_and_correction_exact(self):
        s = self.state()
        s._refresh_command_observations()
        survivors = torch.tensor([0, 2])
        old_obs, old_slice, old_history = s.obs_buf.clone(), s.slice_obs.clone(), s.history.clone()
        old_velocity = s.parking_pitch_trim.velocity.clone()
        old_correction = s.drive_velocity_reference.correction.clone()
        old_active = s.drive_velocity_reference.active.clone()
        # These are the ordinary base _reset_idx effects; no simulator exists.
        s.commands[1, :3] = 0
        s.command_targets[1] = s.commands[1]
        s.history[1] = 0
        s.episode_length_buf[1] = 0
        s.sensor_reset_pending[1] = True
        s._sensor_truth = Mock(return_value=s.sensor_sampler.sample.clone())
        with patch.object(s.parking_pitch_trim, 'update', wraps=s.parking_pitch_trim.update) as update:
            s._observations(advance_history=False)
            update.assert_not_called()
        for actual, expected in ((s.obs_buf, old_obs), (s.slice_obs, old_slice), (s.history, old_history),
                                 (s.parking_pitch_trim.velocity, old_velocity),
                                 (s.drive_velocity_reference.correction, old_correction),
                                 (s.drive_velocity_reference.active, old_active)):
            torch.testing.assert_close(actual[survivors], expected[survivors], rtol=0, atol=0)
        self.assertEqual(float(s.drive_velocity_reference.correction[1]), 0.)
        self.assertFalse(bool(s.drive_velocity_reference.active[1]))
        self.assertFalse(bool(s.parking_pitch_trim.was_ready[1]))
        s.sensor_sampler.advance.assert_not_called()
        s.wheel_sensor.advance.assert_not_called()

    def test_disabled_and_zero_gain_policy_reference_are_bitwise_legacy(self):
        for kp in (None, 0.):
            with self.subTest(kp=kp):
                s = self.state(kp)
                s.hold.odometry.yaw[:] = torch.tensor([.01, -.02, .03])
                forward, yaw = s.hold.corrections(s.commands, s.command_targets)
                expected = s.commands.clone()
                expected[:, 0] += forward
                expected[:, 2] += yaw
                if kp == 0:
                    s.drive_velocity_reference.update = Mock(side_effect=AssertionError('disabled controller was called'))
                actual = s._policy_commands()
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
                s._refresh_command_observations()
                self.assert_reference(s, expected)

    def test_policy_commands_uses_shared_velocity_and_preserves_heading_reference(self):
        s = self.state()
        s.hold.odometry.yaw[:] = .01
        reference = s._policy_commands()
        torch.testing.assert_close(reference[:, 0], s.commands[:, 0]+torch.tensor([.04, -.04, .02]))
        torch.testing.assert_close(reference[:, 2], torch.full((3,), -.06))
        self.assertTrue(bool(s.drive_velocity_reference.active.all()))
        s._sensor_truth.assert_not_called()

    def allocation_state(self, parking, drive):
        s = self.adapter.__new__(self.adapter)
        s.num_envs, s.device, s.dt, s.physics_dt = 2, 'cpu', .01, .0005
        s.cfg, s.robot = SimpleNamespace(seed=7), None
        s.command_targets = torch.zeros(2, 4)
        s.common_config = dict(control=dict(encoder_hold_position_kp=.8, encoder_hold_heading_kp=6.,
            encoder_hold_speed_limit=.08, encoder_hold_yaw_limit=.2, encoder_hold_height_slope=-.67,
            encoder_hold_turn_reference_scale=1.12, encoder_hold_gyro_heading=False),
            sensors=dict(delay_steps=0, noise_std=[0.] * 13, bias_std=[0.] * 13,
                wheel_angle_noise_std=0., wheel_angle_bias_std=0.))
        if parking is not None:
            s.common_config['parking_pitch_trim'] = parking
        if drive is not None:
            s.common_config['drive_velocity_reference'] = drive
        return s

    def test_positive_gain_requires_kinematic_trim_without_drive_integral(self):
        parking = dict(kp=.5, ki=.1, kd=.2, limit=.05236, rate=.035,
                       velocity_source='kinematic')
        cases = [None, dict(parking, velocity_source='distance'), dict(parking, drive_velocity_ki=.1)]
        for bad in cases:
            with self.subTest(parking=bad):
                s = self.allocation_state(bad, dict(kp=1.))
                execution = SimpleNamespace(config=SimpleNamespace(feedback_period_s=.001))
                with patch.object(self.sensor_adapter, '_allocate_buffers'), patch('wheelleg.backends.isaacgym.environment.make_execution', return_value=execution):
                    with self.assertRaisesRegex(ValueError, 'kinematic parking velocity'):
                        s._allocate_buffers()
        for drive in (None, dict(kp=0.)):
            s = self.allocation_state(None, drive)
            execution = SimpleNamespace(config=SimpleNamespace(feedback_period_s=.001))
            with patch.object(self.sensor_adapter, '_allocate_buffers'), patch('wheelleg.backends.isaacgym.environment.make_execution', return_value=execution):
                s._allocate_buffers()


if __name__ == '__main__':
    unittest.main()
