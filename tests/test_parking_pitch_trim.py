"""State isolation and failure handling for the experimental parking outer loop."""
import unittest

import torch

from omniloco.core.control.parking_pitch_trim import ParkingPitchTrim
from omniloco.core.observations.odometry import PlanarWheelOdometry
from omniloco.core.model.geometry import WHEEL_RADIUS


class ParkingPitchTrimTest(unittest.TestCase):
    def make(self, n=2, **kwargs):
        options = dict(kp=.5, ki=.1, kd=.2, limit=.05236, rate=.035)
        options.update(kwargs)
        return ParkingPitchTrim(n, 'cpu', .01, **options)

    def step(self, trim, distance, error, command=0., available=True,
             measured_velocity=None):
        n = len(trim.correction)
        commands = torch.zeros(n, 4)
        commands[:, 0] = command
        measured = (None if measured_velocity is None
                    else torch.full((n,), measured_velocity))
        return trim.update(torch.full((n,), distance), torch.full((n,), error),
                           commands, commands, torch.full((n,), available),
                           torch.full((n,), 10.), measured)

    def test_saturation_recovers_without_integrator_windup(self):
        trim = self.make()
        for _ in range(500):
            self.step(trim, 0., 10.)
        self.assertLessEqual(float(trim.correction.abs().max()), trim.limit+1e-7)
        self.assertEqual(float(trim.integral.abs().max()), 0.)
        for _ in range(300):
            self.step(trim, 0., 0.)
        torch.testing.assert_close(trim.correction, torch.zeros(2), atol=1e-7, rtol=0)

    def test_driver_freezes_offset_instead_of_old_parking_error(self):
        trim = self.make()
        for _ in range(100):
            self.step(trim, .02, .02)
        learned = trim.correction.clone()
        for _ in range(200):
            self.step(trim, 1., 1., command=.08)
        torch.testing.assert_close(trim.correction, learned, atol=1e-7, rtol=0)
        torch.testing.assert_close(trim.integral, learned, atol=1e-7, rtol=0)

    def assert_transient_decays_without_capture(self, trim, error, velocity):
        for _ in range(60):
            self.step(trim, 0., error, measured_velocity=velocity)
        transient = trim.correction.clone()
        self.assertGreater(float(transient.abs().min()), .009)
        torch.testing.assert_close(trim.integral, torch.zeros_like(trim.integral))

        # Keep the P/D input present while driving: only the parking gate,
        # rather than disappearance of the disturbance, should remove it.
        for index in range(60):
            previous = trim.correction.clone()
            self.step(trim, 0., error, command=.08, measured_velocity=velocity)
            torch.testing.assert_close(trim.integral, torch.zeros_like(trim.integral))
            self.assertTrue(bool((trim.correction.abs() <= previous.abs()+1e-7).all()))
            self.assertTrue(bool(((trim.correction-previous).abs()
                                  <= trim.rate*trim.dt+1e-7).all()))
            if index == 0:
                expected = transient - transient.sign()*trim.rate*trim.dt
                torch.testing.assert_close(trim.correction, expected, atol=1e-7, rtol=0)
        torch.testing.assert_close(trim.correction, torch.zeros_like(trim.correction),
                                   atol=1e-7, rtol=0)

    def test_no_capture_p_transient_exits_smoothly_without_becoming_integral(self):
        for error in (.02, -.02):
            with self.subTest(error=error):
                trim = self.make(kp=.5, ki=0., kd=0., capture_on_drive=False,
                                 velocity_source='kinematic', velocity_filter_s=0.)
                self.assert_transient_decays_without_capture(trim, error, 0.)

    def test_no_capture_d_transient_exits_smoothly_without_becoming_integral(self):
        for velocity in (.05, -.05):
            with self.subTest(velocity=velocity):
                trim = self.make(kp=0., ki=0., kd=.2, capture_on_drive=False,
                                 velocity_source='kinematic', velocity_filter_s=0.)
                self.assert_transient_decays_without_capture(trim, 0., velocity)

    def test_no_capture_preserves_learned_integral_and_isolates_partial_reset(self):
        trim = self.make(capture_on_drive=False, velocity_source='kinematic',
                         velocity_filter_s=0.)
        for _ in range(100):
            self.step(trim, 0., .02, measured_velocity=.05)
        learned = trim.integral.clone()
        self.assertGreater(float(learned.min()), 0.)
        self.assertGreater(float((trim.correction-learned).abs().min()), .01)
        for _ in range(150):
            self.step(trim, 0., .5, command=.08, measured_velocity=.2)
            torch.testing.assert_close(trim.integral, learned, atol=1e-7, rtol=0)
        torch.testing.assert_close(trim.correction, learned, atol=1e-7, rtol=0)

        saved = [value[1].clone() for value in
                 (trim.correction, trim.integral, trim.velocity, trim.last_distance,
                  trim.was_parked, trim.was_ready)]
        trim.reset(torch.tensor([0]))
        for value, expected in zip(
                (trim.correction, trim.integral, trim.velocity, trim.last_distance,
                 trim.was_parked, trim.was_ready), saved):
            self.assertEqual(float(value[0]), 0.)
            torch.testing.assert_close(value[1], expected, rtol=0, atol=0)
        self.step(trim, 0., .5, command=.08, measured_velocity=.2)
        self.assertEqual(float(trim.integral[0]), 0.)
        torch.testing.assert_close(trim.integral[1], learned[1], rtol=0, atol=0)
        torch.testing.assert_close(trim.correction[1], learned[1], atol=1e-7, rtol=0)

    def test_drive_velocity_integrates_signed_error_against_slew_command(self):
        trim = self.make(n=4, capture_on_drive=False, velocity_source='kinematic',
                         velocity_filter_s=0., drive_velocity_ki=.4)
        commands = torch.zeros(4, 4)
        commands[:, 0] = torch.tensor([.08, .08, -.08, -.08])
        targets = commands.clone()
        targets[:, 0] = torch.tensor([.1, .1, -.1, -.1])
        measured = torch.tensor([.12, .04, -.04, -.12])
        expected_delta = torch.tensor([.00016, -.00016, .00016, -.00016])
        for step in (1, 2):
            # A large unused parking position error must not change driving
            # integration or its anti-windup decision.
            trim.update(torch.zeros(4), torch.ones(4), commands, targets,
                        torch.ones(4, dtype=torch.bool), torch.full((4,), 10.), measured)
            torch.testing.assert_close(trim.integral, step*expected_delta, atol=1e-9, rtol=0)
            torch.testing.assert_close(trim.correction, trim.integral, atol=1e-9, rtol=0)

    def test_drive_velocity_uses_filtered_measurement(self):
        trim = self.make(capture_on_drive=False, velocity_source='kinematic',
                         velocity_filter_s=.03, drive_velocity_ki=.4)
        # The filter starts at zero: 0.12 m/s becomes 0.03 then 0.0525.
        self.step(trim, 0., 0., command=.08, measured_velocity=.12)
        torch.testing.assert_close(trim.velocity, torch.full((2,), .03), atol=1e-8, rtol=0)
        torch.testing.assert_close(trim.integral, torch.full((2,), -.0002), atol=1e-9, rtol=0)
        self.step(trim, 0., 0., command=.08, measured_velocity=.12)
        torch.testing.assert_close(trim.velocity, torch.full((2,), .0525), atol=1e-8, rtol=0)
        torch.testing.assert_close(trim.integral, torch.full((2,), -.00031), atol=1e-9, rtol=0)

    def test_drive_velocity_freezes_immediately_when_target_is_released(self):
        trim = self.make(capture_on_drive=False, velocity_source='kinematic',
                         velocity_filter_s=0., drive_velocity_ki=.4)
        commands = torch.zeros(2, 4)
        commands[:, 0] = torch.tensor([.08, -.08])
        targets = commands.clone()
        measured = torch.tensor([.12, -.12])
        zeros, ready, elapsed = torch.zeros(2), torch.ones(2, dtype=torch.bool), torch.full((2,), 10.)
        trim.update(zeros, zeros, commands, targets, ready, elapsed, measured)
        learned = trim.integral.clone()
        self.assertTrue(bool((learned.abs() > 0).all()))
        targets[:, 0] = 0.
        for _ in range(20):
            # Slew commands still indicate motion, so parking integration is
            # also inactive. Releasing the target alone must stop driving I.
            trim.update(zeros, torch.ones(2), commands, targets, ready, elapsed, measured)
            torch.testing.assert_close(trim.integral, learned, rtol=0, atol=0)

    def test_drive_velocity_is_gated_by_turn_target_and_slew_turn_command(self):
        trim = self.make(n=4, capture_on_drive=False, velocity_source='kinematic',
                         velocity_filter_s=0., drive_velocity_ki=.4)
        commands = torch.zeros(4, 4)
        commands[:, 0] = .08
        commands[:, 2] = torch.tensor([0., 0., .02, -.02])
        targets = commands.clone()
        targets[:, 2] = torch.tensor([.1, -.1, 0., 0.])
        args = (torch.zeros(4), torch.ones(4))
        ready, elapsed, measured = (torch.ones(4, dtype=torch.bool),
                                    torch.full((4,), 10.), torch.full((4,), .12))
        trim.update(*args, commands, targets, ready, elapsed, measured)
        torch.testing.assert_close(trim.integral, torch.zeros(4), rtol=0, atol=0)
        targets[:, 2] = 0.
        commands[:, 2] = torch.tensor([0., 0., .019, -.019])
        trim.update(*args, commands, targets, ready, elapsed, measured)
        torch.testing.assert_close(trim.integral, torch.full((4,), .00016), atol=1e-9, rtol=0)

    def test_drive_velocity_outward_saturation_freezes_and_reverse_error_unwinds(self):
        trim = self.make(capture_on_drive=False, velocity_source='kinematic',
                         velocity_filter_s=0., drive_velocity_ki=.4)
        saturated = torch.tensor([trim.limit, -trim.limit])
        trim.integral.copy_(saturated)
        trim.correction.copy_(saturated)
        commands = torch.zeros(2, 4)
        commands[:, 0] = torch.tensor([.08, -.08])
        targets = commands.clone()
        ready, elapsed = torch.ones(2, dtype=torch.bool), torch.full((2,), 10.)
        for _ in range(20):
            trim.update(torch.zeros(2), torch.full((2,), 10.), commands, targets,
                        ready, elapsed, torch.tensor([.18, -.18]))
            torch.testing.assert_close(trim.integral, saturated, rtol=0, atol=0)
        trim.update(torch.zeros(2), torch.full((2,), 10.), commands, targets,
                    ready, elapsed, torch.zeros(2))
        expected = saturated + torch.tensor([-.00032, .00032])
        torch.testing.assert_close(trim.integral, expected, atol=1e-9, rtol=0)
        torch.testing.assert_close(trim.correction, expected, atol=1e-9, rtol=0)

    def test_drive_velocity_configuration_is_validated(self):
        for gain in (-.1, float('nan'), float('inf'), True, False):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                self.make(velocity_source='kinematic', drive_velocity_ki=gain)
        with self.assertRaises(ValueError):
            self.make(velocity_source='distance', drive_velocity_ki=.4)

    def test_reset_one_row_preserves_other_row(self):
        trim = self.make()
        for _ in range(100):
            self.step(trim, .02, .02)
        saved = [v[1].clone() for v in (trim.correction, trim.integral, trim.velocity)]
        trim.reset(torch.tensor([0]))
        for value, expected in zip((trim.correction, trim.integral, trim.velocity), saved):
            self.assertEqual(float(value[0]), 0.)
            torch.testing.assert_close(value[1], expected)
        self.assertFalse(bool(trim.was_ready[0]))
        self.assertTrue(bool(trim.was_ready[1]))

    def test_missing_encoder_and_restart_do_not_make_velocity_impulse(self):
        trim = self.make()
        self.step(trim, 0., 0.)
        self.step(trim, float('nan'), float('nan'), available=False)
        self.assertTrue(bool(torch.isfinite(trim.correction).all()))
        self.step(trim, 100., 0.)
        torch.testing.assert_close(trim.velocity, torch.zeros(2))
        torch.testing.assert_close(trim.correction, torch.zeros(2))

    def test_output_change_is_bounded_and_startup_is_gated(self):
        trim = self.make()
        n = 2
        zeros = torch.zeros(n, 4)
        trim.update(torch.ones(n), torch.ones(n), zeros, zeros,
                    torch.ones(n, dtype=torch.bool), torch.zeros(n))
        torch.testing.assert_close(trim.correction, torch.zeros(n))
        for _ in range(300):
            old = trim.correction.clone()
            self.step(trim, 1., 1.)
            self.assertTrue(bool(((trim.correction-old).abs() <= trim.rate*trim.dt+1e-7).all()))

    def test_invalid_config_is_rejected(self):
        for kwargs in ({'limit':0}, {'ki':-1}, {'kd':float('nan')},
                       {'velocity_filter_s':-1}, {'capture_on_drive':1}):
            with self.assertRaises(ValueError):
                self.make(**kwargs)

    def test_mujoco_changes_actor_pitch_only_and_isolates_partial_reset(self):
        import test_mujoco_warp_control as hook_fixture
        # Real observer/reset methods, with CPU tensor sensor/physics fakes.
        env = hook_fixture.WarpControlHookTest().state()
        try:
            trim = env.parking_pitch_trim
            trim.correction[:] = torch.tensor([.01, -.02, .03])
            raw = env.sensor.sample.clone()
            execution_raw = env.rainforce.feedback_sensors.clone()
            obs = env.observe(False)
            torch.testing.assert_close(obs[:, -22], raw[:, 0]+trim.correction)
            torch.testing.assert_close(env.sensor.sample, raw, rtol=0, atol=0)
            torch.testing.assert_close(env.rainforce.feedback_sensors, execution_raw, rtol=0, atol=0)
            other = obs[1].clone()
            env.reset_ids(torch.tensor([0]))
            env.observe(False, ids=torch.tensor([0]))
            self.assertEqual(float(trim.correction[0]), 0.)
            self.assertAlmostEqual(float(trim.correction[1]), -.02)
            torch.testing.assert_close(env.obs[1], other, rtol=0, atol=0)
        finally:
            env.close()

    def test_parking_configuration_reaches_gym_adapter(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from omniloco.backends import make_environment
        config = dict(rainforce=dict(action_interface='position_velocity_v1'), parking_pitch_trim={})
        adapter = Mock()
        module = SimpleNamespace(IsaacGymBalance=adapter)
        with patch.dict('sys.modules', {'omniloco.backends.isaacgym.environment': module}):
            result = make_environment('isaacgym', config, 1, 17)
        adapter.assert_called_once_with(config, 1, 17, 'cuda:0', 16, robot=None)
        self.assertIs(result, adapter.return_value)

    def test_kinematic_velocity_common_motion_and_turn_cancel(self):
        sensors = torch.zeros(3, 13)
        sensors[:, 5:7] = .09
        sensors[:, 11:13] = torch.tensor([[2.,2.],[-2.,-2.],[-2.,2.]])
        torch.testing.assert_close(PlanarWheelOdometry.forward_speed(sensors),
                                   torch.tensor([2*WHEEL_RADIUS,-2*WHEEL_RADIUS,0.]))

    def test_position_noise_alone_does_not_create_kinematic_speed(self):
        sensors = torch.zeros(2,13)
        sensors[:,5:7] = torch.tensor([[.09,.09],[.091,.089]])
        sensors[:,0] = torch.tensor([.01,-.01])
        sensors[:,3:5] = torch.tensor([[.003,-.002],[-.004,.005]])
        torch.testing.assert_close(PlanarWheelOdometry.forward_speed(sensors),torch.zeros(2))

    def test_kinematic_source_rejects_missing_measurement_and_recovers_from_invalid(self):
        trim = self.make(velocity_source='kinematic',velocity_filter_s=.03)
        with self.assertRaisesRegex(ValueError,'requires measured velocity'):
            self.step(trim,0.,0.)
        zeros=torch.zeros(2)
        commands=torch.zeros(2,4)
        ready=torch.ones(2,dtype=torch.bool)
        elapsed=torch.full((2,),10.)
        trim.update(zeros,zeros,commands,commands,ready,elapsed,torch.full((2,),float('nan')))
        torch.testing.assert_close(trim.velocity,zeros)
        trim.update(torch.full((2,),100.),zeros,commands,commands,ready,elapsed,zeros)
        torch.testing.assert_close(trim.velocity,zeros)
        torch.testing.assert_close(trim.correction,zeros)

    def test_zero_filter_tracks_samples_exactly_and_gates_unavailable_rows(self):
        trim = self.make(velocity_source='kinematic', velocity_filter_s=0)
        zeros = torch.zeros(2)
        commands = torch.zeros(2, 4)
        elapsed = torch.full((2,), 10.)
        for measured in (torch.tensor([.03, -.07]), torch.tensor([-.09, .02])):
            trim.update(zeros, zeros, commands, commands,
                        torch.ones(2, dtype=torch.bool), elapsed, measured)
            torch.testing.assert_close(trim.velocity, measured, rtol=0, atol=0)
        trim.update(zeros, zeros, commands, commands,
                    torch.tensor([False, True]), elapsed, torch.tensor([.1, -.04]))
        torch.testing.assert_close(trim.velocity, torch.tensor([0., -.04]), rtol=0, atol=0)
        trim.reset(torch.tensor([1]))
        torch.testing.assert_close(trim.velocity, zeros, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
