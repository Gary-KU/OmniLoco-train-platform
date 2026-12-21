"""Physical sensor latency and multirate control hooks; CPU tensors, no physics."""
import ast
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from wheelleg.core.observations.sensors import SensorSampler
import test_mujoco_warp_control as fixtures


class FeedbackSensorSamplerTest(unittest.TestCase):
    def sampler(self, delay=1):
        return SensorSampler(2, 'cpu', delay, [0.] * 13, [0.] * 13, 307,
            policy_period_s=.01, sample_period_s=.001)

    def test_policy_delay_one_remains_ten_milliseconds_at_feedback_rate(self):
        s = self.sampler()
        self.assertEqual(s.delay_samples, 10)
        s.reset(torch.arange(2), torch.zeros(2, 13))
        for millisecond in range(1, 26):
            s.advance(torch.full((2, 13), float(millisecond)), torch.zeros(2, 13))
            torch.testing.assert_close(s.sample, torch.full((2, 13), float(max(0, millisecond-10))))

    def test_supplied_noise_is_used_once_and_consumes_no_rng_in_capture(self):
        s = SensorSampler(2, 'cpu', 0, [.1] * 13, [0.] * 13, 307,
            policy_period_s=.01, sample_period_s=.001)
        s.reset(torch.arange(2), torch.zeros(2, 13))
        s.bias[:] = .025
        noise = torch.arange(26, dtype=torch.float32).reshape(2, 13)
        before = s.generator.get_state().clone()
        s.advance(torch.ones(2, 13), noise)
        torch.testing.assert_close(s.sample, 1.025 + noise * .1)
        self.assertTrue(torch.equal(before, s.generator.get_state()))

    def test_partial_reset_keeps_other_rows_queue_bias_and_sample(self):
        s = self.sampler()
        s.reset(torch.arange(2), torch.zeros(2, 13))
        for value in range(15):
            s.advance(torch.full((2, 13), float(value)), torch.zeros(2, 13))
        before = [x[1].clone() for x in (s.queue, s.bias, s.sample)]
        s.reset(torch.tensor([0]), torch.full((2, 13), 100.))
        for current, expected in zip((s.queue, s.bias, s.sample), before):
            self.assertTrue(torch.equal(current[1], expected))
        self.assertTrue(torch.equal(s.sample[0], torch.full((13,), 100.)))

    def test_periods_and_explicit_noise_reject_ambiguous_shapes(self):
        for options in (dict(policy_period_s=.01), dict(policy_period_s=.01, sample_period_s=.003),
                        dict(policy_period_s=.001, sample_period_s=.01),
                        dict(policy_period_s=0., sample_period_s=.001)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SensorSampler(2, 'cpu', 1, [0.] * 13, [0.] * 13, 307, **options)
        s = self.sampler()
        with self.assertRaises(ValueError):
            s.advance(torch.zeros(2, 13), torch.zeros(1, 13))
        with self.assertRaises(ValueError):
            s.sample_noise(0)


class UnifiedFeedbackHookTest(unittest.TestCase):
    def state(self, delay=1):
        s = fixtures.WarpControlHookTest().state()
        s.sensor = SensorSampler(3, 'cpu', delay, [0.] * 13, [0.] * 13, 307,
            policy_period_s=.01, sample_period_s=.001)
        s.parking_pitch_trim = s.drive_velocity_reference = None
        initial = torch.zeros(3, 13)
        initial[:, 0], initial[:, 1], initial[:, 5:7] = .1, .2, .09
        s.sensor.reset(torch.arange(3), initial)
        s.sensor.bias[:, 0] = torch.pi / 120
        s.sensor.bias[:, 1] = .015
        s.sensor.sample.copy_(initial + s.sensor.bias)
        s.sensor.queue.copy_(s.sensor.sample[:, None])
        def measured_truth():
            result = initial.clone()
            result[:, 0] += s.physics.steps * s.physics_dt
            result[:, 1] += s.physics.steps * s.physics_dt
            return result
        s.truth = Mock(side_effect=measured_truth)
        return s

    def test_all_five_control_reads_keep_bias_and_update_between_actor_frames(self):
        s = self.state(delay=0)
        s.step(torch.zeros(3, 6))
        self.assertEqual((s.execution.prepare_calls, s.execution.feedback_updates), (5, 10))
        # An IMU artificially held at 100Hz would fail the nonconstant ramp.
        for tick, measured in zip((0, 20, 40, 60, 80), s.execution.prepared_sensors):
            torch.testing.assert_close(measured[:, 0], torch.full((3,), .1 + tick*.0001 + torch.pi/120))
            torch.testing.assert_close(measured[:, 1], torch.full((3,), .215 + tick*.0001))
        torch.testing.assert_close(s.obs[:, -22], s.sensor.sample[:, 0])
        torch.testing.assert_close(s.history[:, -1, 0], s.sensor.sample[:, 0])

    def test_delayed_actor_hold_and_control_share_the_same_ten_ms_path(self):
        s = self.state(delay=1)
        s.hold.update = Mock(wraps=s.hold.update)
        s.step(torch.zeros(3, 6))
        s.step(torch.zeros(3, 6))
        for elapsed, measured in zip((0., .002, .004, .006, .008), s.execution.prepared_sensors[5:]):
            torch.testing.assert_close(measured[:, 0], torch.full((3,), .1 + elapsed + torch.pi/120))
        # At20ms, the10ms old measurement is published once to all readers.
        torch.testing.assert_close(s.sensor.sample[:, 0], torch.full((3,), .11 + torch.pi/120))
        torch.testing.assert_close(s.obs[:, -22], s.sensor.sample[:, 0])
        self.assertIs(s.hold.update.call_args[0][0], s.sensor.sample)
        self.assertIs(s.hold.update.call_args[0][1], s.wheel_sensor.sample)

    def test_integrate_uses_precomputed_noise_without_random_draws(self):
        s = self.state(delay=0)
        s.sensor._normal = Mock(side_effect=AssertionError('RNG must stay outside captured integration'))
        s._integrate()
        s.sensor._normal.assert_not_called()
        self.assertEqual((s.physics.steps, s.execution.prepare_calls, s.execution.feedback_updates), (100, 5, 10))

    def test_observation_refresh_does_not_resample_or_advance_sensor_latency(self):
        s = self.state(delay=0)
        s._integrate()
        queue, sample, rng = s.sensor.queue.clone(), s.sensor.sample.clone(), s.sensor.generator.get_state().clone()
        s.observe()
        self.assertTrue(torch.equal(queue, s.sensor.queue))
        self.assertTrue(torch.equal(sample, s.sensor.sample))
        self.assertTrue(torch.equal(rng, s.sensor.generator.get_state()))

    def test_partial_timeout_bootstraps_full_terminal_batch_before_reset(self):
        from rsl_rl.algorithms import PPO
        s = self.state(delay=0)
        s.max_episode_length = 1000
        s.episode_length_buf[:] = torch.tensor([700, 999, 700])
        obs, _, reward, done, info = s.step(torch.full((3, 6), .3))
        self.assertEqual(done.tolist(), [False, True, False])
        self.assertEqual(info['time_outs'].tolist(), [False, True, False])
        self.assertNotIn('terminal_env_ids', info)
        self.assertEqual(info['terminal_observation'].shape, (3, 132))
        self.assertEqual(info['done_env_ids'].tolist(), [1])
        self.assertAlmostEqual(float(info['terminal_observation'][1, -1]), .3, places=6)
        self.assertEqual(float(obs[1, -1]), 0.)
        ppo = PPO.__new__(PPO)
        ppo.device, ppo.gamma = 'cpu', .99
        ppo.transition = SimpleNamespace(values=torch.zeros(3, 1), clear=Mock())
        ppo.actor_critic = SimpleNamespace(evaluate=lambda observation: observation[:, -1:], reset=Mock())
        recorded = []
        ppo.storage = SimpleNamespace(add_transitions=lambda transition: recorded.append(transition.rewards.clone()))
        ppo.process_env_step(reward, done, info, obs)
        expected = reward.clone()
        expected[1] += .99 * .3
        torch.testing.assert_close(recorded[0], expected)


class IsaacFeedbackHookTest(unittest.TestCase):
    def test_actual_isaac_control_hooks_share_1khz_measured_imu_without_importing_isaac(self):
        # Execute the actual adapter methods with tensor fakes. Importing the
        # Isaac package would require its binary runtime; no simulator is used.
        path = Path(__file__).resolve().parents[1] / 'src/wheelleg/backends/isaacgym/environment.py'
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'IsaacGymBalance')
        methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                   and node.name in ('_prepare_control', '_simulate_control')]
        namespace = dict(torch=torch, gymapi=SimpleNamespace(ENV_SPACE=0),
            gymtorch=SimpleNamespace(unwrap_tensor=lambda value: value))
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
        n = 1
        initial = torch.zeros(n, 13)
        initial[:, 0], initial[:, 1], initial[:, 5:7] = .1, .2, .09
        sampler = SensorSampler(n, 'cpu', 0, [0.] * 13, [0.] * 13, 307,
            policy_period_s=.01, sample_period_s=.001)
        sampler.reset(torch.arange(n), initial)
        sampler.bias[:, 0] = torch.pi / 120
        sampler.sample.copy_(initial + sampler.bias)
        execution = fixtures.FakeExecution(n, initial)
        execution.physics_dt = .0005
        execution.feedback_due = lambda: (execution.feedback_tick + 1) % 2 == 0
        clock = SimpleNamespace(ticks=0)
        def simulate(unused):
            clock.ticks += 1
        def truth():
            value = initial.clone()
            value[:, 0] += clock.ticks * .0005
            return value
        noop = lambda *args: None
        state = SimpleNamespace(num_envs=n, actions=torch.zeros(n, 6),
            torques=torch.zeros(n, 6), common_config=dict(control={}),
            sensor_sampler=sampler, execution=execution,
            hold=SimpleNamespace(heading_error_rad=noop, position_error_m=noop),
            hip_overload_steps=torch.zeros(n, 4), hip_peak_steps=100,
            command_targets=torch.zeros(n, 4), commands=torch.zeros(n, 4),
            last_step_loop_error=torch.zeros(n), effective_torque_limits=torch.ones(n, 6),
            decimation=20, dof_state=torch.zeros(n, 6, 2), action_indices=torch.arange(6),
            gym=SimpleNamespace(apply_rigid_body_force_tensors=noop, set_dof_actuation_force_tensor=noop,
                simulate=simulate, fetch_results=noop), sim=None, rb_states=None,
            closure=SimpleNamespace(compute=lambda states: (torch.zeros(n, 3), torch.zeros(n, 3)),
                errors=lambda states: torch.zeros(n)),
            _refresh=noop, _kinematics=noop, _sensor_truth=truth,
            _limit_actuator_torques=lambda active: (active, torch.zeros(n, 4)))
        state._prepare_control = MethodType(namespace['_prepare_control'], state)
        state._prepare_control()
        namespace['_simulate_control'](state, None, None)
        self.assertEqual((execution.prepare_calls, execution.feedback_updates), (5, 10))
        for tick, measurement in zip((0, 4, 8, 12, 16), execution.prepared_sensors):
            torch.testing.assert_close(measurement[:, 0], torch.full((n,), .1 + tick*.0005 + torch.pi/120))
        torch.testing.assert_close(sampler.sample[:, 0], torch.full((n,), .11 + torch.pi/120))


if __name__ == '__main__':
    unittest.main()
