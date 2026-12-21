"""GPU task control/reset hooks with CPU tensor fakes; never steps a simulator."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import torch

from wheelleg.backends.mujoco.warp_environment import MujocoWarpWheelLeg
from wheelleg.config import standing_config
from wheelleg.core.control.encoder_hold import EncoderHold
from wheelleg.core.control.parking_pitch_trim import ParkingPitchTrim
from wheelleg.core.control.drive_velocity_reference import DriveVelocityReference
from wheelleg.core.control.rainforce import RainForceConfig
from wheelleg.core.observations.odometry import EncoderPositionSampler
from wheelleg.core.observations.sensors import SensorSampler, build_sensor_frame
from wheelleg.core.model.robot_spec import resolve_robot_spec


class FakePhysics:
    def __init__(self, n):
        self.steps, self.forwards = 0, 0
        self.qpos, self.qvel = torch.zeros(n, 17), torch.zeros(n, 16)
        self.xpos = torch.zeros(n, 1, 3)
        self.xpos[:, 0, 0] = torch.arange(n) * 10.
        self.xquat = torch.zeros(n, 1, 4)
        self.xquat[:, :, 0] = 1
        self.site_xpos = torch.zeros(n, 2, 3)
        self.overflow = torch.zeros(n, dtype=torch.int32)
        self.metadata = dict(backend='fake_for_control_tests')

    def step(self, torque):
        self.steps += 1
        self.xpos[:, 0, 0] += .001

    def forward(self):
        self.forwards += 1

    def reset(self, ids, qpos, qvel):
        self.xpos[ids] = 0
        self.overflow[ids] = 0

    def root_velocities(self):
        value = torch.zeros(len(self.qpos), 6)
        return value, value.clone()


class FakeExecution:
    def __init__(self, n, sensors):
        self.contract = SimpleNamespace(config=RainForceConfig(action_interface='position_velocity_v1'))
        self.can_groups = ()
        self.feedback_q, self.feedback_v = torch.zeros(n, 6), torch.zeros(n, 6)
        self.feedback_sensors = sensors.clone()
        self.feedback_tick, self.substep = torch.arange(n) * 100, torch.arange(n) * 100
        self.applied_iq = torch.zeros(n, 6)
        self.guard_mask = torch.zeros(n, dtype=torch.long)
        self.last = dict(guard_mask=self.guard_mask.clone())
        self.prepare_calls, self.feedback_updates, self.capture_calls = 0, 0, 0
        self.prepared_sensors = []

    def prepare(self, *args, **kwargs):
        self.prepare_calls += 1
        self.prepared_sensors.append(args[1].clone())

    def apply_substep(self, *args):
        self.substep += 1
        return torch.zeros_like(self.applied_iq)

    def capture_feedback(self, q=None, v=None, sensors=None):
        self.capture_calls += 1
        self.feedback_tick += 1
        if q is not None:
            self.feedback_updates += 1
            self.feedback_q.copy_(q)
            self.feedback_v.copy_(v)
            self.feedback_sensors.copy_(sensors)

    def reset(self, ids, q, v, sensors):
        self.feedback_tick[ids] = self.substep[ids] = 0
        self.feedback_q[ids], self.feedback_v[ids] = q[ids], v[ids]
        self.feedback_sensors[ids] = sensors[ids]


class WarpControlHookTest(unittest.TestCase):
    def state(self):
        s = MujocoWarpWheelLeg.__new__(MujocoWarpWheelLeg)
        s.num_envs, s.device, s.dt, s.physics_dt = 3, 'cpu', .01, .0001
        s.closed, s.base, s.initial_length = False, 0, .09
        s.config = standing_config(height=.09)
        s.config['balance_training'] = True
        s.c, s.robot = s.config['control'], resolve_robot_spec()
        s.substeps, s.substeps_per_exec, s.feedback_substeps = 100, 20, 10
        s.max_episode_length = 10000
        s.random_commands, s.train_low_speed, s.training = False, False, False
        s.initial_qpos, s.initial_qvel = torch.zeros(17), torch.zeros(16)
        s.physics = FakePhysics(3)
        sensors = torch.zeros(3, 13)
        sensors[:, 5:7] = .09
        s.sensor = SensorSampler(3, 'cpu', 1, [0.] * 13, [0.] * 13, 11,
            policy_period_s=.01, sample_period_s=.001)
        s.sensor.reset(torch.arange(3), sensors)
        s.wheel_sensor = EncoderPositionSampler(3, 'cpu', 1, 0., 0., 11)
        s.wheel_sensor.reset(torch.arange(3), torch.zeros(3, 2))
        s.execution = s.rainforce = FakeExecution(3, sensors)
        s._wheel_signs = torch.tensor(s.robot.wheel_forward_signs)
        s._sensor_leg_signs = torch.tensor(s.robot.sensor_leg_angle_signs)
        s.feedback_samples_per_policy = 10
        s._sensor_noise = torch.zeros(10, 3, 13)
        s._segment_heading = s._segment_position = None
        s._current_samples = torch.zeros(3, s.substeps, 6)
        s._wheel_samples = torch.zeros(3, s.substeps, 2)
        s._execution_graph, s._graph_enabled = None, False
        s._graph_can_groups = s.execution.can_groups
        s.hold = EncoderHold(3, 'cpu', .09, .8, 6., .08, .2, -.67)
        s.hold.available[:] = True
        s.hold.odometry.initialized[:] = True
        s.parking_pitch_trim = ParkingPitchTrim(3, 'cpu', .01, kp=.5, ki=.1, kd=.2,
            limit=.05236, rate=.035, velocity_source='kinematic')
        s.parking_pitch_trim.velocity[:] = torch.tensor([.04, -.04, .02])
        s.parking_pitch_trim.was_ready[:] = True
        s.drive_velocity_reference = DriveVelocityReference(3, 'cpu', kp=1.)
        s.commands = torch.tensor([[.08, 0, 0, .09], [-.08, 0, 0, .09], [.04, 0, 0, .09]])
        s.targets = s.commands.clone()
        s.actions = torch.ones(3, 6) * .2
        s.raw_actions = s.actions.clone()
        s.history = torch.arange(3 * 5 * 22, dtype=torch.float32).reshape(3, 5, 22) * .001
        s.obs = torch.cat((s.history.reshape(3, -1), build_sensor_frame(sensors, s.commands, s.actions)), -1)
        s.budget, s.returns = torch.zeros(3, 4), torch.ones(3)
        s.episode_length_buf = torch.full((3,), 700, dtype=torch.long)
        s.command_age_steps, s.stand_start_xy = torch.zeros(3, dtype=torch.long), torch.zeros(3, 2)
        s.last_regen_j, s.last_speed_peak, s.last_torque_peak = [torch.zeros(3, 6) for _ in range(3)]
        s.loop_site_a, s.loop_site_b = torch.tensor([0]), torch.tensor([1])
        s._randomize_models = Mock()
        s.truth = Mock(return_value=sensors.clone())
        s.joints = Mock(return_value=(torch.zeros(3, 6), torch.zeros(3, 6)))
        s.physical = Mock(return_value=(torch.zeros(3, 2), torch.zeros(3, 6)))
        return s

    def test_partial_reset_preserves_survivor_history_filter_hold_and_clocks(self):
        s = self.state()
        s.observe(False)
        fields = dict(obs=s.obs.clone(), history=s.history.clone(), sensor=s.sensor.sample.clone(),
            sensor_queue=s.sensor.queue.clone(), velocity=s.parking_pitch_trim.velocity.clone(),
            integral=s.parking_pitch_trim.integral.clone(), correction=s.parking_pitch_trim.correction.clone(),
            drive=s.drive_velocity_reference.correction.clone(), odometry=s.hold.odometry.distance.clone(),
            feedback_tick=s.execution.feedback_tick.clone(), substep=s.execution.substep.clone())
        ids, survivors = torch.tensor([1]), torch.tensor([0, 2])
        s.reset_ids(ids)
        s.observe(False, ids=ids)
        actual = dict(obs=s.obs, history=s.history, sensor=s.sensor.sample, sensor_queue=s.sensor.queue,
            velocity=s.parking_pitch_trim.velocity, integral=s.parking_pitch_trim.integral,
            correction=s.parking_pitch_trim.correction, drive=s.drive_velocity_reference.correction,
            odometry=s.hold.odometry.distance, feedback_tick=s.execution.feedback_tick, substep=s.execution.substep)
        for key in fields:
            self.assertTrue(torch.equal(actual[key][survivors], fields[key][survivors]), key)
        self.assertEqual(s.physics.steps, 0)
        self.assertEqual(int(s.execution.feedback_tick[1]), 0)
        self.assertFalse(bool(s.parking_pitch_trim.was_ready[1]))

    def test_actor_observe_never_reads_simulator_truth(self):
        s = self.state()
        s.truth = Mock(side_effect=AssertionError('truth must not enter Actor observe'))
        s.physical = Mock(side_effect=AssertionError('base velocity must not enter Actor observe'))
        result = s.observe(True)
        self.assertEqual(result.shape, (3, 132))
        s.truth.assert_not_called()
        s.physical.assert_not_called()

    def test_random_target_resampling_skips_terminal_rows(self):
        s = self.state()
        s.random_commands = True
        s.motion_start_steps = 500
        s.command_resample_steps = 500
        s.episode_length_buf[:] = 1000
        s.command_age_steps[:] = 499
        s.pending_targets = s.targets.clone()
        s._sample_targets = Mock(return_value=torch.tensor([[.11, 0, 0, .09]]))
        before = s.targets.clone()
        s._advance_targets(torch.tensor([True, False, True]))
        self.assertEqual(s._sample_targets.call_count, 1)
        self.assertEqual(s._sample_targets.call_args[0][0].tolist(), [1])
        self.assertEqual(s.command_age_steps.tolist(), [499, 0, 499])
        self.assertTrue(torch.equal(s.targets[[0, 2]], before[[0, 2]]))

    def test_step_clocks_and_terminal_diagnostics_precede_partial_reset(self):
        s = self.state()
        s.physics.overflow[1] = 2
        older = s.history[:, 1:].clone()
        raw = torch.ones(3, 6) * .3
        obs, privileged, reward, done, info = s.step(raw)
        self.assertEqual((s.physics.steps, s.execution.prepare_calls,
            s.execution.feedback_updates, s.execution.capture_calls), (100, 5, 10, 100))
        self.assertEqual(done.tolist(), [False, True, False])
        self.assertEqual(info['termination_reasons']['gpu_overflow'].tolist(), [False, True, False])
        self.assertEqual(info['gpu_physics']['overflow'].tolist(), [0, 2, 0])
        self.assertEqual(s.physics.overflow.tolist(), [0, 0, 0])
        self.assertGreater(float(info['balance']['position'][1, 0]), 10.)
        self.assertEqual(float(s.physics.xpos[1, 0, 0]), 0.)
        self.assertTrue(torch.equal(info['policy_action_raw'], raw))
        self.assertTrue(torch.equal(s.actions[1], torch.zeros(6)))
        self.assertTrue(torch.equal(info['balance']['root_quaternion'][1], torch.tensor([1., 0., 0., 0.])))
        self.assertTrue(torch.equal(s.history[[0, 2], :-1], older[[0, 2]]))
        self.assertTrue(torch.equal(info['terminal_observation'][[0, 2]], obs[[0, 2]]))
        self.assertFalse(torch.equal(info['terminal_observation'][1], obs[1]))
        self.assertEqual(info['simulation_invalid'].tolist(), [False, True, False])
        self.assertEqual(info['mechanical_failures'].tolist(), [False, False, False])


if __name__ == '__main__':
    unittest.main()
