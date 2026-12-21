"""Physical/execution parameter tests without GPU or CPU simulation stepping."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from wheelleg.backends.mujoco.model_randomization import HostModelRandomizer, validate_model_randomization
from wheelleg.config import standing_config
from wheelleg.core.control.execution import RainForceExecution
from wheelleg.core.control.execution_randomization import ExecutionRandomizer
from wheelleg.core.control.leg_control import hip_targets
from wheelleg.core.observations.sensors import encoder_leg_state


def model_fixture():
    model = SimpleNamespace(body_ipos=np.zeros((4, 3)), body_mass=np.array([0., 1., .1, .1]),
        body_inertia=np.array([[0., 0., 0.], [2., 3., 4.], [.1, .1, .1], [.1, .1, .1]]),
        dof_frictionloss=np.full(6, .002), geom_contype=np.ones(3), geom_conaffinity=np.ones(3),
        geom_bodyid=np.array([0, 2, 3]), geom_friction=np.tile([1., .005, .0001], (3, 1)),
        pair_geom1=np.array([], dtype=int), pair_geom2=np.array([], dtype=int))
    model.body = lambda name: SimpleNamespace(id={'left': 2, 'right': 3}[name])
    return model


class ModelRandomizationTest(unittest.TestCase):
    robot = SimpleNamespace(wheel_bodies=('left', 'right'))

    def randomizer(self, model, config, seed=42):
        return HostModelRandomizer(model, self.robot, np.arange(6), 1, config, seed)

    def test_independent_inertia_and_mass_scale_reset_without_accumulation(self):
        model = model_fixture()
        config = dict(domain_randomization=dict(base_mass_scale_range=[.92, .92],
            base_inertia_scale_range=[1.1, 1.1], base_com_x_range_m=[.004, .004], randomize_env0=True),
            friction_randomization=dict(wheel_ground_friction=[.6, .6], wheel_frictionloss_nm=[.003, .003]))
        randomizer = self.randomizer(model, config)
        worlds = [deepcopy(model) for _ in range(3)]
        for _ in range(2):
            self.assertTrue(randomizer.randomize(worlds, [1]))
            self.assertEqual(worlds[1].body_mass[1], .92)
            np.testing.assert_allclose(worlds[1].body_inertia[1], np.array([2., 3., 4.]) * .92 * 1.1)
            self.assertEqual(worlds[1].body_ipos[1, 0], .004)
            np.testing.assert_equal(worlds[0].body_mass, model.body_mass)
        features = randomizer.privileged_features(worlds)
        self.assertEqual(features.shape, (3, 8))
        np.testing.assert_allclose(features[1], [.92, .004, 0, 0, 1.1, .6, .003, .003])
        np.testing.assert_equal(worlds[1].geom_friction[:, 1:], model.geom_friction[:, 1:])

    def test_seed_partial_resets_and_nominal_env0(self):
        config = dict(domain_randomization=dict(base_mass_scale_range=[.9, 1.1],
            base_inertia_scale_range=[.9, 1.1], base_com_z_range_m=[-.004, .004]))
        base = model_fixture()
        a, b = self.randomizer(base, config), self.randomizer(base, config)
        left, right = ([deepcopy(base) for _ in range(3)] for _ in range(2))
        a.randomize(left, [0, 1, 2]); b.randomize(right, [0, 1, 2])
        np.testing.assert_equal(a.privileged_features(left), b.privileged_features(right))
        np.testing.assert_equal(left[0].body_mass, base.body_mass)
        previous = a.privileged_features(left).copy()
        a.randomize(left, [1])
        np.testing.assert_equal(a.privileged_features(left)[[0, 2]], previous[[0, 2]])

    def test_rejects_engine_mismatch_invalid_ranges_and_shared_models(self):
        invalid = [dict(domain_randomization={'restitution_range': [.6, 1.]}),
            dict(domain_randomization={'base_inertia_scale_range': [0., 1.]}),
            dict(domain_randomization={'base_mass_scale_range': [True, 1.]}),
            dict(friction_randomization={'wheel_ground_friction': [-.1, .2]})]
        for config in invalid:
            with self.assertRaises((ValueError, NotImplementedError)):
                validate_model_randomization(config)
        base = model_fixture()
        randomizer = self.randomizer(base, dict(domain_randomization={'base_inertia_scale_range': [.9, 1.1]}))
        with self.assertRaises(ValueError):
            randomizer.randomize([base, base], [1])

    def test_explicit_contact_pair_override_is_rejected(self):
        model = model_fixture()
        model.pair_geom1, model.pair_geom2 = np.array([0]), np.array([99])
        with self.assertRaisesRegex(ValueError, 'Explicit contact pairs'):
            self.randomizer(model, dict(friction_randomization={'wheel_ground_friction': [.6, 1.4]}))


class ExecutionRandomizationTest(unittest.TestCase):
    def execution(self):
        config = standing_config()
        raw = dict(config['rainforce'], action_interface='position_velocity_v1', wheel_guard_rad_s=None)
        return RainForceExecution(3, .0001, raw, can_groups=()), config

    def test_samples_seed_partial_reset_and_constant_addresses(self):
        config = dict(kp_scale_range=[.95, 1.05], kd_scale_range=[.95, 1.05],
            motor_torque_scale_range=[.95, 1.05], hip_zero_offset_range_rad=[-.01, .01])
        a, b = ExecutionRandomizer(3, 'cpu'), ExecutionRandomizer(3, 'cpu')
        a.configure(config, 41); b.configure(config, 41)
        ptrs = [x.data_ptr() for x in (a.kp_scale, a.kd_scale, a.motor_torque_scale, a.hip_zero_offset)]
        a.sample([0, 1, 2]); b.sample([0, 1, 2])
        torch.testing.assert_close(a.privileged_features(), b.privileged_features(), atol=0, rtol=0)
        torch.testing.assert_close(a.privileged_features()[0], torch.tensor([1.] * 18 + [0.] * 4))
        old = a.privileged_features().clone()
        a.sample([1])
        self.assertTrue(torch.equal(a.privileged_features()[[0, 2]], old[[0, 2]]))
        self.assertEqual(ptrs, [x.data_ptr() for x in (a.kp_scale, a.kd_scale, a.motor_torque_scale, a.hip_zero_offset)])

    def test_actual_gain_scaling_changes_pd_and_wheel_speed_feedback(self):
        execution, config = self.execution()
        execution.configure_randomization(dict(kp_scale_range=[1.05, 1.05], kd_scale_range=[.95, .95],
            randomize_env0=True), 42)
        execution.randomize_execution([0, 1, 2])
        execution.warmup[:] = 6; execution.first_commit[:] = False
        execution.contract.elapsed[:] = 6.
        commands = torch.tensor([[0., 0., 0., .09]]).expand(3, -1)
        target = hip_targets(commands[:, 3], robot=execution.robot)
        q = torch.cat((target + .01, torch.zeros(3, 2)), -1)
        velocity = torch.ones(3, 6) * .1
        sensors = torch.zeros(3, 13)
        control = dict(config['control'], leg_feedforward_force=0., leg_differential_kd=0.)
        execution.prepare(torch.zeros(3, 6), sensors, q, velocity, control,
            torch.zeros(3, 4, dtype=torch.bool), commands)
        torch.testing.assert_close(execution.last['hip_pd_nm'],
            control['leg_kp'] * 1.05 * (target - q[:, :4]) - control['leg_kd'] * .95 * velocity[:, :4])
        expected_wheel = -execution.contract.config.wheel_velocity_kd_nm_s_rad * .95 * velocity[:, 4:] * torch.tensor(execution.robot.wheel_forward_signs)
        torch.testing.assert_close(execution.last['actor_forward_nm'], expected_wheel)

    def test_motor_strength_changes_physical_kt_without_changing_current_limit(self):
        execution, _ = self.execution()
        execution.configure_randomization(dict(motor_torque_scale_range=[1.05, 1.05], randomize_env0=True), 42)
        execution.randomize_execution([0, 1, 2])
        execution.wire_iq[:] = 10.
        torque = execution.apply_substep(torch.zeros(3, 4, dtype=torch.bool))
        self.assertTrue(bool((execution.applied_iq[:, :4].abs() <= 2.3).all()))
        torch.testing.assert_close(torque[:, :4], execution.applied_iq[:, :4] * execution.contract.config.hip_kt_nm_a * 1.05)

    def test_zero_error_shared_by_pd_feedback_and_kinematic_sensor_graph_paths(self):
        normal, _ = self.execution()
        graph, _ = self.execution()
        for execution in (normal, graph):
            execution.configure_randomization(dict(hip_zero_offset_range_rad=[.01, .01], randomize_env0=True), 42)
            execution.randomize_execution([0, 1, 2])
        graph.enable_graph_safe()
        q = torch.cat((hip_targets(torch.full((3,), .09), robot=normal.robot), torch.zeros(3, 2)), -1)
        velocity, sensors = torch.ones(3, 6) * .1, torch.zeros(3, 13)
        for execution in (normal, graph):
            execution.reset(torch.arange(3), q, velocity, sensors)
            execution.feedback_tick[:] = 9
            execution.capture_feedback(q, velocity, sensors)
        expected = q.clone(); expected[:, :4] += .01
        torch.testing.assert_close(normal.feedback_q, expected)
        torch.testing.assert_close(normal.feedback_q, graph.feedback_q, atol=0, rtol=0)
        torch.testing.assert_close(normal.feedback_sensors, graph.feedback_sensors, atol=0, rtol=0)
        legs = encoder_leg_state(expected[:, :4], velocity[:, :4], robot=normal.robot)
        torch.testing.assert_close(normal.feedback_sensors[:, 3:11], torch.cat((legs[:, :, 0], legs[:, :, 1], legs[:, :, 2], legs[:, :, 3]), -1))

    def test_unsupported_or_invalid_execution_parameters_rejected(self):
        randomizer = ExecutionRandomizer(3, 'cpu')
        for config in ({'restitution': [.6, 1.]}, {'kp_scale_range': [0., 1.]},
                       {'hip_zero_offset_range_rad': [float('nan'), 1.]}):
            with self.assertRaises((ValueError, NotImplementedError)):
                randomizer.configure(config, 1)


if __name__ == '__main__':
    unittest.main()
