"""Tests for declarative RobotSpec and pluggable ExecutionChain registry."""

from dataclasses import replace
import math
import unittest

import torch

from omniloco.core.control.base_execution import (
    DirectPDExecution,
    ExecutionChain,
    list_executions,
    make_execution,
    register_execution,
)
from omniloco.core.control.execution import RainForceExecution
from omniloco.core.control.leg_control import (
    hip_support_torques,
    hip_targets,
)
from omniloco.core.model.geometry import (
    DEFAULT_ROBOT,
    DEFAULT_SUPPORT_FORCE,
    HIP_SPAN,
    LOWER,
    UPPER,
    WHEEL_RADIUS,
)
from omniloco.core.model.kinematics import fivebar, inverse_symmetric
from omniloco.core.model.robot_spec import default_robot_spec
from omniloco.core.observations.sensors import encoder_leg_state
from omniloco.config import standing_config


def make_synthetic_robot():
    """Larger five-bar wheel-legged robot with flipped wheel signs and custom limits."""
    return replace(
        default_robot_spec(),
        name="synthetic_large_wheelleg",
        root_body="chassis",
        wheel_bodies=("left_wheel", "right_wheel"),
        active_joints=(
            "lf_hip",
            "lh_hip",
            "rf_hip",
            "rh_hip",
            "left_wheel_joint",
            "right_wheel_joint",
        ),
        wheel_forward_signs=(1.0, -1.0),
        upper_m=0.10,
        lower_m=0.20,
        hip_span_m=0.08,
        hip_down_m=0.0,
        wheel_radius_m=0.06,
        leg_length_range_m=(0.14, 0.26),
        total_mass_kg=4.2,
        default_support_force_n=18.0,
        hip_peak_nm=2.0,
        hip_continuous_nm=1.0,
        hip_peak_duration_s=3.0,
        wheel_peak_nm=0.5,
    )


class RobotSpecAndExecutionTest(unittest.TestCase):
    def test_default_robot_matches_geometry_constants(self):
        spec = default_robot_spec()
        self.assertIs(spec, DEFAULT_ROBOT)
        self.assertAlmostEqual(spec.upper_m, UPPER)
        self.assertAlmostEqual(spec.lower_m, LOWER)
        self.assertAlmostEqual(spec.hip_span_m, HIP_SPAN)
        self.assertAlmostEqual(spec.wheel_radius_m, WHEEL_RADIUS)
        self.assertAlmostEqual(spec.default_support_force_n, DEFAULT_SUPPORT_FORCE)
        self.assertEqual(len(spec.active_joints), 6)

    def test_custom_robot_kinematics_and_sensor_fk_round_trip(self):
        custom = make_synthetic_robot()
        target_length = torch.tensor([0.16, 0.22])
        p1, p4 = inverse_symmetric(target_length, robot=custom)
        recovered_len, theta, valid = fivebar(
            p1, p4, torch.zeros_like(target_length), robot=custom
        )
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(recovered_len, target_length, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(theta, torch.zeros_like(theta), atol=1e-5, rtol=1e-5)

        q_hips = hip_targets(target_length, robot=custom)
        state = encoder_leg_state(q_hips, torch.zeros_like(q_hips), robot=custom)
        # state[:, :, 1] is left/right leg length
        torch.testing.assert_close(
            state[:, :, 1], target_length[:, None].expand(-1, 2), atol=1e-5, rtol=1e-5
        )
        support = hip_support_torques(q_hips, custom.default_support_force_n, robot=custom)
        self.assertEqual(support.shape, (2, 4))
        self.assertTrue(bool(torch.isfinite(support).all()))
        self.assertGreater(float(support.abs().max()), 0.0)

    def test_execution_registry_builtins_and_custom_plugin(self):
        names = list_executions()
        self.assertIn("rainforce", names)
        self.assertIn("direct_pd", names)

        rf_cfg = standing_config(controller="rainforce")
        rf_exec = make_execution(rf_cfg, count=2, physics_dt=0.0005, device="cpu")
        self.assertIsInstance(rf_exec, RainForceExecution)

        pd_cfg = standing_config(controller="direct_pd")
        pd_exec = make_execution(pd_cfg, count=2, physics_dt=0.0005, device="cpu")
        self.assertIsInstance(pd_exec, DirectPDExecution)

        class DummyExecution(ExecutionChain):
            def __init__(self, count, physics_dt, config, device="cpu", motor_model=None, robot=None):
                self.robot = robot
                self.feedback_q = torch.zeros(count, 6, device=device)
                self.feedback_v = torch.zeros(count, 6, device=device)
                self.feedback_sensors = torch.zeros(count, 13, device=device)
                self.applied_iq = torch.zeros(count, 6, device=device)
                self._guard = torch.zeros(count, dtype=torch.long, device=device)
                self.last = {"scale": torch.full((count,), float(config.get("scale", 1.0)))}

            @property
            def guard_mask(self):
                return self._guard

            def reset(self, ids, q, velocity=None, sensors=None):
                self.feedback_q[ids] = q[ids]

            def feedback_due(self):
                return torch.ones(len(self.feedback_q), dtype=torch.bool)

            def capture_feedback(self, q=None, velocity=None, sensors=None):
                pass

            def prepare(self, *args, **kwargs):
                pass

            def apply_substep(self, exhausted=None):
                return torch.zeros_like(self.applied_iq)

        register_execution("dummy_test_controller", DummyExecution)
        custom_cfg = {"execution": {"type": "dummy_test_controller", "scale": 3.5}}
        custom_exec = make_execution(custom_cfg, count=2, physics_dt=0.0005)
        self.assertIsInstance(custom_exec, DummyExecution)
        self.assertAlmostEqual(float(custom_exec.last["scale"][0]), 3.5)

    def test_direct_pd_respects_custom_robot_limits_and_wheel_signs(self):
        custom = make_synthetic_robot()
        cfg = standing_config(height=0.18, robot=custom, controller="direct_pd")
        chain = make_execution(cfg, count=2, physics_dt=0.0005, device="cpu", robot=custom)
        q = torch.zeros(2, 6)
        q[:, :4] = hip_targets(torch.full((2,), 0.18), robot=custom)
        v = torch.zeros(2, 6)
        sensors = torch.zeros(2, 13)
        chain.reset(torch.tensor([0, 1]), q, v, sensors)

        # Request positive forward wheel velocity on both wheels (+10 rad/s).
        actions = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]]).repeat(2, 1)
        cmd = torch.tensor([[0.0, 0.0, 0.0, 0.18]]).repeat(2, 1)
        exhausted = torch.tensor([[False, False, False, False], [True, True, True, True]])
        chain.prepare(actions, sensors, q, v, cfg["control"], exhausted, cmd)
        torque = chain.apply_substep(exhausted)

        # Custom wheel_forward_signs=(+1, -1): positive forward wheel speed produces
        # positive torque on left wheel and negative torque on right wheel.
        self.assertGreater(float(torque[0, 4]), 0.0)
        self.assertLess(float(torque[0, 5]), 0.0)
        # Respects custom peak/continuous torque limits.
        self.assertLessEqual(float(torque[0, :4].abs().max()), custom.hip_peak_nm + 1e-6)
        self.assertLessEqual(float(torque[1, :4].abs().max()), custom.hip_continuous_nm + 1e-6)
        self.assertLessEqual(float(torque[:, 4:].abs().max()), custom.wheel_peak_nm + 1e-6)

    def test_mujoco_gpu_rejects_direct_pd_before_constructing_physics(self):
        from unittest.mock import patch
        from omniloco.backends import make_environment

        cfg = standing_config(height=0.09, controller="direct_pd")
        with patch("omniloco.backends.mujoco.warp_physics.WarpPhysics") as physics:
            for backend in ("mujoco", "mujoco_warp"):
                with self.subTest(backend=backend):
                    with self.assertRaisesRegex(NotImplementedError, "Rainforce execution chain"):
                        make_environment(backend, cfg, 2, 42, "cuda:0", 4)
            physics.assert_not_called()

    def test_mujoco_friction_randomization_resamples_only_reset_environment(self):
        # Host MJModel metadata only: no MjData, contact solve or physics step.
        # This covers parameter sampling/upload requests, not contact friction.
        from copy import copy
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import mujoco
        import numpy as np
        from omniloco.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        ranges = {
            "wheel_frictionloss_nm": [0.001, 0.006],
            "wheel_ground_friction": [0.4, 0.8],
        }
        xml = """<mujoco><worldbody>
          <geom name="floor" type="plane" size="1 1 .1"/>
          <body name="base" pos="0 0 .1"><freejoint/>
            <geom type="box" size=".03 .03 .03" mass="1"/>
            <body name="left_wheel" pos="0 .1 -.05">
              <joint name="left_joint" type="hinge" axis="0 1 0"/>
              <geom type="cylinder" size=".03 .01" mass=".1"/>
            </body>
            <body name="right_wheel" pos="0 -.1 -.05">
              <joint name="right_joint" type="hinge" axis="0 1 0"/>
              <geom type="cylinder" size=".03 .01" mass=".1"/>
            </body>
          </body></worldbody></mujoco>"""

        def host_fixture():
            env = MujocoWarpWheelLeg.__new__(MujocoWarpWheelLeg)
            env.seed, env.device, env.num_envs = 17, "cpu", 2
            env.config = {"friction_randomization": ranges}
            env.model = mujoco.MjModel.from_xml_string(xml)
            env.models = [env.model, copy(env.model)]
            env.base = env.model.body("base").id
            env.robot = SimpleNamespace(wheel_bodies=("left_wheel", "right_wheel"))
            env.vi = np.array([0, 0, 0, 0, env.model.joint("left_joint").dofadr[0],
                env.model.joint("right_joint").dofadr[0]])
            env.physics = SimpleNamespace(sync_models=Mock())
            env._configure_model_randomization()
            env._randomize_models(torch.tensor([0, 1]))
            return env

        forbidden = AssertionError("Host metadata test must not simulate")
        with patch.object(mujoco, "mj_step", side_effect=forbidden), \
                patch.object(mujoco, "mj_forward", side_effect=forbidden), \
                patch("omniloco.backends.mujoco.warp_physics.WarpPhysics") as physics:
            env, replay = host_fixture(), host_fixture()
            before = env.sampled_friction()
            self.assertEqual(before, replay.sampled_friction())
            self.assertIsNot(env.models[0], env.models[1])
            self.assertNotEqual(*before["wheel_frictionloss_nm"])
            self.assertNotEqual(*before["wheel_ground_friction"])
            self.assertNotEqual(*before["wheel_frictionloss_nm"][0])
            for row in before["wheel_frictionloss_nm"]:
                self.assertTrue(all(0.001 <= value <= 0.006 for value in row))
            self.assertTrue(all(0.4 <= value <= 0.8 for value in before["wheel_ground_friction"]))
            torch.testing.assert_close(env.physics.sync_models.call_args[0][0], torch.tensor([0, 1]))
            self.assertEqual(env.physics.sync_models.call_args[1], {"recompute_constants": False})
            survivor_friction = env.models[1].geom_friction.copy()
            survivor_loss = env.models[1].dof_frictionloss.copy()
            env.physics.sync_models.reset_mock()
            env._randomize_models(torch.tensor([0]))
            after = env.sampled_friction()
            for name in before:
                self.assertNotEqual(before[name][0], after[name][0])
                self.assertEqual(before[name][1], after[name][1])
            np.testing.assert_array_equal(env.models[1].geom_friction, survivor_friction)
            np.testing.assert_array_equal(env.models[1].dof_frictionloss, survivor_loss)
            self.assertEqual(env.physics.sync_models.call_count, 1)
            torch.testing.assert_close(env.physics.sync_models.call_args[0][0], torch.tensor([0]))
            self.assertEqual(env.physics.sync_models.call_args[1], {"recompute_constants": False})
            physics.assert_not_called()

    def test_mujoco_cpu_rejects_all_registered_execution_chains_before_physics(self):
        from unittest.mock import patch
        from omniloco.backends import make_environment

        with patch("omniloco.backends.mujoco.warp_physics.WarpPhysics") as physics:
            for controller in ("rainforce", "direct_pd", "lqr"):
                for backend in ("mujoco", "mujoco_warp"):
                    with self.subTest(controller=controller, backend=backend):
                        with self.assertRaisesRegex(ValueError, "CPU simulation backend was removed"):
                            make_environment(backend, standing_config(controller=controller),
                                2, 42, "cpu", 2)
            physics.assert_not_called()


if __name__ == "__main__":
    unittest.main()
