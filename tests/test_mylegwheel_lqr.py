"""Unit and closed-loop tests for the non-RL Gary-KU/mylegwheel LQR + VMC controller."""

from __future__ import annotations

import math
import unittest

import torch

from wheelleg.config import standing_config
from wheelleg.core.control.base_execution import list_executions, make_execution
from wheelleg.core.control.lqr import (
    MyLegwheelLQRExecution,
    WheelDisturbanceObserver,
    lqr_gain_parking,
    lqr_gain_polynomial,
    vmc_hip_torques,
    vmc_leg_jacobian,
)
from wheelleg.core.control.leg_control import hip_targets
from wheelleg.core.observations.sensors import encoder_leg_state


class MyLegwheelLQRTest(unittest.TestCase):
    def test_lqr_polynomial_matches_c_reference(self):
        # Exact reference evaluated from Gary-KU/mylegwheel Control/WheelLeg/Src/lqr_k.c at L0=0.09 m
        l0 = torch.tensor([0.09], dtype=torch.float64)
        k = lqr_gain_polynomial(l0)[0]
        self.assertEqual(tuple(k.shape), (2, 6))
        # Horner check for K[0] (row 0, col 0) and K[9] (row 1, col 4)
        x = 0.09
        k0_ref = ((-63.6774330485909701 * x + 27.5856347654574314) * x - 5.04824012627304697) * x - 0.0153784814259563720
        k9_ref = ((21.3264545787486526 * x - 11.0608576227753765) * x + 2.19984208701080597) * x + 0.246658873662261913
        self.assertAlmostEqual(float(k[0, 0]), k0_ref, places=7)
        self.assertAlmostEqual(float(k[1, 4]), k9_ref, places=7)

    def test_parking_gain_table_endpoints_and_interpolation(self):
        k = lqr_gain_parking(torch.tensor([0.04, 0.09, 0.15]))
        self.assertEqual(tuple(k.shape), (3, 2, 6))
        self.assertAlmostEqual(float(k[0, 0, 0]), -0.198423311, places=6)
        self.assertAlmostEqual(float(k[2, 1, 5]), 0.0483715758, places=6)
        self.assertTrue(bool(torch.isfinite(k).all()))

    def test_vmc_jacobian_matches_finite_differences(self):
        q = hip_targets(torch.tensor([[0.09, 0.105]]), robot=None).double()
        q[:, 0] += 0.05
        q[:, 2] -= 0.04
        dL1, dL4, da1, da4 = vmc_leg_jacobian(q)

        eps = 1e-6
        zeros_v = torch.zeros_like(q)
        # Check every hip joint against encoder_leg_state finite differences
        # Left leg: phi1=idx 0, phi4=idx 1; Right leg: phi1=idx 3, phi4=idx 2
        checks = [
            (0, 0, dL1[0, 0], da1[0, 0]),
            (1, 0, dL4[0, 0], da4[0, 0]),
            (3, 1, dL1[0, 1], da1[0, 1]),
            (2, 1, dL4[0, 1], da4[0, 1]),
        ]
        for j_idx, side, analytic_dL, analytic_da in checks:
            qp = q.clone()
            qm = q.clone()
            qp[0, j_idx] += eps
            qm[0, j_idx] -= eps
            sp = encoder_leg_state(qp, zeros_v)
            sm = encoder_leg_state(qm, zeros_v)
            fd_dL = (sp[0, side, 1] - sm[0, side, 1]) / (2 * eps)
            # mylegwheel angle = pi/2 - sensor_angle -> d(myleg)/dq = -d(sensor_angle)/dq
            fd_da = -(sp[0, side, 0] - sm[0, side, 0]) / (2 * eps)
            self.assertAlmostEqual(float(analytic_dL), float(fd_dL), places=5)
            self.assertAlmostEqual(float(analytic_da), float(fd_da), places=5)

        tau = vmc_hip_torques(q.float(), torch.tensor([[7.0, 7.0]]), torch.tensor([[0.1, 0.1]]))
        self.assertEqual(tuple(tau.shape), (1, 4))
        self.assertTrue(bool(torch.isfinite(tau).all()))

    def test_wheel_disturbance_observer_tracks_step_and_resets(self):
        dob = WheelDisturbanceObserver(
            count=2,
            bandwidth_rad_s=20.0,
            effective_inertia_kg_m2=0.0008,
            limit_nm=0.015,
        )
        dt = torch.full((2,), 0.005)
        due = torch.ones(2, dtype=torch.bool)
        # Stuck wheel (omega=0) under +0.006 Nm applied torque -> d_hat converges to +0.006 Nm
        tau = torch.tensor([0.006, -0.025])
        omega = torch.zeros(2)
        for _ in range(100):
            d_hat = dob.update(omega, dt, due)
            dob.record_applied(tau, due)
        self.assertAlmostEqual(float(d_hat[0]), 0.006, places=4)
        # Clamped to -limit_nm (-0.015) with anti-windup
        self.assertAlmostEqual(float(d_hat[1]), -0.015, places=4)
        # Resetting env 0 leaves env 1 untouched
        dob.reset(torch.tensor([0]))
        self.assertEqual(float(dob.d_hat[0]), 0.0)
        self.assertAlmostEqual(float(dob.d_hat[1]), -0.015, places=4)

    def test_registered_in_execution_registry_and_config_loads(self):
        self.assertIn("mylegwheel_lqr", list_executions())
        cfg = standing_config(height=0.09, robot="wheelleg", controller="lqr")
        self.assertEqual(cfg["execution"]["type"], "mylegwheel_lqr")
        self.assertEqual(cfg["execution"]["action_interface"], "classical_lqr_v1")
        exec_chain = make_execution(cfg, count=2, physics_dt=0.0005, device="cpu")
        self.assertIsInstance(exec_chain, MyLegwheelLQRExecution)

    def test_mujoco_closed_loop_lqr_standing_driving_and_turning(self):
        try:
            import mujoco  # noqa: F401
        except ImportError:
            self.skipTest("mujoco not installed in this Python interpreter")

        from wheelleg.backends import make_environment

        cfg = standing_config(height=0.09, robot="wheelleg", controller="lqr")
        env = make_environment(
            "mujoco", cfg, num_envs=3, seed=42, episode_seconds=6.0, training=False
        )
        try:
            zero = torch.zeros(3, 6)
            tilt_peak = 0.0
            failures = 0
            for step in range(2000):  # 4 seconds
                if step >= 500:  # after 1s settle
                    env.targets[1, 0] = 0.35  # drive forward
                    env.targets[2, 2] = 0.8   # turn left (+CCW)
                _, _, _, _, info = env.step(zero)
                tilt_peak = max(tilt_peak, float(info["balance"]["angles"].abs().max().item()))
                failures += int(info["physical_failures"].sum().item())

            bal = info["balance"]
            self.assertEqual(failures, 0)
            self.assertLess(tilt_peak, 0.12)
            # Env 1 drove forward in +X; Env 2 turned left (+yaw)
            self.assertGreater(float(bal["position"][1, 0].item()), 0.15)
            self.assertGreater(float(bal["yaw"][2].item()), 0.3)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
