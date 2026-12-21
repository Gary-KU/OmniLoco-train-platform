"""Contract & end-to-end C99 export tests for the generic N-DOF quadruped / robot dog subsystem."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import torch

from wheelleg import REPO_ROOT
from wheelleg.core.control.joint_mit import JointMITExecution
from wheelleg.core.model.articulated_spec import ArticulatedRobotSpec, resolve_articulated_spec
from wheelleg.core.rewards.quadruped import compute_quadruped_rewards
from wheelleg.deployment.generic_c import export_articulated_package
from wheelleg.learning.generic_mirror import GenericJointMirror
from wheelleg.learning.policy import make_policy
from wheelleg.workflows.quadruped.train import load_quadruped_recipe


class QuadrupedContractTests(unittest.TestCase):
    def test_quadruped_spec_loads_and_enforces_mirror_involution(self):
        spec = resolve_articulated_spec("quadruped")
        self.assertEqual(spec.name, "quadruped_dog12")
        self.assertEqual(spec.num_actions, 12)
        self.assertEqual(spec.num_feet, 4)
        self.assertTrue(spec.model_path.is_file())
        with self.assertRaises(ValueError):
            replace(spec, mirror_joint_sign=(1.0,) * 11 + (-1.0,))

    def test_generic_mirror_exact_involution_and_physical_signs(self):
        spec = resolve_articulated_spec("quadruped")
        mirror = GenericJointMirror(spec.mirror_joint_perm, spec.mirror_joint_sign, history_frames=3, weight=1.0)
        g = torch.Generator().manual_seed(123)
        obs = torch.randn(32, 3 * (9 + 3 * 12), generator=g)
        act = torch.randn(32, 12, generator=g)

        self.assertEqual(float((mirror.reflect_obs(mirror.reflect_obs(obs)) - obs).abs().max()), 0.0)
        self.assertEqual(float((mirror.reflect_action(mirror.reflect_action(act)) - act).abs().max()), 0.0)

        # Verify FL <-> FR swap with hip abduction sign flip and thigh/calf sign preservation.
        a_ref = mirror.reflect_action(act)
        torch.testing.assert_close(a_ref[:, 0], -act[:, 3])
        torch.testing.assert_close(a_ref[:, 1:3], act[:, 4:6])
        torch.testing.assert_close(a_ref[:, 6], -act[:, 9])

    def test_joint_mit_execution_lag_delay_clamping_and_wheel_quadruped_hybrid(self):
        spec = resolve_articulated_spec("quadruped")
        # Construct a 16-DOF wheel-quadruped (4 legs x 3 joints + 4 driven wheels) to prove hybrid generality.
        hybrid = ArticulatedRobotSpec(
            name="hybrid_16dof_wheel_dog",
            morphology="wheel_quadruped",
            asset_root=spec.asset_root,
            model_relpath=spec.model_relpath,
            root_body=spec.root_body,
            active_joints=spec.active_joints + ("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel"),
            foot_bodies=spec.foot_bodies,
            default_joint_pos=spec.default_joint_pos + (0.0, 0.0, 0.0, 0.0),
            kp=spec.kp + (0.0, 0.0, 0.0, 0.0),
            kd=spec.kd + (0.5, 0.5, 0.5, 0.5),
            action_scale=spec.action_scale + (10.0, 10.0, 10.0, 10.0),
            torque_limits_nm=spec.torque_limits_nm + (8.0, 8.0, 8.0, 8.0),
            nominal_base_height_m=0.32,
            mirror_joint_perm=spec.mirror_joint_perm + (13, 12, 15, 14),
            mirror_joint_sign=spec.mirror_joint_sign + (1.0, 1.0, 1.0, 1.0),
            wheel_joint_indices=(12, 13, 14, 15),
        )
        chain = JointMITExecution(
            2, 0.002, hybrid,
            config={"tau_act_s": 0.004, "exec_delay_steps": 1, "torque_slew_nm_s": 5000.0},
            device="cpu",
        )
        chain.reset(randomize=False)
        q = torch.tensor(hybrid.default_joint_pos).unsqueeze(0).repeat(2, 1)
        dq = torch.zeros_like(q)
        act = torch.ones(2, 16)
        chain.set_actions(act)
        tau0 = chain.step_substep(q, dq)
        # First substep sees zero due to 1-step CAN delay ring buffer.
        self.assertAlmostEqual(float(tau0.abs().max()), 0.0, places=6)
        tau1 = chain.step_substep(q, dq)
        self.assertGreater(float(tau1[:, :12].abs().max()), 0.0)
        self.assertGreater(float(tau1[:, 12:].abs().max()), 0.0)
        self.assertTrue(bool((tau1.abs() <= torch.tensor(hybrid.torque_limits_nm) + 1e-6).all()))

    def test_quadruped_rewards_finite_and_airtime_responsive(self):
        n_env, n_dof, n_feet = 4, 12, 4
        r, terms = compute_quadruped_rewards(
            body_lin_vel=torch.tensor([[0.6, 0.0, 0.0]] * n_env),
            body_ang_vel=torch.zeros(n_env, 3),
            proj_gravity=torch.tensor([[0.0, 0.0, -1.0]] * n_env),
            base_height=torch.full((n_env,), 0.315),
            nominal_height=0.315,
            commands=torch.tensor([[0.6, 0.0, 0.0]] * n_env),
            joint_pos=torch.zeros(n_env, n_dof),
            default_joint_pos=torch.zeros(n_dof),
            joint_vel=torch.zeros(n_env, n_dof),
            prev_joint_vel=torch.zeros(n_env, n_dof),
            actions=torch.zeros(n_env, n_dof),
            prev_actions=torch.zeros(n_env, n_dof),
            prev2_actions=torch.zeros(n_env, n_dof),
            torques=torch.zeros(n_env, n_dof),
            feet_air_time=torch.full((n_env, n_feet), 0.45),
            first_contact=torch.ones(n_env, n_feet, dtype=torch.bool),
            terminated=torch.zeros(n_env, dtype=torch.bool),
            dt=0.02,
            hip_abduction_indices=(0, 3, 6, 9),
        )
        self.assertTrue(bool(torch.isfinite(r).all()))
        self.assertGreater(float(r.mean()), 0.0)
        self.assertGreater(float(terms["feet_air_time"]), 0.0)

    def test_quadruped_generic_c99_export_and_host_verification(self):
        if shutil.which("gcc") is None:
            self.skipTest("gcc not available")
        env_cfg, train_cfg = load_quadruped_recipe()
        spec = resolve_articulated_spec(env_cfg["robot"])
        obs_dim = int(env_cfg["history_frames"]) * (9 + 3 * spec.num_actions)
        critic_dim = obs_dim + 3 + spec.num_feet + 1
        torch.manual_seed(9)
        policy = make_policy(obs_dim, spec.num_actions, "cpu", train_cfg["policy"], num_critic_obs=critic_dim)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt = td_p / "dog12.pt"
            torch.save(
                {
                    "model_state_dict": policy.state_dict(),
                    "training_config": train_cfg,
                    "environment_config": env_cfg,
                    "num_privileged_obs": critic_dim,
                },
                ckpt,
            )
            out_dir = td_p / "mcu_c99"
            manifest = export_articulated_package(ckpt, out_dir, model_name="quadruped_dog12")
            self.assertEqual(manifest["morphology"], "quadruped")
            self.assertEqual(manifest["input_size"], obs_dim)
            self.assertEqual(manifest["output_size"], 12)
            self.assertLess(manifest["verification"]["actor_max_error"], 1e-4)
            self.assertLess(manifest["verification"]["adapter_raw_error"], 1e-4)
            self.assertLess(manifest["verification"]["adapter_target_error"], 1e-4)
            self.assertTrue((out_dir / "SHA256SUMS").is_file())


if __name__ == "__main__":
    unittest.main()
