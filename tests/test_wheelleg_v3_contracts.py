"""Contract tests for WheelLeg V3: 1.454 kg CAD balance, 5-bar mirror symmetry, 85 Hz gyro LPF, and C99 cmd_slew parity."""
import ctypes as c
import math
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from omniloco import REPO_ROOT
from omniloco.core.control.commands import HeightAdaptiveSlew
from omniloco.core.model.initial_pose import make_initial_pose
from omniloco.core.model.robot_spec import resolve_robot_spec
from omniloco.core.observations.sensors import SensorSampler, encoder_leg_state
from omniloco.core.observations.spatial import build_spatial_frame
from omniloco.learning.mirror_symmetry import reflect_action, reflect_latent, reflect_obs


class WheelLegV3ContractTests(unittest.TestCase):
    def test_v3_urdf_mass_nominal_hips_and_balance_pitch(self):
        spec = resolve_robot_spec(str(REPO_ROOT / "configs/wheelleg/robot.json"))
        meta = spec.load_loop_metadata()
        pose = make_initial_pose(spec.urdf_path, meta, 0.090, balance_initial_com=True)
        nom = [pose["joint_positions"][j] for j in ("L_F_Joint1", "L_H_Joint1", "R_F_Joint1", "R_H_Joint1")]
        expected = [0.41325224715, -0.41354773572, -0.41354773572, 0.41325224715]
        for a, b in zip(nom, expected):
            self.assertAlmostEqual(a, b, places=7)
        eq_deg = math.degrees(pose["com_balance"]["pitch_correction_rad"])
        mass_kg = pose["com_balance"]["total_mass_kg"]
        self.assertAlmostEqual(mass_kg, 1.4538, places=3)
        self.assertGreaterEqual(eq_deg, 0.8)
        self.assertLessEqual(eq_deg, 1.5)

    def test_five_bar_fk_and_spatial_mirror_equivariance(self):
        spec = resolve_robot_spec(str(REPO_ROOT / "configs/wheelleg/robot.json"))
        meta = spec.load_loop_metadata()
        pose = make_initial_pose(spec.urdf_path, meta, 0.090, balance_initial_com=True)
        nom = torch.tensor(
            [pose["joint_positions"][j] for j in ("L_F_Joint1", "L_H_Joint1", "R_F_Joint1", "R_H_Joint1")],
            dtype=torch.float32,
        )
        g = torch.Generator().manual_seed(2026)
        n = 256
        dq_off = (torch.rand(n, 4, generator=g) - 0.5) * 0.40
        hdq = (torch.rand(n, 4, generator=g) - 0.5) * 6.0
        q = nom[None, :] + dq_off
        q_mir = nom[None, :] - dq_off[:, [2, 3, 0, 1]]
        hdq_mir = -hdq[:, [2, 3, 0, 1]]

        legs = encoder_leg_state(q, hdq, robot=spec)
        legs_mir = encoder_leg_state(q_mir, hdq_mir, robot=spec)
        self.assertLess((legs_mir[:, 0, 1] - legs[:, 1, 1]).abs().max().item() * 1000.0, 0.03)
        self.assertLess(math.degrees((legs_mir[:, 0, 0] - legs[:, 1, 0]).abs().max().item()), 0.03)
        self.assertLess((legs_mir[:, 0, 3] - legs[:, 1, 3]).abs().max().item(), 2e-3)
        self.assertLess((legs_mir[:, 0, 2] - legs[:, 1, 2]).abs().max().item(), 5e-3)

        pitch = (torch.rand(n, generator=g) - 0.5) * 0.4
        roll = (torch.rand(n, generator=g) - 0.5) * 0.3
        gx, gy, gz = ((torch.rand(n, generator=g) - 0.5) * 3.0 for _ in range(3))
        w_fwd_L = (torch.rand(n, generator=g) - 0.5) * 40.0
        w_fwd_R = (torch.rand(n, generator=g) - 0.5) * 40.0
        vx_cmd = (torch.rand(n, generator=g) - 0.5) * 1.4
        yaw_cmd = (torch.rand(n, generator=g) - 0.5) * 2.4
        leg_cmd = 0.085 + torch.rand(n, generator=g) * 0.020
        prev_act = (torch.rand(n, 6, generator=g) - 0.5) * 2.0
        wsigns = torch.tensor(spec.wheel_forward_signs, dtype=torch.float32)

        planar = torch.zeros(n, 13)
        planar[:, 0], planar[:, 1], planar[:, 2] = pitch, gy, gz
        planar[:, 11], planar[:, 12] = w_fwd_L, w_fwd_R
        aux = torch.cat([roll[:, None], gx[:, None], q, hdq], dim=1)
        cmds = torch.stack([vx_cmd, torch.zeros_like(vx_cmd), yaw_cmd, leg_cmd], dim=1)
        f = build_spatial_frame(planar, aux, cmds, prev_act, nom, wsigns)

        planar_m = torch.zeros(n, 13)
        planar_m[:, 0], planar_m[:, 1], planar_m[:, 2] = pitch, gy, -gz
        planar_m[:, 11], planar_m[:, 12] = w_fwd_R, w_fwd_L
        aux_m = torch.cat([-roll[:, None], -gx[:, None], q_mir, hdq_mir], dim=1)
        cmds_m = torch.stack([vx_cmd, torch.zeros_like(vx_cmd), -yaw_cmd, leg_cmd], dim=1)
        f_phys_mir = build_spatial_frame(planar_m, aux_m, cmds_m, reflect_action(prev_act), nom, wsigns)

        f_ref = reflect_obs(f.repeat(1, 5))[:, :25]
        self.assertLess((f_ref - f_phys_mir).abs().max().item(), 1e-6)
        self.assertEqual((reflect_obs(reflect_obs(f.repeat(1, 5))) - f.repeat(1, 5)).abs().max().item(), 0.0)
        self.assertEqual((reflect_action(reflect_action(prev_act)) - prev_act).abs().max().item(), 0.0)
        lat = torch.randn(n, 3)
        self.assertEqual((reflect_latent(reflect_latent(lat)) - lat).abs().max().item(), 0.0)

    def test_gyro_85hz_antialias_lpf(self):
        tau = 0.001872
        s = SensorSampler(
            2, "cpu", 1, [0.0] * 13, [0.0] * 13, 42,
            policy_period_s=0.01, sample_period_s=0.001,
            sample_delay_ms=0, lpf_taus_s=[0.0, tau, tau] + [0.0] * 10,
        )
        z = torch.zeros(2, 13)
        s.reset(torch.tensor([0, 1]), z)
        step_in = torch.zeros(2, 13)
        step_in[:, 0] = 1.0
        step_in[:, 1] = 1.0
        for _ in range(2):
            s.advance(step_in, torch.zeros_like(step_in))
        expected_2ms = 1.0 - math.exp(-0.002 / tau)
        self.assertAlmostEqual(float(s.sample[0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(s.sample[0, 1]), expected_2ms, places=6)

    def test_c99_vs_python_height_adaptive_slew_parity(self):
        if shutil.which("gcc") is None:
            self.skipTest("gcc not available")

        class WLCmdSlewC(c.Structure):
            _fields_ = [(k, c.c_float) for k in ("ramp_vx", "filtered_vx", "yaw", "leg")]

        tpl = REPO_ROOT / "src/omniloco/deployment/v3"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for fn in ("drive_lock_config.h", "cmd_slew.c", "cmd_slew.h"):
                (td_p / fn).write_text((tpl / fn).read_text())
            so = td_p / "slew_v3.so"
            subprocess.run(
                [
                    "gcc", "-std=c99", "-O3", "-ffp-contract=off", "-fno-math-errno",
                    "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    str(td_p / "cmd_slew.c"), "-lm", "-o", str(so),
                ],
                check=True,
            )
            lib = c.CDLL(str(so))
            lib.wl_cmd_reset.argtypes = [c.POINTER(WLCmdSlewC)]
            lib.wl_cmd_step.argtypes = [
                c.POINTER(WLCmdSlewC), c.c_float, c.c_float, c.c_float, c.c_bool, c.POINTER(c.c_float)
            ]
            lib.wl_cmd_step.restype = c.c_bool

            cs = WLCmdSlewC()
            lib.wl_cmd_reset(c.byref(cs))
            out = (c.c_float * 3)()
            ps = HeightAdaptiveSlew(1, "cpu")
            cur = torch.tensor([[0.0, 0.0, 0.0, 0.090]], dtype=torch.float32)

            rng = random.Random(20261220)
            v = y = 0.0
            h = 0.090
            worst = 0.0
            for i in range(6000):
                if i < 220:
                    v, y, h, stop, rst = 0.80, 1.8, 0.110, False, False
                elif i < 380:
                    v, y, h, stop, rst = 0.02, -0.4, 0.105, False, False
                elif i < 600:
                    v, y, h, stop, rst = 0.65, 0.0, 0.100, False, False
                elif i < 800:
                    v, y, h, stop, rst = -0.80, -1.8, 0.090, False, False
                else:
                    if i % 19 == 0:
                        v = rng.choice([0.0, 0.02, -0.02, 0.48, -0.48, 0.65, 0.80, -0.80, rng.uniform(-0.8, 0.8)])
                        y = rng.uniform(-1.8, 1.8)
                        h = rng.uniform(0.080, 0.112)
                    stop, rst = (i % 173 == 11), (i % 607 == 99)
                if rst:
                    lib.wl_cmd_reset(c.byref(cs))
                    ps.reset()
                    cur[:] = torch.tensor([[0.0, 0.0, 0.0, 0.090]])
                vf, yf, hf = [c.c_float(x).value for x in (v, y, h)]
                self.assertTrue(lib.wl_cmd_step(c.byref(cs), vf, yf, hf, stop, out))
                ps.stop_mask = torch.tensor([stop]) if stop else None
                cur = ps.step(cur, torch.tensor([[vf, 0.0, yf, hf]], dtype=torch.float32), 0.01)
                exp = torch.cat((cur[0, [0, 2, 3]], ps.ramp_vx))
                got = torch.tensor([out[0], out[1], out[2], cs.ramp_vx])
                err = float((got - exp).abs().max().item())
                self.assertLess(err, 2e-6)
                worst = max(worst, err)
            self.assertLess(worst, 2e-6)

    def test_custom_large_robot_end_to_end_v3_contracts_and_c99_export(self):
        """A completely different 4.2 kg five-bar robot trains/exports to C99 without code edits."""
        if shutil.which("gcc") is None:
            self.skipTest("gcc not available")
        from dataclasses import replace
        import json
        from omniloco.core.control.commands import resolve_height_envelope
        from omniloco.core.control.execution import RainForceExecution
        from omniloco.core.control.leg_control import hip_targets
        from omniloco.core.control.rainforce import RainForceConfig, action_contract
        from omniloco.learning.policy import make_policy
        from omniloco.workflows.v3.export_h7 import export_package
        from omniloco.workflows.v3.train import load_v3_recipe

        large_robot = replace(
            resolve_robot_spec(str(REPO_ROOT / "configs/wheelleg/robot.json")),
            name="custom_large_4kg_wheelleg",
            upper_m=0.10,
            lower_m=0.20,
            hip_span_m=0.08,
            hip_down_m=0.0,
            wheel_radius_m=0.06,
            wheel_track_m=0.36,
            wheel_forward_signs=(1.0, -1.0),
            leg_length_range_m=(0.14, 0.24),
            total_mass_kg=4.2,
            default_support_force_n=18.0,
            hip_peak_nm=2.0,
            hip_continuous_nm=1.0,
            hip_peak_duration_s=3.0,
            wheel_peak_nm=0.60,
        )

        env_cfg, train_cfg = load_v3_recipe()
        env_cfg["env"]["initial_leg_length"] = 0.16
        env_cfg["commands"]["leg_length_range"] = [0.14, 0.24]
        env_cfg["commands"]["forward_speed_range"] = [-1.4, 1.4]
        env_cfg["commands"]["yaw_speed_range"] = [-2.5, 2.5]
        env_cfg["commands"]["linear_acceleration"] = 0.90
        env_cfg["commands"]["linear_stop_deceleration"] = 1.10
        env_cfg["commands"]["vx_tau_s"] = 0.16
        env_cfg["commands"]["height_envelope"] = {
            "leg_knots_m": [0.16, 0.20, 0.24],
            "vx_max_m_s": [1.40, 1.15, 0.85],
            "accel_m_s2": [0.90, 0.75, 0.55],
            "stop_decel_m_s2": [1.10, 0.85, 0.60],
            "yaw_cap_max_rad_s": 2.5,
        }
        env_cfg["control"]["leg_kp"] = 6.0
        env_cfg["control"]["leg_kd"] = 0.08
        env_cfg["control"]["leg_differential_kd"] = 0.06
        env_cfg["control"]["leg_feedforward_force"] = 18.0
        env_cfg["rainforce"].update(
            hip_kt_nm_a=0.30,
            hip_iq_limit_a=12.0,
            hip_iq_slew_a_s=400.0,
            wheel_velocity_kd_nm_s_rad=0.04,
            wheel_kt_nm_a=0.15,
            wheel_budget_end_nm=0.60,
            wheel_soft_limit_start_rad_s=45.0,
            wheel_soft_limit_end_rad_s=55.0,
            wheel_guard_rad_s=65.0,
        )

        # 1. RainForceConfig & Execution respect custom high-power motor limits & flipped wheel signs.
        rf_cfg = RainForceConfig(**env_cfg["rainforce"])
        self.assertEqual(rf_cfg.hip_iq_limit_a, 12.0)
        self.assertEqual(rf_cfg.wheel_budget_end_nm, 0.60)
        chain = RainForceExecution(2, 0.0005, env_cfg["rainforce"], device="cpu", robot=large_robot)
        self.assertAlmostEqual(chain.contract.hip_peak_nm, 2.0)
        self.assertAlmostEqual(chain.contract.hip_continuous_nm, 1.0)
        q = torch.zeros(2, 6)
        q[:, :4] = hip_targets(torch.full((2,), 0.16), robot=large_robot)
        v = torch.zeros(2, 6)
        sensors = torch.zeros(2, 13)
        chain.reset(torch.tensor([0, 1]), q, v, sensors)
        chain.contract.elapsed.fill_(2.0)
        actions = torch.tensor([[1.0, -1.0, 1.0, -1.0, 2.0, 2.0]]).repeat(2, 1)
        cmd = torch.tensor([[0.0, 0.0, 0.0, 0.16]]).repeat(2, 1)
        chain.prepare(actions, sensors, q, v, env_cfg["control"], torch.zeros(2, 4, dtype=torch.bool), cmd, cmd)
        self.assertGreater(float(chain.last["hip_torque_limited_nm"].abs().max()), 0.70)
        self.assertGreater(float(chain.last["allocated_forward_nm"].abs().max()), 0.25)

        # 2. HeightAdaptiveSlew matches custom 3-knot envelope.
        env_env = resolve_height_envelope(env_cfg["commands"])
        slew = HeightAdaptiveSlew(
            1, "cpu", vx_tau_s=0.16, leg_min_m=0.14, leg_max_m=0.24, yaw_accel=3.5, leg_rate=0.01, envelope=env_env
        )
        cur = torch.tensor([[0.0, 0.0, 0.0, 0.24]])
        for _ in range(500):
            cur = slew.step(cur, torch.tensor([[2.0, 0.0, 0.0, 0.24]]), 0.01)
        self.assertAlmostEqual(float(cur[0, 0]), 0.85, places=2)

        # 3. End-to-end C99 export (dynamic IK, soft-limit, cmd_slew, selftest, 1281+512+6000 checks).
        torch.manual_seed(7)
        policy = make_policy(125, 6, "cpu", train_cfg["policy"], num_critic_obs=58)
        contract = action_contract(env_cfg["rainforce"], environment_config=env_cfg)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt = td_p / "large_robot.pt"
            torch.save(
                {
                    "model_state_dict": policy.state_dict(),
                    "training_config": train_cfg,
                    "environment_config": env_cfg,
                    "legged_gym_env_config": env_cfg,
                    "policy_action_contract": contract,
                },
                ckpt,
            )
            out_dir = td_p / "c99_out"
            export_package(
                ckpt,
                out_dir,
                model_name="custom_large_v3",
                zip_path=None,
                robot_spec=large_robot,
                check_symmetry=False,
            )
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(manifest["robot"]["name"], "custom_large_4kg_wheelleg")
            self.assertAlmostEqual(manifest["robot"]["wheel_radius_m"], 0.06)
            self.assertEqual(manifest["robot"]["wheel_forward_signs"], [1.0, -1.0])
            self.assertLess(manifest["adapter_errors"]["hip_rad"], 1e-4)
            self.assertLess(manifest["adapter_errors"]["wheel_rad_s"], 1e-4)
            self.assertLess(manifest["cmd_slew"]["max_abs_error"], 5e-6)


if __name__ == "__main__":
    unittest.main()
