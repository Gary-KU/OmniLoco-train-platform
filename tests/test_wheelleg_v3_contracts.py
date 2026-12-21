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

from wheelleg import REPO_ROOT
from wheelleg.core.control.commands import HeightAdaptiveSlew
from wheelleg.core.model.initial_pose import make_initial_pose
from wheelleg.core.model.robot_spec import resolve_robot_spec
from wheelleg.core.observations.sensors import SensorSampler, encoder_leg_state
from wheelleg.core.observations.spatial import build_spatial_frame
from wheelleg.learning.mirror_symmetry import reflect_action, reflect_latent, reflect_obs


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

        tpl = REPO_ROOT / "src/wheelleg/deployment/v3"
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


if __name__ == "__main__":
    unittest.main()
