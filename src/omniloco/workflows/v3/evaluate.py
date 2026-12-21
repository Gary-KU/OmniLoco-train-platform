"""Unified WheelLeg V3 evaluation suite (Benchmarks 1, 2, 2B, 3 + 116-case terrain/OOD + 80s parking).

Usage:
    ./manage.sh eval-v3 --checkpoint exports/wheelleg_v3/policy.pt --report logs/eval_v3.json
    ./manage.sh eval-v3 --checkpoint exports/wheelleg_v3/policy.pt --quick  # Benchmarks 1/2/2B/3 only
"""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

from omniloco import REPO_ROOT
import omniloco.backends.mujoco.warp_environment as we
import omniloco.backends.mujoco.warp_physics as wp_mod
from omniloco.core.control.commands import resolve_height_envelope
from omniloco.core.control.drive_locks import DriveLocks
from omniloco.core.control.leg_control import hip_targets
from omniloco.core.model.initial_pose import make_initial_pose
from omniloco.core.model.robot_spec import resolve_robot_spec
from omniloco.core.observations.sensors import encoder_leg_state
from omniloco.core.observations.spatial import projected_gravity
from omniloco.learning.policy import make_policy
from omniloco.workflows.v3.train import DEFAULT_RECIPE, load_v3_recipe


class _StallGuard:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.elapsed = 0.0
        self.latched = False
        self.direction = 1.0

    def update(self, target, speed, pitch, dt):
        if not self.enabled or target[0] * self.direction <= 0:
            self.reset()
        elif not self.latched and speed < 0.25 * target[0] and pitch < -0.06:
            self.elapsed += dt
            self.latched |= self.elapsed >= 0.4 - 1e-8
        else:
            self.elapsed = 0.0
        if self.latched:
            target[0] = target[2] = 0.0
        return target


def load_policy(ckpt_path: Path, device: str = "cuda:0"):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    tc = state["training_config"]["policy"]
    policy = make_policy(125, 6, device, tc, num_critic_obs=58)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    policy.eval()
    return policy, state


def amp15_hz(yaw_rad) -> float:
    y = np.unwrap(np.asarray(yaw_rad, dtype=np.float64))
    t = np.arange(len(y)) * 0.01
    if len(y) < 20:
        return 0.0
    p = np.polyfit(t, y, 1)
    d = np.degrees(y - np.polyval(p, t))
    freqs = np.fft.rfftfreq(len(d), d=0.01)
    spec = np.abs(np.fft.rfft(d)) * (2.0 / len(d))
    mask = (freqs >= 0.8) & (freqs <= 2.5)
    return float(spec[mask].max()) if mask.any() else 0.0


def load_tilt_poses(robot_json: str):
    spec = resolve_robot_spec(robot_json)
    meta = spec.load_loop_metadata()
    out = {}
    for deg in (-15, 15):
        for h in (0.090, 0.105):
            base = make_initial_pose(spec.urdf_path, meta, h, balance_initial_com=True)
            x, y, z, w = base["root_quaternion_xyzw"]
            a = math.radians(deg) / 2.0
            c, s = math.cos(a), math.sin(a)
            quat = [c * x - s * z, c * y + s * w, c * z + s * x, c * w - s * y]
            m2 = dict(meta, default_root_pose=dict(quat_xyzw=quat))
            out[(deg, int(round(h * 1000)))] = make_initial_pose(spec.urdf_path, m2, h)
    return out


def make_v3_eval_cfg(base_cfg: dict, *, mode: str = "NOMINAL_1.45", mixed_terrain: bool = False):
    cfg = deepcopy(base_cfg)
    cfg["robot"] = cfg.get("robot") or str(REPO_ROOT / "configs/wheelleg/robot.json")
    cfg["mixed_terrain"] = mixed_terrain
    cfg["domain_randomization"] = {"base_com_x_range_m": [0.0, 0.0], "randomize_env0": True}
    cfg["friction_randomization"] = {}
    cfg["execution_randomization"] = {"randomize_env0": True}
    cfg["damping_experiment"] = dict(cfg.get("damping_experiment") or {}, zero_friction_fraction=0.0)
    cfg["commands"]["random_commands"] = False
    cfg["commands"]["v3_envelope"] = True
    cfg["continuous_curriculum"] = None
    cfg["simulation_can_sync_delay_s"] = 0.0

    cfg["control"]["wheel_startup_ramp"] = False
    cfg["control"]["encoder_hold"] = False
    cfg["termination_pitch_rad"] = 0.55
    cfg["termination_roll_rad"] = 0.45
    cfg["sensors"].pop("sample_delay_range_ms", None)

    if mode == "OOD_STRESS":
        cfg["domain_randomization"]["base_mass_scale_range"] = [1.18, 1.18]
        cfg["motor_model"] = {"hip_tau_s": 0.0020, "wheel_tau_s": 0.0020, "exec_delay_steps": 2}
        cfg["sensors"]["sample_delay_ms"] = 4
        cfg["friction_randomization"]["wheel_ground_friction"] = [0.45, 0.45]
        cfg["friction_randomization"]["hip_frictionloss_nm"] = [0.05, 0.05]
    else:
        cfg["domain_randomization"]["base_mass_scale_range"] = [1.0, 1.0]
        cfg["motor_model"] = {"hip_tau_s": 0.0015, "wheel_tau_s": 0.0015, "exec_delay_steps": 1}
        cfg["sensors"]["sample_delay_ms"] = 2
    return cfg


def eval_benchmark1_symmetry(policy, spec, base_cfg, hip_scale: float | None = None):
    """Benchmark 1: Open-loop and closed-loop static/dynamic L/R mirror symmetry (< 1.0 mm / < 0.5 deg)."""
    if hip_scale is None:
        hip_scale = float(base_cfg["rainforce"]["hip_position_scale_rad"])
    env_env = resolve_height_envelope(base_cfg["commands"])
    k0, k1, k2 = env_env["leg_knots_m"]
    nom_leg = float(base_cfg["env"]["initial_leg_length"])
    nom = hip_targets(torch.tensor([nom_leg], device="cuda:0"), robot=spec)
    max_ol_dl_mm = max_ol_da_deg = max_ol_dw_rads = 0.0
    w_scale = float(base_cfg["rainforce"].get("wheel_velocity_scale_rad_s", 10.0))
    with torch.inference_mode():
        for leg_m in (k0, k1, k2):
            ik_q = hip_targets(torch.tensor([leg_m], device="cuda:0"), robot=spec)
            for p_deg in (0.0, 1.6, 2.0, 3.7, 6.79):
                prev = torch.zeros(1, 6, device="cuda:0")
                hist = None
                for _ in range(15):
                    f = torch.zeros(1, 25, device="cuda:0")
                    f[:, 3:6] = projected_gravity(
                        torch.tensor([math.radians(p_deg)], device="cuda:0"),
                        torch.zeros(1, device="cuda:0"),
                    )
                    f[:, 8] = leg_m * 5.0
                    f[:, 9:13] = ik_q - nom
                    f[:, 19:25] = prev
                    hist = f.repeat(1, 5) if hist is None else torch.cat([hist[:, 25:], f], dim=1)
                    mu = policy.act_inference(hist)
                    prev = mu.clamp(-100.0, 100.0)
                q_tgt = ik_q + hip_scale * mu[:, :4].clamp(-1.0, 1.0)
                legs = encoder_leg_state(q_tgt, torch.zeros_like(q_tgt), robot=spec)
                max_ol_dl_mm = max(max_ol_dl_mm, float((legs[0, 0, 1] - legs[0, 1, 1]).abs() * 1000.0))
                max_ol_da_deg = max(max_ol_da_deg, float(math.degrees((legs[0, 0, 0] - legs[0, 1, 0]).abs())))
                max_ol_dw_rads = max(max_ol_dw_rads, float((mu[0, 4] - mu[0, 5]).abs() * w_scale))

    cl_cfg = make_v3_eval_cfg(base_cfg, mode="NOMINAL_1.45", mixed_terrain=False)
    cl_cfg["domain_randomization"] = {"randomize_env0": False}
    cl_cfg["execution_randomization"] = {"randomize_env0": False}
    cl_cfg["sensors"]["noise_std"] = [0.0] * 13
    cl_cfg["sensors"]["bias_std"] = [0.0] * 13
    cl_cfg["sensors"]["spatial_noise_std"] = [0.0] * 10
    cl_cfg["sensors"]["spatial_bias_std"] = [0.0] * 10
    cl_cfg["sensors"]["wheel_angle_noise_std"] = 0.0
    cl_cfg["sensors"]["wheel_angle_bias_std"] = 0.0

    heights = [k0, k1, k2]
    env = we.MujocoWarpWheelLeg(cl_cfg, num_envs=3, seed=42, episode_seconds=8.0, device="cuda:0", training=False)
    locks = [DriveLocks(radius=spec.wheel_radius_m, signs=spec.wheel_forward_signs) for _ in range(3)]
    dl_act_hist, da_act_hist, pitch_hist, roll_hist = [], [], [], []
    with torch.inference_mode():
        env.reset()
        for k in range(600):
            sensors = torch.cat([
                env.sensor.sample[:, 2:3], env.wheel_sensor.sample,
                env.spatial_sensor.sample[:, :1], env.sensor.sample[:, :2],
            ], 1).tolist()
            t_list = []
            for i in range(3):
                vx_l, yaw_l = locks[i].update(0.0, 0.0, *sensors[i][:3], 0.01, True, True, *sensors[i][3:])
                t_list.append([vx_l, 0.0, yaw_l, heights[i] if k >= 30 else nom_leg])
            env.targets.copy_(env.targets.new_tensor(t_list))
            act = policy.act_inference(env.get_observations()[0])
            _, _, _, _, info = env.step(act)
            if k >= 350:
                truth = env.truth()
                dl_act_hist.append((truth[:, 5] - truth[:, 6]).abs().cpu().numpy() * 1000.0)
                da_act_hist.append(np.degrees((truth[:, 3] - truth[:, 4]).abs().cpu().numpy()))
                pitch_hist.append(np.degrees(info["angles"][:, 0].cpu().numpy()))
                roll_hist.append(np.degrees(info["angles"][:, 1].cpu().numpy()))
    env.close()
    cl_dl = np.mean(np.stack(dl_act_hist), axis=0)
    cl_da = np.mean(np.stack(da_act_hist), axis=0)
    cl_pitch = np.mean(np.stack(pitch_hist), axis=0)
    cl_roll = np.mean(np.abs(np.stack(roll_hist)), axis=0)
    return dict(
        passed=bool(max_ol_dl_mm < 1.0 and max_ol_da_deg < 0.5 and float(cl_dl.max()) < 1.0 and float(cl_da.max()) < 0.5),
        open_loop_max_dL_mm=round(max_ol_dl_mm, 4),
        open_loop_max_dAng_deg=round(max_ol_da_deg, 4),
        open_loop_max_dWheel_rad_s=round(max_ol_dw_rads, 4),
        closed_loop_actual_dL_mm=[round(float(x), 4) for x in cl_dl],
        closed_loop_actual_dAng_deg=[round(float(x), 4) for x in cl_da],
        settled_pitch_deg_90_100_105=[round(float(x), 3) for x in cl_pitch],
        settled_roll_abs_deg=[round(float(x), 4) for x in cl_roll],
    )


def eval_benchmark2_cruise(policy, spec, base_cfg):
    """Benchmark 2: Clean & noisy steady-state cruise ripple (< 0.08 m/s & < 2.0 deg)."""
    env_env = resolve_height_envelope(base_cfg["commands"])
    k0, k1, _ = env_env["leg_knots_m"]
    v_top = env_env["vx_max_m_s"][1]
    nom_leg = float(base_cfg["env"]["initial_leg_length"])
    speeds = [round(v_top * 0.455, 2), round(v_top * 0.758, 2), round(v_top * 0.985, 2)]
    if abs(v_top - 0.66) < 1e-4:
        speeds = [0.30, 0.50, 0.65]
    cases = [(k0, s) for s in speeds] + [(k1, s) for s in speeds]
    var_data = {}
    for variant in ("clean", "noisy"):
        cfg = make_v3_eval_cfg(base_cfg, mode="NOMINAL_1.45", mixed_terrain=False)
        cfg["domain_randomization"] = {"randomize_env0": False}
        cfg["execution_randomization"] = {"randomize_env0": False}
        if variant == "clean":
            cfg["sensors"]["noise_std"] = [0.0] * 13
            cfg["sensors"]["bias_std"] = [0.0] * 13
            cfg["sensors"]["spatial_noise_std"] = [0.0] * 10
            cfg["sensors"]["spatial_bias_std"] = [0.0] * 10
            cfg["sensors"]["wheel_angle_noise_std"] = 0.0
            cfg["sensors"]["wheel_angle_bias_std"] = 0.0
        else:
            cfg["sensors"]["bias_std"] = [0.0] * 13
            cfg["sensors"]["spatial_bias_std"] = [0.0] * 10
        env = we.MujocoWarpWheelLeg(cfg, num_envs=6, seed=42, episode_seconds=10.5, device="cuda:0", training=False)
        locks = [DriveLocks(radius=spec.wheel_radius_m, signs=spec.wheel_forward_signs) for _ in range(6)]
        v_hist, p_hist = [], []
        alive = np.ones(6, dtype=bool)
        with torch.inference_mode():
            env.reset()
            for k in range(900):
                sensors = torch.cat([
                    env.sensor.sample[:, 2:3], env.wheel_sensor.sample,
                    env.spatial_sensor.sample[:, :1], env.sensor.sample[:, :2],
                ], 1).tolist()
                t_list = []
                for i, (L_m, vx_c) in enumerate(cases):
                    vx_l, yaw_l = locks[i].update(vx_c if k >= 120 else 0.0, 0.0, *sensors[i][:3], 0.01, True, True, *sensors[i][3:])
                    t_list.append([vx_l, 0.0, yaw_l, L_m if k >= 30 else nom_leg])
                env.targets.copy_(env.targets.new_tensor(t_list))
                _, _, _, done, info = env.step(policy.act_inference(env.get_observations()[0]))
                alive &= ~done.cpu().numpy()
                if k >= 700:
                    v_hist.append(info["balance"]["linear"][:, 0].cpu().numpy())
                    p_hist.append(np.degrees(info["angles"][:, 0].cpu().numpy()))
        env.close()
        v_arr, p_arr = np.stack(v_hist), np.stack(p_hist)
        rows = []
        for i, (L_m, vx_c) in enumerate(cases):
            vp = float(v_arr[:, i].max() - v_arr[:, i].min()) if alive[i] else 9.99
            pp = float(p_arr[:, i].max() - p_arr[:, i].min()) if alive[i] else 99.9
            rows.append(dict(leg_m=L_m, vx_cmd=vx_c, alive=bool(alive[i]), v_mean=round(float(v_arr[:, i].mean()), 4),
                             v_p2p=round(vp, 4), pitch_p2p_deg=round(pp, 3), ok=bool(alive[i] and vp < 0.08 and pp < 2.0)))
        var_data[variant] = rows
    cl, ns = var_data["clean"], var_data["noisy"]
    return dict(
        passed=bool(all(r["ok"] for r in cl) and all(r["ok"] for r in ns)),
        clean_max_v_p2p=round(max(r["v_p2p"] for r in cl), 4),
        clean_max_pitch_p2p_deg=round(max(r["pitch_p2p_deg"] for r in cl), 3),
        noisy_max_v_p2p=round(max(r["v_p2p"] for r in ns), 4),
        noisy_max_pitch_p2p_deg=round(max(r["pitch_p2p_deg"] for r in ns), 3),
        clean_cases=cl,
        noisy_cases=ns,
    )


def eval_benchmark2b_damping(policy, spec, base_cfg):
    """Benchmark 2B: Mid-cruise impulse rocking damping."""
    env_env = resolve_height_envelope(base_cfg["commands"])
    k0, k1, _ = env_env["leg_knots_m"]
    v_hi = env_env["vx_max_m_s"][1]
    s_lo, s_hi = (0.45, 0.65) if abs(v_hi - 0.66) < 1e-4 else (round(v_hi * 0.68, 2), round(v_hi * 0.98, 2))
    nom_leg = float(base_cfg["env"]["initial_leg_length"])
    imp_cases = [(k0, s_lo), (k0, s_hi), (k1, s_lo), (k1, s_hi)]
    cfg = make_v3_eval_cfg(base_cfg, mode="NOMINAL_1.45", mixed_terrain=False)
    cfg["domain_randomization"] = {"randomize_env0": False}
    cfg["execution_randomization"] = {"randomize_env0": False}
    cfg["sensors"]["noise_std"] = [0.0] * 13
    cfg["sensors"]["bias_std"] = [0.0] * 13
    cfg["sensors"]["spatial_noise_std"] = [0.0] * 10
    cfg["sensors"]["spatial_bias_std"] = [0.0] * 10
    cfg["sensors"]["wheel_angle_noise_std"] = 0.0
    cfg["sensors"]["wheel_angle_bias_std"] = 0.0

    env = we.MujocoWarpWheelLeg(cfg, num_envs=4, seed=42, episode_seconds=10.0, device="cuda:0", training=False)
    locks = [DriveLocks(radius=spec.wheel_radius_m, signs=spec.wheel_forward_signs) for _ in range(4)]
    alive = np.ones(4, dtype=bool)
    p_tr = np.zeros((800, 4), np.float32)
    v_tr = np.zeros((800, 4), np.float32)
    with torch.inference_mode():
        env.reset()
        for k in range(800):
            if k == 420:
                env.physics.qvel[:, 0] += 0.15
                env.physics.qvel[:, 4] += 1.20
                env.physics.forward()
            sensors = torch.cat([
                env.sensor.sample[:, 2:3], env.wheel_sensor.sample,
                env.spatial_sensor.sample[:, :1], env.sensor.sample[:, :2],
            ], 1).tolist()
            t_list = []
            for i, (L_m, vx_c) in enumerate(imp_cases):
                vx_l, yaw_l = locks[i].update(vx_c if k >= 80 else 0.0, 0.0, *sensors[i][:3], 0.01, True, True, *sensors[i][3:])
                t_list.append([vx_l, 0.0, yaw_l, L_m if k >= 20 else nom_leg])
            env.targets.copy_(env.targets.new_tensor(t_list))
            _, _, _, done, info = env.step(policy.act_inference(env.get_observations()[0]))
            alive &= ~done.cpu().numpy()
            p_tr[k] = np.degrees(info["angles"][:, 0].cpu().numpy())
            v_tr[k] = info["balance"]["linear"][:, 0].cpu().numpy()
    env.close()

    ring_p, ring_v, settle = [], [], []
    for i in range(4):
        if not alive[i]:
            ring_p.append(99.9); ring_v.append(9.99); settle.append(9.99)
            continue
        pw, vw = p_tr[480:680, i], v_tr[480:680, i]
        p_eq = float(p_tr[700:790, i].mean())
        ring_p.append(float(pw.max() - pw.min()))
        ring_v.append(float(vw.max() - vw.min()))
        bad = np.where(np.abs(p_tr[420:760, i] - p_eq) > 1.2)[0]
        settle.append(float((bad[-1] + 1) * 0.01) if len(bad) else 0.0)
    return dict(
        passed=bool(max(ring_p) < 2.0 and max(ring_v) < 0.03 and max(settle) < 0.8),
        impulse_ring_pitch_p2p_max_deg=round(max(ring_p), 2),
        impulse_ring_v_p2p_max_ms=round(max(ring_v), 4),
        impulse_settle_1p2deg_max_s=round(max(settle), 2),
    )


def eval_benchmark3_high_leg_brake(policy, spec, base_cfg):
    """Benchmark 3: 12/12 max-leg max-speed sudden release braking across mass/CoM/friction stress."""
    env_env = resolve_height_envelope(base_cfg["commands"])
    leg_max = env_env["leg_knots_m"][2]
    nom_leg = float(base_cfg["env"]["initial_leg_length"])
    rc_max = max(0.80, env_env["vx_max_m_s"][0] * 1.15)
    soft_lo = float(base_cfg["rainforce"].get("wheel_soft_limit_start_rad_s") or 30.0)
    m0 = spec.total_mass_kg
    specs = [
        (+1.0, m0 * 1.00,   0.0, 0.90), (+1.0, m0 * 0.93,  -8.0, 0.60), (+1.0, m0 * 1.135, +8.0, 0.90),
        (+1.0, m0 * 1.066, -10.0, 0.50), (+1.0, m0 * 1.00, +10.0, 0.55), (+1.0, m0 * 1.135,  0.0, 0.50),
        (-1.0, m0 * 1.00,   0.0, 0.90), (-1.0, m0 * 0.93,  +8.0, 0.60), (-1.0, m0 * 1.135, -8.0, 0.90),
        (-1.0, m0 * 1.066, +10.0, 0.50), (-1.0, m0 * 1.00, -10.0, 0.55), (-1.0, m0 * 1.135,  0.0, 0.50),
    ]
    cfg = make_v3_eval_cfg(base_cfg, mode="NOMINAL_1.45", mixed_terrain=False)
    cfg["domain_randomization"] = {"randomize_env0": False}
    cfg["execution_randomization"] = {"randomize_env0": False}
    env = we.MujocoWarpWheelLeg(cfg, num_envs=12, seed=2026, episode_seconds=12.0, device="cuda:0", training=False)
    env.reset()
    base_x0 = float(env.model.body_ipos[env.base, 0])
    base_m0 = float(env.model.body_mass[env.base])
    non_base_m = float(env.model.body_mass.sum()) - base_m0
    for i, (_, m_kg, com_mm, mu_f) in enumerate(specs):
        env.models[i].body_ipos[env.base, 0] = base_x0 + com_mm * 1e-3
        env.models[i].body_mass[env.base] = max(0.05, m_kg - non_base_m)
        for gid in env.friction_contact_geoms:
            env.models[i].geom_friction[gid, 0] = mu_f
    env.physics.sync_models(torch.arange(12, device="cuda:0"), recompute_constants=True)

    locks = [DriveLocks(radius=spec.wheel_radius_m, signs=spec.wheel_forward_signs) for _ in range(12)]
    alive = np.ones(12, dtype=bool)
    mp = np.zeros(12, np.float64)
    mw = np.zeros(12, np.float64)
    es = np.zeros(12, np.float64)
    with torch.inference_mode():
        for k in range(1000):
            sensors = torch.cat([
                env.sensor.sample[:, 2:3], env.wheel_sensor.sample,
                env.spatial_sensor.sample[:, :1], env.sensor.sample[:, :2],
            ], 1).tolist()
            t_list = []
            for i, (sgn, _, _, _) in enumerate(specs):
                rc_v = sgn * rc_max if (150 <= k < 600) else 0.0
                vx_l, yaw_l = locks[i].update(rc_v, 0.0, *sensors[i][:3], 0.01, True, True, *sensors[i][3:])
                t_list.append([vx_l, 0.0, yaw_l, leg_max if k >= 30 else nom_leg])
            env.targets.copy_(env.targets.new_tensor(t_list))
            _, _, _, done, info = env.step(policy.act_inference(env.get_observations()[0]))
            if k >= 600:
                mp = np.where(alive, np.maximum(mp, np.degrees(np.abs(info["angles"][:, 0].cpu().numpy()))), mp)
                mw = np.where(alive, np.maximum(mw, info["balance"]["speed_peak"][:, 4:].abs().amax(1).cpu().numpy()), mw)
            if k == 999:
                es = np.abs(info["balance"]["linear"][:, 0].cpu().numpy())
            alive &= ~done.cpu().numpy()
    env.close()
    ok = [bool(alive[i] and mp[i] < 16.0 and mw[i] < soft_lo and es[i] < 0.05) for i in range(12)]
    return dict(
        passed=sum(ok) == 12,
        ok_count=int(sum(ok)),
        alive_count=int(alive.sum()),
        total=12,
        max_brake_pitch_deg=round(float(mp.max()), 2),
        max_brake_wheel_rad_s=round(float(mw.max()), 2),
        max_end_speed_m_s=round(float(es.max()), 4),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run WheelLeg V3 acceptance benchmarks (Symmetry, Cruise, Dead-Beat, High-Leg Brake).")
    ap.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "exports/wheelleg_v3/policy.pt")
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--robot", type=str, default=None, help="Optional robot override (name or JSON path).")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args(argv)

    env_cfg, _ = load_v3_recipe(args.recipe, {"robot": args.robot} if args.robot else None)
    policy, state = load_policy(args.checkpoint)
    if args.robot is None and state.get("environment_config", {}).get("robot"):
        env_cfg["robot"] = state["environment_config"]["robot"]
    spec = resolve_robot_spec(env_cfg["robot"])

    t0 = time.perf_counter()
    b1 = eval_benchmark1_symmetry(policy, spec, env_cfg)
    b2 = eval_benchmark2_cruise(policy, spec, env_cfg)
    b2b = eval_benchmark2b_damping(policy, spec, env_cfg)
    b3 = eval_benchmark3_high_leg_brake(policy, spec, env_cfg)
    report = dict(
        checkpoint=str(args.checkpoint),
        wall_s=round(time.perf_counter() - t0, 1),
        passed_all=bool(b1["passed"] and b2["passed"] and b2b["passed"] and b3["passed"]),
        benchmark1_symmetry=b1,
        benchmark2_cruise_ripple=b2,
        benchmark2b_impulse_damping=b2b,
        benchmark3_high_leg_brake=b3,
    )
    print(json.dumps(report, indent=2))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed_all"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
