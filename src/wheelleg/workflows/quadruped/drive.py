"""Interactive 3D MuJoCo keyboard drive & headless verification for any N-DOF quadruped checkpoint.

Controls (in 3D viewer):
    W / S : Forward / reverse velocity
    A / D : Strafe left / right
    Q / E : Turn left / right (yaw rate)
    Space : Stop (zero velocity command)
    R     : Reset robot pose

Usage:
    ./manage.sh drive-quadruped --checkpoint <model.pt>
    ./manage.sh drive-quadruped --checkpoint <model.pt> --check-only --seconds 5
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from wheelleg import REPO_ROOT
from wheelleg.backends.mujoco.quadruped_env import load_articulated_mjmodel
from wheelleg.backends.mujoco.warp_physics import inverse_rotate_wxyz, pitch_roll_wxyz
from wheelleg.core.control.joint_mit import JointMITExecution
from wheelleg.core.model.articulated_spec import resolve_articulated_spec
from wheelleg.learning.policy import make_policy


def run_quadruped_drive(
    ckpt_path: Path | None,
    *,
    robot_ref: str | None = None,
    seconds: float = 5.0,
    check_only: bool = False,
    cmd_vx: float = 0.6,
    cmd_vy: float = 0.0,
    cmd_yaw: float = 0.0,
):
    if ckpt_path is not None:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ec = state["environment_config"]
        tc = state["training_config"]["policy"]
        robot = resolve_articulated_spec(robot_ref if robot_ref is not None else ec.get("robot"))
        n = robot.num_actions
        hist = int(ec.get("history_frames", 1))
        frame_dim = 9 + 3 * n
        obs_dim = frame_dim * hist
        critic_dim = int(state.get("num_privileged_obs", obs_dim + 3 + robot.num_feet + 1))
        policy = make_policy(obs_dim, n, "cpu", tc, num_critic_obs=critic_dim)
        policy.load_state_dict(state["model_state_dict"], strict=True)
        policy.eval()
    else:
        ec = json.loads((REPO_ROOT / "configs/experiments/quadruped_12dof.json").read_text())["env"]
        robot = resolve_articulated_spec(robot_ref if robot_ref is not None else ec.get("robot"))
        n = robot.num_actions
        hist = int(ec.get("history_frames", 3))
        frame_dim = 9 + 3 * n
        policy = None

    model = load_articulated_mjmodel(robot)
    data = mujoco.MjData(model)
    physics_dt = float(model.opt.timestep)
    decimation = int(ec.get("decimation", 10))
    dt = physics_dt * decimation

    qi = np.array([model.joint(j).qposadr[0] for j in robot.active_joints], dtype=np.int64)
    vi = np.array([model.joint(j).dofadr[0] for j in robot.active_joints], dtype=np.int64)
    base_id = model.body(robot.root_body).id
    def_q = torch.tensor(robot.default_joint_pos, dtype=torch.float32)

    execution = JointMITExecution(1, physics_dt, robot, config=ec.get("actuator"), device="cpu", seed=42)
    s_cfg = ec.get("sensors") or {}
    obs_scales = s_cfg.get("obs_scales") or {}
    gyro_tau = float(s_cfg.get("gyro_lpf_tau_s", 0.0))
    gyro_alpha = (1.0 - math.exp(-physics_dt / gyro_tau)) if gyro_tau > 1e-6 else 1.0
    clip_obs = float(s_cfg.get("clip_observations", 100.0))
    clip_act = float((ec.get("actuator") or {}).get("action_clip", 10.0))

    cmd = np.array([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float32)
    state_box = {"reset": False, "quit": False}

    def reset_sim():
        mujoco.mj_resetData(model, data)
        data.qpos[2] = float(robot.nominal_base_height_m) + 0.015
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[qi] = robot.default_joint_pos
        mujoco.mj_forward(model, data)
        execution.reset(randomize=False)

    reset_sim()
    gyro_filt = np.zeros(3, dtype=np.float32)
    prev_act = torch.zeros(1, n, dtype=torch.float32)
    obs_hist = None
    world_down = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32)

    def build_obs():
        nonlocal obs_hist
        quat = torch.tensor(data.xquat[base_id][None], dtype=torch.float32)
        proj_g = inverse_rotate_wxyz(quat, world_down)[0]
        q = torch.tensor(data.qpos[qi], dtype=torch.float32)
        dq = torch.tensor(data.qvel[vi], dtype=torch.float32)
        f = torch.cat([
            torch.tensor(gyro_filt, dtype=torch.float32) * float(obs_scales.get("gyro", 0.25)),
            proj_g,
            torch.tensor([
                cmd[0] * float(obs_scales.get("cmd_vx", 2.0)),
                cmd[1] * float(obs_scales.get("cmd_vy", 2.0)),
                cmd[2] * float(obs_scales.get("cmd_yaw", 0.25)),
            ], dtype=torch.float32),
            (q - def_q) * float(obs_scales.get("dof_pos", 1.0)),
            dq * float(obs_scales.get("dof_vel", 0.05)),
            prev_act[0],
        ]).clamp(-clip_obs, clip_obs)
        if obs_hist is None:
            obs_hist = f.repeat(hist).unsqueeze(0)
        elif hist > 1:
            obs_hist = torch.cat([obs_hist[:, frame_dim:], f.unsqueeze(0)], dim=1)
        else:
            obs_hist = f.unsqueeze(0)
        return obs_hist

    def step_once():
        nonlocal prev_act, gyro_filt
        obs = build_obs()
        with torch.inference_mode():
            act = policy.act_inference(obs) if policy is not None else torch.zeros(1, n)
        prev_act = act.clamp(-clip_act, clip_act)
        execution.set_actions(prev_act)
        for _ in range(decimation):
            q = torch.tensor(data.qpos[qi][None], dtype=torch.float32)
            dq = torch.tensor(data.qvel[vi][None], dtype=torch.float32)
            tau = execution.step_substep(q, dq)[0].numpy()
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[vi] = tau
            mujoco.mj_step(model, data)
            body_ang = data.qvel[3:6].astype(np.float32)
            gyro_filt += gyro_alpha * (body_ang - gyro_filt)

    if check_only:
        steps = max(1, int(round(seconds / dt)))
        vx_hist, vy_hist, yaw_hist, z_hist = [], [], [], []
        alive = True
        for k in range(steps):
            step_once()
            quat = torch.tensor(data.xquat[base_id][None], dtype=torch.float32)
            ang = pitch_roll_wxyz(quat)[0].numpy()
            z = float(data.xpos[base_id, 2])
            if abs(ang[0]) > 1.05 or abs(ang[1]) > 1.05 or z < 0.14:
                alive = False
                break
            vel_local = inverse_rotate_wxyz(quat, torch.tensor(data.qvel[:3][None], dtype=torch.float32))[0].numpy()
            if k >= steps // 3:
                vx_hist.append(float(vel_local[0]))
                vy_hist.append(float(vel_local[1]))
                yaw_hist.append(float(data.qvel[5]))
                z_hist.append(z)
        vx_mean = float(np.mean(vx_hist)) if vx_hist else 0.0
        vy_mean = float(np.mean(vy_hist)) if vy_hist else 0.0
        yaw_mean = float(np.mean(yaw_hist)) if yaw_hist else 0.0
        z_mean = float(np.mean(z_hist)) if z_hist else 0.0
        print(
            f"Quadruped check-only: robot={robot.name} alive={alive} steps={k + 1}/{steps} "
            f"cmd=({cmd[0]:.2f},{cmd[1]:.2f},{cmd[2]:.2f}) "
            f"mean=({vx_mean:.3f},{vy_mean:.3f},{yaw_mean:.3f}) mean_z={z_mean:.3f} m",
            flush=True,
        )
        return alive, vx_mean, z_mean

    from mujoco import viewer as mj_viewer

    def on_key(keycode: int):
        ch = chr(keycode).upper() if 0 <= keycode < 128 else ""
        if ch == "W":
            cmd[0] = min(1.2, cmd[0] + 0.2)
        elif ch == "S":
            cmd[0] = max(-0.8, cmd[0] - 0.2)
        elif ch == "A":
            cmd[1] = min(0.5, cmd[1] + 0.15)
        elif ch == "D":
            cmd[1] = max(-0.5, cmd[1] - 0.15)
        elif ch == "Q":
            cmd[2] = min(1.2, cmd[2] + 0.3)
        elif ch == "E":
            cmd[2] = max(-1.2, cmd[2] - 0.3)
        elif keycode == 32:  # Space
            cmd[:] = 0.0
        elif ch == "R":
            state_box["reset"] = True

    print("Controls: W/S forward/back | A/D strafe | Q/E yaw | Space stop | R reset", flush=True)
    with mj_viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.distance = 1.4
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 135.0
        while viewer.is_running():
            t0 = time.perf_counter()
            if state_box["reset"]:
                reset_sim()
                obs_hist = None
                prev_act.zero_()
                gyro_filt[:] = 0.0
                state_box["reset"] = False
            step_once()
            viewer.cam.lookat[:] = data.xpos[base_id]
            viewer.sync()
            sleep_s = dt - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    return True, 0.0, 0.0


def main(argv=None):
    default_ckpt = REPO_ROOT / "exports/quadruped_dog12/policy.pt"
    ap = argparse.ArgumentParser(description="Interactive 3D MuJoCo preview for N-DOF quadruped policies.")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=default_ckpt if default_ckpt.is_file() else None,
        help="Policy checkpoint (.pt). Pass --pd-only for zero-action PD standing check.",
    )
    ap.add_argument("--pd-only", action="store_true", help="Ignore checkpoint and test pure PD standing.")
    ap.add_argument("--robot", type=str, default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--vx", type=float, default=0.6)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--yaw", type=float, default=0.0)
    args = ap.parse_args(argv)
    alive, _, _ = run_quadruped_drive(
        None if args.pd_only else args.checkpoint,
        robot_ref=args.robot,
        seconds=args.seconds,
        check_only=args.check_only,
        cmd_vx=args.vx,
        cmd_vy=args.vy,
        cmd_yaw=args.yaw,
    )
    if args.check_only and not alive:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
