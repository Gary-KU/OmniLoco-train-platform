"""Run non-RL classical controllers (e.g. Gary-KU/mylegwheel LQR + VMC) in MuJoCo or Isaac Gym.

No RL policy checkpoint or training is required. Uses the shared CAD URDF,
RobotSpec, sensor noise/delay model, and ExecutionChain registry.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mujoco", "mujoco_warp", "isaacgym"], default="isaacgym")
    parser.add_argument(
        "--robot",
        default="wheelleg",
        help="Robot name under configs/<robot>/ or path to robot.json (default: wheelleg)",
    )
    parser.add_argument(
        "--controller",
        default="lqr",
        help="Classical controller name under configs/<robot>/ or JSON path (default: lqr)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=float, default=0.09)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--speed", type=float, default=0.0, help="Fixed forward speed command (m/s)")
    parser.add_argument("--yaw-rate", type=float, default=0.0, help="Fixed yaw rate command (rad/s)")
    parser.add_argument("--terrain", choices=("flat", "wave", "ramp"), default="flat")
    parser.add_argument("--wave-height", type=float, default=0.005)
    parser.add_argument("--wave-length", type=float, default=0.4)
    parser.add_argument("--ramp-height", type=float, default=0.01)
    parser.add_argument("--viewer", action="store_true", help="Launch MuJoCo GLFW interactive viewer")
    parser.add_argument("--fps", type=float, default=120.0, help="Target MuJoCo viewer FPS (0=uncapped, default: 120)")
    parser.add_argument("--no-keyboard", action="store_true", help="Disable keyboard driving in viewer")
    parser.add_argument(
        "--clean-sensors",
        action="store_true",
        help="Zero out IMU/encoder noise and bias for idealized LQR tuning",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted config override onto env config, e.g. execution.leg_scale=1.2",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "logs/lqr/report.json",
    )
    args = parser.parse_args()

    if args.seconds <= 0 or not math.isfinite(args.seconds):
        parser.error("--seconds must be positive and finite")
    if args.num_envs < 1:
        parser.error("--num-envs must be >= 1")
    if args.viewer and args.backend != "mujoco":
        parser.error("--viewer is only supported with --backend mujoco")

    if args.backend == "isaacgym":
        import isaacgym  # noqa: F401
    import torch

    from wheelleg.backends import make_environment
    from wheelleg.config import apply_dotted_overrides, standing_config

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    env_cfg = standing_config(
        height=args.height,
        robot=args.robot,
        controller=args.controller,
    )
    if args.clean_sensors:
        env_cfg["sensors"]["noise_std"] = [0.0] * 13
        env_cfg["sensors"]["bias_std"] = [0.0] * 13
        env_cfg["sensors"]["wheel_angle_noise_std"] = 0.0
        env_cfg["sensors"]["wheel_angle_bias_std"] = 0.0
        env_cfg["sensors"]["delay_steps"] = 0
    if args.override:
        env_cfg = apply_dotted_overrides(env_cfg, args.override)

    env = make_environment(
        args.backend,
        env_cfg,
        num_envs=args.num_envs,
        seed=args.seed,
        device=args.device,
        episode_seconds=args.seconds + 1.0,
        robot=env_cfg.get("robot"),
        terrain=args.terrain,
        wave_height=args.wave_height,
        wave_length=args.wave_length,
        ramp_height=args.ramp_height,
        training=False,
    )

    viewer = None
    keyboard = None
    if args.viewer:
        from wheelleg.backends.mujoco.keyboard import KeyboardCommands, KeyboardViewer

        viewer = KeyboardViewer(env.model, env.data[0], fps=args.fps)
        if not args.no_keyboard:
            keyboard = KeyboardCommands(initial_height=args.height)
            print(
                "LQR 键盘演示：方向键驾驶，Q/E 缩腿/伸腿，空格停车，R 重置，离开窗口自动零速。",
                flush=True,
            )

    zero_actions = torch.zeros(args.num_envs, 6, device=env.device)
    total_steps = round(args.seconds / env.dt)
    tilt_peak = 0.0
    drift_peak = 0.0
    closure_peak = 0.0
    leg_err_sq_sum = 0.0
    failures = 0
    completed = 0
    start_pos = None
    wall_start = time.perf_counter()

    poll_stride = max(1, round((1.0 / max(args.fps, 60.0)) / env.dt)) if args.fps > 0 else 1
    cached_keys, cached_focused = set(), True

    try:
        with torch.inference_mode():
            for step in range(total_steps):
                if viewer is not None:
                    if step % poll_stride == 0:
                        if not viewer.is_running():
                            break
                        cached_keys, cached_focused = viewer.keys()
                if keyboard is not None:
                    command, reset = keyboard.update(cached_keys, env.dt, cached_focused)
                    if reset:
                        env.reset()
                        start_pos = None
                    env.targets[0] = torch.tensor(command, dtype=torch.float32)
                else:
                    if step * env.dt >= 2.0:
                        if args.backend == "mujoco":
                            env.targets[:, 0] = args.speed
                            env.targets[:, 2] = args.yaw_rate
                            env.targets[:, 3] = args.height
                        else:
                            env.command_targets[:, 0] = args.speed
                            env.command_targets[:, 2] = args.yaw_rate
                            env.command_targets[:, 3] = args.height

                _, _, _, done, info = env.step(zero_actions)
                bal = info["balance"]
                if start_pos is None:
                    start_pos = bal["position"].clone()
                tilt_peak = max(tilt_peak, float(bal["angles"].abs().max().item()))
                drift_peak = max(
                    drift_peak,
                    float((bal["position"] - start_pos).norm(dim=-1).max().item()),
                )
                closure_peak = max(closure_peak, float(bal["loop_error"].max().item()))
                leg_err_sq_sum += float(
                    (bal["legs"] - args.height).square().mean().item()
                )
                failures += int(info["physical_failures"].sum().item())
                completed = step + 1

                if keyboard is not None and bool(done.any()):
                    keyboard.height = args.height
                    start_pos = None
                if viewer is not None:
                    viewer.sync(env.targets[0].tolist())
                    ahead = completed * env.dt - (time.perf_counter() - wall_start)
                    if ahead > 0.001:
                        time.sleep(ahead)

        report = {
            "controller": env_cfg.get("execution", {}).get("type", args.controller),
            "backend": args.backend,
            "robot": env_cfg.get("robot", args.robot),
            "terrain": args.terrain,
            "seconds": completed * env.dt,
            "height_target_m": args.height,
            "speed_target_m_s": args.speed,
            "yaw_rate_target_rad_s": args.yaw_rate,
            "clean_sensors": args.clean_sensors,
            "failures": failures,
            "tilt_peak_rad": tilt_peak,
            "drift_xy_peak_m": drift_peak,
            "closure_peak_m": closure_peak,
            "leg_length_rms_m": math.sqrt(leg_err_sq_sum / max(1, completed)),
        }
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


if __name__ == "__main__":
    main()
