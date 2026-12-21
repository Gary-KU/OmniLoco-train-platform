"""Real-robot-faithful 3D native MuJoCo keyboard preview for WheelLeg V3 (1.45 kg, 1 kHz inner loop).

Usage:
    ./manage.sh drive
    ./manage.sh drive --mass-kg 1.45 --up-mm 10 --down-mm 20 --edge-angle 0
    ./manage.sh drive --checkpoint <model.pt> --up-mm 0 --down-mm 15
"""
import copy as _copy
import os
from pathlib import Path
import sys
import time
import mujoco
import numpy as np
import torch

from omniloco import REPO_ROOT
from omniloco.core.model.robot_spec import resolve_robot_spec
import xml.etree.ElementTree as ET


def main(argv=None):
    os.chdir(REPO_ROOT)
    os.environ.pop("WL_MIX350", None)
    os.environ.pop("WL_MIXED_TERRAIN", None)

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    mass_kg = None
    robot_override = None
    disp_up_mm = 10
    disp_down_mm = 20
    ckpt_override = None
    clean_argv = []
    i = 0
    while i < len(raw_argv):
        if raw_argv[i] == "--mass-kg" and i + 1 < len(raw_argv):
            mass_kg = float(raw_argv[i + 1]); i += 2
        elif raw_argv[i].startswith("--mass-kg="):
            mass_kg = float(raw_argv[i].split("=", 1)[1]); i += 1
        elif raw_argv[i] == "--robot" and i + 1 < len(raw_argv):
            robot_override = raw_argv[i + 1]; i += 2
        elif raw_argv[i].startswith("--robot="):
            robot_override = raw_argv[i].split("=", 1)[1]; i += 1
        elif raw_argv[i] == "--up-mm" and i + 1 < len(raw_argv):
            disp_up_mm = int(raw_argv[i + 1]); clean_argv.extend(["--up-mm", raw_argv[i + 1]]); i += 2
        elif raw_argv[i].startswith("--up-mm="):
            disp_up_mm = int(raw_argv[i].split("=", 1)[1]); clean_argv.append(raw_argv[i]); i += 1
        elif raw_argv[i] == "--down-mm" and i + 1 < len(raw_argv):
            disp_down_mm = int(raw_argv[i + 1]); clean_argv.extend(["--down-mm", raw_argv[i + 1]]); i += 2
        elif raw_argv[i].startswith("--down-mm="):
            disp_down_mm = int(raw_argv[i].split("=", 1)[1]); clean_argv.append(raw_argv[i]); i += 1
        elif raw_argv[i] == "--checkpoint" and i + 1 < len(raw_argv):
            ckpt_override = raw_argv[i + 1]; i += 2
        elif raw_argv[i].startswith("--checkpoint="):
            ckpt_override = raw_argv[i].split("=", 1)[1]; i += 1
        else:
            clean_argv.append(raw_argv[i]); i += 1

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import drive_single
    import drive_com12
    import drive_2460

    class SingleWorld1kHzV3(drive_single.SingleWorld):
        """Pure 1 kHz H7 inner loop + HeightAdaptiveSlew, zero ad-hoc reflexes."""

        def __init__(self, e):
            assert not e.training and e.num_envs == 1 and e.spatial
            assert (e.substeps, e.feedback_substeps) == (100, 10) and e.substeps_per_exec in (10, 20)
            if (
                not e.c.get("policy_only_wheels") or e.parking_pitch_trim or e.drive_velocity_reference
                or e.release_signal_observation or e._segment_heading is not None or e._segment_position is not None
            ):
                raise ValueError("Unsupported outer loop in native preview. Use --preview warp.")
            self.e = e
            self._exec_every = e.substeps_per_exec // e.feedback_substeps
            self.m = _copy.copy(e.model)
            if not isinstance(e.models[0], mujoco.MjModel):
                for fld in ("body_mass", "body_ipos", "body_inertia", "dof_frictionloss", "geom_friction"):
                    if hasattr(e.models[0], fld):
                        getattr(self.m, fld)[:] = getattr(e.models[0], fld)
                mujoco.mj_setConst(self.m, mujoco.MjData(self.m))
                e.models[0] = self.m
            else:
                self.m = e.models[0]
            self.d = mujoco.MjData(self.m)
            self.fields = ["qpos", "qvel", "xpos", "xquat", "cvel", "subtree_com", "site_xpos"]
            size = sum(getattr(self.d, n).size for n in self.fields)
            self.cpu = torch.empty(size, dtype=torch.float32, pin_memory=True)
            self.state = self.cpu.to(e.device)
            self.parts = []
            idx = 0
            for name in self.fields:
                src = getattr(self.d, name)
                self.parts.append((self.cpu.numpy()[idx : idx + src.size].reshape(src.shape), src))
                idx += src.size
            self.tau = torch.empty((10, 6), device=e.device)
            self.host_tau = torch.empty((10, 6), pin_memory=True)
            self.rates = np.empty((101, 6), np.float32)
            self.graphs = []
            self.history = torch.empty((100, 6), device=e.device)
            self.velocity = torch.empty((101, 6), device=e.device)
            with e.physics._stream_scope():
                for k in range(11):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=e.physics.torch_stream):
                        self.block(k)
                    self.graphs.append(graph)
            e._execution_graph = self
            e.physics.metadata.update(backend="native_preview_1khz_v3", cpu_step_fallback=True)
            self.reset()

        def reset(self):
            if getattr(self.e, "v3_slew", None) is not None:
                self.e.v3_slew.reset()
            return super().reset()

        def block(self, k):
            e = self.e
            if k:
                idx = 0
                for name in self.fields:
                    dst = getattr(e.physics, name)
                    dst.copy_(self.state[idx : idx + dst.numel()].view_as(dst))
                    idx += dst.numel()
                q, v = e.joints()
                e.execution.capture_feedback(q, v, e.truth())
                e.sensor.advance(e.execution.feedback_sensors, e._sensor_noise[k - 1])
                e.spatial_sensor.advance(e._spatial_auxiliary(), e._spatial_noise[k - 1])
            if k == 10:
                e.last_speed_peak.copy_(self.velocity[:-1].abs().amax(0, keepdim=True))
                e.last_torque_peak.copy_(self.history.abs().amax(0, keepdim=True))
                e.last_regen_j.copy_((-self.history * self.velocity[:-1]).clamp_min(0).sum(0, keepdim=True) * e.physics_dt)
                return
            if k % self._exec_every == 0:
                e.execution.prepare(
                    e.actions, e.sensor.sample, e.execution.feedback_q, e.execution.feedback_v,
                    e.c, e.budget >= e.robot.hip_peak_duration_s, e.targets, e.commands,
                )
            for j in range(10):
                t_idx = k * 10 + j
                tau = e.execution.apply_substep(e.budget >= e.robot.hip_peak_duration_s)
                self.tau[j].copy_(tau[0])
                self.history[t_idx].copy_(tau[0])
                est = e.execution.applied_iq[:, :4] * e.execution.contract.config.hip_kt_nm_a
                e.budget += (est.abs() > e.robot.hip_continuous_nm) * e.physics_dt
                e._current_samples[:, t_idx].copy_(e.execution.applied_iq)
                e._wheel_samples[:, t_idx].copy_(self.velocity[t_idx, 4:] * e._wheel_signs)
                if j < 9:
                    e.execution.capture_feedback()

        def drive_step(self, actions):
            e = self.e
            e.raw_actions.copy_(actions.detach())
            e.actions.copy_(e._clip_actions(actions.detach()))
            e._sensor_noise.copy_(e.sensor.sample_noise(e.feedback_samples_per_policy))
            e._spatial_noise.copy_(e.spatial_sensor.sample_noise(e.feedback_samples_per_policy))
            self.replay()
            if getattr(e, "v3_slew", None) is not None:
                e.v3_slew.stop_mask = (
                    torch.tensor([True], device=e.device) if getattr(e.preview_slew, "stop", False) else None
                )
                e.commands.copy_(e.v3_slew.step(e.commands, e.targets, e.dt))
            else:
                lim = e.config["commands"]
                e.commands.copy_(e.preview_slew(
                    e.commands, e.targets, e.dt, lim.get("linear_acceleration", 0.38),
                    lim.get("yaw_acceleration", 3.5), lim.get("leg_length_rate", 0.01),
                    linear_stop_with_yaw=lim.get("linear_stop_with_yaw", True),
                    linear_stop_deceleration=lim.get("linear_stop_deceleration"),
                    reverse_stop_deceleration=lim.get("reverse_stop_deceleration"),
                ))
            e.observe()
            angles, vel = e.physical()
            finite = (
                torch.isfinite(e.physics.qpos).all(-1) & torch.isfinite(e.physics.qvel).all(-1)
                & torch.isfinite(angles).all(-1)
            )
            tilt = 0.35 if e.config.get("balance_training") else 0.7
            reasons = dict(
                pitch=angles[:, 0].abs() > e.config.get("termination_pitch_rad", tilt),
                roll=angles[:, 1].abs() > e.config.get("termination_roll_rad", tilt),
                nonfinite=~finite,
                execution_guard=e.execution.guard_mask != 0,
            )
            if hasattr(e.physics, "closure_failure"):
                reasons["loop_closure"] = e.physics.closure_failure()
            e.episode_length_buf += 1
            timeout = e.episode_length_buf >= e.max_episode_length
            info = dict(
                termination_reasons=reasons,
                time_outs=timeout,
                balance=dict(linear=vel[:, 3:], angular=vel[:, :3], angles=angles),
                rainforce=dict(
                    forward_wheel_substeps_rad_s=e._wheel_samples,
                    hip_overload_ms=e.execution.contract.hip_overload_ms,
                ),
            )
            return timeout | torch.stack(list(reasons.values())).any(0), info

    model = Path(ckpt_override) if ckpt_override else (REPO_ROOT / "exports/wheelleg_v3/policy.pt")
    if not model.is_file():
        raise FileNotFoundError(f"Missing WheelLeg V3 policy checkpoint: {model}")

    def _compute_mass_scale(robot_ref, target_mass_kg):
        spec = resolve_robot_spec(robot_ref)
        if target_mass_kg is None:
            return spec.total_mass_kg, 1.0
        urdf_root = ET.parse(spec.urdf_path).getroot()
        base_mass = next(
            float(link.find("inertial/mass").get("value"))
            for link in urdf_root.findall("link")
            if link.get("name") == spec.root_body and link.find("inertial/mass") is not None
        )
        return target_mass_kg, max(0.1, (base_mass + (target_mass_kg - spec.total_mass_kg)) / base_mass)

    orig_make_env = drive_com12.make_environment
    disp_mass_kg = [mass_kg if mass_kg is not None else 1.454]

    def v3_env(backend, config, *args, **kwargs):
        robot_ref = robot_override or config.get("robot") or str(REPO_ROOT / "configs/wheelleg/robot.json")
        config["robot"] = robot_ref
        actual_mass, mass_scale = _compute_mass_scale(robot_ref, mass_kg)
        disp_mass_kg[0] = actual_mass
        config["mixed_terrain"] = False
        config["domain_randomization"] = {
            **(config.get("domain_randomization") or {}),
            "base_com_x_range_m": [0.0, 0.0],
            "base_mass_scale_range": [mass_scale, mass_scale],
            "randomize_env0": True,
        }
        config["commands"]["v3_envelope"] = True
        config["sensors"].pop("sample_delay_range_ms", None)
        config["sensors"].setdefault("sample_delay_ms", 2)
        config["motor_model"] = {
            "hip_tau_s": float((config.get("motor_model") or {}).get("hip_tau_s", 0.0015)),
            "wheel_tau_s": float((config.get("motor_model") or {}).get("wheel_tau_s", 0.0015)),
            "exec_delay_steps": int((config.get("motor_model") or {}).get("exec_delay_steps", 1)),
        }
        config["damping_experiment"] = dict(config.get("damping_experiment") or {}, zero_friction_fraction=0.0)
        return orig_make_env(backend, config, *args, **kwargs)

    class TimedPlayback(drive_2460.drive.Playback):
        poses = 0

        def add(self, stamp, pose, reset):
            if pose is not None:
                TimedPlayback.poses += 1
            return super().add(stamp, pose, reset)

    class TimedViewer(drive_2460.drive.KeyboardViewer):
        last = None
        frames = poses = 0
        rates = f"WheelLeg V3 ({disp_mass_kg[0]:.2f}kg, Up {disp_up_mm}mm -> Down {disp_down_mm}mm) | Measuring..."

        def sync(self, command=None, *, hud=""):
            now = time.perf_counter()
            if self.last is None:
                self.last = now
            elapsed = now - self.last
            if elapsed >= 1.0:
                hz = (TimedPlayback.poses - self.poses) / elapsed
                self.rates = f"WheelLeg V3 {disp_mass_kg[0]:.2f}kg | Up {disp_up_mm}mm -> Down {disp_down_mm}mm | SIM {hz / 100:.2f}x ({hz:.0f} Hz) | {self.frames / elapsed:.0f} fps"
                self.poses, self.frames, self.last = TimedPlayback.poses, 0, now
            rendered = super().sync(command, hud=self.rates + "\n" + hud)
            self.frames += int(bool(rendered))
            return rendered

    drive_com12.SingleWorld = SingleWorld1kHzV3
    drive_com12.make_environment = v3_env
    drive_2460.drive.Playback = TimedPlayback
    drive_2460.drive.KeyboardViewer = TimedViewer

    sys.argv[1:] = [
        "--preview", "native",
        "--fps", "120",
        "--stall-guard",
        "--coupled-yaw",
        "--speed", "0.45",
        "--turn-speed", "1.5",
        "--accel", "0.38",
        "--stop-decel", "0.50",
        "--up-mm", "10",
        "--down-mm", "20",
        "--edge-angle", "0",
        "--seed", "42",
        *clean_argv,
        "--max-leg-mm", "105",
        "--reset-pitch-deg", "90",
        "--reset-roll-deg", "90",
        "--checkpoint", str(model),
    ]
    drive_2460.main(h2955=True)


if __name__ == "__main__":
    main()
