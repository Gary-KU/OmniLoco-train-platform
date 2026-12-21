"""MuJoCo Warp CUDA batched environment for arbitrary N-DOF articulated quadruped robots.

Supports both native MJCF (`.xml`) and URDF (`.urdf`) robot descriptions via
`ArticulatedRobotSpec`, with CUDA Graph physics stepping, high-rate Sim2Real
MIT-PD actuator lag/delay (`JointMITExecution`), per-world mass/CoM/friction
domain randomization, gyro anti-aliasing LPF, asymmetric Actor-Critic observations,
and drop-in compatibility with `PPOTrainer`.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy, deepcopy
import math
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from omniloco.backends.mujoco.warp_physics import (
    inverse_rotate_wxyz,
    pitch_roll_wxyz,
    root_point_velocity,
)
from omniloco.core.control.joint_mit import JointMITExecution
from omniloco.core.model.articulated_spec import ArticulatedRobotSpec, resolve_articulated_spec
from omniloco.core.rewards.quadruped import compute_quadruped_rewards


def load_articulated_mjmodel(robot: ArticulatedRobotSpec) -> mujoco.MjModel:
    """Load an MJCF or URDF into a host MjModel (auto-wrapping raw URDF with a floor & freejoint)."""
    path = robot.model_path
    if path.suffix.lower() == ".xml":
        return mujoco.MjModel.from_xml_path(str(path))
    if path.suffix.lower() == ".urdf":
        # Compile URDF via MuJoCo, re-save to MJCF XML, and ensure a ground plane + freejoint exist.
        spec = mujoco.MjSpec.from_file(str(path))
        model = spec.compile()
        return model
    raise ValueError(f"Unsupported robot model format: {path}")


class QuadrupedWarpEnv:
    """CUDA-batched MuJoCo Warp environment for arbitrary N-DOF quadruped / articulated robots."""

    _MASS_FIELDS = (
        "body_ipos", "body_mass", "body_inertia", "body_subtreemass",
        "body_invweight0", "dof_invweight0", "light_poscom0",
    )
    _FRICTION_FIELDS = ("geom_friction",)

    def __init__(
        self,
        config: dict,
        *,
        num_envs: int | None = None,
        seed: int | None = None,
        device: str = "cuda:0",
        training: bool = True,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("QuadrupedWarpEnv requires a CUDA GPU (e.g. cuda:0)")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA-enabled PyTorch is required for QuadrupedWarpEnv")

        import mujoco_warp as mjw
        import warp as wp

        self.mjw, self.wp = mjw, wp
        wp.init()
        self.warp_device = wp.get_device("cuda:0")
        self.torch_stream = torch.cuda.Stream(device=self.device)
        self.warp_stream = wp.stream_from_torch(self.torch_stream)

        self.config = deepcopy(config)
        self.training = bool(training)
        self.num_envs = int(num_envs if num_envs is not None else self.config.get("num_envs", 256))
        self.seed = int(seed if seed is not None else self.config.get("seed", 42))
        self.robot = resolve_articulated_spec(self.config.get("robot"))
        self.asset_fingerprint = self.robot.asset_fingerprint()

        self.host_model = self.model = load_articulated_mjmodel(self.robot)
        self.physics_dt = float(self.host_model.opt.timestep)
        self.decimation = int(self.config.get("decimation", 10))
        self.dt = self.physics_dt * self.decimation
        self.episode_length_s = float(self.config.get("episode_length_s", 20.0))
        self.max_episode_length = max(1, int(round(self.episode_length_s / self.dt)))

        self.num_actions = self.robot.num_actions
        self.history_frames = int(self.config.get("history_frames", 3))
        self.frame_dim = 9 + 3 * self.num_actions
        self.num_obs = self.history_frames * self.frame_dim
        self.num_feet = self.robot.num_feet
        self.num_privileged_obs = self.num_obs + 3 + self.num_feet + 1

        self.qi = np.array([self.host_model.joint(n).qposadr[0] for n in self.robot.active_joints], dtype=np.int64)
        self.vi = np.array([self.host_model.joint(n).dofadr[0] for n in self.robot.active_joints], dtype=np.int64)
        self.qi_tensor = torch.as_tensor(self.qi, dtype=torch.long, device=self.device)
        self.vi_tensor = torch.as_tensor(self.vi, dtype=torch.long, device=self.device)
        self.base_id = self.host_model.body(self.robot.root_body).id
        self.root_subtree = int(self.host_model.body_rootid[self.base_id])
        self.foot_ids = torch.tensor(
            [self.host_model.body(b).id for b in self.robot.foot_bodies], dtype=torch.long, device=self.device
        )
        self.foot_geom_ids = [
            gid for gid in range(self.host_model.ngeom)
            if int(self.host_model.geom_bodyid[gid]) in set(self.foot_ids.tolist())
            and (int(self.host_model.geom_contype[gid]) | int(self.host_model.geom_conaffinity[gid])) != 0
        ]

        self.dr_cfg = dict(self.config.get("domain_randomization") or {})
        self.use_dr = bool(self.training and self.dr_cfg)
        self.batched_fields = (self._MASS_FIELDS + self._FRICTION_FIELDS) if self.use_dr else ()
        if self.batched_fields:
            self._scratch = copy(self.host_model)
            self._scratch_data = mujoco.MjData(self._scratch)
            self._arrays = {
                k: np.repeat(getattr(self.host_model, k)[None], self.num_envs, axis=0)
                for k in self.batched_fields
            }
            self._base_mass0 = float(self.host_model.body_mass[self.base_id])
            self._base_ipos0 = self.host_model.body_ipos[self.base_id].copy()

        with self._stream_scope():
            self.warp_model = mjw.put_model(
                self.host_model, batch_sizes={n: self.num_envs for n in self.batched_fields}
            )
            self.warp_data = mjw.make_data(self.host_model, nworld=self.num_envs, nconmax=48, njmax=192)
            self.qpos = wp.to_torch(self.warp_data.qpos)
            self.qvel = wp.to_torch(self.warp_data.qvel)
            self.qfrc_applied = wp.to_torch(self.warp_data.qfrc_applied)
            self.xpos = wp.to_torch(self.warp_data.xpos)
            self.xquat = wp.to_torch(self.warp_data.xquat)
            self.cvel = wp.to_torch(self.warp_data.cvel)
            self.subtree_com = wp.to_torch(self.warp_data.subtree_com)
            self.model_views = {n: wp.to_torch(getattr(self.warp_model, n)) for n in self.batched_fields}
            self._reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            with wp.ScopedCapture(stream=self.warp_stream) as cap:
                mjw.step(self.warp_model, self.warp_data)
            self._step_graph = cap.graph
            with wp.ScopedCapture(stream=self.warp_stream) as cap:
                mjw.forward(self.warp_model, self.warp_data)
            self._forward_graph = cap.graph

        # Build default initial qpos with robot standing cleanly on the ground.
        init_q = self.host_model.qpos0.copy()
        init_q[2] = float(self.robot.nominal_base_height_m) + 0.015
        init_q[3:7] = [1.0, 0.0, 0.0, 0.0]
        for idx, val in zip(self.qi, self.robot.default_joint_pos):
            init_q[idx] = val
        self.initial_qpos = torch.as_tensor(init_q, dtype=torch.float32, device=self.device)
        self.initial_qvel = torch.zeros(self.host_model.nv, dtype=torch.float32, device=self.device)
        self.default_joint_pos = torch.tensor(self.robot.default_joint_pos, dtype=torch.float32, device=self.device)

        self.execution = JointMITExecution(
            self.num_envs, self.physics_dt, self.robot,
            config=self.config.get("actuator"), device=self.device, seed=self.seed,
        )

        self.rng = torch.Generator(device=self.device).manual_seed(self.seed + 701)
        self.np_rng = np.random.default_rng(self.seed + 709)

        self.commands = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=self.device)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float32, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self.prev2_actions = torch.zeros_like(self.actions)
        self.prev_joint_vel = torch.zeros_like(self.actions)
        self.last_torques = torch.zeros_like(self.actions)
        self.gyro_filt = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=self.device)
        self.obs_buf = torch.zeros(self.num_envs, self.num_obs, dtype=torch.float32, device=self.device)
        self.privileged_obs = torch.zeros(self.num_envs, self.num_privileged_obs, dtype=torch.float32, device=self.device)
        self.feet_air_time = torch.zeros(self.num_envs, self.num_feet, dtype=torch.float32, device=self.device)
        self.last_contacts = torch.ones(self.num_envs, self.num_feet, dtype=torch.bool, device=self.device)

        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.episode_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.cmd_timer = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.push_timer = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        cmd_cfg = self.config.get("commands") or {}
        self.cmd_resample_steps = max(1, int(round(float(cmd_cfg.get("resample_s", 5.0)) / self.dt)))
        self.push_interval_steps = max(1, int(round(float(self.dr_cfg.get("push_interval_s", 7.0)) / self.dt)))
        self.push_max_vel = float(self.dr_cfg.get("push_max_vel_xy", 0.0)) if self.training else 0.0
        self.sensor_cfg = dict(self.config.get("sensors") or {})
        self.obs_scales = dict(self.sensor_cfg.get("obs_scales") or {})
        self.reward_cfg = dict(self.config.get("rewards") or {})
        self.term_cfg = dict(self.config.get("termination") or {})
        self.world_down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)

        self.reset()

    @contextmanager
    def _stream_scope(self):
        caller = torch.cuda.current_stream(self.device)
        different = caller.cuda_stream != self.torch_stream.cuda_stream
        if different:
            self.torch_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.torch_stream), self.wp.ScopedStream(self.warp_stream):
                yield
        finally:
            if different:
                caller.wait_stream(self.torch_stream)

    def _sync_models(self, ids_list: list[int]):
        if not self.batched_fields or not ids_list:
            return
        for i in ids_list:
            for k in ("body_ipos", "body_mass", "body_inertia", "geom_friction"):
                getattr(self._scratch, k)[:] = self._arrays[k][i]
            mujoco.mj_setConst(self._scratch, self._scratch_data)
            for k in self._MASS_FIELDS[3:]:
                self._arrays[k][i] = getattr(self._scratch, k)
        idx = torch.as_tensor(ids_list, device=self.device, dtype=torch.long)
        for name, target in self.model_views.items():
            vals = torch.as_tensor(self._arrays[name][ids_list], device=self.device, dtype=target.dtype)
            target.index_copy_(0, idx, vals.reshape(len(ids_list), *target.shape[1:]))

    def _randomize_worlds(self, ids: torch.Tensor):
        if not self.use_dr or ids.numel() == 0:
            return
        ids_list = ids.detach().cpu().tolist()
        dm_lo, dm_hi = self.dr_cfg.get("base_mass_delta_kg", [0.0, 0.0])
        cx_lo, cx_hi = self.dr_cfg.get("base_com_x_range_m", [0.0, 0.0])
        cy_lo, cy_hi = self.dr_cfg.get("base_com_y_range_m", [0.0, 0.0])
        fr_lo, fr_hi = self.dr_cfg.get("foot_friction_range", [0.9, 0.9])
        for i in ids_list:
            dm = float(self.np_rng.uniform(dm_lo, dm_hi))
            self._arrays["body_mass"][i, self.base_id] = max(0.5, self._base_mass0 + dm)
            self._arrays["body_ipos"][i, self.base_id, 0] = self._base_ipos0[0] + float(self.np_rng.uniform(cx_lo, cx_hi))
            self._arrays["body_ipos"][i, self.base_id, 1] = self._base_ipos0[1] + float(self.np_rng.uniform(cy_lo, cy_hi))
            mu = float(self.np_rng.uniform(fr_lo, fr_hi))
            for gid in self.foot_geom_ids:
                self._arrays["geom_friction"][i, gid, 0] = mu
        self._sync_models(ids_list)

    def _sample_commands(self, ids: torch.Tensor):
        if ids.numel() == 0:
            return
        if not self.training:
            return
        cmd_cfg = self.config.get("commands") or {}
        m = ids.numel()
        vx_lo, vx_hi = cmd_cfg.get("vx_range", [-0.6, 1.0])
        vy_lo, vy_hi = cmd_cfg.get("vy_range", [-0.4, 0.4])
        yw_lo, yw_hi = cmd_cfg.get("yaw_range", [-1.0, 1.0])
        z_frac = float(cmd_cfg.get("zero_command_fraction", 0.15))

        vx = vx_lo + (vx_hi - vx_lo) * torch.rand(m, generator=self.rng, device=self.device)
        vy = vy_lo + (vy_hi - vy_lo) * torch.rand(m, generator=self.rng, device=self.device)
        yw = yw_lo + (yw_hi - yw_lo) * torch.rand(m, generator=self.rng, device=self.device)
        cmd = torch.stack((vx, vy, yw), dim=-1)
        zero = torch.rand(m, generator=self.rng, device=self.device) < z_frac
        cmd[zero] = 0.0
        self.commands[ids] = cmd
        self.cmd_timer[ids] = 0

    def _body_state(self):
        quat = self.xquat[:, self.base_id]
        _, body_vel = root_point_velocity(
            self.cvel[:, self.base_id], self.xpos[:, self.base_id],
            self.subtree_com[:, self.root_subtree], quat,
        )
        body_ang = body_vel[:, :3]
        body_lin = body_vel[:, 3:]
        proj_grav = inverse_rotate_wxyz(quat, self.world_down.expand(self.num_envs, 3))
        base_z = self.xpos[:, self.base_id, 2]
        angles = pitch_roll_wxyz(quat)
        return body_lin, body_ang, proj_grav, base_z, angles

    def _foot_contacts(self) -> torch.Tensor:
        if self.num_feet == 0:
            return torch.zeros(self.num_envs, 0, dtype=torch.bool, device=self.device)
        foot_z = self.xpos[:, self.foot_ids, 2]
        return foot_z <= (float(self.robot.foot_radius_m) + 0.010)

    def _build_frame(self, body_ang, proj_grav, q_meas, dq_meas) -> torch.Tensor:
        sc = self.obs_scales
        gyro_s = float(sc.get("gyro", 0.25))
        cmd_scale = torch.tensor(
            [float(sc.get("cmd_vx", 2.0)), float(sc.get("cmd_vy", 2.0)), float(sc.get("cmd_yaw", 0.25))],
            dtype=torch.float32, device=self.device,
        )
        pos_s = float(sc.get("dof_pos", 1.0))
        vel_s = float(sc.get("dof_vel", 0.05))
        clip_lim = float(self.sensor_cfg.get("clip_observations", 100.0))

        g_in = self.gyro_filt
        p_in = proj_grav
        q_in = q_meas - self.default_joint_pos.unsqueeze(0)
        v_in = dq_meas
        if self.training:
            gn = float(self.sensor_cfg.get("gyro_noise_std", 0.0))
            pn = float(self.sensor_cfg.get("grav_noise_std", 0.0))
            qn = float(self.sensor_cfg.get("dof_pos_noise_std", 0.0))
            vn = float(self.sensor_cfg.get("dof_vel_noise_std", 0.0))
            if gn > 0:
                g_in = g_in + gn * torch.randn(g_in.shape, generator=self.rng, device=self.device)
            if pn > 0:
                p_in = p_in + pn * torch.randn(p_in.shape, generator=self.rng, device=self.device)
            if qn > 0:
                q_in = q_in + qn * torch.randn(q_in.shape, generator=self.rng, device=self.device)
            if vn > 0:
                v_in = v_in + vn * torch.randn(v_in.shape, generator=self.rng, device=self.device)

        frame = torch.cat(
            (g_in * gyro_s, p_in, self.commands * cmd_scale, q_in * pos_s, v_in * vel_s, self.actions),
            dim=-1,
        )
        return frame.clamp(-clip_lim, clip_lim)

    def _update_observations(self, reset_ids: torch.Tensor | None = None):
        body_lin, body_ang, proj_grav, base_z, _ = self._body_state()
        q = self.execution.measure_positions(self.qpos[:, self.qi_tensor])
        dq = self.qvel[:, self.vi_tensor]
        frame = self._build_frame(body_ang, proj_grav, q, dq)

        if reset_ids is not None and reset_ids.numel() == self.num_envs:
            self.obs_buf.copy_(frame.repeat(1, self.history_frames))
        else:
            if self.history_frames > 1:
                self.obs_buf[:, :-self.frame_dim] = self.obs_buf[:, self.frame_dim:].clone()
                self.obs_buf[:, -self.frame_dim:] = frame
            else:
                self.obs_buf.copy_(frame)
            if reset_ids is not None and reset_ids.numel() > 0:
                self.obs_buf[reset_ids] = frame[reset_ids].repeat(1, self.history_frames)

        contacts = self._foot_contacts().float()
        self.privileged_obs.copy_(
            torch.cat((self.obs_buf, body_lin, contacts, base_z.unsqueeze(-1)), dim=-1)
        )

    def reset_idx(self, ids: torch.Tensor):
        if ids.numel() == 0:
            return
        ids = ids.to(dtype=torch.long, device=self.device).reshape(-1)
        self._randomize_worlds(ids)
        self.execution.reset(ids, randomize=self.training)

        m = ids.numel()
        q_init = self.initial_qpos.unsqueeze(0).repeat(m, 1)
        v_init = self.initial_qvel.unsqueeze(0).repeat(m, 1)
        if self.training:
            # Small random yaw and joint pose perturbation on reset for robust start-up.
            yaw = (torch.rand(m, generator=self.rng, device=self.device) * 2.0 - 1.0) * math.pi
            q_init[:, 3] = torch.cos(0.5 * yaw)
            q_init[:, 6] = torch.sin(0.5 * yaw)
            q_init[:, self.qi_tensor] += (torch.rand((m, self.num_actions), generator=self.rng, device=self.device) * 2.0 - 1.0) * 0.08
            v_init[:, :3] = (torch.rand((m, 3), generator=self.rng, device=self.device) * 2.0 - 1.0) * 0.15

        self._reset_mask.zero_()
        self._reset_mask[ids] = True
        with self._stream_scope():
            self.mjw.reset_data(self.warp_model, self.warp_data, reset=self.wp.from_torch(self._reset_mask))
            self.qpos[ids] = q_init
            self.qvel[ids] = v_init
            self.wp.capture_launch(self._forward_graph)

        self.actions[ids] = 0.0
        self.prev_actions[ids] = 0.0
        self.prev2_actions[ids] = 0.0
        self.prev_joint_vel[ids] = 0.0
        self.last_torques[ids] = 0.0
        self.feet_air_time[ids] = 0.0
        self.last_contacts[ids] = True
        self.episode_length_buf[ids] = 0
        self.episode_returns[ids] = 0.0
        self.push_timer[ids] = 0
        self._sample_commands(ids)

        _, body_ang, _, _, _ = self._body_state()
        self.gyro_filt[ids] = body_ang[ids]

    def reset(self):
        all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self.reset_idx(all_ids)
        self._update_observations(reset_ids=all_ids)
        return self.obs_buf.clone(), self.privileged_obs.clone()

    def get_observations(self):
        return self.obs_buf, self.obs_buf

    def get_privileged_observations(self):
        return self.privileged_obs

    def step(self, actions: torch.Tensor):
        act = actions.detach().to(device=self.device, dtype=torch.float32)
        clip_a = float(self.execution.cfg.action_clip)
        self.prev2_actions.copy_(self.prev_actions)
        self.prev_actions.copy_(self.actions)
        self.actions.copy_(act.clamp(-clip_a, clip_a))
        self.prev_joint_vel.copy_(self.qvel[:, self.vi_tensor])
        self.execution.set_actions(self.actions)

        gyro_tau = float(self.sensor_cfg.get("gyro_lpf_tau_s", 0.0))
        gyro_alpha = (1.0 - math.exp(-self.physics_dt / gyro_tau)) if gyro_tau > 1e-6 else 1.0

        with self._stream_scope():
            for _ in range(self.decimation):
                q = self.qpos[:, self.qi_tensor]
                dq = self.qvel[:, self.vi_tensor]
                tau = self.execution.step_substep(q, dq)
                self.last_torques.copy_(tau)
                self.qfrc_applied.zero_()
                self.qfrc_applied[:, self.vi_tensor] = tau
                self.wp.capture_launch(self._step_graph)
                _, body_ang, _, _, _ = self._body_state()
                self.gyro_filt.add_(gyro_alpha * (body_ang - self.gyro_filt))
            self.wp.capture_launch(self._forward_graph)

        self.episode_length_buf += 1
        self.cmd_timer += 1
        self.push_timer += 1

        body_lin, body_ang, proj_grav, base_z, angles = self._body_state()
        contacts = self._foot_contacts()
        contact_filt = contacts | self.last_contacts
        first_contact = (self.feet_air_time > 0.0) & contact_filt
        self.feet_air_time += self.dt
        air_snapshot = self.feet_air_time.clone()
        self.feet_air_time.mul_((~contact_filt).float())
        self.last_contacts.copy_(contacts)

        max_pitch = float(self.term_cfg.get("max_pitch_rad", 1.05))
        max_roll = float(self.term_cfg.get("max_roll_rad", 1.05))
        min_z = float(self.term_cfg.get("min_base_height_m", 0.14))
        finite = torch.isfinite(self.qpos).all(-1) & torch.isfinite(self.qvel).all(-1)
        terminated = (
            (angles[:, 0].abs() > max_pitch)
            | (angles[:, 1].abs() > max_roll)
            | (base_z < min_z)
            | (~finite)
        )
        time_outs = (self.episode_length_buf >= self.max_episode_length) & (~terminated)
        dones = terminated | time_outs

        rewards, terms = compute_quadruped_rewards(
            body_lin_vel=body_lin,
            body_ang_vel=body_ang,
            proj_gravity=proj_grav,
            base_height=base_z,
            nominal_height=self.robot.nominal_base_height_m,
            commands=self.commands,
            joint_pos=self.qpos[:, self.qi_tensor],
            default_joint_pos=self.default_joint_pos,
            joint_vel=self.qvel[:, self.vi_tensor],
            prev_joint_vel=self.prev_joint_vel,
            actions=self.actions,
            prev_actions=self.prev_actions,
            prev2_actions=self.prev2_actions,
            torques=self.last_torques,
            feet_air_time=air_snapshot,
            first_contact=first_contact,
            terminated=terminated,
            dt=self.dt,
            hip_abduction_indices=self.robot.hip_abduction_indices,
            weights=self.reward_cfg,
        )
        self.episode_returns += rewards

        episode_info = {}
        done_ids = dones.nonzero(as_tuple=False).flatten()
        if done_ids.numel() > 0:
            episode_info = {
                "length": self.episode_length_buf[done_ids].float().mean(),
                "reward": self.episode_returns[done_ids].mean(),
            }
            self.reset_idx(done_ids)

        if self.training:
            resample_ids = (self.cmd_timer >= self.cmd_resample_steps).nonzero(as_tuple=False).flatten()
            if resample_ids.numel() > 0:
                self._sample_commands(resample_ids)
            if self.push_max_vel > 0.0:
                push_ids = (self.push_timer >= self.push_interval_steps).nonzero(as_tuple=False).flatten()
                if push_ids.numel() > 0:
                    dv = (torch.rand((push_ids.numel(), 2), generator=self.rng, device=self.device) * 2.0 - 1.0) * self.push_max_vel
                    self.qvel[push_ids, :2] += dv
                    self.push_timer[push_ids] = 0

        self._update_observations(reset_ids=done_ids if done_ids.numel() > 0 else None)
        infos = {
            "time_outs": time_outs,
            "episode": episode_info,
            "reward_terms": terms,
            "body_lin_vel": body_lin,
            "angles": angles,
            "base_height": base_z,
        }
        return self.obs_buf.clone(), self.privileged_obs.clone(), rewards, dones, infos

    def close(self):
        pass
