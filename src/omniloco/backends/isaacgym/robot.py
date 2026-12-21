# SPDX-License-Identifier: BSD-3-Clause
# Task equations adapted from the WheelLegRobot Isaac Lab environment.
"""轮腿并行物理环境：初始化 → 状态计算 → 控制步进 → 回合重置。

URDF 保存两条树形支链，model/constraints.py 用弹簧阻尼力近似闭合。
策略、键盘和奖励通过任务接口接入，共用这里的物理步进。
"""

import json
import math
import time

# Isaac Gym must be imported before torch.
from isaacgym import gymapi, gymtorch
import numpy as np
import torch

from omniloco.core.model.constraints import ClosureForces, quat_rotate_inverse
from omniloco.core.model.geometry import ASSET_ROOT, WHEEL_RADIUS, asset_fingerprint
from omniloco.core.model.kinematics import fivebar, inverse_symmetric
from omniloco.core.control.commands import sample_command_targets, slew_commands, validate_command_limits
from omniloco.core.constants import (
    DEFAULT_LEG_KD,
    ACTION_JOINTS, ACTION_SCALES, CLOSURE_MAX_FORCE, DEFAULT_CLOSURE_DAMPING,
    DEFAULT_CLOSURE_STIFFNESS, DEFAULT_COMMAND, DEFAULT_CONTROL_DT,
    DEFAULT_EPISODE_SECONDS, DEFAULT_FORWARD_SPEED_RANGE, DEFAULT_LEG_LENGTH_RANGE,
    DEFAULT_PHYSICS_DT, DEFAULT_YAW_SPEED_RANGE, MAX_LEG_LENGTH, MIN_LEG_LENGTH,
    NUM_ACTIONS, OBSERVATION_BASE_FRAME_SIZE, OBSERVATION_HISTORY_FRAMES,
    OBSERVATION_LEG_LENGTH_SIZE, TERMINATION_LOOP_ERROR, TERMINATION_TILT, ACTION_TORQUE_LIMITS, WHEEL_TORQUE_LIMIT, HIP_CONTINUOUS_TORQUE, HIP_PEAK_DURATION,
    OBSERVATION_TERRAIN_SIZE,
)
from omniloco.backends.isaacgym.rewards_flat import weighted_flat_reward_terms
from omniloco.backends.isaacgym.rewards_stairs import stair_task_reward_terms
from omniloco.core.control.leg_control import hip_targets, hip_pd_torques, hip_support_torques



class WheelLegRobot:
    """轮腿环境：负责物理步进、观测、奖励、终止和局部重置。

    几何在 model/kinematics.py，闭环外力在 model/constraints.py。
    机器人任务配置在 config/base.py，物理常量在 constants.py。
    step() 执行一个控制周期；内部再按 physics_dt 推进多个物理步。
    """

    num_obs = (OBSERVATION_HISTORY_FRAMES + 1) * OBSERVATION_BASE_FRAME_SIZE
    _physics_step_callback = None
    num_privileged_obs = None
    num_actions = NUM_ACTIONS

    def __init__(self, num_envs=64, sim_device="cuda:0", headless=True,
                 seed=42, fix_base=False, physics_dt=DEFAULT_PHYSICS_DT,
                 control_dt=DEFAULT_CONTROL_DT,
                 closure_stiffness=DEFAULT_CLOSURE_STIFFNESS,
                 closure_damping=DEFAULT_CLOSURE_DAMPING,
                 random_commands=False, command=DEFAULT_COMMAND,
                 forward_speed_range=DEFAULT_FORWARD_SPEED_RANGE,
                 yaw_speed_range=DEFAULT_YAW_SPEED_RANGE,
                 leg_length_range=DEFAULT_LEG_LENGTH_RANGE, tracking_penalties=False,
                 stability_rewards=False, support_rewards=False, observe_leg_lengths=False, command_resample_seconds=0.0,
                 linear_acceleration=0.0, yaw_acceleration=0.0,
                 zero_command_fraction=0.2, leg_length_rate=0.0,
                 initial_leg_length=None,
                 leg_control="torque", leg_kp=80.0, leg_kd=DEFAULT_LEG_KD,
                 leg_differential_kd=0.0,
                 leg_feedforward_force=0.0,
                 heading_kp=0.0, heading_kd=0.0, wheel_control="policy", wheel_pitch_damping=0.,
                 wheel_balance_scale=1.,
                 physics_solver="tgs", wheel_friction=1.,
                 physics_threads=4, viewer_show_collisions=False,
                 viewer_width=None, viewer_height=None, viewer_fps=60.0, viewer_wall_clock=True,
                 terrain="plane", observe_terrain=False, stair_level=0, stair_min_level=0,
                 stair_max_level=4, stair_curriculum=False, hip_target_scale=.2,
                 stair_episode_seconds=24.,
                 allow_approximate_loop=False, spacing=1.5):
        if not allow_approximate_loop:
            raise ValueError("This port uses approximate spring/damper loop closure. "
                             "Set allow_approximate_loop=True to acknowledge it.")
        if num_envs < 1 or physics_dt <= 0 or control_dt < physics_dt:
            raise ValueError("Require num_envs >= 1 and 0 < physics_dt <= control_dt")
        if not math.isfinite(spacing) or spacing < 0:
            raise ValueError("Environment spacing must be finite and nonnegative")
        if (spacing == 0.0 and terrain == "plane"
                and str(sim_device).startswith("cuda") and num_envs > 32):
            raise ValueError(
                "Co-located flat GPU environments are validated up to 32; "
                "use --num_envs 32 to avoid broadphase capacity overflow")
        self.spacing = float(spacing)
        if not isinstance(physics_threads, int) or isinstance(physics_threads, bool) or physics_threads < 0:
            raise ValueError("physics_threads must be a nonnegative integer")
        if not math.isfinite(viewer_fps) or viewer_fps <= 0:
            raise ValueError("viewer_fps must be positive and finite")
        for dimension in (viewer_width, viewer_height):
            if dimension is not None and (not isinstance(dimension, int) or isinstance(dimension, bool) or dimension < 1):
                raise ValueError("Viewer dimensions must be positive integers or None")
        decimation = int(round(control_dt / physics_dt))
        if not math.isclose(decimation * physics_dt, control_dt, abs_tol=1e-9):
            raise ValueError("control_dt must be an integer multiple of physics_dt")
        if len(command) != 4 or not all(math.isfinite(float(x)) for x in command):
            raise ValueError("command must contain four finite values")
        validate_command_limits(control_dt, linear_acceleration, yaw_acceleration, leg_length_rate)
        if not math.isfinite(command_resample_seconds) or command_resample_seconds < 0:
            raise ValueError("command_resample_seconds must be finite and nonnegative")
        if not math.isfinite(zero_command_fraction) or not 0 <= zero_command_fraction <= 1:
            raise ValueError("zero_command_fraction must be in [0,1]")
        if initial_leg_length is not None and (
                not math.isfinite(initial_leg_length) or not MIN_LEG_LENGTH <= initial_leg_length <= MAX_LEG_LENGTH):
            raise ValueError("initial_leg_length must be None or in [{},{}] m".format(MIN_LEG_LENGTH, MAX_LEG_LENGTH))
        if leg_control not in ("torque", "hip_pd", "hip_target"):
            raise ValueError("leg_control must be torque, hip_pd or hip_target")
        if (terrain not in ("plane", "stairs")
                or any(not isinstance(level, int) or isinstance(level, bool)
                       for level in (stair_min_level, stair_level, stair_max_level))
                or not 0 <= stair_min_level <= stair_level <= stair_max_level <= 4):
            raise ValueError("Require plane/stairs terrain and 0 <= stair_min_level <= stair_level <= stair_max_level <= 4")
        if not math.isfinite(hip_target_scale) or not 0 < hip_target_scale <= .5:
            raise ValueError("hip_target_scale must be in (0,.5] rad")
        if not math.isfinite(stair_episode_seconds) or stair_episode_seconds <= 0:
            raise ValueError("stair_episode_seconds must be positive and finite")
        if not math.isfinite(leg_kp) or leg_kp <= 0 or not math.isfinite(leg_kd) or leg_kd < 0:
            raise ValueError("Require finite leg_kp > 0 and leg_kd >= 0")
        if not math.isfinite(leg_differential_kd) or leg_differential_kd < 0:
            raise ValueError("Require finite leg_differential_kd >= 0")
        if not math.isfinite(leg_feedforward_force) or leg_feedforward_force < 0:
            raise ValueError("Require finite leg_feedforward_force >= 0")
        if leg_feedforward_force and leg_control not in ("hip_pd", "hip_target"):
            raise ValueError("leg_feedforward_force requires a hip PD controller")
        if any(not math.isfinite(value) or value < 0 for value in (heading_kp, heading_kd)):
            raise ValueError("Require finite heading_kp >= 0 and heading_kd >= 0")
        if physics_solver not in ("tgs", "pgs"):
            raise ValueError("physics_solver must be tgs or pgs")
        if not math.isfinite(wheel_friction) or wheel_friction < 0:
            raise ValueError("wheel_friction must be finite and nonnegative")
        if wheel_control not in ("policy", "heading"):
            raise ValueError("wheel_control must be policy or heading")
        if not math.isfinite(wheel_pitch_damping) or wheel_pitch_damping < 0:
            raise ValueError("wheel_pitch_damping must be finite and nonnegative")
        if wheel_pitch_damping and wheel_control != "heading":
            raise ValueError("wheel_pitch_damping requires heading wheel control")
        if not math.isfinite(wheel_balance_scale) or wheel_balance_scale <= 0:
            raise ValueError("wheel_balance_scale must be finite and positive")
        if wheel_balance_scale != 1. and wheel_control != "heading":
            raise ValueError("wheel_balance_scale requires heading wheel control")
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.num_envs = int(num_envs)
        self.device = str(torch.device(sim_device))
        self.headless = headless
        self.physics_threads = physics_threads
        self.viewer_show_collisions = bool(viewer_show_collisions)
        self.viewer_width, self.viewer_height = viewer_width, viewer_height
        self.viewer_frame_period = 1.0 / viewer_fps
        self.viewer_elapsed = self.viewer_frame_period  # 第一控制拍立即绘图
        self.viewer_wall_clock = bool(viewer_wall_clock)
        self.viewer_last_draw = -float("inf")
        self.render_count = 0
        self.fix_base = fix_base
        self.dt = control_dt
        self.physics_dt = physics_dt
        self.decimation = decimation
        self.max_episode_length = int(round(DEFAULT_EPISODE_SECONDS / self.dt))
        if terrain == "stairs":
            self.max_episode_length = int(round(stair_episode_seconds/self.dt))
        self.random_commands = random_commands
        self.forward_speed_range = validated_range(forward_speed_range, "forward speed")
        self.yaw_speed_range = validated_range(yaw_speed_range, "yaw speed")
        self.leg_length_range = validated_range(leg_length_range, "leg length", lower=MIN_LEG_LENGTH, upper=MAX_LEG_LENGTH)
        self.tracking_penalties = bool(tracking_penalties)
        self.stability_rewards = bool(stability_rewards)
        self.support_rewards = bool(support_rewards)
        self.observe_leg_lengths = bool(observe_leg_lengths)
        self.observe_terrain = bool(observe_terrain)
        self.terrain, self.stair_curriculum = terrain, bool(stair_curriculum)
        self.stair_initial_level, self.stair_max_level = int(stair_level), int(stair_max_level)
        self.stair_min_level = int(stair_min_level)
        self.hip_target_scale = float(hip_target_scale)
        self.terrain_model = None
        self.terrain_levels = torch.full((self.num_envs,), int(stair_level), dtype=torch.long, device=self.device)
        if terrain == "stairs":
            from omniloco.backends.isaacgym.terrain import StairTerrain
            self.terrain_model = StairTerrain(self.num_envs, seed=seed)
            self.terrain_origins = torch.tensor(self.terrain_model.origins, dtype=torch.float32, device=self.device)
        self.observation_frame_size = (OBSERVATION_BASE_FRAME_SIZE
            + (OBSERVATION_LEG_LENGTH_SIZE if self.observe_leg_lengths else 0)
            + (OBSERVATION_TERRAIN_SIZE if self.observe_terrain else 0))
        self.num_obs = (OBSERVATION_HISTORY_FRAMES + 1) * self.observation_frame_size
        self.command_resample_seconds = float(command_resample_seconds)
        self.command_resample_steps = max(1, int(round(command_resample_seconds / self.dt))) if command_resample_seconds > 0 else 0
        self.linear_acceleration = float(linear_acceleration)
        self.yaw_acceleration = float(yaw_acceleration)
        self.leg_length_rate = float(leg_length_rate)
        self.zero_command_fraction = float(zero_command_fraction)
        self.initial_leg_length = None if initial_leg_length is None else float(initial_leg_length)
        self.leg_control, self.leg_kp, self.leg_kd = leg_control, float(leg_kp), float(leg_kd)
        self.leg_differential_kd = float(leg_differential_kd)
        self.leg_feedforward_force = float(leg_feedforward_force)
        self.heading_kp, self.heading_kd = float(heading_kp), float(heading_kd)
        self.wheel_control, self.wheel_pitch_damping = wheel_control, float(wheel_pitch_damping)
        self.wheel_balance_scale = float(wheel_balance_scale)
        self.physics_solver, self.wheel_friction = physics_solver, float(wheel_friction)
        self.default_command = torch.tensor(command, device=self.device, dtype=torch.float32)
        self.closed = False
        self.gym = gymapi.acquire_gym()
        self.sim = None
        self.viewer = None
        with (ASSET_ROOT / "loop_constraints.json").open(encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.asset_fingerprint = asset_fingerprint()
        try:
            self._create_sim()
            self._load_robot(closure_stiffness, closure_damping)
            self._allocate_buffers()
            self.reset()
        except BaseException:
            self.close()
            raise

    # ---------- 初始化：场景 → URDF → 张量和闭环模型 ----------

    def _create_sim(self):
        """创建 PhysX、地面和求解参数，选择 CPU 或 GPU 物理。"""
        p = gymapi.SimParams()
        p.dt = self.physics_dt
        p.substeps = 1  # Closure is recomputed at every physics step.
        p.up_axis = gymapi.UP_AXIS_Z
        p.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        p.use_gpu_pipeline = self.device.startswith("cuda")
        p.physx.use_gpu = p.use_gpu_pipeline
        p.physx.solver_type = 1 if self.physics_solver == "tgs" else 0
        p.physx.num_position_iterations = 32
        p.physx.num_velocity_iterations = 4
        p.physx.num_threads = self.physics_threads
        p.physx.contact_offset = 0.002
        p.physx.rest_offset = 0.0
        p.physx.max_depenetration_velocity = 1.0
        p.physx.max_gpu_contact_pairs = max(1 << 18, self.num_envs * 1024)
        self.gpu_buffer_size_multiplier = p.physx.default_buffer_size_multiplier
        dev_id = int(self.device.split(":")[-1]) if p.use_gpu_pipeline and ":" in self.device else 0
        self.sim = self.gym.create_sim(dev_id, -1 if self.headless else dev_id,
                                       gymapi.SIM_PHYSX, p)
        if self.sim is None:
            raise RuntimeError("Isaac Gym could not create a PhysX simulation")
        ground = gymapi.PlaneParams()
        ground.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        ground.static_friction = ground.dynamic_friction = 1.0
        ground.restitution = 0.0
        self.gym.add_ground(self.sim, ground)
        if self.terrain_model is not None:
            self.terrain_model.add_to_sim(self.gym, self.sim)

    def _create_robot_asset(self, options):
        return self.gym.load_asset(self.sim, str(ASSET_ROOT), self.metadata["urdf"], options)

    def _load_robot(self, stiffness, damping):
        """导入树形 URDF，设置力矩关节，并创建额外闭环外力模型。"""
        options = gymapi.AssetOptions()
        options.fix_base_link = self.fix_base
        options.collapse_fixed_joints = False
        options.default_dof_drive_mode = gymapi.DOF_MODE_EFFORT
        options.override_com = False
        options.override_inertia = False
        options.flip_visual_attachments = False
        options.disable_gravity = False
        options.armature = 0.0
        options.linear_damping = 0.0
        options.angular_damping = 0.0
        options.max_linear_velocity = 100.0
        options.max_angular_velocity = 100.0
        self.asset = self._create_robot_asset(options)
        if self.asset is None:
            raise RuntimeError("Could not load the converted robot URDF")
        self.body_names = self.gym.get_asset_rigid_body_names(self.asset)
        self.dof_names = self.gym.get_asset_dof_names(self.asset)
        self.num_bodies = len(self.body_names)
        self.num_dof = len(self.dof_names)
        self.action_indices = torch.tensor([self.dof_names.index(n) for n in ACTION_JOINTS],
                                           device=self.device, dtype=torch.long)
        props = self.gym.get_asset_dof_properties(self.asset)
        hip_indices = self.action_indices[:4].cpu().numpy()
        self.hip_lower = torch.tensor(props["lower"][hip_indices].copy(), device=self.device)+.03
        self.hip_upper = torch.tensor(props["upper"][hip_indices].copy(), device=self.device)-.03
        # Use the imported URDF limits, in metadata order, for both rewards and
        # pre-reset diagnostics. Passive joints still receive zero actuation.
        self.passive_indices = torch.tensor(
            [self.dof_names.index(n) for n in self.metadata["passive_joints"]],
            device=self.device, dtype=torch.long)
        indices = self.passive_indices.cpu().numpy()
        self.passive_lower = torch.tensor(props["lower"][indices].copy(), device=self.device)
        self.passive_upper = torch.tensor(props["upper"][indices].copy(), device=self.device)
        props["driveMode"].fill(gymapi.DOF_MODE_EFFORT)
        # Every passive joint remains passive. Do not inherit USD position drives.
        props["stiffness"].fill(0.0)
        props["damping"].fill(0.0)
        props["armature"].fill(0.0)
        # Keep the imported CAD inertia. No legacy 0.05 kg m² artificial rotor inertia.
        root_pose = self.metadata.get("default_root_pose", {})
        initial_pose = None
        if self.initial_leg_length is not None:
            from omniloco.core.model.initial_pose import make_initial_pose
            initial_pose = make_initial_pose(
                ASSET_ROOT/self.metadata["urdf"], self.metadata, self.initial_leg_length,
                **getattr(self, "initial_pose_options", {}))
            root_pose = {"pos": initial_pose["root_position"],
                         "quat_xyzw": initial_pose["root_quaternion_xyzw"]}
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*root_pose.get("pos", [0.0, 0.0, 0.25]))
        pose.r = gymapi.Quat(*root_pose.get("quat_xyzw", [0.0, 0.0, 0.0, 1.0]))
        if initial_pose is not None and self.device.startswith("cuda"):
            # GPU's first collision pass can still see the old zero-angle leg.
            # Spawn high enough for that geometry before committing its pose.
            pose.p.z = max(pose.p.z, self.metadata.get("default_root_pose", {}).get("pos", [0, 0, 0.25])[2])
        self.envs, self.actors = [], []
        side = int(math.ceil(math.sqrt(self.num_envs)))
        half_spacing = self.spacing / 2
        lower = gymapi.Vec3(-half_spacing, -half_spacing, 0.0)
        upper = gymapi.Vec3(half_spacing, half_spacing, 1.5 if self.spacing else 0.0)
        dr = getattr(self, "common_config", {}).get("domain_randomization") or {}
        dr_rng = np.random.default_rng(int(getattr(self.cfg, "seed", 42)) + 1009) if dr else None
        for i in range(self.num_envs):
            dx = dy = dz = 0.0
            mass_scale = 1.0
            if dr and (i > 0 or dr.get("randomize_env0", False)):
                if "base_com_x_range_m" in dr:
                    dx = float(dr_rng.uniform(*dr["base_com_x_range_m"]))
                if "base_com_y_range_m" in dr:
                    dy = float(dr_rng.uniform(*dr["base_com_y_range_m"]))
                if "base_com_z_range_m" in dr:
                    dz = float(dr_rng.uniform(*dr["base_com_z_range_m"]))
                if "base_mass_scale_range" in dr:
                    mass_scale = float(dr_rng.uniform(*dr["base_mass_scale_range"]))
            if self.terrain_model is None:
                env = self.gym.create_env(self.sim, lower, upper, side)
            else:
                # Static meshes use global coordinates. Zero-origin environments
                # with explicit patch poses keep tensors and terrain consistent.
                env = self.gym.create_env(self.sim, gymapi.Vec3(0, 0, 0), gymapi.Vec3(0, 0, 0), side)
                origin = self.terrain_model.origins[i, self.stair_initial_level]
                pose.p.x, pose.p.y = float(origin[0]), float(origin[1])
            # Filter=1 disables all self-collision, matching the Lab asset config.
            actor = self.gym.create_actor(env, self.asset, pose, "wheelleg", i, 1)
            self.gym.set_actor_dof_properties(env, actor, props)
            if initial_pose is not None:
                states = np.zeros(self.num_dof, dtype=gymapi.DofState.dtype)
                states["pos"] = [initial_pose["joint_positions"].get(name, 0.0) for name in self.dof_names]
                if not self.gym.set_actor_dof_states(env, actor, states, gymapi.STATE_ALL):
                    raise RuntimeError("Could not apply the complete initial leg pose")
            shapes = self.gym.get_actor_rigid_shape_properties(env, actor)
            for shape in shapes:
                shape.friction = 1.0
                shape.restitution = 0.0
            if self.wheel_friction != 1.:
                # Shape counts need not equal body counts; only tire materials change.
                ranges = self.gym.get_actor_rigid_body_shape_indices(env, actor)
                for name in ("L_lun", "R_lun"):
                    span = ranges[self.body_names.index(name)]
                    for shape in shapes[span.start:span.start+span.count]:
                        shape.friction = self.wheel_friction
            self.gym.set_actor_rigid_shape_properties(env, actor, shapes)
            if dr and (i > 0 or dr.get("randomize_env0", False)):
                body_props = self.gym.get_actor_rigid_body_properties(env, actor)
                base_prop = body_props[0]
                base_prop.com.x += dx
                base_prop.com.y += dy
                base_prop.com.z += dz
                if mass_scale != 1.0:
                    base_prop.mass *= mass_scale
                    base_prop.invMass = 1.0 / base_prop.mass if base_prop.mass > 0.0 else 0.0
                    for attr in ("x", "y", "z"):
                        vec = getattr(base_prop.inertia, attr)
                        vec.x *= mass_scale
                        vec.y *= mass_scale
                        vec.z *= mass_scale
                self.gym.set_actor_rigid_body_properties(env, actor, body_props, recomputeInertia=False)
            if hasattr(self, '_configure_spatial_plant'):
                self._configure_spatial_plant(i, env, actor)
            self.envs.append(env)
            self.actors.append(actor)
        self.gym.prepare_sim(self.sim)
        self._root_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        self._dof_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        self._body_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.root_states = gymtorch.wrap_tensor(self._root_tensor).view(self.num_envs, 13)
        self.dof_state = gymtorch.wrap_tensor(self._dof_tensor).view(self.num_envs, self.num_dof, 2)
        self.rb_states = gymtorch.wrap_tensor(self._body_tensor).view(self.num_envs, self.num_bodies, 13)
        self._contact_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        self.contact_forces = gymtorch.wrap_tensor(self._contact_tensor).view(self.num_envs, self.num_bodies, 3)
        self._refresh()
        if initial_pose is not None:
            initial_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)
            # Resolve SDK forward kinematics once, then initialize at rest.
            # Leave gravity and imported inertias untouched: reassigning body
            # properties after import can change CAD inertia/COM frames.
            self.dof_state[:, :, 0] = self.dof_state.new_tensor(
                [initial_pose["joint_positions"].get(name, 0.0) for name in self.dof_names])
            self.dof_state[:, :, 1] = 0.0
            self.root_states[:, 7:] = 0.0
            self.gym.set_actor_root_state_tensor_indexed(
                self.sim, self._root_tensor, gymtorch.unwrap_tensor(initial_ids), self.num_envs)
            self.gym.set_dof_state_tensor_indexed(
                self.sim, self._dof_tensor, gymtorch.unwrap_tensor(initial_ids), self.num_envs)
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self._refresh()
            # Translate the SDK-validated whole-body pose to the requested
            # ground clearance and cache a coherent, stationary reset state.
            shift = initial_pose["root_position"][2]-self.root_states[:, 2]
            self.root_states[:, 2] += shift
            self.rb_states[:, :, 2] += shift.unsqueeze(-1)
            self.root_states[:, 7:] = 0.
            self.dof_state[:, :, 1] = 0.
            self.rb_states[:, :, 7:] = 0.
            self.gym.set_actor_root_state_tensor_indexed(
                self.sim, self._root_tensor, gymtorch.unwrap_tensor(initial_ids), self.num_envs)
            self.gym.set_dof_state_tensor_indexed(
                self.sim, self._dof_tensor, gymtorch.unwrap_tensor(initial_ids), self.num_envs)
        self.default_root_states = self.root_states.clone()
        self.default_rb_states = self.rb_states.clone()
        if initial_pose is None:
            self.default_dof_pos = torch.tensor(
                [self.metadata.get("default_joint_positions", {}).get(n, 0.0) for n in self.dof_names],
                device=self.device)
        else:
            self.default_dof_pos = self.dof_state[0, :, 0].clone()
        self.actor_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)
        body_props = self.gym.get_actor_rigid_body_properties(self.envs[0], self.actors[0])
        com = [[p.com.x, p.com.y, p.com.z] for p in body_props]
        self.closure = ClosureForces(self.metadata, self.body_names, com, self.num_envs,
                                     self.device, stiffness=stiffness, damping=damping,
                                     max_force=CLOSURE_MAX_FORCE)
        if initial_pose is not None:
            self.initial_pose_diagnostics = initial_pose
            if float(self.closure.errors(self.rb_states).max()) > 0.0001:
                raise RuntimeError("Initialized loop gap exceeds 0.1mm after SDK forward kinematics")
        if not self.headless:
            camera = gymapi.CameraProperties()
            if self.viewer_width is not None:
                camera.width = self.viewer_width
            if self.viewer_height is not None:
                camera.height = self.viewer_height
            self.viewer = self.gym.create_viewer(self.sim, camera)
            if self.viewer is None:
                raise RuntimeError("Could not create Isaac Gym viewer")
            if self.terrain_model is not None:
                origin = self.terrain_model.origins[0, self.stair_initial_level]
                self.gym.viewer_camera_look_at(self.viewer, self.envs[0],
                    gymapi.Vec3(float(origin[0])+1.8, float(origin[1])+4.5, 2.8),
                    gymapi.Vec3(float(origin[0])+1.8, float(origin[1]), .20))
            else:
                self.gym.viewer_camera_look_at(self.viewer, self.envs[0],
                    gymapi.Vec3(1.0, 1.0, 0.65), gymapi.Vec3(0.0, 0.0, 0.2))

    def _allocate_buffers(self):
        """分配动作、指令、观测历史与各机器人独立的回合状态。"""
        n, d = self.num_envs, self.device
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=d)
        self.reset_buf = torch.zeros(n, dtype=torch.bool, device=d)
        self.actions = torch.zeros(n, self.num_actions, device=d)
        self.torque_limits = self.actions.new_tensor(ACTION_TORQUE_LIMITS)
        self.hip_peak_steps = int(HIP_PEAK_DURATION / self.physics_dt)
        self.hip_overload_steps = torch.zeros(n, 4, dtype=torch.long, device=d)
        self.effective_torque_limits = self.torque_limits.repeat(n, 1)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_applied_torques = torch.zeros_like(self.actions)
        self.torques = torch.zeros(n, self.num_dof, device=d)
        self.commands = self.default_command.repeat(n, 1)
        self.command_targets = self.commands.clone()
        self.command_age_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.history = torch.zeros(n, OBSERVATION_HISTORY_FRAMES, self.observation_frame_size, device=d)
        self.obs_buf = torch.zeros(n, self.num_obs, device=d)
        self.slice_obs = torch.zeros(n, self.observation_frame_size, device=d)
        self.target_yaw = torch.zeros(n, device=d)
        self.total_yaw = torch.zeros(n, device=d)
        self.last_yaw = torch.zeros(n, device=d)
        self.episode_returns = torch.zeros(n, device=d)
        self.last_step_loop_error = torch.zeros(n, 2, device=d)
        self.gravity = torch.tensor([0.0, 0.0, -1.0], device=d).repeat(n, 1)
        self.environment_indices = torch.arange(n, device=d)
        self.wheel_indices = torch.tensor([self.body_names.index(name) for name in ("L_lun", "R_lun")], device=d)
        self.stair_stall_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.stair_best_progress = torch.zeros(n, device=d)
        self.stair_progress = torch.zeros(n, device=d)
        self.stair_success_count = torch.zeros(n, dtype=torch.long, device=d)
        self.stair_transport_velocity = torch.zeros(n, 3, device=d)
        # Mean of terrain heights underneath the two axle centers. This is
        # the scan reference, not the height below the leaning body origin.
        self.stair_ground_height = torch.zeros(n, device=d)
        self.terrain_scan_offsets = torch.tensor([[x, y] for x in (.1, .25, .45) for y in (-.12, 0., .12)], device=d)

    # ---------- 状态：SDK 张量 → 机体坐标状态 → 策略观测 ----------

    def _refresh(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        if self.terrain_model is not None:
            self.gym.refresh_net_contact_force_tensor(self.sim)

    def _kinematics(self):
        """从当前张量计算腿长、姿态和机体速度，不推进仿真。"""
        q = self.root_states[:, 3:7]
        self.lin_vel = quat_rotate_inverse(q, self.root_states[:, 7:10])
        self.ang_vel = quat_rotate_inverse(q, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(q, self.gravity)
        x, y, z, w = q.unbind(-1)
        self.pitch = torch.asin((2 * (w*y - z*x)).clamp(-1.0, 1.0))
        self.roll = torch.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
        self.yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        pos = self.dof_state[:, self.action_indices, 0]
        self.phi_l1 = 3 * math.pi / 4 + pos[:, 0]
        self.phi_l4 = math.pi / 4 + pos[:, 1]
        self.phi_r1 = 3 * math.pi / 4 + pos[:, 3]
        self.phi_r4 = math.pi / 4 + pos[:, 2]
        self.length_l, self.theta_l, valid_l = fivebar(self.phi_l1, self.phi_l4, self.pitch)
        self.length_r, self.theta_r, valid_r = fivebar(self.phi_r1, self.phi_r4, -self.pitch)
        self.geometry_valid = valid_l & valid_r
        positions = self.dof_state[:, self.passive_indices, 0]
        self.passive_limit_margin = torch.minimum(
            positions-self.passive_lower, self.passive_upper-positions)
        if self.terrain_model is not None:
            origins = self.terrain_origins[self.environment_indices, self.terrain_levels]
            wheel_xy = self.rb_states[:, self.wheel_indices, :2]
            self.stair_progress = wheel_xy[:, :, 0].mean(-1)-origins[:, 0]
            self.stair_ground_height = self.terrain_model.heights_at(
                wheel_xy, self.environment_indices, self.terrain_levels).mean(-1)

    def _observations(self, advance_history=True):
        """组装当前帧；只有物理控制步结束时才推进历史，重置/改指令时不推进。"""
        dl1, dl4 = inverse_symmetric(self.length_l)
        dr1, dr4 = inverse_symmetric(self.length_r)
        pos_errors = torch.stack((self.phi_l1-dl1, self.phi_l4-dl4,
                                   self.phi_r1-dr1, self.phi_r4-dr4), dim=-1)
        command_scales = self.commands.new_tensor([1.5, 0.5, 1.0, 5.0])
        self.slice_obs = torch.cat((self.lin_vel * 1.5, self.ang_vel * 0.5,
            self.projected_gravity, self.commands * command_scales, pos_errors,
            self.dof_state[:, self.action_indices, 1] * 0.05, self.actions,
            (self.lin_vel[:, 0]-self.commands[:, 0]).unsqueeze(-1) * 1.5,
            (self.total_yaw-self.target_yaw).unsqueeze(-1)), dim=-1)
        if self.observe_leg_lengths:
            self.slice_obs = torch.cat((self.slice_obs,
                5.0*torch.stack((self.length_l, self.length_r), dim=-1)), dim=-1)
        if self.observe_terrain:
            heights = torch.zeros(self.num_envs, OBSERVATION_TERRAIN_SIZE, device=self.device)
            if self.terrain_model is not None:
                dx, dy = self.terrain_scan_offsets.unbind(-1)
                cosine, sine = torch.cos(self.yaw)[:, None], torch.sin(self.yaw)[:, None]
                points = self.root_states[:, None, :2]+torch.stack(
                    (cosine*dx-sine*dy, sine*dx+cosine*dy), dim=-1)
                heights = self.terrain_model.heights_at(points, self.environment_indices, self.terrain_levels)
                heights = heights-self.stair_ground_height[:, None]
            self.slice_obs = torch.cat((self.slice_obs, 5*heights.clamp(-.5, .5)), dim=-1)
        if self.slice_obs.shape[1] != self.observation_frame_size:
            raise RuntimeError("Observation frame size does not match the configured layout")
        self.obs_buf = torch.cat((self.history.reshape(self.num_envs, -1), self.slice_obs), dim=-1)
        if advance_history:
            self.history[:, :-1] = self.history[:, 1:].clone()
            self.history[:, -1] = self.slice_obs
        return self.obs_buf

    def _rewards(self, terminated):
        """Legacy reward adapter; equations are shared with the registered task."""
        self.reward_terms = (stair_task_reward_terms(self, terminated)
                             if self.terrain_model is not None
                             else weighted_flat_reward_terms(self, terminated))
        # In-place accumulation preserves the legacy float32 reward convention.
        reward = torch.zeros(self.num_envs, device=self.device)
        for value in self.reward_terms.values():
            reward += value
        return reward

    def _stair_diagnostics(self, before_wheel_xy):
        """Terminal-safe axle transport, lane containment and real contacts.

        Progress follows the mean of the two wheel centers along course/world
        X. Reward velocity uses their world-XY finite difference, with zero Z
        because the task rewards planar transport. Body pitching over wheels
        blocked at a riser must not earn forward-progress or speed rewards.
        """
        wheel_xy = self.rb_states[:, self.wheel_indices, :2].mean(1)
        delta_xy = wheel_xy-before_wheel_xy
        self.stair_delta_x = delta_xy[:, 0]
        self.stair_transport_velocity[:, :2] = delta_xy/self.dt
        self.stair_transport_velocity[:, 2] = 0.
        origins = self.terrain_origins[self.environment_indices, self.terrain_levels]
        advanced = self.stair_progress > self.stair_best_progress+.0002
        self.stair_stall_steps = torch.where(advanced, torch.zeros_like(self.stair_stall_steps),
                                              self.stair_stall_steps+1)
        self.stair_best_progress = torch.maximum(self.stair_best_progress, self.stair_progress)
        contact_norm = torch.linalg.vector_norm(self.contact_forces, dim=-1)
        self.stair_base_contact = contact_norm[:, self.body_names.index("base_link")] > 1.0
        wheel_states = self.rb_states[:, self.wheel_indices]
        wheel_ground = self.terrain_model.heights_at(wheel_states[:, :, :2],
                                                      self.environment_indices, self.terrain_levels)
        wheel_height_valid = ((wheel_states[:, :, 2]-wheel_ground-WHEEL_RADIUS).abs() < .025).all(-1)
        wheel_contact = (contact_norm[:, self.wheel_indices] > 1.0).all(-1)
        nonwheel = torch.ones(self.num_bodies, dtype=torch.bool, device=self.device)
        nonwheel[self.wheel_indices] = False
        no_body_support = (contact_norm[:, nonwheel] <= 1.0).all(-1)
        lateral = (self.root_states[:, 1]-origins[:, 1]).abs()
        self.stair_success = ((wheel_states[:, :, 0]-origins[:, None, 0]).min(-1).values
                              > self.terrain_model.finish_x)
        self.stair_success &= (lateral < self.terrain_model.lane_half_width-.15)
        self.stair_success &= wheel_height_valid & wheel_contact & no_body_support
        return {
            "lane": lateral > self.terrain_model.lane_half_width-.12,
            "stalled": self.stair_stall_steps > 300,
            "base_contact": contact_norm[:, self.body_names.index("base_link")] > 20.0,
        }

    # ---------- 控制：动作只在 step() 入口更新，反馈在物理子步更新 ----------

    def _hip_targets(self):
        """Default shared leg length; a task may provide independent left/right targets."""
        return hip_targets(self.commands[:, 3])

    def _leg_support_bias(self):
        return (hip_support_torques(self.dof_state[:, self.action_indices[:4], 0],
                                    self.leg_feedforward_force)
                if self.leg_feedforward_force else None)

    def _hip_pd_torques(self, targets):
        return hip_pd_torques(self.dof_state[:, self.action_indices[:4], 0],
                              self.dof_state[:, self.action_indices[:4], 1],
                              targets, self.leg_kp, self.leg_kd, self.leg_differential_kd)

    def _extra_step_info(self):
        """Task diagnostics captured before automatic physical resets."""
        return {}

    def _clip_actions(self, actions):
        """Default action/history clip; execution adapters may opt in explicitly."""
        return actions.clamp(-100, 100)

    def step(self, actions):
        """执行一个控制周期，保留终止前诊断，并自动重置终止机器人。"""
        if self.closed:
            raise RuntimeError("Environment is closed")
        if actions.shape != (self.num_envs, self.num_actions) or not bool(torch.isfinite(actions).all()):
            raise ValueError("Actions must have shape (num_envs, 6) and be finite")
        self.actions.copy_(self._clip_actions(actions.to(self.device)))
        before_wheel_xy = (self.rb_states[:, self.wheel_indices, :2].mean(1).clone()
                           if self.terrain_model is not None else None)
        # 1. 动作 → 控制目标 → 多个物理子步（默认 50 Hz / 2 kHz）。
        effort, targets = self._prepare_control()
        peak_error, torque_peak, saturation, hip_overload = self._simulate_control(effort, targets)

        # 2. 刷新派生状态和当前观测，再计算奖励与结束原因。
        self.episode_length_buf += 1
        self._kinematics()
        yaw_delta = self.yaw-self.last_yaw
        self.total_yaw += torch.atan2(torch.sin(yaw_delta), torch.cos(yaw_delta))
        self.last_yaw.copy_(self.yaw)
        if self.wheel_control == "heading":
            from omniloco.core.control.wheel_control import bounded_heading_target
            self.target_yaw.copy_(bounded_heading_target(
                self.total_yaw, self.target_yaw, self.commands[:, 2], self.dt))
        else:
            self.target_yaw += self.commands[:, 2] * self.dt
        self._observations()
        finite = torch.isfinite(self.obs_buf).all(-1) & torch.isfinite(self.rb_states).all(dim=-1).all(dim=-1)
        bad_loop = (peak_error > TERMINATION_LOOP_ERROR).any(-1)
        termination_reasons = {
            "pitch": self.pitch.abs() > (.65 if self.terrain_model is not None else TERMINATION_TILT),
            "roll": self.roll.abs() > TERMINATION_TILT,
            "nonfinite": ~finite,
            "geometry": ~self.geometry_valid,
            "loop": bad_loop,
        }
        if self.terrain_model is not None:
            termination_reasons.update(self._stair_diagnostics(before_wheel_xy))
        terminated = torch.stack(list(termination_reasons.values())).any(dim=0)
        terrain_success = torch.zeros_like(terminated)
        if self.terrain_model is not None:
            self.stair_success &= ~terminated
            terrain_success = self.stair_success.clone()
            self.stair_success_count += terrain_success.long()
        time_out = self.episode_length_buf >= self.max_episode_length
        rewards = self._rewards(terminated)
        # Do not let a failed simulation poison PPO; termination remains visible.
        rewards = torch.where(finite, rewards, torch.full_like(rewards, -100.0))
        self.episode_returns += rewards
        dones = terminated | time_out | terrain_success
        self.reset_buf.copy_(dones)
        info = {"time_outs": time_out & ~terminated & ~terrain_success, "loop_error_max": peak_error.max(),
                "terrain_success": terrain_success,
                "physical_failures": terminated.clone(),
                "loop_error": peak_error.clone(), "loop_failures": bad_loop.sum(),
                "pre_reset_root_states": self.root_states.clone(),
                "pre_reset_leg_length": torch.stack((self.length_l, self.length_r), dim=-1).clone(),
                "pre_reset_leg_theta": torch.stack((self.theta_l, self.theta_r), dim=-1).clone(),
                "pre_reset_dof_positions": self.dof_state[:, :, 0].clone(),
                "pre_reset_passive_limit_margin": self.passive_limit_margin.clone(),
                "pre_reset_pitch": self.pitch.clone(),
                "pre_reset_roll": self.roll.clone(),
                "pre_reset_commands": self.commands.clone(),
                "pre_reset_ang_vel": self.ang_vel.clone(),
                "pre_reset_applied_torques": self.torques[:, self.action_indices].clone(),
                "pre_reset_previous_torques": self.last_applied_torques.clone(),
                "pre_reset_peak_abs_torques": torque_peak,
                "pre_reset_torque_saturation_fraction": saturation,
                "pre_reset_hip_over_continuous_fraction": hip_overload,
                "pre_reset_hip_peak_budget_remaining_s": (self.hip_peak_steps-self.hip_overload_steps).clamp_min(0)*self.physics_dt,
                "pre_reset_torque_limits": self.effective_torque_limits.clone(),
                "termination_reasons": termination_reasons,
                "reward_terms": {name: value.clone() for name, value in self.reward_terms.items()},
                "approximate_loop": True}
        if self.terrain_model is not None:
            info.update(terrain_level=self.terrain_levels.clone(),
                        terrain_progress=self.stair_progress.clone(),
                        terrain_ground_height=self.stair_ground_height.clone(),
                        terrain_transport_velocity_world_m_per_s=self.stair_transport_velocity.clone(),
                        terrain_progress_source="mean wheel-center X relative to selected course origin",
                        terrain_ground_height_source="mean terrain height underneath the two wheel centers",
                        terrain_best_progress=self.stair_best_progress.clone(),
                        terrain_success_count=self.stair_success_count.clone(),
                        pre_reset_wheel_states=self.rb_states[:, self.wheel_indices].clone(),
                        pre_reset_contact_forces=self.contact_forces.clone())
        info.update(self._extra_step_info())
        # 3. 先保存终止前信息，再重置对应环境；其余环境的历史不前移。
        ids = dones.nonzero(as_tuple=False).flatten()
        self.last_actions.copy_(self.actions)
        self.last_applied_torques.copy_(self.torques[:, self.action_indices])
        if len(ids):
            info["episode"] = {"reward": self.episode_returns[ids].mean(),
                "length": self.episode_length_buf[ids].float().mean(),
                "loop_error_max": peak_error[ids].max()}
            info["terminal_observation"] = self.obs_buf[ids].clone()
            info["terminal_env_ids"] = ids.clone()
            step_obs = self.obs_buf.clone()
            if self.terrain_model is not None and self.stair_curriculum:
                promote = terrain_success[ids].long()
                demote = (terminated[ids] & (self.stair_progress[ids] < self.terrain_model.finish_x*.5)).long()
                self.terrain_levels[ids] = (self.terrain_levels[ids]+promote-demote).clamp(self.stair_min_level, self.stair_max_level)
            self._reset_idx(ids)
            # Updating derived arrays is read-only and must not advance survivors' history.
            self._kinematics()
            reset_obs = self._observations(advance_history=False)
            step_obs[ids] = reset_obs[ids]
            self.obs_buf = step_obs
            self.history[ids, -1] = self.slice_obs[ids]
        # 4. 最后准备下一拍指令；本拍奖励始终对应本拍实际使用的指令。
        info["command_resamples"] = self._advance_random_commands(dones)
        if self.viewer is not None:
            # 慢于实时的仿真也按墙钟时间刷新画面，不把绘图FPS再次乘以仿真速度比。
            self.viewer_elapsed += self.dt
            frame_time = time.perf_counter()
            due = (frame_time - self.viewer_last_draw >= self.viewer_frame_period
                   if self.viewer_wall_clock else self.viewer_elapsed >= self.viewer_frame_period)
            if due:
                self.viewer_elapsed %= self.viewer_frame_period
                self.gym.step_graphics(self.sim)
                self.gym.draw_viewer(self.viewer, self.sim, self.viewer_show_collisions)
                self.viewer_last_draw = frame_time
                self.render_count += 1
            # 控制仍逐步执行；快于实时才等待，绘图可以独立跳帧。
            if self.viewer_wall_clock or due:
                self.gym.sync_frame_time(self.sim)
        return self.obs_buf, None, rewards, dones, info

    def _prepare_control(self):
        """把六维动作转换为腿部目标和轮子力矩；关节顺序见 ACTION_JOINTS。"""
        self.torques.zero_()
        effort = self.actions * self.actions.new_tensor(ACTION_SCALES)
        if self.leg_control == "hip_target":
            effort[:, :4] = 0.0
        if self.wheel_control == "heading":
            from omniloco.core.control.wheel_control import balance_heading_torques
            effort[:, 4:] = balance_heading_torques(
                self.wheel_balance_scale*effort[:, 4:], self.total_yaw-self.target_yaw,
                self.ang_vel[:, 2]-self.commands[:, 2], self.ang_vel[:, 1],
                self.heading_kp, self.heading_kd, self.wheel_pitch_damping, WHEEL_TORQUE_LIMIT)
        elif self.heading_kp or self.heading_kd:
            # 左右轮轴镜像：同号关节力矩产生转向，异号产生前后运动。
            # 航向目标由转向速度积分得到，不能把转向指令始终拉回初始朝向。
            heading_bias = (self.heading_kp*(self.total_yaw-self.target_yaw)
                            +self.heading_kd*(self.ang_vel[:, 2]-self.commands[:, 2])).clamp(-1.0, 1.0)
            effort[:, 4:] -= heading_bias[:, None]
        self.torques[:, self.action_indices] = effort.clamp(-self.torque_limits, self.torque_limits)
        targets = self._hip_targets() if self.leg_control in ("hip_pd", "hip_target") else None
        if self.leg_control == "hip_target":
            targets = (targets+self.hip_target_scale*self.actions[:, :4].clamp(-1, 1)).clamp(self.hip_lower, self.hip_upper)
        return effort, targets

    def _simulate_control(self, effort, targets):
        """执行一个控制周期的 PhysX 子步，返回闭环误差和力矩统计。"""
        # 支撑前馈每个控制步算一次；髋 PD 和闭环力则每个物理步重新计算。
        support_bias = self._leg_support_bias()
        torque_peak = torch.zeros_like(self.actions)
        saturation_sum = torch.zeros_like(self.actions)
        hip_overload_sum = torch.zeros_like(self.actions[:, :4])
        peak_error = torch.zeros_like(self.last_step_loop_error)
        physics_callback = self._physics_step_callback
        for _ in range(self.decimation):
            total = effort.clone()
            if targets is not None:
                # RL 动作在整个控制周期保持，PD 使用子步内最新的关节状态。
                pd = self._hip_pd_torques(targets)
                total[:, :4] += pd
                if support_bias is not None:
                    # 前馈叠加到髋力矩上，与 PD/RL 一起按各关节峰值限幅。
                    total[:, :4] += support_bias
            active, overloaded = self._limit_actuator_torques(total)
            self.torques[:, self.action_indices] = active
            torque_peak = torch.maximum(torque_peak, active.abs())
            saturation_sum += (active.abs() >= self.effective_torque_limits-1e-5).float()
            hip_overload_sum += overloaded.float()
            forces, moments = self.closure.compute(self.rb_states)
            self.gym.apply_rigid_body_force_tensors(self.sim,
                gymtorch.unwrap_tensor(forces), gymtorch.unwrap_tensor(moments), gymapi.ENV_SPACE)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            if targets is not None:
                self.gym.refresh_dof_state_tensor(self.sim)
            if physics_callback is not None:
                physics_callback()
            peak_error = torch.maximum(peak_error, self.closure.errors(self.rb_states))
        self._refresh()
        self.last_step_loop_error.copy_(peak_error)
        saturation = saturation_sum/self.decimation
        return peak_error, torque_peak, saturation, hip_overload_sum/self.decimation

    def _limit_actuator_torques(self, requested):
        """每关节独立计时：累计超连续值 2 秒后，本回合余下时间限到连续力矩。"""
        limits = self.torque_limits.expand_as(requested).clone()
        exhausted = self.hip_overload_steps >= self.hip_peak_steps
        limits[:, :4] = torch.where(exhausted, limits.new_tensor(HIP_CONTINUOUS_TORQUE), limits[:, :4])
        active = requested.clamp(-limits, limits)
        overloaded = active[:, :4].abs() > HIP_CONTINUOUS_TORQUE+1e-6
        self.hip_overload_steps += overloaded.long()
        self.effective_torque_limits.copy_(limits)
        return active, overloaded

    # ---------- 回合与指令：只重置结束的环境，不清空其他环境的历史 ----------

    def _reset_idx(self, ids):
        """只恢复指定机器人，避免改动其他机器人的状态与历史。"""
        if self.terrain_model is not None:
            target_xy = self.terrain_origins[ids, self.terrain_levels[ids], :2]
            shift = target_xy-self.default_root_states[ids, :2]
            self.default_root_states[ids, :2] = target_xy
            self.default_rb_states[ids, :, :2] += shift[:, None, :]
        self.root_states[ids] = self.default_root_states[ids]
        self.dof_state[ids, :, 0] = self.default_dof_pos
        self.dof_state[ids, :, 1] = 0.0
        actor_ids = self.actor_ids[ids].contiguous()
        self.gym.set_actor_root_state_tensor_indexed(self.sim, self._root_tensor,
                                                    gymtorch.unwrap_tensor(actor_ids), len(ids))
        self.gym.set_dof_state_tensor_indexed(self.sim, self._dof_tensor,
                                             gymtorch.unwrap_tensor(actor_ids), len(ids))
        # The rigid-body tensor is a cache; FK is updated by PhysX on the next simulate.
        # Restore its matching initial state so no stale terminal wrench is applied.
        self.rb_states[ids] = self.default_rb_states[ids]
        self.episode_length_buf[ids] = 0
        self.hip_overload_steps[ids] = 0
        self.effective_torque_limits[ids] = self.torque_limits
        self.episode_returns[ids] = 0
        self.actions[ids] = 0
        self.last_actions[ids] = 0
        self.last_applied_torques[ids] = 0
        self.history[ids] = 0
        self.target_yaw[ids] = 0
        self.total_yaw[ids] = 0
        self.last_yaw[ids] = 0
        self.stair_stall_steps[ids] = 0
        self.stair_best_progress[ids] = 0
        self.stair_progress[ids] = 0
        self.stair_transport_velocity[ids] = 0
        self.commands[ids] = self.default_command
        self.command_targets[ids] = self.default_command
        self.command_age_steps[ids] = 0
        if self.random_commands:
            self._sample_command_targets(ids)
            self.commands[ids] = self.command_targets[ids]
            if self.linear_acceleration > 0:
                self.commands[ids, :2] = 0.0
            if self.yaw_acceleration > 0:
                self.commands[ids, 2] = 0.0

    def _sample_command_targets(self, ids):
        fraction = self.zero_command_fraction if self.command_resample_steps else 0.0
        self.command_targets[ids] = sample_command_targets(
            len(ids), self.device, self.forward_speed_range, self.yaw_speed_range,
            self.leg_length_range, fraction)

    def _advance_random_commands(self, dones):
        if not self.random_commands:
            return 0
        survivors = ~dones
        resamples = 0
        if self.command_resample_steps:
            self.command_age_steps[survivors] += 1
            due = survivors & (self.command_age_steps >= self.command_resample_steps)
            if bool(due.any()):
                ids = due.nonzero(as_tuple=False).flatten()
                self._sample_command_targets(ids)
                self.command_age_steps[ids] = 0
                resamples = len(ids)
        updated = slew_commands(self.commands, self.command_targets, self.dt,
                                self.linear_acceleration, self.yaw_acceleration, self.leg_length_rate)
        self.commands[survivors] = updated[survivors]
        self._refresh_command_observations()
        return resamples

    def reset(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self.reset_buf.zero_()
        self._kinematics()
        self._observations(advance_history=False)
        self.history[:, -1] = self.slice_obs
        return self.obs_buf, None

    def get_observations(self):
        return self.obs_buf

    def set_commands(self, commands):
        """Update the current command without advancing physics or history.

        Interactive inputs arrive between control steps. Only the most recent
        frame is edited; the five earlier frames keep their original commands.
        """
        value = torch.as_tensor(commands, device=self.device, dtype=torch.float32)
        if value.shape == (4,):
            value = value.unsqueeze(0).expand(self.num_envs, -1)
        if value.shape != (self.num_envs, 4) or not bool(torch.isfinite(value).all()):
            raise ValueError("Commands must be finite with shape [4] or [num_envs,4]")
        if bool(((value[:, 3] < MIN_LEG_LENGTH) | (value[:, 3] > MAX_LEG_LENGTH)).any()):
            raise ValueError("Commanded leg length must be in [{},{}] m".format(MIN_LEG_LENGTH, MAX_LEG_LENGTH))
        self.commands.copy_(value)
        self.command_targets.copy_(value)
        self._refresh_command_observations()
        return self.obs_buf

    def _refresh_command_observations(self):
        """Refresh the newest command fields without advancing frame history."""
        self.slice_obs[:, 9:13] = self.commands * self.commands.new_tensor([1.5, 0.5, 1.0, 5.0])
        self.slice_obs[:, 29] = (self.lin_vel[:, 0]-self.commands[:, 0])*1.5
        self.obs_buf[:, -self.observation_frame_size:] = self.slice_obs
        self.history[:, -1] = self.slice_obs

    def get_privileged_observations(self):
        return None

    def create_training_metrics(self):
        """Keep robot diagnostics and curriculum state outside the PPO engine."""
        from omniloco.backends.isaacgym.metrics import WheelLegTrainingMetrics

        return WheelLegTrainingMetrics(self)

    def close(self):
        if self.closed:
            return
        if self.viewer is not None:
            self.gym.destroy_viewer(self.viewer)
            self.viewer = None
        if self.sim is not None:
            self.gym.destroy_sim(self.sim)
            self.sim = None
        self.closed = True


def validated_range(values, name, lower=None, upper=None):
    if len(values) != 2 or not all(math.isfinite(float(x)) for x in values):
        raise ValueError("{} range must contain two finite values".format(name))
    low, high = map(float, values)
    if low > high or (lower is not None and low < lower) or (upper is not None and high > upper):
        raise ValueError("Invalid {} range".format(name))
    return low, high
