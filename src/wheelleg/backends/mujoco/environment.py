"""CPU MuJoCo environment for sensor-only fine tuning.

Physics truth is used for reward/termination/reporting only. Policy observations
and outer-loop feedback use the same noisy, delayed IMU/encoder contract as Gym.
"""

from copy import copy, deepcopy
import math
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import torch
from wheelleg.backends.mujoco.build_model import build, ROOT
from wheelleg.core.model.initial_pose import make_initial_pose
from wheelleg.core.observations.sensors import (
    SensorSampler,
    encoder_leg_state,
    build_sensor_frame,
)
from wheelleg.core.observations.odometry import EncoderPositionSampler
from wheelleg.core.control.encoder_hold import EncoderHold
from wheelleg.core.control.leg_control import (
    hip_targets,
    hip_pd_torques,
    hip_support_torques,
)
from wheelleg.core.control.base_execution import make_execution
from wheelleg.core.control.commands import slew_commands
from wheelleg.core.model.robot_spec import resolve_robot_spec
from wheelleg.core.rewards.standing import LOW_SPEED_TRACKING, low_speed_tracking_reward, standing_reward


class MujocoWheelLeg:
    num_obs, num_actions, device, viewer = 132, 6, "cpu", None

    def __init__(
        self,
        config,
        num_envs=4,
        seed=42,
        episode_seconds=16.0,
        training=False,
        terrain="flat",
        wave_height=0.005,
        wave_length=0.4,
        flight_compliance=False,
        ramp_height=0.03,
        flight_mode="support",
        robot=None,
        h723_spin_calibration=False,
    ):
        self.flight_mode = flight_mode
        self.h723_spin_calibration = h723_spin_calibration
        self.config = deepcopy(config)
        self.environment_config = deepcopy(config)
        self.robot = resolve_robot_spec(robot or config.get("robot"))
        self.num_envs = num_envs
        self.seed = seed
        self.training = training
        self.rng = np.random.default_rng(seed)
        self.train_low_speed = training == LOW_SPEED_TRACKING
        if self.train_low_speed:
            low, high = config["commands"]["forward_speed_range"]
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError("Low-speed training requires a finite forward speed range")
            self.training_forward_speed_range = (low, high)
            self.drive_start_s = torch.zeros(num_envs)
            self.drive_speed = torch.zeros(num_envs)
        model_path = build(
            self.robot.asset_root / f"mujoco/{terrain}.xml",
            terrain, wave_height, wave_length,
            flight_imu=flight_compliance, ramp_height=ramp_height,
            robot=self.robot,
        )
        self.fixture = config.get("bench_fixture")
        if self.fixture is not None:
            if self.fixture.get("kind") != "rigid_support_bound":
                raise ValueError("Unknown diagnostic fixture")
            tree = ET.parse(model_path)
            ET.SubElement(tree.getroot().find("worldbody"), "body", name="bench_anchor", mocap="true")
            ET.SubElement(tree.getroot().find("equality"), "weld", name="bench_support",
                          body1=self.robot.root_body, body2="bench_anchor", relpose="0 0 0 1 0 0 0",
                          solref=".002 1")
            self.model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
            self.fixture_id = self.model.equality("bench_support").id
            self.anchor_id = self.model.body_mocapid[self.model.body("bench_anchor").id]
        else:
            self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.dt = 0.002
        self.physics_dt = self.model.opt.timestep
        self.substeps = round(self.dt / self.physics_dt)
        assert abs(self.substeps * self.physics_dt - self.dt) < 1e-10
        self.max_episode_length = round(episode_seconds / self.dt)
        self.metadata = self.robot.load_loop_metadata()
        names = self.robot.active_joints
        self.qi = np.array([self.model.joint(n).qposadr[0] for n in names])
        self.vi = np.array([self.model.joint(n).dofadr[0] for n in names])
        self._apply_joint_physics(config)
        self._configure_friction_randomization(config.get("friction_randomization"))
        self.data = [mujoco.MjData(model) for model in self.models]
        self.base = self.model.body(self.robot.root_body).id
        self.initial_length = float(config["env"]["initial_leg_length"])
        self.initial_pose = make_initial_pose(
            self.robot.urdf_path,
            self.metadata,
            self.initial_length,
            balance_initial_com=True,
            joint_positions_override=config.get("bench_initial_joints"),
        )
        self.c = config["control"]
        s = config["sensors"]
        c = self.c
        self.sensor = SensorSampler(
            num_envs, "cpu", s["delay_steps"], s["noise_std"], s["bias_std"], seed
        )
        self.wheel_sensor = EncoderPositionSampler(
            num_envs,
            "cpu",
            s["delay_steps"],
            s["wheel_angle_noise_std"],
            s["wheel_angle_bias_std"],
            seed,
        )
        self.hold = EncoderHold(
            num_envs,
            "cpu",
            0.09 if "rainforce" in config else 0.08,
            c["encoder_hold_position_kp"],
            c["encoder_hold_heading_kp"],
            c["encoder_hold_speed_limit"],
            c["encoder_hold_yaw_limit"],
            c["encoder_hold_height_slope"],
            c["encoder_hold_turn_reference_scale"],
            c["encoder_hold_gyro_heading"],
            self.dt,
        )
        self.actions = torch.zeros(num_envs, 6)
        self.history = torch.zeros(num_envs, 5, 22)
        self.commands = torch.zeros(num_envs, 4)
        self.commands[:, 3] = self.initial_length
        self.targets = self.commands.clone()
        self.budget = torch.zeros(num_envs, 4)
        self.ramp_landing_steps = torch.zeros(num_envs, dtype=torch.long)
        self.ramp_start_s = torch.full((num_envs,), 2.0)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.returns = torch.zeros(num_envs)
        self.obs = torch.zeros(num_envs, 132)
        self.flight = None
        if flight_compliance:
            from wheelleg.backends.mujoco.flight import FlightCompliance

            self.flight = FlightCompliance(num_envs, self.dt, seed)
        self.last_regen_j = torch.zeros(num_envs, 6)
        self.stand_start_xy = torch.zeros(num_envs, 2)
        self.last_speed_peak = torch.zeros(num_envs, 6)
        self.execution = make_execution(
            config, num_envs, self.physics_dt, device="cpu", robot=self.robot
        )
        if self.execution is not None and flight_compliance:
            raise ValueError("Execution chain and flight compliance cannot be combined")
        # Retain `.rainforce` attribute alias for backward compatibility.
        self.rainforce = self.execution
        self.reset()

    def _apply_joint_physics(self, config):
        """Apply optional joint frictionloss, damping, armature, and floor friction."""
        jp = dict(config.get("joint_physics") or {})
        exec_jp = (config.get("execution") or {}).get("joint_physics")
        if isinstance(exec_jp, dict):
            jp = {**exec_jp, **jp}
        if not jp:
            return
        for idx in self.vi[:4]:
            if "hip_frictionloss_nm" in jp:
                self.model.dof_frictionloss[idx] = float(jp["hip_frictionloss_nm"])
            if "hip_damping" in jp:
                self.model.dof_damping[idx] = float(jp["hip_damping"])
            if "hip_armature" in jp:
                self.model.dof_armature[idx] = float(jp["hip_armature"])
        for idx in self.vi[4:]:
            if "wheel_frictionloss_nm" in jp:
                self.model.dof_frictionloss[idx] = float(jp["wheel_frictionloss_nm"])
            if "wheel_damping" in jp:
                self.model.dof_damping[idx] = float(jp["wheel_damping"])
            if "wheel_armature" in jp:
                self.model.dof_armature[idx] = float(jp["wheel_armature"])
        if "wheel_left_frictionloss_nm" in jp:
            self.model.dof_frictionloss[self.vi[4]] = float(jp["wheel_left_frictionloss_nm"])
        if "wheel_right_frictionloss_nm" in jp:
            self.model.dof_frictionloss[self.vi[5]] = float(jp["wheel_right_frictionloss_nm"])
        if "floor_friction" in jp:
            floor_id = self.model.geom("floor").id
            self.model.geom_friction[floor_id, 0] = float(jp["floor_friction"])

    def _configure_friction_randomization(self, ranges):
        if ranges is None:
            ranges = {}
        supported = {"wheel_frictionloss_nm", "wheel_ground_friction"}
        if not isinstance(ranges, dict) or ranges.keys() - supported:
            raise ValueError("friction_randomization accepts wheel_frictionloss_nm and wheel_ground_friction ranges")
        for name, bounds in ranges.items():
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds) or
                    not 0 <= bounds[0] <= bounds[1]):
                raise ValueError(f"{name} needs an ordered, finite, nonnegative [min, max] range")
        self.friction_ranges = ranges
        self.models = [self.model] * self.num_envs
        if not ranges:
            return

        # MjData holds episode state; friction lives in MjModel. Give each
        # randomized environment its own model, keeping model 0 for viewers.
        self.models[1:] = [copy(self.model) for _ in range(self.num_envs - 1)]
        self.friction_rng = np.random.default_rng(np.random.SeedSequence(self.seed).spawn(1)[0])
        if "wheel_ground_friction" in ranges:
            wheel_bodies = [self.model.body(name).id for name in self.robot.wheel_bodies]
            contact_geom = (self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0)
            wheel_geom = np.isin(self.model.geom_bodyid, wheel_bodies) & contact_geom
            ground_geom = (self.model.geom_bodyid == 0) & contact_geom
            if not np.isin(wheel_bodies, self.model.geom_bodyid[wheel_geom]).all() or not ground_geom.any():
                raise ValueError("Wheel-ground friction randomization requires wheel and ground collision geoms")
            self.friction_contact_geoms = np.flatnonzero(wheel_geom | ground_geom)
            if (np.isin(self.model.pair_geom1, self.friction_contact_geoms) &
                    np.isin(self.model.pair_geom2, self.friction_contact_geoms)).any():
                raise ValueError("Explicit wheel-ground contact pairs override geom friction")

    def _sample_friction(self, model):
        ranges = self.friction_ranges
        if "wheel_frictionloss_nm" in ranges:
            model.dof_frictionloss[self.vi[4:]] = self.friction_rng.uniform(
                *ranges["wheel_frictionloss_nm"], size=2)
        if "wheel_ground_friction" in ranges:
            # Set both sides of the contact so geom mixing cannot clamp a
            # sampled low coefficient to a fixed tire or ground coefficient.
            model.geom_friction[self.friction_contact_geoms, 0] = self.friction_rng.uniform(
                *ranges["wheel_ground_friction"])

    def sampled_friction(self):
        samples = {}
        if "wheel_frictionloss_nm" in self.friction_ranges:
            samples["wheel_frictionloss_nm"] = [m.dof_frictionloss[self.vi[4:]].tolist() for m in self.models]
        if "wheel_ground_friction" in self.friction_ranges:
            geom = self.friction_contact_geoms[0]
            samples["wheel_ground_friction"] = [float(m.geom_friction[geom, 0]) for m in self.models]
        return samples

    @staticmethod
    def tensor(value):
        return torch.tensor(np.asarray(value).copy(), dtype=torch.float32)

    def joints(self):
        return (
            self.tensor([d.qpos[self.qi] for d in self.data]),
            self.tensor([d.qvel[self.vi] for d in self.data]),
        )

    def physical(self):
        angles = []
        velocities = []
        for model, d in zip(self.models, self.data):
            R = d.xmat[self.base].reshape(3, 3)
            angles.append(
                [
                    np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0])),
                    np.arctan2(R[2, 1], R[2, 2]),
                ]
            )
            v = np.zeros(6)
            mujoco.mj_objectVelocity(
                model, d, mujoco.mjtObj.mjOBJ_XBODY, self.base, v, 1
            )
            velocities.append(v)
        return self.tensor(angles), self.tensor(velocities)

    def truth(self):
        q, v = self.joints()
        angles, velocity = self.physical()
        legs = encoder_leg_state(q[:, :4], v[:, :4], robot=self.robot)
        return torch.cat(
            (
                angles[:, :1],
                velocity[:, 1:3],
                legs[:, :, 0],
                legs[:, :, 1],
                legs[:, :, 2],
                legs[:, :, 3],
                v[:, 4:] * torch.tensor(self.robot.wheel_forward_signs),
            ),
            1,
        )

    def acceleration(self):
        return np.array([d.sensor("flight_accel").data.copy() for d in self.data])

    def diagnostic_wheel_normal(self):
        """Ground truth for reporting only; never control/observation feedback."""
        body_ids = [self.model.body(n).id for n in self.robot.wheel_bodies]
        floor = self.model.geom("floor").id
        result = np.zeros((self.num_envs, 2))
        for i, (model, d) in enumerate(zip(self.models, self.data)):
            for j in range(d.ncon):
                contact = d.contact[j]
                if floor not in (contact.geom1, contact.geom2):
                    continue
                other = contact.geom2 if contact.geom1 == floor else contact.geom1
                body = self.model.geom_bodyid[other]
                if body in body_ids:
                    force = np.zeros(6)
                    mujoco.mj_contactForce(model, d, j, force)
                    result[i, body_ids.index(body)] += force[0]
        return self.tensor(result)

    def reset_ids(self, ids):
        for i in ids.tolist():
            model, d = self.models[i], self.data[i]
            if self.friction_ranges:
                self._sample_friction(model)
            mujoco.mj_resetData(model, d)
            pose = self.initial_pose
            d.qpos[:3] = pose["root_position"]
            q = pose["root_quaternion_xyzw"]
            d.qpos[3:7] = [q[3], *q[:3]]
            for name, v in pose["joint_positions"].items():
                d.qpos[self.model.joint(name).qposadr[0]] = v
            if self.fixture is not None:
                d.mocap_pos[self.anchor_id] = d.qpos[:3]
                d.mocap_quat[self.anchor_id] = d.qpos[3:7]
                d.eq_active[self.fixture_id] = True
            mujoco.mj_forward(model, d)
        if self.flight is not None:
            self.flight.reset(ids.numpy(), self.acceleration())
        self.actions[ids] = 0
        self.stand_start_xy[ids] = self.tensor([self.data[i].qpos[:2] for i in ids.tolist()])
        self.history[ids] = 0
        self.budget[ids] = 0
        self.commands[ids] = torch.tensor([0.0, 0.0, 0.0, self.initial_length])
        self.targets[ids] = self.commands[ids]
        self.ramp_landing_steps[ids] = 0
        if self.training == "ramp":
            # Vary arrival timing without changing commanded speed or acceleration.
            self.ramp_start_s[ids] = self.tensor(self.rng.uniform(1.5, 2.3, len(ids)))
        if self.train_low_speed:
            self.drive_start_s[ids] = self.tensor(self.rng.uniform(1.5, 2.5, len(ids)))
            self.drive_speed[ids] = self.tensor(
                self.rng.uniform(*self.training_forward_speed_range, len(ids))
            )
        self.episode_length_buf[ids] = 0
        self.returns[ids] = 0
        self.hold.reset(ids)
        self.sensor.reset(ids, self.truth())
        q, _ = self.joints()
        self.wheel_sensor.reset(ids, q[:, 4:])
        if self.rainforce is not None:
            _, velocity = self.joints()
            self.rainforce.reset(ids, q, velocity, self.truth())

    def observe(self, advance=True, ids=None):
        previous_obs = self.obs.clone()
        observed = torch.ones(self.num_envs, dtype=torch.bool)
        if ids is not None:
            observed.zero_()
            observed[ids] = True
        q, _ = self.joints()
        if advance:
            # Hardware feedback arrives at1kHz. The observer snapshot and Actor
            # are read at500Hz; the Actor retains its original2ms sensor delay.
            self.sensor.advance(self.rainforce.feedback_sensors if self.rainforce is not None else self.truth())
            self.wheel_sensor.advance(self.rainforce.feedback_q[:, 4:] if self.rainforce is not None else q[:, 4:])
        self.hold.update(
            self.sensor.queue[:, -1] if self.rainforce is not None else self.sensor.sample,
            self.wheel_sensor.queue[:, -1] if self.rainforce is not None else self.wheel_sensor.sample,
            self.commands,
            self.targets,
            observed & ~self.flight.air if self.flight is not None else observed,
        )
        ref = self.commands.clone()
        f, y = self.hold.corrections(self.commands, self.targets)
        ref[:, 0] += f
        ref[:, 2] += y
        if self.h723_spin_calibration:
            self._calibrate_h723_spin_reference(ref)
        frame = build_sensor_frame(self.sensor.sample, ref, self.actions)
        self.obs = torch.cat((self.history.reshape(self.num_envs, -1), frame), 1)
        if advance:
            self.history[:, :-1] = self.history[:, 1:].clone()
            self.history[:, -1] = frame
        if ids is not None:
            self.obs[~observed] = previous_obs[~observed]
        return self.obs

    def _calibrate_h723_spin_reference(self, reference):
        yaw = self.commands[:, 2]
        spinning = (
            (self.targets[:, 0].abs() < 1e-5)
            & (self.commands[:, 0].abs() < 0.02)
            & (yaw.abs() > 1e-5)
        )
        # The bundled actor couples forward motion into yaw, with different
        # responses for left/right and for different leg lengths. Fit the
        # reference terms from stationary-origin ±1 rad/s MuJoCo trials.
        height_from_nominal_cm = ((self.commands[:, 3] - 0.09) * 100).clamp(-1, 1)
        left = yaw >= 0
        forward_gain = torch.where(
            left, -0.48 + 0.18 * height_from_nominal_cm,
            -0.52 + 0.24 * height_from_nominal_cm,
        )
        yaw_gain = torch.where(
            left, 0.745 - 0.045 * height_from_nominal_cm,
            0.978 + 0.027 * height_from_nominal_cm,
        )
        reference[:, 0] += torch.where(spinning, forward_gain * yaw, 0.0)
        yaw_adjustment = (yaw_gain - self.hold.turn_reference_scale) * yaw
        reference[:, 2] += torch.where(spinning, yaw_adjustment, 0.0)

    def reset(self):
        self.reset_ids(torch.arange(self.num_envs))
        return self.observe(False), None

    def get_observations(self):
        return self.obs, None

    def step(self, actions):
        if self.fixture is not None:
            release_ms = self.fixture.get("release_after_commit_ms")
            if release_ms is not None:
                elapsed = self.rainforce.contract.elapsed if self.rainforce is not None else self.episode_length_buf * self.dt
                for i, d in enumerate(self.data):
                    if elapsed[i] * 1000 >= release_ms:
                        d.eq_active[self.fixture_id] = False
        self.actions = actions.detach().clamp(-100, 100).clone()
        c = self.c
        if self.rainforce is not None:
            q, v = self.rainforce.feedback_q, self.rainforce.feedback_v
            heading_error = self.hold.heading_error_rad() if c.get("stationary_heading_kp_nm_rad") else None
            position_error = self.hold.position_error_m() if c.get("stationary_position_to_pitch_rad_m") else None
            phys_angles, phys_vel = self.physical()
            if hasattr(self.rainforce, "set_roll_feedback"):
                self.rainforce.set_roll_feedback(phys_angles[:, 1], phys_vel[:, 0])
            self.rainforce.prepare(self.actions, self.sensor.sample, q, v, c,
                                   self.budget >= self.robot.hip_peak_duration_s,
                                   self.targets, self.commands,
                                   heading_error_rad=heading_error, position_error_m=position_error)
        else:
            # The legacy torque-residual path and the registered execution chain
            # are mutually exclusive. Do not compute torques that are discarded.
            q, _ = self.joints()
            was_air = self.flight.air.clone() if self.flight is not None else None
            blend = (self.flight.update(self.acceleration()) if self.flight is not None
                     else torch.ones(self.num_envs))
            if self.flight is not None:
                changed = (self.flight.air != was_air).nonzero().flatten()
                if len(changed):
                    self.hold.reset(changed)
            support = hip_support_torques(q[:, :4], c["leg_feedforward_force"], robot=self.robot)
            effort = self.actions * torch.tensor(self.robot.action_torque_limits)
            pitch, rate = self.sensor.sample[:, 0], self.sensor.sample[:, 1]
            drive = c["sensor_pitch_rate_kd"] * rate + c["sensor_pitch_guard_kp"] * (
                pitch.sign() * (pitch.abs() - c["sensor_pitch_guard_angle"]).clamp(min=0))
            effort[:, 4] += drive * self.robot.wheel_forward_signs[0]
            effort[:, 5] += drive * self.robot.wheel_forward_signs[1]
            targets = hip_targets(self.commands[:, 3], robot=self.robot)
        self.last_regen_j.zero_()
        self.last_speed_peak.zero_()
        self.last_torque_peak = torch.zeros_like(self.actions)
        rainforce_feedback, rainforce_wheel_rates = [], []
        for _ in range(self.substeps):
            q, v = self.joints()
            if self.rainforce is not None:
                torque = self.rainforce.apply_substep(
                    self.budget >= self.robot.hip_peak_duration_s
                )
                rainforce_feedback.append(self.rainforce.applied_iq.clone())
            else:
                total = effort.clone()
                pd = hip_pd_torques(q[:, :4], v[:, :4], targets,
                                    c["leg_kp"], c["leg_kd"], c["leg_differential_kd"])
                if self.flight is not None and self.flight_mode == "support":
                    total[:, :4] += pd + support * blend[:, None]
                else:
                    # Preserve exact grounded controller; soften hips only in flight.
                    total[:, :4] *= 0.2 + 0.8 * blend[:, None]
                    total[:, :4] += pd * blend[:, None] + support * blend[:, None]
                    total[:, :4] += (0.4 * (targets - q[:, :4]) - 0.08 * v[:, :4]) * (1 - blend[:, None])
                limits = torch.full_like(total, self.robot.wheel_peak_nm)
                limits[:, :4] = torch.where(self.budget >= self.robot.hip_peak_duration_s,
                                              self.robot.hip_continuous_nm, self.robot.hip_peak_nm)
                torque = total.clamp(-limits, limits)
            self.last_regen_j += (-torque * v).clamp(min=0) * self.physics_dt
            self.last_speed_peak = torch.maximum(self.last_speed_peak, v.abs())
            self.budget += (
                torque[:, :4].abs() > self.robot.hip_continuous_nm
            ) * self.physics_dt
            self.last_torque_peak = torch.maximum(self.last_torque_peak, torque.abs())
            for i, (model, d) in enumerate(zip(self.models, self.data)):
                d.qfrc_applied[:] = 0
                d.qfrc_applied[self.vi] = torque[i].numpy()
                mujoco.mj_step(model, d)
            if self.rainforce is not None:
                _, rates = self.joints()
                rainforce_wheel_rates.append(
                    rates[:, 4:] * rates.new_tensor(self.robot.wheel_forward_signs)
                )
                if bool(self.rainforce.feedback_due().any()):
                    for model, d in zip(self.models, self.data):
                        mujoco.mj_forward(model, d)
                    q_feedback, v_feedback = self.joints()
                    self.rainforce.capture_feedback(q_feedback, v_feedback, self.truth())
                else:
                    self.rainforce.capture_feedback()
        for model, d in zip(self.models, self.data):
            mujoco.mj_forward(model, d)
        angles, velocity = self.physical()
        sensor_truth = self.truth()
        # Simulator state appears only in learning targets and diagnostics.
        error = velocity[:, 3] - self.commands[:, 0]
        yaw_error = velocity[:, 2] - self.commands[:, 2]
        legs_error = (sensor_truth[:, 5:7] - self.commands[:, 3:4]).square().mean(1)
        reward = (
            2 * torch.exp(-angles.square().sum(1) / 0.1**2)
            + 2 * torch.exp(-error.square() / 0.08**2)
            + torch.exp(-yaw_error.square() / 0.12**2)
            - 0.5 * velocity[:, 4].square() / 0.05**2
            - 2e3 * legs_error
        )
        finite = torch.tensor(
            [np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() for d in self.data]
        )
        tilt_limit = .35 if self.config.get("balance_training") else .7
        failure = (angles.abs().max(1).values > tilt_limit) | ~finite
        if self.rainforce is not None:
            failure |= self.rainforce.guard_mask != 0
        if self.config.get("balance_training"):
            xy = self.tensor([d.qpos[:2] for d in self.data])
            if self.train_low_speed:
                parked = (self.commands[:, 0].abs() < 1e-6) & (self.targets[:, 0].abs() < 1e-6)
                # Anchor each stop after the deceleration ramp finishes.
                self.stand_start_xy[~parked] = xy[~parked]
                reward = low_speed_tracking_reward(
                    angles, velocity[:, 3:], velocity[:, :3], xy - self.stand_start_xy,
                    legs_error, failure, self.commands[:, 0],
                )
            else:
                reward = standing_reward(
                    angles, velocity[:, 3:], velocity[:, :3], xy - self.stand_start_xy,
                    legs_error, failure,
                )
        self.episode_length_buf += 1
        ramp_success = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.training == "ramp":
            position = self.tensor([d.qpos[:3] for d in self.data])
            # Train toward an interior target, leaving room for sensor variation
            # below the unchanged 0.2-rad playback acceptance threshold.
            reward -= 3 * ((angles[:, 0].abs() - 0.16).clamp(min=0) / 0.05).square()
            # Dampen the onset of a pitch swing, before the angle is already large.
            reward -= 0.15 * velocity[:, 1].square()
            # World position is a learning target only, never actor feedback.
            # Penalize accumulated drift as well as instantaneous lateral speed.
            reward -= 2 * (position[:, 1] / 0.05).square().clamp(max=25)
            safe = (
                (position[:, 0] > 1.1)
                & (position[:, 1].abs() < 0.05)
                & (angles.abs().max(1).values < 0.2)
                & ((velocity[:, 3] - 1.0).abs() < 0.1)
            )
            self.ramp_landing_steps = torch.where(safe, self.ramp_landing_steps + 1, 0)
            ramp_success = self.ramp_landing_steps == 250
            # Reward simulator truth only; no terrain/position enters the actor.
            reward -= 0.02 * (sensor_truth[:, 11:13].abs() / 50).square().sum(1)
            reward += ramp_success * 25
            self.targets[:, 0] = torch.where(
                self.episode_length_buf * self.dt >= self.ramp_start_s, 1.0, 0.0
            )
        timeout = self.episode_length_buf >= self.max_episode_length
        # Keep training through the full evaluation horizon after landing.
        done = failure | timeout
        if not self.config.get("balance_training"):
            reward -= failure * 25.0
        if self.training == "ramp":
            # PPO normalizes advantages, but its shared gradient clipping also
            # includes the Critic. Keep return magnitudes reasonable at 500 Hz.
            reward *= 0.01
        self.returns += reward
        if self.training == "drive":
            for i in range(self.num_envs):
                if self.episode_length_buf[i] % 1500 == 0:
                    self.targets[i, 0] = float(self.rng.choice([0.0, 0.0, -1.0, 1.0]))
        if self.train_low_speed:
            drive_time = self.episode_length_buf * self.dt - self.drive_start_s
            moving = (drive_time >= 0) & (drive_time.remainder(4.5) < 2.0)
            self.targets[:, 0] = torch.where(moving, self.drive_speed, 0.0)
        before_height = self.commands[:, 3].clone()
        self.commands = slew_commands(self.commands, self.targets, self.dt, 0.8, 2.5)
        self.commands[:, 3] = before_height + (
            self.targets[:, 3] - before_height
        ).clamp(-0.01 * self.dt, 0.01 * self.dt)
        obs = self.observe()
        info = dict(
            time_outs=timeout,
            ramp_success=ramp_success,
            physical_failures=failure,
            terminal_observation=obs.clone(),
            angles=angles,
            velocity=velocity,
            leg_error=legs_error,
        )
        if self.train_low_speed:
            info["parked_command"] = parked
        if self.fixture is not None:
            info["fixture_active"] = torch.tensor([bool(d.eq_active[self.fixture_id]) for d in self.data])
        if self.rainforce is not None:
            info["rainforce"] = {k: v.clone() for k, v in self.rainforce.last.items()}
            info["rainforce"]["ideal_iq_feedback_a"] = self.rainforce.applied_iq.clone()
            info["rainforce"]["simulated_iq_feedback_a"] = self.rainforce.applied_iq.clone()
            info["rainforce"]["ideal_iq_feedback_substeps_a"] = torch.stack(rainforce_feedback, 1)
            info["rainforce"]["forward_wheel_substeps_rad_s"] = torch.stack(rainforce_wheel_rates, 1)
            info["rainforce"]["diagnostic_root_pose"] = self.tensor([d.qpos[:7] for d in self.data])
            info["rainforce"]["diagnostic_wheel_normal_n"] = self.diagnostic_wheel_normal()
        if self.config.get("balance_training"):
            quats=self.tensor([d.qpos[3:7] for d in self.data])
            w,x,y,z=quats.unbind(-1)
            gaps=[]
            for d in self.data:
                gaps.append(max(np.linalg.norm(d.site_xpos[self.model.site(c['name']+'_0_'+str(n)).id]-
                    d.site_xpos[self.model.site(c['name']+'_1_'+str(n)).id]) for c in self.metadata['constraints'] for n in (0,1)))
            info['balance']=dict(position=self.tensor([d.qpos[:2] for d in self.data]),angles=angles.clone(),
                linear=velocity[:,3:].clone(),angular=velocity[:,:3].clone(),yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z)),
                legs=sensor_truth[:,5:7].clone(),loop_error=self.tensor(gaps),
                speed_peak=self.last_speed_peak.clone(),torque_peak=self.last_torque_peak.clone())
        if done.any():
            ids = done.nonzero().flatten()
            info["episode"] = dict(
                length=self.episode_length_buf[ids].float().mean(),
                reward=self.returns[ids].mean(),
            )
            self.reset_ids(ids)
            obs = self.observe(False, ids=ids)
        return obs, None, reward, done, info

    def close(self):
        pass
