"""Shared deployment execution chain for Isaac Gym and MuJoCo.

The observed CAN offsets are retained. Subsequent sends use a stated 2 ms
schedule (full send timestamps were not captured). Optional physical current-loop
lag is independent of the firmware target slew. Default zero lag preserves replay.
"""
import math
import torch
from wheelleg.core.control.base_execution import ExecutionChain
from wheelleg.core.control.rainforce import (
    RainForceActuators, RainForceConfig, position_velocity_targets, smoothstep,
)
from wheelleg.core.control.leg_control import hip_targets, hip_support_torques
from wheelleg.core.control.execution_randomization import ExecutionRandomizer
from wheelleg.core.model.current_loop import CurrentLoop
from wheelleg.core.model.robot_spec import resolve_robot_spec
from wheelleg.core.observations.sensors import encoder_leg_state
from wheelleg.core.control.startup_balance import (
    startup_wheel_request, validate_startup_balance_config,
)


def hip_handover_length(elapsed, command_length, startup_length, blend_s, transition_s=0.):
    """Finish transferring the IK length before the startup blend ends."""
    if not transition_s:
        return torch.where(elapsed < blend_s, torch.full_like(elapsed, startup_length), command_length)
    duration = min(transition_s, blend_s)
    phase = smoothstep((elapsed - (blend_s - duration)) / duration)
    return startup_length + phase * (command_length - startup_length)


def moving_pitch_priority_torque(actor_torque, correction, pitch, pitch_rate, target_vx, guard_angle):
    """Remove opposing common-mode torque as a high-speed pitch excursion grows."""
    common = actor_torque.mean(dim=1)
    divergence = pitch * pitch_rate > 0.
    conflict = (common * correction < 0.) & divergence & (target_vx.abs() >= .5)
    blend = smoothstep((pitch.abs() - guard_angle) / .08)
    return torch.where(conflict, blend * common, 0.)


DEFAULT_CAN_GROUPS = ((0.002, (0, 1, 4)), (0.003, (2, 3, 5)))


class RainForceExecution(ExecutionChain):
    def __init__(
        self,
        count,
        physics_dt,
        config,
        device="cpu",
        motor_model=None,
        robot=None,
        can_groups=None,
    ):
        self.robot = resolve_robot_spec(robot)
        self.can_groups = tuple(can_groups) if can_groups is not None else DEFAULT_CAN_GROUPS
        self.contract = RainForceActuators(
            count,
            device=device,
            config=RainForceConfig(**config),
            hip_peak_nm=self.robot.hip_peak_nm,
            hip_continuous_nm=self.robot.hip_continuous_nm,
            hip_peak_duration_s=self.robot.hip_peak_duration_s,
        )
        self.physics_dt = physics_dt
        self.current_loop = CurrentLoop(count, physics_dt, motor_model, device)
        self.applied_iq = self.current_loop.current
        self.wire_iq = torch.zeros(count, 6, device=device)
        self.pending_iq = torch.zeros(count, 6, device=device)
        self.delayed_iq = torch.zeros(count, 6, device=device)
        self._delay_cap = 12
        self._iq_ring = torch.zeros(count, self._delay_cap, 6, device=device)
        self._iq_slot = torch.zeros(count, dtype=torch.long, device=device)
        mm = dict(motor_model or {})
        fixed_delay = int(mm.get('exec_delay_steps', 0))
        self._exec_delay_range = mm.get('exec_delay_steps_range')
        self._exec_delay_enabled = (fixed_delay > 0) or (self._exec_delay_range is not None)
        self._iq_delay_steps = torch.full((count,), fixed_delay, dtype=torch.long, device=device)
        self._row_idx = torch.arange(count, device=device, dtype=torch.long)
        self._delay_rng = torch.Generator(device=device).manual_seed(7717)
        self.substep = torch.zeros(count, dtype=torch.long, device=device)
        self.warmup = torch.zeros(count, dtype=torch.long, device=device)
        self.first_commit = torch.ones(count, dtype=torch.bool, device=device)
        self.feedback_q = torch.zeros(count, 6, device=device)
        self.raw_wheel_v = torch.zeros(count, 2, device=device)
        self.feedback_v = torch.zeros(count, 6, device=device)
        self.feedback_sensors = torch.zeros(count, 13, device=device)
        self.wheel_feedback_initialized = torch.zeros(count, dtype=torch.bool, device=device)
        self.feedback_tick = torch.zeros(count, dtype=torch.long, device=device)
        self.feedback_sample_tick = torch.zeros(count, dtype=torch.long, device=device)
        self.last = {}
        self.graph_safe = False
        self.randomization = ExecutionRandomizer(count, device)
        self.kp_scale = self.randomization.kp_scale
        self.kd_scale = self.randomization.kd_scale
        self.motor_torque_scale = self.randomization.motor_torque_scale
        self.hip_zero_offset = self.randomization.hip_zero_offset
        self._joint_zero_enabled = False
        self._encoder_leg_signs = self.feedback_q.new_tensor(self.robot.sensor_leg_angle_signs)
        self._encoder_hip_indices = tuple(torch.tensor(indices, device=device, dtype=torch.long)
            for indices in (self.robot.hip_phi1_indices, self.robot.hip_phi4_indices))

    def configure_randomization(self, config, seed):
        """Configure before graph capture; reset-time samples preserve addresses."""
        if self.graph_safe:
            raise RuntimeError('Configure execution randomization before graph capture')
        self.randomization.configure(config, seed)
        self._joint_zero_enabled = 'hip_zero_offset_range_rad' in self.randomization.config

    def randomize_execution(self, ids):
        self.randomization.sample(ids)

    def encoder_q(self, q):
        return torch.cat((q[:, :4] + self.hip_zero_offset, q[:, 4:]), -1) if self._joint_zero_enabled else q

    def _encoder_payload(self, q, velocity, sensors):
        if not self._joint_zero_enabled:
            return q, sensors
        measured = self.encoder_q(q)
        if sensors is None:
            return measured, None
        if velocity is None:
            velocity = torch.zeros_like(q)
        legs = encoder_leg_state(measured[:, :4], velocity[:, :4], robot=self.robot,
            angle_signs=self._encoder_leg_signs, hip_indices=self._encoder_hip_indices)
        sensors = torch.cat((sensors[:, :3], legs[:, :, 0], legs[:, :, 1],
            legs[:, :, 2], legs[:, :, 3], sensors[:, 11:13]), -1)
        return measured, sensors

    def enable_graph_safe(self):
        """Enable fixed-shape updates before CUDA graph capture.

        The ordinary deployment path stays unchanged.  This path avoids host
        reads and variable-size boolean gathers.  With missing feedback payloads
        the caller must use an aligned, statically known non-sampling slot;
        payload-bearing calls retain the per-row feedback_due mask.
        """
        offsets, channels = [], []
        for offset_s, indices in self.can_groups:
            if not math.isfinite(offset_s) or offset_s < 0:
                raise ValueError("Graph-safe CAN offsets must be finite and nonnegative")
            if any(type(i) is not int or not 0 <= i < 6 for i in indices):
                raise ValueError("Graph-safe CAN channels must be integers in 0..5")
            offsets.append(round(offset_s / self.physics_dt))
            channels.append([i in indices for i in range(6)])
        device = self.wire_iq.device
        self._graph_can_offsets = torch.tensor(offsets, device=device, dtype=torch.long)
        self._graph_can_channels = torch.tensor(channels, device=device, dtype=torch.bool).reshape(-1, 6)
        self._graph_can_period = round(self.contract.config.dt / self.physics_dt)
        self._graph_wheel_signs = self.wire_iq.new_tensor(self.robot.wheel_forward_signs)
        self._graph_wheel_iq_to_joint = self.wire_iq.new_tensor(
            (-self.robot.wheel_forward_signs[0], -self.robot.wheel_forward_signs[1]))
        self._graph_hip_continuous_iq = self.wire_iq.new_tensor(
            self.robot.hip_continuous_nm / self.contract.config.hip_kt_nm_a)
        self._graph_hip_iq_limit = self.wire_iq.new_tensor(self.contract.config.hip_iq_limit_a)
        self.current_loop.enable_graph_safe()
        self.graph_safe = True

    def _check_mask(self, mask):
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or mask.shape != self.substep.shape or mask.device != self.substep.device):
            raise ValueError("Mask must be a bool [num_envs] tensor on the execution device")

    def _reset_contract_masked(self, mask, measured_hip):
        """Match RainForceActuators.reset without compacting selected rows."""
        core = self.contract
        core.elapsed.masked_fill_(mask, 0)
        core.initial_hip.copy_(torch.where(mask[:, None], measured_hip, core.initial_hip))
        for value in (core.previous_wheel_nm, core.previous_hip_iq, core.damping_velocity):
            value.masked_fill_(mask[:, None], 0)
        core.guard_mask.masked_fill_(mask, 0)
        core.over_ticks.masked_fill_(mask[:, None], 0)
        core.soft_hits.masked_fill_(mask, 0)
        core.damping_initialized.masked_fill_(mask, False)
        # The original core reset deliberately preserves hip_overload_ms.

    def reset_masked(self, mask, q, velocity=None, sensors=None):
        """Graph-compatible partial reset, retaining all unselected state.

        This intentionally preserves the same persistent firmware overload
        counters as reset(ids). Shape/dtype validation only inspects metadata.
        """
        self._check_mask(mask)
        expected = self.feedback_q.shape
        for name, value, shape in (("q", q, expected), ("velocity", velocity, expected),
                                   ("sensors", sensors, self.feedback_sensors.shape)):
            if value is None and name != "q":
                continue
            if (not isinstance(value, torch.Tensor) or value.shape != shape
                    or value.device != self.feedback_q.device or value.dtype != self.feedback_q.dtype):
                raise ValueError(f"{name} must have shape {tuple(shape)} and match execution dtype/device")
        q, sensors = self._encoder_payload(q, velocity, sensors)
        self._reset_contract_masked(mask, q[:, :4])
        for value in (self.applied_iq, self.pending_iq, self.delayed_iq, self.wire_iq):
            value.masked_fill_(mask[:, None], 0)
        self._iq_ring.masked_fill_(mask[:, None, None], 0)
        self._iq_slot.masked_fill_(mask, 0)
        for value in (self.substep, self.warmup, self.feedback_tick, self.feedback_sample_tick):
            value.masked_fill_(mask, 0)
        self.first_commit.masked_fill_(mask, True)
        self.feedback_q.copy_(torch.where(mask[:, None], q, self.feedback_q))
        if velocity is None:
            self.feedback_v.masked_fill_(mask[:, None], 0)
        else:
            self.feedback_v.copy_(torch.where(mask[:, None], velocity, self.feedback_v))
        if sensors is not None:
            self.feedback_sensors.copy_(torch.where(mask[:, None], sensors, self.feedback_sensors))
        self.raw_wheel_v.copy_(torch.where(mask[:, None], self.feedback_v[:, 4:], self.raw_wheel_v))
        self.wheel_feedback_initialized.masked_fill_(mask, False)

    @property
    def guard_mask(self):
        return self.contract.guard_mask

    def reset(self, ids, q, velocity=None, sensors=None):
        q, sensors = self._encoder_payload(q, velocity, sensors)
        self.contract.reset(ids, q[:, :4])
        self.applied_iq[ids] = self.pending_iq[ids] = self.delayed_iq[ids] = 0
        self.wire_iq[ids] = 0
        self._iq_ring[ids] = 0
        self._iq_slot[ids] = 0
        self.current_loop.randomize(ids, self._delay_rng)
        if self._exec_delay_range is not None and len(ids) > 0:
            lo, hi = int(self._exec_delay_range[0]), int(self._exec_delay_range[1])
            self._iq_delay_steps[ids] = torch.randint(lo, hi + 1, (len(ids),), device=self.pending_iq.device, generator=self._delay_rng)
        self.substep[ids] = self.warmup[ids] = 0
        self.first_commit[ids] = True
        self.feedback_q[ids] = q[ids]
        self.feedback_v[ids] = 0 if velocity is None else velocity[ids]
        if sensors is not None:
            self.feedback_sensors[ids] = sensors[ids]
        self.raw_wheel_v[ids] = self.feedback_v[ids, 4:]
        self.feedback_tick[ids] = self.feedback_sample_tick[ids] = 0
        self.wheel_feedback_initialized[ids] = False

    def feedback_due(self):
        period = round(self.contract.config.feedback_period_s / self.physics_dt)
        return (self.feedback_tick + 1) % period == 0

    def capture_feedback(self, q=None, velocity=None, sensors=None):
        if q is not None:
            q, sensors = self._encoder_payload(q, velocity, sensors)
        if self.graph_safe:
            return self._capture_feedback_masked(q, velocity, sensors)
        due = self.feedback_due()
        self.feedback_tick += 1
        if bool(due.any()):
            self.feedback_q[due] = q[due]
            tau = self.contract.config.wheel_speed_filter_s
            if tau:
                # Filter at the 1kHz feedback clock, before the 500Hz controller
                # and policy sensor sampler read their coherent snapshot.
                alpha = -math.expm1(-self.contract.config.feedback_period_s/tau)
                measured = velocity[:, 4:]
                valid = torch.isfinite(measured).all(-1)
                updated = self.feedback_v[:, 4:] + alpha*(measured-self.feedback_v[:, 4:])
                filtered = torch.where((self.wheel_feedback_initialized & valid)[:, None], updated, measured)
            self.raw_wheel_v[due] = velocity[due, 4:]
            self.feedback_v[due] = velocity[due]
            self.feedback_sensors[due] = sensors[due]
            if tau:
                self.feedback_v[due, 4:] = filtered[due]
                self.feedback_sensors[due, 11:13] = filtered[due] * filtered.new_tensor(self.robot.wheel_forward_signs)
                self.wheel_feedback_initialized[due] = valid[due]
            self.feedback_sample_tick[due] = self.feedback_tick[due]

    def _capture_feedback_masked(self, q=None, velocity=None, sensors=None):
        due = self.feedback_due()
        self.feedback_tick += 1
        if q is None:
            if velocity is not None or sensors is not None:
                raise ValueError("Feedback payload must contain q, velocity and sensors together")
            # The GPU task schedules this branch only on known non-sample ticks.
            return
        if velocity is None or sensors is None:
            raise ValueError("Feedback payload must contain q, velocity and sensors together")
        tau = self.contract.config.wheel_speed_filter_s
        if tau:
            alpha = -math.expm1(-self.contract.config.feedback_period_s / tau)
            measured = velocity[:, 4:]
            valid = torch.isfinite(measured).all(-1)
            updated = self.feedback_v[:, 4:] + alpha * (measured - self.feedback_v[:, 4:])
            filtered = torch.where((self.wheel_feedback_initialized & valid)[:, None], updated, measured)
        self.feedback_q.copy_(torch.where(due[:, None], q, self.feedback_q))
        self.raw_wheel_v.copy_(torch.where(due[:, None], velocity[:, 4:], self.raw_wheel_v))
        self.feedback_v.copy_(torch.where(due[:, None], velocity, self.feedback_v))
        self.feedback_sensors.copy_(torch.where(due[:, None], sensors, self.feedback_sensors))
        if tau:
            self.feedback_v[:, 4:].copy_(torch.where(due[:, None], filtered, self.feedback_v[:, 4:]))
            self.feedback_sensors[:, 11:13].copy_(torch.where(due[:, None],
                filtered * self._graph_wheel_signs, self.feedback_sensors[:, 11:13]))
            self.wheel_feedback_initialized.copy_(torch.where(due, valid, self.wheel_feedback_initialized))
        self.feedback_sample_tick.copy_(torch.where(due, self.feedback_tick, self.feedback_sample_tick))

    def prepare(self, actions, sensors, q, velocity, control, exhausted, command_targets,
                current_commands=None, heading_error_rad=None, position_error_m=None):
        core, cfg = self.contract, self.contract.config
        active = self.warmup >= 6
        first = active & self.first_commit
        if self.graph_safe:
            self._reset_contract_masked(first, q[:, :4])
            self.substep.masked_fill_(first, 0)
            self.first_commit.masked_fill_(first, False)
        else:
            ids = first.nonzero().flatten()
            if len(ids):
                core.reset(ids, q[:, :4])
                self.substep[ids] = 0
                self.first_commit[ids] = False
        if current_commands is None:
            current_commands = command_targets
        target_length = hip_handover_length(core.elapsed, current_commands[:, 3], cfg.hip_target_length_m,
                                            cfg.hip_blend_s, control.get("hip_handover_transition_s", 0.))
        inverse = hip_targets(target_length, robot=self.robot)
        wheel_signs = self._graph_wheel_signs if self.graph_safe else velocity.new_tensor(self.robot.wheel_forward_signs)
        forward_rates = velocity[:, 4:] * wheel_signs
        wheel_target = torch.zeros_like(forward_rates)
        if cfg.action_interface == "position_velocity_v1":
            inverse, wheel_target = position_velocity_targets(actions, inverse, cfg)
            # The target is already in chassis-forward coordinates. The axle signs
            # are applied separately to measured rates and to the output torques.
            if cfg.yaw_wheel_feedforward_rad_s_per_rad_s:
                gain=getattr(self,'evaluation_yaw_gain',cfg.yaw_wheel_feedforward_rad_s_per_rad_s)
                ff=current_commands[:,2]*gain
                wheel_target=wheel_target+torch.stack((-ff,ff),dim=1)
            target, residual = core.hip_startup(inverse, torch.zeros_like(actions[:, :4]))
        else:
            target, residual = core.hip_startup(inverse, actions[:, :4] * self.robot.hip_peak_nm)
        damping_velocity = core.filter_damping_velocity(velocity[:, :4])
        pd = control["leg_kp"] * self.kp_scale[:, :4] * (target - q[:, :4]) - control["leg_kd"] * self.kd_scale[:, :4] * damping_velocity
        differential = -control["leg_differential_kd"] * self.kd_scale[:, :4] * (
            damping_velocity - damping_velocity.flip(-1)) / 2
        support = hip_support_torques(q[:, :4], control["leg_feedforward_force"], robot=self.robot)
        hip = core.limit_hips(pd + differential + support + residual, exhausted, active)
        pitch, rate = sensors[:, 0], sensors[:, 1]
        drive = control["sensor_pitch_rate_kd"] * rate + control["sensor_pitch_guard_kp"] * (
            pitch.sign() * (pitch.abs() - control["sensor_pitch_guard_angle"]).clamp_min(0))
        pitch_kp = control.get("stationary_pitch_kp_nm_rad", 0.)
        heading_kp = control.get("stationary_heading_kp_nm_rad", 0.)
        heading_hold = heading_kp and heading_error_rad is not None
        position_velocity = cfg.action_interface == "position_velocity_v1"
        if position_velocity and (pitch_kp or heading_hold):
            parked = (command_targets[:, :3].abs().amax(-1) < 1e-5) & (
                current_commands[:, :3].abs().amax(-1) < .02)
            # Let the existing takeover finish before adding feedback.
            ramp = ((core.elapsed - cfg.hip_blend_s) / cfg.wheel_ramp_s).clamp(0., 1.)
        pitch_ramp = torch.zeros_like(core.elapsed)
        angle_ramp = pitch_ramp
        if pitch_kp and position_velocity:
            duration = control.get("stationary_pitch_ramp_s", 0.)
            pitch_ramp = smoothstep((core.elapsed - cfg.hip_blend_s) / duration) if duration else ramp
            angle_ramp = pitch_ramp
            angle_error = pitch - control["stationary_pitch_target_rad"]
            error = angle_error
            position_gain = control.get("stationary_position_to_pitch_rad_m", 0.)
            if position_gain and position_error_m is not None:
                # The cart must first pitch back to return from a positive error.
                finite_position = torch.where(torch.isfinite(position_error_m), position_error_m, 0.)
                error = error + (position_gain * finite_position).clamp(-.025, .025)
            trim = (pitch_kp * error).clamp(-.02, .02) * pitch_ramp
            lead = control.get("stationary_pitch_lead_s", 0.)
            if lead:
                start = max(cfg.wheel_ramp_s, cfg.hip_blend_s - lead)
                angle_ramp = torch.maximum(pitch_ramp, smoothstep((core.elapsed-start)/(duration or cfg.wheel_ramp_s)))
                # Add only phase-advanced angle feedback; the existing position
                # correction remains proportional to pitch_ramp after takeover.
                trim = trim + (pitch_kp * angle_error).clamp(-.02,.02) * (angle_ramp-pitch_ramp)
            drive = drive + torch.where(parked & torch.isfinite(error), trim, 0.)
        if position_velocity:
            actor_forward = cfg.wheel_velocity_kd_nm_s_rad * self.kd_scale[:, 4:] * (wheel_target - forward_rates)
        else:
            actor_forward = actions[:, 4:] * wheel_signs * self.robot.wheel_peak_nm
        neutral = (command_targets[:, 2].abs() < 1e-5) & (current_commands[:, 2].abs() < .02)
        if control.get("policy_only_wheels", False):
            # No straight-line differential correction from wheel speed feedback.
            neutral = torch.zeros_like(neutral)
        heading_trim = None
        if heading_hold and position_velocity:
            trim_cap = min(cfg.neutral_diff_cap_nm, control.get("stationary_heading_trim_cap_nm", .003))
            heading_trim = torch.where(parked & torch.isfinite(heading_error_rad),
                (-heading_kp * heading_error_rad).clamp(-trim_cap, trim_cap) * ramp, 0.)
        wheel_request = actor_forward + drive[:, None]
        if position_velocity and control.get("moving_pitch_priority", False):
            removed = moving_pitch_priority_torque(actor_forward, drive, pitch, rate,
                                                   command_targets[:, 0], control["sensor_pitch_guard_angle"])
            wheel_request = wheel_request - removed[:, None]
        startup_profile = control.get("startup_balance")
        if startup_profile is not None:
            if not position_velocity:
                raise ValueError("Startup balance profile requires position/velocity action contract")
            validate_startup_balance_config(startup_profile)
            wheel_request = startup_wheel_request(startup_profile, core.elapsed, sensors,
                                                  wheel_request, command_targets, current_commands)
        raw_rates = self.raw_wheel_v * wheel_signs
        wheel = core.allocate_wheels(wheel_request, forward_rates, neutral, heading_trim,
                                     startup_ramp=control.get("wheel_startup_ramp", True), raw_rates=raw_rates)
        stopped = core.check_guard(forward_rates, raw_rates, active) & active
        self.pending_iq[:, :4] = hip["hip_iq_target_a"]
        self.pending_iq[:, 4:] = -wheel["slew_limited_forward_nm"] / cfg.wheel_kt_nm_a
        # Group-current payloads are signed integer milliamps, C round-away-from-zero.
        quantized_ma = self.pending_iq.abs().mul(1000).add(.5).floor() * self.pending_iq.sign()
        self.pending_iq.copy_(quantized_ma / 1000)
        if self.graph_safe:
            self.pending_iq.copy_(torch.where((~active | stopped)[:, None], 0., self.pending_iq))
        else:
            self.pending_iq[~active | stopped] = 0
        self._iq_ring[self._row_idx, self._iq_slot] = self.pending_iq
        read_slot = (self._iq_slot - self._iq_delay_steps) % self._delay_cap
        self.delayed_iq.copy_(self._iq_ring[self._row_idx, read_slot])
        self._iq_slot.copy_((self._iq_slot + 1) % self._delay_cap)
        self.last = dict(**hip, **wheel, hip_pd_nm=pd, hip_differential_nm=differential,
                         hip_support_nm=support, hip_residual_nm=residual,
                         hip_target_rad=target, actor_forward_nm=actor_forward,
                         hip_ik_length_target_m=target_length, stationary_pitch_blend=pitch_ramp,
                         stationary_pitch_angle_blend=angle_ramp,
                         hip_damping_velocity_rad_s=damping_velocity,
                         wheel_target_forward_rad_s=wheel_target,
                         pitch_correction_nm=drive, warmup=~active,
                         feedback_age_s=(self.feedback_tick-self.feedback_sample_tick).float() * self.physics_dt,
                         elapsed_s=core.elapsed.clone(), guard_mask=core.guard_mask.clone(),
                         pending_iq_a=self.pending_iq.clone())
        if heading_trim is not None:
            self.last["stationary_heading_trim_request_nm"] = heading_trim
        core.elapsed += active.float() * cfg.dt
        # A disabled warmup cannot consume motor slew state or latch a speed stop.
        if self.graph_safe:
            core.previous_wheel_nm.copy_(torch.where(active[:, None], core.previous_wheel_nm, 0.))
            core.previous_hip_iq.copy_(torch.where(active[:, None], core.previous_hip_iq, 0.))
            core.guard_mask.copy_(torch.where(active, core.guard_mask, 0))
        else:
            core.previous_wheel_nm[~active] = 0
            core.previous_hip_iq[~active] = 0
            core.guard_mask[~active] = 0
        self.warmup += (~active).long()

    def apply_substep(self, exhausted=None):
        cfg = self.contract.config
        # Integer physics ticks avoid accumulated floating-point phase drift.
        period = round(cfg.dt / self.physics_dt)
        src_iq = self.delayed_iq if self._exec_delay_enabled else self.pending_iq
        if self.graph_safe:
            phase = self.substep[:, None] - self._graph_can_offsets[None]
            due = (phase >= 0) & (phase % self._graph_can_period == 0)
            send = (due[:, :, None] & self._graph_can_channels[None]).any(1)
            self.wire_iq.copy_(torch.where(send, src_iq, self.wire_iq))
        else:
            for offset_s, indices in self.can_groups:
                offset = round(offset_s / self.physics_dt)
                due = (self.substep >= offset) & ((self.substep - offset) % period == 0)
                for index in indices:
                    self.wire_iq[due, index] = src_iq[due, index]
        # Stop flush timing is assumed immediate; physical current still decays.
        if self.graph_safe:
            self.wire_iq.copy_(torch.where((self.contract.guard_mask != 0)[:, None], 0., self.wire_iq))
        else:
            self.wire_iq[self.contract.guard_mask != 0] = 0
        self.current_loop.step(self.wire_iq)
        if exhausted is not None:
            cap = torch.where(
                exhausted,
                (self._graph_hip_continuous_iq if self.graph_safe else
                 self.applied_iq.new_tensor(self.robot.hip_continuous_nm / cfg.hip_kt_nm_a)),
                self._graph_hip_iq_limit if self.graph_safe else self.applied_iq.new_tensor(cfg.hip_iq_limit_a),
            )
            self.applied_iq[:, :4] = self.applied_iq[:, :4].clamp(-cap, cap)
        self.last['wire_iq_target_a'] = self.wire_iq.clone()
        self.substep += 1
        torque = self.applied_iq.clone()
        torque[:, :4] *= cfg.hip_kt_nm_a
        wheel_iq_to_joint = (self._graph_wheel_iq_to_joint if self.graph_safe else torque.new_tensor(
            (-self.robot.wheel_forward_signs[0], -self.robot.wheel_forward_signs[1])))
        torque[:, 4:] *= wheel_iq_to_joint * cfg.wheel_kt_nm_a
        return torque * self.motor_torque_scale
