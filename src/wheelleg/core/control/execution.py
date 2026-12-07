"""Shared deployment execution chain for Isaac Gym and MuJoCo.

The observed CAN offsets are retained. Subsequent sends use a stated 2 ms
schedule (full send timestamps were not captured). Optional physical current-loop
lag is independent of the firmware target slew. Default zero lag preserves replay.
"""
import torch
from wheelleg.core.control.base_execution import ExecutionChain
from wheelleg.core.control.rainforce import (
    RainForceActuators, RainForceConfig, position_velocity_targets, smoothstep,
)
from wheelleg.core.control.leg_control import hip_targets, hip_support_torques
from wheelleg.core.model.current_loop import CurrentLoop
from wheelleg.core.model.robot_spec import resolve_robot_spec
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
        self.contract = RainForceActuators(count, device=device, config=RainForceConfig(**config))
        self.physics_dt = physics_dt
        self.current_loop = CurrentLoop(count, physics_dt, motor_model, device)
        self.applied_iq = self.current_loop.current
        self.wire_iq = torch.zeros(count, 6, device=device)
        self.pending_iq = torch.zeros(count, 6, device=device)
        self.substep = torch.zeros(count, dtype=torch.long, device=device)
        self.warmup = torch.zeros(count, dtype=torch.long, device=device)
        self.first_commit = torch.ones(count, dtype=torch.bool, device=device)
        self.feedback_q = torch.zeros(count, 6, device=device)
        self.feedback_v = torch.zeros(count, 6, device=device)
        self.feedback_sensors = torch.zeros(count, 13, device=device)
        self.feedback_tick = torch.zeros(count, dtype=torch.long, device=device)
        self.feedback_sample_tick = torch.zeros(count, dtype=torch.long, device=device)
        self.last = {}

    @property
    def guard_mask(self):
        return self.contract.guard_mask

    def reset(self, ids, q, velocity=None, sensors=None):
        self.contract.reset(ids, q[:, :4])
        self.applied_iq[ids] = self.pending_iq[ids] = 0
        self.wire_iq[ids] = 0
        self.substep[ids] = self.warmup[ids] = 0
        self.first_commit[ids] = True
        self.feedback_q[ids] = q[ids]
        self.feedback_v[ids] = 0 if velocity is None else velocity[ids]
        if sensors is not None:
            self.feedback_sensors[ids] = sensors[ids]
        self.feedback_tick[ids] = self.feedback_sample_tick[ids] = 0

    def feedback_due(self):
        period = round(self.contract.config.feedback_period_s / self.physics_dt)
        return (self.feedback_tick + 1) % period == 0

    def capture_feedback(self, q=None, velocity=None, sensors=None):
        due = self.feedback_due()
        self.feedback_tick += 1
        if bool(due.any()):
            self.feedback_q[due] = q[due]
            self.feedback_v[due] = velocity[due]
            self.feedback_sensors[due] = sensors[due]
            self.feedback_sample_tick[due] = self.feedback_tick[due]

    def prepare(self, actions, sensors, q, velocity, control, exhausted, command_targets,
                current_commands=None, heading_error_rad=None, position_error_m=None):
        core, cfg = self.contract, self.contract.config
        active = self.warmup >= 6
        first = active & self.first_commit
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
        wheel_signs = velocity.new_tensor(self.robot.wheel_forward_signs)
        forward_rates = velocity[:, 4:] * wheel_signs
        wheel_target = torch.zeros_like(forward_rates)
        if cfg.action_interface == "position_velocity_v1":
            inverse, wheel_target = position_velocity_targets(actions, inverse, cfg)
            target, residual = core.hip_startup(inverse, torch.zeros_like(actions[:, :4]))
        else:
            target, residual = core.hip_startup(inverse, actions[:, :4] * self.robot.hip_peak_nm)
        damping_velocity = core.filter_damping_velocity(velocity[:, :4])
        pd = control["leg_kp"] * (target - q[:, :4]) - control["leg_kd"] * damping_velocity
        differential = -control["leg_differential_kd"] * (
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
            actor_forward = cfg.wheel_velocity_kd_nm_s_rad * (wheel_target - forward_rates)
        else:
            actor_forward = actions[:, 4:] * wheel_signs * self.robot.wheel_peak_nm
        neutral = (command_targets[:, 2].abs() < 1e-5) & (current_commands[:, 2].abs() < .02)
        heading_trim = None
        if heading_hold and position_velocity:
            trim_cap = min(cfg.neutral_diff_cap_nm, control.get("stationary_heading_trim_cap_nm", .003))
            heading_trim = torch.where(parked & torch.isfinite(heading_error_rad),
                (-heading_kp * heading_error_rad).clamp(-trim_cap, trim_cap) * ramp, 0.)
        wheel_request = actor_forward + drive[:, None]
        startup_profile = control.get("startup_balance")
        if startup_profile is not None:
            if not position_velocity:
                raise ValueError("Startup balance profile requires position/velocity action contract")
            validate_startup_balance_config(startup_profile)
            wheel_request = startup_wheel_request(startup_profile, core.elapsed, sensors,
                                                  wheel_request, command_targets, current_commands)
        wheel = core.allocate_wheels(wheel_request, forward_rates, neutral, heading_trim)
        stopped = core.check_guard(forward_rates) & active
        self.pending_iq[:, :4] = hip["hip_iq_target_a"]
        self.pending_iq[:, 4:] = -wheel["slew_limited_forward_nm"] / cfg.wheel_kt_nm_a
        # Group-current payloads are signed integer milliamps, C round-away-from-zero.
        quantized_ma = self.pending_iq.abs().mul(1000).add(.5).floor() * self.pending_iq.sign()
        self.pending_iq.copy_(quantized_ma / 1000)
        self.pending_iq[~active | stopped] = 0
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
        core.previous_wheel_nm[~active] = 0
        core.previous_hip_iq[~active] = 0
        core.guard_mask[~active] = 0
        self.warmup += (~active).long()

    def apply_substep(self, exhausted=None):
        cfg = self.contract.config
        # Integer physics ticks avoid accumulated floating-point phase drift.
        period = round(cfg.dt / self.physics_dt)
        for offset_s, indices in self.can_groups:
            offset = round(offset_s / self.physics_dt)
            due = (self.substep >= offset) & ((self.substep - offset) % period == 0)
            for index in indices:
                self.wire_iq[due, index] = self.pending_iq[due, index]
        # Stop flush timing is assumed immediate; physical current still decays.
        self.wire_iq[self.contract.guard_mask != 0] = 0
        self.current_loop.step(self.wire_iq)
        if exhausted is not None:
            cap = torch.where(
                exhausted,
                self.applied_iq.new_tensor(self.robot.hip_continuous_nm / cfg.hip_kt_nm_a),
                self.applied_iq.new_tensor(cfg.hip_iq_limit_a),
            )
            self.applied_iq[:, :4] = self.applied_iq[:, :4].clamp(-cap, cap)
        self.last['wire_iq_target_a'] = self.wire_iq.clone()
        self.substep += 1
        torque = self.applied_iq.clone()
        torque[:, :4] *= cfg.hip_kt_nm_a
        wheel_iq_to_joint = torque.new_tensor(
            (-self.robot.wheel_forward_signs[0], -self.robot.wheel_forward_signs[1])
        )
        torque[:, 4:] *= wheel_iq_to_joint * cfg.wheel_kt_nm_a
        return torque
