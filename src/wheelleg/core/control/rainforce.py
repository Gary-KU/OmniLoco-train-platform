"""Documented RainForce 2 ms actuator contract, independent of physics backends.

Wheel allocation follows the supplied firmware, including fast-side propulsion
attenuation. Current-loop dynamics and complete bench initial state remain
uncalibrated. See ``coverage`` in diagnostics.
All torques entering this module use training joint coordinates, except wheels
which explicitly use chassis-forward coordinates at the allocation boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import torch


@dataclass(frozen=True)
class RainForceConfig:
    dt: float = .002
    feedback_period_s: float = .001
    state_period_s: float = .002
    hip_blend_s: float = 5.
    hip_target_length_m: float = .09
    hip_kt_nm_a: float = .23
    hip_iq_limit_a: float = 2.30
    # None is the measured firmware contract: NO post-sum Iq slew limiter.
    hip_iq_slew_a_s: float | None = None
    # Optional 500Hz damping-velocity filter; zero preserves the supplied firmware.
    hip_damping_filter_s: float = 0.
    # Shape stays132->6, but these action meanings are NOT interchangeable.
    action_interface: str = "torque_residual_v1"
    hip_position_scale_rad: float = .2
    wheel_velocity_scale_rad_s: float = 10.
    wheel_velocity_kd_nm_s_rad: float = .01
    wheel_kt_nm_a: float = .07643  # estimate, not a measured motor constant
    wheel_ramp_s: float = .5
    wheel_budget_start_nm: float = .003
    wheel_budget_end_nm: float = .1
    wheel_slew_nm_s: float = .6
    # None is a simulation-only torque-limited experiment, never an MCU profile.
    wheel_guard_rad_s: float | None = 10.
    neutral_policy_diff_gain: float = .15
    neutral_speed_diff_gain: float = .003
    neutral_diff_cap_nm: float = .012
    # Counterfactual allocator, deliberately separate from the firmware baseline.
    allocation: str = "differential_first"

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, (int, float)) and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid RainForce parameter {name}")
        if (self.dt != .002 or self.feedback_period_s != .001 or self.state_period_s != .002
                or min(self.hip_blend_s, self.wheel_ramp_s,
                                   self.hip_kt_nm_a, self.wheel_kt_nm_a) <= 0):
            raise ValueError("RainForce requires 2 ms and positive blend/torque constants")
        if self.hip_iq_slew_a_s is not None and self.hip_iq_slew_a_s <= 0:
            raise ValueError("Use None for no Iq slew, or a strictly positive A/s limit")
        if self.wheel_guard_rad_s is not None and self.wheel_guard_rad_s <= 0:
            raise ValueError("Wheel overspeed protection requires a positive threshold or explicit simulation-only None")
        if not 0 <= self.wheel_budget_start_nm <= self.wheel_budget_end_nm <= .1:
            raise ValueError("Wheel startup budget must remain within the original .1 Nm cap")
        if self.hip_iq_limit_a > 2.30 or self.allocation not in (
                "differential_first", "common_first"):
            raise ValueError("Invalid current cap or allocation mode")
        if self.action_interface not in ("torque_residual_v1", "position_velocity_v1"):
            raise ValueError("Unknown action interface")
        if min(self.hip_position_scale_rad, self.wheel_velocity_scale_rad_s,
               self.wheel_velocity_kd_nm_s_rad) <= 0:
            raise ValueError("Position/velocity scales and velocity gain must be positive")


def action_contract(config):
    """Serializable action units for checkpoints, exports and MCU handoff."""
    c = config if isinstance(config, RainForceConfig) else RainForceConfig(**config)
    position = c.action_interface == "position_velocity_v1"
    return dict(version=c.action_interface, actor_shape=[1, 6], observation_shape=[1, 132],
                control_period_s=c.dt, policy_period_s=c.dt,
                can_order=[1, 2, 5, 6, 3, 7],
                hip_action=("IK-relative training-joint angle offset" if position else "training-joint torque residual"),
                wheel_action=("chassis-forward target angular velocity" if position else "mirrored axle torque"),
                effective_action_clip=([-1., 1.] if position else [-100., 100.]),
                hip_scale=(c.hip_position_scale_rad if position else .68),
                hip_scale_unit=("rad" if position else "N*m"),
                wheel_scale=(c.wheel_velocity_scale_rad_s if position else .1),
                wheel_scale_unit=("rad/s" if position else "N*m"),
                wheel_velocity_kd_nm_s_rad=(c.wheel_velocity_kd_nm_s_rad if position else None),
                previous_action="raw Actor output clipped to +/-100; before target/current limits",
                legacy_torque_weights_compatible=not position)


def position_velocity_targets(actions, inverse_targets, config):
    """Local robot joint targets; no Fudan virtual-joint/Jacobian assumption."""
    a = actions.clamp(-1, 1)
    return (inverse_targets + config.hip_position_scale_rad * a[:, :4],
            config.wheel_velocity_scale_rad_s * a[:, 4:])


def validate_checkpoint_action_contract(state):
    config = state["legged_gym_env_config"]
    if "rainforce" not in config:
        return None
    contract = action_contract(config["rainforce"])
    if contract["version"] != "torque_residual_v1" and state.get("policy_action_contract") != contract:
        raise ValueError("Position/velocity checkpoint lacks its matching action contract; legacy weights are incompatible")
    return contract


def smoothstep(value):
    value = value.clamp(0, 1)
    return value.square() * (3 - 2 * value)


class RainForceActuators:
    """Vector state, partial resets, latched speed guard, and staged telemetry."""

    coverage = {
        "high_speed_propulsion_attenuation": "ported from supplied rainforce_drive.c",
        "hip_current_feedback": "ideal instantaneous Iq tracking; not measured/calibrated",
        "allocation": "all30 retained frames verified by independent replay",
    }

    def __init__(self, count, device="cpu", config=None):
        self.config = config or RainForceConfig()
        self.elapsed = torch.zeros(count, device=device)
        self.initial_hip = torch.zeros(count, 4, device=device)
        self.previous_wheel_nm = torch.zeros(count, 2, device=device)
        self.previous_hip_iq = torch.zeros(count, 4, device=device)
        self.damping_velocity = torch.zeros(count, 4, device=device)
        self.damping_initialized = torch.zeros(count, dtype=torch.bool, device=device)
        self.guard_mask = torch.zeros(count, dtype=torch.long, device=device)
        # Firmware deliberately preserves this budget across disengage/restarts.
        self.hip_overload_ms = torch.zeros(count, 4, dtype=torch.long, device=device)

    def reset(self, ids, measured_hip):
        self.elapsed[ids] = 0
        self.initial_hip[ids] = measured_hip[ids]
        self.previous_wheel_nm[ids] = 0
        self.previous_hip_iq[ids] = 0
        self.guard_mask[ids] = 0
        self.damping_initialized[ids] = False
        self.damping_velocity[ids] = 0

    def filter_damping_velocity(self, measured):
        """Filter only PD/differential damping, never the Actor sensor history.

        Backward-Euler one-pole at the actual 2ms state/control clock. Seed with
        measured velocity at engagement, so no fictitious zero-speed transient.
        """
        tau = self.config.hip_damping_filter_s
        alpha = self.config.dt / (tau + self.config.dt)
        updated = (measured.clone() if tau == 0 else
                   self.damping_velocity + alpha * (measured - self.damping_velocity))
        updated = torch.where(self.damping_initialized[:, None], updated, measured)
        self.damping_velocity.copy_(updated)
        self.damping_initialized[:] = True
        return updated

    def hip_startup(self, inverse_targets, actor_residual_nm):
        blend = smoothstep(self.elapsed / self.config.hip_blend_s)[:, None]
        return (self.initial_hip + blend * (inverse_targets - self.initial_hip),
                actor_residual_nm * blend)

    def allocate_wheels(self, pre_allocation_nm, forward_rates, neutral, heading_trim_nm=None):
        c = self.config
        budget = c.wheel_budget_start_nm + (
            c.wheel_budget_end_nm - c.wheel_budget_start_nm
        ) * smoothstep(self.elapsed / c.wheel_ramp_s)
        common_requested = pre_allocation_nm.mean(-1)
        diff_requested = (pre_allocation_nm[:, 1] - pre_allocation_nm[:, 0]) / 2
        neutral_diff = (c.neutral_policy_diff_gain * diff_requested
                        + c.neutral_speed_diff_gain * (forward_rates[:, 0] - forward_rates[:, 1]))
        diff_requested = torch.where(neutral, neutral_diff.clamp(
            -c.neutral_diff_cap_nm, c.neutral_diff_cap_nm), diff_requested)
        if c.allocation == "differential_first":
            diff = diff_requested.clamp(-budget, budget)
            available = (budget - diff.abs()).clamp_min(0)
            common = common_requested.clamp(-available, available)
        else:
            common = common_requested.clamp(-budget, budget)
            available = (budget - common.abs()).clamp_min(0)
            diff = diff_requested.clamp(-available, available)
        if heading_trim_nm is not None:
            # Only use unused differential authority. The heading correction
            # must not take torque away from the fore/aft balance channel.
            room = (budget - common.abs()).clamp_min(0)
            cap = room.clamp(max=c.neutral_diff_cap_nm)
            trimmed = (diff + heading_trim_nm).clamp(-cap, cap)
            diff = torch.where(neutral & (heading_trim_nm != 0), trimmed, diff)
        allocated = torch.stack((common - diff, common + diff), -1)
        ramp = smoothstep(self.elapsed / c.wheel_ramp_s)[:, None]
        headroom = ((7. - forward_rates.abs()) / 4.).clamp(0, 1)
        propulsion_scale = torch.where(allocated * forward_rates > 0,
                                       ramp + (1 - ramp) * headroom, torch.ones_like(allocated))
        attenuated = allocated * propulsion_scale
        limited = self.previous_wheel_nm + (attenuated - self.previous_wheel_nm).clamp(
            -c.wheel_slew_nm_s * c.dt, c.wheel_slew_nm_s * c.dt)
        self.previous_wheel_nm.copy_(limited)
        return dict(common_requested_nm=common_requested, diff_requested_nm=diff_requested,
                    budget_nm=budget, allocated_common_nm=common, allocated_diff_nm=diff,
                    allocated_forward_nm=allocated, propulsion_scale=propulsion_scale,
                    attenuated_forward_nm=attenuated, slew_limited_forward_nm=limited.clone())

    def limit_hips(self, requested_training_nm, peak_exhausted, active=None):
        c = self.config
        peak_exhausted = peak_exhausted | (self.hip_overload_ms + 2 >= 2000)
        torque_cap = torch.where(peak_exhausted, requested_training_nm.new_tensor(.32),
                                 requested_training_nm.new_tensor(.68))
        limited_nm = requested_training_nm.clamp(-torque_cap, torque_cap)
        counted = requested_training_nm.clamp(-.68, .68).abs() > .320001
        if active is not None:
            counted &= active[:, None]
        self.hip_overload_ms += (counted & (self.hip_overload_ms < 2000)).long() * 2
        # training->joint model [-,-,+,+], then MotorFoc direction [-,-,+,+].
        # Their product is +1 on all four hips (ratios are1 in this build).
        signs = torch.ones_like(requested_training_nm)
        iq_requested = requested_training_nm * signs / c.hip_kt_nm_a
        iq_after_torque_cap = limited_nm * signs / c.hip_kt_nm_a
        iq = iq_after_torque_cap.clamp(-c.hip_iq_limit_a, c.hip_iq_limit_a)
        iq_after_cap = iq.clone()
        if c.hip_iq_slew_a_s is not None:
            delta = c.hip_iq_slew_a_s * c.dt
            iq = self.previous_hip_iq + (iq - self.previous_hip_iq).clamp(-delta, delta)
        # Thermal/continuous torque caps take precedence over a downward slew.
        iq_cap = torch.minimum(torque_cap / c.hip_kt_nm_a,
                               torch.full_like(torque_cap, c.hip_iq_limit_a))
        iq = iq.clamp(-iq_cap, iq_cap)
        self.previous_hip_iq.copy_(iq)
        return dict(hip_requested_training_nm=requested_training_nm.clone(),
                    hip_torque_limited_nm=limited_nm, hip_iq_requested_a=iq_requested,
                    hip_iq_after_torque_cap_a=iq_after_torque_cap,
                    hip_iq_clipped_a=iq_after_cap, hip_iq_target_a=iq.clone(),
                    firmware_requested_iq_a=iq_after_cap,
                    hip_overload_ms=self.hip_overload_ms.clone(),
                    hip_training_nm=iq * signs * c.hip_kt_nm_a)

    def check_guard(self, forward_rates):
        threshold = self.config.wheel_guard_rad_s
        if threshold is not None:
            hit = forward_rates.abs().amax(-1) >= threshold
            self.guard_mask |= hit.long() * 32
        return self.guard_mask != 0
