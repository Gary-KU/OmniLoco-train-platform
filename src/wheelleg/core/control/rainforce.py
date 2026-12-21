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
import warnings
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
    # Optional wheel feedback one-pole; zero retains unfiltered feedback.
    wheel_speed_filter_s: float = 0.
    # Shape stays132->6, but these action meanings are NOT interchangeable.
    action_interface: str = "torque_residual_v1"
    hip_position_scale_rad: float = .2
    wheel_velocity_scale_rad_s: float = 10.
    yaw_wheel_feedforward_rad_s_per_rad_s: float = 0.
    # Opt-in simulation experiment: None leaves wheel Actor outputs unclipped.
    # The scale remains rad/s per Actor unit; hip clipping is unchanged.
    wheel_action_clip: float | None = 1.
    wheel_velocity_kd_nm_s_rad: float = .01
    wheel_kt_nm_a: float = .07643  # estimate, not a measured motor constant
    wheel_ramp_s: float = .5
    wheel_budget_start_nm: float = .003
    wheel_budget_end_nm: float = .1
    wheel_slew_nm_s: float | None = .6
    # None is a simulation-only torque-limited experiment, never an MCU profile.
    wheel_guard_rad_s: float | None = 10.
    neutral_policy_diff_gain: float = .15
    neutral_speed_diff_gain: float = .003
    neutral_diff_cap_nm: float = .012
    # Counterfactual allocator, deliberately separate from the firmware baseline.
    allocation: str = "differential_first"

    wheel_soft_limit_start_rad_s: float | None = None
    wheel_soft_limit_end_rad_s: float | None = None
    wheel_guard_hold_ms: float = 0.
    wheel_hard_guard_rad_s: float | None = None

    def __post_init__(self):
        a, b = self.wheel_soft_limit_start_rad_s, self.wheel_soft_limit_end_rad_s
        if (a is None) != (b is None) or (a is not None and not 0 < a < b):
            raise ValueError("Invalid soft limits")
        hard = self.wheel_hard_guard_rad_s
        if (self.wheel_guard_hold_ms and hard is None) or (
            hard is not None and (not self.wheel_guard_rad_s or hard <= self.wheel_guard_rad_s)
        ):
            raise ValueError("Debounce requires independent hard cut")
        ff=self.yaw_wheel_feedforward_rad_s_per_rad_s
        if type(ff) not in (float,int) or not math.isfinite(ff) or ff<0 or (ff and self.action_interface!='position_velocity_v1'):
            raise ValueError('Invalid yaw wheel feedforward')
        if (self.wheel_action_clip is not None and (
                isinstance(self.wheel_action_clip, bool)
                or not isinstance(self.wheel_action_clip, (int, float))
                or not math.isfinite(self.wheel_action_clip)
                or self.wheel_action_clip <= 0)):
            raise ValueError("Wheel action clip requires a finite positive value or explicit None")
        if self.action_interface != "position_velocity_v1" and self.wheel_action_clip != 1.:
            raise ValueError("Wheel action clip override requires position_velocity_v1")
        for name, value in asdict(self).items():
            if isinstance(value, (int, float)) and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid RainForce parameter {name}")
        if (self.dt not in (.001, .002) or self.feedback_period_s != .001 or self.state_period_s != self.dt
                or min(self.wheel_ramp_s,
                                   self.hip_kt_nm_a, self.wheel_kt_nm_a) <= 0):
            raise ValueError("RainForce requires 1 ms or 2 ms control period and positive wheel ramp/torque constants")
        if self.hip_iq_slew_a_s is not None and self.hip_iq_slew_a_s <= 0:
            raise ValueError("Use None for no Iq slew, or a strictly positive A/s limit")
        if self.wheel_slew_nm_s is not None and self.wheel_slew_nm_s <= 0:
            raise ValueError("Use None or a positive wheel slew rate")
        if self.wheel_guard_rad_s is not None and self.wheel_guard_rad_s <= 0:
            raise ValueError("Wheel overspeed protection requires a positive threshold or explicit simulation-only None")
        if not 0 <= self.wheel_budget_start_nm <= self.wheel_budget_end_nm:
            raise ValueError("Wheel startup budget requires 0 <= wheel_budget_start_nm <= wheel_budget_end_nm")
        if self.hip_iq_limit_a <= 0 or self.allocation not in (
                "differential_first", "common_first"):
            raise ValueError("Invalid current cap or allocation mode")
        if self.action_interface not in ("torque_residual_v1", "position_velocity_v1"):
            raise ValueError("Unknown action interface")
        if min(self.hip_position_scale_rad, self.wheel_velocity_scale_rad_s,
               self.wheel_velocity_kd_nm_s_rad) <= 0:
            raise ValueError("Position/velocity scales and velocity gain must be positive")


def _policy_period(config, control_period):
    """Use the environment clock when supplied; tiny actuator-only fixtures keep their old clock."""
    if config is None or not any(key in config for key in ('sim', 'control')):
        return control_period
    sim, control = config.get('sim', {}), config.get('control', {})
    if (isinstance(sim, dict) and isinstance(control, dict)
            and 'dt' not in sim and 'decimation' not in control):
        return control_period
    if not isinstance(sim, dict) or not isinstance(control, dict):
        raise ValueError('Policy period requires sim.dt and control.decimation')
    dt = sim.get('dt')
    decimation = control.get('decimation')
    if (isinstance(dt, bool) or not isinstance(dt, (int, float))
            or not math.isfinite(dt) or dt <= 0
            or isinstance(decimation, bool) or not isinstance(decimation, int) or decimation < 1):
        raise ValueError('Policy period requires positive sim.dt and integer control.decimation')
    period = dt * decimation
    if not math.isfinite(period) or period < control_period - 1e-12:
        raise ValueError('Policy period must be finite and at least the actuator control period')
    return period


def action_contract(config, *, environment_config=None):
    """Serializable action units for checkpoints, exports and MCU handoff."""
    c = config if isinstance(config, RainForceConfig) else RainForceConfig(**config)
    position = c.action_interface == "position_velocity_v1"
    contract = dict(version=c.action_interface, actor_shape=[1, 6], observation_shape=[1, 132],
                control_period_s=c.dt, policy_period_s=_policy_period(environment_config, c.dt),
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
    # Actuator-only callers keep their old dictionary; full environments record both clocks.
    if position and c.wheel_action_clip != 1.:
        contract.update(wheel_action_clip=c.wheel_action_clip,
            effective_action_clip=dict(hips=[-1., 1.], wheels=(
                None if c.wheel_action_clip is None else [-c.wheel_action_clip, c.wheel_action_clip])))
        if c.wheel_action_clip is None:
            contract['previous_action'] = (
                "raw Actor output: hips clipped to +/-100; wheels unclipped; before target/current limits")
    if environment_config and environment_config.get('sensors', {}).get('schema') == 'mylegwheel_spatial_sequence_v1':
        contract.update(observation_shape=[1, 125],
                        observation_schema='mylegwheel_spatial_sequence_v1',
                        observation_frame_size=25, observation_history_frames=5)
        if environment_config.get('release_signal_observation', False):
            contract.update(observation_shape=[1, 126],
                            observation_extra_current_fields=['motion_target_zero'])
    if c.yaw_wheel_feedforward_rad_s_per_rad_s:
        contract.update(yaw_wheel_feedforward_rad_s_per_rad_s=c.yaw_wheel_feedforward_rad_s_per_rad_s,
                        yaw_source='slewed_commands_2',yaw_forward_wheel_signs=[-1,1],
                        wheel_action='chassis-forward residual angular velocity plus yaw feedforward')
    return contract


def clip_actor_actions(actions, config=None):
    """Shared environment/history clip; explicit unclip affects wheels only."""
    clipped = actions.clamp(-100, 100)
    if (config is not None and config.action_interface == 'position_velocity_v1'
            and getattr(config, 'wheel_action_clip', 1.) is None):
        return torch.cat((clipped[:, :4], actions[:, 4:]), -1)
    return clipped


def position_velocity_targets(actions, inverse_targets, config):
    """Local robot joint targets; no Fudan virtual-joint/Jacobian assumption."""
    if config.wheel_action_clip == 1.:
        a = actions.clamp(-1, 1)
        return (inverse_targets + config.hip_position_scale_rad * a[:, :4],
                config.wheel_velocity_scale_rad_s * a[:, 4:])
    wheels = actions[:, 4:]
    if config.wheel_action_clip is not None:
        wheels = wheels.clamp(-config.wheel_action_clip, config.wheel_action_clip)
    return (inverse_targets + config.hip_position_scale_rad * actions[:, :4].clamp(-1, 1),
            config.wheel_velocity_scale_rad_s * wheels)


def validate_checkpoint_action_contract(state):
    config = state["legged_gym_env_config"]
    if "rainforce" not in config:
        return None
    contract = action_contract(config["rainforce"], environment_config=config)
    recorded = state.get('policy_action_contract')
    if recorded == contract or (recorded is None and contract['version'] == 'torque_residual_v1'):
        return contract
    legacy = dict(contract, policy_period_s=contract['control_period_s'])
    if recorded == legacy and legacy != contract:
        warnings.warn(
            'Legacy checkpoint mislabeled policy_period_s as the actuator period; '
            'normalizing it to sim.dt * control.decimation = %g s. Action units are unchanged.'
            % contract['policy_period_s'], RuntimeWarning, stacklevel=2)
        return contract
    raise ValueError("Checkpoint lacks its matching action contract; legacy weights or altered units are incompatible")


def validate_checkpoint_action_transfer(state, requested_contract, *, actor_only=False):
    """Require actor-only transfer for policy-clock or wheel-clipping changes, never unit changes."""
    saved = validate_checkpoint_action_contract(state)
    if saved == requested_contract:
        return None
    allowed = {'effective_action_clip', 'previous_action', 'wheel_action_clip', 'policy_period_s'}
    changed = {key for key in set(saved or {}) | set(requested_contract)
               if (saved or {}).get(key) != requested_contract.get(key)}
    old_clip = (saved or {}).get('wheel_action_clip', 1.)
    new_clip = requested_contract.get('wheel_action_clip', 1.)
    old_period = (saved or {}).get('policy_period_s')
    new_period = requested_contract.get('policy_period_s')
    valid_period = (not isinstance(new_period, bool) and isinstance(new_period, (int, float))
                    and math.isfinite(new_period)
                    and new_period >= (saved or {}).get('control_period_s', float('inf')) - 1e-12)
    if (not actor_only or not saved or saved.get('version') != 'position_velocity_v1'
            or requested_contract.get('version') != 'position_velocity_v1'
            or not valid_period or (old_clip == new_clip and old_period == new_period)
            or not changed <= allowed):
        raise ValueError("Checkpoint action contract mismatch; policy period or wheel clip changes require actor-only transfer")
    result = dict(from_wheel_action_clip=old_clip, to_wheel_action_clip=new_clip,
                  changed_contract_keys=sorted(changed), actor_only_required=True)
    if old_period != new_period:
        result.update(from_policy_period_s=old_period, to_policy_period_s=new_period)
    return result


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

    def __init__(
        self,
        count,
        device="cpu",
        config=None,
        *,
        hip_peak_nm=0.68,
        hip_continuous_nm=0.32,
        hip_peak_duration_s=2.0,
    ):
        self.config = config or RainForceConfig()
        self.hip_peak_nm = float(hip_peak_nm)
        self.hip_continuous_nm = float(hip_continuous_nm)
        self.hip_peak_duration_ms = max(1, round(float(hip_peak_duration_s) * 1000.0))
        self.elapsed = torch.zeros(count, device=device)
        self.initial_hip = torch.zeros(count, 4, device=device)
        self.previous_wheel_nm = torch.zeros(count, 2, device=device)
        self.previous_hip_iq = torch.zeros(count, 4, device=device)
        self.damping_velocity = torch.zeros(count, 4, device=device)
        self.damping_initialized = torch.zeros(count, dtype=torch.bool, device=device)
        self.guard_mask = torch.zeros(count, dtype=torch.long, device=device)
        self.over_ticks = torch.zeros(count, 2, device=device, dtype=torch.long)
        self.soft_hits = torch.zeros(count, device=device, dtype=torch.long)
        self.limits = None
        if self.config.wheel_soft_limit_start_rad_s is not None or self.config.wheel_hard_guard_rad_s is not None:
            self.set_profiles([self.config] * count)
        # Firmware deliberately preserves this budget across disengage/restarts.
        self.hip_overload_ms = torch.zeros(count, 4, dtype=torch.long, device=device)

    def set_profiles(self, configs):
        assert len(configs) == len(self.elapsed)
        self.limits = self.elapsed.new_tensor([(
            c.wheel_soft_limit_start_rad_s or 0.,
            c.wheel_soft_limit_end_rad_s or 1.,
            c.wheel_soft_limit_start_rad_s is not None,
            max(1, math.ceil(c.wheel_guard_hold_ms / (1000 * c.dt))),
            c.wheel_hard_guard_rad_s or float('inf'),
        ) for c in configs]).unbind(1)

    def reset(self, ids, measured_hip):
        self.over_ticks[ids] = 0
        self.soft_hits[ids] = 0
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
        if self.config.hip_blend_s == 0.:
            return inverse_targets, actor_residual_nm
        blend = smoothstep(self.elapsed / self.config.hip_blend_s)[:, None]
        return (self.initial_hip + blend * (inverse_targets - self.initial_hip),
                actor_residual_nm * blend)

    def allocate_wheels(self, pre_allocation_nm, forward_rates, neutral, heading_trim_nm=None, *, startup_ramp=True, raw_rates=None):
        c = self.config
        fraction = (smoothstep(self.elapsed / c.wheel_ramp_s) if startup_ramp
                    else torch.ones_like(self.elapsed))
        budget = (c.wheel_budget_start_nm + (
            c.wheel_budget_end_nm - c.wheel_budget_start_nm
        ) * fraction if startup_ramp else torch.full_like(self.elapsed, c.wheel_budget_end_nm))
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
        ramp = fraction[:, None]
        headroom = ((7. - forward_rates.abs()) / 4.).clamp(0, 1)
        propulsion_scale = torch.where(allocated * forward_rates > 0,
                                       ramp + (1 - ramp) * headroom, torch.ones_like(allocated))
        if self.limits is not None:
            if raw_rates is None:
                raise ValueError("Raw speed required")
            lo, hi, enabled, _, _ = self.limits
            scale = ((hi[:, None] - raw_rates.abs()) / (hi - lo)[:, None]).clamp(0., 1.)
            cut = (allocated * raw_rates > 0) & (enabled[:, None] > 0) & (scale < 1.)
            self.soft_hits.add_(cut.any(1).long())
            propulsion_scale = torch.where(cut, propulsion_scale * scale, propulsion_scale)
        attenuated = allocated * propulsion_scale
        # Keep the torque budget and actuator dynamics even in the no-slew simulation.
        if c.wheel_slew_nm_s is None:
            limited = attenuated
        else:
            limited = self.previous_wheel_nm + (attenuated - self.previous_wheel_nm).clamp(
                -c.wheel_slew_nm_s * c.dt, c.wheel_slew_nm_s * c.dt)
        self.previous_wheel_nm.copy_(limited)
        return dict(common_requested_nm=common_requested, diff_requested_nm=diff_requested,
                    budget_nm=budget, allocated_common_nm=common, allocated_diff_nm=diff,
                    allocated_forward_nm=allocated, propulsion_scale=propulsion_scale,
                    attenuated_forward_nm=attenuated, slew_limited_forward_nm=limited.clone())

    def limit_hips(self, requested_training_nm, peak_exhausted, active=None):
        c = self.config
        step_ms = round(c.dt * 1000)
        peak_ms = getattr(self, "hip_peak_duration_ms", 2000)
        peak_nm = getattr(self, "hip_peak_nm", 0.68)
        cont_nm = getattr(self, "hip_continuous_nm", 0.32)
        peak_exhausted = peak_exhausted | (self.hip_overload_ms + step_ms >= peak_ms)
        torque_cap = torch.where(peak_exhausted, requested_training_nm.new_full((), cont_nm),
                                 requested_training_nm.new_full((), peak_nm))
        limited_nm = requested_training_nm.clamp(-torque_cap, torque_cap)
        counted = requested_training_nm.clamp(-peak_nm, peak_nm).abs() > cont_nm + 1e-6
        if active is not None:
            counted &= active[:, None]
        self.hip_overload_ms += (counted & (self.hip_overload_ms < peak_ms)).long() * step_ms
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

    def check_guard(self, forward_rates, raw_rates=None, active=None):
        threshold = self.config.wheel_guard_rad_s
        if threshold is not None:
            if self.limits is None:
                hit = forward_rates.abs().amax(-1) >= threshold
            else:
                if raw_rates is None:
                    raise ValueError("Raw speed required")
                ticks, hard = self.limits[-2:]
                over = forward_rates.abs() >= threshold
                if active is not None:
                    over = over & active[:, None]
                self.over_ticks.copy_(torch.where(over, self.over_ticks + 1, 0))
                hit = (self.over_ticks >= ticks[:, None]).any(1) | (raw_rates.abs().amax(1) >= hard)
            self.guard_mask |= hit.long() * 32
        return self.guard_mask != 0
