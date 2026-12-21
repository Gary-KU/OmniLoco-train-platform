"""Command sampling and acceleration limits shared by training and playback."""

import math

import torch


def motion_command_start_steps(commands, actuator_blend_s, policy_dt):
    """Training command release is independent of the actuator handover clock.

    Missing/None preserves the historical handover-duration gate. An explicit
    value changes command coverage only; it never advances actuator elapsed
    time, changes gains, or substitutes simulator truth for observations.
    """
    seconds = commands.get('motion_start_seconds')
    if seconds is None:
        seconds = actuator_blend_s
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds < 0
            or isinstance(policy_dt, bool) or not isinstance(policy_dt, (int, float))
            or not math.isfinite(policy_dt) or policy_dt <= 0):
        raise ValueError('Motion command start must be finite and nonnegative; policy dt must be positive')
    return math.ceil(seconds / policy_dt)


def validate_command_limits(dt, linear_acceleration, yaw_acceleration, leg_length_rate=0.0):
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Command dt must be finite and positive")
    for name, value in (("linear_acceleration", linear_acceleration),
                        ("yaw_acceleration", yaw_acceleration),
                        ("leg_length_rate", leg_length_rate)):
        if not math.isfinite(value) or value < 0:
            raise ValueError("{} must be finite and nonnegative".format(name))


def slew_commands(current, target, dt, linear_acceleration=0.0, yaw_acceleration=0.0,
                  leg_length_rate=0.0, *, linear_stop_deceleration=None,
                  reverse_stop_deceleration=None, linear_stop_with_yaw=False):
    """Limit velocity changes per simulation second; zero disables a limit.

    Commands have shape [..., 4] and order [vx, vy, yaw_rate, leg_length].
    The planar limit applies to the norm of the velocity change, while yaw
    and leg length are limited independently when their limits are nonzero.
    Stop rates apply at a zero motion target. With linear_stop_with_yaw,
    an independent yaw correction does not suppress planar braking.
    The reverse rate applies when the current forward command is negative.
    """
    validate_command_limits(dt, linear_acceleration, yaw_acceleration, leg_length_rate)
    for name, rate in (("linear_stop_deceleration", linear_stop_deceleration),
                       ("reverse_stop_deceleration", reverse_stop_deceleration)):
        if rate is not None and (isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if (current.shape != target.shape or current.ndim < 1 or current.shape[-1] != 4
            or not current.is_floating_point() or not target.is_floating_point()):
        raise ValueError("Current and target commands must be floating tensors of equal shape [...,4]")
    if not bool(torch.isfinite(current).all() & torch.isfinite(target).all()):
        raise ValueError("Command values must be finite")
    result = target.clone()
    apply_stop_rate = linear_stop_deceleration is not None or reverse_stop_deceleration is not None
    if linear_acceleration > 0 or apply_stop_rate:
        delta = target[..., :2] - current[..., :2]
        norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        divisor = norm.clamp_min(1e-12)
        step_limit = linear_acceleration * dt if linear_acceleration > 0 else divisor
        if apply_stop_rate:
            stop_dims = 2 if linear_stop_with_yaw else 3
            stopping = (target[..., :stop_dims] == 0).all(dim=-1, keepdim=True)
            if linear_stop_deceleration is not None:
                step_limit = torch.where(stopping, linear_stop_deceleration * dt, step_limit)
            if reverse_stop_deceleration is not None:
                reversing = current[..., :1] < 0
                step_limit = torch.where(stopping & reversing, reverse_stop_deceleration * dt, step_limit)
        scale = torch.clamp(step_limit / divisor, max=1.0)
        result[..., :2] = current[..., :2] + delta * scale
    if yaw_acceleration > 0:
        delta = (target[..., 2] - current[..., 2]).clamp(
            -yaw_acceleration * dt, yaw_acceleration * dt)
        result[..., 2] = current[..., 2] + delta
    if leg_length_rate > 0:
        delta = (target[..., 3] - current[..., 3]).clamp(-leg_length_rate * dt, leg_length_rate * dt)
        result[..., 3] = current[..., 3] + delta
    return result


def height_adaptive_envelope(eff_leg):
    """Piecewise-linear leg-height -> (vx_max, accel, stop_decel) safety envelope."""
    t1 = ((eff_leg - 0.090) / 0.010).clamp(0.0, 1.0)
    t2 = ((eff_leg - 0.100) / 0.005).clamp(0.0, 1.0)
    vx_max = 0.70 - 0.04 * t1 - 0.18 * t2      # 0.70 @ <=90mm -> 0.66 @ 100mm -> 0.48 @ 105mm
    accel = 0.38 - 0.02 * t1 - 0.04 * t2       # 0.38 @ <=90mm -> 0.36 @ 100mm -> 0.32 @ 105mm
    stop_decel = 0.50 - 0.10 * t1 - 0.08 * t2  # 0.50 @ <=90mm -> 0.40 @ 100mm -> 0.32 @ 105mm
    return vx_max, accel, stop_decel


v3_height_envelope = height_adaptive_envelope


class HeightAdaptiveSlew:
    """Exact vector PyTorch mirror of C99 wl_cmd_step (height-adaptive envelope + 0.20s LPF)."""

    def __init__(self, num_envs, device, *, vx_tau_s=0.20, leg_min_m=0.085, leg_max_m=0.105,
                 yaw_accel=3.5, leg_rate=0.01, dtype=torch.float32):
        self.vx_tau_s = float(vx_tau_s)
        self.leg_min_m = float(leg_min_m)
        self.leg_max_m = float(leg_max_m)
        self.yaw_accel = float(yaw_accel)
        self.leg_rate = float(leg_rate)
        self.ramp_vx = torch.zeros(num_envs, device=device, dtype=dtype)
        self.stop_mask = None

    def reset(self, ids=None, *, leg=0.090, vx=0.0):
        if ids is None:
            self.ramp_vx.fill_(vx)
        else:
            if isinstance(vx, torch.Tensor):
                self.ramp_vx[ids] = vx
            else:
                self.ramp_vx[ids] = float(vx)

    def step(self, current, target, dt):
        out = current.clone()
        leg_cur = current[:, 3].clamp(self.leg_min_m, self.leg_max_m)
        leg_tgt = target[:, 3].clamp(self.leg_min_m, self.leg_max_m)
        next_leg = (leg_cur + (leg_tgt - leg_cur).clamp(-self.leg_rate * dt, self.leg_rate * dt)).clamp(
            self.leg_min_m, self.leg_max_m
        )
        eff_leg = torch.maximum(leg_cur, torch.maximum(next_leg, leg_tgt))
        vx_max, accel, stop_decel = height_adaptive_envelope(eff_leg)

        vx = torch.clamp(target[:, 0], -vx_max, vx_max)
        cap = (1.8 - torch.maximum(vx.abs(), current[:, 0].abs())).clamp_min(0.0)
        yaw = torch.clamp(target[:, 2], -cap, cap)

        dv = vx - self.ramp_vx
        is_braking = (vx.abs() < self.ramp_vx.abs() - 1e-6) | (vx * self.ramp_vx < 0.0)
        limit = torch.where(is_braking, stop_decel, accel) * dt
        scale = torch.clamp(limit / dv.abs().clamp_min(1e-12), max=1.0)
        next_ramp = self.ramp_vx + dv * scale
        alpha = -math.expm1(-dt / self.vx_tau_s)
        next_vx = current[:, 0] + alpha * (next_ramp - current[:, 0])

        if self.stop_mask is not None:
            next_ramp = torch.where(self.stop_mask, torch.zeros_like(next_ramp), next_ramp)
            next_vx = torch.where(self.stop_mask, torch.zeros_like(next_vx), next_vx)

        self.ramp_vx.copy_(next_ramp)
        out[:, 0] = next_vx
        out[:, 1] = 0.0
        out[:, 2] = current[:, 2] + (yaw - current[:, 2]).clamp(-self.yaw_accel * dt, self.yaw_accel * dt)
        out[:, 3] = next_leg
        return out


V3CommandSlew = HeightAdaptiveSlew


class CommandGovernor:
    """Stateful wrapper for the same velocity limits used by the environment."""

    def __init__(self, initial_commands, linear_acceleration=0.0, yaw_acceleration=0.0):
        validate_command_limits(1.0, linear_acceleration, yaw_acceleration)
        self.linear_acceleration = float(linear_acceleration)
        self.yaw_acceleration = float(yaw_acceleration)
        self.commands = None
        self.target_commands = None
        self.reset(initial_commands)

    def reset(self, commands):
        if self.commands is None:
            value = torch.as_tensor(commands)
            if not value.is_floating_point():
                value = value.to(dtype=torch.float32)
        else:
            value = torch.as_tensor(commands, dtype=self.commands.dtype, device=self.commands.device)
            if value.shape != self.commands.shape:
                raise ValueError("Reset commands must preserve the governor's shape")
        if value.ndim < 1 or value.shape[-1] != 4 or not bool(torch.isfinite(value).all()):
            raise ValueError("Commands must be finite with shape [...,4]")
        self.commands = value.clone()
        self.target_commands = value.clone()
        return self.commands

    def step(self, target_commands, dt):
        target = torch.as_tensor(target_commands, dtype=self.commands.dtype, device=self.commands.device)
        updated = slew_commands(self.commands, target, dt,
                                self.linear_acceleration, self.yaw_acceleration)
        self.target_commands = target.clone()
        self.commands = updated
        return self.commands


def sample_command_targets(count, device, forward_range, yaw_range, leg_range,
                           zero_fraction=0.0):
    """Sample motion targets, optionally mixing in exact stationary commands."""
    if not 0 <= zero_fraction <= 1 or not math.isfinite(zero_fraction):
        raise ValueError("zero_fraction must be in [0,1]")
    if count < 0:
        raise ValueError("Command count must be nonnegative")
    result = torch.zeros(count, 4, device=device)
    for column, bounds in ((0, forward_range), (2, yaw_range), (3, leg_range)):
        low, high = bounds
        result[:, column] = low + (high-low)*torch.rand(count, device=device)
    if zero_fraction > 0:
        stopped = torch.rand(count, device=device) < zero_fraction
        result[stopped, :3] = 0.0
    return result


class PreviewSlew:
    """Preview-only linear ramp followed by a one-pole filter.

    Keep the unfiltered ramp separate from the observed command. Otherwise
    feeding the LPF back into the slew limiter divides the acceleration.
    """
    def __init__(self, tau):
        if not math.isfinite(tau) or tau < 0:
            raise ValueError("Invalid preview time constant")
        self.tau = tau
        self.reset()

    def reset(self):
        self.ramp = None
        self.stop_mask = None
        self.stop = False

    def __call__(self, current, target, dt, *args, **kwargs):
        raw = current.clone()
        if self.ramp is not None:
            raw[..., 0] = self.ramp
        result = slew_commands(raw, target, dt, *args, **kwargs)
        if self.stop:
            result[..., 0] = 0.
        self.ramp = result[..., 0].clone()
        if self.tau and not self.stop:
            result[..., 0] = torch.lerp(current[..., 0], self.ramp, -math.expm1(-dt / self.tau))
        if self.stop_mask is not None:
            self.ramp.masked_fill_(self.stop_mask, 0.)
            result[..., 0].masked_fill_(self.stop_mask, 0.)
        return result
