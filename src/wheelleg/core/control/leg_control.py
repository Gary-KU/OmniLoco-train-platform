"""可选髋关节 PD 与径向支撑前馈；支持传入自定义 RobotSpec。"""

import math

import torch
from wheelleg.core.constants import DEFAULT_LEG_KD
from wheelleg.core.model.kinematics import inverse_symmetric
from wheelleg.core.model.robot_spec import resolve_robot_spec


def hip_targets(leg_lengths, robot=None):
    """腿长 [N] 或左右独立腿长 [N,2] → 四髋目标（按 RobotSpec 定义的髋关节顺序）。"""
    spec = resolve_robot_spec(robot)
    if leg_lengths.ndim == 1:
        leg_lengths = leg_lengths[:, None].expand(-1, 2)
    if leg_lengths.ndim != 2 or leg_lengths.shape[1] != 2:
        raise ValueError("leg_lengths must have shape [N] or [N,2] (left,right)")
    p1, p4 = inverse_symmetric(leg_lengths, robot=spec)
    off1, off4 = spec.hip_zero_offsets_rad
    q1, q4 = p1 - off1, p4 - off4
    out = torch.empty((leg_lengths.shape[0], 4), dtype=q1.dtype, device=q1.device)
    out[:, spec.hip_phi1_indices[0]] = q1[:, 0]
    out[:, spec.hip_phi1_indices[1]] = q1[:, 1]
    out[:, spec.hip_phi4_indices[0]] = q4[:, 0]
    out[:, spec.hip_phi4_indices[1]] = q4[:, 1]
    return out


def hip_pd_torques(
    positions, velocities, targets, kp=80.0, kd=DEFAULT_LEG_KD, differential_kd=0.0
):
    """输出未限幅 PD 力矩（N·m）；与前馈和 RL 残差相加后，环境统一限幅。"""
    if positions.ndim != 2 or positions.shape[1] != 4:
        raise ValueError("Hip positions must have shape [N,4]")
    if velocities.shape != positions.shape or targets.shape != positions.shape:
        raise ValueError(
            "Hip positions, velocities and targets must have matching shapes"
        )
    if not math.isfinite(kp) or kp <= 0 or not math.isfinite(kd) or kd < 0:
        raise ValueError("Require finite kp > 0 and kd >= 0")
    if not math.isfinite(differential_kd) or differential_kd < 0:
        raise ValueError("Require finite differential_kd >= 0")
    torques = kp * (targets - positions) - kd * velocities
    if differential_kd:
        # 四髋顺序 LF,LH,RF,RH；镜像对应为 LF↔RH、LH↔RF。
        # 只阻尼左右反向的速度分量，共同前后运动不增加阻尼。
        # 附加项的机械功率为 -kd/2 * Σ(左右速度差)^2 <= 0。
        differential_velocity = (velocities - velocities.flip(-1)) * 0.5
        torques -= differential_kd * differential_velocity
    return torques


def _radial_leg_jacobian(phi1, phi4, robot=None):
    """d(length)/d(phi1, phi4), from the two lower-link circle constraints.

    The upper circle intersection is the assembly branch in kinematics.fivebar.
    Invalid or near-singular geometry contributes no feedforward. The derivative
    cap (m/rad) is only a singularity safeguard, not an actuator torque limit.
    """
    spec = resolve_robot_spec(robot)
    upper, lower = spec.upper_m, spec.lower_m
    hip_span, hip_down = spec.hip_span_m, spec.hip_down_m
    finite = torch.isfinite(phi1) & torch.isfinite(phi4)
    phi1 = torch.where(finite, phi1, torch.zeros_like(phi1))
    phi4 = torch.where(finite, phi4, torch.zeros_like(phi4))
    bx, by = upper * torch.cos(phi1), upper * torch.sin(phi1)
    dx, dy = hip_span + upper * torch.cos(phi4), hip_down + upper * torch.sin(phi4)
    ux, uy = dx - bx, dy - by
    distance2 = ux.square() + uy.square()
    distance = torch.sqrt(distance2.clamp_min(1e-12))
    height2 = lower**2 - 0.25 * distance2
    height = torch.sqrt(height2.clamp_min(0))
    cx = 0.5 * (bx + dx) - height * uy / distance
    cy = 0.5 * (by + dy) + height * ux / distance
    r1x, r1y, r4x, r4y = cx - bx, cy - by, cx - dx, cy - dy
    determinant = r1x * r4y - r1y * r4x
    safe_determinant = torch.where(
        determinant.abs() > 1e-6, determinant, torch.ones_like(determinant)
    )
    length = torch.sqrt(
        (cx - (hip_span / 2)).square() + (cy - hip_down / 2).square()
    ).clamp_min(1e-6)
    # r1 dot dC = r1 dot dB; r4 dot dC = r4 dot dD.
    rhs1 = upper * (-r1x * torch.sin(phi1) + r1y * torch.cos(phi1))
    rhs4 = upper * (-r4x * torch.sin(phi4) + r4y * torch.cos(phi4))
    gradient1 = (
        rhs1
        * ((cx - (hip_span / 2)) * r4y - (cy - hip_down / 2) * r4x)
        / (safe_determinant * length)
    )
    gradient4 = (
        rhs4
        * (-(cx - (hip_span / 2)) * r1y + (cy - hip_down / 2) * r1x)
        / (safe_determinant * length)
    )
    valid = (
        finite
        & (distance2 > 1e-10)
        & (height2 > 1e-10)
        & (determinant.abs() > 1e-6)
        & (length > 1e-6)
    )
    gradient = torch.stack((gradient1, gradient4), dim=-1).clamp(-0.5, 0.5)
    return torch.where(valid.unsqueeze(-1), gradient, torch.zeros_like(gradient))


def hip_support_torques(positions, force_per_leg, robot=None):
    """Return hip torques in RobotSpec action order for scalar or [N,2] leg loads.

    Virtual work gives tau = (dL/dq)^T F, so positive force extends each leg.
    A zero force exactly disables this term.
    """
    spec = resolve_robot_spec(robot)
    if positions.ndim != 2 or positions.shape[1] != 4:
        raise ValueError("Hip positions must have shape [N,4]")
    if isinstance(force_per_leg, torch.Tensor):
        force = force_per_leg.to(device=positions.device, dtype=positions.dtype)
        if (
            force.shape != (positions.shape[0], 2)
            or not bool(torch.isfinite(force).all())
            or bool((force < 0).any())
        ):
            raise ValueError(
                "Support force tensor must be finite nonnegative [N,2] (left,right)"
            )
        force_left = force[:, 0:1]
        force_right = force[:, 1:2]
    else:
        scalar = float(force_per_leg)
        if not math.isfinite(scalar) or scalar < 0:
            raise ValueError("force_per_leg must be a finite scalar >= 0")
        if scalar == 0:
            return torch.zeros_like(positions)
        force_left = force_right = scalar

    off1, off4 = spec.hip_zero_offsets_rad
    i1_l, i1_r = spec.hip_phi1_indices
    i4_l, i4_r = spec.hip_phi4_indices
    left = _radial_leg_jacobian(
        off1 + positions[:, i1_l], off4 + positions[:, i4_l], robot=spec
    )
    right = _radial_leg_jacobian(
        off1 + positions[:, i1_r], off4 + positions[:, i4_r], robot=spec
    )
    out = torch.empty_like(positions)
    out[:, i1_l] = left[:, 0] * (
        force_left[:, 0] if isinstance(force_left, torch.Tensor) else force_left
    )
    out[:, i4_l] = left[:, 1] * (
        force_left[:, 0] if isinstance(force_left, torch.Tensor) else force_left
    )
    out[:, i1_r] = right[:, 0] * (
        force_right[:, 0] if isinstance(force_right, torch.Tensor) else force_right
    )
    out[:, i4_r] = right[:, 1] * (
        force_right[:, 0] if isinstance(force_right, torch.Tensor) else force_right
    )
    return out
