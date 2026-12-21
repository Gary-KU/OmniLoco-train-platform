"""Five-bar Virtual Model Control (VMC) 2x2 Jacobian and J^T torque mapping."""

from __future__ import annotations

import torch

from omniloco.core.model.robot_spec import RobotSpec, resolve_robot_spec


def vmc_leg_jacobian(
    hip_positions: torch.Tensor, robot: RobotSpec | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute analytic five-bar VMC Jacobian for both legs in RobotSpec coordinates.

    Returns:
        (dL_dphi1, dL_dphi4, dalpha_dphi1, dalpha_dphi4), each shape [N, 2] (left, right),
        where alpha = pi/2 - sensor_leg_angle matches the Gary-KU/mylegwheel convention.
    """
    spec = resolve_robot_spec(robot)
    upper, lower = spec.upper_m, spec.lower_m
    hip_span, hip_down = spec.hip_span_m, spec.hip_down_m
    off1, off4 = spec.hip_zero_offsets_rad
    p1_idx = list(spec.hip_phi1_indices)
    p4_idx = list(spec.hip_phi4_indices)

    phi1 = off1 + hip_positions[:, p1_idx]
    phi4 = off4 + hip_positions[:, p4_idx]
    finite = torch.isfinite(phi1) & torch.isfinite(phi4)
    phi1 = torch.where(finite, phi1, torch.zeros_like(phi1))
    phi4 = torch.where(finite, phi4, torch.zeros_like(phi4))

    bx, by = upper * torch.cos(phi1), upper * torch.sin(phi1)
    dx, dy = hip_span + upper * torch.cos(phi4), hip_down + upper * torch.sin(phi4)
    ux, uy = dx - bx, dy - by
    d2 = ux.square() + uy.square()
    d = d2.clamp_min(1e-12).sqrt()
    h2 = lower**2 - 0.25 * d2
    h = h2.clamp_min(0.0).sqrt()

    cx = 0.5 * (bx + dx) - h * uy / d
    cy = 0.5 * (by + dy) + h * ux / d
    rx = cx - 0.5 * hip_span
    ry = cy - 0.5 * hip_down
    len2 = (rx.square() + ry.square()).clamp_min(1e-10)
    length = len2.sqrt()

    r1x, r1y = cx - bx, cy - by
    r4x, r4y = cx - dx, cy - dy
    det = r1x * r4y - r1y * r4x
    valid = (
        finite
        & (d2 > 1e-10)
        & (d2 < 4.0 * lower**2)
        & (h2 > 1e-10)
        & (det.abs() > 1e-8)
        & (len2 > 1e-10)
    )
    den = torch.where(valid, det, torch.ones_like(det))

    q1 = upper * (-r1x * torch.sin(phi1) + r1y * torch.cos(phi1))
    q4 = upper * (-r4x * torch.sin(phi4) + r4y * torch.cos(phi4))

    jx1, jy1 = (r4y * q1) / den, (-r4x * q1) / den
    jx4, jy4 = (-r1y * q4) / den, (r1x * q4) / den

    dL_dphi1 = (rx * jx1 + ry * jy1) / length
    dL_dphi4 = (rx * jx4 + ry * jy4) / length

    sign = hip_positions.new_tensor(spec.sensor_leg_angle_signs)
    dalpha_dphi1 = -sign * (rx * jy1 - ry * jx1) / len2
    dalpha_dphi4 = -sign * (rx * jy4 - ry * jx4) / len2

    zero = torch.zeros_like(dL_dphi1)
    return (
        torch.where(valid, dL_dphi1.clamp(-0.5, 0.5), zero),
        torch.where(valid, dL_dphi4.clamp(-0.5, 0.5), zero),
        torch.where(valid, dalpha_dphi1.clamp(-5.0, 5.0), zero),
        torch.where(valid, dalpha_dphi4.clamp(-5.0, 5.0), zero),
    )


def vmc_hip_torques(
    hip_positions: torch.Tensor,
    axial_force_n: torch.Tensor,
    pitch_torque_nm: torch.Tensor,
    robot: RobotSpec | None = None,
) -> torch.Tensor:
    """Map per-leg virtual [F_axial, Tp] to 4 hip joint torques via J^T."""
    spec = resolve_robot_spec(robot)
    dL1, dL4, da1, da4 = vmc_leg_jacobian(hip_positions, robot=spec)
    tau1 = dL1 * axial_force_n + da1 * pitch_torque_nm
    tau4 = dL4 * axial_force_n + da4 * pitch_torque_nm

    out = torch.empty_like(hip_positions)
    out[:, spec.hip_phi1_indices[0]] = tau1[:, 0]
    out[:, spec.hip_phi1_indices[1]] = tau1[:, 1]
    out[:, spec.hip_phi4_indices[0]] = tau4[:, 0]
    out[:, spec.hip_phi4_indices[1]] = tau4[:, 1]
    return out
