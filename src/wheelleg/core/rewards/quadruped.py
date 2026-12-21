"""Pure PyTorch locomotion reward terms for N-DOF quadruped robots (zero simulator imports)."""

from __future__ import annotations

import torch

DEFAULT_QUADRUPED_REWARDS = {
    "tracking_lin_vel": 1.6,
    "tracking_ang_vel": 0.85,
    "tracking_sigma_lin": 0.25,
    "tracking_sigma_ang": 0.25,
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.05,
    "orientation": -2.5,
    "base_height": -12.0,
    "feet_air_time": 1.0,
    "feet_air_time_target_s": 0.35,
    "stand_still": -0.25,
    "hip_abduction": -0.35,
    "dof_torques": -1.0e-4,
    "dof_acc": -2.5e-7,
    "action_rate": -0.015,
    "action_smoothness": -0.005,
    "alive": 0.15,
    "termination": -2.0,
    "only_positive_rewards": True,
}


def compute_quadruped_rewards(
    *,
    body_lin_vel: torch.Tensor,
    body_ang_vel: torch.Tensor,
    proj_gravity: torch.Tensor,
    base_height: torch.Tensor,
    nominal_height: float,
    commands: torch.Tensor,
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    prev_joint_vel: torch.Tensor,
    actions: torch.Tensor,
    prev_actions: torch.Tensor,
    prev2_actions: torch.Tensor,
    torques: torch.Tensor,
    feet_air_time: torch.Tensor,
    first_contact: torch.Tensor,
    terminated: torch.Tensor,
    dt: float,
    hip_abduction_indices: tuple[int, ...] = (),
    weights: dict | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute scalar per-env locomotion reward and diagnostic term breakdown."""
    w = DEFAULT_QUADRUPED_REWARDS if weights is None else {**DEFAULT_QUADRUPED_REWARDS, **weights}
    cmd_xy = commands[:, :2]
    cmd_yaw = commands[:, 2]
    moving = (torch.linalg.vector_norm(cmd_xy, dim=-1) > 0.05) | (cmd_yaw.abs() > 0.08)

    lin_err = (cmd_xy - body_lin_vel[:, :2]).square().sum(dim=-1)
    ang_err = (cmd_yaw - body_ang_vel[:, 2]).square()

    r_track_lin = float(w["tracking_lin_vel"]) * torch.exp(-lin_err / float(w["tracking_sigma_lin"]))
    r_track_ang = float(w["tracking_ang_vel"]) * torch.exp(-ang_err / float(w["tracking_sigma_ang"]))
    r_lin_z = float(w["lin_vel_z"]) * body_lin_vel[:, 2].square()
    r_ang_xy = float(w["ang_vel_xy"]) * body_ang_vel[:, :2].square().sum(dim=-1)
    r_orient = float(w["orientation"]) * proj_gravity[:, :2].square().sum(dim=-1)
    r_height = float(w["base_height"]) * (base_height - float(nominal_height)).square()

    air_target = float(w["feet_air_time_target_s"])
    air_bonus = ((feet_air_time - air_target).clamp(-0.05, 0.35) * first_contact.float()).sum(dim=-1)
    r_air = float(w["feet_air_time"]) * air_bonus * moving.float()

    dof_err = (joint_pos - default_joint_pos.unsqueeze(0)).square()
    r_stand = float(w["stand_still"]) * dof_err.sum(dim=-1) * (~moving).float()
    if hip_abduction_indices:
        idx = list(hip_abduction_indices)
        r_hip = float(w["hip_abduction"]) * dof_err[:, idx].sum(dim=-1)
    else:
        r_hip = torch.zeros_like(r_track_lin)

    r_torque = float(w["dof_torques"]) * torques.square().sum(dim=-1)
    dof_acc = (joint_vel - prev_joint_vel) / max(float(dt), 1e-6)
    r_acc = float(w["dof_acc"]) * dof_acc.square().sum(dim=-1)
    r_rate = float(w["action_rate"]) * (actions - prev_actions).square().sum(dim=-1)
    r_smooth = float(w["action_smoothness"]) * (actions - 2.0 * prev_actions + prev2_actions).square().sum(dim=-1)
    r_alive = float(w["alive"]) * (~terminated).float()
    r_term = float(w["termination"]) * terminated.float()

    total = (
        r_track_lin + r_track_ang + r_lin_z + r_ang_xy + r_orient + r_height
        + r_air + r_stand + r_hip + r_torque + r_acc + r_rate + r_smooth + r_alive
    )
    if w.get("only_positive_rewards", True):
        total = total.clamp_min(0.0)
    total = (total + r_term) * float(dt)

    terms = {
        "tracking_lin_vel": r_track_lin.mean(),
        "tracking_ang_vel": r_track_ang.mean(),
        "orientation": r_orient.mean(),
        "base_height": r_height.mean(),
        "feet_air_time": r_air.mean(),
        "action_rate": r_rate.mean(),
    }
    return total, terms
