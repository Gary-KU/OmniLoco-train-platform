"""Config-driven XZ-plane mirror symmetry for arbitrary N-DOF articulated robots.

Works for any open-chain robot (12-DOF quadruped, 16-DOF wheel-quadruped, biped, etc.)
given its declarative `(mirror_joint_perm, mirror_joint_sign)` involution from
`ArticulatedRobotSpec`.

Standard single-frame observation layout (`frame_dim = 9 + 3*N`):
  [0..2]       body angular velocity (gyro_x, gyro_y, gyro_z)  -> (-, +, -)
  [3..5]       projected gravity (gx, gy, gz)                  -> (+, -, +)
  [6..8]       velocity command (vx, vy, yaw_rate)             -> (+, -, -)
  [9..9+N-1]   joint position offsets (q - default_q)          -> perm + sign
  [9+N..9+2N-1] joint velocities (dq)                          -> perm + sign
  [9+2N..9+3N-1] previous raw actions                          -> perm + sign
"""

from __future__ import annotations

import torch


class GenericJointMirror:
    """Exact involution mirror transform and differentiable PPO consistency loss."""

    def __init__(
        self,
        joint_perm: tuple[int, ...] | list[int],
        joint_sign: tuple[float, ...] | list[float],
        *,
        history_frames: int = 1,
        weight: float = 1.0,
        device: str | torch.device = "cpu",
    ):
        self.num_joints = len(joint_perm)
        self.history_frames = int(history_frames)
        self.frame_dim = 9 + 3 * self.num_joints
        self.weight = float(weight)
        self.device = torch.device(device)
        self.perm = torch.tensor(joint_perm, dtype=torch.long, device=self.device)
        self.sign = torch.tensor(joint_sign, dtype=torch.float32, device=self.device)

    def reflect_action(self, actions: torch.Tensor) -> torch.Tensor:
        perm = self.perm.to(actions.device)
        sign = self.sign.to(actions.device, dtype=actions.dtype)
        return actions[:, perm] * sign.unsqueeze(0)

    def reflect_obs(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(-1, self.frame_dim)
        y = x.clone()
        # Flip roll rate [0], yaw rate [2], gravity_y [4], cmd_vy [7], cmd_yaw [8].
        y[:, [0, 2, 4, 7, 8]] = -x[:, [0, 2, 4, 7, 8]]
        n = self.num_joints
        perm = self.perm.to(x.device)
        sign = self.sign.to(x.device, dtype=x.dtype).unsqueeze(0)
        y[:, 9 : 9 + n] = x[:, 9 : 9 + n][:, perm] * sign
        y[:, 9 + n : 9 + 2 * n] = x[:, 9 + n : 9 + 2 * n][:, perm] * sign
        y[:, 9 + 2 * n : 9 + 3 * n] = x[:, 9 + 2 * n : 9 + 3 * n][:, perm] * sign
        return y.reshape_as(obs)

    def loss(self, policy, obs: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        if self.weight <= 0.0:
            return obs.new_zeros(())
        obs_m = self.reflect_obs(obs)
        mu_m = policy.actor(obs_m)
        return self.weight * (mu_m - self.reflect_action(mu)).square().mean()
