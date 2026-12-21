"""Low-noise first-order momentum Disturbance Observer (DOB) for wheel stiction & load rejection.

Uses the strictly proper Q-filter form (no differentiation of noisy encoder velocity):
    dz/dt = -g * z + g * (tau_applied + g * J_eff * omega_w)
    d_hat = z - g * J_eff * omega_w

In the Laplace domain: d_hat(s) = (g / (s + g)) * (tau_applied - J_eff * s * omega_w),
which estimates lumped Coulomb static friction, cogging torque, and slope/COM load
without knowing the friction magnitude in advance.
"""

from __future__ import annotations

import math
import torch


class WheelDisturbanceObserver:
    """Vectorized per-environment (scalar or per-wheel) disturbance observer."""

    def __init__(
        self,
        count: int,
        bandwidth_rad_s: float = 20.0,
        effective_inertia_kg_m2: float = 0.0008,
        limit_nm: float = 0.015,
        leak_rad_s: float = 0.0,
        channels: int = 1,
        device: str = "cpu",
    ):
        if bandwidth_rad_s < 0 or effective_inertia_kg_m2 <= 0 or limit_nm < 0 or leak_rad_s < 0:
            raise ValueError("Invalid WheelDisturbanceObserver parameters")
        if channels < 1:
            raise ValueError("channels must be >= 1")
        self.g = float(bandwidth_rad_s)
        self.j_eff = float(effective_inertia_kg_m2)
        self.limit_nm = float(limit_nm)
        self.leak = float(leak_rad_s)
        self.channels = int(channels)
        shape = (count,) if self.channels == 1 else (count, self.channels)
        self.z = torch.zeros(shape, device=device)
        self.d_hat = torch.zeros(shape, device=device)
        self.prev_tau_applied = torch.zeros(shape, device=device)

    def reset(self, ids: torch.Tensor) -> None:
        self.z[ids] = 0.0
        self.d_hat[ids] = 0.0
        self.prev_tau_applied[ids] = 0.0

    def _expand(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.channels > 1 and tensor.ndim == 1:
            return tensor[:, None]
        return tensor

    def update(
        self,
        omega_w: torch.Tensor,
        step_dt: torch.Tensor,
        due: torch.Tensor,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Estimate disturbance torque [N*m] from previous applied wheel torque and current wheel speed."""
        if self.g <= 0.0 or self.limit_nm <= 0.0:
            return torch.zeros_like(self.d_hat)

        dt_b = self._expand(step_dt)
        due_b = self._expand(due)
        g_j_w = self.g * self.j_eff * omega_w
        # Exact exponential integration for z_dot = -g * z + g * (tau_prev + g * J * omega)
        alpha = -torch.expm1(-self.g * dt_b)
        target_z = self.prev_tau_applied + g_j_w
        new_z = self.z + alpha * (target_z - self.z)
        if self.leak > 0.0:
            new_z = new_z * torch.exp(-self.leak * dt_b)
        new_d = (new_z - g_j_w).clamp(-self.limit_nm, self.limit_nm)
        # Keep z consistent with clamped d_hat to prevent integrator windup
        new_z = new_d + g_j_w

        if active is not None:
            active_b = self._expand(active)
            decay = torch.exp(-self.g * dt_b)
            new_d = torch.where(active_b, new_d, self.d_hat * decay)
            new_z = torch.where(active_b, new_z, new_d + g_j_w)

        self.z = torch.where(due_b, new_z, self.z)
        self.d_hat = torch.where(due_b, new_d, self.d_hat)
        return self.d_hat

    def record_applied(self, tau_applied: torch.Tensor, due: torch.Tensor) -> None:
        """Record actual clamped wheel torque applied on this tick for the next observer update."""
        due_b = self._expand(due)
        self.prev_tau_applied = torch.where(due_b, tau_applied.detach(), self.prev_tau_applied)
