"""Generic 1 kHz / high-rate Sim2Real MIT-PD actuator execution chain for N-DOF articulated robots.

Pure PyTorch (zero simulator imports). Supports:
  - Position-PD joints: tau = Kp * (q_default + action_scale * action - q) - Kd * dq
  - Optional wheel joints (`wheel_joint_indices`): tau = Kd * (action_scale * action - dq)
  - 1st-order FOC current/torque lag (`tau_act_s` + per-env `tau_range_s`)
  - CAN-FD / EtherCAT transport delay ring buffer (`exec_delay_steps` + `exec_delay_steps_range`)
  - Optional torque slew rate limiting (`torque_slew_nm_s`)
  - Per-env Kp / Kd / motor-strength / joint-zero-offset domain randomization
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from omniloco.core.model.articulated_spec import ArticulatedRobotSpec


@dataclass(frozen=True)
class JointMITConfig:
    action_clip: float = 10.0
    tau_act_s: float = 0.002
    tau_range_s: tuple[float, float] | None = None
    exec_delay_steps: int = 0
    exec_delay_steps_range: tuple[int, int] | None = None
    torque_slew_nm_s: float | None = None
    kp_scale_range: tuple[float, float] = (1.0, 1.0)
    kd_scale_range: tuple[float, float] = (1.0, 1.0)
    motor_strength_range: tuple[float, float] = (1.0, 1.0)
    joint_zero_offset_range_rad: tuple[float, float] = (0.0, 0.0)


class JointMITExecution:
    """Vectorized Sim2Real MIT-PD actuator pipeline for arbitrary N-DOF articulated robots."""

    def __init__(
        self,
        num_envs: int,
        physics_dt: float,
        robot: ArticulatedRobotSpec,
        config: dict | JointMITConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        seed: int = 42,
    ):
        self.num_envs = int(num_envs)
        self.physics_dt = float(physics_dt)
        self.robot = robot
        self.device = torch.device(device)
        if config is None:
            self.cfg = JointMITConfig()
        elif isinstance(config, JointMITConfig):
            self.cfg = config
        else:
            valid = {k: v for k, v in config.items() if k in JointMITConfig.__dataclass_fields__}
            for k in ("tau_range_s", "exec_delay_steps_range", "kp_scale_range", "kd_scale_range",
                      "motor_strength_range", "joint_zero_offset_range_rad"):
                if k in valid and valid[k] is not None:
                    valid[k] = tuple(valid[k])
            self.cfg = JointMITConfig(**valid)

        n = robot.num_actions
        self.num_actions = n
        self.default_q = torch.tensor(robot.default_joint_pos, dtype=torch.float32, device=self.device)
        self.kp_nom = torch.tensor(robot.kp, dtype=torch.float32, device=self.device)
        self.kd_nom = torch.tensor(robot.kd, dtype=torch.float32, device=self.device)
        self.action_scale = torch.tensor(robot.action_scale, dtype=torch.float32, device=self.device)
        self.torque_limit = torch.tensor(robot.torque_limits_nm, dtype=torch.float32, device=self.device)
        self.is_wheel = torch.zeros(n, dtype=torch.bool, device=self.device)
        if robot.wheel_joint_indices:
            self.is_wheel[list(robot.wheel_joint_indices)] = True

        self.rng = torch.Generator(device=self.device).manual_seed(int(seed) + 1301)
        self.kp_scale = torch.ones(num_envs, n, dtype=torch.float32, device=self.device)
        self.kd_scale = torch.ones(num_envs, n, dtype=torch.float32, device=self.device)
        self.motor_strength = torch.ones(num_envs, n, dtype=torch.float32, device=self.device)
        self.zero_offset = torch.zeros(num_envs, n, dtype=torch.float32, device=self.device)

        self.tau_act = torch.full((num_envs, 1), float(self.cfg.tau_act_s), dtype=torch.float32, device=self.device)
        self.applied_torque = torch.zeros(num_envs, n, dtype=torch.float32, device=self.device)
        self.commanded_torque = torch.zeros(num_envs, n, dtype=torch.float32, device=self.device)
        self.target_q = self.default_q.unsqueeze(0).repeat(num_envs, 1)

        self._delay_cap = 16
        self._ring = torch.zeros(num_envs, self._delay_cap, n, dtype=torch.float32, device=self.device)
        self._slot = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._delay_steps = torch.full((num_envs,), int(self.cfg.exec_delay_steps), dtype=torch.long, device=self.device)
        self._delay_enabled = (self.cfg.exec_delay_steps > 0) or (self.cfg.exec_delay_steps_range is not None)
        self._row_idx = torch.arange(num_envs, dtype=torch.long, device=self.device)

    def _uniform(self, shape, lo: float, hi: float) -> torch.Tensor:
        if abs(hi - lo) < 1e-12:
            return torch.full(shape, float(lo), dtype=torch.float32, device=self.device)
        return lo + (hi - lo) * torch.rand(shape, generator=self.rng, device=self.device, dtype=torch.float32)

    def reset(self, ids: torch.Tensor | None = None, *, randomize: bool = True):
        if ids is None:
            ids = self._row_idx
        if ids.numel() == 0:
            return
        m = ids.numel()
        self.applied_torque[ids] = 0.0
        self.commanded_torque[ids] = 0.0
        self.target_q[ids] = self.default_q
        self._ring[ids] = 0.0
        self._slot[ids] = 0
        if randomize:
            self.kp_scale[ids] = self._uniform((m, self.num_actions), *self.cfg.kp_scale_range)
            self.kd_scale[ids] = self._uniform((m, self.num_actions), *self.cfg.kd_scale_range)
            self.motor_strength[ids] = self._uniform((m, self.num_actions), *self.cfg.motor_strength_range)
            self.zero_offset[ids] = self._uniform((m, self.num_actions), *self.cfg.joint_zero_offset_range_rad)
            if self.cfg.tau_range_s is not None:
                self.tau_act[ids] = self._uniform((m, 1), float(self.cfg.tau_range_s[0]), float(self.cfg.tau_range_s[1]))
            else:
                self.tau_act[ids] = float(self.cfg.tau_act_s)
            if self.cfg.exec_delay_steps_range is not None:
                lo_d, hi_d = int(self.cfg.exec_delay_steps_range[0]), int(self.cfg.exec_delay_steps_range[1])
                self._delay_steps[ids] = torch.randint(lo_d, hi_d + 1, (m,), generator=self.rng, device=self.device)
            else:
                self._delay_steps[ids] = int(self.cfg.exec_delay_steps)
        else:
            self.kp_scale[ids] = 1.0
            self.kd_scale[ids] = 1.0
            self.motor_strength[ids] = 1.0
            self.zero_offset[ids] = 0.0
            self.tau_act[ids] = float(self.cfg.tau_act_s)
            self._delay_steps[ids] = int(self.cfg.exec_delay_steps)

    def measure_positions(self, true_q: torch.Tensor) -> torch.Tensor:
        return true_q + self.zero_offset

    def set_actions(self, actions: torch.Tensor):
        clipped = actions.clamp(-self.cfg.action_clip, self.cfg.action_clip)
        self.target_q = torch.where(
            self.is_wheel.unsqueeze(0),
            clipped * self.action_scale.unsqueeze(0),
            self.default_q.unsqueeze(0) + clipped * self.action_scale.unsqueeze(0),
        )

    def step_substep(self, true_q: torch.Tensor, true_dq: torch.Tensor) -> torch.Tensor:
        q_meas = true_q + self.zero_offset
        kp = self.kp_nom.unsqueeze(0) * self.kp_scale
        kd = self.kd_nom.unsqueeze(0) * self.kd_scale
        pos_tau = kp * (self.target_q - q_meas) - kd * true_dq
        vel_tau = kd * (self.target_q - true_dq)
        desired = torch.where(self.is_wheel.unsqueeze(0), vel_tau, pos_tau)
        desired = desired.clamp(-self.torque_limit.unsqueeze(0), self.torque_limit.unsqueeze(0))

        if self.cfg.torque_slew_nm_s is not None and self.cfg.torque_slew_nm_s > 0:
            max_delta = float(self.cfg.torque_slew_nm_s) * self.physics_dt
            desired = self.commanded_torque + (desired - self.commanded_torque).clamp(-max_delta, max_delta)
        self.commanded_torque.copy_(desired)

        if self._delay_enabled:
            self._ring[self._row_idx, self._slot] = desired
            read_slot = (self._slot - self._delay_steps) % self._delay_cap
            wire = self._ring[self._row_idx, read_slot]
            self._slot.copy_((self._slot + 1) % self._delay_cap)
        else:
            wire = desired

        # 1st-order actuator / FOC torque lag.
        has_lag = self.tau_act > 1e-7
        alpha = torch.where(has_lag, -torch.expm1(-self.physics_dt / self.tau_act.clamp_min(1e-7)), torch.ones_like(self.tau_act))
        self.applied_torque.add_(alpha * (wire - self.applied_torque))
        return (self.applied_torque * self.motor_strength).clamp(
            -self.torque_limit.unsqueeze(0), self.torque_limit.unsqueeze(0)
        )
