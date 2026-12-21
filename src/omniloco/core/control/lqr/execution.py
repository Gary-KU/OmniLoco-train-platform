"""Thin ExecutionChain adapter wrapping MyLegwheelLQRController for both backends."""

from __future__ import annotations

import torch

from omniloco.core.control.base_execution import ExecutionChain
from omniloco.core.control.lqr.controller import MyLegwheelLQRConfig, MyLegwheelLQRController
from omniloco.core.model.current_loop import CurrentLoop
from omniloco.core.model.robot_spec import RobotSpec, resolve_robot_spec


class MyLegwheelLQRExecution(ExecutionChain):
    """Adapts `MyLegwheelLQRController` to the shared `ExecutionChain` + `CurrentLoop` contract."""

    def __init__(
        self,
        count: int,
        physics_dt: float,
        config: dict | MyLegwheelLQRConfig | None = None,
        device: str = "cpu",
        motor_model: dict | None = None,
        robot: RobotSpec | None = None,
    ):
        self.robot = resolve_robot_spec(robot)
        if isinstance(config, MyLegwheelLQRConfig):
            self.config = config
        else:
            raw = {
                k: v
                for k, v in (config or {}).items()
                if k in MyLegwheelLQRConfig.__dataclass_fields__
            }
            self.config = MyLegwheelLQRConfig(**raw)

        self.physics_dt = float(physics_dt)
        self.device = device
        self.controller = MyLegwheelLQRController(count, self.config, self.robot, device=device)
        effective_motor_model = {
            "hip_tau_s": self.config.hip_current_tau_s,
            "wheel_tau_s": self.config.wheel_current_tau_s,
        }
        if motor_model:
            effective_motor_model.update(motor_model)
        self.current_loop = CurrentLoop(count, physics_dt, effective_motor_model, device)
        self.applied_iq = self.current_loop.current
        self.target_torque = torch.zeros(count, self.robot.num_actions, device=device)
        self.delay_substeps = max(0, round(self.config.command_delay_s / self.physics_dt))
        self.cmd_queue = torch.zeros(
            count, self.delay_substeps + 1, self.robot.num_actions, device=device
        )
        self.feedback_q = torch.zeros(count, self.robot.num_actions, device=device)
        self.feedback_v = torch.zeros(count, self.robot.num_actions, device=device)
        self.feedback_sensors = torch.zeros(count, 13, device=device)
        self.feedback_tick = torch.zeros(count, dtype=torch.long, device=device)
        self.feedback_sample_tick = torch.zeros(count, dtype=torch.long, device=device)
        self._guard_mask = torch.zeros(count, dtype=torch.long, device=device)
        self.elapsed = torch.zeros(count, device=device)
        self.last: dict = {}

    @property
    def guard_mask(self) -> torch.Tensor:
        return self._guard_mask

    def set_roll_feedback(self, roll_rad: torch.Tensor, roll_rate_rad_s: torch.Tensor) -> None:
        self.controller.set_roll_feedback(roll_rad, roll_rate_rad_s)

    def reset(self, ids, q, velocity=None, sensors=None):
        self.controller.reset(ids)
        self.current_loop.reset(ids)
        self.target_torque[ids] = 0.0
        self.cmd_queue[ids] = 0.0
        self.feedback_q[ids] = q[ids]
        self.feedback_v[ids] = 0.0 if velocity is None else velocity[ids]
        if sensors is not None:
            self.feedback_sensors[ids] = sensors[ids]
        self.feedback_tick[ids] = 0
        self.feedback_sample_tick[ids] = 0
        self._guard_mask[ids] = 0
        self.elapsed[ids] = 0.0

    def feedback_due(self) -> torch.Tensor:
        period = max(1, round(self.config.feedback_period_s / self.physics_dt))
        return (self.feedback_tick + 1) % period == 0

    def capture_feedback(self, q=None, velocity=None, sensors=None):
        due = self.feedback_due()
        self.feedback_tick += 1
        if bool(due.any()):
            self.feedback_q[due] = q[due]
            self.feedback_v[due] = velocity[due]
            self.feedback_sensors[due] = sensors[due]
            self.feedback_sample_tick[due] = self.feedback_tick[due]

    def prepare(
        self,
        actions,
        sensors,
        q,
        velocity,
        control,
        exhausted,
        command_targets,
        current_commands=None,
        heading_error_rad=None,
        position_error_m=None,
    ):
        dt = float(self.config.dt)
        self.elapsed += dt
        if self.config.wheel_guard_rad_s is not None:
            wheel_abs = velocity[:, 4:].abs().amax(dim=-1)
            self._guard_mask |= (wheel_abs > self.config.wheel_guard_rad_s).long()

        due, new_target, diagnostics = self.controller.step(
            sensors, q[:, :4], command_targets, exhausted, dt
        )
        if bool(due.any()):
            new_target[self._guard_mask != 0] = 0.0
            self.target_torque = torch.where(due[:, None], new_target, self.target_torque)
            diagnostics["guard_mask"] = self._guard_mask.clone()
            diagnostics["target_torque_nm"] = self.target_torque.detach().clone()
            self.last = diagnostics

    def apply_substep(self, exhausted=None) -> torch.Tensor:
        cmd = self.target_torque.clone()
        cmd[self._guard_mask != 0] = 0.0
        if self.delay_substeps > 0:
            self.cmd_queue[:, :-1] = self.cmd_queue[:, 1:].clone()
            self.cmd_queue[:, -1] = cmd
            delayed_cmd = self.cmd_queue[:, 0]
        else:
            delayed_cmd = cmd
        torque = self.current_loop.step(delayed_cmd).clone()
        if exhausted is not None:
            cap = torch.where(
                exhausted,
                torque.new_tensor(self.robot.hip_continuous_nm),
                torque.new_tensor(self.robot.hip_peak_nm),
            )
            torque[:, :4] = torque[:, :4].clamp(-cap, cap)
        torque[:, 4:] = torque[:, 4:].clamp(
            -self.robot.wheel_peak_nm, self.robot.wheel_peak_nm
        )
        return torque
