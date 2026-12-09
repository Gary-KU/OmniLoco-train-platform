"""Pluggable simulator-agnostic controller/execution chain interface and registry.

Both Isaac Gym and MuJoCo drive actuators through the same `ExecutionChain`
contract, allowing users to swap between hardware-matched execution chains
(e.g. `rainforce`), clean general-purpose PD+velocity execution (`direct_pd`),
or custom registered controllers without modifying simulator code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable
import torch

from wheelleg.core.control.leg_control import (
    hip_pd_torques,
    hip_support_torques,
    hip_targets,
)
from wheelleg.core.model.current_loop import CurrentLoop
from wheelleg.core.model.robot_spec import RobotSpec, resolve_robot_spec


class ExecutionChain(ABC):
    """Abstract control & actuator execution layer shared by Isaac Gym and MuJoCo."""

    feedback_q: torch.Tensor
    feedback_v: torch.Tensor
    feedback_sensors: torch.Tensor
    applied_iq: torch.Tensor
    last: dict

    @property
    @abstractmethod
    def guard_mask(self) -> torch.Tensor:
        """Per-environment latched protection bitmask (0 = healthy)."""

    @abstractmethod
    def reset(self, ids, q, velocity=None, sensors=None):
        """Reset internal controller, feedback, and actuator state for selected envs."""

    @abstractmethod
    def feedback_due(self) -> torch.Tensor:
        """Return boolean mask [N] indicating which envs sample feedback on this substep."""

    @abstractmethod
    def capture_feedback(self, q=None, velocity=None, sensors=None):
        """Advance substep feedback clock and latch sensor/joint snapshots when due."""

    @abstractmethod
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
        """Compute control targets once per policy control step."""

    @abstractmethod
    def apply_substep(self, exhausted=None) -> torch.Tensor:
        """Return applied joint torques [N, num_actions] in training joint order."""


@dataclass(frozen=True)
class DirectPDConfig:
    """Configuration for the clean, general-purpose PD + wheel-velocity execution chain."""

    dt: float = 0.002
    feedback_period_s: float = 0.001
    action_interface: str = "position_velocity_v1"
    hip_position_scale_rad: float = 0.2
    wheel_velocity_scale_rad_s: float = 10.0
    wheel_velocity_kd_nm_s_rad: float = 0.01
    wheel_guard_rad_s: float | None = None

    def __post_init__(self):
        if self.dt <= 0 or self.feedback_period_s <= 0:
            raise ValueError("dt and feedback_period_s must be positive")
        if self.action_interface not in ("position_velocity_v1", "torque_residual_v1"):
            raise ValueError(f"Unsupported action_interface: {self.action_interface}")
        if self.wheel_guard_rad_s is not None and self.wheel_guard_rad_s <= 0:
            raise ValueError("wheel_guard_rad_s must be positive or None")


class DirectPDExecution(ExecutionChain):
    """General-purpose wheel-leg execution chain without hardware-specific CAN quirks.

    Supports arbitrary five-bar RobotSpec geometry, joint signs, and torque limits,
    with optional first-order actuator lag (`motor_model`).
    """

    def __init__(
        self,
        count: int,
        physics_dt: float,
        config: dict | DirectPDConfig | None = None,
        device: str = "cpu",
        motor_model: dict | None = None,
        robot: RobotSpec | None = None,
    ):
        self.robot = resolve_robot_spec(robot)
        if isinstance(config, DirectPDConfig):
            self.config = config
        else:
            raw = {
                k: v
                for k, v in (config or {}).items()
                if k in DirectPDConfig.__dataclass_fields__
            }
            self.config = DirectPDConfig(**raw)
        self.physics_dt = float(physics_dt)
        self.device = device
        self.current_loop = CurrentLoop(count, physics_dt, motor_model, device)
        self.applied_iq = self.current_loop.current
        self.target_torque = torch.zeros(count, self.robot.num_actions, device=device)
        self.feedback_q = torch.zeros(count, self.robot.num_actions, device=device)
        self.feedback_v = torch.zeros(count, self.robot.num_actions, device=device)
        self.feedback_sensors = torch.zeros(count, 13, device=device)
        self.feedback_tick = torch.zeros(count, dtype=torch.long, device=device)
        self.feedback_sample_tick = torch.zeros(count, dtype=torch.long, device=device)
        self._guard_mask = torch.zeros(count, dtype=torch.long, device=device)
        self.elapsed = torch.zeros(count, device=device)
        self.last = {}

    @property
    def guard_mask(self) -> torch.Tensor:
        return self._guard_mask

    def reset(self, ids, q, velocity=None, sensors=None):
        self.current_loop.reset(ids)
        self.target_torque[ids] = 0.0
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
        cfg = self.config
        if current_commands is None:
            current_commands = command_targets
        wheel_signs = velocity.new_tensor(self.robot.wheel_forward_signs)
        forward_rates = velocity[:, 4:] * wheel_signs
        inverse = hip_targets(current_commands[:, 3], robot=self.robot)
        wheel_target = torch.zeros_like(forward_rates)

        if cfg.action_interface == "position_velocity_v1":
            clipped = actions.clamp(-1.0, 1.0)
            target_hip = inverse + clipped[:, :4] * cfg.hip_position_scale_rad
            residual_hip = torch.zeros_like(target_hip)
            wheel_target = clipped[:, 4:] * cfg.wheel_velocity_scale_rad_s
            wheel_forward = cfg.wheel_velocity_kd_nm_s_rad * (
                wheel_target - forward_rates
            )
        else:
            target_hip = inverse
            residual_hip = actions[:, :4] * self.robot.hip_peak_nm
            wheel_forward = actions[:, 4:] * wheel_signs * self.robot.wheel_peak_nm

        pd = hip_pd_torques(
            q[:, :4],
            velocity[:, :4],
            target_hip,
            kp=control["leg_kp"],
            kd=control["leg_kd"],
            differential_kd=control.get("leg_differential_kd", 0.0),
        )
        support = hip_support_torques(
            q[:, :4], control["leg_feedforward_force"], robot=self.robot
        )
        hip_torque = pd + support + residual_hip

        pitch, rate = sensors[:, 0], sensors[:, 1]
        pitch_guard = control.get("sensor_pitch_rate_kd", 0.0) * rate + control.get(
            "sensor_pitch_guard_kp", 0.0
        ) * pitch.sign() * (
            pitch.abs() - control.get("sensor_pitch_guard_angle", 0.16)
        ).clamp_min(0.0)
        wheel_forward = wheel_forward + pitch_guard[:, None]

        hip_cap = torch.where(
            exhausted,
            hip_torque.new_tensor(self.robot.hip_continuous_nm),
            hip_torque.new_tensor(self.robot.hip_peak_nm),
        )
        hip_torque = hip_torque.clamp(-hip_cap, hip_cap)
        wheel_torque = (
            wheel_forward.clamp(-self.robot.wheel_peak_nm, self.robot.wheel_peak_nm)
            * wheel_signs
        )

        if cfg.wheel_guard_rad_s is not None:
            over = forward_rates.abs().amax(-1) >= cfg.wheel_guard_rad_s
            self._guard_mask = torch.where(
                over, self._guard_mask | 32, self._guard_mask
            )
        stopped = self._guard_mask != 0
        self.target_torque[:, :4] = hip_torque
        self.target_torque[:, 4:] = wheel_torque
        self.target_torque[stopped] = 0.0

        self.last = dict(
            hip_pd_nm=pd,
            hip_support_nm=support,
            hip_residual_nm=residual_hip,
            hip_target_rad=target_hip,
            wheel_target_forward_rad_s=wheel_target,
            pitch_correction_nm=pitch_guard,
            elapsed_s=self.elapsed.clone(),
            guard_mask=self._guard_mask.clone(),
        )
        self.elapsed += cfg.dt

    def apply_substep(self, exhausted=None) -> torch.Tensor:
        cmd = self.target_torque.clone()
        cmd[self._guard_mask != 0] = 0.0
        torque = self.current_loop.step(cmd).clone()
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


_EXECUTION_REGISTRY: dict[str, Callable] = {}


def register_execution(name: str, factory: Callable) -> None:
    """Register a custom execution chain factory by name."""
    if not name or not isinstance(name, str):
        raise ValueError("Execution chain name must be a non-empty string")
    _EXECUTION_REGISTRY[name] = factory


def list_executions() -> tuple[str, ...]:
    """List all registered execution chain names (including built-ins)."""
    _ensure_builtins_registered()
    return tuple(sorted(_EXECUTION_REGISTRY))


def _ensure_builtins_registered() -> None:
    if "direct_pd" not in _EXECUTION_REGISTRY:
        _EXECUTION_REGISTRY["direct_pd"] = DirectPDExecution
    if "rainforce" not in _EXECUTION_REGISTRY:
        from wheelleg.core.control.execution import RainForceExecution

        _EXECUTION_REGISTRY["rainforce"] = RainForceExecution
    if "mylegwheel_lqr" not in _EXECUTION_REGISTRY:
        from wheelleg.core.control.lqr import MyLegwheelLQRExecution

        _EXECUTION_REGISTRY["mylegwheel_lqr"] = MyLegwheelLQRExecution
    if "mylegwheel_lmpc" not in _EXECUTION_REGISTRY:
        from wheelleg.core.control.lmpc import MyLegwheelLMPCExecution

        _EXECUTION_REGISTRY["mylegwheel_lmpc"] = MyLegwheelLMPCExecution


def make_execution(
    config: dict,
    count: int,
    physics_dt: float,
    device: str = "cpu",
    robot: RobotSpec | None = None,
) -> ExecutionChain | None:
    """Instantiate the configured execution chain from an environment config dict.

    Supports both the new explicit `config["execution"] = {"type": ...}` schema
    and legacy `config["rainforce"]` checkpoints seamlessly.
    """
    _ensure_builtins_registered()
    spec = resolve_robot_spec(robot or config.get("robot"))
    motor_model = config.get("motor_model")
    sync_delay = config.get("simulation_can_sync_delay_s")

    def extras(kind, controller):
        if sync_delay is None:
            return {}
        import math
        delay = float(sync_delay)
        period = float(controller.get("dt", 0.))
        if (kind != "rainforce" or not math.isfinite(delay) or not 0 <= delay < period
                or not math.isclose(delay / physics_dt, round(delay / physics_dt), abs_tol=1e-8)):
            raise ValueError("Synchronized CAN requires RainForce and a nonnegative physics-tick delay below the command period")
        return {"can_groups": ((delay, tuple(range(6))),)}

    if "execution" in config and config["execution"] is not None:
        exec_cfg = dict(config["execution"])
        kind = exec_cfg.pop("type", "direct_pd")
        if kind not in _EXECUTION_REGISTRY:
            raise ValueError(
                f"Unknown execution chain '{kind}'. Available: {list_executions()}"
            )
        factory = _EXECUTION_REGISTRY[kind]
        return factory(
            count,
            physics_dt,
            exec_cfg,
            device=device,
            motor_model=motor_model,
            robot=spec,
            **extras(kind, exec_cfg),
        )

    if "rainforce" in config and config["rainforce"] is not None:
        factory = _EXECUTION_REGISTRY["rainforce"]
        return factory(
            count,
            physics_dt,
            config["rainforce"],
            device=device,
            motor_model=motor_model,
            robot=spec,
            **extras("rainforce", config["rainforce"]),
        )

    return None
