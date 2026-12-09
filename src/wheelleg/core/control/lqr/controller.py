"""Pure six-state LQR + VMC controller ported from Gary-KU/mylegwheel.

Decomposed into clear, single-responsibility stages:
1. `_observe_state`           -> 6-state sagittal vector + wheel odometry
2. `_update_motion_reference` -> velocity slew + fixed parking goal
3. `_static_equilibrium`      -> gravity balance feedforward (balance_equilibrium.h)
4. `_compute_axial_force`     -> virtual leg height PI + support feedforward
5. `_compute_sync_torque`     -> differential left/right virtual leg synchronization
6. `_compute_yaw_torque`      -> yaw-rate PI differential wheel steering
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from wheelleg.core.control.lqr.dob import WheelDisturbanceObserver
from wheelleg.core.control.lqr.gains import select_lqr_gains
from wheelleg.core.control.lqr.vmc import vmc_hip_torques
from wheelleg.core.model.robot_spec import RobotSpec, resolve_robot_spec


def _continuous_deadband(value: torch.Tensor, band: float) -> torch.Tensor:
    if band <= 0.0:
        return value
    return torch.sign(value) * (value.abs() - band).clamp_min(0.0)


@dataclass(frozen=True)
class MyLegwheelLQRConfig:
    """Declarative parameters for the Gary-KU/mylegwheel LQR + VMC controller."""

    action_interface: str = "classical_lqr_v1"
    dt: float = 0.002
    feedback_period_s: float = 0.001
    lqr_period_s: float = 0.005
    gain_mode: str = "auto"  # "base" | "parking" | "auto"
    wheel_scale: float = 1.0
    leg_scale: float = 1.5
    pitch_trim_deg: float = 0.0
    com_offset_m: float = 0.0
    body_mass_per_side_kg: float | None = None
    leg_mass_per_side_kg: float = 0.020983
    body_com_height_m: float = 0.04
    gravity_m_s2: float = 9.80665
    # Motion reference & parking
    max_forward_m_s: float = 0.40
    accel_m_s2: float = 0.60
    brake_accel_m_s2: float = 1.20
    brake_capture_speed_m_s: float = 0.06
    brake_coast_timeout_s: float = 0.25
    tracking_window_m: float = 0.05
    parking_window_m: float = 0.30
    # Virtual leg height PI + support feedforward
    support_force_n: float | None = None
    support_rate_n_s: float = 24.0
    support_only: bool = True
    max_force_n: float = 15.0
    height_position_kp: float = 5.0
    height_speed_kp: float = 30.0
    height_speed_ki: float = 80.0
    height_integral_limit_n: float = 4.5
    height_max_speed_m_s: float = 0.08
    height_filter_tau_s: float = 0.02
    height_error_deadband_m: float = 0.001
    height_speed_deadband_m_s: float = 0.003
    # Differential left/right leg synchronization
    sync_ratio: float = 0.65
    sync_position_kp: float = 12.0
    sync_speed_kp: float = 0.06
    sync_max_speed_rad_s: float = 20.0
    sync_filter_tau_s: float = 0.004
    sync_limit_nm: float = 0.30
    # Yaw-rate PI differential wheel control
    yaw_kp_nm_per_rad_s: float = 0.015
    yaw_ki_nm_per_rad: float = 0.020
    yaw_torque_limit_nm: float = 0.030
    yaw_integral_limit_nm: float = 0.015
    yaw_torque_rate_nm_s: float = 0.15
    yaw_filter_tau_s: float = 0.03
    yaw_deadband_rad_s: float = 0.02
    # Actuator current-loop lag & CAN command transport delay
    # 0 -> 1 A in ~6 ms (95% settling): tau = 0.006 / ln(20) ~= 0.002003 s
    hip_current_tau_s: float = 0.002003
    wheel_current_tau_s: float = 0.002003
    command_delay_s: float = 0.002
    # Smooth wheel stiction feedforward & parking translation scaling
    wheel_stiction_comp_nm: float = 0.0
    wheel_stiction_blend_nm: float = 0.0025
    parking_kx_scale: float = 1.0
    parking_kdx_scale: float = 1.0
    # Wheel momentum Disturbance Observer (DOB) for adaptive stiction/load rejection
    dob_enable: bool = False
    dob_bandwidth_rad_s: float = 20.0
    dob_effective_inertia_kg_m2: float = 0.0008
    dob_limit_nm: float = 0.015
    dob_gain: float = 0.85
    # Critically-damped differential axial-force Roll PD loop
    roll_enable: bool = False
    roll_kp_n_per_rad: float = 18.0
    roll_kd_n_s_per_rad: float = 2.8
    roll_deadband_rad: float = 0.008
    roll_rate_filter_tau_s: float = 0.015
    roll_force_limit_n: float = 4.5
    # Safety guard
    wheel_guard_rad_s: float | None = None

    def __post_init__(self):
        if self.dt <= 0 or self.feedback_period_s <= 0 or self.lqr_period_s <= 0:
            raise ValueError("dt, feedback_period_s, and lqr_period_s must be positive")
        if self.gain_mode not in ("base", "parking", "auto"):
            raise ValueError(f"Unknown gain_mode '{self.gain_mode}'; use 'base', 'parking', or 'auto'")
        if self.wheel_scale < 0 or self.leg_scale < 0:
            raise ValueError("wheel_scale and leg_scale must be nonnegative")
        if self.hip_current_tau_s < 0 or self.wheel_current_tau_s < 0 or self.command_delay_s < 0:
            raise ValueError("Current-loop tau and command_delay_s must be nonnegative")
        if self.wheel_stiction_comp_nm < 0 or self.wheel_stiction_blend_nm <= 0:
            raise ValueError("wheel_stiction_comp_nm >= 0 and wheel_stiction_blend_nm > 0 required")
        if self.parking_kx_scale <= 0 or self.parking_kdx_scale <= 0:
            raise ValueError("parking_kx_scale and parking_kdx_scale must be positive")


class MyLegwheelLQRController:
    """Stateful, vectorized classical LQR + VMC controller (simulator-agnostic)."""

    def __init__(
        self,
        count: int,
        config: MyLegwheelLQRConfig,
        robot: RobotSpec,
        device: str = "cpu",
    ):
        self.count = int(count)
        self.config = config
        self.robot = resolve_robot_spec(robot)
        self.device = device

        self.travel = torch.zeros(count, 2, device=device)
        self.prev_wheel_vel = torch.zeros(count, 2, device=device)
        self.pos_origin = torch.zeros(count, device=device)
        self.vel_ref = torch.zeros(count, device=device)
        self.driving = torch.zeros(count, dtype=torch.bool, device=device)
        self.braking_to_park = torch.zeros(count, dtype=torch.bool, device=device)
        self.brake_coast_s = torch.zeros(count, device=device)
        self.is_braking = torch.zeros(count, dtype=torch.bool, device=device)
        self.support_ff = torch.zeros(count, device=device)
        self.height_vel_filt = torch.zeros(count, 2, device=device)
        self.height_integral = torch.zeros(count, 2, device=device)
        self.sync_err_filt = torch.zeros(count, device=device)
        self.yaw_rate_filt = torch.zeros(count, device=device)
        self.yaw_integral = torch.zeros(count, device=device)
        self.yaw_torque_applied = torch.zeros(count, device=device)
        self.roll_rate_filt = torch.zeros(count, device=device)
        self.roll_rad = torch.zeros(count, device=device)
        self.roll_rate_rad_s = torch.zeros(count, device=device)
        self.lqr_accum_s = torch.zeros(count, device=device)
        self.initialized = torch.zeros(count, dtype=torch.bool, device=device)
        self.dob = WheelDisturbanceObserver(
            count=count,
            bandwidth_rad_s=config.dob_bandwidth_rad_s,
            effective_inertia_kg_m2=config.dob_effective_inertia_kg_m2,
            limit_nm=config.dob_limit_nm,
            channels=2,
            device=device,
        )

    def reset(self, ids: torch.Tensor) -> None:
        self.travel[ids] = 0.0
        self.prev_wheel_vel[ids] = 0.0
        self.pos_origin[ids] = 0.0
        self.vel_ref[ids] = 0.0
        self.driving[ids] = False
        self.braking_to_park[ids] = False
        self.brake_coast_s[ids] = 0.0
        self.is_braking[ids] = False
        default_ff = (
            self.robot.default_support_force_n
            if self.config.support_force_n is None
            else float(self.config.support_force_n)
        )
        self.support_ff[ids] = default_ff
        self.height_vel_filt[ids] = 0.0
        self.height_integral[ids] = 0.0
        self.sync_err_filt[ids] = 0.0
        self.yaw_rate_filt[ids] = 0.0
        self.yaw_integral[ids] = 0.0
        self.yaw_torque_applied[ids] = 0.0
        self.roll_rate_filt[ids] = 0.0
        self.roll_rad[ids] = 0.0
        self.roll_rate_rad_s[ids] = 0.0
        self.lqr_accum_s[ids] = self.config.lqr_period_s
        self.initialized[ids] = False
        self.dob.reset(ids)

    def _observe_state(self, sensors: torch.Tensor, dt: float) -> dict[str, torch.Tensor]:
        body_pitch = sensors[:, 0]
        body_pitch_rate = sensors[:, 1]
        yaw_rate = sensors[:, 2]
        myleg_angle_offset = -sensors[:, 3:5]  # pi/2 - sensor_angle - pi/2
        leg_length = sensors[:, 5:7]
        myleg_angle_rate = -sensors[:, 7:9]
        leg_length_rate = sensors[:, 9:11]
        wheel_lin_vel = sensors[:, 11:13] * self.robot.wheel_radius_m

        first = ~self.initialized
        self.travel = torch.where(
            first[:, None],
            torch.zeros_like(self.travel),
            self.travel + 0.5 * dt * (self.prev_wheel_vel + wheel_lin_vel),
        )
        self.prev_wheel_vel = wheel_lin_vel.clone()
        self.initialized[:] = True

        theta = (myleg_angle_offset + body_pitch[:, None]).mean(dim=-1)
        dtheta = (myleg_angle_rate + body_pitch_rate[:, None]).mean(dim=-1)
        pos_x = self.travel.mean(dim=-1)
        vel_x = wheel_lin_vel.mean(dim=-1)
        x_vec = torch.stack((theta, dtheta, pos_x, vel_x, -body_pitch, -body_pitch_rate), dim=-1)
        return {
            "first": first,
            "x_vec": x_vec,
            "pos_x": pos_x,
            "mean_length": leg_length.mean(dim=-1),
            "leg_length": leg_length,
            "leg_length_rate": leg_length_rate,
            "myleg_angle_offset": myleg_angle_offset,
            "myleg_angle_rate": myleg_angle_rate,
            "yaw_rate": yaw_rate,
            "wheel_omega": sensors[:, 11:13],
            "mean_wheel_omega": sensors[:, 11:13].mean(dim=-1),
        }

    def _update_motion_reference(
        self,
        pos_x: torch.Tensor,
        vel_x: torch.Tensor,
        vx_req: torch.Tensor,
        step_dt: torch.Tensor,
        due: torch.Tensor,
        first: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        vx_clamped = vx_req.clamp(-cfg.max_forward_m_s, cfg.max_forward_m_s)
        braking = (vx_clamped.abs() < self.vel_ref.abs()) | (vx_clamped * self.vel_ref < 0.0)
        accel = torch.where(
            braking,
            torch.full_like(step_dt, cfg.brake_accel_m_s2),
            torch.full_like(step_dt, cfg.accel_m_s2),
        )
        new_vel_ref = self.vel_ref + (vx_clamped - self.vel_ref).clamp(-accel * step_dt, accel * step_dt)
        is_driving = new_vel_ref.abs() > 1e-4

        entering_brake = ~is_driving & self.driving
        next_coast_s = torch.where(
            is_driving | first,
            torch.zeros_like(self.brake_coast_s),
            torch.where(self.braking_to_park | entering_brake, self.brake_coast_s + step_dt, self.brake_coast_s),
        )
        braking_to_park = torch.where(
            is_driving | first,
            torch.zeros_like(self.braking_to_park),
            (self.braking_to_park | entering_brake)
            & (vel_x.abs() > cfg.brake_capture_speed_m_s)
            & (next_coast_s < cfg.brake_coast_timeout_s),
        )
        settled_now = (self.braking_to_park | entering_brake) & ~braking_to_park & ~is_driving

        capture = (is_driving & ~self.driving) | braking_to_park | settled_now | first
        new_origin = torch.where(capture, pos_x, self.pos_origin)
        new_origin = torch.where(
            is_driving,
            (new_origin + new_vel_ref * step_dt).clamp(
                pos_x - cfg.tracking_window_m, pos_x + cfg.tracking_window_m
            ),
            new_origin,
        )
        window = torch.where(
            is_driving,
            torch.full_like(pos_x, cfg.tracking_window_m),
            torch.full_like(pos_x, cfg.parking_window_m),
        )
        pos_ref = pos_x + (new_origin - pos_x).clamp(-window, window)

        self.vel_ref = torch.where(due, new_vel_ref, self.vel_ref)
        self.pos_origin = torch.where(due, new_origin, self.pos_origin)
        self.driving = torch.where(due, is_driving, self.driving)
        self.braking_to_park = torch.where(due, braking_to_park, self.braking_to_park)
        self.brake_coast_s = torch.where(due, next_coast_s, self.brake_coast_s)
        # Active braking: slewing speed down or coasting to park while still moving fast
        active_brake = (braking & (vel_x.abs() > cfg.brake_capture_speed_m_s)) | braking_to_park
        self.is_braking = torch.where(due, active_brake, self.is_braking)
        return pos_ref

    def _static_equilibrium(
        self, mean_length: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        body_mass_side = (
            0.5 * (self.robot.total_mass_kg - 0.13)
            if cfg.body_mass_per_side_kg is None
            else float(cfg.body_mass_per_side_kg)
        )
        phi_ref = torch.full_like(mean_length, -math.radians(cfg.pitch_trim_deg))
        gravity_arm = cfg.body_com_height_m * phi_ref - cfg.com_offset_m
        moment_arm = (body_mass_side + 0.5 * cfg.leg_mass_per_side_kg) * mean_length.clamp(0.04, 0.15)
        theta_eq = body_mass_side * gravity_arm / moment_arm
        tp_eq = -body_mass_side * cfg.gravity_m_s2 * gravity_arm
        return theta_eq, phi_ref, tp_eq

    def set_roll_feedback(self, roll_rad: torch.Tensor, roll_rate_rad_s: torch.Tensor) -> None:
        self.roll_rad = roll_rad.to(self.device)
        self.roll_rate_rad_s = roll_rate_rad_s.to(self.device)

    def _compute_roll_force(
        self,
        step_dt: torch.Tensor,
        due: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        if not cfg.roll_enable or cfg.roll_force_limit_n <= 0.0:
            return torch.zeros_like(self.roll_rad)
        alpha = step_dt / (cfg.roll_rate_filter_tau_s + step_dt)
        new_filt = self.roll_rate_filt + alpha * (self.roll_rate_rad_s - self.roll_rate_filt)
        self.roll_rate_filt = torch.where(due, new_filt, self.roll_rate_filt)
        roll_err = _continuous_deadband(self.roll_rad, cfg.roll_deadband_rad)
        return (cfg.roll_kp_n_per_rad * roll_err + cfg.roll_kd_n_s_per_rad * self.roll_rate_filt).clamp(
            -cfg.roll_force_limit_n, cfg.roll_force_limit_n
        )

    def _compute_axial_force(
        self,
        leg_length: torch.Tensor,
        leg_length_rate: torch.Tensor,
        height_req: torch.Tensor,
        step_dt: torch.Tensor,
        due: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        target_ff = (
            self.robot.default_support_force_n
            if cfg.support_force_n is None
            else float(cfg.support_force_n)
        )
        new_ff = self.support_ff + (target_ff - self.support_ff).clamp(
            -cfg.support_rate_n_s * step_dt, cfg.support_rate_n_s * step_dt
        )
        self.support_ff = torch.where(due, new_ff, self.support_ff)

        height_err = _continuous_deadband(height_req[:, None] - leg_length, cfg.height_error_deadband_m)
        desired_speed = (cfg.height_position_kp * height_err).clamp(
            -cfg.height_max_speed_m_s, cfg.height_max_speed_m_s
        )
        alpha = step_dt[:, None] / (cfg.height_filter_tau_s + step_dt[:, None])
        new_filt = self.height_vel_filt + alpha * (desired_speed - self.height_vel_filt)
        speed_err = new_filt - _continuous_deadband(leg_length_rate, cfg.height_speed_deadband_m_s)
        new_int = (
            self.height_integral + cfg.height_speed_ki * speed_err * step_dt[:, None]
        ).clamp(-cfg.height_integral_limit_n, cfg.height_integral_limit_n)

        self.height_vel_filt = torch.where(due[:, None], new_filt, self.height_vel_filt)
        self.height_integral = torch.where(due[:, None], new_int, self.height_integral)
        floor = 0.0 if cfg.support_only else -cfg.max_force_n
        base_force = self.support_ff[:, None] + cfg.height_speed_kp * speed_err + self.height_integral
        roll_diff = self._compute_roll_force(step_dt, due)
        roll_vec = torch.stack((-roll_diff, roll_diff), dim=-1)
        return (base_force + roll_vec).clamp(floor, cfg.max_force_n)

    def _compute_sync_torque(
        self,
        myleg_angle_offset: torch.Tensor,
        myleg_angle_rate: torch.Tensor,
        leg_length: torch.Tensor,
        step_dt: torch.Tensor,
        due: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        sync_diff = myleg_angle_offset[:, 0] - myleg_angle_offset[:, 1]
        sync_speed = myleg_angle_rate[:, 0] - myleg_angle_rate[:, 1]
        alpha = step_dt / (cfg.sync_filter_tau_s + step_dt)
        new_filt = self.sync_err_filt + alpha * (-sync_diff - self.sync_err_filt)
        self.sync_err_filt = torch.where(due, new_filt, self.sync_err_filt)
        target_speed = (cfg.sync_position_kp * self.sync_err_filt).clamp(
            -cfg.sync_max_speed_rad_s, cfg.sync_max_speed_rad_s
        )
        corr = cfg.sync_speed_kp * (target_speed - sync_speed)
        sync_left = cfg.sync_ratio * (corr * (leg_length[:, 0] / 0.07)).clamp(-cfg.sync_limit_nm, cfg.sync_limit_nm)
        sync_right = cfg.sync_ratio * (-corr * (leg_length[:, 1] / 0.07)).clamp(-cfg.sync_limit_nm, cfg.sync_limit_nm)
        return torch.stack((sync_left, sync_right), dim=-1)

    def _compute_yaw_torque(
        self,
        yaw_rate: torch.Tensor,
        yaw_req: torch.Tensor,
        step_dt: torch.Tensor,
        due: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        alpha = step_dt / (cfg.yaw_filter_tau_s + step_dt)
        new_filt = self.yaw_rate_filt + alpha * (yaw_rate - self.yaw_rate_filt)
        self.yaw_rate_filt = torch.where(due, new_filt, self.yaw_rate_filt)

        yaw_err = _continuous_deadband(yaw_req - self.yaw_rate_filt, cfg.yaw_deadband_rad_s)
        new_int = (self.yaw_integral + cfg.yaw_ki_nm_per_rad * yaw_err * step_dt).clamp(
            -cfg.yaw_integral_limit_nm, cfg.yaw_integral_limit_nm
        )
        new_int = torch.where(self.yaw_integral * yaw_err < 0.0, torch.zeros_like(new_int), new_int)
        self.yaw_integral = torch.where(due, new_int, self.yaw_integral)

        req_nm = (cfg.yaw_kp_nm_per_rad_s * yaw_err + self.yaw_integral).clamp(
            -cfg.yaw_torque_limit_nm, cfg.yaw_torque_limit_nm
        )
        new_applied = (
            self.yaw_torque_applied
            + (req_nm - self.yaw_torque_applied).clamp(
                -cfg.yaw_torque_rate_nm_s * step_dt, cfg.yaw_torque_rate_nm_s * step_dt
            )
        ).clamp(-cfg.yaw_torque_limit_nm, cfg.yaw_torque_limit_nm)
        self.yaw_torque_applied = torch.where(due, new_applied, self.yaw_torque_applied)
        return self.yaw_torque_applied

    def step(
        self,
        sensors: torch.Tensor,
        q_hips: torch.Tensor,
        command_targets: torch.Tensor,
        exhausted: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Run one outer tick; returns `(due_mask, target_torque_nm, diagnostics)`."""
        cfg = self.config
        self.lqr_accum_s += dt
        obs = self._observe_state(sensors, dt)
        first = obs["first"]

        due = (self.lqr_accum_s + 1e-9 >= cfg.lqr_period_s) | first
        if not bool(due.any()):
            return due, torch.zeros(self.count, self.robot.num_actions, device=self.device), {}

        step_dt = torch.where(first, torch.full_like(self.lqr_accum_s, dt), self.lqr_accum_s)
        self.lqr_accum_s = torch.where(due, torch.zeros_like(self.lqr_accum_s), self.lqr_accum_s)

        # Reference & LQR
        pos_ref = self._update_motion_reference(
            obs["pos_x"], obs["x_vec"][:, 3], command_targets[:, 0], step_dt, due, first
        )
        theta_eq, phi_ref, tp_eq = self._static_equilibrium(obs["mean_length"])
        zeros = torch.zeros_like(pos_ref)
        ref_vec = torch.stack((theta_eq, zeros, pos_ref, self.vel_ref, phi_ref, zeros), dim=-1)

        in_motion = self.driving | self.braking_to_park
        k_mat = select_lqr_gains(obs["mean_length"], in_motion, mode=cfg.gain_mode)
        if cfg.parking_kx_scale != 1.0 or cfg.parking_kdx_scale != 1.0:
            parked = ~in_motion
            k_mat = k_mat.clone()
            k_mat[parked, :, 2] *= cfg.parking_kx_scale
            k_mat[parked, :, 3] *= cfg.parking_kdx_scale
        u = -torch.bmm(k_mat, (obs["x_vec"] - ref_vec).unsqueeze(-1)).squeeze(-1)
        u_wheel = cfg.wheel_scale * u[:, 0]
        if cfg.wheel_stiction_comp_nm > 0.0:
            u_wheel = u_wheel + cfg.wheel_stiction_comp_nm * torch.tanh(
                u_wheel / cfg.wheel_stiction_blend_nm
            )
        u_tp = cfg.leg_scale * u[:, 1] + tp_eq

        # Virtual leg axial force, sync, and VMC J^T
        height_req = command_targets[:, 3].clamp(
            self.robot.leg_length_range_m[0], self.robot.leg_length_range_m[1]
        )
        axial_force = self._compute_axial_force(
            obs["leg_length"], obs["leg_length_rate"], height_req, step_dt, due
        )
        sync_tp = self._compute_sync_torque(
            obs["myleg_angle_offset"], obs["myleg_angle_rate"], obs["leg_length"], step_dt, due
        )
        pitch_torque_sides = u_tp[:, None] + sync_tp
        hip_torque = vmc_hip_torques(q_hips, axial_force, pitch_torque_sides, robot=self.robot)
        hip_cap = torch.where(
            exhausted,
            hip_torque.new_tensor(self.robot.hip_continuous_nm),
            hip_torque.new_tensor(self.robot.hip_peak_nm),
        )
        hip_torque = hip_torque.clamp(-hip_cap, hip_cap)

        # Balance-first wheel + yaw allocation, followed by per-wheel independent DOB
        yaw_req_nm = self._compute_yaw_torque(obs["yaw_rate"], command_targets[:, 2], step_dt, due)
        u_wheel_clamped = u_wheel.clamp(-self.robot.wheel_peak_nm, self.robot.wheel_peak_nm)
        headroom = (self.robot.wheel_peak_nm - u_wheel_clamped.abs()).clamp_min(0.0)
        yaw_diff = yaw_req_nm.clamp(-headroom, headroom)
        wheel_fwd = torch.stack((u_wheel_clamped - yaw_diff, u_wheel_clamped + yaw_diff), dim=-1)
        if cfg.dob_enable:
            d_hat = self.dob.update(obs["wheel_omega"], step_dt, due, active=~self.is_braking)
            wheel_fwd = (wheel_fwd + cfg.dob_gain * d_hat).clamp(
                -self.robot.wheel_peak_nm, self.robot.wheel_peak_nm
            )
            self.dob.record_applied(wheel_fwd, due)
        wheel_torque = (wheel_fwd * wheel_fwd.new_tensor(self.robot.wheel_forward_signs)).clamp(
            -self.robot.wheel_peak_nm, self.robot.wheel_peak_nm
        )

        target_torque = torch.cat((hip_torque, wheel_torque), dim=-1)
        diagnostics = {
            "lqr_state": obs["x_vec"].detach().clone(),
            "lqr_reference": ref_vec.detach().clone(),
            "lqr_u": torch.stack((u_wheel_clamped, u_tp), dim=-1).detach().clone(),
            "axial_force_n": axial_force.detach().clone(),
            "pitch_torque_nm": pitch_torque_sides.detach().clone(),
            "yaw_diff_nm": yaw_diff.detach().clone(),
        }
        return due, target_torque, diagnostics
