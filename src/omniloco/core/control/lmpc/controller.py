"""Six-state Linear MPC + VMC controller bridged from Gary-KU/mylegwheel-lmpc."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from omniloco.core.control.lmpc.c_solver import DEFAULT_LMPC_REPO, LmpcCSolver
from omniloco.core.control.lqr.controller import MyLegwheelLQRConfig, MyLegwheelLQRController
from omniloco.core.control.lqr.vmc import vmc_hip_torques
from omniloco.core.model.robot_spec import RobotSpec


@dataclass(frozen=True)
class MyLegwheelLMPCConfig(MyLegwheelLQRConfig):
    """Parameters for the Gary-KU/mylegwheel-lmpc controller."""

    action_interface: str = "classical_lmpc_v1"
    lmpc_repo_dir: str = str(DEFAULT_LMPC_REPO)
    lmpc_wheel_limit_nm: float = 0.100
    lmpc_swing_limit_nm: float = 0.300
    lmpc_add_equilibrium_tp: bool = True
    # Mirror mylegwheel-lmpc: wheel_scale/leg_scale scale the QP limits (default 1.0/1.0)
    wheel_scale: float = 1.0
    leg_scale: float = 1.0


class MyLegwheelLMPCController(MyLegwheelLQRController):
    """Reuses the shared 6-state observer, VMC, sync, yaw PI, and per-wheel DOB,
    replacing the sagittal LQR law with the exact C LMPC solver from mylegwheel-lmpc.
    """

    def __init__(
        self,
        count: int,
        config: MyLegwheelLMPCConfig,
        robot: RobotSpec,
        device: str = "cpu",
    ):
        if count != 1:
            raise ValueError(
                "MyLegwheelLMPCController wraps the non-reentrant C LMPC workspace and requires num_envs=1"
            )
        super().__init__(count, config, robot, device=device)
        self.lmpc_config = config
        self.solver = LmpcCSolver(config.lmpc_repo_dir)
        self.solver.reset()

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        if bool((ids == 0).any()) if ids.dtype != torch.bool else bool(ids[0]):
            self.solver.reset()

    def step(
        self,
        sensors: torch.Tensor,
        q_hips: torch.Tensor,
        command_targets: torch.Tensor,
        exhausted: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.lmpc_config
        self.lqr_accum_s += dt
        obs = self._observe_state(sensors, dt)
        first = obs["first"]

        due = (self.lqr_accum_s + 1e-9 >= cfg.lqr_period_s) | first
        if not bool(due.any()):
            return due, torch.zeros(self.count, self.robot.num_actions, device=self.device), {}

        step_dt = torch.where(first, torch.full_like(self.lqr_accum_s, dt), self.lqr_accum_s)
        self.lqr_accum_s = torch.where(due, torch.zeros_like(self.lqr_accum_s), self.lqr_accum_s)

        pos_ref = self._update_motion_reference(
            obs["pos_x"], obs["x_vec"][:, 3], command_targets[:, 0], step_dt, due, first
        )
        theta_eq, phi_ref, tp_eq = self._static_equilibrium(obs["mean_length"])
        zeros = torch.zeros_like(pos_ref)
        ref_vec = torch.stack((theta_eq, zeros, pos_ref, self.vel_ref, phi_ref, zeros), dim=-1)

        length_m = float(obs["mean_length"][0].clamp(0.04, 0.14).item())
        state_list = [float(v) for v in obs["x_vec"][0].tolist()]
        ref_list = [float(v) for v in ref_vec[0].tolist()]
        period_ms = max(1, min(10, round(float(step_dt[0].item()) * 1000.0)))
        limits = (
            min(float(self.solver.lmpc_limit[0]), cfg.lmpc_wheel_limit_nm * cfg.wheel_scale),
            min(float(self.solver.lmpc_limit[1]), cfg.lmpc_swing_limit_nm * cfg.leg_scale),
        )
        ok, u_w_val, u_tp_val = self.solver.update(
            length_m=length_m,
            state=state_list,
            reference=ref_list,
            limits_nm=limits,
            startup_blend=1.0,
            period_ms=period_ms,
        )
        if not ok:
            u_w_val, u_tp_val = 0.0, 0.0
        self.solver.applied(u_w_val, u_tp_val)

        u_wheel = torch.tensor([u_w_val], dtype=torch.float32, device=self.device)
        u_tp = torch.tensor([u_tp_val], dtype=torch.float32, device=self.device)
        if cfg.lmpc_add_equilibrium_tp:
            u_tp = u_tp + tp_eq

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
        lmpc_diag = {
            k: torch.tensor([v], dtype=torch.float32, device=self.device)
            for k, v in self.solver.diagnostics().items()
        }
        diagnostics = {
            "lqr_state": obs["x_vec"].detach().clone(),
            "lqr_reference": ref_vec.detach().clone(),
            "lqr_u": torch.stack((u_wheel_clamped, u_tp), dim=-1).detach().clone(),
            "axial_force_n": axial_force.detach().clone(),
            "pitch_torque_nm": pitch_torque_sides.detach().clone(),
            "yaw_diff_nm": yaw_diff.detach().clone(),
            **lmpc_diag,
        }
        return due, target_torque, diagnostics
