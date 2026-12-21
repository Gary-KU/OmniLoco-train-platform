"""轮角里程的停车/直行航向外环；仅修正策略速度参考，电机限幅不变。"""

import math

import torch

from omniloco.core.observations.odometry import (
    PlanarWheelOdometry, StationaryCalibratedGyroHeading,
)


class EncoderHold:
    def __init__(self, n, device, baseline, position_kp, heading_kp,
                 speed_limit, yaw_limit, height_slope, turn_reference_scale=1.,
                 gyro_heading=False, dt=.002):
        if (not all(math.isfinite(v) for v in
                    (baseline, position_kp, heading_kp, speed_limit, yaw_limit,
                     height_slope, turn_reference_scale))
                or position_kp < 0
                or min(heading_kp, speed_limit, yaw_limit, turn_reference_scale) <= 0):
            raise ValueError("Encoder hold requires nonnegative position gain and positive heading gain/limits")
        self.odometry = PlanarWheelOdometry(n, device)
        self.gyro_heading = StationaryCalibratedGyroHeading(n, device, dt) if gyro_heading else None
        self.trim_heading = None
        self.dt = dt
        self.baseline, self.height_slope = baseline, height_slope
        self.position_kp, self.heading_kp = position_kp, heading_kp
        self.speed_limit, self.yaw_limit = speed_limit, yaw_limit
        self.turn_reference_scale = turn_reference_scale
        self.position_reference = torch.zeros(n, device=device)
        self.heading_reference = torch.zeros_like(self.position_reference)
        self.previous_forward_target = torch.zeros_like(self.position_reference)
        self.available = torch.zeros(n, dtype=torch.bool, device=device)

    def reset(self, ids):
        self.odometry.reset(ids)
        if self.gyro_heading is not None:
            self.gyro_heading.reset(ids)
        if self.trim_heading is not None:
            self.trim_heading.reset(ids)
            self.trim_heading_reference[ids] = 0.
        self.position_reference[ids] = self.heading_reference[ids] = 0.
        self.previous_forward_target[ids] = 0.
        self.available[ids] = False

    @property
    def heading(self):
        return self.odometry.yaw if self.gyro_heading is None else self.gyro_heading.heading

    def heading_error_rad(self):
        """Shortest relative heading error, zero before the estimator is ready."""
        error = (self.heading - self.heading_reference if self.trim_heading is None
                 else self.trim_heading.heading - self.trim_heading_reference)
        ready = (self.available if self.trim_heading is None
                 else self.available & self.trim_heading.prearm_calibrated)
        return torch.where(ready, torch.atan2(error.sin(), error.cos()), 0.)

    def position_error_m(self):
        return torch.where(self.available, self.odometry.distance - self.position_reference, 0.)

    def calibrate_trim_heading_at_rest(self, yaw_rate_samples):
        """Keep the independently calibrated trim out of the trained Actor input."""
        self.trim_heading = StationaryCalibratedGyroHeading(len(self.available), self.available.device, self.dt)
        self.trim_heading.calibrate_at_rest(yaw_rate_samples)
        self.trim_heading_reference = torch.zeros_like(self.heading_reference)

    @staticmethod
    def _holding(commands, targets):
        # 用户开始驾驶/转向时即释放对应外环；指令斜坡结束后重新捕获参考点。
        stopped = (commands[:, 0].abs() < .02) & (targets[:, 0].abs() < 1e-5)
        straight = (commands[:, 2].abs() < .02) & (targets[:, 2].abs() < 1e-5)
        return stopped, straight

    def update(self, sensors, wheel_angles, commands, targets, observed):
        ready = self.odometry.update(sensors, wheel_angles, observed)
        if self.gyro_heading is not None:
            self.gyro_heading.update(sensors, self.odometry.yaw, commands, targets, ready, observed)
        if self.trim_heading is not None:
            self.trim_heading.update(sensors, self.odometry.yaw, commands, targets, ready, observed)
        stopped, straight = self._holding(commands, targets)
        position_capture = observed & (~ready | ~stopped)
        heading_capture = observed & (~ready | ~straight)
        # 起步/反向以用户此刻的车头方向为直行参考，不返回停车时的旧航向。
        new_direction = ((targets[:, 0].abs() > 1e-5)
                         & (targets[:, 0] * self.previous_forward_target <= 0.))
        heading_capture |= observed & straight & new_direction
        self.position_reference[position_capture] = self.odometry.distance[position_capture]
        self.heading_reference[heading_capture] = self.heading[heading_capture]
        if self.trim_heading is not None:
            self.trim_heading_reference[heading_capture] = self.trim_heading.heading[heading_capture]
        self.available[observed] = ready[observed]
        self.previous_forward_target[observed] = targets[observed, 0]

    def corrections(self, commands, targets):
        stopped, straight = self._holding(commands, targets)
        position_error = self.odometry.distance - self.position_reference
        heading_error = self.heading - self.heading_reference
        forward = self.height_slope * (commands[:, 3] - self.baseline).clamp_min(0.)
        # A zero position gain explicitly disables this feedback path while
        # retaining odometry, heading hold and height-dependent reference trim.
        forward -= self.position_kp * position_error * stopped
        # 转向参考标定仍走原斜坡和总修正限幅；验收始终对比用户原始目标。
        yaw = ((self.turn_reference_scale - 1.) * commands[:, 2]
               - self.heading_kp * heading_error * straight)
        return (torch.where(self.available, forward.clamp(-self.speed_limit, self.speed_limit), 0.),
                torch.where(self.available, yaw.clamp(-self.yaw_limit, self.yaw_limit), 0.))
