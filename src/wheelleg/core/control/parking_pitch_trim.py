"""Optional encoder feedback for the policy pitch observation, in SI units.

This is an experimental outer loop. It estimates a bounded observation offset;
it does not calibrate the physical IMU or change execution-chain sensor data.
Set velocity_filter_s to zero to use the current velocity estimate directly.
"""

import math

import torch


class ParkingPitchTrim:
    def __init__(self, n, device, dt, *, kp, ki, kd, limit, rate,
                 velocity_filter_s=.25, start_s=1.5, capture_on_drive=True,
                 velocity_source="distance", drive_velocity_ki=0.):
        values = (dt, kp, ki, kd, limit, rate, velocity_filter_s, start_s,
                  drive_velocity_ki)
        if (any(isinstance(v, bool) or not math.isfinite(v) for v in values)
                or min(dt, limit, rate) <= 0
                or min(kp, ki, kd, start_s, velocity_filter_s, drive_velocity_ki) < 0
                or not isinstance(capture_on_drive, bool)
                or velocity_source not in ("distance", "kinematic")
                or (drive_velocity_ki > 0 and velocity_source != "kinematic")):
            raise ValueError("Parking trim requires finite nonnegative gains/filter/start time and positive dt/limits")
        self.dt, self.kp, self.ki, self.kd = dt, kp, ki, kd
        self.limit, self.rate = limit, rate
        self.velocity_filter_s, self.start_s = velocity_filter_s, start_s
        self.capture_on_drive = capture_on_drive
        self.velocity_source = velocity_source
        self.drive_velocity_ki = drive_velocity_ki
        self.correction = torch.zeros(n, device=device)
        self.integral = torch.zeros_like(self.correction)
        self.velocity = torch.zeros_like(self.correction)
        self.last_distance = torch.zeros_like(self.correction)
        self.was_parked = torch.zeros(n, device=device, dtype=torch.bool)
        self.was_ready = torch.zeros_like(self.was_parked)

    def reset(self, ids):
        for value in (self.correction, self.integral, self.velocity, self.last_distance):
            value[ids] = 0.
        self.was_parked[ids] = self.was_ready[ids] = False

    def update(self, distance, position_error, commands, targets, available, elapsed,
               measured_velocity=None):
        finite = torch.isfinite(distance) & torch.isfinite(position_error)
        if self.velocity_source == "kinematic":
            if measured_velocity is None:
                raise ValueError("Kinematic parking trim requires measured velocity")
            finite &= torch.isfinite(measured_velocity)
        ready = available & finite & (elapsed > self.start_s)
        speed = torch.where(ready & self.was_ready,
                            (distance - self.last_distance) / self.dt, 0.)
        if self.velocity_source == "kinematic":
            speed = torch.where(ready, measured_velocity, 0.)
        self.last_distance.copy_(torch.where(finite, distance, 0.))
        if self.velocity_filter_s == 0:
            self.velocity.copy_(speed)
        else:
            self.velocity += self.dt / (self.velocity_filter_s + self.dt) * (speed - self.velocity)
        self.velocity[~ready] = 0.
        parked = (ready & (targets[:, :3].abs().amax(-1) < 1e-5)
                  & (commands[:, :3].abs().amax(-1) < .02))
        if self.capture_on_drive:
            leaving = self.was_parked & ~parked & ready
            # Preserve the complete previous output for a smooth handover.
            # This also captures parking P/D transients; it is not an IMU calibration.
            self.integral[leaving] = self.correction[leaving]
        error = torch.where(finite, position_error, 0.)
        delta = self.ki * error * self.dt
        integrating = parked
        if self.drive_velocity_ki > 0:
            # Straight driving only: the position hold is released for a nonzero
            # forward target. Follow the slew-limited user command, not hold corrections.
            driving = (ready & (targets[:, 0].abs() >= 1e-5)
                       & (targets[:, 2].abs() < 1e-5)
                       & (commands[:, 2].abs() < .02))
            velocity_error = torch.where(ready, self.velocity - commands[:, 0], 0.)
            delta = torch.where(driving, self.drive_velocity_ki * velocity_error * self.dt, delta)
            integrating = parked | driving
        pd = self.kp * error + self.kd * self.velocity
        candidate = self.integral + delta + torch.where(parked, pd, 0.)
        outward = (candidate.abs() > self.limit) & (delta * candidate > 0.)
        self.integral += torch.where(integrating & ~outward, delta, 0.)
        self.integral.clamp_(-self.limit, self.limit)
        self.integral[~ready] = 0.
        target = (self.integral + torch.where(parked, pd, 0.)).clamp(-self.limit, self.limit)
        target = torch.where(ready, target, 0.)
        self.correction += (target - self.correction).clamp(-self.rate*self.dt, self.rate*self.dt)
        self.was_parked.copy_(parked)
        self.was_ready.copy_(ready)
        return self.correction
