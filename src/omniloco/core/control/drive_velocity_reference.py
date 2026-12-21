"""Optional correction of the policy's forward-speed reference.

The caller supplies an already filtered, sensor-derived forward velocity and
the corresponding readiness gate. This class has no filter or integrator and
does not change commands, parking state, pitch compensation, or actuator data.
"""
import math
from numbers import Real

import torch


class DriveVelocityReference:
    def __init__(self, n, device, *, kp, limit=.04, feedforward_scale=1.0):
        if (isinstance(n, bool) or not isinstance(n, int) or n <= 0
                or any(isinstance(v, bool) or not isinstance(v, Real)
                       or not math.isfinite(v) for v in (kp, limit, feedforward_scale))
                or kp < 0 or limit <= 0 or feedforward_scale <= 0):
            raise ValueError("Drive reference requires positive count, limit and feedforward scale, and nonnegative kp")
        self.kp, self.limit = float(kp), float(limit)
        self.feedforward_scale = float(feedforward_scale)
        self.correction = torch.zeros(n, device=device)
        self.active = torch.zeros(n, device=device, dtype=torch.bool)

    def reset(self, ids):
        self.correction[ids] = 0.
        self.active[ids] = False

    def update(self, commands, targets, measured_velocity, ready):
        n = len(self.correction)
        floating = ((commands, (n, 4)), (targets, (n, 4)),
                    (measured_velocity, (n,)))
        if (any(not isinstance(value, torch.Tensor)
                or tuple(value.shape) != shape
                or not value.is_floating_point()
                or value.device != self.correction.device
                for value, shape in floating)
                or not isinstance(ready, torch.Tensor)
                or tuple(ready.shape) != (n,)
                or ready.dtype != torch.bool
                or ready.device != self.correction.device):
            raise ValueError("Drive reference requires floating commands/targets [n,4], velocity [n], and boolean ready [n] on its device")
        finite = (torch.isfinite(commands).all(-1)
                  & torch.isfinite(targets).all(-1)
                  & torch.isfinite(measured_velocity))
        straight = ((targets[:, 1:3].abs().amax(-1) < 1e-5)
                    & (commands[:, 1:3].abs().amax(-1) < .02))
        moving = ((targets[:, 0].abs() >= 1e-5)
                  & (commands[:, 0].abs() >= 1e-5)
                  & (targets[:, 0].sign() == commands[:, 0].sign()))
        self.active.copy_(ready & finite & straight & moving & (self.kp > 0))
        reference = commands[:, 0]
        correction = self.kp * (reference - measured_velocity)
        if self.feedforward_scale != 1.:
            correction = correction + (self.feedforward_scale - 1.) * reference
        self.correction.copy_(torch.where(self.active, correction, 0.).clamp(-self.limit, self.limit))
        return self.correction
