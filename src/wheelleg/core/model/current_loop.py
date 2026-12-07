"""Physical current tracking, separate from firmware target slew and CAN timing."""
import math
import torch


class CurrentLoop:
    def __init__(self, count, dt, config=None, device="cpu"):
        self.config = dict(config or {})
        hip = float(self.config.get("hip_tau_s", 0.))
        wheel = float(self.config.get("wheel_tau_s", 0.))
        if dt <= 0 or not all(math.isfinite(t) and t >= 0 for t in (hip, wheel)):
            raise ValueError("Current-loop dt must be positive and time constants finite/nonnegative")
        self.alpha = torch.tensor([1. if t == 0 else -math.expm1(-dt/t)
                                   for t in [hip]*4+[wheel]*2], device=device)
        self.current = torch.zeros(count, 6, device=device)

    def reset(self, ids):
        self.current[ids] = 0

    def step(self, target):
        self.current.add_(self.alpha * (target-self.current))
        # Exact legacy behavior for ideal channels, including bitwise replay.
        ideal = self.alpha == 1
        self.current[:, ideal] = target[:, ideal]
        return self.current
