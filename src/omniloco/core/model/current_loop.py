"""Physical current tracking, separate from firmware target slew and CAN timing."""
import math
import torch


class CurrentLoop:
    def __init__(self, count, dt, config=None, device="cpu"):
        self.config = dict(config or {})
        self.dt = float(dt)
        hip = float(self.config.get("hip_tau_s", 0.))
        wheel = float(self.config.get("wheel_tau_s", 0.))
        if dt <= 0 or not all(math.isfinite(t) and t >= 0 for t in (hip, wheel)):
            raise ValueError("Current-loop dt must be positive and time constants finite/nonnegative")
        base = torch.tensor(
            [1. if t == 0 else -math.expm1(-dt / t) for t in [hip] * 4 + [wheel] * 2],
            device=device,
        )
        self.alpha = base.unsqueeze(0).repeat(count, 1).contiguous()
        self.tau_range_s = self.config.get("tau_range_s")
        self.current = torch.zeros(count, 6, device=device)
        self.graph_safe = False
        self._ideal_mask = (self.alpha == 1)

    def enable_graph_safe(self):
        """Opt into fixed-shape updates; initialize before CUDA graph capture."""
        self.graph_safe = True
        self._ideal_mask = (self.alpha == 1).clone()

    def randomize(self, ids, generator):
        if self.tau_range_s is None or len(ids) == 0:
            return
        lo, hi = float(self.tau_range_s[0]), float(self.tau_range_s[1])
        tau = lo + (hi - lo) * torch.rand((len(ids), 1), device=self.alpha.device, generator=generator)
        a = torch.where(tau <= 0., torch.ones_like(tau), -torch.expm1(-self.dt / tau.clamp_min(1e-9)))
        self.alpha[ids] = a.expand(len(ids), 6)
        self._ideal_mask[ids] = self.alpha[ids] == 1

    def reset(self, ids):
        self.current[ids] = 0

    def step(self, target):
        self.current.add_(self.alpha * (target - self.current))
        self.current.copy_(torch.where(self._ideal_mask, target, self.current))
        return self.current
