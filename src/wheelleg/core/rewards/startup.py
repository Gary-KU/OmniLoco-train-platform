"""Optional training-only speed cost for stationary actuator-response experiments."""

import torch


class StationaryWheelSpeedCost:
    """A soft cost, not a wheel-speed stop or a new motor limit."""

    def __init__(self, env, parked_target=None, startup_cost=True):
        self.env = env
        self.parked_target = parked_target
        self.startup_cost = startup_cost
        self.returns = torch.zeros(env.num_envs, device=env.device)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self):
        self.returns.zero_()
        return self.env.reset()

    def step(self, actions):
        obs, privileged, reward, done, info = self.env.step(actions)
        speed = info["balance"]["speed_peak"][:, 4:].abs().amax(-1)
        cost = torch.zeros_like(speed)
        if self.startup_cost:
            cost += 0.04 * ((speed - 6.0).clamp_min(0.0) / 4.0).square().clamp(max=10.0)
        if self.parked_target is not None:
            target = self.parked_target
            parked = info['rainforce']['elapsed_s'] >= 7.0
            if "parked_command" in info:
                parked = parked & info["parked_command"]
            excess = ((speed - target).clamp_min(0.0) / target).square().clamp(max=10.)
            modest_speed_cost = (speed / target).square().clamp(max=10.)
            cost += parked * (0.04 * excess + 0.005 * modest_speed_cost)
        reward = reward - cost
        self.returns += reward
        if bool(done.any()):
            info["episode"] = dict(
                info.get("episode", {}), reward=self.returns[done].mean()
            )
            self.returns[done] = 0
        info["standing_wheel_peak_rad_s"] = speed
        return obs, privileged, reward, done, info

    def close(self):
        self.env.close()


class StartupWheelMetrics:
    def reset(self):
        self.peak = None
        self.exceed = None

    def update(self, observations, rewards, dones, infos):
        speed = infos["standing_wheel_peak_rad_s"]
        peak = speed.max()
        exceed = (speed >= 10.0).sum()
        self.peak = peak if self.peak is None else torch.maximum(self.peak, peak)
        self.exceed = exceed if self.exceed is None else self.exceed + exceed

    def compute(self, num_steps):
        return {
            "Train/wheel_peak_rad_s": float(self.peak),
            "Train/original_overspeed_samples": int(self.exceed),
        }

    def console_summary(self):
        return (
            f"wheel_peak={float(self.peak):.2f}rad/s "
            f"overspeed_samples={int(self.exceed)} "
        )
