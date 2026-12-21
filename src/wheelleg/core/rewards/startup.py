"""Optional training-only speed cost for stationary actuator-response experiments."""

import math

import torch


class StationaryWheelSpeedCost:
    """A soft cost, not a wheel-speed stop or a new motor limit."""

    def __init__(self, env, parked_target=None, startup_cost=True, parked_ramp_s=0.):
        if not math.isfinite(parked_ramp_s) or not 0 <= parked_ramp_s <= 7:
            raise ValueError('Parked wheel-speed cost ramp must be within [0, 7] s')
        self.env = env
        self.parked_target = parked_target
        self.startup_cost = startup_cost
        self.parked_ramp_s = parked_ramp_s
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
            elapsed = info['rainforce']['elapsed_s']
            parked = info.get('parked_command', torch.ones_like(speed, dtype=torch.bool))
            scored = elapsed >= 7.0
            if self.parked_ramp_s:
                blend = ((elapsed - 7.0) / self.parked_ramp_s + 1.0).clamp(0., 1.)
                weight = blend.square() * (3. - 2. * blend)
            else:
                weight = scored
            info['parked_wheel_scored'] = parked & scored
            excess = ((speed - target).clamp_min(0.0) / target).square().clamp(max=10.)
            modest_speed_cost = (speed / target).square().clamp(max=10.)
            cost += (weight * parked) * (0.04 * excess + 0.005 * modest_speed_cost)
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
        self.parked_stats = None

    def update(self, observations, rewards, dones, infos):
        speed = infos["standing_wheel_peak_rad_s"]
        peak = speed.max()
        exceed = (speed >= 10.0).sum()
        self.peak = peak if self.peak is None else torch.maximum(self.peak, peak)
        self.exceed = exceed if self.exceed is None else self.exceed + exceed
        parked = infos.get('parked_wheel_scored')
        if parked is not None:
            stats = torch.stack((parked.sum(), speed.square().masked_fill(~parked, 0.).sum(),
                                 ((speed > 2.) & parked).sum()))
            self.parked_stats = stats if self.parked_stats is None else self.parked_stats + stats

    def compute(self, num_steps):
        result = {
            "Train/wheel_peak_rad_s": float(self.peak),
            "Train/original_overspeed_samples": int(self.exceed),
        }
        if self.parked_stats is not None:
            samples, sum_sq, fast = self.parked_stats.tolist()
            result['Parked/scored_samples'] = int(samples)
            if samples:
                result['Parked/wheel_interval_peak_rms_rad_s'] = math.sqrt(sum_sq / samples)
                result['Parked/wheel_over_2_rad_s_fraction'] = fast / samples
        return result

    def console_summary(self):
        return (
            f"wheel_peak={float(self.peak):.2f}rad/s "
            f"overspeed_samples={int(self.exceed)} "
        )
