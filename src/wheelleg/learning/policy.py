"""策略网络工厂：创建 ActorCritic 并按配置初始化输出层。"""

from copy import deepcopy
import math
import torch

from rsl_rl.modules import ActorCritic


def make_policy(num_obs, num_actions, device, policy_config):
    """Construct a policy from caller-owned architecture and exploration settings."""
    if policy_config is None:
        raise ValueError("Provide an explicit policy configuration")
    config = deepcopy(policy_config)
    output_scale = config.pop("actor_output_scale", None)
    if output_scale is not None and (
        not math.isfinite(output_scale) or not 0 < output_scale <= 1
    ):
        raise ValueError("actor_output_scale must be finite and in (0, 1]")
    policy = ActorCritic(num_obs, num_obs, num_actions, **config).to(device)
    if output_scale is not None:
        # Opt-in only: preserve legacy initialization and loaded checkpoints.
        # A small initial mean avoids a random torque bias at the first reset.
        with torch.no_grad():
            policy.actor[-1].weight.mul_(output_scale)
            policy.actor[-1].bias.zero_()
    return policy


class PolicyInferenceClock:
    """Advance control ticks while holding Actor outputs between inferences."""

    def __init__(self, control_period_s, policy_period_ms=None):
        self.control_period_s = control_period_s
        self.period_s = control_period_s if policy_period_ms is None else policy_period_ms / 1000
        if not math.isfinite(self.period_s) or self.period_s < control_period_s:
            raise ValueError("Policy period must be finite and at least one control tick")
        self.reset()

    def reset(self):
        self.steps = 0
        self.inference_calls = 0
        self.max_latch_delay_s = 0.0
        self.action = None

    def step(self, env, policy):
        dt = self.control_period_s
        tolerance = dt * 1e-8
        tick_s = self.steps * dt
        next_tick_s = (self.steps + 1) * dt
        policy_time_s = self.inference_calls * self.period_s
        if policy_time_s <= tick_s + tolerance:
            self.action = policy.act_inference(env.get_observations()[0])
            self.inference_calls += 1
            policy_time_s = self.inference_calls * self.period_s
        pending_action = None
        if policy_time_s < next_tick_s - tolerance:
            # A between-tick inference reads the last published observation.
            # Its action becomes visible to the actuator on the next tick.
            pending_action = policy.act_inference(env.get_observations()[0])
            self.inference_calls += 1
            self.max_latch_delay_s = max(self.max_latch_delay_s, next_tick_s - policy_time_s)
        result = env.step(self.action)
        if pending_action is not None:
            self.action = pending_action
        self.steps += 1
        return result
