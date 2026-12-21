"""策略网络工厂：创建 ActorCritic 并按配置初始化输出层。"""

from copy import deepcopy
import math
import torch

from rsl_rl.modules import ActorCritic


def configure_initial_exploration_std(policy, values, *, resume_values=None, full_resume=False):
    """Set an explicit sampling distribution without changing deterministic actions.

    A matching full resume retains the learned standard deviation. A new recipe
    can explicitly reinitialize it while preserving Actor/Critic weights.
    """
    if values is None:
        return False
    if (not isinstance(values, (list, tuple)) or len(values) != policy.std.numel()
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v <= 0 for v in values)):
        raise ValueError("Initial exploration std requires one finite positive number per action")
    value = policy.std.new_tensor(values)
    if not bool(torch.isfinite(value).all() & (value > 0).all()):
        raise ValueError("Initial exploration std must remain finite and positive in the policy dtype")
    if full_resume and resume_values is not None and list(values) == list(resume_values):
        return False
    with torch.no_grad():
        policy.std.copy_(value)
    return True


def make_policy(num_obs, num_actions, device, policy_config, *, num_critic_obs=None):
    """Construct a policy from caller-owned architecture and exploration settings."""
    if policy_config is None:
        raise ValueError("Provide an explicit policy configuration")
    config = deepcopy(policy_config)
    policy_class = config.pop("policy_class", "feed_forward")
    configured_critic_obs = config.pop("num_critic_obs", num_critic_obs)
    if num_critic_obs is not None and configured_critic_obs != num_critic_obs:
        raise ValueError("Configured Critic dimensions disagree with the environment schema")
    critic_obs = num_obs if configured_critic_obs is None else configured_critic_obs
    output_scale = config.pop("actor_output_scale", None)
    if output_scale is not None and (
        not math.isfinite(output_scale) or not 0 < output_scale <= 1
    ):
        raise ValueError("actor_output_scale must be finite and in (0, 1]")
    if policy_class == "spatial_sequence_v1":
        from .sequence_policy import SpatialSequenceActorCritic
        policy = SpatialSequenceActorCritic(num_obs, critic_obs, num_actions, **config).to(device)
    elif policy_class == "feed_forward":
        policy = ActorCritic(num_obs, critic_obs, num_actions, **config).to(device)
    else:
        raise ValueError("Unknown policy_class: " + str(policy_class))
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
