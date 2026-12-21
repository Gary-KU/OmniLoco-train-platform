"""Policy-action regularization, independent of simulator or actuator state.

The referenced Fudan recipe penalizes first differences of all six clipped
policy actions and second differences of its four leg actions. Our action
ordering is four legs followed by two wheels. These are differences in policy
units per policy tick, not time derivatives or differences in applied torque.

Reference: yly-true/fudan_rl_wheel_leg, commit 8204e853dfd2ed06d85a322e1a998c3d20a3be2c,
plane/wheel_legged_gym/envs/base/legged_robot.py, _reward_action_rate,
_reward_action_smooth and _prepare_reward_function.
"""
import math

import torch


def action_regularization_terms(actions, previous_actions, second_previous_actions, *, smooth_wheels=False):
    """Return first and second differences. Include wheels in the latter on request.

    Supply the policy commands after action clipping and before actuator ramps,
    current/torque limits or other execution dynamics. The units are squared
    dimensionless policy actions; neither cost is divided by the policy period.
    """
    inputs = (actions, previous_actions, second_previous_actions)
    if any(not isinstance(value, torch.Tensor) for value in inputs):
        raise ValueError('Action history must contain floating tensors of shape [n,6]')
    if (actions.ndim != 2 or actions.shape[1] != 6
            or any(value.shape != actions.shape or not value.is_floating_point()
                   or value.device != actions.device or value.dtype != actions.dtype
                   for value in inputs)):
        raise ValueError('Action history requires equal floating shapes [n,6], dtype and device')
    action_rate = (actions - previous_actions).square().sum(-1)
    width = 6 if smooth_wheels else 4
    action_smooth = (actions[:, :width] - 2 * previous_actions[:, :width]
                     + second_previous_actions[:, :width]).square().sum(-1)
    return action_rate, action_smooth


class ActionRegularization:
    """Two policy-tick histories with independent reset for each environment.

    Weights are positive penalty magnitudes in the existing task's per-step
    reward units. Fudan multiplies its configured 0.01 magnitudes by policy dt;
    this task's main reward has a different scale and does not multiply by dt.
    Therefore these explicit weights must be tuned against this task's reward,
    rather than copying 0.01 as if the reward units were identical. Defaults of
    zero preserve the previous recipe exactly.
    """

    def __init__(self, num_envs, device, action_rate_weight=0., action_smooth_weight=0.,
                 dtype=torch.float32, *, smooth_wheels=False, wheel_action_rate_weight=None):
        if type(smooth_wheels) is not bool:
            raise ValueError("smooth_wheels must be boolean")
        self.smooth_wheels = smooth_wheels
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError('Action regularization num_envs must be a positive integer')
        for name, value in (('action_rate_weight', action_rate_weight),
                            ('action_smooth_weight', action_smooth_weight)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(name + ' must be finite and nonnegative')
        wheel_rate = action_rate_weight if wheel_action_rate_weight is None else wheel_action_rate_weight
        if (isinstance(wheel_rate, bool) or not isinstance(wheel_rate, (int, float))
                or not math.isfinite(wheel_rate) or wheel_rate < 0):
            raise ValueError('wheel_action_rate_weight must be finite and nonnegative')
        self.wheel_rate = float(wheel_rate)
        if not dtype.is_floating_point:
            raise ValueError('Action regularization history dtype must be floating point')
        self.action_rate_weight = float(action_rate_weight)
        self.action_smooth_weight = float(action_smooth_weight)
        self.previous_actions = torch.zeros(num_envs, 6, device=device, dtype=dtype)
        self.second_previous_actions = torch.zeros_like(self.previous_actions)
        self.last_action_rate = torch.zeros(num_envs, device=device, dtype=dtype)
        self.last_action_smooth = torch.zeros_like(self.last_action_rate)

    def reset(self, ids):
        """Start selected rows from the zero-action command used at reset.

        The first command is intentionally compared with zero, as in the
        reference implementation. No action from a previous episode survives.
        Resetting one row never changes the history of continuing rows.
        """
        self.previous_actions[ids] = 0.
        self.second_previous_actions[ids] = 0.
        self.last_action_rate[ids] = 0.
        self.last_action_smooth[ids] = 0.

    def reward(self, actions):
        """Score one policy command and then advance its two-step history.

        Call once per policy step, after clipping, before resetting done rows.
        The stored history and diagnostics are detached from policy autograd.
        """
        actions = actions.detach()
        rate, smooth = action_regularization_terms(
            actions, self.previous_actions, self.second_previous_actions, smooth_wheels=self.smooth_wheels)
        self.last_action_rate.copy_(rate)
        self.last_action_smooth.copy_(smooth)
        result = -self.action_rate_weight * rate - self.action_smooth_weight * smooth
        if self.wheel_rate != self.action_rate_weight:
            diff = (actions - self.previous_actions).square()
            result = (
                -self.action_rate_weight * diff[:, :4].sum(1)
                - self.wheel_rate * diff[:, 4:].sum(1)
                - self.action_smooth_weight * smooth
            )
        self.second_previous_actions.copy_(self.previous_actions)
        self.previous_actions.copy_(actions)
        return result
