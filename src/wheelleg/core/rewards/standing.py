"""Balance rewards. Simulator truth is a learning target only."""
import torch

LOW_SPEED_TRACKING = "low_speed_tracking_v1"


def standing_reward(angles, linear, angular, displacement, leg_error, failed):
    posture = torch.exp(-angles.square().sum(-1) / .1**2)
    velocity = torch.exp(-linear[:, 0].square() / .06**2 - linear[:, 1].square() / .03**2)
    heading_rate = torch.exp(-angular[:, 2].square() / .1**2)
    position = torch.exp(-displacement.square().sum(-1) / .03**2)
    height = torch.exp(-leg_error / .005**2)
    # Scaling reduces Critic gradient dominance during a fresh Actor start.
    return .1 * (2*posture + velocity + heading_rate + position + height - 25*failed)


def low_speed_tracking_reward(angles, linear, angular, displacement, leg_error, failed, forward_command):
    forward_error = linear[:, 0] - forward_command
    tracking_linear = torch.stack((forward_error, linear[:, 1]), dim=1)
    reward = standing_reward(angles, tracking_linear, angular, displacement, leg_error, failed)
    # Keep a learning signal when the velocity error is too large for the
    # standing reward's exponential velocity term to distinguish.
    scaled_error = forward_error.abs() / 0.05
    return reward - 0.20 * (torch.sqrt(1 + scaled_error.square()) - 1)
