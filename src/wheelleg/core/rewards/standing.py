"""Shared stationary reward. Simulator truth is a learning target only."""
import torch


def standing_reward(angles, linear, angular, displacement, leg_error, failed):
    posture = torch.exp(-angles.square().sum(-1) / .1**2)
    velocity = torch.exp(-linear[:, 0].square() / .06**2 - linear[:, 1].square() / .03**2)
    heading_rate = torch.exp(-angular[:, 2].square() / .1**2)
    position = torch.exp(-displacement.square().sum(-1) / .03**2)
    height = torch.exp(-leg_error / .005**2)
    # Scaling reduces Critic gradient dominance during a fresh Actor start.
    return .1 * (2*posture + velocity + heading_rate + position + height - 25*failed)
