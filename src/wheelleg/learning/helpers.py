"""Shared utilities: config dict conversion, seeding, and runtime helpers."""

from copy import deepcopy
import random


def class_to_dict(obj):
    if isinstance(obj, dict):
        return {key: class_to_dict(value) for key, value in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [class_to_dict(value) for value in obj]
    if not hasattr(obj, "__dict__"):
        return obj
    return {
        key: class_to_dict(getattr(obj, key))
        for key in dir(obj)
        if not key.startswith("_") and not callable(getattr(obj, key))
    }


def update_class_from_dict(obj, values):
    for name, value in values.items():
        if not hasattr(obj, name):
            raise ValueError("Unknown config field: " + name)
        current = getattr(obj, name)
        if hasattr(current, "__dict__") and isinstance(value, dict):
            update_class_from_dict(current, value)
        else:
            setattr(obj, name, deepcopy(value))


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scalar(value):
    """Reduce an optional scalar/vector diagnostic for terminal/log output."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().float().max().item()
    return float(value)


def viewer_is_closed(env):
    viewer = getattr(env, "viewer", None)
    return viewer is not None and env.gym.query_viewer_has_closed(viewer)
