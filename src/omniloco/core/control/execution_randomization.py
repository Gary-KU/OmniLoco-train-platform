"""Persistent per-world execution parameters sampled only at episode reset."""
from __future__ import annotations

import math

import torch


class ExecutionRandomizer:
    """Gain, motor-constant and encoder-zero uncertainty without target delays.

    Gain factors act inside the controller.  Motor strength represents unknown
    physical Kt after current limiting, so a stronger motor produces more Nm at
    the same bounded amperes.  It does not increase the current limit.
    Encoder offsets use measured-q = physical-q + offset in training coordinates.
    All buffers retain their addresses throughout reset and CUDA graph replay.
    """
    allowed = frozenset({'kp_scale_range', 'kd_scale_range', 'motor_torque_scale_range',
                         'hip_zero_offset_range_rad', 'randomize_env0'})
    privileged_feature_names = tuple(
        ['kp_scale_%d' % i for i in range(6)] + ['kd_scale_%d' % i for i in range(6)] +
        ['motor_torque_scale_%d' % i for i in range(6)] + ['hip_zero_offset_%d_rad' % i for i in range(4)])

    def __init__(self, count, device):
        self.kp_scale = torch.ones(count, 6, device=device)
        self.kd_scale = torch.ones(count, 6, device=device)
        self.motor_torque_scale = torch.ones(count, 6, device=device)
        self.hip_zero_offset = torch.zeros(count, 4, device=device)
        self.configure(None, 0)

    def configure(self, config, seed):
        config = dict(config or {})
        if config.keys() - self.allowed:
            raise NotImplementedError('Unsupported execution randomization: %s' % sorted(config.keys() - self.allowed))
        for key, bounds in config.items():
            if key == 'randomize_env0':
                if not isinstance(bounds, bool):
                    raise ValueError('execution randomize_env0 must be boolean')
            elif (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) for v in bounds)
                    or bounds[0] > bounds[1] or ('scale' in key and bounds[0] <= 0)):
                raise ValueError('Invalid execution randomization range: ' + key)
        self.config = config
        self.generator = torch.Generator(device=self.kp_scale.device).manual_seed(seed + 709)
        self.kp_scale.fill_(1.)
        self.kd_scale.fill_(1.)
        self.motor_torque_scale.fill_(1.)
        self.hip_zero_offset.zero_()

    def sample(self, ids):
        ids = torch.as_tensor(ids, device=self.kp_scale.device)
        if ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError('Execution randomization IDs must be integers')
        ids = ids.to(dtype=torch.long).flatten()
        if ids.numel() != ids.unique().numel() or bool(((ids < 0) | (ids >= len(self.kp_scale))).any()):
            raise IndexError('Execution randomization IDs must be unique and in range')
        for key, target, nominal in (
                ('kp_scale_range', self.kp_scale, 1.), ('kd_scale_range', self.kd_scale, 1.),
                ('motor_torque_scale_range', self.motor_torque_scale, 1.),
                ('hip_zero_offset_range_rad', self.hip_zero_offset, 0.)):
            target[ids] = nominal
            selected = ids if self.config.get('randomize_env0', False) else ids[ids != 0]
            if key in self.config and selected.numel():
                low, high = self.config[key]
                target[selected] = low + (high - low) * torch.rand((selected.numel(), target.shape[1]),
                    generator=self.generator, device=target.device, dtype=target.dtype)

    def privileged_features(self):
        return torch.cat((self.kp_scale, self.kd_scale, self.motor_torque_scale, self.hip_zero_offset), -1)
