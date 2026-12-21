"""Compatibility import for the CUDA-only MuJoCo Warp task.

The former CPU dynamics implementation was removed. No fallback is provided.
"""
from .warp_environment import MujocoWarpWheelLeg

MujocoWheelLeg = MujocoWarpWheelLeg
