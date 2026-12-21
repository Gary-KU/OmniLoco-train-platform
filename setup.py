"""Editable package install for OmniLoco (MuJoCo Warp CUDA 3.10+ and Isaac Gym 3.8)."""

from setuptools import find_packages, setup

setup(
    name="omniloco",
    version="1.0.0",
    python_requires=">=3.8",
    package_dir={"": "src"},
    packages=find_packages(where="src", include=["omniloco*"]),
    package_data={"omniloco.deployment": ["drive_locks.c", "drive_locks.h"]},
    description="OmniLoco: Sim2Real multi-morphology legged & wheel-legged RL framework with embedded C99 deployment",
)
