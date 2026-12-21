"""Editable package install supporting both Isaac Gym (3.8) and MuJoCo (3.10+)."""

from setuptools import find_packages, setup

setup(
    name="wheelleg-rl",
    version="0.4.0",
    python_requires=">=3.8",
    package_dir={"": "src"},
    packages=find_packages(where="src", include=["wheelleg*"]),
    package_data={"wheelleg.deployment": ["drive_locks.c", "drive_locks.h"]},
    description="Five-bar wheel-legged robot RL for Isaac Gym and MuJoCo",
)
