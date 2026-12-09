"""Gary-KU/mylegwheel non-RL six-state LQR + five-bar VMC controller package."""

from wheelleg.core.control.lqr.controller import MyLegwheelLQRConfig, MyLegwheelLQRController
from wheelleg.core.control.lqr.dob import WheelDisturbanceObserver
from wheelleg.core.control.lqr.execution import MyLegwheelLQRExecution
from wheelleg.core.control.lqr.gains import (
    lqr_gain_parking,
    lqr_gain_polynomial,
    select_lqr_gains,
)
from wheelleg.core.control.lqr.vmc import vmc_hip_torques, vmc_leg_jacobian

__all__ = [
    "MyLegwheelLQRConfig",
    "MyLegwheelLQRController",
    "MyLegwheelLQRExecution",
    "lqr_gain_parking",
    "lqr_gain_polynomial",
    "select_lqr_gains",
    "vmc_hip_torques",
    "vmc_leg_jacobian",
]
