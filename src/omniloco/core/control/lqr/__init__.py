"""Gary-KU/mylegwheel non-RL six-state LQR + five-bar VMC controller package."""

from omniloco.core.control.lqr.controller import MyLegwheelLQRConfig, MyLegwheelLQRController
from omniloco.core.control.lqr.dob import WheelDisturbanceObserver
from omniloco.core.control.lqr.execution import MyLegwheelLQRExecution
from omniloco.core.control.lqr.gains import (
    lqr_gain_parking,
    lqr_gain_polynomial,
    select_lqr_gains,
)
from omniloco.core.control.lqr.vmc import vmc_hip_torques, vmc_leg_jacobian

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
