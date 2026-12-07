"""CAD 尺寸的唯一入口（米）；底层委托给 RobotSpec，保持向后兼容的模块常量。"""

from wheelleg.core.model.robot_spec import (
    RobotSpec,
    default_robot_spec,
    resolve_robot_spec,
)
from wheelleg.learning.checkpoints import validate_model_fingerprint

DEFAULT_ROBOT = default_robot_spec()
ASSET_ROOT = DEFAULT_ROBOT.asset_root
_METADATA = DEFAULT_ROBOT.load_loop_metadata()
CAD = _METADATA["cad_geometry"]
ACTUATORS = _METADATA["actuator_limits"]
SIDES = CAD["sides"]

UPPER = DEFAULT_ROBOT.upper_m
LOWER = DEFAULT_ROBOT.lower_m
HIP_SPAN = DEFAULT_ROBOT.hip_span_m
HIP_DOWN = DEFAULT_ROBOT.hip_down_m
WHEEL_RADIUS = DEFAULT_ROBOT.wheel_radius_m
WHEEL_WIDTH = DEFAULT_ROBOT.wheel_width_m
WHEEL_TRACK = DEFAULT_ROBOT.wheel_track_m
MIN_LENGTH, MAX_LENGTH = DEFAULT_ROBOT.leg_length_range_m
TOTAL_MASS_KG = DEFAULT_ROBOT.total_mass_kg
DEFAULT_SUPPORT_FORCE = DEFAULT_ROBOT.default_support_force_n


def asset_fingerprint(robot=None):
    """对全部活动资产求哈希；统一换行符，保证不同系统克隆后的标识一致。"""
    return resolve_robot_spec(robot).asset_fingerprint()


def require_model_checkpoint(state, robot=None):
    """要求检查点与目标机器人 URDF、网格和闭环元数据完全匹配。"""
    validate_model_fingerprint(state, asset_fingerprint(robot))


__all__ = [
    "RobotSpec",
    "DEFAULT_ROBOT",
    "ASSET_ROOT",
    "CAD",
    "ACTUATORS",
    "SIDES",
    "UPPER",
    "LOWER",
    "HIP_SPAN",
    "HIP_DOWN",
    "WHEEL_RADIUS",
    "WHEEL_WIDTH",
    "WHEEL_TRACK",
    "MIN_LENGTH",
    "MAX_LENGTH",
    "TOTAL_MASS_KG",
    "DEFAULT_SUPPORT_FORCE",
    "default_robot_spec",
    "resolve_robot_spec",
    "asset_fingerprint",
    "require_model_checkpoint",
]
