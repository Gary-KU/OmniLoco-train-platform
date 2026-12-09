"""共用检查点校验；只比较调用方提供的模型标识，不导入机器人代码。"""

import hashlib
import json


def validate_model_fingerprint(state, expected):
    """防止同维度策略被误用于另一个机器人；expected=None 表示调用方不校验。"""
    if expected is not None and state.get("asset_fingerprint") != expected:
        raise ValueError(
            "Checkpoint belongs to a different/unidentified robot model. "
            "Train a policy for the active model; use model preview to inspect it."
        )


def runtime_profile_digest(config, asset_fingerprint):
    """Bind acceptance to the exact runtime units, controller, sensors and plant."""
    motor = dict(config.get("motor_model") or {})
    motor.setdefault("hip_tau_s", 0.0)
    motor.setdefault("wheel_tau_s", 0.0)
    profile = dict(asset_fingerprint=asset_fingerprint,
                   height=config["env"]["initial_leg_length"],
                   control=config["control"], sensors=config["sensors"],
                   rainforce=config.get("rainforce"), execution=config.get("execution"),
                   motor_model=motor, startup_response_profile=config.get("startup_response_profile"))
    if config.get("simulation_ideal_can"):
        profile["simulation_ideal_can"] = True
    if config.get("simulation_can_sync_delay_s") is not None:
        profile["simulation_can_sync_delay_s"] = config["simulation_can_sync_delay_s"]
    if config.get("simulation_policy_period_s") is not None:
        profile["simulation_policy_period_s"] = config["simulation_policy_period_s"]
    for key in ("joint_physics", "friction_randomization"):
        if config.get(key):
            profile[key] = config[key]
    return hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()
