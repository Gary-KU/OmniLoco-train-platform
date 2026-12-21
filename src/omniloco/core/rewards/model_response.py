"""Explicit experimental actuator response and damping settings.

Physical current lag is independent from the target slew limit. Keep these
settings in each new checkpoint and never silently reinterpret an old rollout.
"""

import math

# 95% response in 5 ms; nominal settling hypothesis, not a calibrated motor model.
STARTUP_CURRENT_TAU_S = 0.005 / -math.log(0.05)


def motor_model_for_trial(saved_model, hip_tau_s=None, wheel_tau_s=None):
    model = dict(saved_model or {})
    for name, value in (("hip_tau_s", hip_tau_s), ("wheel_tau_s", wheel_tau_s)):
        if value is not None:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            model[name] = value
        model.setdefault(name, 0.0)
    return model


def apply_trial_damping(
    config, leg_kd=None, leg_differential_kd=None, hip_damping_filter_s=None
):
    """Set named experimental gains without touching any torque/speed/current cap."""
    specs = (
        ("leg_kd", leg_kd, 0.08, "control"),
        ("leg_differential_kd", leg_differential_kd, 0.08, "control"),
        ("hip_damping_filter_s", hip_damping_filter_s, 0.05, "rainforce"),
    )
    for name, value, maximum, _ in specs:
        if value is not None and (not math.isfinite(value) or not 0 <= value <= maximum):
            raise ValueError(f"{name} must be within [0, {maximum}]")
    changes = {}
    for name, value, _, section in specs:
        if value is not None:
            config[section][name] = value
            changes[name] = value
    return changes


def apply_startup_balance_candidate(
    config,
    leg_kd=0.008,
    leg_differential_kd=0.008,
    hold_s=1.0,
    handover_s=0.5,
    startup_height_m=None,
):
    """Replay-tested startup profile. Simulation only; never changes hard caps."""
    from omniloco.core.control.startup_balance import (
        candidate_startup_balance_config,
        validate_startup_balance_config,
    )

    profile = candidate_startup_balance_config(hold_s, handover_s)
    validate_startup_balance_config(profile)
    if startup_height_m is not None and not 0.08 <= startup_height_m <= 0.10:
        raise ValueError("Startup height must match a supported 8-10cm stance")
    apply_trial_damping(config, leg_kd, leg_differential_kd)
    config["control"]["startup_balance"] = profile
    config["rainforce"].update(
        hip_blend_s=0.3,
        wheel_ramp_s=0.1,
        wheel_budget_start_nm=0.018,
        allocation="common_first",
    )
    if startup_height_m is not None:
        config["rainforce"]["hip_target_length_m"] = startup_height_m
    return profile


def apply_startup_assistance_profile(config, mode, startup_height_m):
    """Explicit curriculum stages; direct means no separate wheel-balance controller."""
    if mode not in ("full", "short", "direct"):
        raise ValueError("Unknown startup assistance stage")
    hold, handover = (0.25, 0.25) if mode == "short" else (1.0, 0.5)
    apply_startup_balance_candidate(
        config,
        hold_s=hold,
        handover_s=handover,
        startup_height_m=startup_height_m,
    )
    if mode == "direct":
        config["control"].pop("startup_balance", None)
    config["startup_response_profile"] = mode
