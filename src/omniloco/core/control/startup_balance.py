"""Optional IMU/leg-encoder based common-wheel startup feedback.

The approximate COM geometry corrects the upright pitch for flexed and
asymmetric legs. This is a bounded simulation candidate, not calibrated plant
identification or a firmware release. The existing actuator allocator and
speed/current/torque guards must be applied AFTER computing this request.
"""

import math

import torch

from omniloco.core.control.rainforce import smoothstep


def candidate_startup_balance_config(hold_s=1.0, handover_s=.5):
    return dict(hold_s=hold_s, handover_s=handover_s, pitch_kp_nm_rad=.3,
                pitch_kd_nm_s_rad=.03, com_offset_m=.0022,
                com_height_per_leg=.77, leg_angle_gain=1.2)


def validate_startup_balance_config(profile):
    expected = candidate_startup_balance_config()
    if set(profile) != set(expected):
        raise ValueError("Require complete startup-balance profile")
    for key, value in profile.items():
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid startup-balance parameter {key}")
    if min(profile['hold_s'], profile['handover_s'], profile['com_height_per_leg']) <= 0:
        raise ValueError("Require positive hold/transition time and geometric height scale")


def startup_wheel_request(profile, elapsed_s, sensors, pre_allocation_nm,
                          command_targets, current_commands):
    """Blend sensor-only feedback into the original two-wheel torque request.

    Before handover the startup controller supplies common torque only. The
    original speed-based differential correction, allocator, slew, caps and
    guard remain downstream. The profile only applies to a parked command.
    Non-finite IMU/encoder values during active takeover yield zero requests;
    the helper is not itself a replacement for firmware sensor-validity guards.
    """
    pitch, rate = sensors[:, 0], sensors[:, 1]
    leg_angle = sensors[:, 3:5].mean(-1)
    leg_length = sensors[:, 5:7].mean(-1)
    valid = torch.isfinite(sensors[:, [0, 1, 3, 4, 5, 6]]).all(-1) & (leg_length >= .05)
    reference = profile['com_offset_m'] / (profile['com_height_per_leg'] * leg_length.clamp_min(.05))
    reference += profile['leg_angle_gain'] * leg_angle
    common = profile['pitch_kp_nm_rad'] * (pitch - reference) + profile['pitch_kd_nm_s_rad'] * rate
    # This cap is no looser than the original per-wheel torque limit. The
    # startup allocator's instantaneous budget may be considerably smaller.
    common = torch.where(valid, common.clamp(-.1, .1), 0.)
    blend = smoothstep((elapsed_s - profile['hold_s']) / profile['handover_s'])
    parked = (command_targets[:, :3].abs().amax(-1) < 1e-5) & (current_commands[:, :3].abs().amax(-1) < .02)
    request = torch.lerp(common[:, None].expand(-1, 2), pre_allocation_nm, blend[:, None])
    # Preserve exact normal-operation behavior after the scheduled handover.
    active = parked & (elapsed_s < profile['hold_s'] + profile['handover_s'])
    request = torch.where((active & ~valid)[:, None], 0., request)
    return torch.where(active[:, None], request, pre_allocation_nm)
