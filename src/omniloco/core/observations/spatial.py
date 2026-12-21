"""Deployment-obtainable 3D proprioception for the Fudan-style sequence policy.

No base translation, linear velocity, contact force or model parameter enters
this Actor contract. Yaw is represented by body gyro z; absolute heading is
unnecessary for yaw-rate control. Roll/pitch determine projected gravity.
"""
import math

import torch


SPATIAL_SCHEMA = "mylegwheel_spatial_sequence_v1"
SPATIAL_FRAME_FIELDS = (
    "gyro_x", "gyro_y", "gyro_z", "gravity_x", "gravity_y", "gravity_z",
    "command_vx", "command_yaw_rate", "command_leg_length",
    "hip_q_lf", "hip_q_lh", "hip_q_rf", "hip_q_rh",
    "hip_dq_lf", "hip_dq_lh", "hip_dq_rf", "hip_dq_rh",
    "wheel_dq_left", "wheel_dq_right",
    "previous_action_lf", "previous_action_lh", "previous_action_rf",
    "previous_action_rh", "previous_action_lwheel", "previous_action_rwheel",
)
SPATIAL_FRAME_SIZE = 25
SPATIAL_HISTORY_FRAMES = 5
SPATIAL_OBSERVATION_SIZE = SPATIAL_FRAME_SIZE * SPATIAL_HISTORY_FRAMES
# Auxiliary feedback shares the planar sampler's 1 kHz clock and physical
# latency. The planar sampler remains the source of pitch, gyro y/z and
# filtered wheel rates; these ten fields add only the missing measurements.
SPATIAL_AUX_FIELDS = ("roll", "roll_rate", "hip_q_lf", "hip_q_lh", "hip_q_rf",
                      "hip_q_rh", "hip_dq_lf", "hip_dq_lh", "hip_dq_rf", "hip_dq_rh")


def projected_gravity(pitch, roll):
    """World-down unit vector in body axes, for the repository IMU convention."""
    return torch.stack((torch.sin(pitch), -torch.sin(roll) * torch.cos(pitch),
                        -torch.cos(roll) * torch.cos(pitch)), dim=-1)


def auxiliary_from_mylegwheel(snapshot):
    """MCU adapter for measured roll, gyro-x and four calibrated motor encoders.

    The producer validates timestamps and joint calibration, as it does for
    ``sensors.from_mylegwheel``. Required fields are explicit; unavailable IMU
    axes or joint encoders must never be replaced with simulator quantities.
    """
    roll = snapshot['body_roll_rad']
    n = len(roll)
    for name, shape in (('body_roll_rad', (n,)), ('gyro_rad_s', (n, 3)),
                        ('hip_position_rad', (n, 4)), ('hip_velocity_rad_s', (n, 4))):
        value = snapshot[name]
        if value.shape != shape or not bool(torch.isfinite(value).all()):
            raise ValueError('Missing, invalid or nonfinite MCU spatial state: ' + name)
    if (snapshot['imu_valid'].shape != (n,) or not bool((snapshot['imu_valid'] == 1).all())
            or snapshot['hip_valid'].shape != (n, 4)
            or not bool((snapshot['hip_valid'] == 1).all())):
        raise ValueError('Invalid MCU spatial feedback validity flags')
    return torch.cat((roll[:, None], snapshot['gyro_rad_s'][:, :1],
                      snapshot['hip_position_rad'], snapshot['hip_velocity_rad_s']), -1)


def build_spatial_frame(planar, auxiliary, commands, previous_actions, nominal_hips,
                        wheel_directions, *, clip_observations=100.):
    """Use only synchronized IMU/encoder measurements and controller references.

    Four directly measured active five-bar motor angles replace Fudan's four
    serial-joint angles; changing our robot's mechanism/action semantics is not
    necessary to adopt their observation/estimator architecture.
    """
    n = planar.shape[0]
    if (planar.shape != (n, 13) or auxiliary.shape != (n, 10)
            or commands.shape != (n, 4) or previous_actions.shape != (n, 6)):
        raise ValueError("Spatial frame requires planar[N,13], auxiliary[N,10], commands[N,4], actions[N,6]")
    if (isinstance(clip_observations, bool) or not math.isfinite(clip_observations)
            or clip_observations <= 0):
        raise ValueError("clip_observations must be finite and positive")
    gyro = torch.stack((auxiliary[:, 1], planar[:, 1], planar[:, 2]), -1) * .25
    gravity = projected_gravity(planar[:, 0], auxiliary[:, 0])
    references = commands[:, [0, 2, 3]] * commands.new_tensor((2., .25, 5.))
    hips = auxiliary[:, 2:6] - nominal_hips
    wheel_velocity = planar[:, 11:13] / wheel_directions
    rates = torch.cat((auxiliary[:, 6:10], wheel_velocity), -1) * .05
    return torch.cat((gyro, gravity, references, hips, rates, previous_actions), -1).clamp(
        -clip_observations, clip_observations)


class SpatialHistory:
    """Five frames including the current sample; reset selected rows only."""

    def __init__(self, n, device):
        self.frames = torch.zeros(n, SPATIAL_HISTORY_FRAMES, SPATIAL_FRAME_SIZE, device=device)

    def advance(self, frame):
        self.frames[:, :-1] = self.frames[:, 1:].clone()
        self.frames[:, -1] = frame
        return self.observations

    def reset(self, ids, frame):
        # Fill with the first valid measured sample, avoiding an artificial
        # history discontinuity at arm/reset. Other vector rows are untouched.
        self.frames[ids] = frame[ids, None]
        return self.observations

    @property
    def observations(self):
        return self.frames.flatten(1)
