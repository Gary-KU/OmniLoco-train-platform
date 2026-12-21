"""Balance rewards. Simulator truth is a learning target only."""
import torch

LOW_SPEED_TRACKING = "low_speed_tracking_v1"


def locomotion_stationary_mask(commands, targets):
    """Command-only parking phase, matching EncoderHold's two hold gates."""
    if (not isinstance(commands, torch.Tensor) or not isinstance(targets, torch.Tensor)
            or commands.ndim != 2 or commands.shape[-1] != 4
            or commands.shape != targets.shape
            or not commands.is_floating_point() or not targets.is_floating_point()
            or commands.device != targets.device):
        raise ValueError("Parking phase requires floating command/target tensors of equal shape [n,4] and device")
    stopped = (commands[:, 0].abs() < .02) & (targets[:, 0].abs() < 1e-5)
    straight = (commands[:, 2].abs() < .02) & (targets[:, 2].abs() < 1e-5)
    return stopped & straight


def moving_pitch_torque_conflict_cost(actor_torque, pitch_correction, pitch, pitch_rate, target_vx):
    """Score only opposing common-mode torque during a growing pitch excursion."""
    actor_common = actor_torque.mean(dim=1)
    conflict = (actor_common * pitch_correction < 0.) & (pitch * pitch_rate > 0.)
    blend = ((pitch.abs() - .14) / .08).clamp(0., 1.)
    opposed_torque = torch.minimum(actor_common.abs(), pitch_correction.abs())
    return torch.where(conflict & (target_vx.abs() >= .5), blend * opposed_torque, 0.)


def standing_reward(angles, linear, angular, displacement, leg_error, failed):
    posture = torch.exp(-angles.square().sum(-1) / .1**2)
    velocity = torch.exp(-linear[:, 0].square() / .06**2 - linear[:, 1].square() / .03**2)
    heading_rate = torch.exp(-angular[:, 2].square() / .1**2)
    position = torch.exp(-displacement.square().sum(-1) / .03**2)
    height = torch.exp(-leg_error / .005**2)
    # Scaling reduces Critic gradient dominance during a fresh Actor start.
    return .1 * (2*posture + velocity + heading_rate + position + height - 25*failed)


def low_speed_tracking_reward(angles, linear, angular, displacement, leg_error, failed, forward_command):
    forward_error = linear[:, 0] - forward_command
    tracking_linear = torch.stack((forward_error, linear[:, 1]), dim=1)
    reward = standing_reward(angles, tracking_linear, angular, displacement, leg_error, failed)
    # Keep a learning signal when the velocity error is too large for the
    # standing reward's exponential velocity term to distinguish.
    scaled_error = forward_error.abs() / 0.05
    return reward - 0.20 * (torch.sqrt(1 + scaled_error.square()) - 1)


def fudan_velocity_tracking_reward(vx_error, yaw_error, policy_dt, *, forward_sigma=0.25,
                                   forward_weight=None, forward_huber_weight=None,
                                   motion_forward=None, high_speed_target=None,
                                   high_speed_tracking_bonus=None, high_speed_blend_width=0.):
    """Fudan plane's four tracking terms, scaled and clipped per policy step."""
    sigma = 0.25
    terms = []
    for squared_error, main_sigma in ((vx_error.square(), forward_sigma), (yaw_error.square(), sigma)):
        terms.append(torch.exp(-squared_error / main_sigma))
        terms.append(torch.expm1(-squared_error / (10.0 * sigma)))
    scaled = [(term * policy_dt).clamp(-policy_dt, policy_dt) for term in terms]
    if forward_huber_weight is not None:
        # A 5 cm/s transition links the smooth error penalty to the low-speed
        # tracking tolerance. Its slope remains bounded at large errors.
        margin = 0.05
        deficit = -forward_huber_weight * (torch.hypot(vx_error, torch.full_like(vx_error, margin)) - margin)
        original = scaled[0] + scaled[1]
        forward = torch.where(motion_forward, policy_dt + deficit, original)
        if high_speed_tracking_bonus is not None:
            # Bound the high-speed reward without losing the direction of the
            # error signal. A large negative per-step score can favor resets.
            target_speed = high_speed_target.abs()
            error_scale = (target_speed * .35).clamp_min(.15)
            high_speed_reward = high_speed_tracking_bonus * torch.exp(
                -(torch.hypot(vx_error, torch.full_like(vx_error, margin)) - margin) / error_scale)
            if high_speed_blend_width:
                mix = ((target_speed - .25) / high_speed_blend_width).clamp(0., 1.)
                mix = mix.square() * (3. - 2. * mix)
                forward = torch.lerp(forward, high_speed_reward, mix)
            else:
                forward = torch.where(target_speed >= .5, high_speed_reward, forward)
        return forward + scaled[2] + scaled[3]
    if forward_weight is not None:
        # Apply the weight to the tracking error signal. Leave the reward at
        # exact tracking unchanged so the motion phase gains no constant bonus.
        forward_deficit = (scaled[0] - policy_dt) + scaled[1]
        return sum(scaled) + (forward_weight - 1.) * forward_deficit
    return sum(scaled)


def gaussian_velocity_reward(vx_error, yaw_error, *, w_vx, sigma_vx, w_yaw, sigma_yaw):
    """Bounded per-step tracking score in physical velocity units."""
    return (w_vx * torch.exp(-(vx_error / sigma_vx).square())
            + w_yaw * torch.exp(-(yaw_error / sigma_yaw).square()))


def hip_hinge_cost(torque_nm, threshold_nm, weight):
    """Penalize each hip motor excess above continuous threshold before averaging."""
    return weight * (torque_nm.abs() - threshold_nm).relu().square().mean((1, 2))


def locomotion_reward(
    angles,
    linear,
    angular,
    displacement,
    leg_error,
    failed,
    forward_command,
    yaw_command,
    stationary_mask=None,
    *,
    fudan_tracking_dt=None,
    gaussian_tracking=None,
    turn_profile=None,
    damping_experiment=None,
    applied_hip_nm=None,
    applied_wheel_nm=None,
    fudan_forward_tracking_width_m_s=None,
    fudan_forward_tracking_weight=1.0,
    forward_target=None,
    fudan_forward_huber_weight=None,
    fudan_positive_forward_huber_weight=None,
    fudan_high_speed_tracking_bonus=None,
    fudan_high_speed_blend_width=0.,
    high_speed_pitch_cost_weight=None,
    near_target_pitch_cost_start_rad=None,
    near_target_pitch_reverse_only=False,
):
    if stationary_mask is not None and (
            not isinstance(stationary_mask, torch.Tensor)
            or stationary_mask.dtype != torch.bool
            or stationary_mask.shape != forward_command.shape
            or stationary_mask.device != forward_command.device):
        raise ValueError("stationary_mask must be a boolean tensor matching command shape and device")
    posture = torch.exp(-angles.square().sum(-1) / 0.12**2)
    vx_err = linear[:, 0] - forward_command
    yaw_err = angular[:, 2] - yaw_command
    stationary = ((forward_command.abs() < 0.02) & (yaw_command.abs() < 0.02)
                  if stationary_mask is None else stationary_mask)
    position = torch.where(
        stationary,
        torch.exp(-displacement.square().sum(-1) / 0.04**2),
        torch.ones_like(posture),
    )
    height = torch.exp(-leg_error / 0.005**2)
    if fudan_tracking_dt is not None:
        if gaussian_tracking is not None:
            if fudan_forward_huber_weight is not None:
                raise ValueError("Gaussian tracking requires the Huber weight to be null")
            params = gaussian_tracking.copy()
            calm_bonus = params.pop("calm_cruise_bonus", 0.0)
            calm_sigma_vx = params.pop("calm_sigma_vx", 0.065)
            calm_sigma_pr = params.pop("calm_sigma_pitch_rate", 0.22)
            motion_w = params.pop("motion_w_vx", None)
            if motion_w is not None:
                params["w_vx"] = torch.where(forward_target.abs() >= .02, motion_w, params["w_vx"])
            motion_sigma = params.pop("motion_sigma_vx", None)
            if motion_sigma is not None:
                if forward_target is None:
                    raise ValueError("Motion sigma requires unslewed longitudinal target")
                params["sigma_vx"] = torch.where(forward_target.abs() >= .02,
                                                  motion_sigma, params["sigma_vx"])
            if turn_profile is not None:
                target_yaw, profile = turn_profile
                turning = target_yaw.abs() >= profile['turn_threshold']
                for key in ('sigma_yaw', 'w_yaw'):
                    params[key] = torch.where(turning, profile['turn_' + key], params[key])
            tracking = gaussian_velocity_reward(vx_err, yaw_err, **params)
            if calm_bonus:
                moving_f = (forward_target.abs() >= 0.05) if forward_target is not None else (forward_command.abs() >= 0.05)
                calm = torch.exp(-(vx_err / calm_sigma_vx).square()) * torch.exp(-(angular[:, 1] / calm_sigma_pr).square())
                tracking = tracking + torch.where(moving_f, calm_bonus * calm, torch.zeros_like(tracking))
        else:
            forward_weight = None
            motion_forward = None
            if fudan_forward_tracking_weight != 1.0 or fudan_forward_huber_weight is not None:
                if forward_target is None:
                    raise ValueError("Motion tracking weight requires the unslewed forward target")
                motion_forward = forward_target.abs() >= 0.02
                if fudan_forward_huber_weight is None:
                    forward_weight = torch.where(motion_forward, fudan_forward_tracking_weight, 1.0)
            huber_weight = fudan_forward_huber_weight
            if fudan_positive_forward_huber_weight is not None:
                if huber_weight is None:
                    raise ValueError("Positive-direction tracking weight requires the base Huber weight")
                huber_weight = torch.where(forward_target >= .02,
                    fudan_positive_forward_huber_weight, huber_weight)
            forward_sigma = 0.25
            if fudan_forward_tracking_width_m_s is not None:
                forward_sigma = torch.where(
                    forward_command.abs() >= 0.02, fudan_forward_tracking_width_m_s ** 2, 0.25
                )
            tracking = fudan_velocity_tracking_reward(vx_err, yaw_err, fudan_tracking_dt,
                                                 forward_sigma=forward_sigma,
                                                 forward_weight=forward_weight,
                                                 forward_huber_weight=huber_weight,
                                                 motion_forward=motion_forward,
                                                 high_speed_target=forward_target,
                                                 high_speed_tracking_bonus=fudan_high_speed_tracking_bonus,
                                                 high_speed_blend_width=fudan_high_speed_blend_width)
        reward = 0.1 * (2.0 * posture + position + 1.2 * height - 25.0 * failed) + tracking
        if damping_experiment is not None:
            # Actual joint torques [world, physics substep, wheel]; never square a signed average.
            if applied_wheel_nm is None or applied_wheel_nm.ndim != 3 or applied_wheel_nm.shape[2] != 2:
                raise ValueError("Expected applied left/right wheel substep torques")
            d = damping_experiment
            cost = (d['pitch_rate_weight'] * angular[:, 1].square()
                    + d['wheel_torque_weight'] * applied_wheel_nm.square().mean((1, 2))
                    / d['wheel_reference_nm']**2)
            if 'hip_hinge_weight' in d:
                cost = cost + hip_hinge_cost(applied_hip_nm, d['hip_hinge_nm'], d['hip_hinge_weight'])
            reward = reward - cost
        if high_speed_pitch_cost_weight is not None:
            # Penalize an incipient pitch excursion before the failure angle.
            # The short lookahead also distinguishes tipping from recovery.
            predicted_pitch = angles[:, 0] + .12 * angular[:, 1]
            start = .14
            if near_target_pitch_cost_start_rad is not None:
                # Only tighten the training cost once moving toward the target.
                near = linear[:, 0] * forward_target >= .8 * forward_target.square()
                if near_target_pitch_reverse_only:
                    near = near & (forward_target < 0)
                start = torch.where(near, torch.full_like(predicted_pitch, near_target_pitch_cost_start_rad), .14)
            excess = (predicted_pitch.abs() - start).clamp(0., .22)
            reward -= high_speed_pitch_cost_weight * torch.where(forward_target.abs() >= .5, excess, 0.)
        return reward

    vy_err = linear[:, 1]
    velocity = torch.exp(-vx_err.square() / 0.10**2 - vy_err.square() / 0.04**2)
    heading_rate = torch.exp(-yaw_err.square() / 0.20**2)
    vx_tail = torch.sqrt(1.0 + (vx_err / 0.10).square()) - 1.0
    yaw_tail = torch.sqrt(1.0 + (yaw_err / 0.25).square()) - 1.0
    return (
        0.1
        * (
            2.0 * posture
            + 1.5 * velocity
            + 1.2 * heading_rate
            + position
            + 1.2 * height
            - 25.0 * failed
        )
        - 0.15 * vx_tail
        - 0.10 * yaw_tail
    )


def pitch_recovery_cost(pitch, weight):
    """Bounded extra cost outside the normal balancing band."""
    return weight * (pitch.abs() - .18).clamp(0., .35)
