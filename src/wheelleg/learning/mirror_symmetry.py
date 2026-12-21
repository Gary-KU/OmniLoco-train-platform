"""Strict XZ-plane mirror symmetry for 5-frame spatial obs (125D), latent (3D), and actions (6D).

All transforms are exact involutions (M(M(x)) == x) matching the five-bar linkage
and chassis coordinate convention:
  - Left hips (LF, LH) use negative sign, right hips (RF, RH) use positive sign, so
    mirroring swaps L<->R and negates hip angles, hip rates, and hip actions.
  - Wheel angular rates in observation frame are motor-shaft signed (forward: L=-, R=+),
    so mirroring swaps L<->R and negates; wheel actions are chassis-forward signed
    (forward: both +), so mirroring swaps L<->R without sign flip.
"""
import torch

DEFAULT_MIRROR_CFG = {
    "mirror_hip": 2.0,
    "mirror_wheel": 1.0,
    "mirror_encoder": 1.0,
    "vel_kick_weight": 0.0,
    "vel_kick_max_dmu_020": 0.42,
}


def reflect_action(a: torch.Tensor) -> torch.Tensor:
    """Mirror 6D raw actions: (lf, lh, rf, rh, lw, rw) -> (-rf, -rh, -lf, -lh, +rw, +lw)."""
    return torch.cat((-a[:, 2:4], -a[:, :2], a[:, 5:6], a[:, 4:5]), dim=1)


def reflect_latent(lat: torch.Tensor) -> torch.Tensor:
    """Mirror 3D estimated body velocity [v_x, v_y, v_z] -> [+v_x, -v_y, +v_z]."""
    if lat.shape[1] == 3:
        return torch.stack((lat[:, 0], -lat[:, 1], lat[:, 2]), dim=1)
    out = lat.clone()
    out[:, 1] = -lat[:, 1]
    return out


def reflect_obs(history: torch.Tensor) -> torch.Tensor:
    """Mirror flattened 5-frame (125D) or single-frame (25D) spatial observations."""
    x = history.reshape(-1, 25)
    y = x.clone()
    # [0] gyro_x (roll), [2] gyro_z (yaw), [4] grav_y, [7] yaw_cmd flip sign;
    # [1] gyro_y (pitch), [3] grav_x, [5] grav_z, [6] vx_cmd, [8] leg_cmd keep sign.
    y[:, [0, 2, 4, 7]] = -x[:, [0, 2, 4, 7]]
    # [9..12] hip_q - nominal, [13..16] hip_dq, [17..18] motor wheel_dq (fwd: L=-, R=+)
    y[:, 9:19] = -x[:, [11, 12, 9, 10, 15, 16, 13, 14, 18, 17]]
    # [19..24] previous raw action
    y[:, 19:] = reflect_action(x[:, 19:])
    return y.reshape_as(history)


def mirror_loss(policy, obs: torch.Tensor, mu: torch.Tensor, cfg: dict | None = None) -> torch.Tensor:
    """Two-sided differentiable Actor mirror consistency loss with optional step-kick regularization."""
    c = DEFAULT_MIRROR_CFG if cfg is None else {**DEFAULT_MIRROR_CFG, **cfg}
    x = reflect_obs(obs)
    with torch.no_grad():
        lat_x = policy.encode(x)
    mu_x = policy.actor(policy.actor_input(x, lat_x))
    diff = mu_x - reflect_action(mu)
    sym_cost = (
        float(c["mirror_hip"]) * diff[:, :4].square().mean()
        + float(c["mirror_wheel"]) * diff[:, 4:].square().mean()
    )

    kick_w = float(c.get("vel_kick_weight", 0.0))
    if kick_w <= 0.0:
        return sym_cost
    max_dmu = float(c.get("vel_kick_max_dmu_020", 0.42))
    kick_cost = obs.new_zeros(())
    for five_frame in (True, False):
        obs_p = obs.clone()
        obs_m = obs.clone()
        if five_frame:
            obs_p[:, 6::25] = (obs_p[:, 6::25] + 0.40).clamp(-100.0, 100.0)
            obs_m[:, 6::25] = (obs_m[:, 6::25] - 0.40).clamp(-100.0, 100.0)
        else:
            obs_p[:, 106] = (obs_p[:, 106] + 0.40).clamp(-100.0, 100.0)
            obs_m[:, 106] = (obs_m[:, 106] - 0.40).clamp(-100.0, 100.0)
        with torch.no_grad():
            lat_p = policy.encode(obs_p)
            lat_m = policy.encode(obs_m)
        mu_p = policy.actor(policy.actor_input(obs_p, lat_p))
        mu_m = policy.actor(policy.actor_input(obs_m, lat_m))
        d_plus = mu_p[:, 4:6] - mu[:, 4:6]
        d_minus = mu_m[:, 4:6] - mu[:, 4:6]
        kick_cost = kick_cost + 0.5 * kick_w * (
            (-max_dmu - d_plus).relu().square().mean()
            + (d_minus - max_dmu).relu().square().mean()
            + 0.25 * (d_plus.relu().square().mean() + (-d_minus).relu().square().mean())
        )
    return sym_cost + kick_cost


def encoder_mirror_loss(
    policy,
    obs_history: torch.Tensor,
    latent_batch: torch.Tensor | None = None,
    cfg: dict | None = None,
) -> torch.Tensor:
    """Two-sided differentiable Encoder latent mirror consistency loss."""
    c = DEFAULT_MIRROR_CFG if cfg is None else {**DEFAULT_MIRROR_CFG, **cfg}
    w = float(c.get("mirror_encoder", 1.0))
    if w <= 0.0:
        return obs_history.new_zeros(())
    if latent_batch is None:
        latent_batch = policy.encode(obs_history)
    lat_x = policy.encode(reflect_obs(obs_history))
    return w * (lat_x - reflect_latent(latent_batch)).square().mean()
