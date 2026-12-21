"""Reassign whole slots, retaining the multinomial class distribution + V3 high-leg cruise & braking coverage."""
import torch


def draw(env, ids, sampled, first, previous_vx=None):
    n = len(ids)
    u = env._uniform(n, 0.0, 1.0)
    p = env.config["commands"]["zero_command_fraction"]
    spin = p + env.mix.CFG["spin_fraction"]
    straight = spin + env.mix.CFG["straight_fraction"]

    if first:
        # Give the first straight slots preferentially to the approaching ledges.
        kind, speed, _, _ = env.course[ids].unbind(1)
        terrain = kind > 0
        priority = torch.where((u >= spin) & (u < straight), 0.0, torch.where(u >= straight, 1.0, 2.0))
        rank = (env._uniform(n, 0.0, 1.0) - terrain.float()).argsort().argsort()
        u = u[(priority + env._uniform(n, 0.0, 1.0)).argsort()[rank]]
        sampled[:, 0] = torch.where(terrain, speed, sampled[:, 0])
        parked = u < p
    else:
        if previous_vx is not None:
            spd = previous_vx.abs()
            credit = 0.35 * (spd >= 0.44).float() + 0.15 * (spd >= 0.60).float()
            order = (u - credit).argsort()
            parked = order.argsort() < (u < p).sum()
            # Reorder u so non-parked slots keep spin/straight/turning proportions
            rem_mask = ~parked
            if bool(rem_mask.any()):
                u_rem = p + (1.0 - p) * env._uniform(int(rem_mask.sum().item()), 0.0, 1.0)
                u = u.clone()
                u[parked] = 0.5 * p
                u[rem_mask] = u_rem
        else:
            parked = u < p

    spinning = (u >= p) & (u < spin)
    driving = (u >= spin) & (u < straight)
    turning = u >= straight

    # Keep episode birth_length (uniformly covering [0.085, 0.090, 0.095, 0.100, 0.105] m) constant across
    # flat velocity segments so constant-height cruise & L=0.105m release braking never couple leg pumping!
    leg_out = env.targets[ids, 3].clone()
    if not first:
        flat = env.course[ids, 0] == 0
        new_motion = flat & (~parked)
        if bool(new_motion.any()):
            u_spd = env._uniform(n, 0.0, 1.0)
            sgn = torch.where(sampled[:, 0] >= 0, 1.0, -1.0)
            bench_v = sgn * torch.where(
                u_spd < 0.15, 0.30, torch.where(u_spd < 0.30, 0.50, 0.65)
            )
            sampled[:, 0] = torch.where(new_motion & driving & (u_spd < 0.45), bench_v, sampled[:, 0])

    sampled[:, 0].masked_fill_(parked | spinning, 0.0)
    cap = (1.8 - sampled[:, 0].abs()).clamp_min(0.0)
    sampled[:, 2] = torch.where(spinning | turning, env._uniform(n, -1.0, 1.0) * cap, 0.0)
    sampled[:, 3] = leg_out
    env.sampling[3:] += torch.stack([m.sum() for m in (parked, spinning, driving, turning)])
    return sampled
