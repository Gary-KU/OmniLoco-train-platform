"""Symmetric mixed curb & step terrain (5/10/12 mm step-up, 20/30/40 mm step-down, and paired ledge).

Activated explicitly via config ``mixed_terrain: true`` or environment variable
``WL_MIXED_TERRAIN=1`` (legacy alias ``WL_MIX350=1``). Inactive on standard flat runs.
"""
import json
import os
from pathlib import Path
import random
import torch

CFG = json.loads(Path(__file__).with_name("mixed_terrain.json").read_text())


def enabled(config: dict | None = None) -> bool:
    if config is not None and config.get("mixed_terrain", False):
        return True
    return os.getenv("WL_MIXED_TERRAIN") == "1" or os.getenv("WL_MIX350") == "1"


def timeout_steps(e):
    return torch.ceil(330 + (1.55 / e.course[:, 1].clamp_min(0.15) + 2.8) / e.dt)


def prepare(e):
    if not enabled(e.config):
        return
    p = e.physics
    from wheelleg.core.control.rainforce import RainForceConfig
    e.execution.contract.set_profiles(
        [RainForceConfig(**dict(e.config["rainforce"], **CFG["profile"]))] * e.num_envs
    )
    e.foot_ids = [e.model.body(w).id for w in e.robot.wheel_bodies]
    e.touch_ticks = e.commands.new_zeros(e.num_envs)
    e.minleg = e.touch_ticks.clone()
    e.legs_weight_scale = torch.ones(e.num_envs, device=e.device, dtype=e.commands.dtype)
    e.bend_stats = torch.zeros(3, 5, device=e.device, dtype=torch.float64)
    e.raw_hits = torch.zeros(3, device=e.device, dtype=torch.long)

    rng = random.Random(e.seed + 8201)
    # 600 resets per shuffled cycle for solo step-down (20/30/40 mm, 0/-25/+25 deg, 90/98/105 mm)
    e.fact_count = torch.zeros(54, device=e.device, dtype=torch.long)
    cells = []
    for block in range(10):
        part = []
        for leg in range(3):
            for speed in range(2):
                for j in range(10):
                    angle = 0 if j < 5 else (1 if (j + block + speed) % 2 == 0 else 2)
                    height = 0 if j < 3 else (1 if j < 7 else 2)
                    part.append(height + 3 * speed + 6 * angle + 18 * leg)
        rng.shuffle(part)
        cells.extend(part)
    e.cells = torch.tensor(cells, device=e.device)

    # 600 resets per shuffled cycle for step-up (5/10/12 mm, strictly symmetric 0/-25/+25 deg, 90/98/105 mm)
    e.up_fact_count = torch.zeros(54, device=e.device, dtype=torch.long)
    up_cells = []
    for block in range(10):
        part = []
        for leg in range(3):
            for speed in range(2):
                for j in range(10):
                    angle = 0 if j < 4 else (1 if j < 7 else 2)
                    height = 0 if j < 2 else (1 if j < 8 else 2)
                    part.append(height + 3 * speed + 6 * angle + 18 * leg)
        rng.shuffle(part)
        up_cells.extend(part)
    e.up_cells = torch.tensor(up_cells, device=e.device)
    e.up_heights = e.commands.new_tensor([0.005, 0.010, 0.012])
    e.up_speeds = e.commands.new_tensor([0.30, 0.45])
    leg_lo, leg_hi = (float(x) for x in e.config["commands"].get("leg_length_range", e.robot.leg_length_range_m))
    e.leg_bins = e.commands.new_tensor([leg_lo + 0.25 * (leg_hi - leg_lo), leg_lo + 0.65 * (leg_hi - leg_lo), leg_hi])

    e.touch_count = torch.zeros(3, device=e.device, dtype=torch.long)
    e.ledge = p.wp.to_torch(p.warp_data.geom_xpos)[:, p.model.geom("course_box").id, :]
    assert e.ledge.shape == (e.num_envs, 3)
    w, x, y, z = e.initial_qpos[3:7]
    assert (1 - 2 * (y * y + z * z)).item() > 0.95
    e.course = e.commands.new_zeros(e.num_envs, 4)  # kind, signed speed, height, edge distance
    e.leg_prev = e.commands.new_zeros(e.num_envs, 2)
    e.approach = p.wp.to_torch(p.warp_data.geom_xpos)[:, p.model.geom("approach_box").id, :]
    e.deck = e.commands.new_zeros(e.num_envs)
    e.course_leg = e.deck.clone()
    e.start_x = e.deck.clone()
    e.crest = e.deck.bool()
    e.landed = e.deck.bool()
    e.up_zone = e.deck.bool()
    e.in_air = e.deck.bool()
    e.both_air = e.deck.bool()
    e.both_floor = e.deck.bool()
    e.settle_win = e.deck.bool()
    e.drop_window = e.deck.bool()
    e.course_stats = torch.zeros(7, device=e.device, dtype=torch.long)
    e.v_choices = e.deck.new_tensor(CFG["course_speeds"])
    e.angles = e.deck.new_tensor(CFG["angle_deg"])
    e.stage2 = False
    e.ext_counts = torch.zeros(4, device=e.device, dtype=torch.long)
    e.yaw_mon = e.commands.new_zeros(6)
    e.sampling = torch.zeros(7, dtype=torch.long, device=e.device)
    e.skew = e.commands.new_zeros(e.num_envs)
    e.lane = torch.arange(e.num_envs, device=e.device) % 32
    e.yaw0 = e.commands.new_zeros(e.num_envs)
    e.course_rng = torch.Generator(device=e.device).manual_seed(e.seed + 8201)
    if not e.training:
        layout_path = os.environ.get("WL_LAYOUT")
        if layout_path:
            layout = e.course.new_tensor(json.loads(Path(layout_path).read_text()))
            e.course.copy_(layout[:, :4])
            if layout.shape[1] > 4:
                e.skew.copy_(layout[:, 4])


def place(e, ids):
    if e.training:
        u = torch.rand(len(ids), 6, generator=e.course_rng, device=e.device)
        lane = e.lane[ids]
        kind = (lane >= 18).long() + (lane >= 25).long()
        v = e.v_choices[(u[:, 0] * len(e.v_choices)).long()]
        rise = torch.where(u[:, 1] < 0.5, 0.005, 0.010)
        drop = torch.where(u[:, 2] < 0.35, 0.020, torch.where(u[:, 2] < 0.75, 0.030, 0.040))

        is_up = kind == 1
        up_seq = e.up_fact_count.sum() + is_up.long().cumsum(0) - is_up.long()
        up_code = e.up_cells[up_seq % len(e.up_cells)]
        e.up_fact_count.scatter_add_(0, up_code, is_up.long())
        rise = torch.where(is_up, e.up_heights[up_code % 3], rise)
        v = torch.where(is_up, e.up_speeds[(up_code // 3) % 2], v)

        single = kind == 2
        seq = e.fact_count.sum() + single.long().cumsum(0) - single.long()
        code = e.cells[seq % len(e.cells)]
        e.fact_count.scatter_add_(0, code, single.long())

        e.course_leg[ids] = e.leg_bins[(u[:, 3] * 3).long().clamp(0, 2)]
        e.course_leg[ids] = torch.where(is_up, e.leg_bins[(up_code // 18).clamp(0, 2)], e.course_leg[ids])
        e.skew[ids] = torch.zeros_like(v)
        e.skew[ids] = torch.where(is_up, e.angles[(up_code // 6) % 3], e.skew[ids])

        drop = torch.where(single, 0.02 + 0.01 * (code % 3), drop)
        v = torch.where(single, e.v_choices[(code // 3) % 2], v)
        e.course_leg[ids] = torch.where(single, e.leg_bins[(code // 18).clamp(0, 2)], e.course_leg[ids])
        e.skew[ids] = torch.where(single, e.angles[(code // 6) % 3], e.skew[ids])

        e.deck[ids] = drop
        e.touch_ticks[ids] = 0
        e.legs_weight_scale[ids] = 1.0
        e.sampling[:2] += torch.stack([(kind > 0).sum(), (e.skew[ids] != 0).sum()])
        e.course[ids] = torch.stack((kind.float(), v, torch.where(kind == 2, drop, rise), torch.full_like(v, 0.22)), 1)

    kind, v, h, d = e.course[ids].unbind(1)
    top = kind == 2
    p = e.physics.qpos
    theta = torch.deg2rad(e.skew[ids])
    w, x, y, z = p[ids, 3:7].unbind(1)
    c, s = (theta * 0.5).cos(), (theta * 0.5).sin()
    p[ids, 3:7] = torch.stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), 1)
    vx, vy = e.physics.qvel[ids, :2].unbind(1)
    e.physics.qvel[ids, :2] = torch.stack((theta.cos() * vx - theta.sin() * vy, theta.sin() * vx + theta.cos() * vy), 1)
    e.yaw0[ids] = yaw(p[ids])
    e.ledge[ids, 0] = p[ids, 0] + v.sign() * (d + torch.where(top, -0.4, 0.4))
    e.ledge[ids, 1] = p[ids, 1]
    e.start_x[ids] = p[ids, 0]
    if e.training:
        deck = e.deck[ids]
        e.ledge[ids, 2] = torch.where(kind == 0, -5.0, deck - 0.06)
        e.approach[ids, 0] = p[ids, 0] + d - 1.11
        e.approach[ids, 1] = p[ids, 1]
        e.approach[ids, 2] = torch.where(kind == 1, deck - h - 0.06, -6.0)
        p[ids, 2] += torch.where(top, deck, torch.where(kind == 1, deck - h, 0.0))
    else:
        pair = kind == 3
        e.ledge[ids, 2] = torch.where(kind == 0, -5.0, h - 0.06)
        e.approach[ids, 0] = p[ids, 0] + d - 1.11
        e.approach[ids, 1] = p[ids, 1]
        e.approach[ids, 2] = torch.where(pair, h - 0.005 - 0.06, -6.0)
        p[ids, 2] += torch.where(top, h, torch.where(pair, h - 0.005, 0.0))
    e.crest[ids] = False
    e.landed[ids] = False
    e.leg_prev[ids] = 0.0


def yaw(q):
    w, x, y, z = q[:, 3:7].unbind(1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def heading(e):
    delta = yaw(e.physics.qpos) - e.yaw0
    active = (e.course[:, 0] > 0) & (e.targets[:, 2] == 0)
    return torch.where(active, torch.atan2(delta.sin(), delta.cos()), 0.0)


def command(e):
    t = (e.episode_length_buf - e.motion_start_steps) * e.dt
    lo, hi = CFG["leg_m"]
    wave = torch.sin(t * torch.pi / 4)
    goal = (hi + lo) / 2 + (hi - lo) / 2 * torch.where(
        (torch.arange(len(t), device=e.device) % 16) < 8, wave, torch.where(wave >= 0, 1.0, -1.0)
    )
    h = e.commands[:, 3]
    leg_lo, leg_hi = (float(x) for x in e.config["commands"].get("leg_length_range", e.robot.leg_length_range_m))
    leg_mid = leg_lo + 0.5005 * (leg_hi - leg_lo)
    e.ext_counts += torch.stack([(h > v).sum() for v in (0, leg_mid, leg_hi, leg_hi + 0.00499)])
    moving = (e.targets[:, :3] != 0).any(1)
    change = (e.lane >= 16) & (e.lane < 18) & moving & (t >= 0)
    e.targets[:, 3] = torch.where(change, goal, e.targets[:, 3])

    kind, v, _, _ = e.course.unbind(1)
    terrain = kind > 0
    age = e.episode_length_buf
    e.targets[:, 3] = torch.where(terrain & (age >= 50), e.course_leg, e.targets[:, 3])
    go = (age >= 330) & (age < 330 + torch.ceil((1.55 / v.clamp_min(0.15) + 0.8) / e.dt))
    e.targets[:, 0] = torch.where(terrain, go * v, e.targets[:, 0])
    e.targets[:, 1:3].masked_fill_(terrain[:, None], 0.0)
    e.course_stats[:2] += torch.stack(
        [(terrain & (age == 330) & hgt).sum() for hgt in (e.commands[:, 3] > 0.104, e.commands[:, 3] < 0.095)]
    )
    e.course_stats[6] += ((~terrain) & (e.targets[:, 0] == 0) & (e.targets[:, 2].abs() > 0.1)).sum()


def landing(e, truth, cmd, failure):
    kind, _, _, d = e.course.unbind(1)
    edge = e.start_x + d + torch.where(kind == 1, 0.8, 0.0)
    wheels = e.physics.xpos[:, e.foot_ids, :]
    r_w = e.robot.wheel_radius_m
    on_floor = (wheels[:, :, 0] > edge[:, None]) & (wheels[:, :, 2] < r_w + 0.003)
    active = kind > 0
    hit = active & on_floor.any(1)
    first = hit & (e.touch_ticks == 0)
    e.touch_ticks.add_((hit | (e.touch_ticks > 0)).float())

    n = round(CFG["landing_s"] / e.dt)
    window = (e.touch_ticks > 0) & (e.touch_ticks <= n)
    air = active & (e.physics.qpos[:, 0] > edge) & ~on_floor.all(1) & (e.touch_ticks == 0)
    beyond_up = e.physics.qpos[:, 0] - e.start_x - d
    up_zone = (kind == 1) & (beyond_up > -0.06) & (beyond_up < 0.22)
    e.up_zone.copy_(up_zone)
    e.in_air.copy_(air)
    e.both_air.copy_(air)
    e.both_floor.copy_(on_floor.all(1))
    e.settle_win.zero_()
    e.drop_window.copy_(air | window)
    e.exempt = e.drop_window | e.up_zone
    e.legs_weight_scale.fill_(1.0)

    e.window = window
    e.cmd_leg = cmd
    e.bin = (e.course_leg[:, None] - e.leg_bins[None, :]).abs() < 0.001
    e.touch_count += (first[:, None] & e.bin).sum(0)
    length = truth[:, 5:7].mean(1)
    e.minleg.copy_(torch.where(first, length, torch.minimum(length, e.minleg)))
    complete = (e.touch_ticks == n) & ~failure
    mask = e.bin & complete[:, None]
    e.bend_stats[:, 0] += mask.sum(0)
    e.bend_stats[:, 1] += (mask * ((cmd - e.minleg) * 1000)[:, None]).sum(0)
    e.bend_stats[:, 4] += (e.bin & (window & failure)[:, None]).sum(0)


def shape_landing(e, reward, failure):
    k = CFG["landing_knee"]
    mask = e.exempt & ~failure & torch.isfinite(reward) & (reward < k)
    return torch.where(mask, k * k / (k + (k - reward).relu()), reward)


def floor_stats(e, reward, failure, raw=None):
    eligible = e.bin & (e.window & ~failure & torch.isfinite(reward))[:, None]
    if raw is not None:
        e.raw_hits += (eligible & (raw <= 0)[:, None]).sum(0)
    e.bend_stats[:, 2] += eligible.sum(0)
    e.bend_stats[:, 3] += (eligible & (reward <= 0)[:, None]).sum(0)


def penalty(e, truth):
    hip = e.physics.qvel[:, e.physics.vi_tensor[:4]]
    lengths = truth[:, 5:7]
    prev = e.leg_prev
    rate = torch.where(prev > 0, (lengths - prev) / e.dt, 0.0)
    prev.copy_(lengths.detach())
    len_rate_cost = torch.where(e.exempt, 0.0, CFG["length_rate"] * rate.square().mean(1))
    cost = CFG["hip_vel"] * hip.square().mean(1) + len_rate_cost

    kind, _, h, d = e.course.unbind(1)
    beyond = e.physics.qpos[:, 0] - e.start_x - d
    after = beyond - torch.where(kind == 1, 0.8, 0.0)
    active = kind > 0
    near = active & (((kind == 1) & (beyond.abs() < 0.16)) | ((after > -0.06) & (after < 0.24)))
    peak = e.last_speed_peak[:, 4:].amax(1)
    cost += torch.where(near, 0.04 * ((peak - 25).relu() / 15).square(), 0.0)

    crest = (kind == 1) & (beyond > 0.13) & (beyond < 0.7) & ~e.crest
    landed = active & ((kind == 2) | e.crest) & (after > 0.25) & ~e.landed
    e.crest |= crest
    e.landed |= landed
    e.course_stats[2:6] += torch.stack([
        crest.sum(), (landed & (kind == 1)).sum(), (landed & (kind == 2)).sum(),
        (active & (e.execution.guard_mask != 0)).sum(),
    ])
    crest_bonus = torch.where(h >= 0.009, 0.65, 0.40) * crest.float()
    drop_h = torch.where(kind == 2, h, e.deck)
    bonus = crest_bonus + 0.55 * landed.float()
    bend_goal_m = (0.65 * drop_h).clamp(0.014, 0.028)
    target_bend = (e.cmd_leg - bend_goal_m).clamp(0.070, 0.095)
    bend = ((lengths.mean(1) - target_bend).relu() / 0.018).square()
    drop_cushion = (
        CFG["bend_weight"] * bend
        + CFG["landing_pitch_weight"] * e.landing_pitch.square()
        + CFG["landing_rate_weight"] * e.landing_rate.square()
    ).clamp_max(CFG["cushion_cap"])
    up_cushion = (0.8 * e.landing_pitch.square() + 0.004 * e.landing_rate.square()).clamp_max(0.15)
    bonus -= torch.where(e.drop_window, drop_cushion, 0.0) + torch.where(e.up_zone, up_cushion, 0.0)

    return torch.where(e.lane >= 16, cost.clamp(max=0.10), 0.0) - bonus + CFG["yaw_weight"] * (e.heading_error / 0.25).square()


def global_cost(yaw_error, legs, level, roll, roll_rate, straight, actions):
    tail = CFG["yaw_tail_weight"] * torch.relu(yaw_error.abs() - CFG["yaw_deadband"])
    diff = (legs[:, 0] - legs[:, 1]) / CFG["leg_difference_scale_m"]
    symmetry = (CFG["leg_difference_weight"] * diff.square()).clamp_max(CFG["leg_difference_cap"])

    def huber(x):
        a = x.abs()
        return a.square() - (a - 1).relu().square()

    hp = actions[:, :4].clamp(-1, 1)
    hip = (hp[:, :2] + hp[:, 2:]).square().mean(1)
    dv = actions[:, 5] - actions[:, 4]
    direct = (
        CFG["leg_difference_weight"] * huber(diff)
        + CFG["straight_roll"] * roll.square()
        + CFG["straight_hip"] * hip
        + CFG["straight_wheel"] * huber(dv)
        + CFG["straight_yaw"] * huber(yaw_error)
    )
    return (
        tail
        + torch.where(straight, direct, torch.where(level, symmetry, 0.0))
        + CFG["roll_weight"] * roll.square()
        + CFG["rate_weight"] * roll_rate.square()
    )
