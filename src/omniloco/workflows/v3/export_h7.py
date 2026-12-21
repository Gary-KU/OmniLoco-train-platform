"""Export any five-bar WheelLeg V3 checkpoint to a verified FP32 C99 deployment package.

Fully parameterized from the checkpoint's `RobotSpec` and `environment_config`:
generates robot-specific five-bar IK, wheel soft-limits, height-adaptive command slew
(`cmd_slew.c` / `drive_lock_config.h`), `wl_selftest`, and heap-free C99 MLP weights.
Verifies 1,281-sample host C parity, 512-step `wl_step()` parity, 6,000-tick `cmd_slew`
parity, `wl_selftest`, and ARM Cortex-M7 (`-Werror`) compilation if `arm-none-eabi-gcc`
is installed.

Usage:
    ./manage.sh export-v3 --checkpoint exports/wheelleg_v3/policy.pt --output exports/wheelleg_v3/h7_c99
"""
import argparse
import ctypes
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import torch

from omniloco import REPO_ROOT
from omniloco.core.control.commands import resolve_height_envelope
from omniloco.core.control.drive_locks import CFG as LOCKS_CFG
from omniloco.core.control.leg_control import hip_targets
from omniloco.core.model.initial_pose import make_initial_pose
from omniloco.core.model.robot_spec import RobotSpec, resolve_robot_spec
from omniloco.core.observations.spatial import SPATIAL_FRAME_FIELDS, build_spatial_frame
from omniloco.deployment.sequence_c import DENSE, HEADER, network, verify
from omniloco.learning.policy import make_policy

DEPLOY_DIR = REPO_ROOT / "src/omniloco/deployment"
V3_TPL_DIR = DEPLOY_DIR / "v3"


def _hex_f(val: float) -> str:
    return f"({float(val).hex()}f)"


def _c_float(val: float) -> str:
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def pack4_actor_c(src_text: str) -> str:
    def pack(m):
        name, data = m.groups()
        n, k = map(int, re.search(name + r",\w+,(\d+),(\d+),1\)", src_text).groups())
        v = [x.strip() for x in data.split(",") if x.strip()]
        assert len(v) == n * k and k % 4 == 0
        a = [v[(i + b) * n + j] for i in range(0, k, 4) for j in range(n) for b in range(4)]
        return (
            "static const float "
            + name
            + "[]={\n"
            + "\n".join(",".join(a[i : i + 8]) + "," for i in range(0, len(a), 8))
            + "\n};"
        )

    s = re.sub(r"static const float (encoder_w[01]|actor_w[012])\[\]=\{([^}]+)\};", pack, src_text)
    s = s.replace(
        "    for (int i=0; i<m; ++i) {",
        """    /* Hidden layer weights packed [output group][input][4]. */
    if (elu) {
        for (int i=0; i<m; i+=4) {
            float a=b[i], c=b[i+1], d=b[i+2], e=b[i+3];
            for (int j=0; j<n; ++j,w+=4) {
                float x=in[j];
                a+=x*w[0]; c+=x*w[1]; d+=x*w[2]; e+=x*w[3];
            }
            out[i]=a<0.f?expm1f(a):a;
            out[i+1]=c<0.f?expm1f(c):c;
            out[i+2]=d<0.f?expm1f(d):d;
            out[i+3]=e<0.f?expm1f(e):e;
        }
        return;
    }
    for (int i=0; i<m; ++i) {""",
    )
    return s


def emit_actor_c(policy, contract) -> str:
    enc_sizes = [125, 128, 64, 3]
    act_sizes = [28, 128, 64, 32, 6]
    wheel_scale = float(contract["wheel_scale"])
    wheel_clip = float(contract.get("wheel_action_clip") or 100.0)
    yaw_ff = float(contract.get("yaw_wheel_feedforward_rad_s_per_rad_s", 0.0))

    body = [
        '#include "actor.h"',
        "#include <math.h>",
        "#include <string.h>",
        DENSE,
        network("encoder", policy.encoder, enc_sizes),
        network("actor", policy.actor, act_sizes),
        f"""
void wheelleg_actor(const float input[125], float output[6]) {{
    float latent[3], merged[28];
    wheelleg_encoder(input, latent);
    memcpy(merged, input + 100, 25 * sizeof(float));
    memcpy(merged + 25, latent, 3 * sizeof(float));
    action(merged, output);
}}

void wheelleg_wheel_targets(const float action_raw[6], float yaw, float rates[2]) {{
    if (!action_raw || !rates) return;
    rates[0] = 0.f;
    rates[1] = 0.f;
    if (!isfinite(yaw)) return;
    for (int i = 0; i < 6; ++i) {{
        if (!isfinite(action_raw[i])) return;
    }}
    const float clip_lim = {repr(float(wheel_clip))}f;
    const float scale = {repr(float(wheel_scale))}f;
    const float ff = yaw * {repr(float(yaw_ff))}f;
    float aL = action_raw[4], aR = action_raw[5];
    if (aL > clip_lim) aL = clip_lim; else if (aL < -clip_lim) aL = -clip_lim;
    if (aR > clip_lim) aR = clip_lim; else if (aR < -clip_lim) aR = -clip_lim;
    rates[0] = aL * scale - ff;
    rates[1] = aR * scale + ff;
}}
""",
    ]
    return pack4_actor_c("\n".join(body) + "\n")


def emit_drive_lock_config_h(robot: RobotSpec, ec: dict, envelope: dict) -> str:
    cmds = ec["commands"]
    leg_min, leg_max = (float(x) for x in cmds.get("leg_length_range", robot.leg_length_range_m))
    nom_leg = float(ec["env"].get("initial_leg_length", 0.5 * (leg_min + leg_max)))
    vx_tau = float(cmds.get("vx_tau_s", 0.20))
    leg_rate = float(cmds.get("leg_length_rate", 0.01))
    yaw_accel = float(cmds.get("yaw_acceleration", 3.5))
    k0, k1, k2 = envelope["leg_knots_m"]
    v0, v1, v2 = envelope["vx_max_m_s"]
    a0, a1, a2 = envelope["accel_m_s2"]
    s0, s1, s2 = envelope["stop_decel_m_s2"]
    yaw_cap = float(envelope["yaw_cap_max_rad_s"])
    c = LOCKS_CFG
    return f"""#ifndef WL_LOCK_CONFIG_H
#define WL_LOCK_CONFIG_H
/* Generated for {robot.name}: DriveLocks + robot-parameterized command slew & height-speed-decel envelope. */
#define WL_KP {_hex_f(c.kp)}
#define WL_KI {_hex_f(c.ki)}
#define WL_KD {_hex_f(c.kd)}
#define WL_KPX {_hex_f(c.kpx)}
#define WL_KIX {_hex_f(c.kix)}
#define WL_YAW_LIMIT {_hex_f(c.yaw_limit)}
#define WL_IMAX {_hex_f(c.imax)}
#define WL_VX_LIMIT {_hex_f(c.vx_limit)}
#define WL_POS_IMAX {_hex_f(c.pos_imax)}
#define WL_GYRO_LPF_S {_hex_f(c.gyro_lpf_s)}
#define WL_SPEED_LPF_S {_hex_f(c.speed_lpf_s)}
#define WL_PITCH_LPF_S {_hex_f(c.pitch_lpf_s)}
#define WL_PITCH_PAUSE_RAD {_hex_f(math.radians(c.pitch_pause_deg))}
#define WL_PITCH_DELTA_RAD {_hex_f(math.radians(c.pitch_delta_deg))}
#define WL_PITCH_RATE_PAUSE_RAD_S {_hex_f(c.pitch_rate_pause_rad_s)}
#define WL_ROLL_PAUSE_RAD {_hex_f(math.radians(c.roll_pause_deg))}
#define WL_INTEGRAL_DECAY_S {_hex_f(c.integral_decay_s)}
#define WL_YIELD_THRESHOLD_RAD {_hex_f(math.radians(c.yield_threshold_deg))}
#define WL_IMPACT_ROLL_RAD {_hex_f(math.radians(c.impact_roll_deg))}
#define WL_IMPACT_GYRO_RAD_S {_hex_f(c.impact_gyro_rad_s)}
#define WL_FOLLOW_TAU_S {_hex_f(c.follow_tau_s)}
#define WL_RELOCK_S {_hex_f(c.relock_s)}
#define WL_RELOCK_RATE {_hex_f(c.relock_rate)}
#define WL_MOVING_RELOCK_RATE {_hex_f(c.moving_relock_rate)}
#define WL_MOVING_RELOCK_S {_hex_f(c.moving_relock_s)}
#define WL_RELOCK_SPEED {_hex_f(c.relock_speed)}
#define WL_STATIC_VX_THRESHOLD {_hex_f(c.static_vx_threshold)}
#define WL_STEERING_THRESHOLD {_hex_f(c.steering_threshold)}
#define WL_ZERO_VX {_hex_f(c.zero_vx)}
#define WL_WHEEL_RADIUS_M ({float(robot.wheel_radius_m).hex()})
#define WL_MAX_DT {_hex_f(c.max_dt)}
#define WL_PREVIEW_ACCEL ({_c_float(a0)})
#define WL_PREVIEW_STOP_DECEL ({_c_float(s0)})
#define WL_PREVIEW_VX_TAU_S ({_c_float(vx_tau)})
#define WL_PREVIEW_LINEAR_STOP_WITH_YAW (1.0f)
#define WL_LEG_NOM_M ({_c_float(nom_leg)})
#define WL_LEG_MIN_M ({_c_float(leg_min)})
#define WL_LEG_MAX_M ({_c_float(leg_max)})
#define WL_LEG_RATE_M_S ({_c_float(leg_rate)})
#define WL_YAW_CAP_MAX_RAD_S ({_c_float(yaw_cap)})
#define WL_YAW_ACCEL_RAD_S2 ({_c_float(yaw_accel)})
#define WL_LEG_KNOT0_M ({_c_float(k0)})
#define WL_LEG_KNOT1_M ({_c_float(k1)})
#define WL_LEG_KNOT2_M ({_c_float(k2)})
#define WL_VX_MAX_K0_M_S ({_c_float(v0)})
#define WL_VX_MAX_K1_M_S ({_c_float(v1)})
#define WL_VX_MAX_K2_M_S ({_c_float(v2)})
#define WL_ACCEL_K0_M_S2 ({_c_float(a0)})
#define WL_ACCEL_K1_M_S2 ({_c_float(a1)})
#define WL_ACCEL_K2_M_S2 ({_c_float(a2)})
#define WL_STOP_K0_M_S2 ({_c_float(s0)})
#define WL_STOP_K1_M_S2 ({_c_float(s1)})
#define WL_STOP_K2_M_S2 ({_c_float(s2)})
/* Legacy WheelLeg V3 macro aliases */
#define WL_VX_MAX_90_M_S WL_VX_MAX_K0_M_S
#define WL_VX_MAX_100_M_S WL_VX_MAX_K1_M_S
#define WL_VX_MAX_105_M_S WL_VX_MAX_K2_M_S
#define WL_ACCEL_90_M_S2 WL_ACCEL_K0_M_S2
#define WL_ACCEL_100_M_S2 WL_ACCEL_K1_M_S2
#define WL_ACCEL_105_M_S2 WL_ACCEL_K2_M_S2
#define WL_STOP_90_M_S2 WL_STOP_K0_M_S2
#define WL_STOP_100_M_S2 WL_STOP_K1_M_S2
#define WL_STOP_105_M_S2 WL_STOP_K2_M_S2
#define WL_LEFT_SIGN {_hex_f(robot.wheel_forward_signs[0])}
#define WL_RIGHT_SIGN {_hex_f(robot.wheel_forward_signs[1])}
#endif
"""


def emit_h7_policy_c(robot: RobotSpec, nominal_hips, ec: dict) -> str:
    rf = ec["rainforce"]
    cmds = ec["commands"]
    hip_scale = float(rf["hip_position_scale_rad"])
    nom_str = ", ".join(f"{v:.11f}f" for v in nominal_hips)
    leg_min, leg_max = (float(x) for x in cmds.get("leg_length_range", robot.leg_length_range_m))
    leg_hi_guard = max(leg_max + 0.005, leg_max)

    soft_lo = rf.get("wheel_soft_limit_start_rad_s")
    soft_hi = rf.get("wheel_soft_limit_end_rad_s")
    if soft_lo is not None and soft_hi is not None:
        soft_body = (
            f"    if ((nm > 0.f && v > 0.f) || (nm < 0.f && v < 0.f))\n"
            f"        nm *= fmaxf(0.f, fminf(1.f, ({_c_float(soft_hi)} - fabsf(v)) / {_c_float(float(soft_hi) - float(soft_lo))}));"
        )
    else:
        soft_body = "    (void)v;"

    x_half = 0.5 * float(robot.hip_span_m)
    dy_half = 0.5 * float(robot.hip_down_m)
    upper = float(robot.upper_m)
    lower = float(robot.lower_m)
    off1, off4 = (float(v) for v in robot.hip_zero_offsets_rad)
    i1_l, i1_r = (int(v) for v in robot.hip_phi1_indices)
    i4_l, i4_r = (int(v) for v in robot.hip_phi4_indices)

    return f"""#include "h7_policy.h"
#include "actor.h"
#include <string.h>
#include <math.h>

static float clip(float x, float limit) {{ return x > limit ? limit : (x < -limit ? -limit : x); }}
static const float nominal[4] = {{{nom_str}}};
static const float HIP_ACTION_SCALE_RAD = {_c_float(hip_scale)};

void wl_reset(WLPolicy *p) {{ if (p) memset(p, 0, sizeof(*p)); }}

bool wl_soft_limit(float nm, float v, float *out) {{
    if (!out) return false;
    *out = 0.f;
    if (!isfinite(nm) || !isfinite(v)) return false;
{soft_body}
    *out = nm;
    return true;
}}

static void ik(float length, float q[4]) {{
    const float x = {_c_float(x_half)}, dy = {_c_float(dy_half)};
    const float u = {_c_float(upper)}, l = {_c_float(lower)};
    float y = length + dy, z = length - dy;
    float a = sqrtf(x * x + y * y), b = sqrtf(x * x + z * z);
    float q1 = atan2f(y, x) + acosf(clip((a * a + u * u - l * l) / (2.f * a * u), 1.f)) - {_c_float(off1)};
    float q4 = atan2f(z, -x) - acosf(clip((b * b + u * u - l * l) / (2.f * b * u), 1.f)) - {_c_float(off4)};
    q[{i1_l}] = q[{i1_r}] = q1;
    q[{i4_l}] = q[{i4_r}] = q4;
}}

bool wl_step(WLPolicy *p, const WLInput *in, WLOutput *out) {{
    if (!p || !in || !out) goto fail;
    if (!isfinite(in->pitch) || !isfinite(in->roll) || !isfinite(in->leg_cmd) ||
        in->leg_cmd < {_c_float(leg_min)} || in->leg_cmd > {_c_float(leg_hi_guard)}) goto fail;
    float frame[25], cp = cosf(in->pitch);
    for (int j = 0; j < 3; j++) frame[j] = in->gyro[j] * .25f;
    frame[3] = sinf(in->pitch);
    frame[4] = -sinf(in->roll) * cp;
    frame[5] = -cosf(in->roll) * cp;
    frame[6] = in->vx_cmd * 2.f;
    frame[7] = in->yaw_cmd * .25f;
    frame[8] = in->leg_cmd * 5.f;
    for (int j = 0; j < 4; j++) {{
        frame[9 + j] = in->hip_q[j] - nominal[j];
        frame[13 + j] = in->hip_dq[j] * .05f;
    }}
    for (int j = 0; j < 2; j++) frame[17 + j] = in->wheel_dq_filtered[j] * .05f;
    for (int j = 0; j < 6; j++) frame[19 + j] = p->previous[j];
    for (int j = 0; j < 25; j++) {{
        if (!isfinite(frame[j])) goto fail;
        frame[j] = clip(frame[j], 100.f);
    }}
    if (p->valid) memmove(p->history, p->history + 25, 100 * sizeof(float));
    else for (int j = 0; j < 4; j++) memcpy(p->history + j * 25, frame, sizeof(frame));
    memcpy(p->history + 100, frame, sizeof(frame));
    wheelleg_actor(p->history, out->raw);
    for (int j = 0; j < 6; j++) {{
        if (!isfinite(out->raw[j])) goto fail;
        p->previous[j] = clip(out->raw[j], 100.f);
    }}
    ik(in->leg_cmd, out->hip_target);
    for (int j = 0; j < 4; j++) {{
        out->hip_target[j] += HIP_ACTION_SCALE_RAD * clip(out->raw[j], 1.f);
        if (!isfinite(out->hip_target[j])) goto fail;
    }}
    wheelleg_wheel_targets(out->raw, in->yaw_cmd, out->wheel_forward);
    p->valid = true;
    return true;
fail:
    if (out) memset(out, 0, sizeof(*out));
    wl_reset(p);
    return false;
}}
"""


def emit_selftest_c(nom_leg: float, nominal_hips) -> str:
    nom_str = ", ".join(f"{v:.11f}f" for v in nominal_hips)
    return f"""#include "selftest.h"
#include "h7_policy.h"
#include "golden.h"
#include <math.h>
/* Non-reentrant, isolated dummy input. No motor, CAN or production state access. */
bool wl_selftest(WLTest *out,uint32_t (*cycles)(void)){{
    static WLPolicy state;
    static const WLInput x={{.leg_cmd={_c_float(nom_leg)},.hip_q={{{nom_str}}}}};
    WLOutput r;
    if(!out||!cycles)return false;
    *out=(WLTest){{0}};
    uint64_t total=0;
    for(unsigned i=0;i<=100;i++){{
        wl_reset(&state);
        uint32_t t=cycles();
        if(!wl_step(&state,&x,&r))return false;
        uint32_t elapsed=cycles()-t;
        if(i==0)out->first_cycles=elapsed;
        else{{
            total+=elapsed;
            if(elapsed>out->max_cycles)out->max_cycles=elapsed;
        }}
        for(int j=0;j<6;j++){{
            float error=fabsf(r.raw[j]-golden[j]);
            if(!isfinite(error))return false;
            if(error>out->max_error)out->max_error=error;
        }}
    }}
    out->mean_cycles=(uint32_t)(total/100);
    return out->mean_cycles>0 && out->max_error<1e-4f;
}}
"""


def emit_test_host_c(nom_leg: float, leg_min: float, leg_max: float, nominal_hips, envelope: dict, *, leg_rate: float = 0.01, check_symmetry: bool = True) -> str:
    nom_str = ", ".join(f"{v:.11f}f" for v in nominal_hips)
    k0, k1, k2 = envelope["leg_knots_m"]
    v0, v1, v2 = envelope["vx_max_m_s"]
    s2 = envelope["stop_decel_m_s2"][2]
    yaw_cap = float(envelope["yaw_cap_max_rad_s"])
    hi_cmd = max(v0 * 1.2, 0.80)
    settle_n = max(420, int(math.ceil((leg_max - leg_min) / max(leg_rate * 0.01, 1e-6))) + 350)
    sym_asserts = (
        "    assert(fabsf(y.raw[0] + y.raw[2]) < .02f && fabsf(y.raw[1] + y.raw[3]) < .02f);\n"
        "    assert(fabsf(y.raw[4] - y.raw[5]) < .03f);"
        if check_symmetry
        else "    for (int j = 0; j < 6; j++) assert(isfinite(y.raw[j]));"
    )
    return f"""#include "selftest.h"
#include <stdio.h>
#include "cmd_slew.h"
#include "h7_policy.h"
#include <assert.h>
#include <math.h>

static void check_slew_v3(void) {{
    WLCmdSlew s = {{0}};
    float out[3];
    wl_cmd_reset(NULL);
    assert(!wl_cmd_step(NULL, 0, 0, {_c_float(nom_leg)}, false, out));
    assert(!wl_cmd_step(&s, 0, 0, {_c_float(nom_leg)}, false, NULL));

    for (int i = 0; i < {settle_n}; i++) assert(wl_cmd_step(&s, {_c_float(hi_cmd)}, {_c_float(yaw_cap)}, {_c_float(leg_max + 0.01)}, false, out));
    assert(fabsf(out[2] - {_c_float(leg_max)}) < 1e-5f);
    assert(fabsf(out[0] - {_c_float(v2)}) < 2e-3f);
    assert(fabsf(out[1] - fmaxf(0.f, {_c_float(yaw_cap)} - {_c_float(v2)})) < 3e-3f);

    WLInput x = {{.leg_cmd = out[2], .hip_q = {{{nom_str}}}}};
    WLPolicy p = {{0}};
    WLOutput y;
    assert(wl_step(&p, &x, &y));
{sym_asserts}

    float prev_ramp = s.ramp_vx;
    assert(wl_cmd_step(&s, .02f, .05f, {_c_float(leg_max)}, false, out));
    assert(fabsf((prev_ramp - s.ramp_vx) - {_c_float(s2 * 0.01)}) < 2e-5f);

    wl_cmd_reset(&s);
    for (int i = 0; i < {settle_n}; i++) assert(wl_cmd_step(&s, {_c_float(v1 * 0.95)}, 0.f, {_c_float(k1)}, false, out));
    assert(fabsf(out[2] - {_c_float(k1)}) < 1e-5f && fabsf(out[0] - {_c_float(v1 * 0.95)}) < 2e-3f);

    assert(wl_cmd_step(&s, {_c_float(v2)}, 0, {_c_float(nom_leg)}, true, out));
    assert(out[0] == 0.f && s.ramp_vx == 0.f);
    for (int i = 0; i < {settle_n}; i++) assert(wl_cmd_step(&s, {_c_float(-hi_cmd)}, {_c_float(-yaw_cap)}, {_c_float(leg_min - 0.005)}, false, out));
    assert(fabsf(out[2] - {_c_float(leg_min)}) < 1e-5f && fabsf(out[0] + {_c_float(v0)}) < 2e-3f);
    assert(!wl_cmd_step(&s, NAN, 0, {_c_float(nom_leg)}, false, out));
    assert(!wl_cmd_step(&s, 0, INFINITY, {_c_float(nom_leg)}, false, out));
    assert(!wl_cmd_step(&s, 0, 0, -INFINITY, false, out));
    s.ramp_vx = NAN;
    assert(!wl_cmd_step(&s, 0, 0, {_c_float(nom_leg)}, false, out));
    assert(out[0] == 0.f && out[1] == 0.f && fabsf(out[2] - {_c_float(nom_leg)}) < 1e-6f);
}}

static uint32_t tick(void) {{ static uint32_t n; return n++; }}

int main(void) {{
    check_slew_v3();
    WLTest t;
    if (!wl_selftest(&t, tick)) return 1;
    printf("Golden vector error %.9g (mock cycle counter)\\n", (double)t.max_error);
    return 0;
}}
"""


def emit_test_slew_py(nom_leg: float, leg_min: float, leg_max: float, ec: dict, envelope: dict) -> str:
    cmds = ec["commands"]
    vx_tau = float(cmds.get("vx_tau_s", 0.20))
    leg_rate = float(cmds.get("leg_length_rate", 0.01))
    yaw_accel = float(cmds.get("yaw_acceleration", 3.5))
    k0, k1, k2 = envelope["leg_knots_m"]
    v0, v1, v2 = envelope["vx_max_m_s"]
    a0, a1, a2 = envelope["accel_m_s2"]
    s0, s1, s2 = envelope["stop_decel_m_s2"]
    yaw_cap = float(envelope["yaw_cap_max_rad_s"])
    hi_cmd = max(v0 * 1.15, 0.80)
    return f'''"""Standalone C99 cmd_slew.c vs Python reference verifier across 6,000 ticks."""
import ctypes as c
import math
from pathlib import Path
import random
import subprocess
import tempfile

root = Path(__file__).resolve().parent


def height_envelope(eff_leg: float):
    t1 = min(1.0, max(0.0, (eff_leg - {k0!r}) / ({k1!r} - {k0!r})))
    t2 = min(1.0, max(0.0, (eff_leg - {k1!r}) / ({k2!r} - {k1!r})))
    vx_max = {v0!r} + t1 * ({v1!r} - {v0!r}) + t2 * ({v2!r} - {v1!r})
    accel = {a0!r} + t1 * ({a1!r} - {a0!r}) + t2 * ({a2!r} - {a1!r})
    stop_decel = {s0!r} + t1 * ({s1!r} - {s0!r}) + t2 * ({s2!r} - {s1!r})
    return vx_max, accel, stop_decel


class State(c.Structure):
    _fields_ = [(k, c.c_float) for k in ("ramp", "filtered", "yaw", "leg")]


def events():
    for n, v, y, h in [
        (220, {hi_cmd!r}, {yaw_cap!r}, {leg_max + 0.005!r}), (160, 0.02, -0.55, {leg_max!r}),
        (240, {v1 * 0.98!r}, 0.0, {k1!r}), (260, {-hi_cmd!r}, {-yaw_cap!r}, {leg_min!r}),
        (180, 0.0, 0.15, {nom_leg!r}), (220, {v2!r}, -0.6, {leg_max!r}), (220, 0.0, 0.0, {leg_min - 0.001!r}),
    ]:
        for _ in range(n):
            yield v, y, h, False, False
    rng = random.Random(20261220)
    v = y = 0.0
    h = {nom_leg!r}
    for i in range(4500):
        if i % 23 == 0:
            v = rng.choice([0.0, 0.02, -0.02, {v2!r}, {-v2!r}, {v1!r}, {hi_cmd!r}, {-hi_cmd!r}, rng.uniform({-hi_cmd!r}, {hi_cmd!r})])
            y = rng.uniform({-yaw_cap!r}, {yaw_cap!r})
            h = rng.uniform({leg_min - 0.005!r}, {leg_max + 0.008!r})
        yield v, y, h, (i % 157 == 8), (i % 613 == 100)


with tempfile.TemporaryDirectory() as temp:
    so = Path(temp) / "slew.so"
    subprocess.run(
        ["gcc", "-std=c99", "-O3", "-ffp-contract=off", "-fno-math-errno",
         "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
         str(root / "cmd_slew.c"), "-lm", "-o", str(so)],
        check=True,
    )
    lib = c.CDLL(str(so))
    lib.wl_cmd_step.argtypes = [c.POINTER(State), c.c_float, c.c_float, c.c_float, c.c_bool, c.POINTER(c.c_float)]
    lib.wl_cmd_step.restype = c.c_bool
    lib.wl_cmd_reset.argtypes = [c.POINTER(State)]

    s = State()
    lib.wl_cmd_reset(c.byref(s))
    out = (c.c_float * 3)()
    ramp, filt, yaw_s, leg_s = 0.0, 0.0, 0.0, {nom_leg!r}
    dt = 0.01
    alpha = -math.expm1(-dt / {vx_tau!r})
    worst = [0.0, 0.0, 0.0, 0.0]

    for i, (v, y, h, stop, reset) in enumerate(events(), 1):
        if reset:
            lib.wl_cmd_reset(c.byref(s))
            ramp, filt, yaw_s, leg_s = 0.0, 0.0, 0.0, {nom_leg!r}
        v, y, h = [c.c_float(x).value for x in (v, y, h)]
        if not lib.wl_cmd_step(c.byref(s), v, y, h, stop, out):
            raise RuntimeError(i)
        leg_cur = min({leg_max!r}, max({leg_min!r}, leg_s))
        leg_tgt = min({leg_max!r}, max({leg_min!r}, h))
        next_leg = min({leg_max!r}, max({leg_min!r}, leg_cur + min({leg_rate!r} * dt, max({-leg_rate!r} * dt, leg_tgt - leg_cur))))
        eff_leg = max(leg_cur, next_leg, leg_tgt)
        vx_max, accel, stop_decel = height_envelope(eff_leg)
        vx_c = min(vx_max, max(-vx_max, v))
        cap = max(0.0, {yaw_cap!r} - max(abs(vx_c), abs(filt)))
        yaw_c = min(cap, max(-cap, y))
        if stop:
            ramp = filt = 0.0
        else:
            dv = vx_c - ramp
            braking = (abs(vx_c) < abs(ramp) - 1e-6) or (vx_c * ramp < 0.0)
            lim = (stop_decel if braking else accel) * dt
            ramp += dv * min(1.0, lim / max(abs(dv), 1e-12))
            filt += alpha * (ramp - filt)
        yaw_s += min({yaw_accel!r} * dt, max({-yaw_accel!r} * dt, yaw_c - yaw_s))
        leg_s = next_leg

        got = [out[0], out[1], out[2], s.ramp]
        exp = [filt, yaw_s, leg_s, ramp]
        diffs = [abs(a - b) for a, b in zip(got, exp)]
        if max(diffs) >= 5e-6:
            raise ValueError((i, diffs))
        worst = [max(w, d) for w, d in zip(worst, diffs)]
    print("ticks", i, "max_abs_error", max(worst), "vx yaw leg ramp", worst)
'''


def verify_adapter(out_dir: Path, policy, robot: RobotSpec, nominal_hips, ec: dict):
    rf = ec["rainforce"]
    cmds = ec["commands"]
    hip_scale = float(rf["hip_position_scale_rad"])
    wheel_scale = float(rf["wheel_velocity_scale_rad_s"])
    wheel_clip = float(rf.get("wheel_action_clip") or 100.0)
    yaw_ff = float(rf.get("yaw_wheel_feedforward_rad_s_per_rad_s", 0.0))
    leg_min, leg_max = (float(x) for x in cmds.get("leg_length_range", robot.leg_length_range_m))

    class WLInput(ctypes.Structure):
        _fields_ = [
            ("gyro", ctypes.c_float * 3), ("pitch", ctypes.c_float), ("roll", ctypes.c_float),
            ("vx_cmd", ctypes.c_float), ("yaw_cmd", ctypes.c_float), ("leg_cmd", ctypes.c_float),
            ("hip_q", ctypes.c_float * 4), ("hip_dq", ctypes.c_float * 4),
            ("wheel_dq_filtered", ctypes.c_float * 2),
        ]

    class WLPolicy(ctypes.Structure):
        _fields_ = [("history", ctypes.c_float * 125), ("previous", ctypes.c_float * 6), ("valid", ctypes.c_bool)]

    class WLOutput(ctypes.Structure):
        _fields_ = [("raw", ctypes.c_float * 6), ("hip_target", ctypes.c_float * 4), ("wheel_forward", ctypes.c_float * 2)]

    with tempfile.TemporaryDirectory() as td:
        so = Path(td) / "adapter.so"
        subprocess.run(
            ["gcc", "-std=c99", "-O3", "-ffp-contract=off", "-fno-math-errno",
             "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             "actor.c", "h7_policy.c", "-lm", "-o", str(so)],
            cwd=out_dir, check=True,
        )
        lib = ctypes.CDLL(str(so))
        lib.wl_reset.argtypes = [ctypes.POINTER(WLPolicy)]
        lib.wl_step.argtypes = [ctypes.POINTER(WLPolicy), ctypes.POINTER(WLInput), ctypes.POINTER(WLOutput)]
        lib.wl_step.restype = ctypes.c_bool

        rng = np.random.default_rng(20261220)
        st = WLPolicy()
        lib.wl_reset(ctypes.byref(st))
        nom_t = torch.tensor(nominal_hips, dtype=torch.float32)
        wsigns = torch.tensor(robot.wheel_forward_signs, dtype=torch.float32)

        hist = None
        prev_act = torch.zeros(1, 6, dtype=torch.float32)
        errs = {"history": 0.0, "actor": 0.0, "hip_rad": 0.0, "wheel_rad_s": 0.0}

        for k in range(512):
            if k % 64 == 0:
                lib.wl_reset(ctypes.byref(st))
                hist = None
                prev_act.zero_()
            gyro = rng.uniform(-2.0, 2.0, 3).astype(np.float32)
            pitch, roll = float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.2, 0.2))
            vx, yaw = float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-1.5, 1.5))
            leg = float(rng.uniform(leg_min, leg_max))
            hq = np.array(nominal_hips, np.float32) + rng.uniform(-0.25, 0.25, 4).astype(np.float32)
            hdq = rng.uniform(-8.0, 8.0, 4).astype(np.float32)
            wdq = rng.uniform(-25.0, 25.0, 2).astype(np.float32)

            inp = WLInput(
                (ctypes.c_float * 3)(*gyro), pitch, roll, vx, yaw, leg,
                (ctypes.c_float * 4)(*hq), (ctypes.c_float * 4)(*hdq), (ctypes.c_float * 2)(*wdq),
            )
            out = WLOutput()
            assert lib.wl_step(ctypes.byref(st), ctypes.byref(inp), ctypes.byref(out))

            planar = torch.zeros(1, 13, dtype=torch.float32)
            planar[0, 0], planar[0, 1], planar[0, 2] = pitch, float(gyro[1]), float(gyro[2])
            planar[0, 11], planar[0, 12] = float(wdq[0]) * float(wsigns[0]), float(wdq[1]) * float(wsigns[1])
            aux = torch.tensor([[roll, float(gyro[0]), *hq.tolist(), *hdq.tolist()]], dtype=torch.float32)
            cmds_t = torch.tensor([[vx, 0.0, yaw, leg]], dtype=torch.float32)
            frame = build_spatial_frame(planar, aux, cmds_t, prev_act, nom_t, wsigns, clip_observations=100.0)
            hist = frame.repeat(1, 5) if hist is None else torch.cat([hist[:, 25:], frame], dim=1)
            with torch.inference_mode():
                raw_ref = policy.act_inference(hist)[0]
            prev_act = raw_ref.clamp(-100.0, 100.0).unsqueeze(0)
            ik_ref = hip_targets(torch.tensor([leg], dtype=torch.float32), robot=robot)[0]
            hip_ref = ik_ref + hip_scale * raw_ref[:4].clamp(-1.0, 1.0)
            w_ref = raw_ref[4:].clamp(-wheel_clip, wheel_clip) * wheel_scale + torch.tensor([-yaw_ff * yaw, yaw_ff * yaw])

            errs["history"] = max(errs["history"], float(np.abs(np.array(st.history) - hist[0].numpy()).max()))
            errs["actor"] = max(errs["actor"], float(np.abs(np.array(out.raw) - raw_ref.numpy()).max()))
            errs["hip_rad"] = max(errs["hip_rad"], float(np.abs(np.array(out.hip_target) - hip_ref.numpy()).max()))
            errs["wheel_rad_s"] = max(errs["wheel_rad_s"], float(np.abs(np.array(out.wheel_forward) - w_ref.numpy()).max()))

    for k, v in errs.items():
        if v >= 1e-4:
            raise ValueError(f"Adapter error too large on {k}: {v}")
    return 512, errs


def export_package(
    ckpt: Path,
    out_dir: Path,
    *,
    model_name: str = "wheelleg_v3",
    zip_path: Path | None = None,
    eval_data: dict | None = None,
    robot_spec: RobotSpec | str | Path | None = None,
    check_symmetry: bool = True,
):
    ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    ec = state.get("environment_config") or state["legged_gym_env_config"]
    rf, ctrl, cmds = ec["rainforce"], ec["control"], ec["commands"]
    contract = state["policy_action_contract"]

    robot = resolve_robot_spec(robot_spec if robot_spec is not None else ec.get("robot", "configs/wheelleg/robot.json"))
    leg_min, leg_max = (float(x) for x in cmds.get("leg_length_range", robot.leg_length_range_m))
    nom_leg = float(ec["env"].get("initial_leg_length", 0.5 * (leg_min + leg_max)))
    envelope = resolve_height_envelope(cmds)

    if robot.urdf_path.is_file() and robot.loop_constraints_path.is_file() and robot_spec is None:
        meta = robot.load_loop_metadata()
        init_pose = make_initial_pose(robot.urdf_path, meta, nom_leg, balance_initial_com=True)
        nominal_hips = [float(init_pose["joint_positions"][j]) for j in robot.active_joints[:4]]
    else:
        nominal_hips = [float(v) for v in hip_targets(torch.tensor([nom_leg], dtype=torch.float32), robot=robot)[0].tolist()]

    policy = make_policy(125, 6, "cpu", state["training_config"]["policy"], num_critic_obs=58)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    policy.eval()

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    for fname in ("drive_locks.h", "drive_locks.c", "safety.h", "safety.c", "test_safety.c"):
        shutil.copy2(DEPLOY_DIR / fname, out_dir / fname)
    shutil.copy2(DEPLOY_DIR / "safety_readme.md", out_dir / "SAFETY.md")
    for fname in ("cmd_slew.h", "cmd_slew.c", "h7_policy.h", "selftest.h", "bench_h723.c"):
        shutil.copy2(V3_TPL_DIR / fname, out_dir / fname)

    (out_dir / "drive_lock_config.h").write_text(emit_drive_lock_config_h(robot, ec, envelope))
    (out_dir / "actor.h").write_text(HEADER)
    (out_dir / "actor.c").write_text(emit_actor_c(policy, contract))
    (out_dir / "h7_policy.c").write_text(emit_h7_policy_c(robot, nominal_hips, ec))
    (out_dir / "selftest.c").write_text(emit_selftest_c(nom_leg, nominal_hips))
    (out_dir / "test_host.c").write_text(
        emit_test_host_c(
            nom_leg, leg_min, leg_max, nominal_hips, envelope,
            leg_rate=float(cmds.get("leg_length_rate", 0.01)),
            check_symmetry=check_symmetry,
        )
    )
    (out_dir / "test_slew.py").write_text(emit_test_slew_py(nom_leg, leg_min, leg_max, ec, envelope))

    frame0 = np.zeros(25, dtype=np.float32)
    frame0[5] = -1.0
    frame0[8] = nom_leg * 5.0
    inp125 = np.tile(frame0, 5).astype(np.float32)
    with torch.inference_mode():
        latent3 = policy.encode(torch.from_numpy(inp125[None]))[0].numpy()
        out6 = policy.act_inference(torch.from_numpy(inp125[None]))[0].numpy()

    (out_dir / "golden.h").write_text(
        f"/* Reference raw output of {model_name} for nominal standing WLInput (leg={nom_leg:.4g} m, hip_q=nominal). */\n"
        "static const float golden[6] = {\n    "
        + ", ".join(f"{repr(float(v))}f" for v in out6)
        + "\n};\n"
    )
    (out_dir / "input125.csv").write_text("\n".join(f"{float(v):.9g}" for v in inp125) + "\n")
    (out_dir / "output6.csv").write_text("\n".join(f"{float(v):.9g}" for v in out6) + "\n")
    ik0 = hip_targets(torch.tensor([nom_leg], dtype=torch.float32), robot=robot)[0].numpy()
    hip_t0 = ik0 + float(rf["hip_position_scale_rad"]) * np.clip(out6[:4], -1.0, 1.0)
    wheel_clip = float(rf.get("wheel_action_clip") or 100.0)
    wheel_f0 = np.clip(out6[4:], -wheel_clip, wheel_clip) * float(rf["wheel_velocity_scale_rad_s"])
    (out_dir / "example.json").write_text(
        json.dumps(
            {
                "model": model_name,
                "robot": robot.name,
                "checkpoint": str(ckpt.name),
                "checkpoint_sha256": ckpt_sha,
                "nominal_input": {
                    "gyro": [0.0, 0.0, 0.0], "pitch": 0.0, "roll": 0.0,
                    "vx_cmd": 0.0, "yaw_cmd": 0.0, "leg_cmd": nom_leg,
                    "hip_q": nominal_hips, "hip_dq": [0.0, 0.0, 0.0, 0.0],
                    "wheel_dq_filtered": [0.0, 0.0],
                },
                "encoder_latent3": [float(x) for x in latent3],
                "actor_raw6": [float(x) for x in out6],
                "hip_target_rad4": [float(x) for x in hip_t0],
                "wheel_forward_rad_s2": [float(x) for x in wheel_f0],
            },
            indent=2,
        ) + "\n"
    )

    lib_name = f"lib{model_name}.a"
    build_sh = f"""#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
flags="-std=c99 -O3 -fno-math-errno -ffp-contract=off -Wall -Wextra -Werror"
src="actor.c cmd_slew.c h7_policy.c drive_locks.c safety.c selftest.c"
gcc $flags $src test_host.c -lm -o build/check
build/check
gcc $flags safety.c test_safety.c -lm -o build/safety_test
build/safety_test
if command -v arm-none-eabi-gcc >/dev/null 2>&1; then
  for f in $src; do
    arm-none-eabi-gcc $flags -mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16 -ffunction-sections -fdata-sections -fstack-usage -c "$f" -o "build/${{f%.c}}.o"
  done
  rm -f build/{lib_name}
  arm-none-eabi-ar rcs build/{lib_name} build/{{actor,cmd_slew,h7_policy,drive_locks,safety,selftest}}.o
  arm-none-eabi-size build/{lib_name}
  test -s build/cmd_slew.su
  arm-none-eabi-ar t build/{lib_name} | grep -qx cmd_slew.o
fi
rm -f build/check build/safety_test
echo "PASS host, safety and Cortex-M7 build ({model_name})"
"""
    build_sh_path = out_dir / "build.sh"
    build_sh_path.write_text(build_sh)
    build_sh_path.chmod(0o755)

    host_samples, host_errors = verify(
        out_dir, policy, contract, wheel_radius_m=robot.wheel_radius_m, wheel_signs=robot.wheel_forward_signs
    )
    adapter_samples, adapter_errors = verify_adapter(out_dir, policy, robot, nominal_hips, ec)
    slew_out = subprocess.check_output([sys.executable, str(out_dir / "test_slew.py")], text=True).strip()
    slew_max_err = float(re.search(r"max_abs_error\s+([0-9eE.+-]+)", slew_out).group(1))
    slew_ticks = int(re.search(r"ticks\s+(\d+)", slew_out).group(1))
    build_out = subprocess.check_output(["bash", str(build_sh_path)], text=True)
    print(build_out, flush=True)

    stack_map = {}
    for su in sorted((out_dir / "build").glob("*.su")):
        for line in su.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                stack_map[parts[0].split(":")[-1]] = int(parts[1])
    arm_stack = {
        "wl_step": stack_map.get("wl_step", 0),
        "wheelleg_actor": stack_map.get("wheelleg_actor", 0),
        "wheelleg_encoder": stack_map.get("wheelleg_encoder", 0),
        "dense": stack_map.get("dense", 0),
        "call_chain_sum": (
            stack_map.get("wl_step", 0) + stack_map.get("wheelleg_actor", 0)
            + stack_map.get("wheelleg_encoder", 0) + stack_map.get("dense", 0)
        ),
        "wl_cmd_step": stack_map.get("wl_cmd_step", 0),
        "wheelleg_locks_step": stack_map.get("wheelleg_locks_step", 0),
        "wheelleg_safety_step": stack_map.get("wheelleg_safety_step", 0),
    }

    locks_cfg_dict = asdict(LOCKS_CFG)
    locks_cfg_dict.update(
        wheel_radius_m=float(robot.wheel_radius_m),
        wheel_signs=list(robot.wheel_forward_signs),
        preview_accel=float(envelope["accel_m_s2"][0]),
        preview_stop_decel=float(envelope["stop_decel_m_s2"][0]),
        preview_vx_tau_s=float(cmds.get("vx_tau_s", 0.20)),
    )
    n_params = sum(p.numel() for p in policy.encoder.parameters()) + sum(p.numel() for p in policy.actor.parameters())

    manifest = {
        "model_name": model_name,
        "robot": {
            "name": robot.name,
            "upper_m": float(robot.upper_m),
            "lower_m": float(robot.lower_m),
            "hip_span_m": float(robot.hip_span_m),
            "hip_down_m": float(robot.hip_down_m),
            "wheel_radius_m": float(robot.wheel_radius_m),
            "wheel_track_m": float(robot.wheel_track_m),
            "wheel_forward_signs": list(robot.wheel_forward_signs),
            "hip_zero_offsets_rad": list(robot.hip_zero_offsets_rad),
            "total_mass_kg": float(robot.total_mass_kg),
        },
        "checkpoint": str(ckpt.name),
        "checkpoint_sha256": ckpt_sha,
        "input_size": 125,
        "output_size": 6,
        "activation": "ELU",
        "layer_sizes": {"encoder": [125, 128, 64, 3], "actor": [28, 128, 64, 32, 6]},
        "parameters": int(n_params),
        "weight_bytes_fp32": int(n_params * 4),
        "macs_per_inference": 38400,
        "explicit_scratch_bytes": 1136,
        "frame_fields": list(SPATIAL_FRAME_FIELDS),
        "history_order": "oldest to latest (frame0=[0..24] .. frame4=[100..124])",
        "policy_action_contract": contract,
        "h7_1khz_inner_loop": {
            "dt_s": float(rf["dt"]),
            "hip_kp_nm_rad": float(ctrl["leg_kp"]),
            "hip_kd_nm_s_rad": float(ctrl["leg_kd"]),
            "hip_differential_kd_nm_s_rad": float(ctrl["leg_differential_kd"]),
            "hip_feedforward_force_n_per_leg": float(ctrl["leg_feedforward_force"]),
            "hip_action_scale_rad": float(rf["hip_position_scale_rad"]),
            "hip_kt_nm_a": float(rf["hip_kt_nm_a"]),
            "hip_iq_limit_a": float(rf["hip_iq_limit_a"]),
            "hip_iq_slew_a_s": rf.get("hip_iq_slew_a_s"),
            "hip_damping_filter_tau_s": float(rf["hip_damping_filter_s"]),
            "wheel_action_scale_rad_s": float(rf["wheel_velocity_scale_rad_s"]),
            "wheel_action_clip": rf.get("wheel_action_clip"),
            "yaw_wheel_feedforward_rad_s_per_rad_s": float(rf.get("yaw_wheel_feedforward_rad_s_per_rad_s", 0.0)),
            "wheel_velocity_kv_nm_s_rad": float(rf["wheel_velocity_kd_nm_s_rad"]),
            "wheel_torque_cap_nm": float(rf["wheel_budget_end_nm"]),
            "wheel_kt_nm_a": float(rf["wheel_kt_nm_a"]),
            "wheel_allocation": str(rf["allocation"]),
            "wheel_soft_limit_start_rad_s": rf.get("wheel_soft_limit_start_rad_s"),
            "wheel_soft_limit_end_rad_s": rf.get("wheel_soft_limit_end_rad_s"),
            "wheel_guard_rad_s": rf.get("wheel_guard_rad_s"),
            "wheel_obs_speed_filter_tau_s": float(rf["wheel_speed_filter_s"]),
            "gyro_1khz_antialias_lpf_tau_s": float(ec["sensors"].get("gyro_lpf_tau_s", 0.0)),
            "wheel_radius_m": float(robot.wheel_radius_m),
            "wheel_forward_signs": list(robot.wheel_forward_signs),
            "nominal_hips_rad": nominal_hips,
        },
        "host_compiler": "gcc -std=c99 -O3 -fno-math-errno -ffp-contract=off",
        "host_samples": host_samples,
        "host_errors": {k: float(v) for k, v in host_errors.items()},
        "adapter_samples": adapter_samples,
        "adapter_errors": {k: float(v) for k, v in adapter_errors.items()},
        "cmd_slew": {
            "ticks": slew_ticks,
            "max_abs_error": slew_max_err,
            "vx_tau_s": float(cmds.get("vx_tau_s", 0.20)),
            "leg_range_m": [leg_min, leg_max],
            "height_envelope": {k: list(v) if isinstance(v, tuple) else v for k, v in envelope.items()},
        },
        "drive_locks": locks_cfg_dict,
        "arm_stack_bytes": arm_stack,
        "simulation_only": True,
        "hardware_verified": False,
        "acceptance_summary": eval_data or {},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    sha_lines = []
    for f in sorted(out_dir.rglob("*")):
        if f.is_file() and f.name != "SHA256SUMS":
            rel = f.relative_to(out_dir).as_posix()
            sha_lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")

    if zip_path is not None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(out_dir.rglob("*")):
                arcname = f"{out_dir.name}/{f.relative_to(out_dir).as_posix()}"
                if f.is_dir():
                    zf.writestr(arcname + "/", "")
                else:
                    zf.write(f, arcname)
        zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        zip_path.with_suffix(".zip.sha256").write_text(f"{zip_sha}  {zip_path.name}\n")
        print(f"Created verified deployment archive: {zip_path} (SHA256: {zip_sha})", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export any five-bar WheelLeg V3 checkpoint to a verified FP32 C99 bundle.")
    ap.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "exports/wheelleg_v3/policy.pt")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "exports/wheelleg_v3/h7_c99")
    ap.add_argument("--zip", dest="zip_path", type=Path, default=REPO_ROOT / "exports/wheelleg_v3/wheelleg_v3_h7_fp32.zip")
    ap.add_argument("--model-name", default="wheelleg_v3")
    ap.add_argument("--robot", type=str, default=None, help="Optional robot override (name or JSON path).")
    ap.add_argument("--eval-json", type=Path, default=None)
    args = ap.parse_args(argv)
    eval_data = json.loads(args.eval_json.read_text()) if args.eval_json and args.eval_json.exists() else None
    export_package(
        args.checkpoint,
        args.output,
        model_name=args.model_name,
        zip_path=args.zip_path,
        eval_data=eval_data,
        robot_spec=args.robot,
    )


if __name__ == "__main__":
    main()
