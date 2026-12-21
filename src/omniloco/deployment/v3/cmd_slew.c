#include "cmd_slew.h"
#include "drive_lock_config.h"
#include <math.h>

static float bound(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

void wl_cmd_reset(WLCmdSlew *s) {
    if (s) *s = (WLCmdSlew){.leg = WL_LEG_NOM_M};
}

bool wl_cmd_step(WLCmdSlew *s, float vx, float yaw, float leg, bool stop_vx, float out[3]) {
    if (!s || !out || !isfinite(vx) || !isfinite(yaw) || !isfinite(leg) ||
        !isfinite(s->ramp_vx) || !isfinite(s->filtered_vx) ||
        !isfinite(s->yaw) || !isfinite(s->leg)) {
        wl_cmd_reset(s);
        if (out) { out[0] = out[1] = 0.f; out[2] = WL_LEG_NOM_M; }
        return false;
    }
    if (s->leg == 0.f) wl_cmd_reset(s);
    const float dt = .01f;

    const float leg_cur = bound(s->leg, WL_LEG_MIN_M, WL_LEG_MAX_M);
    const float leg_tgt = bound(leg, WL_LEG_MIN_M, WL_LEG_MAX_M);
    const float next_leg = bound(leg_cur + bound(leg_tgt - leg_cur, -WL_LEG_RATE_M_S * dt, WL_LEG_RATE_M_S * dt),
                                 WL_LEG_MIN_M, WL_LEG_MAX_M);
    const float eff_leg = fmaxf(leg_cur, fmaxf(next_leg, leg_tgt));

    /* Piecewise-linear robot height -> (vx_max, accel, stop_decel) safety envelope */
    const float t1 = bound((eff_leg - WL_LEG_KNOT0_M) / (WL_LEG_KNOT1_M - WL_LEG_KNOT0_M), 0.f, 1.f);
    const float t2 = bound((eff_leg - WL_LEG_KNOT1_M) / (WL_LEG_KNOT2_M - WL_LEG_KNOT1_M), 0.f, 1.f);
    const float vx_max = WL_VX_MAX_K0_M_S
        + t1 * (WL_VX_MAX_K1_M_S - WL_VX_MAX_K0_M_S)
        + t2 * (WL_VX_MAX_K2_M_S - WL_VX_MAX_K1_M_S);
    const float accel = WL_ACCEL_K0_M_S2
        + t1 * (WL_ACCEL_K1_M_S2 - WL_ACCEL_K0_M_S2)
        + t2 * (WL_ACCEL_K2_M_S2 - WL_ACCEL_K1_M_S2);
    const float stop_decel = WL_STOP_K0_M_S2
        + t1 * (WL_STOP_K1_M_S2 - WL_STOP_K0_M_S2)
        + t2 * (WL_STOP_K2_M_S2 - WL_STOP_K1_M_S2);

    vx = bound(vx, -vx_max, vx_max);
    const float cap = fmaxf(0.f, WL_YAW_CAP_MAX_RAD_S - fmaxf(fabsf(vx), fabsf(s->filtered_vx)));
    yaw = bound(yaw, -cap, cap);

    if (stop_vx) {
        s->ramp_vx = s->filtered_vx = 0.f;
    } else {
        const float dv = vx - s->ramp_vx;
        const bool is_braking = (fabsf(vx) < fabsf(s->ramp_vx) - 1.e-6f) || (vx * s->ramp_vx < 0.f);
        const float limit = (is_braking ? stop_decel : accel) * dt;
        s->ramp_vx += dv * fminf(1.f, limit / fmaxf(fabsf(dv), 1.e-12f));
        const float alpha = -expm1f(-dt / WL_PREVIEW_VX_TAU_S);
        s->filtered_vx += alpha * (s->ramp_vx - s->filtered_vx);
    }
    s->yaw += bound(yaw - s->yaw, -WL_YAW_ACCEL_RAD_S2 * dt, WL_YAW_ACCEL_RAD_S2 * dt);
    s->leg = next_leg;
    out[0] = s->filtered_vx;
    out[1] = s->yaw;
    out[2] = s->leg;
    return true;
}
