#include "h7_policy.h"
#include "actor.h"
#include <string.h>
#include <math.h>

static float clip(float x, float limit) { return x > limit ? limit : (x < -limit ? -limit : x); }
static const float nominal[4] = {0.41325224715f, -0.41354773572f, -0.41354773572f, 0.41325224715f};
static const float HIP_ACTION_SCALE_RAD = 0.35f;

void wl_reset(WLPolicy *p) { if (p) memset(p, 0, sizeof(*p)); }

bool wl_soft_limit(float nm, float v, float *out) {
    if (!out) return false;
    *out = 0.f;
    if (!isfinite(nm) || !isfinite(v)) return false;
    if ((nm > 0.f && v > 0.f) || (nm < 0.f && v < 0.f))
        nm *= fmaxf(0.f, fminf(1.f, (36.0f - fabsf(v)) / 6.0f));
    *out = nm;
    return true;
}

static void ik(float length, float q[4]) {
    const float x = 0.03000972919829512f, dy = 9.74512169997499e-06f;
    const float u = 0.04999999999999978f, l = 0.10500000000000025f;
    float y = length + dy, z = length - dy;
    float a = sqrtf(x * x + y * y), b = sqrtf(x * x + z * z);
    float q1 = atan2f(y, x) + acosf(clip((a * a + u * u - l * l) / (2.f * a * u), 1.f)) - 2.356194490192345f;
    float q4 = atan2f(z, -x) - acosf(clip((b * b + u * u - l * l) / (2.f * b * u), 1.f)) - 0.7853981633974483f;
    q[0] = q[3] = q1;
    q[1] = q[2] = q4;
}

bool wl_step(WLPolicy *p, const WLInput *in, WLOutput *out) {
    if (!p || !in || !out) goto fail;
    if (!isfinite(in->pitch) || !isfinite(in->roll) || !isfinite(in->leg_cmd) ||
        in->leg_cmd < 0.085f || in->leg_cmd > 0.11f) goto fail;
    float frame[25], cp = cosf(in->pitch);
    for (int j = 0; j < 3; j++) frame[j] = in->gyro[j] * .25f;
    frame[3] = sinf(in->pitch);
    frame[4] = -sinf(in->roll) * cp;
    frame[5] = -cosf(in->roll) * cp;
    frame[6] = in->vx_cmd * 2.f;
    frame[7] = in->yaw_cmd * .25f;
    frame[8] = in->leg_cmd * 5.f;
    for (int j = 0; j < 4; j++) {
        frame[9 + j] = in->hip_q[j] - nominal[j];
        frame[13 + j] = in->hip_dq[j] * .05f;
    }
    for (int j = 0; j < 2; j++) frame[17 + j] = in->wheel_dq_filtered[j] * .05f;
    for (int j = 0; j < 6; j++) frame[19 + j] = p->previous[j];
    for (int j = 0; j < 25; j++) {
        if (!isfinite(frame[j])) goto fail;
        frame[j] = clip(frame[j], 100.f);
    }
    if (p->valid) memmove(p->history, p->history + 25, 100 * sizeof(float));
    else for (int j = 0; j < 4; j++) memcpy(p->history + j * 25, frame, sizeof(frame));
    memcpy(p->history + 100, frame, sizeof(frame));
    wheelleg_actor(p->history, out->raw);
    for (int j = 0; j < 6; j++) {
        if (!isfinite(out->raw[j])) goto fail;
        p->previous[j] = clip(out->raw[j], 100.f);
    }
    ik(in->leg_cmd, out->hip_target);
    for (int j = 0; j < 4; j++) {
        out->hip_target[j] += HIP_ACTION_SCALE_RAD * clip(out->raw[j], 1.f);
        if (!isfinite(out->hip_target[j])) goto fail;
    }
    wheelleg_wheel_targets(out->raw, in->yaw_cmd, out->wheel_forward);
    p->valid = true;
    return true;
fail:
    if (out) memset(out, 0, sizeof(*out));
    wl_reset(p);
    return false;
}
