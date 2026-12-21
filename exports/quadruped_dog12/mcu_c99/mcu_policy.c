#include "mcu_policy.h"
#include "actor.h"
#include <math.h>
#include <string.h>

static float clipf(float x, float lim) { return x > lim ? lim : (x < -lim ? -lim : x); }

static const float DEFAULT_Q[WL_MCU_NUM_JOINTS] = {0.0f, 0.78f, -1.56f, 0.0f, 0.78f, -1.56f, 0.0f, 0.78f, -1.56f, 0.0f, 0.78f, -1.56f};
static const float ACTION_SCALE[WL_MCU_NUM_JOINTS] = {0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f};
static const uint8_t IS_WHEEL[WL_MCU_NUM_JOINTS] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

void wl_mcu_reset(WLMCUPolicy *p) {
    if (p) memset(p, 0, sizeof(*p));
}

bool wl_mcu_step(WLMCUPolicy *p, const WLMCUInput *in, WLMCUOutput *out) {
    if (!p || !in || !out) goto fail;
    float frame[WL_MCU_FRAME_DIM];
    for (int i = 0; i < 3; ++i) {
        frame[i] = in->gyro[i] * 0.25f;
        frame[3 + i] = in->proj_gravity[i];
    }
    frame[6] = in->cmd[0] * 2.0f;
    frame[7] = in->cmd[1] * 2.0f;
    frame[8] = in->cmd[2] * 0.25f;
    for (int i = 0; i < WL_MCU_NUM_JOINTS; ++i) {
        frame[9 + i] = (in->joint_q[i] - DEFAULT_Q[i]) * 1.0f;
        frame[9 + WL_MCU_NUM_JOINTS + i] = in->joint_dq[i] * 0.05f;
        frame[9 + 2 * WL_MCU_NUM_JOINTS + i] = p->previous[i];
    }
    for (int i = 0; i < WL_MCU_FRAME_DIM; ++i) {
        if (!isfinite(frame[i])) goto fail;
        frame[i] = clipf(frame[i], 100.0f);
    }
    if (p->valid) {
        memmove(p->history, p->history + 45, 90 * sizeof(float));
    } else {
        for (int f = 0; f < 2; ++f) memcpy(p->history + f * 45, frame, sizeof(frame));
    }
    memcpy(p->history + 90, frame, sizeof(frame));
    wl_mcu_actor(p->history, out->raw);
    for (int i = 0; i < WL_MCU_NUM_JOINTS; ++i) {
        if (!isfinite(out->raw[i])) goto fail;
        float a = clipf(out->raw[i], 10.0f);
        p->previous[i] = a;
        out->joint_target[i] = IS_WHEEL[i] ? (a * ACTION_SCALE[i]) : (DEFAULT_Q[i] + a * ACTION_SCALE[i]);
        if (!isfinite(out->joint_target[i])) goto fail;
    }
    p->valid = true;
    return true;
fail:
    if (out) memset(out, 0, sizeof(*out));
    wl_mcu_reset(p);
    return false;
}
