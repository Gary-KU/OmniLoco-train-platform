#include "mcu_policy.h"
#include "golden.h"
#include <math.h>

bool wl_mcu_selftest(WLMCUTest *out, uint32_t (*cycles)(void)) {
    static WLMCUPolicy state;
    static const WLMCUInput x = {
        .proj_gravity = {0.0f, 0.0f, -1.0f},
        .joint_q = {0.0f, 0.78f, -1.56f, 0.0f, 0.78f, -1.56f, 0.0f, 0.78f, -1.56f, 0.0f, 0.78f, -1.56f}
    };
    WLMCUOutput r;
    if (!out || !cycles) return false;
    *out = (WLMCUTest){0};
    uint64_t total = 0;
    for (unsigned i = 0; i <= 50; ++i) {
        wl_mcu_reset(&state);
        uint32_t t0 = cycles();
        if (!wl_mcu_step(&state, &x, &r)) return false;
        uint32_t dt = cycles() - t0;
        if (i == 0) out->first_cycles = dt;
        else {
            total += dt;
            if (dt > out->max_cycles) out->max_cycles = dt;
        }
        for (int j = 0; j < WL_MCU_NUM_JOINTS; ++j) {
            float err = fabsf(r.raw[j] - wl_mcu_golden[j]);
            if (!isfinite(err)) return false;
            if (err > out->max_error) out->max_error = err;
        }
    }
    out->mean_cycles = (uint32_t)(total / 50U);
    return out->mean_cycles > 0 && out->max_error < 1e-4f;
}
