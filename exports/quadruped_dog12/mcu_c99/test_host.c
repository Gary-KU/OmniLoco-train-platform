#include "mcu_policy.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static uint32_t mock_cycle(void) { static uint32_t c; return c++; }

int main(void) {
    WLMCUTest t;
    assert(wl_mcu_selftest(&t, mock_cycle));
    WLMCUPolicy p;
    wl_mcu_reset(&p);
    WLMCUInput bad = {0};
    bad.gyro[0] = NAN;
    WLMCUOutput out;
    assert(!wl_mcu_step(&p, &bad, &out));
    printf("Generic MCU C99 selftest PASS (max_error=%.9g)\n", (double)t.max_error);
    return 0;
}
