#include "selftest.h"
#include <stdio.h>
#include "cmd_slew.h"
#include "h7_policy.h"
#include <assert.h>
#include <math.h>

static void check_slew_v3(void) {
    WLCmdSlew s = {0};
    float out[3];
    wl_cmd_reset(NULL);
    assert(!wl_cmd_step(NULL, 0, 0, .09f, false, out));
    assert(!wl_cmd_step(&s, 0, 0, .09f, false, NULL));

    for (int i = 0; i < 360; i++) assert(wl_cmd_step(&s, .80f, 1.8f, .110f, false, out));
    assert(fabsf(out[2] - .105f) < 1e-6f);
    assert(fabsf(out[0] - .48f) < 1e-3f);
    assert(fabsf(out[1] - (1.8f - .48f)) < 2e-3f);

    WLInput x = {.leg_cmd = out[2], .hip_q = {.41325224715f, -.41354773572f, -.41354773572f, .41325224715f}};
    WLPolicy p = {0};
    WLOutput y;
    assert(wl_step(&p, &x, &y));
    assert(fabsf(y.raw[0] + y.raw[2]) < .02f && fabsf(y.raw[1] + y.raw[3]) < .02f);
    assert(fabsf(y.raw[4] - y.raw[5]) < .03f);

    float prev_ramp = s.ramp_vx;
    assert(wl_cmd_step(&s, .02f, .05f, .105f, false, out));
    assert(fabsf((prev_ramp - s.ramp_vx) - .0032f) < 1e-6f);

    wl_cmd_reset(&s);
    for (int i = 0; i < 420; i++) assert(wl_cmd_step(&s, .65f, 0.f, .100f, false, out));
    assert(fabsf(out[2] - .100f) < 1e-6f && fabsf(out[0] - .65f) < 1e-3f);

    assert(wl_cmd_step(&s, .45f, 0, .09f, true, out));
    assert(out[0] == 0.f && s.ramp_vx == 0.f);
    for (int i = 0; i < 380; i++) assert(wl_cmd_step(&s, -.80f, -1.8f, .084f, false, out));
    assert(fabsf(out[2] - .085f) < 1e-6f && fabsf(out[0] + .70f) < 1e-3f);
    assert(!wl_cmd_step(&s, NAN, 0, .09f, false, out));
    assert(!wl_cmd_step(&s, 0, INFINITY, .09f, false, out));
    assert(!wl_cmd_step(&s, 0, 0, -INFINITY, false, out));
    s.ramp_vx = NAN;
    assert(!wl_cmd_step(&s, 0, 0, .09f, false, out));
    assert(out[0] == 0.f && out[1] == 0.f && out[2] == .09f);
}

static uint32_t tick(void) { static uint32_t n; return n++; }

int main(void) {
    check_slew_v3();
    WLTest t;
    if (!wl_selftest(&t, tick)) return 1;
    printf("Golden vector error %.9g (mock cycle counter)\n", (double)t.max_error);
    return 0;
}
