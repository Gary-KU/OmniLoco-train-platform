#ifndef WL_CMD_SLEW_H
#define WL_CMD_SLEW_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Zero initialize or reset before use. Exactly one tick per 10 ms.
 * Input after drive locks, SI units. Output order vx, yaw rate, leg length.
 * stop_vx only bypasses the vx filter (Space/StallGuard). A hardware stop
 * requires a separate output inhibit and an explicit state reset. */
typedef struct { float ramp_vx, filtered_vx, yaw, leg; } WLCmdSlew;
void wl_cmd_reset(WLCmdSlew *s);
bool wl_cmd_step(WLCmdSlew *s, float vx, float yaw, float leg, bool stop_vx,
                 float out[3]);
#ifdef __cplusplus
}
#endif
#endif
