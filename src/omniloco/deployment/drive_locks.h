#ifndef WHEELLEG_DRIVE_LOCKS_H
#define WHEELLEG_DRIVE_LOCKS_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* One state per robot. Reset on cold start or invalid feedback. SI units.
 * Use calibrated positive-left body gyro Z, continuous motor encoder angles,
 * measured roll/pitch (rad) and pitch rate (rad/s). Outputs go to the command slew filter, not the motors. */
typedef struct {
    float yaw, rate, ref, iy, still, speed, ix, rest, pitch_lpf;
    float moving_wait;
    double distance, anchor, left, right;
    bool initialized, heading, parking, yielding;
} WheellegLocks;
void wheelleg_locks_reset(WheellegLocks *s);
bool wheelleg_locks_step(WheellegLocks *s, float vx, float yaw_cmd, float gyro,
    double left, double right, float dt, bool heading, bool parking,
    float roll, float pitch, float pitch_rate, float out[2]);
#ifdef __cplusplus
}
#endif
#endif
