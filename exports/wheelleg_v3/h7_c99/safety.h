#ifndef WHEELLEG_SAFETY_H
#define WHEELLEG_SAFETY_H
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
#define WHEELLEG_ARM_PITCH_RAD 0.314159f
#define WHEELLEG_ARM_ROLL_RAD 0.174533f
#define WHEELLEG_FAULT_PITCH_RAD 0.523599f
#define WHEELLEG_FAULT_ROLL_RAD 0.436332f
#define WHEELLEG_WHEEL_LIMIT_RAD_S 40.0f
#define WHEELLEG_IQ_COUNT 6
enum {
    WHEELLEG_FAULT_PITCH = 1u << 0,
    WHEELLEG_FAULT_ROLL = 1u << 1,
    WHEELLEG_FAULT_LEFT = 1u << 2,
    WHEELLEG_FAULT_RIGHT = 1u << 3,
    WHEELLEG_FAULT_NONFINITE = 1u << 4,
    WHEELLEG_FAULT_NULL = 1u << 5
};
typedef struct {
    uint32_t mask;
    bool armed;
    bool fault;
} WheellegSafety;
/* Zero initialize before first call. Reset only by explicit operator request.
 * The next enable still needs finite signals inside the arming window. */
void wheelleg_safety_reset(WheellegSafety *state);
/* Angles in rad, measured axle speeds in rad/s, iq in A. Call on every
 * control tick. False requires an independent output inhibit, also for NULL. */
bool wheelleg_safety_step(WheellegSafety *state, bool enable, float pitch,
    float roll, float left, float right, const float request[WHEELLEG_IQ_COUNT],
    float iq[WHEELLEG_IQ_COUNT]);
#ifdef __cplusplus
}
#endif
#endif
