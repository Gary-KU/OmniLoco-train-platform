#include "safety.h"
#include <math.h>
#include <stddef.h>

void wheelleg_safety_reset(WheellegSafety *s) {
    if (s) *s=(WheellegSafety){0};
}

bool wheelleg_safety_step(WheellegSafety *s, bool enable, float pitch,
    float roll, float left, float right, const float request[WHEELLEG_IQ_COUNT],
    float iq[WHEELLEG_IQ_COUNT]) {
    uint32_t bits=0;
    if (!s || !iq || !request) bits|=WHEELLEG_FAULT_NULL;
    if (!isfinite(pitch) || !isfinite(roll) || !isfinite(left) || !isfinite(right))
        bits|=WHEELLEG_FAULT_NONFINITE;
    if (fabsf(pitch)>=WHEELLEG_FAULT_PITCH_RAD) bits|=WHEELLEG_FAULT_PITCH;
    if (fabsf(roll)>=WHEELLEG_FAULT_ROLL_RAD) bits|=WHEELLEG_FAULT_ROLL;
    if (fabsf(left)>WHEELLEG_WHEEL_LIMIT_RAD_S) bits|=WHEELLEG_FAULT_LEFT;
    if (fabsf(right)>WHEELLEG_WHEEL_LIMIT_RAD_S) bits|=WHEELLEG_FAULT_RIGHT;
    if (request) {
        for (size_t i=0;i<WHEELLEG_IQ_COUNT;++i)
            if (!isfinite(request[i])) bits|=WHEELLEG_FAULT_NONFINITE;
    }
    if (s) {
        s->mask|=bits;
        s->fault=s->fault || s->mask!=0;
        if (!enable || s->fault) s->armed=false;
        else if (fabsf(pitch)<=WHEELLEG_ARM_PITCH_RAD && fabsf(roll)<=WHEELLEG_ARM_ROLL_RAD)
            s->armed=true;
    }
    bool pass=s && s->armed;
    if (iq) {
        for (size_t i=0;i<WHEELLEG_IQ_COUNT;++i) iq[i]=pass?request[i]:0.f;
    }
    return pass;
}
