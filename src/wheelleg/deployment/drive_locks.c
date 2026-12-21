#include "drive_locks.h"
#include <math.h>
#include <stddef.h>
#include "drive_lock_config.h"

static float clip(float v, float bound) {
    return fmaxf(-bound, fminf(bound,v));
}
static float wrap_angle(float v) {
    return atan2f(sinf(v),cosf(v));
}
static float trim(float error, float *sum, float dt, float kp, float ki,
                  float damp, float limit, float imax) {
    float trial=clip(*sum+error*dt,imax);
    float u=kp*error+ki*trial+damp;
    if (!(fabsf(u)>limit && error*u>0.f)) *sum=trial;
    return -clip(kp*error+ki*(*sum)+damp,limit);
}
void wheelleg_locks_reset(WheellegLocks *s) {
    if (s) *s=(WheellegLocks){0};
}
bool wheelleg_locks_step(WheellegLocks *s, float vx, float turn, float gyro,
        double left, double right, float dt, bool heading, bool parking,
        float roll, float pitch, float pitch_rate, float out[2]) {
    if (!s || !out) {
        if (out) out[0]=out[1]=0.f;
        wheelleg_locks_reset(s);
        return false;
    }
    if (!(dt>0.f && dt<=WL_MAX_DT) || !isfinite(vx) || !isfinite(turn) ||
        !isfinite(gyro) || !isfinite(left) || !isfinite(right) ||
        !isfinite(roll) || !isfinite(pitch) || !isfinite(pitch_rate)) {
        wheelleg_locks_reset(s);
        out[0]=out[1]=0.f;
        return false;
    }
    if (!s->initialized) s->pitch_lpf=pitch;
    s->pitch_lpf+=-expm1f(-dt/WL_PITCH_LPF_S)*(pitch-s->pitch_lpf);
    bool large_tilt=fabsf(roll)>WL_ROLL_PAUSE_RAD || fabsf(pitch)>WL_PITCH_PAUSE_RAD;
    bool disturbed=large_tilt || fabsf(pitch-s->pitch_lpf)>WL_PITCH_DELTA_RAD
                   || fabsf(pitch_rate)>WL_PITCH_RATE_PAUSE_RAD_S;
    float yaw_idt=disturbed?0.f:dt, pos_idt=yaw_idt;
    s->yaw=wrap_angle(s->yaw+gyro*dt);
    s->rate+=(1.f-expf(-dt/WL_GYRO_LPF_S))*(gyro-s->rate);
    if (s->initialized) {
        double dx=.5*WL_WHEEL_RADIUS_M*(WL_RIGHT_SIGN*(right-s->right)+WL_LEFT_SIGN*(left-s->left));
        s->distance+=dx;
        s->speed+=(1.f-expf(-dt/WL_SPEED_LPF_S))*(dx/dt-s->speed);
    }
    s->left=left; s->right=right; s->initialized=true;
    bool steering=fabsf(turn)>=WL_STEERING_THRESHOLD;
    if (steering || !heading) {
        s->heading=s->yielding=false;
        s->still=s->iy=0.f;
    }
    if (!s->heading) {
        s->ref=s->yaw;
        bool ready=!disturbed && heading && !steering;
        bool rolling=ready && fabsf(vx)>=WL_STATIC_VX_THRESHOLD && fabsf(s->rate)<WL_MOVING_RELOCK_RATE;
        s->still=(ready && fabsf(s->rate)<WL_RELOCK_RATE)?s->still+dt:0.f;
        s->moving_wait=rolling?s->moving_wait+dt:0.f;
        s->heading=s->still>=WL_RELOCK_S-1e-6f || s->moving_wait>=WL_MOVING_RELOCK_S-1e-6f;
    }
    if (s->heading) {
        bool moving=fabsf(vx)>=WL_STATIC_VX_THRESHOLD;
        float error=wrap_angle(s->yaw-s->ref);
        if (disturbed) s->iy*=expf(-dt/WL_INTEGRAL_DECAY_S);
        bool impact=fabsf(roll)>WL_IMPACT_ROLL_RAD || fabsf(gyro)>WL_IMPACT_GYRO_RAD_S;
        s->yielding=moving && fabsf(error)>WL_YIELD_THRESHOLD_RAD && impact;
        if (s->yielding) {
            s->ref=wrap_angle(s->ref+(1.f-expf(-dt/WL_FOLLOW_TAU_S))*error);
            error=0.f;
            yaw_idt=0.f;
        }
        turn=trim(error,&s->iy,yaw_idt,WL_KP,WL_KI,WL_KD*s->rate,WL_YAW_LIMIT,WL_IMAX);
    }
    if (large_tilt || !parking || fabsf(vx)>WL_ZERO_VX || steering) {
        s->parking=false;
        s->rest=s->ix=0.f;
    }
    if (!s->parking) {
        s->anchor=s->distance;
        bool ready=!disturbed && parking && fabsf(vx)<WL_ZERO_VX && !steering &&
                   fabsf(s->speed)<WL_RELOCK_SPEED && fabsf(s->rate)<WL_RELOCK_RATE;
        s->rest=ready?s->rest+dt:0.f;
        s->parking=s->rest>=WL_RELOCK_S-1e-6f;
    }
    if (s->parking)
        vx=trim(s->distance-s->anchor,&s->ix,pos_idt,WL_KPX,WL_KIX,0.f,WL_VX_LIMIT,WL_POS_IMAX);
    out[0]=vx; out[1]=turn;
    return true;
}
