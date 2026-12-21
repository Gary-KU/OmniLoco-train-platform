#ifndef WL_H7_POLICY_H
#define WL_H7_POLICY_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* SI units, calibrated joint coordinates, no raw ADC/counts. */
typedef struct {
    float gyro[3], pitch, roll;
    float vx_cmd, yaw_cmd, leg_cmd;
    float hip_q[4], hip_dq[4], wheel_dq_filtered[2];
} WLInput;
typedef struct {float history[125], previous[6]; bool valid;} WLPolicy;
typedef struct {float raw[6], hip_target[4], wheel_forward[2];} WLOutput;
void wl_reset(WLPolicy *p);
bool wl_step(WLPolicy *p,const WLInput *in,WLOutput *out);
/* One axle, forward coordinates, after allocation. False requires inhibit. */
bool wl_soft_limit(float allocated_nm,float unfiltered_forward_rad_s,float *result_nm);
#ifdef __cplusplus
}
#endif
#endif
