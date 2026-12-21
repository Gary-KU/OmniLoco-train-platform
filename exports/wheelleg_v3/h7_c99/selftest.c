#include "selftest.h"
#include "h7_policy.h"
#include "golden.h"
#include <math.h>
/* Non-reentrant, isolated dummy input. No motor, CAN or production state access. */
bool wl_selftest(WLTest *out,uint32_t (*cycles)(void)){
    static WLPolicy state;
    static const WLInput x={.leg_cmd=0.09f,.hip_q={0.41325224715f, -0.41354773572f, -0.41354773572f, 0.41325224715f}};
    WLOutput r;
    if(!out||!cycles)return false;
    *out=(WLTest){0};
    uint64_t total=0;
    for(unsigned i=0;i<=100;i++){
        wl_reset(&state);
        uint32_t t=cycles();
        if(!wl_step(&state,&x,&r))return false;
        uint32_t elapsed=cycles()-t;
        if(i==0)out->first_cycles=elapsed;
        else{
            total+=elapsed;
            if(elapsed>out->max_cycles)out->max_cycles=elapsed;
        }
        for(int j=0;j<6;j++){
            float error=fabsf(r.raw[j]-golden[j]);
            if(!isfinite(error))return false;
            if(error>out->max_error)out->max_error=error;
        }
    }
    out->mean_cycles=(uint32_t)(total/100);
    return out->mean_cycles>0 && out->max_error<1e-4f;
}
