#include "safety.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>

static void zero(const float *out) {
    for (int i=0;i<WHEELLEG_IQ_COUNT;i++) assert(out[i]==0.f);
}
int main(void) {
    WheellegSafety s={0};
    float req[6]={1.f,-1.f,.1f,.2f,.3f,-.4f}, out[6]={0};
    wheelleg_safety_reset(NULL);
    assert(!wheelleg_safety_step(NULL,true,0,0,0,0,req,out));
    zero(out);
    assert(!wheelleg_safety_step(&s,true,0,0,0,0,NULL,out));
    assert(s.mask==WHEELLEG_FAULT_NULL && s.fault);
    zero(out);
    wheelleg_safety_reset(&s);
    assert(!wheelleg_safety_step(&s,true,0,0,0,0,req,NULL));
    assert(s.fault && s.mask==WHEELLEG_FAULT_NULL);
    for (int sign=-1;sign<=1;sign+=2) {
        float a=sign*WHEELLEG_ARM_PITCH_RAD,b=sign*WHEELLEG_ARM_ROLL_RAD;
        wheelleg_safety_reset(&s);
        assert(!wheelleg_safety_step(&s,true,nextafterf(a,sign),0,0,0,req,out));
        assert(!wheelleg_safety_step(&s,true,0,nextafterf(b,sign),0,0,req,out));
        assert(!s.fault && !s.armed);
        assert(wheelleg_safety_step(&s,true,a,b,40,-40,req,out));
        for (int i=0;i<6;i++) assert(out[i]==req[i]);
        assert(wheelleg_safety_step(&s,true,.42f,-.32f,0,0,req,out));
        assert(!wheelleg_safety_step(&s,true,sign*WHEELLEG_FAULT_PITCH_RAD,0,0,0,req,out));
        assert(s.mask==WHEELLEG_FAULT_PITCH && !s.armed && s.fault);
        zero(out);
        assert(!wheelleg_safety_step(&s,false,0,0,0,0,req,out));
        assert(!wheelleg_safety_step(&s,true,0,0,0,0,req,out));
        assert(!wheelleg_safety_step(&s,true,0,sign*WHEELLEG_FAULT_ROLL_RAD,40.01f,-40.01f,req,out));
        assert(s.mask==(WHEELLEG_FAULT_PITCH|WHEELLEG_FAULT_ROLL|WHEELLEG_FAULT_LEFT|WHEELLEG_FAULT_RIGHT));
        wheelleg_safety_reset(&s);
        assert(!wheelleg_safety_step(&s,true,.4f,0,0,0,req,out));
        assert(wheelleg_safety_step(&s,true,0,0,0,0,req,out));
        assert(!wheelleg_safety_step(&s,true,0,0,sign*nextafterf(40.f,41.f),0,req,out));
        assert(s.mask==WHEELLEG_FAULT_LEFT);
        zero(out);
    }
    const float bad[]={NAN,INFINITY,-INFINITY};
    for (int i=0;i<10;i++) for (int j=0;j<3;j++) {
        float v[10]={0};
        v[i]=bad[j];
        wheelleg_safety_reset(&s);
        assert(wheelleg_safety_step(&s,true,0,0,0,0,req,out));
        assert(!wheelleg_safety_step(&s,true,v[0],v[1],v[2],v[3],v+4,out));
        assert(s.fault && (s.mask&WHEELLEG_FAULT_NONFINITE));
        zero(out);
    }
    return 0;
}
