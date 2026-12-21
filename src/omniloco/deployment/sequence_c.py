"""Emit and verify the complete spatial encoder and raw action network."""
import ctypes
import hashlib
import math
from dataclasses import asdict
from omniloco.core.control.drive_locks import CFG, DriveLocks
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from omniloco.core.observations.spatial import SPATIAL_FRAME_FIELDS
from omniloco.deployment.acceptance import validate_sequence_c, write_controller_config
from omniloco.learning.policy import make_policy

HEADER = """#ifndef WHEELLEG_ACTOR_H
#define WHEELLEG_ACTOR_H
#define WHEELLEG_ACTOR_INPUTS 125
#define WHEELLEG_ACTOR_OUTPUTS 6
#ifdef __cplusplus
extern "C" {
#endif
/* Five normalized frames, oldest first. Raw actions, before clipping and feedforward. */
void wheelleg_actor(const float input[125], float output[6]);
void wheelleg_encoder(const float input[125], float latent[3]);
/* Body-forward wheel references only, before the actuator's axle signs.
 * Pass the slewed command, not the operator's raw yaw request. */
void wheelleg_wheel_targets(const float action_raw[6], float yaw, float rates[2]);
#ifdef __cplusplus
}
#endif
#endif
"""
DENSE = """
static void dense(const float *in, float *out, const float *w, const float *b,
                  int n, int m, int elu) {
    for (int i=0; i<m; ++i) {
        float v=b[i];
        for (int j=0; j<n; ++j) v+=in[j]*w[i*n+j];
        out[i]=elu && v<0.f ? expm1f(v) : v;
    }
}
"""


def network(name, module, sizes):
    arrays, calls = [], []
    for i,(n,m) in enumerate(zip(sizes,sizes[1:])):
        layer=module[2*i]
        if not isinstance(layer,torch.nn.Linear) or tuple(layer.weight.shape)!=(m,n):
            raise ValueError('Unexpected '+name+' shape')
        last=i==len(sizes)-2
        if not last and not isinstance(module[2*i+1],torch.nn.ELU):
            raise ValueError('Unsupported activation')
        for prefix,tensor in [('w',layer.weight),('b',layer.bias)]:
            if not torch.isfinite(tensor).all():
                raise ValueError('Nonfinite policy weights')
            values=[float(v).hex()+'f' for v in tensor.detach().flatten().tolist()]
            lines=[', '.join(values[j:j+8]) for j in range(0,len(values),8)]
            arrays.append(f'static const float {name}_{prefix}{i}[]={{\n'+',\n'.join(lines)+'\n};')
        src='input' if i==0 else 'tmp[%d]'%((i-1)%2)
        dst='out' if last else 'tmp[%d]'%(i%2)
        calls.append(f'    dense({src},{dst},{name}_w{i},{name}_b{i},{n},{m},{int(not last)});')
    fn='void wheelleg_encoder' if name=='encoder' else 'static void action'
    return '\n'.join(arrays+[f'{fn}(const float input[{sizes[0]}], float out[{sizes[-1]}]) {{',
        '    float tmp[2][128];',*calls,'}'])


def verify(folder, policy, contract, *, wheel_radius_m=None, wheel_signs=None):
    rng=np.random.default_rng(42)
    x=np.vstack([np.zeros((1,125)),rng.normal(size=(1024,125)),
                 rng.uniform(-5,5,(256,125))]).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        so=Path(td)/'policy.so'
        subprocess.run(['gcc','-std=c99','-O2','-ffp-contract=off','-Wall','-Wextra','-Werror',
                        '-shared','-fPIC','actor.c','drive_locks.c','-lm','-o',str(so)],cwd=folder,check=True)
        lib=ctypes.CDLL(str(so))
        ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        result={}
        with torch.inference_mode():
            for name,n,ref in [('encoder',3,policy.encode),('actor',6,policy.act_inference)]:
                func=getattr(lib,'wheelleg_'+name)
                func.argtypes=[ptr,ptr]
                func.restype=None
                y=np.empty((len(x),n),np.float32)
                for row,out in zip(x,y):
                    func(row,out)
                expected=ref(torch.from_numpy(x)).numpy()
                error=np.abs(y-expected)
                if not np.all(error<1e-4):
                    raise ValueError(f'{name} error {error.max()}')
                result[name]=float(error.max())
        rates=lib.wheelleg_wheel_targets
        rates.argtypes=[ptr,ctypes.c_float,ptr]
        rates.restype=None
        request=np.resize(np.array([0.,1.5,-1.5],dtype=np.float32),len(y))
        y[:3]=0
        y[3,4:]=[150.,-150.]
        measured=np.empty((len(y),2),np.float32)
        for action,yaw,out in zip(y,request,measured):
            rates(action,yaw,out)
        limit=contract.get('wheel_action_clip',1.)
        residual=y[:,4:] if limit is None else np.clip(y[:,4:],-limit,limit)
        ff=request*contract.get('yaw_wheel_feedforward_rad_s_per_rad_s',0.)
        desired=residual*contract['wheel_scale']+np.stack([-ff,ff],axis=1)
        diff=np.abs(measured-desired)
        if not np.all(diff<1e-4):
            raise ValueError('Invalid wheel residual or yaw feedforward')
        result['wheel_targets']=float(diff.max())
        for bad in (np.nan, np.inf, -np.inf):
            for idx in range(7):
                inp=np.ones(7,dtype=np.float32)
                inp[idx]=bad
                out=np.ones(2,dtype=np.float32)
                rates(inp[:6],inp[6],out)
                if np.any(out):
                    raise ValueError('Nonfinite input propagated to wheel targets')
        result['drive_locks']=verify_locks(
            lib,
            wheel_radius_m=CFG.wheel_radius_m if wheel_radius_m is None else float(wheel_radius_m),
            wheel_signs=CFG.wheel_signs if wheel_signs is None else tuple(float(s) for s in wheel_signs),
        )
    return len(x),result


def verify_locks(lib,*,wheel_radius_m=CFG.wheel_radius_m,wheel_signs=CFG.wheel_signs):

    f,b,d=ctypes.c_float,ctypes.c_bool,ctypes.c_double
    class State(ctypes.Structure):
        _fields_=[(key,f) for key in 'yaw rate ref iy still speed ix rest pitch_lpf moving_wait'.split()]+[
            (key,d) for key in 'distance anchor left right'.split()]+[
            ('initialized',b),('heading',b),('parking',b),('yielding',b)]
    step=lib.wheelleg_locks_step
    step.argtypes=[ctypes.POINTER(State)]+[f]*3+[d,d,f,b,b,f,f,f,ctypes.POINTER(f)]
    step.restype=b
    state=State()
    lib.wheelleg_locks_reset(ctypes.byref(state))
    ctl=DriveLocks(radius=wheel_radius_m,signs=wheel_signs)
    peak=0.
    out=(f*2)()
    for k in range(1500):
        turn=1.5 if 400<=k<680 else 0.
        a=.002*k
        params=(.45 if 160<=k<330 or 680<=k<820 else 0.,turn,turn+(.35 if 680<=k<820 else 0.)+.03*np.sin(k*.1)+(2. if 230<=k<245 else 0.),
                wheel_signs[0]*a,wheel_signs[1]*a,.01,
                k!=1100,k!=1150,.2 if 850<=k<900 else 0.,.13 if 940<=k<955 else 0.,
                -.95 if 295<=k<325 else 0.)
        expected=ctl.update(*params)
        if not step(ctypes.byref(state),*params,out) or (state.heading,state.parking,state.yielding)!=(ctl.heading,ctl.parking,ctl.yielding):
            raise ValueError('Controller state mismatch')
        peak=max(peak,max(abs(x-y) for x,y in zip(expected,out)))
    reset=lib.wheelleg_locks_reset
    reset.argtypes=[ctypes.POINTER(State)]
    reset.restype=None
    reset(None)
    reset(state)
    still=(0.,0.,0.,wheel_signs[0]*1e8,wheel_signs[1]*1e8,.01,True,True,0.,math.radians(7.5),0.)
    if step(None,*still,out) or step(state,*still,None):
        raise ValueError('Null pointer accepted')
    for _ in range(25):
        if not step(state,*still,out):
            raise ValueError('Static pitch input rejected')
    if not state.heading or not state.parking:
        raise ValueError('Static 7.5 degree pitch failed to lock')
    moved=list(still)
    moved[3]+=wheel_signs[0]*.01
    moved[4]+=wheel_signs[1]*.01
    if not step(state,*moved,out) or abs(state.distance-wheel_radius_m*.01)>1e-8:
        raise ValueError('Long-run encoder precision lost')
    for angle in (-15., 15., 7.43):
        reset(state)
        ctl.reset()
        for k in range(45):
            a=max(k-19,0)*.12 if abs(angle)>12 else 0.
            args=(0.,0.,0.,wheel_signs[0]*a,wheel_signs[1]*a,.01,True,True,0.,math.radians(angle),0.)
            expected=ctl.update(*args)
            if not step(state,*args,out) or tuple(out)!=expected or state.parking!=ctl.parking:
                raise ValueError('Tilt interlock mismatch')
            if abs(angle)>12 and (state.parking or state.ix or state.anchor!=state.distance or out[0]):
                raise ValueError('Anchor opposed recovery')
            if abs(angle)<12 and k>=14 and not state.parking:
                raise ValueError('Offset parking did not latch')
    for bad in [float('nan'),float('inf'),-float('inf')]:
        for i in (0,1,2,3,4,5,8,9,10):
            trial=list(still)
            trial[i]=bad
            step(state,*still,out)
            out[0]=out[1]=1.
            if step(state,*trial,out) or any(out) or any(getattr(state,k) for k,_ in State._fields_):
                raise ValueError('Invalid input failed to clear state or outputs')
    if peak>=1e-4:
        raise ValueError(f'Controller error {peak}')
    return peak


def lock_header():
    lines=['#ifndef WL_LOCK_CONFIG_H','#define WL_LOCK_CONFIG_H',
           '/* Generated by sequence_c.lock_header from drive_locks.CFG. */']
    values=asdict(CFG)
    values['left_sign'], values['right_sign']=values.pop('wheel_signs')
    for key,value in values.items():
        if key.endswith('_deg'):
            key=key[:-3]+'rad'
            value=math.radians(value)
        suffix='' if key=='wheel_radius_m' else 'f'
        lines.append(f'#define WL_{key.upper()} ({float(value).hex()}{suffix})')
    return '\n'.join(lines+['#endif',''])


def include_safety(folder):
    for name in ('safety.h','safety.c','test_safety.c','safety_readme.md'):
        shutil.copyfile(Path(__file__).with_name(name),folder/('README.md' if name=='safety_readme.md' else name))
    with tempfile.TemporaryDirectory() as tmp:
        binary=Path(tmp)/'check_safety'
        subprocess.run(['gcc','-std=c99','-O2','-ffp-contract=off','-Wall','-Wextra','-Werror',
                        'safety.c','test_safety.c','-lm','-o',str(binary)],cwd=folder,check=True)
        subprocess.run([str(binary)],check=True)
    return dict(arm_pitch_rad=.314159,arm_roll_rad=.174533,fault_pitch_rad=.523599,
                fault_roll_rad=.436332,wheel_limit_rad_s=40.,faults_latched=True,
                mask_bits=dict(pitch=1,roll=2,left=4,right=8,nonfinite=16,null=32),
                order=['reset on explicit request','precheck sensors with zero request',
                       'locks and slew','actor and single feedforward','external current limits',
                       'safety_step on actual requests','inhibit on false'],
                host_tests_passed=True,suspended_test='README.md — power isolated, drives inhibited')


def export_sequence(args, source, qualification):
    contract=validate_sequence_c(source)
    cfg=source['legged_gym_env_config']
    policy=make_policy(125,6,'cpu',source['training_config']['policy'],num_critic_obs=58)
    policy.load_state_dict(source['model_state_dict'],strict=True)
    policy.eval()
    dims={'encoder':[125,128,64,3],'actor':[28,128,64,32,6]}
    code=['#include "actor.h"','#include <math.h>',DENSE]
    for name,sizes in dims.items():
        code.append(network(name,getattr(policy,name),sizes))
    code.append("""void wheelleg_actor(const float input[125], float output[6]) {
    float features[28];
    for (int j=0;j<25;++j) features[j]=input[100+j];
    wheelleg_encoder(input,features+25);
    action(features,output);
}
""")
    macs=sum(a*b for widths in dims.values() for a,b in zip(widths,widths[1:]))
    count=macs+sum(sum(widths[1:]) for widths in dims.values())
    gain=contract.get('yaw_wheel_feedforward_rad_s_per_rad_s',0.)
    limit=contract.get('wheel_action_clip',1.)
    scale=float(contract['wheel_scale']).hex()+'f'
    def wheel(index):
        raw=f'action_raw[{index}]'
        if limit is None:
            return raw
        cap=float(limit).hex()+'f'
        return f'fmaxf(-{cap}, fminf({cap}, {raw}))'
    code.append(f'''void wheelleg_wheel_targets(const float action_raw[6], float yaw, float rates[2]) {{
    if (!rates) return;
    if (!action_raw || !isfinite(yaw)) {{ rates[0]=rates[1]=0.f; return; }}
    for (int j=0;j<6;++j)
        if (!isfinite(action_raw[j])) {{ rates[0]=rates[1]=0.f; return; }}
    float ff = {float(gain).hex()}f * yaw;
    rates[0] = {scale} * {wheel(4)} - ff;
    rates[1] = {scale} * {wheel(5)} + ff;
    if (!isfinite(rates[0]) || !isfinite(rates[1])) rates[0]=rates[1]=0.f;
}}
''')
    qualification.update(simulation_only=args.simulation_only,
        wheel_slew_mapping='Unverified. Do not substitute a hardware slew without independent acceptance.',
        drive_locks=dict(**asdict(CFG),order='locks -> slew -> optional vx LPF -> policy -> wheel feedforward once'))
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        (folder/'actor.h').write_text(HEADER)
        (folder/'actor.c').write_text('\n'.join(code))
        for f in ('drive_locks.c','drive_locks.h'):
            shutil.copyfile(Path(__file__).with_name(f),folder/f)
        (folder/'drive_lock_config.h').write_text(lock_header())
        if getattr(args,'safety',False):
            if not args.simulation_only or cfg['rainforce'].get('wheel_guard_rad_s')!=40.:
                raise ValueError('Expected simulation-only 40 rad/s wheel profile')
            qualification['safety']=include_safety(folder)
        samples,errors=verify(folder,policy,contract)
        manifest=dict(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            input_size=125,output_size=6,activation='ELU',layer_sizes=dims,parameters=count,
            weight_bytes_fp32=count*4,macs_per_inference=macs,explicit_scratch_bytes=(256+28)*4,
            frame_fields=SPATIAL_FRAME_FIELDS,history_order='oldest to latest',
            policy_action_contract=contract,yaw_wheel_feedforward_rad_s_per_rad_s=gain,
            host_compiler='gcc -O2 -ffp-contract=off',host_samples=samples,host_errors=errors,
            host_c_max_abs_error=max(errors.values()),stm32_latency_measured=False,**qualification)
        write_controller_config(folder,source,qualification)
        (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        folder.chmod(0o755)
        shutil.copytree(folder,args.output,dirs_exist_ok=True)
        print(json.dumps(dict(samples=samples,errors=errors,macs=macs,parameters=count,bytes=count*4)))
