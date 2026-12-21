"""Continuous stationary acceptance on either backend; resets never add time."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from omniloco.config import load_acceptance_config
from omniloco.core.rewards.model_response import motor_model_for_trial, apply_trial_damping


def evaluate(backend,checkpoint,seconds=80.,height=.09,seed=42,num_envs=4,device='cuda:0',settle_seconds=7.,
             heading_kp=0.,trace_heading=False,prearm_gyro_seconds=0.,heading_trim_cap_nm=.003,
             pitch_rate_kd=None, match_startup_height=False, trace_forward=False, position_kp=None,
             pitch_hold=None, position_to_pitch=None, forward_drift_goal_m=None,
             hip_handover_s=None, stationary_pitch_ramp_s=None, stationary_pitch_lead_s=None,
             hip_current_tau_s=None, wheel_current_tau_s=None, leg_kd=None,
             leg_differential_kd=None, hip_damping_filter_s=None, disable_wheel_speed_stop=False,
             acceptance_config=None, ideal_can=False, can_sync_delay_s=None, policy_period_ms=None,
             viewer=False):
    if not math.isfinite(seconds) or seconds<=0 or not 0<=settle_seconds<seconds or num_envs<1 or not .08<=height<=.10:
        raise ValueError('Require positive duration/count,8–10cm height and0<=settle<duration')
    if viewer:
        raise NotImplementedError('The old CPU viewer was removed; GPU evaluation is headless')
    if can_sync_delay_s is not None and (ideal_can or not math.isfinite(can_sync_delay_s) or can_sync_delay_s<0):
        raise ValueError('Synchronized CAN delay must be finite, nonnegative and independent of --ideal-can')
    if policy_period_ms is not None and (not math.isfinite(policy_period_ms) or policy_period_ms <= 0):
        raise ValueError('Policy period must be positive and finite')
    if not math.isfinite(heading_kp) or heading_kp < 0:
        raise ValueError('Heading gain must be finite and nonnegative')
    if not math.isfinite(heading_trim_cap_nm) or not 0 < heading_trim_cap_nm <= .012:
        raise ValueError('Heading trim cap must be positive and no greater than .012 Nm')
    if pitch_rate_kd is not None and (not math.isfinite(pitch_rate_kd) or not 0 <= pitch_rate_kd <= .15):
        raise ValueError('Pitch-rate damping must be within [0, .15] Nm/(rad/s)')
    if position_kp is not None and (not math.isfinite(position_kp) or not 0 < position_kp <= 4):
        raise ValueError('Encoder position gain must be within (0, 4] 1/s')
    if pitch_hold is not None and not (0 < pitch_hold[0] <= 1 and abs(pitch_hold[1]) <= .1):
        raise ValueError('Pitch hold requires a gain in (0, 1] and target within ±.1 rad')
    if position_to_pitch is not None and (pitch_hold is None or not 0 < position_to_pitch <= 1):
        raise ValueError('Position-to-pitch requires pitch hold and a gain in (0, 1] rad/m')
    if forward_drift_goal_m is not None and (not math.isfinite(forward_drift_goal_m)
                                             or not 0<forward_drift_goal_m<=.05):
        raise ValueError('Forward drift goal must be in (0, .05]m')
    if any(v is not None and (not math.isfinite(v) or not 0<v<=2.)
           for v in (hip_handover_s,stationary_pitch_ramp_s)):
        raise ValueError('Handover duration overrides must be in (0, 2]s')
    if stationary_pitch_lead_s is not None and (not math.isfinite(stationary_pitch_lead_s)
                                                 or not 0<stationary_pitch_lead_s<=4.5):
        raise ValueError('Parked angle-feedback lead must be in (0, 4.5]s')
    if not math.isfinite(prearm_gyro_seconds) or (
            prearm_gyro_seconds != 0 and (not 1 <= prearm_gyro_seconds <= 60 or not heading_kp)):
        raise ValueError('Pre-arm capture must be absent or 1–60 seconds with positive heading gain')
    import torch
    from copy import deepcopy
    from omniloco.backends import make_environment
    from omniloco.learning.policy import make_policy, PolicyInferenceClock
    from omniloco.core.control.rainforce import validate_checkpoint_action_contract
    from omniloco.core.model.geometry import asset_fingerprint
    from omniloco.learning.checkpoints import validate_model_fingerprint, runtime_profile_digest
    state=torch.load(checkpoint,map_location=device,weights_only=False)
    config=deepcopy(state['legged_gym_env_config'])
    validate_model_fingerprint(state,asset_fingerprint(config.get('robot')))
    acceptance=load_acceptance_config(acceptance_config)
    has_rainforce='rainforce' in config and config['rainforce'] is not None
    if has_rainforce:
        contract=validate_checkpoint_action_contract(state)
        if contract is None or contract['version']!='position_velocity_v1':
            raise ValueError('Requires a position_velocity_v1 checkpoint')
        if disable_wheel_speed_stop:
            config['rainforce']['wheel_guard_rad_s']=None
        wheel_guard_rad_s=config['rainforce'].get('wheel_guard_rad_s',10.)
    else:
        exec_cfg=config.get('execution') or {}
        contract=state.get('policy_action_contract') or {'version':exec_cfg.get('action_interface')}
        if contract.get('version')!='position_velocity_v1':
            raise ValueError('Requires a position_velocity_v1 checkpoint')
        if disable_wheel_speed_stop:
            exec_cfg['wheel_guard_rad_s']=None
            config['execution']=exec_cfg
        wheel_guard_rad_s=exec_cfg.get('wheel_guard_rad_s')
    wheel_speed_stop_enabled=wheel_guard_rad_s is not None
    config['motor_model']=motor_model_for_trial(config.get('motor_model'),hip_current_tau_s,wheel_current_tau_s)
    trial_damping=apply_trial_damping(config,leg_kd,leg_differential_kd,
                                      hip_damping_filter_s if has_rainforce else None)
    if heading_kp:
        config['control']['stationary_heading_kp_nm_rad']=heading_kp
        config['control']['stationary_heading_trim_cap_nm']=heading_trim_cap_nm
    config['env']['initial_leg_length']=height
    config['commands'].update(command=[0.,0.,0.,height],random_commands=False,leg_length_range=[height,height])
    if pitch_rate_kd is not None:
        config['control']['sensor_pitch_rate_kd']=pitch_rate_kd
    if position_kp is not None:
        config['control']['encoder_hold_position_kp']=position_kp
    if pitch_hold is not None:
        config['control']['stationary_pitch_kp_nm_rad'],config['control']['stationary_pitch_target_rad']=pitch_hold
    if position_to_pitch is not None:
        config['control']['stationary_position_to_pitch_rad_m']=position_to_pitch
    if hip_handover_s is not None:
        config['control']['hip_handover_transition_s']=hip_handover_s
    if stationary_pitch_ramp_s is not None:
        config['control']['stationary_pitch_ramp_s']=stationary_pitch_ramp_s
    if stationary_pitch_lead_s is not None:
        config['control']['stationary_pitch_lead_s']=stationary_pitch_lead_s
    if match_startup_height and has_rainforce:
        config['rainforce']['hip_target_length_m']=height
    env=make_environment(backend,config,num_envs,seed,device,seconds+2)
    friction_samples=env.sampled_friction() if config.get('friction_randomization') else None
    try:
        clock=PolicyInferenceClock(env.dt,policy_period_ms)
    except ValueError:
        env.close()
        raise
    if clock.period_s!=env.dt:
        config['simulation_policy_period_s']=clock.period_s
    if ideal_can or can_sync_delay_s is not None:
        from omniloco.core.control.execution import RainForceExecution
        if not isinstance(env.execution, RainForceExecution):
            raise ValueError('Synchronized CAN comparison requires RainForce execution')
        # Only remove command delivery offsets; keep the 500 Hz command
        # rate, 1 kHz feedback sampling, slew, guards and sensor model.
        delay = 0.0 if ideal_can else can_sync_delay_s
        dt=env.execution.physics_dt
        if delay>=env.execution.contract.config.dt or not math.isclose(delay/dt,round(delay/dt),abs_tol=1e-8):
            raise ValueError('Synchronized CAN delay must be on a physics tick and below the command period')
        env.execution.can_groups = ((delay, tuple(range(6))),)
        if ideal_can:
            config['simulation_ideal_can'] = True
        else:
            config['simulation_can_sync_delay_s'] = delay
    if prearm_gyro_seconds:
        # Model an independent supported, motionless IMU capture before free
        # standing. The estimator receives samples, not the simulator's bias.
        sampler=env.sensor_sampler if backend=='isaacgym' else env.sensor
        yaw_samples=sampler.simulated_stationary_yaw_samples(round(prearm_gyro_seconds/env.dt),seed+8031)
        env.hold.calibrate_trim_heading_at_rest(yaw_samples)
    critic_size=getattr(env,'num_privileged_obs',None) or env.num_obs
    policy=make_policy(env.num_obs,6,device,state['training_config']['policy'],num_critic_obs=critic_size)
    policy.load_state_dict(state['model_state_dict']);policy.eval()
    dev=env.device
    peak=torch.zeros(num_envs,6,device=dev)
    startup_wheel_peak=peak[:,4:].clone()
    parked_wheel_peak=peak[:,4:].clone()
    parked_wheel_square=peak[:,4:].clone()
    parked_wheel_over_2=torch.zeros(num_envs,device=dev)
    first_legacy_wheel_speed_exceeded=torch.full((num_envs,),-1.,device=dev)
    torque_peak=peak.clone()
    iq_peak=torch.zeros(num_envs,3,4,device=dev)
    wire_tracking_error_peak=torch.zeros(num_envs,6,device=dev)
    iq_delta=torch.zeros(num_envs,4,device=dev)
    previous_iq=torch.zeros_like(iq_delta)
    clip_duration=torch.zeros_like(iq_delta)
    first_clip=torch.full_like(iq_delta,-1)
    drift=torch.zeros(num_envs,2,device=dev);tilt=drift.clone()
    yaw_peak=torch.zeros(num_envs,device=dev);closure=yaw_peak.clone()
    sums=torch.zeros(num_envs,4,device=dev)
    startup_ref=getattr(env,'stand_start_xy',None)
    if startup_ref is None:
        startup_ref=getattr(env,'start_xy',None)
    if startup_ref is not None:
        startup_ref=startup_ref.clone()
    startup_x_peak=torch.zeros_like(yaw_peak)
    gate_vx=None
    reference=None;samples=0;failure=False;guard=False
    terminal=None
    trace=[]
    forward_trace=[]
    total_steps=round(seconds/env.dt)
    if total_steps<1:
        env.close()
        raise ValueError('Duration must include at least one control tick')
    viewer_context=nullcontext()
    if viewer:
        import mujoco.viewer
        viewer_context=mujoco.viewer.launch_passive(env.model,env.data[0],
                                                   show_left_ui=False,show_right_ui=False)
    viewer_closed=False
    elapsed=0.
    r={}
    frame_stride=max(1,round(1/(30*env.dt)))
    with viewer_context as window, torch.inference_mode():
        if window is not None:
            with window.lock():
                window.cam.lookat[:]=env.data[0].xpos[env.base]
                window.cam.distance=.65
                window.cam.azimuth=135
                window.cam.elevation=-20
            window.sync()
        started=time.monotonic()
        for step in range(total_steps):
            if window is not None and not window.is_running():
                viewer_closed=True
                break
            _,_,_,done,info=clock.step(env,policy)
            d=info['balance'];r=info['rainforce']
            if startup_ref is None:
                startup_ref=d['position'].clone()
            startup_x_peak=torch.maximum(startup_x_peak,(d['position'][:,0]-startup_ref[:,0]).abs())
            peak=torch.maximum(peak,d['speed_peak'])
            torque_peak=torch.maximum(torque_peak,info.get('pre_reset_peak_abs_torques',d['torque_peak']))
            zeros4=torch.zeros(num_envs,4,device=dev)
            zeros6=torch.zeros(num_envs,6,device=dev)
            for i,key in enumerate(['hip_iq_requested_a','hip_iq_target_a','simulated_iq_feedback_a']):
                iq_peak[:,i]=torch.maximum(iq_peak[:,i],r.get(key,zeros6)[:,:4].abs())
            if 'wire_iq_target_a' in r and 'simulated_iq_feedback_a' in r:
                wire_tracking_error_peak=torch.maximum(wire_tracking_error_peak,
                    (r['wire_iq_target_a']-r['simulated_iq_feedback_a']).abs())
            hip_target_iq=r.get('hip_iq_target_a',zeros4)
            iq_delta=torch.maximum(iq_delta,(hip_target_iq-previous_iq).abs())
            previous_iq=hip_target_iq.clone()
            clipped=r.get('hip_iq_clipped_a',zeros4).abs()>=acceptance['hip_iq_limit_a']-2e-6
            clip_duration+=clipped.float()*env.dt
            first_clip=torch.where(clipped&(first_clip<0),torch.full_like(first_clip,step*env.dt),first_clip)
            guard=guard or bool((r['guard_mask']!=0).any())
            elapsed=(step+1)*env.dt
            wheel_peak_step=d['speed_peak'][:,4:].abs()
            if elapsed<settle_seconds:
                startup_wheel_peak=torch.maximum(startup_wheel_peak,wheel_peak_step)
            else:
                parked_wheel_peak=torch.maximum(parked_wheel_peak,wheel_peak_step)
                parked_wheel_square+=wheel_peak_step.square()
                parked_wheel_over_2+=(wheel_peak_step.amax(-1)>2.).float()
            above_legacy_speed=d['speed_peak'][:,4:].amax(-1)>=10.
            first_legacy_wheel_speed_exceeded=torch.where(
                above_legacy_speed & (first_legacy_wheel_speed_exceeded<0),
                torch.full_like(first_legacy_wheel_speed_exceeded,elapsed),
                first_legacy_wheel_speed_exceeded)
            if trace_forward and (step + 1) % round(.025 / env.dt) == 0:
                forward_trace.append(dict(seconds=elapsed,x_m=d['position'][:,0].tolist(),
                    vx_m_s=d['linear'][:,0].tolist(),pitch_rad=d['angles'][:,0].tolist(),
                    pitch_rate_rad_s=d['angular'][:,1].tolist(),leg_m=d['legs'].mean(-1).tolist(),
                    wheel_target_mean_rad_s=r['wheel_target_forward_rad_s'].mean(-1).tolist(),
                    wheel_common_nm=r['allocated_common_nm'].tolist(),
                    pitch_correction_nm=r['pitch_correction_nm'].tolist(),
                    hip_ik_length_target_m=r['hip_ik_length_target_m'].tolist(),
                    stationary_pitch_blend=r['stationary_pitch_blend'].tolist(),
                    stationary_pitch_angle_blend=r['stationary_pitch_angle_blend'].tolist(),
                    encoder_position_error_m=(env.hold.odometry.distance-env.hold.position_reference).tolist()))
            if trace_heading and (step + 1) % round(1 / env.dt) == 0:
                trace.append(dict(seconds=elapsed,yaw_rad=d['yaw'].tolist(),
                    estimated_heading_error_rad=env.hold.heading_error_rad().tolist(),
                    allocated_diff_nm=r['allocated_diff_nm'].tolist(),
                    trim_request_nm=r.get('stationary_heading_trim_request_nm',torch.zeros_like(yaw_peak)).tolist()))
            if elapsed>=settle_seconds:
                if reference is None:
                    reference=(d['position'].clone(),d['yaw'].clone())
                    gate_vx=d['linear'][:,0].clone()
                drift=torch.maximum(drift,(d['position']-reference[0]).abs())
                tilt=torch.maximum(tilt,d['angles'].abs())
                yaw=d['yaw']-reference[1]
                yaw_peak=torch.maximum(yaw_peak,torch.atan2(torch.sin(yaw),torch.cos(yaw)).abs())
                closure=torch.maximum(closure,d['loop_error'])
                sums[:,:2]+=d['linear'][:,:2].square()
                sums[:,2]+=d['angular'][:,2].square()
                sums[:,3]+=(d['legs']-height).square().mean(-1)
                samples+=1
            if window is not None and ((step+1)%frame_stride==0 or step+1==total_steps or bool(done.any())):
                window.sync()
                time.sleep(max(0.,elapsed-(time.monotonic()-started)))
            if bool(done.any()):
                failure=True
                terminal=dict(environments=done.nonzero().flatten().tolist(),
                    guard_masks=r['guard_mask'].tolist(),
                    reasons={name: mask.nonzero().flatten().tolist()
                             for name,mask in info.get('termination_reasons',{}).items()
                             if bool(mask.any())})
                break
            if step and step%5000==0:
                print('acceptance',backend,height,seed,'elapsed',round(elapsed,1),flush=True)
    rms=(sums/max(samples,1)).sqrt()
    # Inclusive endpoint samples do not add an extra control interval.
    window=max(0.,elapsed-settle_seconds) if samples else 0.
    per_env=(
        (drift.amax(-1)<=acceptance['drift_xy_max_m'])
        & (tilt.amax(-1)<=acceptance['tilt_max_rad'])
        & (yaw_peak<=acceptance['heading_max_rad'])
        & (closure<=acceptance['closure_max_m'])
    )
    per_env&=(
        (rms[:,:2].amax(-1)<=acceptance['vel_xy_rms_max_m_s'])
        & (rms[:,2]<=acceptance['yaw_rate_rms_max_rad_s'])
        & (rms[:,3]<=acceptance['leg_length_rms_max_m'])
    )
    if wheel_speed_stop_enabled:
        per_env&=peak[:,4:].amax(-1)<wheel_guard_rad_s
    if has_rainforce:
        per_env&=iq_peak[:,2].amax(-1)<=acceptance['hip_iq_limit_a']
    min_scored_s=float(acceptance['min_scored_seconds'])
    hip_overload_ms=r.get('hip_overload_ms',torch.zeros(num_envs,4,device=dev))
    rows=[]
    for i in range(num_envs):
        rows.append(dict(environment=i,passed=bool(per_env[i]) and window>=min_scored_s and not failure and not guard and not viewer_closed,
            continuous_scored_seconds=window,drift_xy_peak_m=drift[i].tolist(),pitch_roll_peak_rad=tilt[i].tolist(),
            max_forward_displacement_from_startup_m=float(startup_x_peak[i]),
            forward_velocity_at_scoring_start_m_s=float(gate_vx[i]) if gate_vx is not None else None,
            heading_peak_rad=float(yaw_peak[i]),loop_error_peak_m=float(closure[i]),
            vx_vy_yaw_leg_rms=rms[i].tolist(),joint_speed_peak_rad_s=peak[i].tolist(),
            startup_wheel_speed_peak_rad_s=startup_wheel_peak[i].tolist(),
            parked_wheel_speed_peak_rad_s=parked_wheel_peak[i].tolist() if samples else None,
            parked_wheel_interval_peak_rms_rad_s=(parked_wheel_square[i]/max(samples,1)).sqrt().tolist() if samples else None,
            parked_wheel_over_2_rad_s_fraction=float(parked_wheel_over_2[i]/samples) if samples else None,
            exceeded_original_wheel_speed_threshold=bool(first_legacy_wheel_speed_exceeded[i]>=0),
            first_original_wheel_speed_exceeded_s=(float(first_legacy_wheel_speed_exceeded[i])
                if first_legacy_wheel_speed_exceeded[i]>=0 else None),
            joint_torque_peak_nm=torque_peak[i].tolist(),
            hip_iq_request_target_feedback_peak_a=iq_peak[i].tolist(),hip_iq_target_delta_peak_a=iq_delta[i].tolist(),
            wire_iq_tracking_error_peak_a=wire_tracking_error_peak[i].tolist(),
            hip_first_clip_s=first_clip[i].tolist(),hip_clip_duration_s=clip_duration[i].tolist(),
            hip_cumulative_peak_budget_ms=hip_overload_ms[i].tolist()))
        if forward_drift_goal_m is not None:
            rows[-1]['passed_forward_drift_goal']=(rows[-1]['passed'] and
                                                   rows[-1]['drift_xy_peak_m'][0]<=forward_drift_goal_m)
    result=dict(backend=backend,checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        runtime_profile_sha256=runtime_profile_digest(config,state['asset_fingerprint']),
        height_m=height,seed=seed,requested_seconds=seconds,elapsed_seconds=elapsed,settle_seconds=settle_seconds,
        failure=failure,guard=guard,terminal=terminal,passed=all(r['passed'] for r in rows),environments=rows,
        wall_seconds=time.monotonic()-started,physical_limits_relaxed=not wheel_speed_stop_enabled,
        wheel_guard_rad_s=wheel_guard_rad_s,wheel_speed_stop_enabled=wheel_speed_stop_enabled,
        control_period_s=env.dt,policy_period_s=clock.period_s,policy_inference_calls=clock.inference_calls,
        max_policy_latch_delay_s=clock.max_latch_delay_s,
        hardware_verified=False, ideal_can_simulation_only=ideal_can,
        simulation_can_sync_delay_s=can_sync_delay_s,
        saved_simulation_can_sync_delay_s=state['legged_gym_env_config'].get('simulation_can_sync_delay_s'),
        stationary_heading_kp_nm_rad=config['control'].get('stationary_heading_kp_nm_rad',0.),
        stationary_heading_trim_cap_nm=config['control'].get('stationary_heading_trim_cap_nm',.003),
        simulated_prearm_gyro_seconds=prearm_gyro_seconds,
        sensor_pitch_rate_kd=config['control']['sensor_pitch_rate_kd'],
        encoder_hold_position_kp=config['control']['encoder_hold_position_kp'],
        stationary_pitch_hold=([config['control']['stationary_pitch_kp_nm_rad'],
                                config['control']['stationary_pitch_target_rad']]
                               if config['control'].get('stationary_pitch_kp_nm_rad') else None),
        stationary_position_to_pitch_rad_m=config['control'].get('stationary_position_to_pitch_rad_m',0.),
        hip_handover_transition_s=config['control'].get('hip_handover_transition_s',0.),
        stationary_pitch_ramp_s=config['control'].get('stationary_pitch_ramp_s',0.),
        stationary_pitch_lead_s=config['control'].get('stationary_pitch_lead_s',0.),
        startup_balance=config['control'].get('startup_balance'),
        startup_response_profile=config.get('startup_response_profile'),
        startup_leg_target_m=(config['rainforce']['hip_target_length_m'] if has_rainforce else height),
        acceptance_thresholds=acceptance,
        motor_model=config['motor_model'],
        motor_model_override=hip_current_tau_s is not None or wheel_current_tau_s is not None,
        trial_damping_overrides=trial_damping,
        hip_damping_profile={
            'leg_kd': config['control']['leg_kd'],
            'leg_differential_kd': config['control']['leg_differential_kd'],
            'hip_damping_filter_s': (config['rainforce']['hip_damping_filter_s'] if has_rainforce else 0.0),
        },
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in [
            'src/omniloco/core/control/execution.py','src/omniloco/core/control/rainforce.py',
            'src/omniloco/core/control/encoder_hold.py','src/omniloco/core/model/current_loop.py',
            'src/omniloco/core/rewards/model_response.py']},
        limitations=['Simulation only; current-loop time constants are assumptions pending high-frequency calibration.',
                    'Isaac Gym uses compliant loop closure; MuJoCo uses native constraint equations.'])
    if viewer:
        result['viewer_closed_early']=viewer_closed
    if friction_samples is not None:
        result['friction_randomization']=config['friction_randomization']
        result['friction_samples']=friction_samples
    if prearm_gyro_seconds:
        result['limitations'].append('Assumes separate supported, motionless IMU pre-arm capture with the same bias as the trial; no fixture during the scored run.')
    if not wheel_speed_stop_enabled:
        result['limitations'].append('Simulation-only: absolute wheel overspeed stop disabled; original 10 rad/s crossings remain diagnostic. This does not qualify for firmware deployment.')
    if trace_heading:
        result['heading_trace']=trace
    if trace_forward:
        result['forward_trace']=forward_trace
    if forward_drift_goal_m is not None:
        result['forward_drift_goal_m']=forward_drift_goal_m
        result['passed_forward_drift_goal']=all(r['passed_forward_drift_goal'] for r in rows)
    env.close()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['isaacgym','mujoco','mujoco_warp'],required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--device')
    p.add_argument('--seconds',type=float,default=80.)
    p.add_argument('--heights',type=float,nargs='+',default=[.09])
    p.add_argument('--seeds',type=int,nargs='+',default=[17,42])
    p.add_argument('--num-envs',type=int,default=4)
    p.add_argument('--viewer',action='store_true',help='Show the first environment in a MuJoCo window')
    p.add_argument('--settle-seconds',type=float,default=7.)
    p.add_argument('--heading-kp',type=float,default=0.,help='Experimental parked heading trim; Nm per radian')
    p.add_argument('--heading-trim-cap',type=float,default=.003,help='Limit experimental trim (Nm); within existing differential cap')
    p.add_argument('--trace-heading',action='store_true',help='Log estimator, simulated heading and differential allocation at 1Hz')
    p.add_argument('--trace-forward',action='store_true',help='Log fore/aft motion and controller commands at ~40Hz')
    p.add_argument('--pitch-rate-kd',type=float,help='Experimental common-wheel pitch-rate damping override')
    p.add_argument('--position-kp',type=float,help='Experimental encoder parking position gain (1/s)')
    p.add_argument('--pitch-hold',type=float,nargs=2,metavar=('KP','TARGET_RAD'),
                   help='Experimental bounded direct parked pitch correction')
    p.add_argument('--position-to-pitch',type=float,help='Experimental parked position-to-pitch gain (rad/m)')
    p.add_argument('--hip-handover-s',type=float,help='Smooth the leg length command over the last part of hip takeover')
    p.add_argument('--stationary-pitch-ramp-s',type=float,help='Smooth the parked pitch correction after hip takeover')
    p.add_argument('--stationary-pitch-lead-s',type=float,help='Lead the angle-only trim, not position feedback')
    p.add_argument('--forward-drift-goal-m',type=float,help='Optional extra fore/aft drift goal; retain standard checks')
    p.add_argument('--match-startup-height',action='store_true',help='Use the requested standing height during hip takeover too')
    p.add_argument('--prearm-gyro-seconds',type=float,default=0.,
                   help='Model a separate stationary IMU capture before free standing (0 disables)')
    p.add_argument('--hip-current-tau-s',type=float,
                   help='Trial-only first-order Iq tracking time constant in seconds; 0 is ideal')
    p.add_argument('--wheel-current-tau-s',type=float,
                   help='Trial-only first-order Iq tracking time constant in seconds; 0 is ideal')
    p.add_argument('--ideal-can',action='store_true',
                   help='Simulation-only: remove CAN command delivery offsets, retain sampling rates and guards')
    p.add_argument('--can-sync-delay-s',type=float,
                   help='Simulation-only: all six commands become active together after this sub-period delay')
    p.add_argument('--policy-period-ms',type=float,
                   help='Simulation-only: independent Actor period in ms; latch actions on control ticks')
    p.add_argument('--leg-kd',type=float,help='Simulation-only hip PD damping override')
    p.add_argument('--leg-differential-kd',type=float,help='Simulation-only differential hip damping override')
    p.add_argument('--hip-damping-filter-s',type=float,help='Simulation-only hip velocity-filter time constant')
    p.add_argument('--disable-wheel-speed-stop',action='store_true',
                   help='Simulation-only: omit the absolute wheel overspeed stop; retain current/torque and physical failure checks')
    p.add_argument('--acceptance-config',type=Path,help='Optional acceptance threshold JSON (default: configs/common/acceptance.json)')
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if a.viewer and (a.backend!='mujoco' or len(a.heights)!=1 or len(a.seeds)!=1):
        p.error('--viewer requires MuJoCo, one height and one seed')
    if a.backend=='isaacgym':import isaacgym
    import torch
    torch.set_num_threads(1)
    results=[]
    for height in a.heights:
        for seed in a.seeds:
            r=evaluate(a.backend,a.checkpoint,a.seconds,height,seed,a.num_envs,
                a.device or 'cuda:0',a.settle_seconds,
                a.heading_kp,a.trace_heading,a.prearm_gyro_seconds,a.heading_trim_cap,
                a.pitch_rate_kd,a.match_startup_height,a.trace_forward,a.position_kp,a.pitch_hold,a.position_to_pitch,
                a.forward_drift_goal_m,a.hip_handover_s,a.stationary_pitch_ramp_s,a.stationary_pitch_lead_s,
                a.hip_current_tau_s,a.wheel_current_tau_s,a.leg_kd,a.leg_differential_kd,a.hip_damping_filter_s,
                a.disable_wheel_speed_stop,acceptance_config=a.acceptance_config,ideal_can=a.ideal_can,
                can_sync_delay_s=a.can_sync_delay_s,policy_period_ms=a.policy_period_ms,viewer=a.viewer)
            results.append(r)
            a.report.parent.mkdir(parents=True,exist_ok=True)
            summary=dict(passed=all(v['passed'] for v in results),results=results)
            if a.forward_drift_goal_m is not None:
                summary['passed_forward_drift_goal']=all(v['passed_forward_drift_goal'] for v in results)
            a.report.write_text(json.dumps(summary,indent=2)+'\n')
            print('acceptance_result',a.backend,height,seed,r['elapsed_seconds'],r['passed'],flush=True)


if __name__=='__main__':main()
