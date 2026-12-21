#!/usr/bin/env python3
"""CUDA policy trial with selectable Warp reference or single-world MuJoCo preview."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from collections import deque
from drive_preview import HeldKeys, Playback, passive_angles, reached_tilt
import glfw
from drive_single import SingleWorld, StallGuard, approaching_wall
from copy import deepcopy
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'third_party')]

import mujoco
import numpy as np
import torch

from evaluate_motion_parking import fixed_pitch_bias
from wheelleg.core.control.drive_locks import CFG, DriveLocks
from wheelleg.core.control.commands import PreviewSlew
from wheelleg.backends import make_environment
from wheelleg.core.model.geometry import asset_fingerprint
from wheelleg.learning.checkpoints import validate_model_fingerprint
from wheelleg.learning.policy import make_policy


from wheelleg.backends.mujoco.keyboard import KeyboardCommands, KeyboardViewer

GEARS = (.25, .45, .60, .80)


def cold_start(env, control, bias, com_mm, *, reset):
    if reset:
        env.reset()
    env.execution.contract.hip_overload_ms.zero_()
    control.height = control.initial_height
    for commands in (env.targets, env.commands):
        commands[:, :3].zero_()
        commands[:, 3] = control.height
    fixed_pitch_bias(env, [bias])
    env.observe(False)
    if com_mm:
        base = env.model.body('base_link').id
        ipos = env.physics.model_views['body_ipos'].reshape(1, -1, 3)
        actual = float(ipos[0, base, 0]) - env.model_randomizer.nominal_base_ipos[0]
        if not math.isclose(actual, com_mm / 1000, abs_tol=1e-7):
            raise RuntimeError(f'CUDA COM offset mismatch: {actual * 1000} mm')
        print(f'CUDA base_link COM X {actual * 1000:+.3f} mm', flush=True)


def end_reason(info):
    flags = [key for key, mask in info['termination_reasons'].items() if bool(mask[0])]
    if bool(info['time_outs'][0]):
        flags.append('timeout')
    return ' + '.join(flags) or 'unknown'


def telemetry(info):
    # These are pre-reset simulator readings, never fed back to the policy.
    body, drive = info['balance'], info['rainforce']
    values = torch.stack((body['linear'][0, 0], body['angles'][0, 0],
                          drive['forward_wheel_substeps_rad_s'][0].abs().amax(),
                          drive['hip_overload_ms'][0].amax(),body['angles'][0,1],body['angular'][0,2]))
    vx, pitch, wheel, overload, roll, yaw = values.tolist()
    return (f'act_vx {vx:+.3f} m/s | pitch {math.degrees(pitch):+.2f} deg | '
            f'wheel_pk {wheel:.1f} rad/s | hip_ovl {overload:.0f} ms\n'
            f'roll {math.degrees(roll):+.2f} deg | act_yaw {yaw:+.2f} rad/s')


def main(*, known_wall=None, enable_locks=False):
    guard=StallGuard(False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--smooth-vx', action=argparse.BooleanOptionalAction, default=enable_locks)
    parser.add_argument('--camera-distance', type=float, default=.95 if enable_locks else .65)
    parser.add_argument('--stop-decel',type=float,help='Forward and reverse stopping deceleration in m/s^2')
    parser.add_argument('--accel', type=float, help='Forward/reverse acceleration in m/s^2 (default from policy)')
    parser.add_argument('--com-x-mm', type=float, default=0., help='Fixed base_link COM offset in mm along local X')
    parser.add_argument('--max-leg-mm', type=int, default=95, choices=range(90,111),
                        help='Keyboard leg target ceiling in mm. Above 95 is experimental.')
    parser.add_argument('--speed', type=float, default=.25)
    parser.add_argument('--coupled-yaw',action='store_true',help='3.5 rad/s^2 with |yaw| <= 1.8 - |vx|')
    parser.add_argument('--turn-speed', type=float, default=.6, help='A/D target yaw rate in rad/s')
    parser.add_argument('--reset-pitch-deg', type=float, help='Simulation pitch termination angle in degrees (keyboard default: 90)')
    parser.add_argument('--reset-roll-deg', type=float, help='Simulation roll termination angle in degrees (keyboard default: 90)')
    parser.add_argument('--pitch-bias-deg', type=float, default=0.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seconds', type=float, default=3600.)
    parser.add_argument('--check-only', action='store_true', help='Check CUDA and display poses without opening a window')
    parser.add_argument('--model', choices=['1400','1600'])
    parser.add_argument('--fps',type=int,default=100)
    parser.add_argument('--preview', choices=['native','warp'],default='warp')
    parser.add_argument('--stall-guard',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--probe-slew',type=float,help='Headless simulation-only slew probe in Nm/s')
    parser.add_argument('--hold-test', type=Path, help='CSV replay: stand 7s, hold W 5s')
    parser.add_argument('--heading-hold', action=argparse.BooleanOptionalAction, default=enable_locks)
    parser.add_argument('--parking-hold', action=argparse.BooleanOptionalAction, default=enable_locks)
    args = parser.parse_args()
    if args.hold_test:
        args.check_only=True
        args.seconds=12.
        trace=[]
    guard.enabled=args.stall_guard
    if enable_locks and args.model is not None:
        parser.error('Use drive_com12.py to select a different model')
    if args.checkpoint is None:
        args.checkpoint = (ROOT/'outputs/compare1400/model_1400.pt' if args.model=='1400'
                           else ROOT/'outputs/COM12_1600/model_1600.pt')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint missing at {args.checkpoint}. Supply --checkpoint PATH.')
    if not math.isfinite(args.camera_distance) or args.camera_distance<=0:
        parser.error('--camera-distance must be positive and finite')
    if args.accel is not None and (not math.isfinite(args.accel) or args.accel <= 0):
        parser.error('--accel must be finite and positive')
    if not math.isfinite(args.com_x_mm):
        parser.error('--com-x-mm must be finite')
    if not 15 <= args.fps <= 240:
        parser.error('fps must be 15 to 240')
    if (not all(math.isfinite(x) for x in (args.speed, args.pitch_bias_deg, args.seconds))
            or args.seconds <= 0):
        parser.error('Speed, bias and duration must be finite; duration must be positive')
    if not math.isfinite(args.turn_speed) or args.turn_speed <= 0:
        parser.error('--turn-speed must be finite and positive')
    if not 0 < args.speed <= .8:
        parser.error('speed must be in (0, 0.8]')
    print(args.checkpoint, torch.cuda.get_device_name(), flush=True)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = deepcopy(state['environment_config'])
    for axis, degrees in [('pitch', args.reset_pitch_deg), ('roll', args.reset_roll_deg)]:
        if degrees is None and not args.check_only:
            degrees = 90.0
        if degrees is not None:
            if not 0 < degrees <= 180:
                parser.error(f'--reset-{axis}-deg must be in (0, 180]')
            config[f'termination_{axis}_rad'] = math.radians(degrees)
            print(f'Preview {axis} limit {degrees:g} deg')
    if args.probe_slew is not None:
        if not args.check_only or not math.isfinite(args.probe_slew) or args.probe_slew <= 0:
            parser.error('--probe-slew requires a positive value and headless validation')
        config['rainforce']['wheel_slew_nm_s'] = args.probe_slew
        print('Simulation-only slew test', args.probe_slew, flush=True)
    validate_model_fingerprint(state, asset_fingerprint(config.get('robot')))
    config['commands']['random_commands'] = False
    for key in ('domain_randomization', 'friction_randomization', 'execution_randomization'):
        config[key] = {}
    if args.accel is not None:
        config['commands']['linear_acceleration'] = args.accel
    if args.stop_decel is not None:
        if not math.isfinite(args.stop_decel) or args.stop_decel<=0:
            parser.error('--stop-decel must be finite and positive')
        config['commands'].update(linear_stop_deceleration=args.stop_decel,
                                  reverse_stop_deceleration=args.stop_decel)
    if enable_locks:
        config['commands']['linear_stop_with_yaw']=CFG.preview_linear_stop_with_yaw
    if args.coupled_yaw:
        args.turn_speed=min(1.8,args.turn_speed)
        config['commands'].update(yaw_acceleration=3.5,yaw_speed_range=[-1.8,1.8])
    accel = config['commands']['linear_acceleration']
    if args.com_x_mm:
        dx = args.com_x_mm / 1000
        config['domain_randomization'] = {'base_com_x_range_m': [dx, dx], 'randomize_env0': True}
    print(f'W/S {args.speed:g} m/s | A/D {args.turn_speed:g} rad/s')
    print('Stop decel', config['commands'].get('linear_stop_deceleration'), 'm/s^2')
    print(f'accel={accel} m/s^2, COM X={args.com_x_mm:+g} mm', flush=True)
    config['sensors']['bias_std'] = [0.] * len(config['sensors']['bias_std'])
    config['sensors']['wheel_angle_bias_std'] = 0.
    if 'spatial_bias_std' in config['sensors']:
        config['sensors']['spatial_bias_std'] = [0.] * len(config['sensors']['spatial_bias_std'])
    env = make_environment('mujoco_warp', config, 1, args.seed, 'cuda:0',
                           episode_seconds=args.seconds + 2., training=False)
    try:
        torch.manual_seed(args.seed)
        policy = make_policy(env.num_obs, 6, env.device, state['training_config']['policy'],
                             num_critic_obs=env.num_privileged_obs)
        policy.load_state_dict(state['model_state_dict'], strict=True)
        policy.eval()
        control = KeyboardCommands(args.speed, args.turn_speed, (.085, args.max_leg_mm / 1000.), .01, .09)
        cold_start(env, control, args.pitch_bias_deg, args.com_x_mm, reset=False)
        fast=SingleWorld(env) if args.preview=='native' else None
        print('Preview',args.preview,'guard',guard.enabled,flush=True)
        if known_wall is not None:
            wheels=[env.model.body(name).id for name in env.robot.wheel_bodies]
            print('Guard includes preview-only mapped wall braking',flush=True)
        speed = args.speed
        stop = Event()
        restart = Event()
        inputs = (set(),False)
        frames_in = deque(maxlen=32)
        locks = DriveLocks(env.robot.wheel_radius_m, env.robot.wheel_forward_signs)
        env.preview_slew = PreviewSlew(CFG.preview_vx_tau_s if args.smooth_vx else 0.)
        use_locks = enable_locks or args.heading_hold or args.parking_hold
        if use_locks and env.c.get('encoder_hold'):
            raise RuntimeError('Disable built-in encoder hold before enabling drive locks')

        # Warp normally replaces the terminal pose before returning from step.
        # Defer that reset in this single interactive world until R or a tilt event.
        if not args.check_only and fast is None:
            reset_ids = env.reset_ids
            def preview_reset(ids):
                if not in_step:
                    reset_ids(ids)
            env.reset_ids = preview_reset
        in_step = False

        def fall_after_guard(target):
            # Preview only. No inference or actuator commands while the guard is latched.
            m = env.models[0]
            d = mujoco.MjData(m)
            d.qpos[:] = env.physics.qpos[0].cpu().numpy()
            d.qvel[:] = env.physics.qvel[0].cpu().numpy()
            n = round(env.dt / m.opt.timestep)
            while not stop.is_set() and not restart.is_set():
                start = time.perf_counter()
                mujoco.mj_step(m, d, nstep=n)
                if d.time <= 0 or not np.isfinite(d.qpos).all() or d.warning.number.any():
                    return False
                mujoco.mj_forward(m, d)
                pitch, roll = passive_angles(d.xmat[env.base])
                msg = (f'execution_guard | drive OFF | R reset | pitch {math.degrees(pitch):+.1f} deg'
                       f' | roll {math.degrees(roll):+.1f} deg')
                frames_in.append((start, d.qpos.copy(), target, False, msg, None))
                if reached_tilt(pitch, roll, config['termination_pitch_rad'], config['termination_roll_rad']):
                    print('Auto reset at tilt limit |', msg, flush=True)
                    restart.set()
                    return True
                stop.wait(max(0., env.dt - (time.perf_counter()-start)))
            return True

        @torch.inference_mode()
        def simulate():
            nonlocal in_step
            vx=pitch=0.
            start_step=10
            started=time.perf_counter()
            for step in range(math.ceil(args.seconds/env.dt)):
                if stop.is_set():
                    return
                start = time.perf_counter()
                keys, focus = inputs
                control.speed = speed
                if args.check_only:
                    keys = [{'UP'}, {'DOWN'}, {'LEFT'}, {'RIGHT'}, {'E'}, {'Q'}, set()][min(step//10,6)]
                    focus = True
                if args.hold_test:
                    keys={'UP'} if step>=700 else set()
                reset = restart.is_set()
                if reset:
                    restart.clear()
                    cold_start(env, control, args.pitch_bias_deg, args.com_x_mm, reset=True)
                    guard.reset()
                    locks.reset()
                    env.preview_slew.reset()
                    if fast:fast.reset()
                    started=time.perf_counter()
                    start_step=step
                    vx=pitch=0.
                target,_ = control.update(keys - {'R'} if not reset else set(),env.dt,focus)
                if args.coupled_yaw:
                    # Use both requested and current ramped speed. During braking,
                    # turning must not open up faster than the base slows down.
                    cap=1.8-max(abs(target[0]),abs(env.commands[0,0].item()))
                    target[2]=max(-cap,min(cap,target[2]))
                if known_wall is not None and guard.enabled and target[0] and not guard.latched:
                    xy=env.physics.xpos[0,wheels,:2].tolist()
                    quat=env.physics.xquat[0,env.base].tolist()
                    if approaching_wall(known_wall,xy,quat,target[0],vx,env.commands[0,0].item()):
                        guard.block(target[0])
                requested = target[0]
                if use_locks:
                    gyro,left,right = torch.cat((env.sensor.sample[0,2:3],env.wheel_sensor.sample[0])).tolist()
                    guard.update(target,locks.speed,float(env.sensor.sample[0,0]),env.dt)
                    active = not (guard.latched or reset or 'SPACE' in keys)
                    target[0],target[2] = locks.update(target[0],target[2],gyro,left,right,env.dt,
                        active and args.heading_hold, active and args.parking_hold,
                        float(env.spatial_sensor.sample[0,0]),float(env.sensor.sample[0,0]),
                        float(env.sensor.sample[0,1]))
                else:
                    guard.update(target,vx,pitch,env.dt)
                env.preview_slew.stop = guard.latched or 'SPACE' in keys or reset
                if env.preview_slew.stop:
                    target[0] = 0.
                env.targets[0] = env.targets.new_tensor(target)
                obs = env.get_observations()[0]
                action=policy.act_inference(obs)
                if fast:
                    done,info=fast.drive_step(action)
                else:
                    in_step = True
                    try:
                        _, _, _, done, info = env.step(action)
                    finally:
                        in_step = False
                vx,pitch=info['balance']['linear'][0,0].item(),info['balance']['angles'][0,0].item()
                if args.hold_test:
                    w,x,y,z=env.physics.xquat[0,env.base].tolist()
                    yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
                    b=info['balance']
                    trace.append([(step+1)*env.dt,target[0],float(env.commands[0,0]),vx,pitch,
                                  float(b['angular'][0,2]),yaw,float(b['angles'][0,1]),
                                  float(env.sensor.sample[0,2]),int(guard.latched),target[2],time.perf_counter()])
                if step==10:started=time.perf_counter()
                readings = telemetry(info) + f" | guard {'BLOCK' if guard.latched else 'on' if guard.enabled else 'off'}"
                readings += f'\nuser_vx {requested:+.2f} | tgt_vx {target[0]:+.3f} | cmd_vx {float(env.commands[0,0]):+.3f} m/s'
                if use_locks:
                    h = 'OFF' if not args.heading_hold else 'LOCK' if locks.heading else 'wait'
                    park = 'OFF' if not args.parking_hold else 'LOCK' if locks.parking else 'wait'
                    if locks.yielding:
                        h = 'FOLLOW'
                    readings += f'\nH heading {h} | P parking {park} | gyro {gyro:+.3f} | yaw trim {target[2] if locks.heading else 0.:+.3f}'
                if step>start_step:
                    readings+=f' | {(step-start_step)*env.dt/max(time.perf_counter()-started,1e-6):.2f}x'
                at_limit = not args.check_only and reached_tilt(
                    pitch, float(info['balance']['angles'][0,1]),
                    config['termination_pitch_rad'], config['termination_roll_rad'])
                if bool(done.any()) or at_limit:
                    reason = end_reason(info) if bool(done.any()) else 'tilt limit'
                    print(f'Step {step} ended: {reason} | {readings}', flush=True)
                    if args.check_only:
                        raise RuntimeError(f'episode terminated at step {step}: {reason}')
                    if at_limit and not any(k in reason for k in ('nonfinite','gpu_overflow','loop_closure')):
                        restart.set()
                        continue
                    if reason == 'execution_guard' and fall_after_guard(target):
                        continue
                    frames_in.append((time.perf_counter(), None, target, True, readings, reason))
                    while not stop.is_set() and not restart.wait(.02):
                        pass
                    continue
                if args.check_only:
                    if not np.allclose(env.targets[0].cpu().numpy(),target):
                        raise RuntimeError('command overwritten')
                else:
                    pose = env.physics.qpos[0].detach().cpu().numpy().copy()
                    frames_in.append((time.perf_counter(), pose, target, reset, readings, None))
                    stop.wait(max(0.,env.dt - (time.perf_counter()-start)))
        if args.check_only:
            t0=time.perf_counter()
            simulate()
            if args.hold_test:
                np.savetxt(args.hold_test,trace,delimiter=',',comments='',
                    header='time,tgt_vx,cmd_vx,act_vx,pitch,angular_z,yaw,roll,gyro_z,blocked,tgt_yaw,wall')
            print("Wall seconds",time.perf_counter()-t0)
            return
        model = deepcopy(env.models[0])
        display = mujoco.MjData(model)
        viewer = KeyboardViewer(model,display,fps=0)
        aliases = {'W':'UP','S':'DOWN','A':'LEFT','D':'RIGHT'}
        viewer.camera.distance = args.camera_distance
        viewer.KEYS = dict(viewer.KEYS, **{k:getattr(glfw,'KEY_'+k) for k in (*aliases,'ESCAPE')})
        title = args.checkpoint.stem+' | WASD / arrows | E/Q legs | G guard | R reset | Esc exit'
        held = HeldKeys()
        playback = Playback()
        names = {code:name for name,code in viewer.KEYS.items()}
        glfw.set_input_mode(viewer.window, glfw.STICKY_KEYS, glfw.FALSE)
        def focus_change(window, focused):
            nonlocal inputs
            if not focused:
                held.clear()
                inputs = (set(),False)
        glfw.set_window_focus_callback(viewer.window, focus_change)
        def select_gear(window, key, scancode, action, mods):
            nonlocal speed
            if action == glfw.REPEAT:
                return
            if key in names:
                held.event(names[key],action==glfw.PRESS,time.perf_counter())
            if action == glfw.PRESS and key==glfw.KEY_R:
                restart.set()
            if action == glfw.PRESS and key==glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window,True)
            if use_locks and action==glfw.PRESS and key==glfw.KEY_H:
                args.heading_hold = not args.heading_hold
            if use_locks and action==glfw.PRESS and key==glfw.KEY_P:
                args.parking_hold = not args.parking_hold
            if action == glfw.PRESS and key==glfw.KEY_G:
                guard.enabled=not guard.enabled
            if action == glfw.PRESS and glfw.KEY_1 <= key <= glfw.KEY_4:
                speed = GEARS[key - glfw.KEY_1]

        glfw.set_key_callback(viewer.window, select_gear)
        glfw.set_window_title(viewer.window,title)
        delta = np.zeros(model.nv)
        current = None
        deadline = time.perf_counter()
        frames = updates = 0
        first = None
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                worker = pool.submit(simulate)
                try:
                    while viewer.is_running() and not worker.done():
                        glfw.poll_events()
                        focus = bool(glfw.get_window_attrib(viewer.window,glfw.FOCUSED))
                        now = time.perf_counter()
                        keys = held.read(now,focus)
                        inputs = (keys | {v for k,v in aliases.items() if k in keys},focus)
                        for _ in range(len(frames_in)):
                            current = frames_in.popleft()
                            stamp, pose, target, reset, readings, reason = current
                            playback.add(stamp,pose,reset)
                            if pose is None:
                                glfw.set_window_title(viewer.window, f'Ended: {reason} | R to restart | Esc to exit')
                            else:
                                updates += 1
                                if first is None:
                                    first = now
                                if reset:
                                    glfw.set_window_title(viewer.window,title)
                        sample = playback.sample(now)
                        if sample is not None:
                            origin, end_pose, fraction = sample
                            mujoco.mj_differentiatePos(model,delta,1.,origin,end_pose)
                            display.qpos[:] = origin
                            mujoco.mj_integratePos(model,display.qpos,delta,fraction)
                            mujoco.mj_forward(model,display)
                        if current is not None:
                            hud = (f'{readings}\n1-4 max {speed:.2f} m/s | A/D max {args.turn_speed:g} rad/s | accel {accel:g} m/s^2 | '
                                   f'COM X {args.com_x_mm:+g} mm | leg target {1000*target[3]:.1f}/{args.max_leg_mm} mm')
                            if reason:
                                hud += f'\nEnded: {reason} | R to restart'
                            viewer.sync(target, hud=hud)
                            frames += 1
                        deadline = max(deadline + 1/args.fps, now)
                        time.sleep(max(0.,deadline-time.perf_counter()))
                finally:
                    stop.set()
                    worker.result()
        finally:
            viewer.close()
            if first:
                elapsed = time.perf_counter()-first
                print(f'Render {frames/elapsed:.1f} fps, pose updates {updates/elapsed:.1f}/s')
    finally:
        env.close()

if __name__ == '__main__':
    main()
