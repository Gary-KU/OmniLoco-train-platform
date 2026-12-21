#!/usr/bin/env python3
"""Reproducible CUDA tracking/release/80-second parking qualification.

Run both independent sensor-noise seeds without changing plant/controller
parameters. Simulator translation and velocity are read only for scoring.
"""
import argparse
from copy import deepcopy
from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'third_party')]

import numpy as np
import torch

from omniloco.backends import make_environment
from omniloco.learning.checkpoints import validate_model_fingerprint
from omniloco.learning.policy import make_policy
from omniloco.core.model.geometry import asset_fingerprint
from omniloco.core.rewards.motion_parking_score import MotionParkingProtocol, score_motion_parking


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def fixed_pitch_bias(env, degrees):
    """Inject a modeled IMU offset into measured samples, never a controller truth input."""
    radians = env.sensor.bias.new_tensor(degrees) * (np.pi / 180.)
    if hasattr(env, 'set_pitch_bias'):
        env.set_pitch_bias(radians)
    else:
        difference = radians - env.sensor.bias[:, 0]
        env.sensor.bias[:, 0].copy_(radians)
        env.sensor.sample[:, 0].add_(difference)
        env.sensor.queue[:, :, 0].add_(difference[:, None])
    # Rebuild the initial measured frame after offset injection. The first 7s
    # settle period also fills the complete policy history with measured data.
    env.observe(False)


def omit_unrun_hold(scores, protocol):
    if protocol.hold_s != 0.:
        return
    for score in scores:
        for key in score:
            if key.startswith('hold_') or key == 'long_hold_pass':
                score[key] = None
        score['passed'] = (score['tracking_pass'] and score['stop_displacement_pass']
                           and score['terminal_speed_pass'])


def make_evaluation(state, seed, target_speeds, *, pitch_biases_deg=(-1.5, 0., 1.5)):
    config = deepcopy(state['environment_config'])
    config['commands']['random_commands'] = False
    config['domain_randomization'] = {}
    config['friction_randomization'] = {}
    config['execution_randomization'] = {}
    config['env']['episode_length_s'] = 110.
    # Isolate the explicit pitch offsets. Preserve white sensor/encoder noise,
    # physical latency, low-pass filter, motor dynamics and all outer loops.
    config['sensors']['bias_std'] = [0.] * len(config['sensors']['bias_std'])
    config['sensors']['wheel_angle_bias_std'] = 0.
    if config['sensors'].get('schema') == 'mylegwheel_spatial_sequence_v1':
        config['sensors']['spatial_bias_std'] = [0.] * 10
    elif 'spatial_bias_std' in config['sensors']:
        config['sensors']['spatial_bias_std'] = [0.] * len(config['sensors']['spatial_bias_std'])
    spatial = config['sensors'].get('spatial')
    if spatial is not None and 'bias_std' in spatial:
        spatial['bias_std'] = [0.] * len(spatial['bias_std'])
    speeds = np.tile(np.asarray(target_speeds, dtype=float), len(pitch_biases_deg))
    biases = np.repeat(np.asarray(pitch_biases_deg, dtype=float), len(target_speeds))
    env = make_environment('mujoco_warp', config, len(speeds), seed, 'cuda:0',
                           episode_seconds=110., training=False)
    torch.manual_seed(seed)
    policy_config = deepcopy(state['training_config']['policy'])
    critic_size = getattr(env, 'num_privileged_obs', env.num_obs)
    policy = make_policy(env.num_obs, 6, env.device, policy_config, num_critic_obs=critic_size)
    policy.load_state_dict(state['model_state_dict'], strict=True)
    policy.eval()
    fixed_pitch_bias(env, biases)
    env.targets[:, :3] = 0.
    env.commands[:, :3] = 0.
    env.targets[:, 3] = env.initial_length
    env.commands[:, 3] = env.initial_length
    env.observe(False)
    return config, env, policy, speeds, biases


def evaluate_seed(state, checkpoint, seed, output, protocol, *, trace_step=None,
                  target_speeds=(.04, -.04, .08, -.08), pitch_biases_deg=(-1.5, 0., 1.5)):
    config, env, policy, speeds, biases = make_evaluation(
        state, seed, target_speeds, pitch_biases_deg=pitch_biases_deg)
    steps = round(protocol.duration_s / env.dt)
    stop_end_tick = round(protocol.stop_end_s / env.dt)
    timestamps = [0.]
    positions = [env.physics.xpos[:, env.base, :2].detach().cpu().numpy().copy()]
    world, body = env.physics.root_velocities()
    velocities = [world[:, 3:5].detach().cpu().numpy().copy()]
    forwards = [body[:, 3].detach().cpu().numpy().copy()]
    failures = [np.zeros(len(speeds), dtype=bool)]
    first_failure = np.full(len(speeds), np.nan)
    first_reason = [None] * len(speeds)
    speed_tensor = torch.as_tensor(speeds, device=env.device, dtype=env.commands.dtype)
    started = time.monotonic()
    last_report = started
    print(json.dumps(dict(event='seed_started', seed=seed, worlds=len(speeds), policy_dt_s=env.dt,
                          physics_dt_s=env.physics_dt, duration_s=protocol.duration_s)), flush=True)
    try:
        with torch.inference_mode():
            for step in range(steps):
                current_time = step * env.dt
                moving = protocol.settle_s <= current_time < protocol.release_s
                env.targets[:, 0].copy_(speed_tensor if moving else torch.zeros_like(speed_tensor))
                obs = env.get_observations()[0]
                if trace_step is None:
                    action = policy.act_inference(obs)
                else:
                    action = trace_step.before(env, policy, obs, current_time)
                _, _, _, done, info = env.step(action)
                sample_time = (step + 1) * env.dt
                if trace_step is not None:
                    trace_step.after(env, info, done, sample_time)
                balance = info['balance']
                xy = balance['position'].detach().cpu().numpy().copy()
                vxy = balance['world_linear'][:, :2].detach().cpu().numpy().copy()
                vx = balance['linear'][:, 0].detach().cpu().numpy().copy()
                failed = done.detach().cpu().numpy().astype(bool)
                finite = np.isfinite(xy).all(-1) & np.isfinite(vxy).all(-1) & np.isfinite(vx)
                failed |= ~finite
                new_failure = np.isnan(first_failure) & failed
                first_failure[new_failure] = sample_time
                reasons = {key: value.detach().cpu().numpy().astype(bool)
                           for key, value in info.get('termination_reasons', {}).items()}
                for row in np.flatnonzero(new_failure):
                    first_reason[row] = [name for name, mask in reasons.items() if mask[row]] or ['done_or_nonfinite']
                # Failed rows become permanently invalid; auto-reset samples
                # cannot make their tracking/parking metrics look successful.
                invalid_rows = ~np.isnan(first_failure) & ~new_failure
                xy[invalid_rows] = np.nan
                vxy[invalid_rows] = np.nan
                vx[invalid_rows] = np.nan
                timestamps.append(sample_time)
                positions.append(xy)
                velocities.append(vxy)
                forwards.append(vx)
                failures.append(failed)
                if step + 1 == stop_end_tick:
                    interim_scores = score_motion_parking(
                        np.asarray(timestamps), np.asarray(positions), np.asarray(velocities),
                        np.asarray(forwards), np.asarray(failures), speeds, protocol=protocol)
                    print(json.dumps(dict(
                        event='tracking_and_stop_complete', seed=seed,
                        simulated_s=sample_time,
                        results=[dict(
                            pitch_bias_deg=float(bias),
                            **{key: score[key] for key in (
                                'target_speed_m_s', 'tracking_mean_forward_speed_m_s',
                                'tracking_pass', 'stop_displacement_pass', 'terminal_speed_pass')}
                        ) for bias, score in zip(biases, interim_scores)]
                    )), flush=True)
                now = time.monotonic()
                if now - last_report >= 30. or not np.isnan(first_failure).any():
                    print(json.dumps(dict(event='progress', seed=seed, simulated_s=sample_time,
                                          wall_s=now-started, survivors=int(np.isnan(first_failure).sum()),
                                          environment_steps_per_s=(step+1)*len(speeds)/(now-started))), flush=True)
                    last_report = now
                if not np.isnan(first_failure).any():
                    break
        trace = dict(times=np.asarray(timestamps), positions_xy=np.asarray(positions),
                     world_velocities_xy=np.asarray(velocities), body_forward_speed=np.asarray(forwards),
                     failures=np.asarray(failures))
        scores = score_motion_parking(**trace, target_speeds=speeds, protocol=protocol)
        omit_unrun_hold(scores, protocol)
        for i, score in enumerate(scores):
            score.update(pitch_bias_deg=float(biases[i]), seed=seed, first_failure_reasons=first_reason[i])
        trace_path = output.with_name(output.stem + '_seed' + str(seed) + '_trace.npz')
        np.savez_compressed(trace_path, **trace, target_speeds=speeds, pitch_bias_degrees=biases)
        result = dict(seed=seed, effective_environment_config=config,
                      wall_seconds=time.monotonic()-started, simulated_seconds=timestamps[-1],
                      passed=sum(score['passed'] for score in scores), cases=len(scores), results=scores,
                      trace_file=str(trace_path), trace_sha256=sha256(trace_path),
                      gpu_physics_metadata=env.physics.metadata,
                      sensor_seed_semantics='fresh vector environment per seed; each row consumes its own draws from the seeded batch generator')
        print(json.dumps(dict(event='seed_complete', seed=seed, passed=result['passed'], cases=len(scores),
                              simulated_s=timestamps[-1], wall_s=result['wall_seconds'])), flush=True)
        return result
    finally:
        env.close()


def rescore_result(output):
    """Recompute every acceptance flag from retained traces without a GPU run."""
    result = json.loads(output.read_text())
    checkpoint = Path(result['checkpoint'])
    if checkpoint.exists() and 'training_config' not in result:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        result['training_config'] = state['training_config']
        result['training_provenance'] = state.get('balance_provenance')
        result['training_total_steps'] = state.get('total_steps')
    saved_protocol = result.get('protocol', {})
    protocol = MotionParkingProtocol(**{
        field.name: saved_protocol[field.name]
        for field in fields(MotionParkingProtocol) if field.name in saved_protocol})
    result['protocol'] = protocol.as_dict()
    for run in result['runs']:
        with np.load(run['trace_file']) as trace:
            scores = score_motion_parking(
                trace['times'], trace['positions_xy'], trace['world_velocities_xy'],
                trace['body_forward_speed'], trace['failures'], trace['target_speeds'], protocol=protocol)
            omit_unrun_hold(scores, protocol)
            for i, score in enumerate(scores):
                score.update(pitch_bias_deg=float(trace['pitch_bias_degrees'][i]), seed=run['seed'],
                             first_failure_reasons=run['results'][i].get('first_failure_reasons'))
        run['results'] = scores
        run['passed'] = sum(score['passed'] for score in scores)
    result['passed'] = sum(run['passed'] for run in result['runs'])
    result['cases'] = sum(run['cases'] for run in result['runs'])
    scorer = ROOT / 'src/omniloco/core/rewards/motion_parking_score.py'
    result['scoring_source_sha256'] = {str(scorer.relative_to(ROOT)): sha256(scorer)}
    write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 2027])
    parser.add_argument('--speeds', type=float, nargs='+', default=[.04, -.04, .08, -.08],
                        help='Signed forward target speeds in m/s')
    parser.add_argument('--stop-only', action='store_true', help='End after the 5-second stop check')
    parser.add_argument('--rescore', action='store_true', help='Recompute saved trace scores without running a simulator')
    args = parser.parse_args()
    if args.rescore:
        rescore_result(args.output)
        return
    if args.checkpoint is None:
        parser.error('--checkpoint is required unless --rescore is used')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be distinct')
    if not np.isfinite(args.speeds).all() or len(set(args.speeds)) != len(args.speeds):
        parser.error('Speeds must be finite and distinct')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    fingerprint = asset_fingerprint(state['environment_config'].get('robot'))
    validate_model_fingerprint(state, fingerprint)
    protocol = MotionParkingProtocol()
    if args.stop_only:
        protocol = replace(protocol, hold_s=0.)
    sources = sorted((ROOT / 'src' / 'omniloco').rglob('*.py'))
    sources += [Path(__file__).resolve()]
    result = dict(schema='motion_parking_qualification_v1', checkpoint=str(args.checkpoint.resolve()),
                  checkpoint_sha256=sha256(args.checkpoint), checkpoint_iteration=state.get('iter'),
                  asset_fingerprint=fingerprint, protocol=protocol.as_dict(),
                  scoring_uses_simulator_truth=True, controller_truth_feedback=False,
                  source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in sources},
                  training_environment_config=state['environment_config'],
                  training_config=state['training_config'],
                  training_policy_config=state['training_config']['policy'],
                  training_provenance=state.get('balance_provenance'),
                  training_total_steps=state.get('total_steps'),
                  requested_seeds=args.seeds, requested_speeds_m_s=args.speeds, runs=[], complete=False)
    write_json(args.output, result)
    for seed in args.seeds:
        result['runs'].append(evaluate_seed(state, args.checkpoint, seed, args.output, protocol,
                                            target_speeds=args.speeds))
        write_json(args.output, result)
    result['complete'] = True
    result['passed'] = sum(run['passed'] for run in result['runs'])
    result['cases'] = sum(run['cases'] for run in result['runs'])
    write_json(args.output, result)


if __name__ == '__main__':
    main()
