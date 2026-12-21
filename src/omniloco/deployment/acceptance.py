"""Strict simulation export qualification; no hardware-safety claim."""
import hashlib
import json
from pathlib import Path

from omniloco.config import load_acceptance_config
from omniloco.core.control.rainforce import validate_checkpoint_action_contract
from omniloco.learning.checkpoints import runtime_profile_digest


def validate_feed_forward_export(state):
    """Reject a history encoder before an exporter drops its required weights."""
    policy = state.get('training_config', {}).get('policy', {})
    sensors = state.get('legged_gym_env_config', {}).get('sensors', {})
    weights = state.get('model_state_dict', {})
    if (policy.get('policy_class') == 'spatial_sequence_v1'
            or sensors.get('schema') == 'mylegwheel_spatial_sequence_v1'
            or any(name.startswith('encoder.') for name in weights)):
        raise ValueError('Sequence policy export requires both the history encoder and Actor. '
                         'This path supports feed-forward policies only; '
                         'exporting actor.* alone would omit the required velocity estimator.')


def write_controller_config(output, state, qualification):
    config = state['legged_gym_env_config']
    runtime = {k: config[k] for k in ('control', 'sensors', 'rainforce', 'execution', 'robot', 'motor_model')
               if k in config}
    contract = validate_checkpoint_action_contract(state) if 'rainforce' in config else state.get('policy_action_contract')
    runtime.update(policy_action_contract=contract,
                   initial_leg_length_m=config['env']['initial_leg_length'],
                   simulation_stage_passed=qualification['simulation_stage_passed'],
                   hardware_verified=False,
                   motor_model_note='Simulation plant assumption; not a firmware delay setting')
    if 'simulation_only' in qualification:
        runtime.update(commands=config['commands'], simulation_only=qualification['simulation_only'],
                       wheel_slew_mapping=qualification['wheel_slew_mapping'],
                       yaw_wheel_feedforward_rad_s_per_rad_s=contract.get('yaw_wheel_feedforward_rad_s_per_rad_s', 0.),
                       drive_locks=qualification['drive_locks'])
    if config.get('simulation_can_sync_delay_s') is not None:
        runtime['simulation_can_sync_delay_s'] = config['simulation_can_sync_delay_s']
        runtime['simulation_can_sync_note'] = 'Assumed simultaneous delivery of six targets; confirm against measured hardware timing'
    (Path(output) / 'controller_config.json').write_text(json.dumps(runtime, indent=2) + '\n')


def validate_export_reports(checkpoint, state, reports=()):
    """Qualify only 80s/4-env/multi-seed trials for the exact saved profile."""
    if not reports:
        return dict(simulation_stage_passed=False, hardware_verified=False)
    checkpoint_sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    digest = runtime_profile_digest(state['legged_gym_env_config'], state['asset_fingerprint'])
    thresholds = load_acceptance_config()
    seeds = set()
    rows = []
    for path in reports:
        report = json.loads(Path(path).read_text())
        if not report.get('passed') or not report.get('results'):
            raise ValueError('Acceptance report did not pass')
        for result in report['results']:
            if (result.get('checkpoint_sha256') != checkpoint_sha or
                    result.get('runtime_profile_sha256') != digest):
                raise ValueError('Acceptance report does not match saved checkpoint/runtime profile')
            envs = result.get('environments', [])
            if (result.get('backend') != 'mujoco' or not result.get('passed') or
                    result.get('failure') or result.get('guard') or
                    result.get('physical_limits_relaxed') or result.get('ideal_can_simulation_only') or
                    result.get('simulation_can_sync_delay_s') is not None or
                    result.get('wheel_guard_rad_s') != 10.0 or
                    result.get('acceptance_thresholds') != thresholds or
                    result.get('elapsed_seconds', 0) < 80.0 or len(envs) < 4 or
                    not all(e.get('passed') and e.get('continuous_scored_seconds', 0) >= 70.
                            for e in envs)):
                raise ValueError('Acceptance must meet the original 80s, 4-environment guarded MuJoCo criteria')
            seeds.add(result['seed'])
            rows.append(result)
    if len(seeds) < 2:
        raise ValueError('At least two independent acceptance seeds are required')
    return dict(simulation_stage_passed=True, hardware_verified=False,
                runtime_profile_sha256=digest, acceptance_seeds=sorted(seeds),
                acceptance_results=rows)


def validate_sequence_c(state):
    """Validate the 5 x 25, oldest-first sequence and the six raw outputs."""
    from omniloco.core.model.robot_spec import resolve_robot_spec
    cfg = state['legged_gym_env_config']
    policy = state['training_config']['policy']
    contract = validate_checkpoint_action_contract(state)
    if (cfg != state.get('environment_config', cfg) or not contract
            or contract.get('version') != 'position_velocity_v1'
            or contract.get('observation_shape') != [1, 125]
            or contract.get('observation_frame_size') != 25
            or contract.get('observation_history_frames') != 5
            or contract.get('actor_shape') != [1, 6]
            or contract.get('policy_period_s') != .01
            or cfg.get('sensors', {}).get('schema') != 'mylegwheel_spatial_sequence_v1'
            or policy.get('policy_class') != 'spatial_sequence_v1'
            or policy.get('release_signal') or policy.get('latent_dim', 3) != 3
            or cfg['control'].get('encoder_hold')):
        raise ValueError('Unsupported spatial sequence, sensor, or controller contract')
    robot = resolve_robot_spec(cfg.get('robot'))
    if tuple(robot.wheel_forward_signs) != (-1, 1) or robot.wheel_radius_m != .0325:
        raise ValueError('External controller requires matching encoder signs and radius')
    return contract
