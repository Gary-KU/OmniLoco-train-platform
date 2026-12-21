"""Short CUDA integration checks, independent of control-effect acceptance."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch


def record_step_checks(checks, env, obs, reward, info):
    """Keep failures across autoresets; a later healthy step cannot erase them."""
    import torch
    finite = bool(torch.isfinite(env.physics.qpos).all()
        and torch.isfinite(env.physics.qvel).all() and torch.isfinite(obs).all()
        and torch.isfinite(reward).all())
    checks['finite_state_and_reward'] = checks.get('finite_state_and_reward', True) and finite
    checks['no_gpu_overflow'] = (checks.get('no_gpu_overflow', True)
        and not bool(info['gpu_physics']['overflow'].any()))
    checks['no_invalid_simulation_steps'] = (checks.get('no_invalid_simulation_steps', True)
        and not bool(info['simulation_invalid'].any()))


def check(config=None):
    import mujoco
    import torch
    from wheelleg.backends import make_environment
    from wheelleg.config import standing_config

    cfg = deepcopy(config) if config is not None else standing_config(.09)
    if config is None:
        cfg['control']['decimation'] = 20
        cfg['rainforce']['wheel_guard_rad_s'] = None
    checks = {}

    def forbidden(*args, **kwargs):
        raise AssertionError('CPU MuJoCo physics entry invoked during CUDA check')

    with patch.object(mujoco, 'mj_step', forbidden), patch.object(mujoco, 'mj_forward', forbidden):
        coverage = cfg.get('commands', {}).get('scenario_coverage')
        episode_seconds = float(cfg['env']['episode_length_s']) if coverage else 2.
        env = make_environment('mujoco_warp', cfg, 2, 42, 'cuda:0', episode_seconds)
        try:
            action = torch.tensor([[.02, -.02, .01, -.01, .1, .1]], device=env.device).repeat(2, 1)
            for _ in range(12):
                obs, _, reward, done, info = env.step(action)
                record_step_checks(checks, env, obs, reward, info)
            torch.cuda.synchronize()
            checks['physics_and_actor_buffers_cuda'] = bool(
                env.physics.qpos.is_cuda and env.physics.qvel.is_cuda and obs.is_cuda)
            spatial = cfg['sensors'].get('schema') == 'mylegwheel_spatial_sequence_v1'
            expected_obs = 125 if spatial else 132
            checks['versioned_float32_actor_inputs'] = obs.shape == (2, expected_obs) and obs.dtype == torch.float32
            if spatial:
                privileged = env.get_observations()[1]
                checks['separate_privileged_critic_inputs'] = (
                    privileged.shape == (2, env.num_privileged_obs)
                    and privileged.is_cuda and bool(torch.isfinite(privileged).all()))
                checks['five_frame_spatial_history'] = env.history.shape == (2, 5, 25)
                checks['spatial_measurements_share_feedback_and_delay_clocks'] = (
                    env.spatial_sensor.sample_period_s == env.sensor.sample_period_s
                    and env.spatial_sensor.delay_samples == env.sensor.delay_samples)
                checks['sampled_models_reach_cuda_buffers'] = all(
                    torch.allclose(env.physics.model_views[name][i], torch.as_tensor(
                        getattr(model, name), device=env.device,
                        dtype=env.physics.model_views[name].dtype))
                    for name in ('body_mass', 'body_inertia', 'body_ipos', 'geom_friction')
                    for i, model in enumerate(env.models))
            checks['integer_100_500_1000_hz_clocks'] = (
                abs(env.dt - .01) < 1e-12 and abs(env.physics_dt - .0001) < 1e-12
                and env.substeps == 100 and env.substeps_per_exec == 20
                and env.feedback_substeps == 10)
            checks['sensor_model_runs_at_feedback_rate'] = (
                env.sensor.sample_period_s == env.execution.contract.config.feedback_period_s)
            checks['sensor_delay_keeps_physical_duration'] = abs(
                env.sensor.delay_samples * env.sensor.sample_period_s
                - cfg['sensors']['delay_steps'] * env.dt) < 1e-12
            checks['native_four_connect_equalities'] = env.physics.metadata['native_equality_count'] == 4
            checks['no_cpu_step_or_forward_calls'] = True
            checks['wheel_target_units'] = bool(torch.allclose(
                info['rainforce']['wheel_target_forward_rad_s'], torch.ones(2, 2, device=env.device)))
            checks['hip_current_bounded'] = bool(env.execution.applied_iq[:, :4].abs().max() <= 2.300001)
            checks['terminal_world_and_body_diagnostics'] = all(k in info['balance']
                for k in ('position', 'linear', 'world_linear', 'root_quaternion_wxyz', 'loop_error'))
            before = dict(qpos=env.physics.qpos[1].clone(), qvel=env.physics.qvel[1].clone(),
                obs=env.obs[1].clone(), history=env.history[1].clone(),
                feedback=env.execution.feedback_sensors[1].clone(),
                current=env.execution.applied_iq[1].clone())
            if spatial:
                before.update(auxiliary_measurement=env.spatial_sensor.sample[1].clone(),
                    auxiliary_queue=env.spatial_sensor.queue[1].clone(),
                    execution_parameters=env.execution.randomization.privileged_features()[1].clone(),
                    physical_parameters=env._domain_critic[1].clone())
            ids = torch.tensor([0], device=env.device)
            env.reset_ids(ids)
            env.observe(False, ids=ids)
            after = dict(qpos=env.physics.qpos[1], qvel=env.physics.qvel[1], obs=env.obs[1],
                history=env.history[1], feedback=env.execution.feedback_sensors[1],
                current=env.execution.applied_iq[1])
            if spatial:
                after.update(auxiliary_measurement=env.spatial_sensor.sample[1],
                    auxiliary_queue=env.spatial_sensor.queue[1],
                    execution_parameters=env.execution.randomization.privileged_features()[1],
                    physical_parameters=env._domain_critic[1])
            checks['partial_reset_preserves_survivor'] = all(torch.equal(before[k], after[k]) for k in before)
            return dict(passed=all(checks.values()), checks=checks, backend='mujoco_warp',
                device=env.device, physics=env.physics.metadata, simulated_seconds=.12,
                loop_error_max_m=float(info['balance']['loop_error'].max()),
                scope='CUDA integration only; this short check does not qualify tracking, parking or 80-second holding')
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['mujoco', 'mujoco_warp'], default='mujoco_warp')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--experiment', help='Check the resolved training recipe, without loading a checkpoint')
    parser.add_argument('--report', type=Path, default=Path('logs/check_mujoco_gpu.json'))
    args = parser.parse_args()
    if args.device != 'cuda:0':
        parser.error('MuJoCo Warp requires cuda:0; CPU fallback has been removed')
    if args.experiment:
        from wheelleg.config import load_experiment_config
        config = load_experiment_config(args.experiment)['env']
    else:
        config = None
    result = check(config)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
