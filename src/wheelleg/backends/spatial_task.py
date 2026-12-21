"""CUDA spatial task shared by the MuJoCo and PhysX plant adapters."""
from copy import deepcopy
import math

import numpy as np
import torch

from wheelleg.core.control.base_execution import make_execution
from wheelleg.core.control.commands import (
    HeightAdaptiveSlew,
    height_adaptive_envelope,
    resolve_height_envelope,
    motion_command_start_steps,
    slew_commands,
)
from wheelleg.core.control.scenario_coverage import ScenarioCoverage
from wheelleg.core.control.drive_velocity_reference import DriveVelocityReference
from wheelleg.core.control.encoder_hold import EncoderHold
from wheelleg.core.control.parking_pitch_trim import ParkingPitchTrim
from wheelleg.core.control.rainforce import clip_actor_actions
from wheelleg.core.model.initial_pose import make_initial_pose
from wheelleg.core.model.robot_spec import resolve_robot_spec
from wheelleg.core.observations.odometry import EncoderPositionSampler, PlanarWheelOdometry
from wheelleg.core.observations.sensors import SensorSampler, build_sensor_frame, encoder_leg_state
from wheelleg.core.observations.spatial import (
    SPATIAL_SCHEMA, SPATIAL_FRAME_FIELDS, SPATIAL_OBSERVATION_SIZE,
    SpatialHistory, build_spatial_frame,
)
from wheelleg.core.rewards.action_regularization import ActionRegularization
from wheelleg.core.rewards.standing import pitch_recovery_cost
from wheelleg.core.rewards.standing import (
    LOW_SPEED_TRACKING, locomotion_reward, locomotion_stationary_mask,
    low_speed_tracking_reward, moving_pitch_torque_conflict_cost, standing_reward,
)


def integer_ticks(period, physics_dt, name):
    """Reject rounded clock changes instead of silently altering the model."""
    ticks = round(period / physics_dt)
    if ticks < 1 or not math.isclose(ticks * physics_dt, period, rel_tol=0., abs_tol=1e-10):
        raise ValueError('%s must be an integer number of physics ticks' % name)
    return ticks


class SpatialTask:
    num_obs, num_actions, viewer = 132, 6, None
    scenario_coverage = None

    def __init__(self, config, num_envs=32, seed=42, episode_seconds=16.,
                 device='cuda:0', training=False, terrain='flat', wave_height=.005,
                 wave_length=.4, ramp_height=.03, flight_compliance=False,
                 flight_mode='support', robot=None, h723_spin_calibration=False):
        if torch.device(device).type != 'cuda':
            raise ValueError('Spatial task requires CUDA; CPU fallback is forbidden')
        if terrain != 'flat' or flight_compliance or h723_spin_calibration:
            raise NotImplementedError('GPU balance currently supports flat terrain without flight or spin calibration')
        if any(config.get(key) is not None for key in ('bench_fixture', 'bench_initial_joints')):
            raise NotImplementedError('Supported-body diagnostic fixtures are not implemented in the GPU balance task')
        if training not in (False, None, 'stand', 'drive', LOW_SPEED_TRACKING):
            raise NotImplementedError('Unsupported GPU training mode: %r' % training)
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError('num_envs must be a positive integer')
        self.config = deepcopy(config)
        self.environment_config = deepcopy(config)
        self.robot = resolve_robot_spec(robot or config.get('robot'))
        self.num_envs, self.seed, self.device = num_envs, seed, 'cuda:0'
        self.training, self.closed, self.flight = training, False, None
        self.c = config['control']
        self._make_physics(config, num_envs, device, terrain)
        self.metadata = self.robot.load_loop_metadata()
        self.physics_dt = self.physics.physics_dt
        self.dt = float(config.get('sim', {}).get('dt', .0005)) * int(self.c.get('decimation', 4))
        self.substeps = integer_ticks(self.dt, self.physics_dt, 'Policy period')
        self.execution = make_execution(config, num_envs, self.physics_dt, device=self.device, robot=self.robot)
        if self.execution is None or not hasattr(self.execution, 'contract'):
            raise NotImplementedError('GPU balance currently requires the Rainforce execution chain')
        self.rainforce = self.execution
        self.execution.configure_randomization(config.get('execution_randomization'), seed)
        self._wheel_signs = self.physics.qvel.new_tensor(self.robot.wheel_forward_signs)
        self._sensor_leg_signs = self.physics.qvel.new_tensor(self.robot.sensor_leg_angle_signs)
        self._sensor_hip_indices = tuple(torch.tensor(indices, device=self.device, dtype=torch.long)
            for indices in (self.robot.hip_phi1_indices, self.robot.hip_phi4_indices))
        execution = self.execution.contract.config
        self.exec_dt = execution.dt
        self.substeps_per_exec = integer_ticks(self.exec_dt, self.physics_dt, 'Execution period')
        self.feedback_substeps = integer_ticks(execution.feedback_period_s, self.physics_dt, 'Feedback period')
        if self.substeps % self.substeps_per_exec or self.substeps % self.feedback_substeps:
            raise ValueError('Policy boundaries must align with execution and feedback clocks')
        if not math.isfinite(episode_seconds) or episode_seconds <= 0:
            raise ValueError('episode_seconds must be positive and finite')
        self.max_episode_length = integer_ticks(episode_seconds, self.dt, 'Episode duration')
        self.exec_steps = self.substeps // self.substeps_per_exec
        self.initial_length = float(config['env']['initial_leg_length'])
        self.initial_pose = make_initial_pose(self.robot.urdf_path, self.metadata,
            self.initial_length, balance_initial_com=True)
        self._initial_state()
        s, c = config['sensors'], self.c
        self.spatial = s.get('schema') == SPATIAL_SCHEMA
        self.release_signal_observation = config.get('release_signal_observation', False)
        if type(self.release_signal_observation) is not bool or (self.release_signal_observation and not self.spatial):
            raise ValueError('Release signal observation requires the spatial policy')
        self.num_obs = (SPATIAL_OBSERVATION_SIZE + self.release_signal_observation) if self.spatial else 132
        self.num_privileged_obs = 58 if self.spatial else 132
        self.clip_observations = float(s.get('clip_observations', 100.))
        gyro_tau = float(s.get('gyro_lpf_tau_s', 0.))
        hip_dq_tau = float(s.get('hip_dq_lpf_tau_s', 0.))
        planar_taus = [0., gyro_tau, gyro_tau] + [0.] * 10 if gyro_tau > 0 else None
        spatial_taus = ([0., gyro_tau] + [0.] * 4 + [hip_dq_tau] * 4
                        if (gyro_tau > 0 or hip_dq_tau > 0) else None)
        self.sensor = SensorSampler(num_envs, self.device, s['delay_steps'], s['noise_std'], s['bias_std'], seed,
            policy_period_s=self.dt, sample_period_s=execution.feedback_period_s,
            sample_delay_ms=s.get('sample_delay_ms'), sample_delay_range_ms=s.get('sample_delay_range_ms'),
            lpf_taus_s=planar_taus)
        self.sensor_sampler = self.sensor
        self.spatial_sensor = (SensorSampler(num_envs, self.device, s['delay_steps'],
            s.get('spatial_noise_std', [.006, .015] + [.002] * 4 + [.02] * 4),
            s.get('spatial_bias_std', [.025, .015] + [.002] * 4 + [0.] * 4), seed + 271,
            policy_period_s=self.dt, sample_period_s=execution.feedback_period_s, field_count=10,
            sample_delay_ms=s.get('sample_delay_ms'), sample_delay_range_ms=s.get('sample_delay_range_ms'),
            lpf_taus_s=spatial_taus)
            if self.spatial else None)
        self.wheel_sensor = EncoderPositionSampler(num_envs, self.device, s['delay_steps'],
            s['wheel_angle_noise_std'], s['wheel_angle_bias_std'], seed)
        self.hold = EncoderHold(num_envs, self.device, .09, c['encoder_hold_position_kp'],
            c['encoder_hold_heading_kp'], c['encoder_hold_speed_limit'], c['encoder_hold_yaw_limit'],
            c['encoder_hold_height_slope'], c['encoder_hold_turn_reference_scale'],
            c['encoder_hold_gyro_heading'], self.dt)
        parking = config.get('parking_pitch_trim')
        self.parking_pitch_trim = ParkingPitchTrim(num_envs, self.device, self.dt, **parking) if parking is not None else None
        drive = config.get('drive_velocity_reference')
        self.drive_velocity_reference = DriveVelocityReference(num_envs, self.device, **drive) if drive is not None else None
        if self.drive_velocity_reference is not None and self.drive_velocity_reference.kp > 0:
            if (self.parking_pitch_trim is None or self.parking_pitch_trim.velocity_source != 'kinematic'
                    or self.parking_pitch_trim.drive_velocity_ki != 0):
                raise ValueError('Drive reference feedback requires kinematic parking velocity and no driving pitch integral')
        zeros = lambda *shape: torch.zeros(*shape, device=self.device)
        self.actions, self.raw_actions = zeros(num_envs, 6), zeros(num_envs, 6)
        self.spatial_history = SpatialHistory(num_envs, self.device) if self.spatial else None
        self.history = self.spatial_history.frames if self.spatial else zeros(num_envs, 5, 22)
        self.obs = zeros(num_envs, self.num_obs)
        self.privileged_obs = zeros(num_envs, self.num_privileged_obs) if self.spatial else None
        self._spatial_ref = zeros(num_envs, 4)
        self._nominal_hips = self.initial_qpos[self.physics.qi_tensor[:4]].clone()
        self.action_regularization = ActionRegularization(num_envs, self.device,
            **(config.get('action_regularization') or {}))
        self.commands = zeros(num_envs, 4)
        self.commands[:, 3] = self.initial_length
        self.targets = self.commands.clone()
        self.command_targets = self.targets
        self.v3_slew = (HeightAdaptiveSlew(num_envs, self.device,
            vx_tau_s=float(config['commands'].get('vx_tau_s', 0.20)),
            leg_min_m=float(config['commands'].get('leg_length_range', self.robot.leg_length_range_m)[0]),
            leg_max_m=float(config['commands'].get('leg_length_range', self.robot.leg_length_range_m)[1]),
            yaw_accel=float(config['commands'].get('yaw_acceleration', 3.5)),
            leg_rate=float(config['commands'].get('leg_length_rate', 0.01)),
            envelope=resolve_height_envelope(config['commands']))
            if config['commands'].get('v3_envelope', False) else None)
        self.budget, self.returns = zeros(num_envs, 4), zeros(num_envs)
        self._prev_forward_v = zeros(num_envs)
        self._prev_cmd_vx = zeros(num_envs)
        self.episode_length_buf = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.last_regen_j, self.last_speed_peak, self.last_torque_peak = [zeros(num_envs, 6) for _ in range(3)]
        self.stand_start_xy = zeros(num_envs, 2)
        self.release_parking_speed_weight = config.get('release_parking_speed_weight', 0.)
        self.zero_command_speed_weight = config.get('zero_command_speed_weight', 0.)
        if self.release_parking_speed_weight and config['commands'].get('random_commands', False):
            self._parking_target_was_moving = self.episode_length_buf.bool()
            self._release_parking_active = self._parking_target_was_moving.clone()
            self.release_parking_initial_speed_weight = config.get('release_parking_initial_speed_weight', 0.)
            if self.release_parking_initial_speed_weight:
                self._release_parking_steps = torch.zeros_like(self.episode_length_buf)
                self._release_parking_initial_steps = math.ceil(.3 / self.dt)
            self.reverse_release_distance_weight = config.get('reverse_release_distance_weight', 0.)
            if self.reverse_release_distance_weight:
                self._parking_target_was_reversing = self._parking_target_was_moving.clone()
                self._reverse_release_active = self._parking_target_was_moving.clone()
        self.command_rng = torch.Generator(device=self.device).manual_seed(seed + 401)
        self.random_commands = bool(config['commands'].get('random_commands', False))
        self.train_low_speed = training == LOW_SPEED_TRACKING
        if self.random_commands and self.train_low_speed:
            raise ValueError('Choose locomotion resampling or low-speed training, not both')
        self.command_age_steps = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.pending_targets = self.targets.clone()
        rolling_fraction = config.get('high_speed_rolling_start_fraction', 0.)
        self.rolling_start_fraction = rolling_fraction if training and self.random_commands else 0.
        if self.rolling_start_fraction:
            self.rolling_start = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.motion_start_steps = motion_command_start_steps(
            config['commands'], execution.hip_blend_s, self.dt)
        resample_s = float(config['commands'].get('command_resample_seconds', 0.))
        self.command_resample_steps = 0 if resample_s == 0 else integer_ticks(resample_s, self.dt, 'Command resample period')
        coverage = config['commands'].get('scenario_coverage')
        self.scenario_coverage = None
        if coverage is not None and self.random_commands:
            minimum_seconds = self.motion_start_steps * self.dt + max(
                coverage['stationary_seconds'], coverage['motion_seconds'] + coverage['stop_seconds'])
            if episode_seconds + 1e-9 < minimum_seconds:
                raise ValueError('Episode must accommodate startup and the complete scenario')
            for key, bounds_key in (('forward_speeds', 'forward_speed_range'),
                                    ('yaw_rates', 'yaw_speed_range'), ('leg_lengths', 'leg_length_range')):
                lo, hi = config['commands'][bounds_key]
                if not all(lo <= x <= hi for x in coverage[key]):
                    raise ValueError('Scenario grid exceeds configured command range: ' + key)
            if not math.isclose(resample_s, coverage['motion_seconds']):
                raise ValueError('Motion scenario duration must match command resampling period')
            self.scenario_coverage = ScenarioCoverage(
                num_envs, self.device, self.dt, coverage, command_rng=self.command_rng)
        self.curriculum = None
        curriculum = config.get('continuous_curriculum')
        if curriculum and training and self.random_commands:
            from .continuous_curriculum import ContinuousCurriculum
            if (self.scenario_coverage is not None or execution.hip_blend_s
                    or self.rolling_start_fraction or not self.command_resample_steps
                    or config['commands']['forward_speed_range'] !=
                       [-curriculum['speed_limits'][-1], curriculum['speed_limits'][-1]]):
                raise ValueError('Continuous training requires direct takeover and symmetric speed bounds')
            self.curriculum = ContinuousCurriculum(curriculum, num_envs, self.dt, self.device, self.command_rng)
            self.curriculum.prepare_reset_bank(self)
        takeoff = config.get('high_speed_takeoff_curriculum')
        if takeoff is not None and training:
            if self.scenario_coverage is None or not self.motion_start_steps or self.rolling_start_fraction:
                raise ValueError('Takeoff curriculum requires settled scenario starts without rolling resets')
            hold_seconds = takeoff['hold_seconds']
            speed = takeoff['speed_m_s']
            if not math.isfinite(speed) or not 0 < speed < .5 or not math.isfinite(hold_seconds) or hold_seconds <= 0:
                raise ValueError('Takeoff curriculum requires a speed between 0 and .5 m/s and a positive duration')
            acceleration = config['commands']['linear_acceleration']
            if acceleration <= 0 or hold_seconds <= speed / acceleration:
                raise ValueError('Takeoff curriculum must allow time at its intermediate speed')
            self.takeoff_speed = speed
            self.takeoff_steps = integer_ticks(hold_seconds, self.dt, 'Takeoff duration')
            if episode_seconds < self.motion_start_steps * self.dt + hold_seconds + (
                    coverage['motion_seconds'] + coverage['stop_seconds']):
                raise ValueError('Episode must accommodate takeoff, motion and stop')
            self.scenario_release_steps = torch.full_like(self.episode_length_buf, self.motion_start_steps)
        self.drive_start_s, self.drive_speed = zeros(num_envs), zeros(num_envs)
        if self.train_low_speed:
            low, high = config['commands']['forward_speed_range']
            if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                raise ValueError('Low-speed training requires an ordered nonempty speed range')
        self._loop_sites()
        self._prepare_terrain()
        self._configure_model_randomization()
        self.reset()
        # Every input read by the captured execution segment has a fixed address.
        # Policy observations, command slews, rewards and resets stay outside it.
        self.feedback_samples_per_policy = self.substeps // self.feedback_substeps
        self._sensor_noise = zeros(self.feedback_samples_per_policy, num_envs, 13)
        self._spatial_noise = zeros(self.feedback_samples_per_policy, num_envs, 10) if self.spatial else None
        self.physics.metadata['sensor_model'] = dict(sample_period_s=execution.feedback_period_s,
            policy_period_s=self.dt, delay_s=s['delay_steps'] * self.dt,
            delay_samples=self.sensor.delay_samples, rng_schedule=self.sensor.rng_schedule,
            noise_draw_schedule='policy_block_v1')
        self.physics.metadata['observation_model'] = dict(
            schema=s.get('schema', 'mylegwheel_planar_v1'), actor_size=self.num_obs,
            critic_size=self.num_privileged_obs, spatial_frame_fields=SPATIAL_FRAME_FIELDS if self.spatial else None,
            history_includes_current=self.spatial, critic_truth_is_training_only=True)
        if self.release_signal_observation:
            self.physics.metadata['observation_model']['extra_current_fields'] = ['motion_target_zero']
        self._segment_heading = zeros(num_envs) if c.get('stationary_heading_kp_nm_rad') else None
        self._segment_position = zeros(num_envs) if c.get('stationary_position_to_pitch_rad_m') else None
        self._current_samples = zeros(num_envs, self.substeps, 6)
        self._wheel_samples = zeros(num_envs, self.substeps, 2)
        self._hip_nm = zeros(num_envs, self.substeps, 4)
        self._wheel_nm = zeros(num_envs, self.substeps, 2)
        self._execution_graph = None
        self._graph_enabled = config.get('mujoco_warp', {}).get('execution_graph', True)
        self._capture_execution_graph()

    def _capture_execution_graph(self):
        self.execution.enable_graph_safe()
        self._graph_can_groups = self.execution.can_groups
        self.physics.metadata['execution_graph'] = False

    def create_training_metrics(self):
        return self.curriculum if self.curriculum is not None else self.scenario_coverage

    @property
    def obs_buf(self):
        return self.obs

    @obs_buf.setter
    def obs_buf(self, value):
        self.obs = value

    def joints(self):
        return self.physics.joints()

    def physical(self):
        return self.physics.physical()

    def truth(self):
        q, v = self.joints()
        angles, velocity = self.physical()
        legs = encoder_leg_state(q[:, :4], v[:, :4], robot=self.robot,
            angle_signs=self._sensor_leg_signs, hip_indices=self._sensor_hip_indices)
        return torch.cat((angles[:, :1], velocity[:, 1:3], legs[:, :, 0], legs[:, :, 1],
            legs[:, :, 2], legs[:, :, 3], v[:, 4:] * self._wheel_signs), 1)

    def _uniform(self, count, low, high):
        return low + (high - low) * torch.rand(count, generator=self.command_rng, device=self.device)

    def _prepare_terrain(self):
        self.mix = None

    def _place_terrain(self, ids):
        pass

    def _sample_targets(self, ids, previous_vx=None):
        cfg, n = self.config['commands'], len(ids)
        sampled = self.commands.new_zeros(n, 4)
        bounds = cfg.get('forward_speed_range', (0., 0.))
        if getattr(self, 'curriculum', None) is not None:
            limit = self.curriculum.sample(self, ids)
            bounds = (-limit, limit)
        sampled[:, 0] = self._uniform(n, *bounds)
        if getattr(self, 'curriculum', None) is not None:
            minimum = self.curriculum.cfg.get('min_speed_m_s', 0.)
            if minimum:
                value = sampled[:, 0]
                magnitude = minimum + value.abs() * (1. - minimum / limit)
                sampled[:, 0] = torch.where(value < 0, -magnitude, magnitude)
        coupled_out = self._draw_coupled_targets(ids, sampled, previous_vx=previous_vx)
        if coupled_out is not None:
            return coupled_out
        sampled[:, 2] = self._uniform(n, *cfg.get('yaw_speed_range', (0., 0.)))
        sampled[:, 3] = self._uniform(n, *cfg.get('leg_length_range', (self.initial_length, self.initial_length)))
        fraction = float(cfg.get('zero_command_fraction', .2)) if self.command_resample_steps else 0.
        if not 0 <= fraction <= 1:
            raise ValueError('zero_command_fraction must be in [0,1]')
        zero = self._uniform(n, 0., 1.) < fraction
        sampled[zero, :3] = 0
        return sampled

    def _draw_coupled_targets(self, ids, sampled, *, previous_vx=None):
        return None

    def _initialize_rolling_starts(self, ids):
        """Seed selected training resets with a consistent root/wheel velocity."""
        targets = self.pending_targets[ids, 0]
        eligible = (targets.abs() >= 1.) & (self._uniform(len(ids), 0., 1.) < self.rolling_start_fraction)
        rolling = ids[eligible]
        self.rolling_start[rolling] = True
        if not len(rolling):
            return rolling
        speed = targets[eligible] * self._uniform(len(rolling), .55, .9)
        w, x, y, z = self.initial_qpos[3:7]
        heading = torch.stack((1. - 2. * (y.square() + z.square()), 2. * (x * y + w * z)))
        heading = heading / torch.linalg.vector_norm(heading)
        self.physics.qvel[rolling, :2] = speed[:, None] * heading
        self.physics.qvel[rolling[:, None], self.physics.vi_tensor[4:]] = (
            speed[:, None] / self.robot.wheel_radius_m * self._wheel_signs)
        self.physics.forward()
        self.commands[rolling, 0] = speed
        self.targets[rolling] = self.pending_targets[rolling]
        return rolling

    def reset_ids(self, ids):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).flatten()
        self._randomize_models(ids)
        if hasattr(self.execution, 'randomize_execution'):
            self.execution.randomize_execution(ids)
        state = (self.curriculum.reset_state(self, ids) if getattr(self, 'curriculum', None) is not None
                 else (self.initial_qpos, self.initial_qvel))
        self.physics.reset(ids, *state)
        self._place_terrain(ids)
        self.physics.forward()
        self.actions[ids], self.raw_actions[ids], self.history[ids] = 0., 0., 0.
        self.budget[ids], self.episode_length_buf[ids], self.returns[ids] = 0., 0, 0.
        if hasattr(self, '_prev_forward_v'):
            self._prev_forward_v[ids] = 0.
        if hasattr(self, '_prev_cmd_vx'):
            self._prev_cmd_vx[ids] = 0.
        self.commands[ids, :3], self.commands[ids, 3] = 0., self.initial_length
        if getattr(self, 'curriculum', None) is not None and hasattr(self.curriculum, 'birth_length'):
            self.commands[ids, 3] = self.curriculum.birth_length[ids]
        self.targets[ids] = self.commands[ids]
        if getattr(self, 'v3_slew', None) is not None:
            self.v3_slew.reset(ids, leg=self.commands[ids, 3], vx=self.commands[ids, 0])
        self.stand_start_xy[ids] = self.physics.xpos[ids, self.base, :2]
        if hasattr(self, '_release_parking_active'):
            self._parking_target_was_moving[ids] = self._release_parking_active[ids] = False
        if hasattr(self, '_release_parking_steps'):
            self._release_parking_steps[ids] = 0
        if hasattr(self, '_reverse_release_active'):
            self._parking_target_was_reversing[ids] = self._reverse_release_active[ids] = False
        self.command_age_steps[ids] = 0
        rolling_enabled = getattr(self, 'rolling_start_fraction', 0.) > 0
        if rolling_enabled:
            self.rolling_start[ids] = False
        if self.random_commands:
            if self.scenario_coverage is not None:
                self.scenario_coverage.reset_worlds(ids)
                self.pending_targets[ids] = self.scenario_coverage.target[ids]
                if hasattr(self, 'scenario_release_steps'):
                    # Half of high target resets still use the original takeoff.
                    staged = (self.pending_targets[ids, 0].abs() >= .5)
                    staged &= self._uniform(len(ids), 0., 1.) < .5
                    self.scenario_release_steps[ids] = self.motion_start_steps + staged.long() * self.takeoff_steps
            else:
                self.pending_targets[ids] = self._sample_targets(ids)
            if not self.motion_start_steps:
                waiting = getattr(self.curriculum,'release_steps',None)
                ready = ids if waiting is None else ids[waiting[ids] == 0]
                self.targets[ready] = self.pending_targets[ready]
        if self.train_low_speed:
            self.drive_start_s[ids] = self._uniform(len(ids), 1.5, 2.5)
            self.drive_speed[ids] = self._uniform(len(ids), *self.config['commands']['forward_speed_range'])
        rolling = self._initialize_rolling_starts(ids) if rolling_enabled else None
        self.hold.reset(ids)
        if self.parking_pitch_trim is not None:
            self.parking_pitch_trim.reset(ids)
        if self.drive_velocity_reference is not None:
            self.drive_velocity_reference.reset(ids)
        truth = self.truth()
        q, v = self.joints()
        self.execution.reset(ids, q, v, truth)
        if rolling is not None and len(rolling):
            # Unlike an armed-from-rest reset, wheels are already rolling.
            contract = self.execution.contract
            self.execution.warmup[rolling] = 6
            self.execution.first_commit[rolling] = False
            contract.elapsed[rolling] = contract.config.hip_blend_s + contract.config.wheel_ramp_s
        self.sensor.reset(ids, self.execution.feedback_sensors)
        if self.scenario_coverage is not None:
            bias = self.scenario_coverage.pitch_bias(ids)
            delta = bias - self.sensor.bias[ids, 0]
            self.sensor.bias[ids, 0] = bias
            self.sensor.queue[ids, :, 0] += delta[:, None]
            self.sensor.sample[ids, 0] += delta
        self.wheel_sensor.reset(ids, q[:, 4:])
        if getattr(self, 'spatial', False):
            self.spatial_sensor.reset(ids, self._spatial_auxiliary())
        if hasattr(self, 'action_regularization'):
            self.action_regularization.reset(ids)

    def reset(self):
        self.reset_ids(torch.arange(self.num_envs, device=self.device))
        obs = self.observe(False)
        self._update_critic()
        return obs, getattr(self, 'privileged_obs', None)

    def _spatial_auxiliary(self, *, measured=True):
        """Producer for the missing IMU axes and four measured hip encoders."""
        angles, velocity = self.physical()
        q, v = ((self.execution.feedback_q, self.execution.feedback_v)
                if measured else self.joints())
        return torch.cat((angles[:, 1:2], velocity[:, :1], q[:, :4], v[:, :4]), -1)

    def _update_critic(self, ids=None):
        """Training-only truth; never called from Actor observation construction."""
        if not getattr(self, 'spatial', False):
            return
        clean_frame = build_spatial_frame(self.truth(), self._spatial_auxiliary(measured=False),
            self._spatial_ref, self.actions, self._nominal_hips, self._wheel_signs,
            clip_observations=self.clip_observations)
        _, body_velocity = self.physics.root_velocities()
        privileged = torch.cat((body_velocity[:, 3:], clean_frame, self._domain_critic,
            self.execution.randomization.privileged_features()), -1)
        if privileged.shape != (self.num_envs, self.num_privileged_obs):
            raise RuntimeError('Privileged Critic schema dimension mismatch')
        if ids is None:
            self.privileged_obs.copy_(privileged)
        else:
            self.privileged_obs[ids] = privileged[ids]

    def set_pitch_bias(self, radians):
        """Set an evaluation perturbation in the shared measured IMU path.

        Adjust the queued samples by the bias difference, avoiding a fabricated
        transient or double addition. The spatial gravity vector is built from
        this same delayed pitch; no ground-truth state is injected into Actor.
        """
        value = torch.as_tensor(radians, device=self.device, dtype=self.sensor.bias.dtype)
        if value.ndim > 1 or value.numel() not in (1, self.num_envs) or not bool(torch.isfinite(value).all()):
            raise ValueError('Pitch bias must be finite scalar or one value per environment')
        delta = value.reshape(-1).expand(self.num_envs) - self.sensor.bias[:, 0]
        self.sensor.bias[:, 0] += delta
        self.sensor.queue[:, :, 0] += delta[:, None]
        self.sensor.sample[:, 0] += delta

    def observe(self, advance=True, ids=None):
        previous = self.obs.clone()
        observed = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        if ids is not None:
            observed.zero_()
            observed[ids] = True
        if advance:
            self.wheel_sensor.advance(self.execution.feedback_q[:, 4:])
        self.hold.update(self.sensor.sample, self.wheel_sensor.sample,
            self.commands, self.targets, observed)
        sensors = self.sensor.sample
        if self.parking_pitch_trim is not None:
            if advance:
                self.parking_pitch_trim.update(self.hold.odometry.distance, self.hold.position_error_m(),
                    self.commands, self.targets, self.hold.available, self.episode_length_buf * self.dt,
                    measured_velocity=(PlanarWheelOdometry.forward_speed(sensors)
                        if self.parking_pitch_trim.velocity_source == 'kinematic' else None))
            sensors = sensors.clone()
            sensors[:, 0] += self.parking_pitch_trim.correction
        ref = self.commands.clone()
        if not self.c.get("policy_only_wheels", False):
            forward, yaw = self.hold.corrections(self.commands, self.targets)
            ref[:, 0] += forward
            ref[:, 2] += yaw
        if self.drive_velocity_reference is not None and self.drive_velocity_reference.kp > 0:
            ref[:, 0] += self.drive_velocity_reference.update(self.commands, self.targets,
                self.parking_pitch_trim.velocity, self.parking_pitch_trim.was_ready)
        if getattr(self, 'spatial', False):
            self._spatial_ref.copy_(ref)
            frame = build_spatial_frame(sensors, self.spatial_sensor.sample, ref,
                self.actions, self._nominal_hips, self._wheel_signs,
                clip_observations=self.clip_observations)
            if advance:
                self.obs = self.spatial_history.advance(frame)
            else:
                selected = torch.arange(self.num_envs, device=self.device) if ids is None else ids
                self.obs = self.spatial_history.reset(selected, frame)
            if getattr(self, 'release_signal_observation', False):
                self.obs = torch.cat((self.obs, self._motion_target_zero()), dim=1)
        else:
            frame = build_sensor_frame(sensors, ref, self.actions)
            self.obs = torch.cat((self.history.reshape(self.num_envs, -1), frame), 1)
            if advance:
                self.history[:, :-1] = self.history[:, 1:].clone()
                self.history[:, -1] = frame
            elif ids is not None:
                self.obs[~observed] = previous[~observed]
        return self.obs

    def _motion_target_zero(self):
        return (self.targets[:, :3].abs() < 1e-5).all(dim=1, keepdim=True).to(self.targets.dtype)

    def get_observations(self):
        if getattr(self, 'release_signal_observation', False):
            # Playback can receive a new operator command between policy ticks.
            self.obs[:, -1:].copy_(self._motion_target_zero())
        return self.obs, getattr(self, 'privileged_obs', None)

    def _advance_targets(self, dones=None):
        active = (torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
            if dones is None else ~dones)
        if self.random_commands:
            if getattr(self, 'scenario_coverage', None) is not None:
                if self.motion_start_steps:
                    elapsed = self.episode_length_buf
                    # Release after settling. The new segment's age advances
                    # only on policy ticks that actually used the released target.
                    release_steps = getattr(self, 'scenario_release_steps', self.motion_start_steps)
                    if hasattr(self, 'scenario_release_steps'):
                        staging = active & (elapsed == self.motion_start_steps) & (release_steps > elapsed)
                        self.targets[staging] = self.pending_targets[staging]
                        self.targets[staging, 0] = self.pending_targets[staging, 0].sign() * self.takeoff_speed
                    release = active & (elapsed == release_steps)
                    running = elapsed > release_steps
                    if getattr(self, 'rolling_start_fraction', 0.):
                        release &= ~self.rolling_start
                        running |= self.rolling_start
                    self.targets[release] = self.pending_targets[release]
                    active &= running
                ended = self.scenario_coverage.advance(~active)
                self.targets[ended] = self.scenario_coverage.target[ended]
                return
            ready = active & (self.episode_length_buf >= self.motion_start_steps)
            release = active & (self.episode_length_buf == self.motion_start_steps)
            self.targets[release] = self.pending_targets[release]
            self.command_age_steps[release] = -1  # First released target has not yet been used.
            self.command_age_steps[ready] += 1
            if self.command_resample_steps:
                ids = (ready & (self.command_age_steps >= self.command_resample_steps)).nonzero().flatten()
                self.targets[ids] = self._sample_targets(ids)
                self.command_age_steps[ids] = 0
        elif self.train_low_speed:
            phase = self.episode_length_buf * self.dt - self.drive_start_s
            moving = (phase >= 0) & (phase.remainder(4.5) < 2.)
            self.targets[active, 0] = torch.where(moving, self.drive_speed, 0.)[active]
        elif self.training == 'drive':
            ids = (active & (self.episode_length_buf.remainder(1500) == 0)).nonzero().flatten()
            choices = torch.tensor([0., 0., -1., 1.], device=self.device)
            pick = torch.randint(4, (len(ids),), generator=self.command_rng, device=self.device)
            self.targets[ids, 0] = choices[pick]

    def _reward(self, angles, velocity, truth, failure, used_commands, *, world_xy_velocity=None):
        xy = self.physics.xpos[:, self.base, :2]
        legs_error = (truth[:, 5:7] - used_commands[:, 3:4]).square().mean(1)
        if self.random_commands:
            stationary = (locomotion_stationary_mask(used_commands, self.targets)
                if self.config.get('locomotion_stationary_from_targets', False) else
                ((used_commands[:, 0].abs() < .02) & (used_commands[:, 2].abs() < .02)))
            if hasattr(self, '_release_parking_active'):
                moving_target = self.targets[:, :3].abs().amax(dim=1) >= 1e-5
                self._release_parking_active |= self._parking_target_was_moving
                self._release_parking_active &= ~moving_target
                self._parking_target_was_moving.copy_(moving_target)
                # The last moving step already recorded the pose at release.
                # Retain it through the slew and ensuing hold.
                stationary |= self._release_parking_active
            recovery = getattr(getattr(self,'curriculum',None),'recovery_steps',None)
            if recovery is not None:
                recovery = self.episode_length_buf < recovery
                self.stand_start_xy[recovery] = xy[recovery]
            self.stand_start_xy[~stationary] = xy[~stationary]
            displacement = xy - self.stand_start_xy
            mix = getattr(self, 'mix', None)
            if getattr(self, 'training', False) and hasattr(self, 'ledge') and mix is not None:
                mix.landing(self, truth, used_commands[:, 3], failure)
                eff_legs_error = torch.where(self.exempt, 0., legs_error)
            else:
                eff_legs_error = legs_error
            reward = locomotion_reward(angles, velocity[:, 3:], velocity[:, :3], displacement,
                eff_legs_error, failure, used_commands[:, 0], used_commands[:, 2],
                stationary_mask=(stationary if self.config.get('locomotion_stationary_from_targets', False) else None),
                fudan_tracking_dt=self.dt if self.config.get('fudan_velocity_tracking', False) else None,
                gaussian_tracking=self.config.get('gaussian_tracking'),
                turn_profile=(self.targets[:, 2], mix.CFG) if (hasattr(self, 'ledge') and mix is not None) else None,
                damping_experiment=self.config.get('damping_experiment'),
                applied_wheel_nm=getattr(self, '_wheel_nm', None),
                applied_hip_nm=getattr(self, '_hip_nm', None),
                fudan_forward_tracking_width_m_s=self.config.get('fudan_forward_tracking_width_m_s'),
                fudan_forward_tracking_weight=self.config.get('fudan_forward_tracking_weight', 1.0),
                forward_target=self.targets[:, 0],
                fudan_forward_huber_weight=self.config.get('fudan_forward_huber_weight'),
                fudan_positive_forward_huber_weight=self.config.get('fudan_positive_forward_huber_weight'),
                fudan_high_speed_tracking_bonus=self.config.get('fudan_high_speed_tracking_bonus'),
                fudan_high_speed_blend_width=self.config.get('fudan_high_speed_blend_width', 0.),
                high_speed_pitch_cost_weight=self.config.get('high_speed_pitch_cost_weight'),
                near_target_pitch_cost_start_rad=self.config.get('near_target_pitch_cost_start_rad'),
                near_target_pitch_reverse_only=self.config.get('near_target_pitch_reverse_only', False))
            pitch_conflict_weight = self.config.get('high_speed_pitch_conflict_weight')
            if pitch_conflict_weight is not None:
                execution = self.execution.last
                reward -= pitch_conflict_weight * moving_pitch_torque_conflict_cost(
                    execution['actor_forward_nm'], execution['pitch_correction_nm'],
                    angles[:, 0], velocity[:, 1], self.targets[:, 0])
            zero_speed_weight = getattr(self, 'zero_command_speed_weight', 0.)
            if zero_speed_weight or hasattr(self, '_release_parking_active'):
                if zero_speed_weight:
                    speed_weight = zero_speed_weight
                    if recovery is not None:
                        speed_weight = (~recovery).float() * zero_speed_weight
                    zero_speed_target = (self.targets[:, :3].abs() < 1e-5).all(dim=1)
                else:
                    speed_weight = self.release_parking_speed_weight
                    zero_speed_target = self._release_parking_active
                    if hasattr(self, '_release_parking_steps'):
                        steps = self._release_parking_steps
                        initial = steps < self._release_parking_initial_steps
                        speed_weight = torch.where(initial, self.release_parking_initial_speed_weight, speed_weight)
                        steps.copy_(torch.where(zero_speed_target,
                            (steps + 1).clamp_max(self._release_parking_initial_steps), 0))
                speed_scale = .02
                speed_deficit = (world_xy_velocity.square().sum(dim=1) + speed_scale**2).sqrt() - speed_scale
                reward -= speed_weight * torch.where(zero_speed_target, speed_deficit, 0.)
            if hasattr(self, '_reverse_release_active'):
                self._reverse_release_active |= self._parking_target_was_reversing
                self._reverse_release_active &= self._release_parking_active
                self._parking_target_was_reversing.copy_(self.targets[:, 0] <= -.02)
                # The Gaussian parking reward is nearly flat outside 8 cm.
                # Retain a displacement cost above 5 cm after reverse release.
                excess = (torch.linalg.vector_norm(displacement, dim=-1) - .05).clamp(0., .10)
                reward -= self.reverse_release_distance_weight * torch.where(self._reverse_release_active, excess, 0.)
        elif self.train_low_speed:
            parked = (used_commands[:, 0].abs() < 1e-6) & (self.targets[:, 0].abs() < 1e-6)
            self.stand_start_xy[~parked] = xy[~parked]
            reward = low_speed_tracking_reward(angles, velocity[:, 3:], velocity[:, :3],
                xy - self.stand_start_xy, legs_error, failure, used_commands[:, 0])
        elif self.config.get('balance_training'):
            reward = standing_reward(angles, velocity[:, 3:], velocity[:, :3],
                xy - self.stand_start_xy, legs_error, failure)
        else:
            error = velocity[:, 3] - used_commands[:, 0]
            yaw_error = velocity[:, 2] - used_commands[:, 2]
            reward = (2 * torch.exp(-angles.square().sum(1) / .1**2)
                + 2 * torch.exp(-error.square() / .08**2) + torch.exp(-yaw_error.square() / .12**2)
                - .5 * velocity[:, 4].square() / .05**2 - 2e3 * legs_error - failure * 25.)
        if hasattr(self, 'action_regularization'):
            reward = reward + self.action_regularization.reward(self.actions)
        if self.config.get('pitch_recovery_weight'):
            reward -= pitch_recovery_cost(angles[:, 0], self.config['pitch_recovery_weight'])
        sc = self.config.get('v3_smooth_cruise')
        if sc:
            on_flat = (self.course[:, 0] == 0) if hasattr(self, 'ledge') else torch.ones_like(failure)
            post_terrain = (
                (self.course[:, 0] > 0) & ~getattr(self, 'exempt', torch.zeros_like(failure))
                if (sc.get('include_post_terrain', False) and hasattr(self, 'ledge'))
                else torch.zeros_like(failure)
            )
            calm_zone = on_flat | post_terrain
            valid_step = calm_zone & (self.episode_length_buf > 2)
            dv_dt = (velocity[:, 3] - self._prev_forward_v) / self.dt
            dcmd_dt = (used_commands[:, 0] - self._prev_cmd_vx) / self.dt
            acc_err = (dv_dt - dcmd_dt).clamp(-4.0, 4.0)
            reward = reward - sc.get('accel_ripple_weight', 0.018) * torch.where(
                valid_step, acc_err.square(), torch.zeros_like(reward))
            const_cruise = calm_zone & ((self.targets[:, 0] - used_commands[:, 0]).abs() < 0.08) & (self.targets[:, 0].abs() >= 0.05)
            reward = reward - sc.get('cruise_pitch_rate_weight', 0.048) * torch.where(
                const_cruise, velocity[:, 1].square(), torch.zeros_like(reward))
            pitch_band = sc.get('flat_pitch_band_rad', 0.115)
            reward = reward - sc.get('flat_pitch_excess_weight', 4.0) * torch.where(
                calm_zone, (angles[:, 0].abs() - pitch_band).relu().square(), torch.zeros_like(reward))
            ext_lim = torch.where(on_flat, torch.full_like(reward, sc.get('leg_ext_soft_m', 0.1065)), torch.full_like(reward, 0.1110))
            ext_over = (truth[:, 5:7] - ext_lim[:, None]).relu() / 0.0035
            reward = reward - sc.get('leg_ext_weight', 0.20) * ext_over.square().sum(1)
            braking_flat = on_flat & (self.targets[:, 0].abs() < 0.02) & (used_commands[:, 0].abs() >= 0.03)
            w_peak = self.last_speed_peak[:, 4:].amax(1)
            reward = reward - sc.get('brake_wheel_overspeed_weight', 0.10) * torch.where(
                braking_flat, ((w_peak - 27.5).relu() / 5.0).square(), torch.zeros_like(reward))
            reward = reward - sc.get('brake_pitch_excess_weight', 3.0) * torch.where(
                braking_flat, (angles[:, 0].abs() - 0.15).relu().square(), torch.zeros_like(reward))
            parked_flat = on_flat & (self.targets[:, :3].abs().amax(1) < 1e-4) & (used_commands[:, :3].abs().amax(1) < 0.02)
            reward = reward - sc.get('stationary_leg_angle_weight', 0.05) * torch.where(
                parked_flat, (truth[:, 3:5] / 0.05).square().mean(1), torch.zeros_like(reward))
            kick_w = sc.get('upright_wheel_kick_weight', 0.0)
            if kick_w > 0:
                kick_cap = sc.get('upright_wheel_nm_soft', 0.052)
                upright_flat = on_flat & (angles[:, 0].abs() < 0.095) & (self.targets[:, 2].abs() < 0.05)
                mean_wnm = self._wheel_nm.abs().mean((1, 2))
                reward = reward - kick_w * torch.where(
                    upright_flat, (mean_wnm - kick_cap).relu().square(), torch.zeros_like(reward))
        if hasattr(self, '_prev_forward_v'):
            self._prev_forward_v.copy_(velocity[:, 3].detach())
        if hasattr(self, '_prev_cmd_vx'):
            self._prev_cmd_vx.copy_(used_commands[:, 0].detach())
        mix = getattr(self, 'mix', None)
        if getattr(self, 'training', False) and hasattr(self, 'ledge') and mix is not None:
            self.landing_pitch = angles[:, 0]
            self.landing_rate = velocity[:, 1]
            self.landing_roll = angles[:, 1]
            self.landing_roll_rate = velocity[:, 0]
            reward = reward - mix.penalty(self, truth)
            straight = (self.course[:, 0] == 0) & (self.targets[:, 2].abs() < .02) & (used_commands[:, 2].abs() < .02)
            reward = reward - mix.global_cost(
                velocity[:, 2] - used_commands[:, 2], truth[:, 5:7],
                self.course[:, 0] == 0, angles[:, 1], velocity[:, 0], straight, self.actions,
            )
        if self.config.get('only_positive_rewards', False) and getattr(self, 'curriculum', None) is not None:
            if getattr(self, 'training', False) and hasattr(self, 'ledge') and mix is not None:
                raw = reward
                reward = mix.shape_landing(self, raw, failure)
                mix.floor_stats(self, reward, failure, raw)
            reward = self.curriculum.floor_motion_reward(
                reward, self.targets, used_commands, self.command_age_steps, failure)
        return reward, legs_error

    def _integrate(self):
        """One fixed policy period; all physics and execution remain on CUDA."""
        self.last_regen_j.zero_()
        self.last_speed_peak.zero_()
        self.last_torque_peak.zero_()
        for tick in range(self.substeps):
            if tick % self.substeps_per_exec == 0:
                self.execution.prepare(self.actions, self.sensor.sample, self.execution.feedback_q,
                    self.execution.feedback_v, self.c, self.budget >= self.robot.hip_peak_duration_s,
                    self.targets, self.commands, heading_error_rad=self._segment_heading,
                    position_error_m=self._segment_position)
            _, velocity = self.joints()
            torque = self.execution.apply_substep(self.budget >= self.robot.hip_peak_duration_s)
            self.last_regen_j += (-torque * velocity).clamp_min(0) * self.physics_dt
            torch.maximum(self.last_speed_peak, velocity.abs(), out=self.last_speed_peak)
            torch.maximum(self.last_torque_peak, torque.abs(), out=self.last_torque_peak)
            # Thermal protection has measured current and nominal Kt on the
            # robot; it must not read the hidden randomized plant strength.
            estimated_hip_torque = self.execution.applied_iq[:, :4] * self.execution.contract.config.hip_kt_nm_a
            self.budget += (estimated_hip_torque.abs() > self.robot.hip_continuous_nm) * self.physics_dt
            self._current_samples[:, tick].copy_(self.execution.applied_iq)
            if hasattr(self, '_hip_nm'):
                self._hip_nm[:, tick].copy_(torque[:, :4])
            if hasattr(self, '_wheel_nm'):
                self._wheel_nm[:, tick].copy_(torque[:, 4:])
            self.physics.step(torque)
            _, rates = self.joints()
            self._wheel_samples[:, tick].copy_(rates[:, 4:] * self._wheel_signs)
            # Resets occur only at aligned policy boundaries, preserving this
            # 1kHz schedule for every row. Core keeps its own per-row tick state.
            if (tick + 1) % self.feedback_substeps == 0:
                self.physics.forward()
                q, v = self.joints()
                self.execution.capture_feedback(q, v, self.truth())
                # The low-pass wheel feedback is formed first. All 500Hz
                # control and 100Hz Actor/outer-loop reads share this measured
                # snapshot, with one physical delay and one noise/bias model.
                index = (tick + 1) // self.feedback_substeps - 1
                self.sensor.advance(self.execution.feedback_sensors, self._sensor_noise[index])
                if getattr(self, 'spatial', False):
                    self.spatial_sensor.advance(self._spatial_auxiliary(), self._spatial_noise[index])
            else:
                self.execution.capture_feedback()
        self.physics.forward()

    def _clip_actions(self, actions):
        return (actions.clamp(-100, 100) if self.rainforce is None else
            clip_actor_actions(actions, self.rainforce.contract.config))

    def step(self, actions):
        if self.closed:
            raise RuntimeError('Environment is closed')
        if actions.shape != (self.num_envs, 6) or actions.device != torch.device(self.device):
            raise ValueError('Actions must have shape [num_envs,6] on the CUDA task device')
        if not bool(torch.isfinite(actions).all()):
            raise ValueError('Actions must be finite')
        self.raw_actions.copy_(actions.detach())
        self.actions.copy_(self._clip_actions(actions.detach()))
        used_commands = self.commands.clone()
        curriculum = getattr(self, 'curriculum', None)
        if curriculum is not None:
            curriculum.push(self)
        # Random draws stay outside the captured execution graph. The graph
        # consumes fixed indices from this persistent CUDA input buffer.
        self._sensor_noise.copy_(self.sensor.sample_noise(self.feedback_samples_per_policy))
        if getattr(self, 'spatial', False):
            self._spatial_noise.copy_(self.spatial_sensor.sample_noise(self.feedback_samples_per_policy))
        if self._graph_can_groups != self.execution.can_groups:
            self._capture_execution_graph()
        if self._segment_heading is not None:
            self._segment_heading.copy_(self.hold.heading_error_rad())
        if self._segment_position is not None:
            self._segment_position.copy_(self.hold.position_error_m())
        if self._execution_graph is None:
            self._integrate()
        else:
            with self.physics._stream_scope():
                self._execution_graph.replay()
        angles, velocity = self.physical()
        world_velocity, body_velocity = self.physics.root_velocities()
        truth = self.truth()
        finite = (torch.isfinite(self.physics.qpos).all(-1)
            & torch.isfinite(self.physics.qvel).all(-1) & torch.isfinite(angles).all(-1)
            & torch.isfinite(truth).all(-1))
        overflow = getattr(self.physics, 'overflow', torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int32)).clone()
        if overflow.shape != (self.num_envs,):
            raise RuntimeError('Expected per-world MuJoCo Warp overflow bitmask')
        tilt = .35 if self.config.get('balance_training') else .7
        pitch_limit = self.config.get('termination_pitch_rad', tilt)
        roll_limit = self.config.get('termination_roll_rad', tilt)
        if not (0 < pitch_limit <= math.pi and 0 < roll_limit <= math.pi):
            raise ValueError('Invalid axis termination angles')
        reasons = dict(pitch=angles[:, 0].abs() > pitch_limit, roll=angles[:, 1].abs() > roll_limit,
            nonfinite=~finite, execution_guard=self.execution.guard_mask != 0,
            gpu_overflow=overflow != 0)
        if hasattr(self.physics, 'closure_failure'):
            reasons['loop_closure'] = self.physics.closure_failure()
        mix = getattr(self, 'mix', None)
        if getattr(self, 'training', False) and hasattr(self, 'ledge') and mix is not None:
            self.heading_error = mix.heading(self)
            reasons['terrain_heading'] = self.heading_error.abs() > 0.6108652381980153
        failure = torch.stack(list(reasons.values())).any(0)
        reward, legs_error = self._reward(
            angles, velocity, truth, failure, used_commands, world_xy_velocity=world_velocity[:, 3:5])
        if self.scenario_coverage is not None:
            released = None
            if self.motion_start_steps:
                release_steps = getattr(self, 'scenario_release_steps', self.motion_start_steps)
                released = self.episode_length_buf >= release_steps
                if getattr(self, 'rolling_start_fraction', 0.):
                    released |= self.rolling_start
            self.scenario_coverage.record(used_commands, velocity, legs_error, failure,
                failure | (self.episode_length_buf + 1 >= self.max_episode_length), released=released)
        reward = torch.where(finite, reward, torch.full_like(reward, -100.))
        self.episode_length_buf += 1
        timeout = self.episode_length_buf >= self.max_episode_length
        if getattr(self, 'training', False) and hasattr(self, 'ledge') and mix is not None:
            timeout |= (self.course[:, 0] > 0) & (self.episode_length_buf >= mix.timeout_steps(self))
        done = failure | timeout
        self.returns += reward
        if curriculum is None:
            self._advance_targets(done)
        else:
            curriculum.advance(self, used_commands, body_velocity[:, 3], failure, timeout)
            if getattr(self, 'training', False) and hasattr(self, 'ledge') and mix is not None:
                mix.command(self)
        if getattr(self, 'v3_slew', None) is not None:
            self.commands.copy_(self.v3_slew.step(self.commands, self.targets, self.dt))
            sc_cfg = self.config.get('v3_smooth_cruise') or {}
            fast_lanes = int(sc_cfg.get('fast_step_lanes', 0))
            if self.training and fast_lanes > 0 and hasattr(self, 'lane'):
                fast = (self.lane < fast_lanes) & (self.course[:, 0] == 0)
                if bool(fast.any()):
                    eff_l = torch.maximum(self.commands[:, 3], self.targets[:, 3])
                    vmax, _, _ = height_adaptive_envelope(eff_l, self.v3_slew.envelope)
                    fast_tgt = torch.clamp(self.targets[:, 0], -vmax, vmax)
                    fast_vx = self.commands[:, 0] + 0.28 * (fast_tgt - self.commands[:, 0])
                    self.commands[:, 0] = torch.where(fast, fast_vx, self.commands[:, 0])
                    self.v3_slew.ramp_vx.copy_(torch.where(fast, fast_vx, self.v3_slew.ramp_vx))
        else:
            limits = self.config['commands']
            slew = getattr(self, 'preview_slew', slew_commands)
            self.commands.copy_(slew(self.commands, self.targets, self.dt,
                limits.get('linear_acceleration', .8), limits.get('yaw_acceleration', 2.5),
                limits.get('leg_length_rate', .01),
                linear_stop_with_yaw=limits.get('linear_stop_with_yaw', False),
                linear_stop_deceleration=limits.get('linear_stop_deceleration'),
                reverse_stop_deceleration=limits.get('reverse_stop_deceleration')))
        obs = self.observe()
        self._update_critic()
        quat = self.physics.xquat[:, self.base].clone()
        w, x, y, z = quat.unbind(-1)
        gap = self._loop_gap()
        info = dict(time_outs=timeout & ~failure, physical_failures=failure.clone(),
            simulation_invalid=(~finite | (overflow != 0)).clone(),
            mechanical_failures=(reasons['pitch'] | reasons['roll'] | reasons['execution_guard']).clone(),
            termination_reasons={k: v.clone() for k, v in reasons.items()},
            terminal_observation=obs.clone(), angles=angles.clone(), velocity=velocity.clone(),
            leg_error=legs_error, pre_reset_commands=used_commands,
            policy_action_raw=self.raw_actions.clone(), policy_action_used=self.actions.clone(),
            ramp_success=torch.zeros_like(done),
            parked_command=((self.commands[:, :3].abs().amax(-1) < .02)
                            & (self.targets[:, :3].abs().amax(-1) < 1e-5)))
        if getattr(self, 'spatial', False):
            info['terminal_critic_observation'] = self.privileged_obs.clone()
        if hasattr(self, 'action_regularization'):
            info['action_regularization'] = dict(
                action_rate=self.action_regularization.last_action_rate.clone(),
                action_smooth=self.action_regularization.last_action_smooth.clone())
        info['balance'] = dict(position=self.physics.xpos[:, self.base, :2].clone(),
            angles=angles.clone(), linear=body_velocity[:, 3:].clone(),
            world_linear=world_velocity[:, 3:].clone(), angular=body_velocity[:, :3].clone(),
            root_quaternion=quat, root_quaternion_wxyz=quat.clone(),
            yaw=torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
            legs=truth[:, 5:7].clone(), loop_error=gap,
            speed_peak=self.last_speed_peak.clone(), torque_peak=self.last_torque_peak.clone())
        info['rainforce'] = {key: value.clone() for key, value in self.execution.last.items()}
        info['rainforce'].update(ideal_iq_feedback_a=self.execution.applied_iq.clone(),
            simulated_iq_feedback_a=self.execution.applied_iq.clone(),
            ideal_iq_feedback_substeps_a=self._current_samples.clone(),
            forward_wheel_substeps_rad_s=self._wheel_samples.clone(),
            diagnostic_root_pose=torch.cat((self.physics.xpos[:, self.base], quat), -1).clone())
        info['gpu_physics'] = dict(self.physics.metadata)
        info['gpu_physics']['overflow'] = overflow
        ids = done.nonzero().flatten()
        if len(ids):
            info['episode'] = dict(length=self.episode_length_buf[ids].float().mean(), reward=self.returns[ids].mean())
            # terminal_observation is the full pre-reset batch, as required by
            # PPO's no-ID path. Sparse IDs with a full tensor are ambiguous.
            info['done_env_ids'] = ids.clone()
            self.reset_ids(ids)
            obs = self.observe(False, ids=ids)
            self._update_critic(ids)
        return obs, getattr(self, 'privileged_obs', None), reward, done, info

    def close(self):
        self.closed = True
        close = getattr(self.physics, 'close', None)
        if close is not None:
            close()
