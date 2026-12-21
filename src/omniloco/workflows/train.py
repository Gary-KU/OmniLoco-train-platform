"""Train the shared position/velocity standing task in either simulator."""

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def compatible_continuous_change(previous, requested):
    """Reject differences outside the motion sampler, including dynamics and rewards."""
    if not all(c.get('continuous_curriculum') and c['commands'].get('random_commands')
               and not c['commands'].get('scenario_coverage') for c in (previous, requested)):
        return False
    normalized = deepcopy(requested)
    for section, fields in (
        ('commands', ('command_resample_seconds', 'zero_command_fraction', 'yaw_speed_range')),
        ('continuous_curriculum', ('speed_limits', 'min_speed_m_s', 'duration_range_s')),
    ):
        for k in fields:
            normalized[section].pop(k, None)
            if k in previous[section]:
                normalized[section][k] = previous[section][k]
    period = requested['commands']['command_resample_seconds']
    return (normalized == previous and period > 0
            and requested['continuous_curriculum']['duration_range_s'] == [period, period])


def apply_controller_override(config, controller, height, robot=None):
    """Preserve a recipe for a redundant name; an explicit profile always replaces it."""
    if controller is None:
        return False
    execution = config.get('execution')
    current = (execution.get('type', 'direct_pd') if execution is not None else
               'rainforce' if config.get('rainforce') is not None else None)
    explicit_profile = isinstance(controller, Path) or str(controller).endswith('.json')
    if not explicit_profile and str(controller) == current:
        return False
    from omniloco.config import standing_config
    rebuilt = standing_config(height, robot=robot, controller=controller)
    config.pop('rainforce', None)
    config.pop('execution', None)
    for key in ('rainforce', 'execution'):
        if key in rebuilt:
            config[key] = rebuilt[key]
    return True


SENSOR_MEASUREMENT_KEYS = (
    'measurement_model', 'sample_period_s', 'policy_period_s',
    'policy_delay_steps', 'noise_draw_schedule',
)


def configure_sensor_measurement(config, backend):
    """Record the sampling semantics used by these backends, independent of recipe age."""
    schedules = {'mujoco_warp': 'policy_block_v1', 'isaacgym': 'feedback_inline_v1'}
    if backend not in schedules:
        raise ValueError('Unsupported training sensor backend: %s' % backend)
    execution = config.get('execution')
    controller = execution if execution is not None else config.get('rainforce', {})
    sample_period = controller.get('feedback_period_s', .001)
    sim_dt = config.get('sim', {}).get('dt')
    decimation = config.get('control', {}).get('decimation')
    delay = config['sensors'].get('delay_steps')
    if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
            for v in (sim_dt, sample_period))
            or isinstance(decimation, bool) or not isinstance(decimation, int) or decimation < 1
            or isinstance(delay, bool) or not isinstance(delay, int) or not 0 <= delay <= 10):
        raise ValueError('Sensor measurement requires valid simulation, feedback and policy-delay clocks')
    policy_period = sim_dt * decimation
    ratio = policy_period / sample_period
    if (not math.isfinite(policy_period) or ratio < 1
            or not math.isclose(ratio, round(ratio), rel_tol=0., abs_tol=1e-8)):
        raise ValueError('Policy period must contain an integer number of sensor feedback samples')
    spatial = config['sensors'].get('schema') == 'mylegwheel_spatial_sequence_v1'
    model = dict(measurement_model=('feedback_shared_spatial_v1' if spatial else 'feedback_shared_v1'), sample_period_s=sample_period,
                 policy_period_s=policy_period, policy_delay_steps=delay,
                 noise_draw_schedule='policy_block_v1' if spatial else schedules[backend])
    config['sensors'].update(model)
    return model


def validate_sensor_measurement_transfer(source_config, measurement, *, actor_only=False):
    """Changing measurement semantics requires a fresh critic/optimizer; never rewrite the source."""
    saved = {key: deepcopy(source_config.get('sensors', {}).get(key)) for key in SENSOR_MEASUREMENT_KEYS}
    if saved == measurement:
        return None
    if not actor_only:
        raise ValueError('Checkpoint sensor measurement semantics differ or are unversioned; use --actor-only')
    return dict(from_sensor_measurement=saved, to_sensor_measurement=deepcopy(measurement),
                actor_only_required=True)


def is_forward_scenario_grid_change(saved, requested):
    """Permit an explicit change to forward targets while keeping the task contract."""
    old_grid = saved.get("scenario_coverage")
    new_grid = requested.get("scenario_coverage")
    if not (saved.get("random_commands") and requested.get("random_commands")
            and isinstance(old_grid, dict) and isinstance(new_grid, dict)):
        return False
    if saved == requested:
        return False
    normalized = deepcopy(requested)
    for key in ("forward_speeds", "randomize_forward_within_grid", "fixed_forward_speeds", "straight_reset_pair"):
        if key in old_grid:
            normalized["scenario_coverage"][key] = old_grid[key]
        else:
            normalized["scenario_coverage"].pop(key, None)
    normalized["forward_speed_range"] = saved.get("forward_speed_range")
    return normalized == saved


def is_yaw_scenario_grid_change(saved, requested):
    """Permit changing the yaw scenarios without changing other command parameters."""
    old_grid = saved.get("scenario_coverage")
    new_grid = requested.get("scenario_coverage")
    if not (saved.get("random_commands") and requested.get("random_commands")
            and isinstance(old_grid, dict) and isinstance(new_grid, dict)
            and "yaw_rates" in old_grid and "yaw_rates" in new_grid
            and old_grid["yaw_rates"] != new_grid["yaw_rates"]):
        return False
    normalized = deepcopy(requested)
    normalized["scenario_coverage"]["yaw_rates"] = old_grid["yaw_rates"]
    return normalized == saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["isaacgym", "mujoco", "mujoco_warp"], required=True)
    parser.add_argument(
        "--experiment",
        help=(
            "Experiment recipe name in configs/experiments/, JSON recipe path, "
            "or a previously saved resolved_config.json"
        ),
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted config override (repeatable), e.g. env.control.leg_kd=0.04",
    )
    parser.add_argument("--device")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--height", type=float)
    parser.add_argument(
        "--robot",
        help="Optional robot name or JSON path (default: configs/wheelleg/robot.json)",
    )
    parser.add_argument(
        "--controller",
        help="Execution chain: 'rainforce', 'direct_pd', or path to a controller JSON",
    )
    parser.add_argument(
        "--episode-seconds",
        type=float,
        help="Physical episode horizon; resets never add standing time",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Resume matching networks and optimizers; --actor-only discards Critic/optimizer",
    )
    parser.add_argument("--transfer-wheel-profile", action="store_true",
        help="Transfer Warp sequence Actor and encoder with fresh Critic and optimizers to an explicit wheel profile")
    parser.add_argument(
        "--actor-only",
        action="store_true",
        help="Reinitialize Critic/optimizer even for the same backend",
    )
    parser.add_argument(
        "--allow-forward-scenario-grid-change", action="store_true",
        help="Resume MuJoCo Warp networks and optimizers while starting coverage for a new forward speed grid",
    )
    parser.add_argument(
        "--allow-yaw-scenario-grid-change", action="store_true",
        help="Resume MuJoCo Warp networks and optimizers while starting coverage for a new yaw-rate grid",
    )
    parser.add_argument(
        "--allow-scenario-start-change", action="store_true",
        help="Resume MuJoCo Warp networks and optimizers while starting coverage for a new scenario release time",
    )
    slew_transition = parser.add_mutually_exclusive_group()
    slew_transition.add_argument(
        "--allow-linear-acceleration-change", action="store_true",
        help="Resume MuJoCo Warp networks and optimizers with a new linear command acceleration",
    )
    slew_transition.add_argument(
        "--allow-linear-stop-deceleration-change", action="store_true",
        help="Resume MuJoCo Warp networks and optimizers with a new linear stop deceleration",
    )
    slew_transition.add_argument(
        "--allow-reverse-stop-deceleration-change", action="store_true",
        help="Resume MuJoCo Warp networks and optimizers with a new reverse stop deceleration",
    )
    parser.add_argument(
        "--hip-current-tau-s",
        type=float,
        help="Experimental physical hip current time constant (seconds)",
    )
    parser.add_argument(
        "--wheel-current-tau-s",
        type=float,
        help="Experimental physical wheel current time constant (seconds)",
    )
    parser.add_argument("--can-sync-delay-s", type=float,
                        help="Simulated simultaneous CAN command delivery delay, not send period")
    parser.add_argument("--parked-wheel-speed-target", type=float,
                        help="Training-only soft wheel speed target in rad/s after 7 seconds")
    parser.add_argument("--position-kp", type=float, help="Encoder parking position gain (1/s)")
    parser.add_argument("--leg-kd", type=float, help="Experimental hip PD damping")
    parser.add_argument(
        "--leg-differential-kd",
        type=float,
        help="Experimental differential hip damping",
    )
    parser.add_argument(
        "--startup-balance-candidate",
        action="store_true",
        help="Simulation-only tested startup feedback and nominal 5ms current settling model",
    )
    parser.add_argument(
        "--startup-assistance",
        choices=["full", "short", "direct"],
        help=(
            "Startup curriculum stage; requires --startup-balance-candidate; "
            "direct removes separate balance feedback"
        ),
    )
    parser.add_argument(
        "--critic-warmup",
        type=int,
        default=0,
        help="Freeze transferred Actor while training fresh Critic",
    )
    parser.add_argument(
        "--disable-wheel-speed-stop",
        action="store_true",
        help="Simulation-only: remove absolute wheel overspeed stop; never deploy such checkpoints to MCU",
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--log-root", type=Path, default=ROOT / "logs/balance_training")
    parser.add_argument('--low-speed-teacher', type=Path,
                        help='Frozen compatible checkpoint for straight low-speed rehearsal')
    parser.add_argument('--teacher-weight', type=float, help='Normalized imitation loss coefficient')
    parser.add_argument('--disable-teacher', action='store_true', help='Explicitly drop inherited rehearsal')
    parser.add_argument('--resume-standing-curriculum', action='store_true',
                        help='Resume standing-only Warp grid weights and Adam in continuous locomotion')
    parser.add_argument('--resume-continuous-curriculum', action='store_true',
                        help='Keep networks and Adam, restart coverage for revised continuous command ranges')
    args = parser.parse_args()
    if args.backend == "mujoco":
        args.backend = "mujoco_warp"

    if args.backend == "isaacgym":
        import isaacgym  # noqa: F401  # must precede torch
    import torch
    import math

    from omniloco.core.control.rainforce import (
        action_contract,
        validate_checkpoint_action_transfer,
    )
    from omniloco.core.model.geometry import asset_fingerprint
    from omniloco.learning.ppo_trainer import PPOTrainer
    from omniloco.learning.checkpoints import validate_model_fingerprint
    from omniloco.backends import make_environment
    from omniloco.config import (
        apply_run_overrides,
        load_acceptance_config,
        load_experiment_config,
        standing_config,
        training_config,
    )
    from omniloco.core.rewards.model_response import (
        STARTUP_CURRENT_TAU_S,
        apply_startup_assistance_profile,
        apply_trial_damping,
        motor_model_for_trial,
    )
    from omniloco.core.rewards.standing import LOW_SPEED_TRACKING
    explicit_run = [f"run.{key}={json.dumps(value)}" for key, value in (
        ("height", args.height), ("iterations", args.iterations),
        ("rollout_steps", args.rollout_steps), ("seed", args.seed),
        ("episode_seconds", args.episode_seconds), ("learning_rate", args.learning_rate),
    ) if value is not None]

    if args.experiment:
        exp = load_experiment_config(args.experiment, overrides=args.override)
        exp = apply_run_overrides(exp, explicit_run)
        run_cfg = exp["run"]
        height = float(args.height if args.height is not None else run_cfg["height"])
        iterations = int(
            args.iterations if args.iterations is not None else run_cfg["iterations"]
        )
        rollout_steps = int(
            args.rollout_steps
            if args.rollout_steps is not None
            else run_cfg["rollout_steps"]
        )
        seed = int(args.seed if args.seed is not None else run_cfg["seed"])
        episode_seconds = float(
            args.episode_seconds
            if args.episode_seconds is not None
            else run_cfg["episode_seconds"]
        )
        learning_rate = float(
            args.learning_rate
            if args.learning_rate is not None
            else run_cfg["learning_rate"]
        )
        robot_spec_ref = args.robot or exp.get("robot")
        config = exp["env"]
        train_cfg = exp["train"]
        acceptance_cfg = exp["acceptance"]
        experiment_name = exp["name"]
        apply_controller_override(config, args.controller, height, robot_spec_ref)
        if args.robot is not None:
            config["robot"] = args.robot
        config["env"]["initial_leg_length"] = height
        if not config["commands"].get("random_commands"):
            config["commands"]["command"] = [0.0, 0.0, 0.0, height]
            config["commands"]["leg_length_range"] = [height, height]
    else:
        height = 0.09 if args.height is None else args.height
        iterations = 200 if args.iterations is None else args.iterations
        rollout_steps = 256 if args.rollout_steps is None else args.rollout_steps
        seed = 42 if args.seed is None else args.seed
        episode_seconds = 80.0 if args.episode_seconds is None else args.episode_seconds
        learning_rate = 3e-4 if args.learning_rate is None else args.learning_rate
        robot_spec_ref = args.robot
        controller_name = args.controller or "rainforce"
        experiment_name = f"adhoc_{controller_name}"
        config = standing_config(
            height, robot=robot_spec_ref, controller=controller_name
        )
        train_cfg = training_config(rollout_steps, learning_rate)
        acceptance_cfg = load_acceptance_config()
        if args.override:
            bundled = apply_run_overrides(
                dict(
                    env=config,
                    train=train_cfg,
                    acceptance=acceptance_cfg,
                    run=dict(
                        height=height,
                        iterations=iterations,
                        rollout_steps=rollout_steps,
                        seed=seed,
                        episode_seconds=episode_seconds,
                        learning_rate=learning_rate,
                    ),
                ),
                [*args.override, *explicit_run],
            )
            config = bundled["env"]
            train_cfg = bundled["train"]
            acceptance_cfg = bundled["acceptance"]
            height = float(bundled["run"]["height"])
            iterations = int(bundled["run"]["iterations"])
            rollout_steps = int(bundled["run"]["rollout_steps"])
            seed = int(bundled["run"]["seed"])
            episode_seconds = float(bundled["run"]["episode_seconds"])
            learning_rate = float(bundled["run"]["learning_rate"])
        run_cfg = bundled["run"] if args.override else {}

    if (not 0.08 <= height <= 0.10 or min(iterations, rollout_steps) < 1 or
            not math.isfinite(episode_seconds) or episode_seconds <= 0 or
            not math.isfinite(learning_rate) or learning_rate <= 0):
        parser.error("height must be 0.08..0.10 m; iterations/rollout must be positive")
    slew_key = next((key for key, enabled in (
        ("linear_acceleration", args.allow_linear_acceleration_change),
        ("linear_stop_deceleration", args.allow_linear_stop_deceleration_change),
        ("reverse_stop_deceleration", args.allow_reverse_stop_deceleration_change),
    ) if enabled), None)
    if slew_key is not None and (not args.checkpoint or args.actor_only):
        parser.error(f"{slew_key} transition requires a full checkpoint resume")
    if not 0 <= args.critic_warmup < iterations or (
        args.critic_warmup and (not args.checkpoint or not args.actor_only)
    ):
        parser.error(
            "Critic warmup requires an actor-only checkpoint transfer and fewer steps than total iterations"
        )
    if args.startup_assistance and not args.startup_balance_candidate:
        parser.error("--startup-assistance requires --startup-balance-candidate")

    response_override = args.startup_balance_candidate or any(
        v is not None
        for v in (
            args.hip_current_tau_s,
            args.wheel_current_tau_s,
            args.leg_kd,
            args.leg_differential_kd,
            args.can_sync_delay_s,
            args.parked_wheel_speed_target,
            args.position_kp,
        )
    )
    if response_override and args.checkpoint and not args.actor_only:
        parser.error(
            "An actuator/PD change with a checkpoint requires --actor-only to discard the old critic and optimizer"
        )

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    same_backend = not args.experiment or exp.get("backend", args.backend) == args.backend
    device = args.device or (run_cfg.get("device") if same_backend else None) or "cuda:0"
    count = args.num_envs if args.num_envs is not None else (run_cfg.get("num_envs") if same_backend else None)
    count = 512 if count is None else int(count)
    if count < 1:
        parser.error("num-envs must be positive")
    robot_spec_ref = config.get("robot", robot_spec_ref)
    expected_fingerprint = asset_fingerprint(robot_spec_ref)
    sensor_measurement = configure_sensor_measurement(config, args.backend)
    gym_spatial = args.backend == 'isaacgym' and config['sensors'].get('schema') == 'mylegwheel_spatial_sequence_v1'
    release_signal = config.get('release_signal_observation', False)
    if type(release_signal) is not bool or (release_signal and (
            (args.backend != 'mujoco_warp' and not gym_spatial) or 'rainforce' not in config
            or train_cfg['policy'].get('policy_class') != 'spatial_sequence_v1'
            or config['sensors'].get('schema') != 'mylegwheel_spatial_sequence_v1')):
        parser.error('Release signal observation requires a MuJoCo Warp Rainforce spatial policy')
    if release_signal:
        train_cfg['policy']['release_signal'] = True
    contract = (
        action_contract(config["rainforce"], environment_config=config)
        if "rainforce" in config
        else dict(
            version=config["execution"].get("action_interface", "position_velocity_v1"),
            controller=config["execution"].get("type", "direct_pd"),
            actor_shape=[1, 6],
            observation_shape=[1, 132],
        )
    )

    source = None
    expand_release_signal = False
    forward_grid_changed = False
    yaw_grid_changed = False
    scenario_start_changed = False
    linear_slew_transition = None
    action_contract_override = None
    sensor_measurement_override = None
    low_speed_training = config.get("balance_training") == LOW_SPEED_TRACKING
    fudan_tracking = config.get('fudan_velocity_tracking', False)
    if not isinstance(fudan_tracking, bool):
        parser.error('fudan_velocity_tracking must be a boolean')
    if fudan_tracking and ((args.backend != 'mujoco_warp' and not gym_spatial) or not config['commands'].get('random_commands')):
        parser.error('Fudan velocity tracking requires MuJoCo Warp with locomotion commands')
    forward_tracking_width = config.get('fudan_forward_tracking_width_m_s')
    if forward_tracking_width is not None and (
        not fudan_tracking or type(forward_tracking_width) not in (int, float)
        or not math.isfinite(forward_tracking_width) or not 0 < forward_tracking_width <= 0.5
    ):
        parser.error('fudan_forward_tracking_width_m_s requires Fudan tracking and a width in (0, 0.5]')
    forward_tracking_weight = config.get('fudan_forward_tracking_weight', 1.0)
    if (type(forward_tracking_weight) not in (int, float)
            or not math.isfinite(forward_tracking_weight) or forward_tracking_weight <= 0
            or (forward_tracking_weight != 1.0 and not fudan_tracking)):
        parser.error('fudan_forward_tracking_weight must be positive and requires Fudan tracking when set away from 1')
    forward_huber_weight = config.get('fudan_forward_huber_weight')
    if forward_huber_weight is not None and (
        not fudan_tracking or type(forward_huber_weight) not in (int, float)
        or not math.isfinite(forward_huber_weight) or forward_huber_weight <= 0
    ):
        parser.error('fudan_forward_huber_weight must be positive and requires Fudan tracking')
    positive_forward_huber_weight = config.get('fudan_positive_forward_huber_weight')
    if positive_forward_huber_weight is not None and (
        forward_huber_weight is None or type(positive_forward_huber_weight) not in (int, float)
        or not math.isfinite(positive_forward_huber_weight) or positive_forward_huber_weight <= 0
    ):
        parser.error('fudan_positive_forward_huber_weight must be positive and requires the base Huber weight')
    high_speed_tracking_bonus = config.get('fudan_high_speed_tracking_bonus')
    if high_speed_tracking_bonus is not None and (
        forward_huber_weight is None or type(high_speed_tracking_bonus) not in (int, float)
        or not math.isfinite(high_speed_tracking_bonus) or high_speed_tracking_bonus <= 0
    ):
        parser.error('fudan_high_speed_tracking_bonus must be positive and requires the base Huber weight')
    high_speed_blend_width = config.get('fudan_high_speed_blend_width', 0.)
    if (type(high_speed_blend_width) not in (int, float)
            or not math.isfinite(high_speed_blend_width) or high_speed_blend_width < 0
            or (high_speed_blend_width > 0 and high_speed_tracking_bonus is None)):
        parser.error('fudan_high_speed_blend_width requires a nonnegative width and the high-speed tracking bonus')
    high_speed_pitch_cost_weight = config.get('high_speed_pitch_cost_weight')
    if high_speed_pitch_cost_weight is not None and (
        high_speed_tracking_bonus is None or type(high_speed_pitch_cost_weight) not in (int, float)
        or not math.isfinite(high_speed_pitch_cost_weight) or high_speed_pitch_cost_weight <= 0
    ):
        parser.error('high_speed_pitch_cost_weight must be positive and requires high-speed tracking')
    near_start = config.get('near_target_pitch_cost_start_rad')
    if near_start is not None and (high_speed_pitch_cost_weight is None
            or type(near_start) not in (int, float) or not 0 < near_start < .14):
        parser.error('near_target_pitch_cost_start_rad requires pitch cost and a value in (0, .14)')
    reverse_only = config.get('near_target_pitch_reverse_only', False)
    if type(reverse_only) is not bool or (reverse_only and near_start is None):
        parser.error('near_target_pitch_reverse_only must be boolean and requires a near-target pitch cost when enabled')
    pitch_conflict_weight = config.get('high_speed_pitch_conflict_weight')
    if pitch_conflict_weight is not None and (
        high_speed_tracking_bonus is None or type(pitch_conflict_weight) not in (int, float)
        or not math.isfinite(pitch_conflict_weight) or pitch_conflict_weight <= 0
    ):
        parser.error('high_speed_pitch_conflict_weight must be positive and requires high-speed tracking')
    rolling_start_fraction = config.get('high_speed_rolling_start_fraction', 0.)
    if (type(rolling_start_fraction) not in (int, float)
            or not math.isfinite(rolling_start_fraction) or not 0 <= rolling_start_fraction <= 1
            or (rolling_start_fraction > 0 and not (
                args.backend == 'mujoco_warp' and config['commands'].get('random_commands')
                and isinstance(config['commands'].get('scenario_coverage'), dict)))):
        parser.error('high_speed_rolling_start_fraction requires a fraction in [0, 1] and MuJoCo Warp scenario training')
    takeoff_curriculum = config.get('high_speed_takeoff_curriculum')
    if takeoff_curriculum is not None and (
        not isinstance(takeoff_curriculum, dict) or set(takeoff_curriculum) != {'speed_m_s', 'hold_seconds'}
        or any(type(value) not in (float, int) or not math.isfinite(value) for value in takeoff_curriculum.values())
        or args.backend != 'mujoco_warp' or not config['commands'].get('random_commands')
        or not isinstance(config['commands'].get('scenario_coverage'), dict) or rolling_start_fraction
    ):
        parser.error('high_speed_takeoff_curriculum requires speed_m_s and hold_seconds in MuJoCo Warp scenario training')
    release_parking_speed_weight = config.get('release_parking_speed_weight', 0.)
    if (type(release_parking_speed_weight) not in (int, float)
            or not math.isfinite(release_parking_speed_weight) or release_parking_speed_weight < 0
            or (release_parking_speed_weight > 0 and
                not (fudan_tracking and config.get('locomotion_stationary_from_targets', False)))):
        parser.error('release_parking_speed_weight must be nonnegative and requires target-gated locomotion rewards when enabled')
    release_parking_initial_speed_weight = config.get('release_parking_initial_speed_weight', 0.)
    if (type(release_parking_initial_speed_weight) not in (int, float)
            or not math.isfinite(release_parking_initial_speed_weight)
            or release_parking_initial_speed_weight < 0
            or (release_parking_initial_speed_weight > 0 and
                not (release_parking_speed_weight > 0 and release_signal))):
        parser.error('release_parking_initial_speed_weight requires a nonnegative weight, the release reward, and the release observation')
    reverse_release_distance_weight = config.get('reverse_release_distance_weight', 0.)
    if (type(reverse_release_distance_weight) not in (int, float)
            or not math.isfinite(reverse_release_distance_weight)
            or reverse_release_distance_weight < 0
            or (reverse_release_distance_weight > 0 and not (release_parking_speed_weight > 0 and release_signal))):
        parser.error('reverse_release_distance_weight requires a nonnegative weight, the release reward, and the release observation')
    zero_command_speed_weight = config.get('zero_command_speed_weight', 0.)
    if (type(zero_command_speed_weight) not in (int, float)
            or not math.isfinite(zero_command_speed_weight) or zero_command_speed_weight < 0
            or (zero_command_speed_weight > 0 and (not fudan_tracking or release_parking_speed_weight > 0))):
        parser.error('zero_command_speed_weight must be nonnegative and requires Fudan tracking without the separate release speed penalty')
    if low_speed_training and args.backend != "mujoco_warp":
        parser.error("Low-speed tracking training requires the MuJoCo backend")
    if config.get('fresh_training_only') and (args.checkpoint or args.actor_only or args.critic_warmup):
        parser.error('This recipe requires fresh random initialization; checkpoint transfer and optimizer recovery are disabled')
    if gym_spatial and (not release_signal or not fudan_tracking or not config['commands'].get('scenario_coverage')):
        parser.error('PhysX spatial training requires the release signal and Fudan scenario coverage')
    if args.transfer_wheel_profile and (
            not args.checkpoint or not args.actor_only or args.backend != "mujoco_warp"
            or args.disable_wheel_speed_stop or args.critic_warmup or response_override
            or "rainforce" not in config or config.get("execution") is not None):
        parser.error("--transfer-wheel-profile requires Warp RainForce --actor-only and a checkpoint")
    continuous_change = args.resume_continuous_curriculum
    if continuous_change and (not args.checkpoint or args.actor_only or args.backend != 'mujoco_warp'
                              or args.resume_standing_curriculum or args.disable_wheel_speed_stop
                              or response_override or args.allow_yaw_scenario_grid_change
                              or args.allow_forward_scenario_grid_change or slew_key is not None):
        parser.error('Continuous curriculum change requires a matching full Warp resume')
    transition = args.resume_standing_curriculum
    if transition and (not args.checkpoint or args.actor_only or args.backend != 'mujoco_warp'
                       or not args.disable_teacher or args.disable_wheel_speed_stop or response_override):
        parser.error('Continuous transition requires full Warp resume with --disable-teacher')
    if args.checkpoint:
        source = torch.load(args.checkpoint, map_location=device, weights_only=False)
        validate_model_fingerprint(source, expected_fingerprint)
        sensor_measurement_override = validate_sensor_measurement_transfer(
            source['legged_gym_env_config'], sensor_measurement, actor_only=args.actor_only)
        saved_task = source["legged_gym_env_config"].get("balance_training")
        if (saved_task == LOW_SPEED_TRACKING or low_speed_training) and (
            saved_task != config.get("balance_training") or
            source["legged_gym_env_config"]["commands"] != config["commands"]
        ) and not args.actor_only:
            parser.error("Changing the low-speed training task or its commands requires --actor-only")
        saved_commands = source["legged_gym_env_config"]["commands"]
        if continuous_change:
            if (source.get('simulator') != 'mujoco_warp'
                    or source['training_config']['policy'] != train_cfg['policy']
                    or not compatible_continuous_change(source['environment_config'], config)):
                parser.error('Only continuous command sampling and speed stages may change')
        if transition:
            old = source['environment_config']
            expected_policy = dict(train_cfg['policy'], release_signal=True)
            unchanged = ('control', 'sensors', 'motor_model', 'domain_randomization',
                         'execution_randomization', 'action_regularization')
            if (source['simulator'] != 'mujoco_warp' or not saved_commands.get('scenario_coverage')
                    or not config.get('continuous_curriculum') or not config['commands']['random_commands']
                    or config['commands'].get('scenario_coverage') or not old.get('release_signal_observation')
                    or release_signal or train_cfg['policy'].get('release_signal')
                    or source['training_config']['policy'] != expected_policy
                    or any(config.get(k) != old.get(k) for k in unchanged)
                    or config['rainforce'] != dict(old['rainforce'], hip_blend_s=0.)
                    or config['friction_randomization'] != dict(old['friction_randomization'],
                        wheel_frictionloss_nm=config['friction_randomization']['wheel_frictionloss_nm'])):
                parser.error('Incompatible standing-to-continuous transfer')
        if slew_key is not None:
            requested_commands = config["commands"]
            fallback = saved_commands.get("linear_acceleration", .8)
            if slew_key == "reverse_stop_deceleration":
                stop_rate = saved_commands.get("linear_stop_deceleration")
                if stop_rate is not None:
                    fallback = stop_rate
            previous = saved_commands.get(slew_key)
            if previous is None:
                previous = fallback
            requested = requested_commands.get(slew_key)
            if not (
                args.backend == "mujoco_warp" == source.get("simulator")
                and saved_commands.get("random_commands")
                and isinstance(saved_commands.get("scenario_coverage"), dict)
                and type(requested) in (float, int)
                and math.isfinite(requested) and requested > 0
                and previous != requested
                and {k: v for k, v in saved_commands.items() if k != slew_key}
                == {k: v for k, v in requested_commands.items() if k != slew_key}
            ):
                parser.error(f"{slew_key} transition requires a matching MuJoCo Warp checkpoint and no other command changes")
            linear_slew_transition = dict(previous_m_s2=previous, current_m_s2=requested,
                                          coverage_counters_reset=True)
        if args.allow_scenario_start_change:
            requested_commands = config["commands"]
            start_key = "motion_start_seconds"
            scenario_start_changed = (
                args.backend == "mujoco_warp" == source.get("simulator")
                and not args.actor_only
                and saved_commands.get("random_commands")
                and isinstance(saved_commands.get("scenario_coverage"), dict)
                and saved_commands.get(start_key) != requested_commands.get(start_key)
                and {k: v for k, v in saved_commands.items() if k != start_key}
                == {k: v for k, v in requested_commands.items() if k != start_key}
            )
            if not scenario_start_changed:
                parser.error("Scenario start transition requires a matching MuJoCo Warp checkpoint and changes only to motion_start_seconds")
        if args.allow_forward_scenario_grid_change:
            forward_grid_changed = (
                args.backend == "mujoco_warp" == source.get("simulator")
                and not args.actor_only
                and is_forward_scenario_grid_change(saved_commands, config["commands"])
            )
            if not forward_grid_changed:
                parser.error("Forward scenario transition requires a matching MuJoCo Warp checkpoint and changes only to forward sampling")
        if args.allow_yaw_scenario_grid_change:
            yaw_grid_changed = (
                args.backend == "mujoco_warp" == source.get("simulator")
                and not args.actor_only
                and is_yaw_scenario_grid_change(saved_commands, config["commands"])
            )
            if not yaw_grid_changed:
                parser.error("Yaw scenario transition requires a matching MuJoCo Warp checkpoint and changes only to yaw_rates")
        if (source['legged_gym_env_config'].get('parking_pitch_trim') != config.get('parking_pitch_trim')
                and not args.actor_only):
            parser.error('Changing parking pitch preprocessing requires --actor-only')
        if (source['legged_gym_env_config'].get('drive_velocity_reference') != config.get('drive_velocity_reference')
                and not args.actor_only):
            parser.error('Changing drive velocity reference feedback requires --actor-only')
        if (saved_commands.get("random_commands") or config["commands"].get("random_commands")) and (
            saved_commands != config["commands"] and not args.actor_only and not transition and not continuous_change
            and not (forward_grid_changed or yaw_grid_changed or scenario_start_changed or linear_slew_transition is not None)
        ):
            parser.error("Changing locomotion commands requires --actor-only")
        if (source['legged_gym_env_config'].get('locomotion_stationary_from_targets', False)
                != config.get('locomotion_stationary_from_targets', False) and not args.actor_only):
            parser.error('Changing the locomotion reward stationary phase requires --actor-only')
        if "rainforce" in config:
            saved_environment = source["legged_gym_env_config"]
            expand_release_signal = release_signal and not saved_environment.get('release_signal_observation', False)
            if expand_release_signal and (
                args.actor_only or source.get('simulator') != 'mujoco_warp'
                or saved_environment['sensors'].get('schema') != 'mylegwheel_spatial_sequence_v1'
            ):
                parser.error('Release signal expansion requires full resume of a matching MuJoCo Warp spatial checkpoint')
            transfer_contract = (action_contract(config['rainforce'],
                environment_config=dict(config, release_signal_observation=False))
                if expand_release_signal else contract)
            if transition:
                transfer_contract = action_contract(config['rainforce'],
                    environment_config=dict(config, release_signal_observation=True))
            action_contract_override = validate_checkpoint_action_transfer(
                source, transfer_contract, actor_only=args.actor_only)
            saved_rainforce = source["legged_gym_env_config"]["rainforce"]
            # A prior simulation-only continuation keeps its saved safety profile.
            if args.transfer_wheel_profile:
                from omniloco.learning.teacher_protection import validate_wheel_profile_transfer
                validate_wheel_profile_transfer(saved_rainforce, config["rainforce"])
                if (source.get("simulator") != "mujoco_warp" or transfer_contract != contract
                        or source["training_config"]["policy"] != train_cfg["policy"]
                        or train_cfg["policy"].get("policy_class") != "spatial_sequence_v1"):
                    parser.error("Wheel profile transfer requires matching Warp sequence policies")
            elif saved_rainforce.get("wheel_guard_rad_s", 10.0) is None:
                config["rainforce"]["wheel_guard_rad_s"] = None
            normalized_saved = dict(saved_rainforce, wheel_action_clip=saved_rainforce.get('wheel_action_clip', 1.))
            normalized_requested = dict(config['rainforce'], wheel_action_clip=config['rainforce'].get('wheel_action_clip', 1.))
            if normalized_saved != normalized_requested:
                # Actor-only transfer may change the explicit wheel clip or the
                # existing locomotion guard/blend/feedback profile, never units.
                allowed_actor_only_keys = {"wheel_guard_rad_s", "hip_blend_s", "wheel_speed_filter_s", "wheel_action_clip"}
                changed_keys = {
                    k for k in set(normalized_saved) | set(normalized_requested)
                    if normalized_saved.get(k) != normalized_requested.get(k)
                }
                if args.transfer_wheel_profile:
                    pass  # Explicit, guarded transfer validated above.
                elif transition and changed_keys == {'hip_blend_s'}:
                    pass
                elif args.actor_only and changed_keys <= allowed_actor_only_keys:
                    pass
                else:
                    # Recognize the one existing simulation-only startup profile on resume.
                    # All other actuator contract changes still fail closed.
                    candidate = deepcopy(config)
                    saved_height = saved_rainforce.get("hip_target_length_m", 0.09)
                    if saved_height not in (
                        0.09,
                        source["legged_gym_env_config"]["env"]["initial_leg_length"],
                    ):
                        raise ValueError(
                            "Startup profile must use its saved training stance height"
                        )
                    saved_mode = source["legged_gym_env_config"].get(
                        "startup_response_profile", "full"
                    )
                    apply_startup_assistance_profile(candidate, saved_mode, saved_height)
                    if (
                        normalized_saved != dict(candidate['rainforce'],
                            wheel_action_clip=candidate['rainforce'].get('wheel_action_clip', 1.))
                        or source["legged_gym_env_config"]["control"].get("startup_balance")
                        != candidate["control"].get("startup_balance")
                    ):
                        raise ValueError(
                            "Controller profile mismatch; use an explicit separately verified experiment"
                        )
                    config["rainforce"] = candidate["rainforce"]
                    config["startup_response_profile"] = saved_mode
        elif source.get("policy_action_contract") != contract:
            raise ValueError("Checkpoint action contract mismatch")
        elif source["legged_gym_env_config"].get("execution") != config.get("execution"):
            raise ValueError("DirectPD checkpoint execution profile differs; use the saved resolved configuration")
        # A continuation must retain its tested controller and physical actuator model.
        requested_decimation = config["control"].get("decimation")
        saved_control = source["legged_gym_env_config"]["control"]
        if args.transfer_wheel_profile and config["control"].get("policy_only_wheels") is True:
            from omniloco.learning.teacher_protection import policy_only_control
            if (config["control"] != policy_only_control(saved_control)
                    or config.get("parking_pitch_trim") is not None
                    or config.get("drive_velocity_reference") is not None):
                parser.error("Policy-only transfer must retain servo gains and remove outer loops")
        else:
            config["control"] = deepcopy(saved_control)
        # Rainforce clock compatibility was validated above. Keep the requested
        # factor with its sim.dt, including equivalent-period factorizations.
        if requested_decimation is not None and (args.actor_only or "rainforce" in config):
            config["control"]["decimation"] = requested_decimation
        config["motor_model"] = deepcopy(
            source["legged_gym_env_config"].get("motor_model", {})
        )
        for key in ("simulation_can_sync_delay_s", "parked_wheel_speed_target_rad_s", "parked_wheel_speed_ramp_s"):
            saved = source["legged_gym_env_config"].get(key)
            if key not in config and saved is not None:
                config[key] = saved
            if config.get(key) != saved and not args.actor_only:
                parser.error("An altered CAN timing or parked wheel reward requires --actor-only")
        saved_friction = source["legged_gym_env_config"].get("friction_randomization")
        if "friction_randomization" not in config and saved_friction is not None:
            if not (args.actor_only and args.backend != "mujoco_warp"):
                config["friction_randomization"] = deepcopy(saved_friction)
        if (config.get("friction_randomization") or {}) != (saved_friction or {}) and not args.actor_only and not transition:
            parser.error("Changing friction randomization with a checkpoint requires --actor-only")

    if args.disable_wheel_speed_stop:
        if "rainforce" in config and config["rainforce"].get("wheel_guard_rad_s", 10.0) is not None:
            if source is not None and not args.actor_only:
                parser.error(
                    "Changing the wheel protection profile requires --actor-only for a new critic and optimizer"
                )
            config["rainforce"]["wheel_guard_rad_s"] = None
        elif "execution" in config:
            if (config["execution"].get("wheel_guard_rad_s") is not None and
                    source is not None and not args.actor_only):
                parser.error("Changing wheel protection requires --actor-only")
            config["execution"]["wheel_guard_rad_s"] = None

    wheel_speed_stop_enabled = (
        config["rainforce"].get("wheel_guard_rad_s", 10.0) is not None
        if "rainforce" in config
        else config.get("execution", {}).get("wheel_guard_rad_s") is not None
    )
    if args.startup_balance_candidate:
        apply_startup_assistance_profile(
            config, args.startup_assistance or "full", height
        )
        config["motor_model"] = motor_model_for_trial(
            config.get("motor_model"), STARTUP_CURRENT_TAU_S, STARTUP_CURRENT_TAU_S
        )
        config["startup_wheel_speed_cost"] = True
    elif source is not None and source["legged_gym_env_config"].get(
        "startup_wheel_speed_cost"
    ):
        config["startup_wheel_speed_cost"] = True

    if response_override:
        config["motor_model"] = motor_model_for_trial(
            config.get("motor_model"), args.hip_current_tau_s, args.wheel_current_tau_s
        )
        apply_trial_damping(config, args.leg_kd, args.leg_differential_kd)
    if args.can_sync_delay_s is not None:
        config["simulation_can_sync_delay_s"] = args.can_sync_delay_s
    if args.position_kp is not None:
        if not math.isfinite(args.position_kp) or not 0 < args.position_kp <= 4:
            parser.error("Position gain must be within (0, 4] 1/s")
        config["control"]["encoder_hold_position_kp"] = args.position_kp
    if args.parked_wheel_speed_target is not None:
        if not math.isfinite(args.parked_wheel_speed_target) or args.parked_wheel_speed_target <= 0:
            parser.error("Parked wheel speed target must be positive and finite")
        config["parked_wheel_speed_target_rad_s"] = args.parked_wheel_speed_target
    parked_target = config.get("parked_wheel_speed_target_rad_s")
    if parked_target is not None and ("rainforce" not in config or not math.isfinite(parked_target) or parked_target <= 0):
        parser.error("Parked wheel speed target requires RainForce and a positive finite target")
    parked_ramp = config.get("parked_wheel_speed_ramp_s", 0.)
    if not math.isfinite(parked_ramp) or not 0 <= parked_ramp <= 7 or (parked_ramp and parked_target is None):
        parser.error("Parked wheel speed ramp must be within [0, 7] seconds and requires a target")

    config["env"]["episode_length_s"] = episode_seconds
    log_dir = args.log_root / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + args.backend
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    full_resume = (
        source is not None
        and source.get("simulator") == args.backend
        and not args.actor_only
    )
    resolved_snapshot = dict(
        resolved=True,
        name=experiment_name,
        backend=args.backend,
        robot=robot_spec_ref or "configs/wheelleg/robot.json",
        run=dict(
            height=height,
            episode_seconds=episode_seconds,
            iterations=iterations,
            rollout_steps=rollout_steps,
            learning_rate=learning_rate,
            seed=seed,
            num_envs=count,
            device=device,
        ),
        env=config,
        train=train_cfg,
        acceptance=acceptance_cfg,
    )
    (log_dir / "resolved_config.json").write_text(
        json.dumps(resolved_snapshot, indent=2) + "\n"
    )

    provenance = dict(
        experiment=experiment_name,
        backend=args.backend,
        seed=seed,
        action_contract_override=action_contract_override,
        sensor_measurement=deepcopy(sensor_measurement),
        sensor_measurement_override=sensor_measurement_override,
        wheel_action_clip_override=(action_contract_override
            if action_contract_override and action_contract_override['from_wheel_action_clip']
                != action_contract_override['to_wheel_action_clip'] else None),
        initialization=(
            "full_resume"
            if full_resume
            else "fresh_actor" if source is None else "matching_actor_only"
        ),
        source_checkpoint=str(args.checkpoint) if source else None,
        source_checkpoint_sha256=(
            hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if source else None
        ),
        forward_scenario_grid_transition=(
            dict(previous=saved_commands["scenario_coverage"]["forward_speeds"],
                 current=config["commands"]["scenario_coverage"]["forward_speeds"],
                 randomize_forward_within_grid=config["commands"]["scenario_coverage"].get(
                     "randomize_forward_within_grid", False),
                 previous_straight_reset_pair=saved_commands["scenario_coverage"].get("straight_reset_pair"),
                 straight_reset_pair=config["commands"]["scenario_coverage"].get("straight_reset_pair"),
                 fixed_forward_speeds=config["commands"]["scenario_coverage"].get(
                     "fixed_forward_speeds", []),
                 coverage_counters_reset=True)
            if forward_grid_changed else None
        ),
        yaw_scenario_grid_transition=(
            dict(previous_rad_s=saved_commands["scenario_coverage"]["yaw_rates"],
                 current_rad_s=config["commands"]["scenario_coverage"]["yaw_rates"],
                 coverage_counters_reset=True)
            if yaw_grid_changed else None
        ),
        scenario_start_transition=(
            dict(previous_s=saved_commands.get("motion_start_seconds"),
                 current_s=config["commands"].get("motion_start_seconds"),
                 coverage_counters_reset=True)
            if scenario_start_changed else None
        ),
        linear_acceleration_transition=(linear_slew_transition
                                        if slew_key == "linear_acceleration" else None),
        linear_stop_deceleration_transition=(linear_slew_transition
                                            if slew_key == "linear_stop_deceleration" else None),
        reverse_stop_deceleration_transition=(linear_slew_transition
                                             if slew_key == "reverse_stop_deceleration" else None),
        reward=(
            "locomotion_fudan_velocity_tracking_v1" if fudan_tracking else
            ("locomotion_v2_zero_target_phase" if config.get('locomotion_stationary_from_targets', False)
             else "locomotion_v1") if config['commands'].get('random_commands') else
            LOW_SPEED_TRACKING if low_speed_training else
            "standing_v1_parked_wheel_speed" if parked_target is not None else
            "standing_v1_soft_wheel_speed"
            if config.get("startup_wheel_speed_cost")
            else "standing_v1"
        ),
        fudan_forward_tracking_width_m_s=forward_tracking_width,
        fudan_forward_tracking_weight=forward_tracking_weight,
        fudan_forward_huber_weight=forward_huber_weight,
        fudan_positive_forward_huber_weight=positive_forward_huber_weight,
        fudan_high_speed_tracking_bonus=high_speed_tracking_bonus,
        fudan_high_speed_blend_width=high_speed_blend_width,
        high_speed_pitch_cost_weight=high_speed_pitch_cost_weight,
        high_speed_pitch_conflict_weight=pitch_conflict_weight,
        high_speed_rolling_start_fraction=rolling_start_fraction,
        high_speed_takeoff_curriculum=takeoff_curriculum,
        release_parking_speed_weight=release_parking_speed_weight,
        release_parking_initial_speed_weight=release_parking_initial_speed_weight,
        reverse_release_distance_weight=reverse_release_distance_weight,
        zero_command_speed_weight=zero_command_speed_weight,
        release_signal_observation=release_signal,
        release_signal_input_expanded=expand_release_signal,
        standing_release_folded=transition,
        continuous_curriculum_reset=continuous_change,
        physical_limits_relaxed=not wheel_speed_stop_enabled,
        experimental_model_response=response_override,
        critic_warmup_iterations=args.critic_warmup,
        wheel_speed_stop_enabled=wheel_speed_stop_enabled,
        hardware_verified=False,
        locomotion_stationary_from_targets=config.get('locomotion_stationary_from_targets', False),
        drive_velocity_reference=config.get('drive_velocity_reference'),
        startup_balance_candidate=config["control"].get("startup_balance"),
        startup_response_profile=config.get("startup_response_profile"),
        source_sha256={
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "src/omniloco/workflows/train.py",
                "src/omniloco/config.py",
                "src/omniloco/core/rewards/standing.py",
                "src/omniloco/core/control/commands.py",
                "src/omniloco/core/control/scenario_coverage.py",
                "src/omniloco/core/control/drive_velocity_reference.py",
                "src/omniloco/core/control/parking_pitch_trim.py",
                "src/omniloco/core/control/encoder_hold.py",
                "src/omniloco/core/observations/sensors.py",
                "src/omniloco/core/observations/odometry.py",
                "src/omniloco/core/observations/spatial.py",
                "src/omniloco/learning/sequence_policy.py",
                "src/omniloco/learning/policy.py",
                "src/omniloco/learning/ppo_trainer.py",
                "src/omniloco/core/rewards/action_regularization.py",
                "src/omniloco/core/control/execution_randomization.py",
                "src/omniloco/backends/mujoco/model_randomization.py",
                "third_party/rsl_rl/storage/rollout_storage.py",
                "src/omniloco/backends/isaacgym/environment.py",
                "src/omniloco/backends/isaacgym/spatial.py",
                "src/omniloco/backends/isaacgym/robot.py",
                "src/omniloco/learning/teacher_protection.py",
                "src/omniloco/backends/mujoco/warp_environment.py",
                "src/omniloco/backends/mujoco/continuous_curriculum.py",
                "src/omniloco/backends/mujoco/warp_physics.py",
                "src/omniloco/core/control/base_execution.py",
                "src/omniloco/core/control/rainforce.py",
                "src/omniloco/core/control/execution.py",
                "src/omniloco/core/model/current_loop.py",
                "src/omniloco/core/rewards/model_response.py",
                "src/omniloco/core/rewards/startup.py",
                "third_party/rsl_rl/algorithms/ppo.py",
            )
        },
    )

    env = make_environment(
        args.backend, config, count, seed, device, episode_seconds, robot=robot_spec_ref,
        training=LOW_SPEED_TRACKING if low_speed_training else "stand",
    )
    metrics = None
    if config.get("startup_wheel_speed_cost") or parked_target is not None:
        from omniloco.core.rewards.startup import (
            StartupWheelMetrics,
            StationaryWheelSpeedCost,
        )

        env = StationaryWheelSpeedCost(env, parked_target=parked_target, parked_ramp_s=parked_ramp,
                                      startup_cost=bool(config.get("startup_wheel_speed_cost")))
        metrics = StartupWheelMetrics()
    if gym_spatial:
        provenance['training_plant'] = deepcopy(env.physics.plant_metadata)
        provenance['acceptance_backend'] = 'mujoco_warp'
    env.asset_fingerprint = expected_fingerprint

    def metadata():
        return dict(
            simulator=args.backend,
            experiment_name=experiment_name,
            legged_gym_env_config=config,
            policy_action_contract=contract,
            balance_provenance=provenance,
        )

    trainer = PPOTrainer(
        env,
        log_dir,
        train_cfg,
        environment_config=config,
        checkpoint_metadata=metadata,
        metrics_collector=metrics,
    )
    if source is not None:
        if full_resume:
            if transition:
                from omniloco.learning.sequence_policy import fold_standing_release
                weights, optimizer = fold_standing_release(source, trainer.policy)
            elif expand_release_signal:
                from omniloco.learning.sequence_policy import expand_release_signal_checkpoint
                weights, optimizer = expand_release_signal_checkpoint(source, trainer.policy)
            else:
                weights, optimizer = source["model_state_dict"], source["optimizer_state_dict"]
            trainer.policy.load_state_dict(weights)
            trainer.algorithm.optimizer.load_state_dict(optimizer)
            trainer.algorithm.learning_rate = min(
                trainer.algorithm.optimizer.param_groups[0]["lr"], learning_rate
            )
            trainer.algorithm.set_learning_rate(trainer.algorithm.learning_rate)
            if trainer.algorithm.max_actor_kl is not None and trainer.algorithm.critic_learning_rate is None:
                trainer.algorithm.optimizer.param_groups[1]["lr"] = source["optimizer_state_dict"]["param_groups"][1]["lr"]
            if trainer.algorithm.extra_optimizer is not None:
                if "encoder_optimizer_state_dict" not in source:
                    raise ValueError("Sequence resume requires its encoder optimizer state")
                trainer.algorithm.extra_optimizer.load_state_dict(source["encoder_optimizer_state_dict"])
            trainer.iteration = int(source.get("iter", 0))
            trainer.total_steps = int(source.get("total_steps", 0))
            restore_metrics = getattr(trainer.metrics_collector, "restore_checkpoint", None)
            if restore_metrics is not None and not (continuous_change or forward_grid_changed or yaw_grid_changed or scenario_start_changed or linear_slew_transition is not None):
                restore_metrics(source)
        elif gym_spatial and source.get('simulator') == 'mujoco_warp' and not args.actor_only:
            # Preserve learned sensor estimator and critic, rebuild Adam in Gym's PyTorch.
            if source['training_config']['policy'] != trainer.config['policy']:
                parser.error('Incompatible cross-simulator sequence architecture')
            trainer.policy.load_state_dict(source['model_state_dict'], strict=True)
            trainer.iteration = int(source['iter'])
            trainer.total_steps = int(source.get('total_steps', 0))
            provenance['initialization'] = 'warp_to_physx_all_networks_fresh_optimizers'
        else:
            weights = trainer.policy.state_dict()
            for key, value in source["model_state_dict"].items():
                if key.startswith("actor.") or ((gym_spatial or args.transfer_wheel_profile) and key.startswith("encoder.")):
                    weights[key] = value
                elif key == "std":
                    if config["commands"].get("random_commands"):
                        # Gentle exploration floor: large enough to learn driving/turning/height,
                        # small enough not to destabilize a pre-trained standing actor on iter 1.
                        floor = torch.tensor(
                            [0.015, 0.015, 0.015, 0.015, 0.03, 0.03],
                            device=weights[key].device,
                            dtype=weights[key].dtype,
                        )
                        weights[key] = torch.maximum(value.to(weights[key].device), floor)
                    else:
                        weights[key] = value
            trainer.policy.load_state_dict(weights)
            if args.transfer_wheel_profile:
                trainer.iteration = int(source["iter"])
                trainer.total_steps = int(source.get("total_steps", 0))
                provenance["initialization"] = "warp_actor_encoder_fresh_critic_optimizers"
                provenance["wheel_profile_transfer"] = dict(previous=saved_rainforce, current=config["rainforce"])

    from omniloco.learning.policy import configure_initial_exploration_std
    initial_std = train_cfg.get('initial_exploration_std')
    provenance['initial_exploration_std'] = initial_std
    provenance['exploration_std_reinitialized'] = configure_initial_exploration_std(
        trainer.policy, initial_std,
        resume_values=source.get('training_config', {}).get('initial_exploration_std') if source else None,
        full_resume=full_resume or provenance["initialization"] == "warp_to_physx_all_networks_fresh_optimizers",
    )
    inherited = ((source or {}).get('balance_provenance') or {}).get('low_speed_teacher') or {}
    if args.disable_teacher and (args.low_speed_teacher or args.teacher_weight is not None):
        parser.error('Cannot disable and configure a teacher together')
    teacher_path = args.low_speed_teacher or inherited.get('path')
    if args.teacher_weight is not None and not teacher_path:
        parser.error('--teacher-weight needs a teacher checkpoint')
    if teacher_path and not args.disable_teacher:
        if (args.backend != 'mujoco_warp' and not gym_spatial) or args.critic_warmup:
            parser.error('Teacher protection requires a spatial GPU task without critic warmup')
        from omniloco.learning.teacher_protection import attach_teacher
        weight = args.teacher_weight if args.teacher_weight is not None else inherited.get('weight', .05)
        previous_hash = inherited.get('sha256') if not args.low_speed_teacher else None
        provenance['low_speed_teacher'] = attach_teacher(trainer, teacher_path, weight, contract, previous_hash,
            allow_wheel_profile=(args.transfer_wheel_profile
                or (source is None and args.backend == "mujoco_warp"
                    and config["control"].get("policy_only_wheels") is True)
                or bool((source or {}).get("balance_provenance", {}).get("wheel_profile_transfer"))))
        print('LOW_SPEED_TEACHER=' + json.dumps(provenance['low_speed_teacher']), flush=True)
    trainer.save(log_dir / f"model_{trainer.iteration}.pt")
    print(f"SHARED_BALANCE_LOG={log_dir}", flush=True)
    try:
        if args.critic_warmup:
            actor_params = list(trainer.policy.actor.parameters()) + [
                trainer.policy.std
            ]
            before = [param.detach().clone() for param in actor_params]
            for param in actor_params:
                param.requires_grad_(False)
            trainer.learn(args.critic_warmup)
            unchanged = all(
                torch.equal(param, old) for param, old in zip(actor_params, before)
            )
            (log_dir / "critic_warmup_invariant.json").write_text(
                json.dumps({"actor_and_std_bitwise_unchanged": unchanged}, indent=2)
            )
            if not unchanged:
                raise RuntimeError("Critic warmup changed Actor weights")
            for param in actor_params:
                param.requires_grad_(True)
            trainer.learn(iterations - args.critic_warmup, reset_env=False)
        else:
            trainer.learn(iterations)
    finally:
        coverage = getattr(env, 'scenario_coverage', None)
        if coverage is not None:
            counts = coverage.compute(0)
            covered = counts['Coverage/qualified_scenarios']
            total = counts['Coverage/scenarios']
            audit = dict(coverage.checkpoint_metadata()['scenario_coverage_audit'],
                         qualified_scenarios=covered, total_scenarios=total,
                         coverage_complete=covered == total,
                         control_qualification='not established by coverage counters')
            (log_dir / 'scenario_coverage_final.json').write_text(json.dumps(audit, indent=2) + '\n')
            print(f'SCENARIO_COVERAGE={covered}/{total}; control acceptance requires independent evaluation', flush=True)
        env.close()


if __name__ == "__main__":
    main()
