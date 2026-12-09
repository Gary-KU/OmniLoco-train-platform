"""Train the shared position/velocity standing task in either simulator."""

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["isaacgym", "mujoco"], required=True)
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
        help="Continue a matching position/velocity Actor; fresh Critic/optimizer",
    )
    parser.add_argument(
        "--actor-only",
        action="store_true",
        help="Reinitialize Critic/optimizer even for the same backend",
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
    args = parser.parse_args()

    if args.backend == "isaacgym":
        import isaacgym  # noqa: F401  # must precede torch
    import torch
    import math

    from wheelleg.core.control.rainforce import (
        action_contract,
        validate_checkpoint_action_contract,
    )
    from wheelleg.core.model.geometry import asset_fingerprint
    from wheelleg.learning.ppo_trainer import PPOTrainer
    from wheelleg.learning.checkpoints import validate_model_fingerprint
    from wheelleg.backends import make_environment
    from wheelleg.config import (
        apply_run_overrides,
        load_acceptance_config,
        load_experiment_config,
        standing_config,
        training_config,
    )
    from wheelleg.core.rewards.model_response import (
        STARTUP_CURRENT_TAU_S,
        apply_startup_assistance_profile,
        apply_trial_damping,
        motor_model_for_trial,
    )
    from wheelleg.core.rewards.standing import LOW_SPEED_TRACKING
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
        if args.controller is not None:
            rebuilt = standing_config(
                height, robot=robot_spec_ref, controller=args.controller
            )
            config.pop("rainforce", None)
            config.pop("execution", None)
            for key in ("rainforce", "execution"):
                if key in rebuilt:
                    config[key] = rebuilt[key]
        if args.robot is not None:
            config["robot"] = args.robot
        config["env"]["initial_leg_length"] = height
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
    device = args.device or (run_cfg.get("device") if same_backend else None) or ("cuda:0" if args.backend == "isaacgym" else "cpu")
    count = args.num_envs if args.num_envs is not None else (run_cfg.get("num_envs") if same_backend else None)
    count = (512 if args.backend == "isaacgym" else 8) if count is None else int(count)
    if count < 1:
        parser.error("num-envs must be positive")
    robot_spec_ref = config.get("robot", robot_spec_ref)
    expected_fingerprint = asset_fingerprint(robot_spec_ref)
    contract = (
        action_contract(config["rainforce"])
        if "rainforce" in config
        else dict(
            version=config["execution"].get("action_interface", "position_velocity_v1"),
            controller=config["execution"].get("type", "direct_pd"),
            actor_shape=[1, 6],
            observation_shape=[1, 132],
        )
    )

    source = None
    low_speed_training = config.get("balance_training") == LOW_SPEED_TRACKING
    if low_speed_training and args.backend != "mujoco":
        parser.error("Low-speed tracking training requires the MuJoCo backend")
    if args.checkpoint:
        source = torch.load(args.checkpoint, map_location=device, weights_only=False)
        validate_model_fingerprint(source, expected_fingerprint)
        saved_task = source["legged_gym_env_config"].get("balance_training")
        if (saved_task == LOW_SPEED_TRACKING or low_speed_training) and (
            saved_task != config.get("balance_training") or
            source["legged_gym_env_config"]["commands"] != config["commands"]
        ) and not args.actor_only:
            parser.error("Changing the low-speed training task or its commands requires --actor-only")
        if "rainforce" in config:
            if validate_checkpoint_action_contract(source) != contract:
                raise ValueError("Checkpoint action contract mismatch")
            saved_rainforce = source["legged_gym_env_config"]["rainforce"]
            # A prior simulation-only continuation keeps its saved safety profile.
            if saved_rainforce.get("wheel_guard_rad_s", 10.0) is None:
                config["rainforce"]["wheel_guard_rad_s"] = None
            if saved_rainforce != config["rainforce"]:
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
                    saved_rainforce != candidate["rainforce"]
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
        config["control"] = deepcopy(source["legged_gym_env_config"]["control"])
        config["motor_model"] = deepcopy(
            source["legged_gym_env_config"].get("motor_model", {})
        )
        for key in ("simulation_can_sync_delay_s", "parked_wheel_speed_target_rad_s"):
            saved = source["legged_gym_env_config"].get(key)
            if key not in config and saved is not None:
                config[key] = saved
            if config.get(key) != saved and not args.actor_only:
                parser.error("An altered CAN timing or parked wheel reward requires --actor-only")
        saved_friction = source["legged_gym_env_config"].get("friction_randomization")
        if "friction_randomization" not in config and saved_friction is not None:
            config["friction_randomization"] = deepcopy(saved_friction)
        if (config.get("friction_randomization") or {}) != (saved_friction or {}) and not args.actor_only:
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
        initialization=(
            "full_resume"
            if full_resume
            else "fresh_actor" if source is None else "matching_actor_only"
        ),
        source_checkpoint=str(args.checkpoint) if source else None,
        source_checkpoint_sha256=(
            hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if source else None
        ),
        reward=(
            LOW_SPEED_TRACKING if low_speed_training else
            "standing_v1_parked_wheel_speed" if parked_target is not None else
            "standing_v1_soft_wheel_speed"
            if config.get("startup_wheel_speed_cost")
            else "standing_v1"
        ),
        physical_limits_relaxed=not wheel_speed_stop_enabled,
        experimental_model_response=response_override,
        critic_warmup_iterations=args.critic_warmup,
        wheel_speed_stop_enabled=wheel_speed_stop_enabled,
        hardware_verified=False,
        startup_balance_candidate=config["control"].get("startup_balance"),
        startup_response_profile=config.get("startup_response_profile"),
        source_sha256={
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "src/wheelleg/workflows/train.py",
                "src/wheelleg/config.py",
                "src/wheelleg/core/rewards/standing.py",
                "src/wheelleg/backends/isaacgym/environment.py",
                "src/wheelleg/backends/mujoco/environment.py",
                "src/wheelleg/core/control/base_execution.py",
                "src/wheelleg/core/control/rainforce.py",
                "src/wheelleg/core/control/execution.py",
                "src/wheelleg/core/model/current_loop.py",
                "src/wheelleg/core/rewards/model_response.py",
                "src/wheelleg/core/rewards/startup.py",
            )
        },
    )

    env = make_environment(
        args.backend, config, count, seed, device, episode_seconds, robot=robot_spec_ref,
        training=LOW_SPEED_TRACKING if low_speed_training else "stand",
    )
    metrics = None
    if config.get("startup_wheel_speed_cost") or parked_target is not None:
        from wheelleg.core.rewards.startup import (
            StartupWheelMetrics,
            StationaryWheelSpeedCost,
        )

        env = StationaryWheelSpeedCost(env, parked_target=parked_target,
                                      startup_cost=bool(config.get("startup_wheel_speed_cost")))
        metrics = StartupWheelMetrics()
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
            trainer.policy.load_state_dict(source["model_state_dict"])
            trainer.algorithm.optimizer.load_state_dict(source["optimizer_state_dict"])
            trainer.algorithm.learning_rate = min(
                trainer.algorithm.optimizer.param_groups[0]["lr"], learning_rate
            )
            trainer.algorithm.set_learning_rate(trainer.algorithm.learning_rate)
            trainer.iteration = int(source.get("iter", 0))
            trainer.total_steps = int(source.get("total_steps", 0))
        else:
            weights = trainer.policy.state_dict()
            for key, value in source["model_state_dict"].items():
                if key.startswith("actor.") or key == "std":
                    weights[key] = value
            trainer.policy.load_state_dict(weights)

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
        env.close()


if __name__ == "__main__":
    main()
