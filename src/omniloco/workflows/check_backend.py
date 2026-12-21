"""Backend integration checks: timing, actuator caps, terminal guard, partial reset."""

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["isaacgym", "mujoco", "mujoco_warp"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--experiment", help="MuJoCo Warp training recipe to check")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    if args.backend in ('mujoco', 'mujoco_warp'):
        from omniloco.workflows.check_mujoco_gpu import check
        if args.device != 'cuda:0':
            parser.error('MuJoCo Warp requires cuda:0; CPU physics was removed')
        if args.experiment:
            from omniloco.config import load_experiment_config
            config = load_experiment_config(args.experiment)["env"]
        else:
            config = None
        result = check(config)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result['passed'] else 1)

    if args.backend == "isaacgym":
        if args.experiment:
            parser.error("Recipe-specific checks are currently implemented for MuJoCo Warp")
        import isaacgym  # noqa: F401
    import torch

    from omniloco.backends import make_environment
    from omniloco.config import standing_config

    torch.set_num_threads(1)
    config = standing_config()
    tau = 0.005 / math.log(20.0)
    config["motor_model"] = {"hip_tau_s": tau, "wheel_tau_s": tau}
    env = make_environment(args.backend, config, 2, 42, args.device)
    actions = torch.tensor(
        [[0.2, -0.2, 0.1, -0.1, 0.1, 0.1]], device=env.device
    ).repeat(2, 1)
    execution = env.execution if args.backend == "isaacgym" else env.rainforce

    checks = {}
    for _ in range(12):
        obs, _, _, done, info = env.step(actions)
    checks["132_float32_inputs"] = obs.shape == (2, 132) and obs.dtype == torch.float32
    checks["raw_actor_action_in_history"] = bool(torch.equal(obs[:, -6:], actions))
    checks["configured_policy_500Hz_execution_1kHz_feedback"] = (
        math.isclose(env.dt, config["sim"]["dt"] * config["control"]["decimation"])
        and execution.contract.config.dt == 0.002
        and execution.contract.config.feedback_period_s == 0.001
    )
    checks["hip_current_bounded"] = bool(
        execution.applied_iq[:, :4].abs().max() <= 2.300001
    )
    checks["wheel_target_units"] = bool(
        torch.allclose(
            info["rainforce"]["wheel_target_forward_rad_s"],
            torch.ones(2, 2, device=env.device),
        )
    )
    checks["terminal_safe_diagnostics"] = all(
        key in info["balance"]
        for key in ("position", "angles", "linear", "angular", "loop_error", "legs")
    )

    before_obs = env.get_observations()[0][1].clone()
    before_feedback = execution.feedback_sensors[1].clone()
    before_current = execution.applied_iq[1].clone()
    if args.backend == "isaacgym":
        env._reset_idx(torch.tensor([0], device=env.device))
        env._kinematics()
        env._observations(False)
    else:
        env.reset_ids(torch.tensor([0]))
        env.observe(False, torch.tensor([0]))
    checks["partial_reset_survivor_feedback"] = bool(
        torch.equal(before_feedback, execution.feedback_sensors[1])
    )
    checks["partial_reset_survivor_current"] = bool(
        torch.equal(before_current, execution.applied_iq[1])
    )
    checks["partial_reset_survivor_observation"] = bool(
        torch.equal(before_obs, env.get_observations()[0][1])
    )

    execution.warmup[0] = 6
    execution.first_commit[0] = False
    execution.contract.guard_mask[0] = 32
    _, _, _, done, info = env.step(actions)
    checks["guard_terminates_only_hit_environment"] = bool(done[0] and not done[1])
    checks["guard_retained_in_terminal_report"] = bool(
        info["rainforce"]["guard_mask"][0] == 32
        and execution.contract.guard_mask[0] == 0
    )
    if args.backend == "isaacgym":
        from omniloco.core.observations.sensors import COMMAND_SLICE, FRAME_SIZE, build_sensor_frame

        # Exercise the training command-refresh path without waiting for a physical episode.
        env.random_commands = True
        env.command_resample_steps = 1
        env.leg_length_rate = 0.015
        ids = torch.arange(env.num_envs, device=env.device)
        env.reset()
        env.pending_targets[:, 2] = 0.25
        env.pending_targets[:, 3] = env.initial_leg_length + 0.01
        env.episode_length_buf[:] = env.motion_start_steps - 1
        no_dones = torch.zeros_like(ids, dtype=torch.bool)
        obs_before = env.obs_buf.clone()
        env._advance_random_commands(no_dones)
        checks["startup_does_not_age_or_release_commands"] = bool(
            (env.commands[:, 2] == 0).all() and (env.command_age_steps == 0).all()
        )
        env.episode_length_buf[0] += 1
        resamples = env._advance_random_commands(no_dones)
        checks["first_motion_target_honors_yaw_and_height_slew"] = (
            resamples == 0 and torch.allclose(env.commands[0, 2:], env.commands.new_tensor([
                env.yaw_acceleration * env.dt, env.initial_leg_length + env.leg_length_rate * env.dt
            ])) and bool(env.commands[1, 2] == 0)
        )
        checks["turn_target_is_not_scored_as_parked"] = env._extra_step_info()["parked_command"].tolist() == [False, True]
        expected_frame = build_sensor_frame(env.sensor_sampler.sample, env._policy_commands(), env.actions)
        checks["command_refresh_preserves_sensor_action_and_older_frames"] = bool(
            torch.equal(env.obs_buf[:, :-FRAME_SIZE], obs_before[:, :-FRAME_SIZE])
            and torch.equal(env.obs_buf[:, -FRAME_SIZE:], expected_frame)
            and torch.equal(env.history[:, -1, COMMAND_SLICE], expected_frame[:, COMMAND_SLICE])
        )
    env.close()

    result = dict(backend=args.backend, passed=all(checks.values()), checks=checks)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
