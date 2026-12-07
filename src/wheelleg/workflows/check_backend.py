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
    parser.add_argument("--backend", choices=["isaacgym", "mujoco"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    if args.backend == "isaacgym":
        import isaacgym  # noqa: F401
    import torch

    from wheelleg.backends import make_environment
    from wheelleg.config import standing_config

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
    checks["500Hz_policy_1kHz_feedback"] = (
        env.dt == 0.002 and execution.contract.config.feedback_period_s == 0.001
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
    env.close()

    result = dict(backend=args.backend, passed=all(checks.values()), checks=checks)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
