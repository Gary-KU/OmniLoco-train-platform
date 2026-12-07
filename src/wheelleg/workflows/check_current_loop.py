"""Unit check for the first-order current loop and CAN execution ordering."""

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from wheelleg.core.control.execution import RainForceExecution
from wheelleg.core.model.current_loop import CurrentLoop


def main():
    cfg = {
        k: v
        for k, v in json.loads(
            (ROOT / "configs/wheelleg/rainforce.json").read_text()
        ).items()
        if k != "type"
    }
    tau = 0.005 / math.log(20.0)
    loop = CurrentLoop(2, 0.0005, {"hip_tau_s": tau, "wheel_tau_s": 0.0})
    target = torch.ones(2, 6)
    trace = []
    for _ in range(10):
        loop.step(target)
        trace.append(loop.current[0, 0].item())

    checks = {
        "95_percent_at_5ms": abs(trace[-1] - 0.95) < 1e-6,
        "wheel_independent_ideal": torch.equal(loop.current[:, 4:], target[:, 4:]),
    }
    before = loop.current[1].clone()
    loop.reset(torch.tensor([0]))
    checks["partial_reset"] = torch.equal(before, loop.current[1]) and not bool(
        loop.current[0].any()
    )

    ideal = CurrentLoop(2, 0.0005)
    sample = torch.randn(2, 6)
    checks["default_bitwise_ideal"] = torch.equal(ideal.step(sample), sample)

    execution = RainForceExecution(2, 0.0005, cfg, motor_model={"hip_tau_s": tau})
    execution.pending_iq[:] = 1.0
    history = []
    for step_idx in range(8):
        execution.apply_substep()
        history.append(
            {
                "t_s": step_idx * 0.0005,
                "wire": execution.wire_iq[0].tolist(),
                "actual": execution.applied_iq[0].tolist(),
            }
        )
    checks["left_enqueue_2ms"] = history[3]["wire"][0] == 0 and history[4]["wire"][0] == 1
    checks["right_enqueue_3ms"] = history[5]["wire"][2] == 0 and history[6]["wire"][2] == 1
    checks["actual_distinct_from_wire"] = 0 < history[4]["actual"][0] < 1

    # Caps remain enforced even if exhausted while current is still tracking.
    execution.applied_iq[:, :4] = 2.3
    execution.apply_substep(torch.ones(2, 4, dtype=torch.bool))
    checks["continuous_torque_cap"] = bool(
        (execution.applied_iq[:, :4] * cfg["hip_kt_nm_a"]).max() <= 0.320001
    )

    out = {
        "passed": all(checks.values()),
        "checks": checks,
        "assumption": "First-order 95% settling at 5ms; nominal model, not calibrated",
        "tau_s": tau,
        "unit_step_hip_samples_0p5ms": trace,
        "can_trace": history,
    }
    report_path = ROOT / "logs/balance_training/current_loop_unit_check.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    assert out["passed"]


if __name__ == "__main__":
    main()
