"""Export deterministic actor; outer controller is required separately."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from wheelleg.core.control.rainforce import validate_checkpoint_action_contract
from wheelleg.deployment.acceptance import validate_export_reports, write_controller_config, validate_feed_forward_export


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--validation-inputs", type=Path, help="Recorded distillation dataset")
    p.add_argument("--require-onnx", action="store_true")
    p.add_argument("--validation-report", type=Path, nargs="+", help="Require strict matching multi-seed simulation acceptance")
    a = p.parse_args()
    load_options = (
        {"weights_only": False}
        if "weights_only" in inspect.signature(torch.load).parameters
        else {}
    )
    s = torch.load(a.checkpoint, map_location="cpu", **load_options)
    validate_feed_forward_export(s)
    cfg = s["legged_gym_env_config"]
    if cfg.get("rainforce", {}).get("wheel_slew_nm_s", .6) is None:
        raise ValueError("Disabled wheel slew is simulation-only")
    if (cfg.get("rainforce", {}).get("wheel_guard_rad_s", 10.0) is None or
            (cfg.get("execution") and cfg["execution"].get("wheel_guard_rad_s") is None)):
        raise ValueError(
            "Disabled wheel overspeed stop is a simulation-only profile; do not export for deployment"
        )
    if (
        s["legged_gym_env_config"]["control"].get("startup_balance")
        or s["legged_gym_env_config"].get("startup_response_profile")
    ):
        raise ValueError(
            "Experimental startup feedback is not implemented in firmware; do not export for deployment"
        )
    contract = validate_checkpoint_action_contract(s)
    if s["training_config"]["policy"]["activation"].lower() != "elu":
        raise ValueError("Exporter currently supports ELU actors only")
    qualification = validate_export_reports(a.checkpoint, s, a.validation_report)
    w = s["model_state_dict"]
    layers = []
    indices = sorted(
        int(k.split(".")[1]) for k in w if k.startswith("actor.") and k.endswith("weight")
    )
    for i in indices:
        layers.append(
            torch.nn.Linear(
                w["actor.%s.weight" % i].shape[1], w["actor.%s.weight" % i].shape[0]
            )
        )
        if i != indices[-1]:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers)
    actor.load_state_dict({k[6:]: v for k, v in w.items() if k.startswith("actor.")})
    actor.eval()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.jit.script(actor).save(str(a.output / "actor.pt"))
    x = torch.randn(128, w["actor.0.weight"].shape[1])
    if a.validation_inputs:
        recorded = torch.load(a.validation_inputs, map_location="cpu", **load_options)[
            "val_x"
        ]
        x = recorded[torch.linspace(0, len(recorded) - 1, 128).long()].clone()
    assert torch.equal(actor(x), torch.jit.load(str(a.output / "actor.pt"))(x))
    meta = dict(
        checkpoint=str(a.checkpoint.resolve()),
        sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        input_size=w["actor.0.weight"].shape[1],
        output_size=w["actor.%s.weight" % indices[-1]].shape[0],
        torchscript_verified=True,
        environment=s["legged_gym_env_config"],
        policy_action_contract=contract,
    )
    meta.update(
        input_shape=[1, meta["input_size"]],
        output_shape=[1, meta["output_size"]],
        dtype="float32",
        activation="ELU",
        parameters=sum(v.numel() for v in actor.parameters()),
        weight_bytes_fp32=sum(v.numel() * v.element_size() for v in actor.parameters()),
        macs_per_inference=sum(
            layer.weight.numel() for layer in actor if isinstance(layer, torch.nn.Linear)
        ),
        stm32cube_ai_analyzed=False,
        board_latency_measured=False,
    )
    meta.update({k:v for k,v in qualification.items() if k != 'acceptance_results'})
    try:
        options = (
            {"dynamo": False}
            if "dynamo" in inspect.signature(torch.onnx.export).parameters
            else {}
        )
        torch.onnx.export(
            actor,
            torch.zeros(1, w["actor.0.weight"].shape[1]),
            str(a.output / "actor.onnx"),
            input_names=["observations"],
            output_names=["actions"],
            opset_version=11,
            **options,
        )
        import numpy as np
        import onnx
        import onnxruntime as ort

        model = onnx.load(str(a.output / "actor.onnx"))
        onnx.checker.check_model(model)
        session = ort.InferenceSession(
            str(a.output / "actor.onnx"), providers=["CPUExecutionProvider"]
        )
        prediction = np.concatenate(
            [session.run(None, {"observations": row[None].numpy()})[0] for row in x]
        )
        with torch.inference_mode():
            reference = actor(x).numpy()
        error = float(np.max(np.abs(prediction - reference)))
        assert np.allclose(prediction, reference, atol=1e-5, rtol=1e-5), error
        meta.update(
            onnx_verified=True,
            onnx_max_abs_error=error,
            onnx_opset=11,
            onnx_operators=sorted({node.op_type for node in model.graph.node}),
        )
    except Exception as e:
        meta["onnx_error"] = str(e)
        if a.require_onnx:
            raise
    (a.output / "manifest.json").write_text(json.dumps(meta, indent=2))
    print("Exported", a.output)
    (a.output / "metadata.json").write_text(json.dumps(meta, indent=2))
    write_controller_config(a.output, s, qualification)
    if qualification['simulation_stage_passed']:
        (a.output / "validation.json").write_text(json.dumps(qualification, indent=2))


if __name__ == "__main__":
    main()
