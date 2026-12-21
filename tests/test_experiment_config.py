"""Tests for layered config composition, dotted overrides, and run snapshots."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from omniloco.config import (
    apply_dotted_overrides,
    deep_merge,
    list_experiments,
    load_acceptance_config,
    load_experiment_config,
)

ROOT = Path(__file__).resolve().parents[1]


class ExperimentConfigTest(unittest.TestCase):
    def test_deep_merge_is_non_mutating(self):
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 20, "z": 30}}
        merged = deep_merge(base, override)
        self.assertEqual(merged, {"a": {"x": 1, "y": 20, "z": 30}, "b": 3})
        self.assertEqual(base, {"a": {"x": 1, "y": 2}, "b": 3})

    def test_dotted_overrides_parse_types_and_reject_invalid(self):
        cfg = {"env": {"control": {"leg_kd": 0.08}}, "flag": False}
        updated = apply_dotted_overrides(
            cfg,
            [
                "env.control.leg_kd=0.04",
                "flag=true",
                "extra.none_val=null",
                "extra.label=my_run",
            ],
        )
        self.assertAlmostEqual(updated["env"]["control"]["leg_kd"], 0.04)
        self.assertIs(updated["flag"], True)
        self.assertIsNone(updated["extra"]["none_val"])
        self.assertEqual(updated["extra"]["label"], "my_run")
        self.assertAlmostEqual(cfg["env"]["control"]["leg_kd"], 0.08)

        with self.assertRaises(ValueError):
            apply_dotted_overrides(cfg, ["missing_equals_sign"])

    def test_builtin_experiment_recipes_load_cleanly(self):
        recipes = list_experiments()
        for name in (
            "balance_rainforce",
            "balance_direct_pd",
            "balance_startup_ablation",
        ):
            self.assertIn(name, recipes)
            resolved = load_experiment_config(name)
            self.assertTrue(resolved["resolved"])
            self.assertEqual(resolved["name"], name)
            self.assertIn("env", resolved)
            self.assertIn("train", resolved)
            self.assertIn("acceptance", resolved)
            self.assertIn("run", resolved)

        ablation = load_experiment_config("balance_startup_ablation")
        baseline = load_experiment_config("balance_rainforce")
        self.assertAlmostEqual(ablation["env"]["control"]["leg_kd"], 0.008)
        self.assertAlmostEqual(baseline["env"]["control"]["leg_kd"], 0.08)
        self.assertGreater(ablation["env"]["motor_model"]["hip_tau_s"], 0.001)

    def test_resolved_snapshot_round_trip_and_override(self):
        resolved = load_experiment_config(
            "balance_direct_pd",
            overrides=["run.height=0.085", "env.control.leg_kd=0.03"],
        )
        self.assertAlmostEqual(resolved["env"]["env"]["initial_leg_length"], 0.085)
        self.assertAlmostEqual(resolved["env"]["control"]["leg_kd"], 0.03)
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "resolved_config.json"
            snap.write_text(json.dumps(resolved, indent=2))
            reloaded = load_experiment_config(
                snap, overrides=["train.algorithm.gamma=0.995"]
            )
            self.assertEqual(reloaded["name"], "balance_direct_pd")
            self.assertAlmostEqual(reloaded["env"]["control"]["leg_kd"], 0.03)
            self.assertAlmostEqual(reloaded["train"]["algorithm"]["gamma"], 0.995)

    def test_run_aliases_and_snapshot_are_synchronized(self):
        resolved = load_experiment_config("balance_rainforce", overrides=[
            "train.algorithm.learning_rate=0.0001", "train.num_steps_per_env=32",
            "env.env.initial_leg_length=0.085", "run.episode_seconds=12",
        ])
        self.assertEqual(resolved["run"]["learning_rate"], .0001)
        self.assertEqual(resolved["train"]["algorithm"]["learning_rate"], .0001)
        self.assertEqual(resolved["train"]["algorithm"]["max_learning_rate"], .0001)
        self.assertEqual(resolved["run"]["rollout_steps"], 32)
        self.assertEqual(resolved["env"]["commands"]["command"][3], .085)
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "resolved_config.json"
            snap.write_text(json.dumps(resolved))
            reloaded = load_experiment_config(snap, overrides=["run.height=0.09", "run.learning_rate=0.0002"])
            self.assertEqual(reloaded["env"]["env"]["initial_leg_length"], .09)
            self.assertEqual(reloaded["train"]["algorithm"]["learning_rate"], .0002)

    def test_named_robot_resolves_outside_working_directory(self):
        from omniloco.core.model.robot_spec import resolve_robot_spec
        self.assertEqual(resolve_robot_spec("wheelleg").asset_fingerprint(), resolve_robot_spec().asset_fingerprint())

    def test_acceptance_config_loads(self):
        acc = load_acceptance_config()
        self.assertAlmostEqual(acc["drift_xy_max_m"], 0.05)
        self.assertAlmostEqual(acc["tilt_max_rad"], 0.2)
        self.assertAlmostEqual(acc["min_scored_seconds"], 70.0)

    @unittest.skipUnless(os.environ.get("WHEELLEG_RUN_GPU_INTEGRATION") == "1",
        "Set WHEELLEG_RUN_GPU_INTEGRATION=1 for the exclusive-GPU train/eval pipeline test")
    def test_end_to_end_experiment_snapshot_and_rainforce_gpu_eval(self):
        # A pipeline check only: 1 PPO update and 0.1 s evaluation do not qualify control.
        with tempfile.TemporaryDirectory() as tmp:
            log_root = Path(tmp) / "runs"
            report_path = Path(tmp) / "eval.json"
            custom_acc = Path(tmp) / "acc.json"
            acc = load_acceptance_config()
            acc["min_scored_seconds"] = 0.01
            custom_acc.write_text(json.dumps(acc))

            train_res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "src/omniloco/workflows/train.py"),
                    "--backend",
                    "mujoco_warp",
                    "--device",
                    "cuda:0",
                    "--experiment",
                    "balance_rainforce",
                    "--num-envs",
                    "2",
                    "--iterations",
                    "1",
                    "--rollout-steps",
                    "4",
                    "--episode-seconds",
                    "2.0",
                    "--override",
                    "env.control.leg_kd=0.05",
                    "--override",
                    "env.control.decimation=20",
                    "--log-root",
                    str(log_root),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(train_res.returncode, 0, train_res.stderr)
            run_dirs = [p for p in log_root.iterdir() if p.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            snapshot = run_dirs[0] / "resolved_config.json"
            checkpoint = run_dirs[0] / "model_1.pt"
            self.assertTrue(snapshot.is_file())
            self.assertTrue(checkpoint.is_file())
            self.assertTrue((run_dirs[0] / "model_0.pt").is_file())
            snap_data = json.loads(snapshot.read_text())
            self.assertEqual(snap_data["name"], "balance_rainforce")
            self.assertAlmostEqual(snap_data["env"]["control"]["leg_kd"], 0.05)
            self.assertEqual(snap_data["env"]["control"]["decimation"], 20)
            progress = json.loads((run_dirs[0] / "progress.json").read_text())
            self.assertEqual(progress["iteration"], 1)

            # Evaluate the completed update with custom thresholds; no control-pass assertion.
            eval_res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "src/omniloco/workflows/evaluate.py"),
                    "--backend",
                    "mujoco_warp",
                    "--device",
                    "cuda:0",
                    "--checkpoint",
                    str(checkpoint),
                    "--seconds",
                    "0.1",
                    "--settle-seconds",
                    "0.02",
                    "--num-envs",
                    "1",
                    "--seeds",
                    "42",
                    "--heights",
                    "0.09",
                    "--acceptance-config",
                    str(custom_acc),
                    "--report",
                    str(report_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(eval_res.returncode, 0, eval_res.stderr)
            eval_data = json.loads(report_path.read_text())
            self.assertEqual(len(eval_data["results"]), 1)
            self.assertAlmostEqual(
                eval_data["results"][0]["acceptance_thresholds"]["min_scored_seconds"],
                0.01,
            )


if __name__ == "__main__":
    unittest.main()
