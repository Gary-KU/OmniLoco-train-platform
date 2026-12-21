"""Deployment exporters must not accept a simulation-only overspeed bypass."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "src/omniloco/deployment"


class WheelGuardExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint = self.root / "model.pt"
        self.output = self.root / "output"

    def checkpoint_with(self, rainforce):
        # Deliberately unsupported activation lets the actor exporters verify
        # that older guarded checkpoints pass this specific protection check.
        torch.save(
            {
                "legged_gym_env_config": {
                    "control": {"leg_kd": 0.08, "leg_differential_kd": 0.08},
                    "rainforce": dict(hip_damping_filter_s=0.004, **rainforce),
                },
                "training_config": {"policy": {"activation": "relu"}},
            },
            self.checkpoint,
        )

    def run_export(self, script):
        args = [
            sys.executable,
            str(SCRIPTS / script),
            "--checkpoint",
            str(self.checkpoint),
            "--output",
            str(self.output),
        ]
        result = subprocess.run(args, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        return result.stderr

    def test_disabled_checkpoint_is_rejected_by_all_exporters(self):
        self.checkpoint_with({"wheel_guard_rad_s": None})
        for script in ("export_policy.py", "export_actor_c.py"):
            with self.subTest(script=script):
                self.assertIn("simulation-only profile", self.run_export(script))

    def test_direct_pd_without_speed_stop_is_also_rejected(self):
        torch.save({"legged_gym_env_config": {
            "control": {}, "execution": {"type": "direct_pd", "wheel_guard_rad_s": None}},
            "training_config": {"policy": {"activation": "relu"}}}, self.checkpoint)
        for script in ("export_policy.py", "export_actor_c.py"):
            with self.subTest(script=script):
                self.assertIn("simulation-only profile", self.run_export(script))

    def test_legacy_guard_default_does_not_trigger_new_rejection(self):
        for rainforce in ({}, {"wheel_guard_rad_s": 10.0}):
            self.checkpoint_with(rainforce)
            for script in ("export_policy.py", "export_actor_c.py"):
                with self.subTest(script=script, rainforce=rainforce):
                    self.assertIn("supports ELU actors only", self.run_export(script))


if __name__ == "__main__":
    unittest.main()
