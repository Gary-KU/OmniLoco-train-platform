"""Smoke checks for standalone configs and shared training configuration."""

import json
from pathlib import Path
import unittest

from wheelleg.config import CONFIG_DIR, standing_config, training_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigContractTest(unittest.TestCase):
    def test_standalone_config_files_exist_and_parse(self):
        for name in (
            "wheelleg/robot.json",
            "wheelleg/env.json",
            "wheelleg/rainforce.json",
            "wheelleg/direct_pd.json",
            "wheelleg/lqr.json",
            "common/ppo.json",
            "common/acceptance.json",
        ):
            path = CONFIG_DIR / name
            self.assertTrue(path.is_file(), f"Missing config file: {path}")
            data = json.loads(path.read_text())
            self.assertIsInstance(data, dict)

    def test_standing_config_contract_and_height_override(self):
        cfg = standing_config(height=0.085)
        self.assertEqual(cfg["env"]["initial_leg_length"], 0.085)
        self.assertEqual(cfg["env"]["num_observations"], 132)
        self.assertEqual(cfg["env"]["num_actions"], 6)
        self.assertEqual(cfg["commands"]["command"], [0.0, 0.0, 0.0, 0.085])
        self.assertEqual(cfg["rainforce"]["action_interface"], "position_velocity_v1")

    def test_training_config_overrides(self):
        cfg = training_config(steps=128, learning_rate=1e-4)
        self.assertEqual(cfg["num_steps_per_env"], 128)
        self.assertEqual(cfg["algorithm"]["learning_rate"], 1e-4)
        self.assertEqual(cfg["algorithm"]["max_learning_rate"], 1e-4)

    def test_cad_assets_present(self):
        self.assertTrue((ROOT / "assets/wheelleg/urdf/Robot_Model.urdf").is_file())
        self.assertTrue((ROOT / "assets/wheelleg/loop_constraints.json").is_file())


if __name__ == "__main__":
    unittest.main()
