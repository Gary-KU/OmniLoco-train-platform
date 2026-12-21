"""Command release coverage changes without changing actuator handover."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from omniloco.core.control.commands import motion_command_start_steps
from omniloco.backends.mujoco.warp_environment import MujocoWarpWheelLeg


class MotionCommandStartTests(unittest.TestCase):
    def test_existing_recipes_keep_five_second_release(self):
        self.assertEqual(motion_command_start_steps({}, 5., .01), 500)
        self.assertEqual(motion_command_start_steps({'motion_start_seconds': None}, 5., .01), 500)

    def test_release_never_precedes_requested_time(self):
        self.assertEqual(motion_command_start_steps({'motion_start_seconds': .5}, 5., .01), 50)
        self.assertEqual(motion_command_start_steps({'motion_start_seconds': .505}, 5., .01), 51)
        self.assertEqual(motion_command_start_steps({'motion_start_seconds': 0}, 5., .01), 0)

    def test_invalid_clock_fails_before_training(self):
        for value in (-.1, float('nan'), float('inf'), True, '0.5'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                motion_command_start_steps({'motion_start_seconds': value}, 5., .01)

    def test_callback_releases_only_ready_survivors(self):
        commands = {'motion_start_seconds': .5}
        before = deepcopy(commands)
        s = SimpleNamespace(num_envs=3, device='cpu', random_commands=True,
            motion_start_steps=motion_command_start_steps(commands, 5., .01),
            episode_length_buf=torch.tensor([49, 50, 50]),
            pending_targets=torch.tensor([[.04, 0., 0., .09]]).repeat(3, 1),
            targets=torch.tensor([[0., 0., 0., .09]]).repeat(3, 1),
            command_age_steps=torch.zeros(3, dtype=torch.long), command_resample_steps=0)
        MujocoWarpWheelLeg._advance_targets(s, torch.tensor([False, False, True]))
        self.assertEqual(s.targets[:, 0].tolist(), [0., torch.tensor(.04).item(), 0.])
        self.assertEqual(s.command_age_steps.tolist(), [0, 0, 0])
        self.assertEqual(commands, before)

    def test_new_recipe_changes_only_command_release(self):
        root = Path(__file__).resolve().parents[1] / 'configs/experiments'
        old = json.loads((root/'fudan_reference_100hz.json').read_text())
        new = json.loads((root/'fudan_motion_coverage_100hz.json').read_text())
        self.assertEqual(new['overrides']['env']['commands'].pop('motion_start_seconds'), .5)
        for key in ('name', 'description'):
            old.pop(key); new.pop(key)
        self.assertEqual(new, old)


if __name__ == '__main__':
    unittest.main()
