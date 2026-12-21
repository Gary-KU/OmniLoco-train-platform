"""MuJoCo Actor wiring with CPU tensor fakes; never constructs a simulator."""
import unittest
from unittest.mock import Mock

import torch

import test_mujoco_warp_control as hook_fixture
from omniloco.core.control.drive_velocity_reference import DriveVelocityReference


class DriveReferenceMujocoTest(unittest.TestCase):
    def make(self):
        env = hook_fixture.WarpControlHookTest().state()
        env.drive_velocity_reference = DriveVelocityReference(3, 'cpu', kp=.5, limit=.04)
        # Isolate reference wiring from encoder integration, covered separately.
        env.hold.update = Mock()
        env.hold.corrections = Mock(return_value=(torch.zeros(3), torch.zeros(3)))
        env.commands[:, 0] = torch.tensor([.08, -.08, .08])
        env.targets.copy_(env.commands)
        env.parking_pitch_trim.velocity[:] = torch.tensor([.04, -.04, .04])
        env.parking_pitch_trim.was_ready[:] = True
        return env

    def test_only_actor_forward_reference_changes_and_release_has_no_memory(self):
        env = self.make()
        sensors = env.sensor.sample.clone()
        execution = env.rainforce.feedback_sensors.clone()
        commands, targets, actions = env.commands.clone(), env.targets.clone(), env.actions.clone()
        obs = env.observe(False)
        torch.testing.assert_close(obs[:, -9] / 1.5, torch.tensor([.10, -.10, .10]))
        torch.testing.assert_close(env.drive_velocity_reference.correction, torch.tensor([.02, -.02, .02]))
        for actual, expected in ((env.sensor.sample, sensors),
                                 (env.rainforce.feedback_sensors, execution),
                                 (env.commands, commands), (env.targets, targets),
                                 (env.actions, actions)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # A zero target disables feedback before the command slew has reached zero.
        env.targets[:, 0] = 0
        obs = env.observe(False)
        torch.testing.assert_close(env.drive_velocity_reference.correction, torch.zeros(3), rtol=0, atol=0)
        torch.testing.assert_close(obs[:, -9] / 1.5, commands[:, 0])
        env.targets.copy_(commands)
        env.observe(False)
        torch.testing.assert_close(env.drive_velocity_reference.correction, torch.tensor([.02, -.02, .02]))
        self.assertEqual(env.physics.steps, 0)

    def test_partial_reset_keeps_survivor_observation_and_feedback(self):
        env = self.make()
        env.observe(False)
        other_obs = env.obs[1].clone()
        other_correction = env.drive_velocity_reference.correction[1].clone()
        ids = torch.tensor([0])
        env.reset_ids(ids)
        env.observe(False, ids=ids)
        self.assertFalse(bool(env.drive_velocity_reference.active[0]))
        self.assertEqual(float(env.drive_velocity_reference.correction[0]), 0.)
        torch.testing.assert_close(env.drive_velocity_reference.correction[1], other_correction, rtol=0, atol=0)
        torch.testing.assert_close(env.obs[1], other_obs, rtol=0, atol=0)
        self.assertEqual(env.physics.steps, 0)


if __name__ == '__main__':
    unittest.main()
