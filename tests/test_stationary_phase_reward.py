"""Parking reward phases use commands and targets, never actor truth inputs."""
import importlib.util
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

# Isaac Gym requires import before torch; its backend cases run in that runtime.
GYM_AVAILABLE = False
if importlib.util.find_spec("isaacgym") is not None:
    try:
        import isaacgym  # noqa: F401
        GYM_AVAILABLE = True
    except ImportError:
        pass

import torch

from wheelleg.core.control.encoder_hold import EncoderHold
from wheelleg.core.rewards.standing import locomotion_reward, locomotion_stationary_mask


class StationaryPhaseRewardTest(unittest.TestCase):
    def reward(self, commands, displacement, mask=None):
        n = len(commands)
        linear = torch.zeros(n, 3)
        linear[:, 0] = commands[:, 0]
        angular = torch.zeros(n, 3)
        angular[:, 2] = commands[:, 2]
        return locomotion_reward(
            torch.zeros(n, 2), linear, angular, displacement,
            torch.zeros(n), torch.zeros(n, dtype=torch.bool),
            commands[:, 0], commands[:, 2], stationary_mask=mask,
        )

    def test_small_nonzero_forward_targets_do_not_reward_returning_to_old_anchor(self):
        commands = torch.zeros(2, 4)
        commands[:, 0] = torch.tensor([.015, -.015])
        phase = locomotion_stationary_mask(commands, commands)
        self.assertEqual(phase.tolist(), [False, False])
        at_anchor = self.reward(commands, torch.zeros(2, 2), phase)
        away = self.reward(commands, torch.tensor([[.03, 0.], [-.03, 0.]]), phase)
        torch.testing.assert_close(away, at_anchor, rtol=0, atol=0)
        self.assertTrue(bool((self.reward(commands, torch.zeros(2, 2)) >
                              self.reward(commands, torch.tensor([[.03, 0.], [-.03, 0.]]))).all()))

    def test_exact_zero_targets_keep_position_reward(self):
        commands = torch.zeros(2, 4)
        phase = locomotion_stationary_mask(commands, commands)
        self.assertTrue(bool(phase.all()))
        at_anchor = self.reward(commands, torch.zeros(2, 2), phase)
        away = self.reward(commands, torch.full((2, 2), .03), phase)
        self.assertTrue(bool((at_anchor > away).all()))
        torch.testing.assert_close(away, self.reward(commands, torch.full((2, 2), .03)), rtol=0, atol=0)

    def test_release_slew_and_new_drive_target_match_encoder_hold(self):
        commands = torch.zeros(8, 4)
        commands[:, 0] = torch.tensor([.08, .024, .02, .016, 0., -.016, 0., 0.])
        targets = torch.zeros_like(commands)
        targets[6:, 0] = torch.tensor([.015, -.015])
        phase = locomotion_stationary_mask(commands, targets)
        self.assertEqual(phase.tolist(), [False, False, False, True, True, True, False, False])
        stopped, straight = EncoderHold._holding(commands, targets)
        torch.testing.assert_close(phase, stopped & straight)

    def test_yaw_and_strict_thresholds_match_encoder_hold(self):
        commands = torch.zeros(8, 4)
        commands[:, 2] = torch.tensor([.015, -.015, .02, -.02, .019, -.019, 0., 0.])
        targets = torch.zeros_like(commands)
        targets[:2, 2] = commands[:2, 2]
        targets[6:, 2] = torch.tensor([1e-5, .999e-5])
        phase = locomotion_stationary_mask(commands, targets)
        self.assertEqual(phase.tolist(), [False, False, False, False, True, True, False, True])
        stopped, straight = EncoderHold._holding(commands, targets)
        torch.testing.assert_close(phase, stopped & straight)

    def test_default_none_matches_explicit_legacy_phase_exactly(self):
        generator = torch.Generator().manual_seed(29)
        commands = torch.rand(64, 4, generator=generator)*.08-.04
        displacement = torch.randn(64, 2, generator=generator)*.04
        old_phase = (commands[:, 0].abs() < .02) & (commands[:, 2].abs() < .02)
        torch.testing.assert_close(self.reward(commands, displacement),
                                   self.reward(commands, displacement, old_phase), rtol=0, atol=0)

    def test_mask_rejects_wrong_shape_dtype_or_device(self):
        commands = torch.zeros(2, 4)
        for mask in (True, [True, False], torch.zeros(2), torch.zeros(2, dtype=torch.int64),
                     torch.ones(2, 1, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
                     torch.ones((), dtype=torch.bool), torch.empty(2, dtype=torch.bool, device='meta')):
            with self.subTest(mask_type=type(mask), shape=getattr(mask, 'shape', None)):
                with self.assertRaisesRegex(ValueError, 'stationary_mask'):
                    self.reward(commands, torch.zeros(2, 2), mask)

    def test_phase_inputs_reject_wrong_shape_dtype_or_device(self):
        commands = torch.zeros(2, 4)
        cases = [(commands[0], commands[0]), (commands, torch.zeros(1, 4)),
                 (torch.zeros(2, 3), torch.zeros(2, 3)),
                 (commands.long(), commands.long()), (commands, commands.bool()),
                 (commands, [[0., 0., 0., 0.]]*2),
                 (commands, torch.empty(2, 4, device='meta'))]
        for current, target in cases:
            with self.subTest(current_type=type(current), target_type=type(target)):
                with self.assertRaisesRegex(ValueError, 'Parking phase'):
                    locomotion_stationary_mask(current, target)

    def test_release_reward_uses_previous_pose_during_slew_and_world_planar_speed(self):
        from wheelleg.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        xpos = torch.zeros(2, 1, 3)
        state = SimpleNamespace(
            physics=SimpleNamespace(xpos=xpos), base=0, random_commands=True, dt=.01,
            targets=torch.zeros(2, 4), stand_start_xy=torch.zeros(2, 2),
            config={'locomotion_stationary_from_targets': True, 'fudan_velocity_tracking': True},
            release_parking_speed_weight=.4, _release_parking_active=torch.zeros(2, dtype=torch.bool),
            _parking_target_was_moving=torch.zeros(2, dtype=torch.bool),
        )
        command = torch.zeros(2, 4)
        command[0, 0] = state.targets[0, 0] = .25
        args = (torch.zeros(2, 2), torch.zeros(2, 6), torch.zeros(2, 13),
                torch.zeros(2, dtype=torch.bool), command)
        world_velocity = torch.tensor([[0., .05], [0., .05]])
        xpos[0, 0, 0] = .10
        moving, _ = MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=world_velocity)
        self.assertFalse(bool(state._release_parking_active.any()))
        state.targets[0, 0] = 0.
        xpos[0, 0, 0] = .12
        stopped, _ = MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=world_velocity)
        self.assertEqual(state._release_parking_active.tolist(), [True, False])
        torch.testing.assert_close(state.stand_start_xy[0], torch.tensor([.10, 0.]))
        penalty = .10 * math.expm1(-(.02 / .04)**2) - .4 * (math.hypot(.05, .02) - .02)
        torch.testing.assert_close(stopped - moving, torch.tensor([penalty, 0.]))
        command[0, 0] = 0.
        xpos[0, 0, 0] = .14
        MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=world_velocity)
        torch.testing.assert_close(state.stand_start_xy[0], torch.tensor([.10, 0.]))
        state.targets[0, 0] = -.25
        MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=world_velocity)
        self.assertFalse(bool(state._release_parking_active.any()))
        torch.testing.assert_close(state.stand_start_xy[0], torch.tensor([.14, 0.]))

    def test_initial_release_speed_weight_expires_and_rearms_on_the_next_release(self):
        from wheelleg.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        params = dict(locomotion_stationary_from_targets=True, fudan_velocity_tracking=True)
        command = torch.zeros(2, 4)
        target = command.clone()
        state = SimpleNamespace(
            physics=SimpleNamespace(xpos=torch.zeros(2, 1, 3)), base=0, random_commands=True,
            dt=.01, targets=target, stand_start_xy=torch.zeros(2, 2), config=params,
            release_parking_speed_weight=.4, release_parking_initial_speed_weight=1.2,
            _release_parking_active=torch.zeros(2, dtype=torch.bool),
            _parking_target_was_moving=torch.zeros(2, dtype=torch.bool),
            _release_parking_steps=torch.zeros(2, dtype=torch.long),
            _release_parking_initial_steps=30,
        )
        target[0, 0] = .25
        args = (torch.zeros(2, 2), torch.zeros(2, 6), torch.zeros(2, 13),
                torch.zeros(2, dtype=torch.bool), command)
        velocity = torch.tensor([[.2, 0.], [.2, 0.]])

        def reward():
            return MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=velocity)[0]

        reward()
        target[0, 0] = 0.
        early = reward()
        for _ in range(29):
            torch.testing.assert_close(reward(), early)
        late = reward()
        cost = math.hypot(.2, .02) - .02
        torch.testing.assert_close(late - early, torch.tensor([.8 * cost, 0.]))
        target[0, 0] = .25
        reward()
        target[0, 0] = 0.
        torch.testing.assert_close(reward(), early)

    def test_reverse_release_distance_cost_is_gated_by_the_last_moving_target(self):
        from wheelleg.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        xy = torch.zeros(2, 1, 3)
        state = SimpleNamespace(
            physics=SimpleNamespace(xpos=xy), base=0, random_commands=True, dt=.01,
            targets=torch.zeros(2, 4), stand_start_xy=torch.zeros(2, 2),
            config={'locomotion_stationary_from_targets': True, 'fudan_velocity_tracking': True},
            release_parking_speed_weight=.4, reverse_release_distance_weight=.8,
            _release_parking_active=torch.zeros(2, dtype=torch.bool),
            _parking_target_was_moving=torch.zeros(2, dtype=torch.bool),
            _reverse_release_active=torch.zeros(2, dtype=torch.bool),
            _parking_target_was_reversing=torch.zeros(2, dtype=torch.bool),
        )
        state.targets[:, 0] = torch.tensor([-.25, .25])
        args = (torch.zeros(2, 2), torch.zeros(2, 6), torch.zeros(2, 13),
                torch.zeros(2, dtype=torch.bool), torch.zeros(2, 4))
        speed = torch.zeros(2, 2)
        MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=speed)
        state.targets.zero_()
        xy[:, 0, 0] = .09
        release, _ = MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=speed)
        torch.testing.assert_close(release[1] - release[0], torch.tensor(.8 * (.09 - .05)))
        state.targets[:, 0] = .25
        moving, _ = MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=speed)
        torch.testing.assert_close(moving[0], moving[1])
        self.assertFalse(bool(state._reverse_release_active.any()))

    def test_zero_command_speed_penalty_keeps_position_anchor_and_moving_rewards(self):
        from wheelleg.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        targets = torch.zeros(4, 4)
        targets[2, 0] = .25
        targets[3, 2] = .2
        commands = targets.clone()
        commands[1, 0] = -.25
        state = SimpleNamespace(
            physics=SimpleNamespace(xpos=torch.full((4, 1, 3), .03)), base=0,
            random_commands=True, dt=.01, targets=targets, stand_start_xy=torch.zeros(4, 2),
            config={'locomotion_stationary_from_targets': True, 'fudan_velocity_tracking': True},
            zero_command_speed_weight=0.,
        )
        args = (torch.zeros(4, 2), torch.zeros(4, 6), torch.zeros(4, 13),
                torch.zeros(4, dtype=torch.bool), commands)
        velocity = torch.tensor([[0., .05]]).expand(4, 2)
        initial_anchor = state.stand_start_xy.clone()
        original, _ = MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=velocity)
        expected_anchor = state.stand_start_xy.clone()
        state.stand_start_xy.copy_(initial_anchor)
        state.zero_command_speed_weight = .4
        updated, _ = MujocoWarpWheelLeg._reward(state, *args, world_xy_velocity=velocity)
        penalty = -.4 * (math.hypot(.05, .02) - .02)
        torch.testing.assert_close(updated - original, torch.tensor([penalty, penalty, 0., 0.]))
        torch.testing.assert_close(state.stand_start_xy, expected_anchor, rtol=0, atol=0)


@unittest.skipUnless(GYM_AVAILABLE, 'Isaac Gym runtime is required for adapter reward tests')
class GymStationaryPhaseRewardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from wheelleg.backends.isaacgym.environment import IsaacGymBalance
        cls.adapter = IsaacGymBalance

    def make_state(self, enabled):
        commands = torch.zeros(4, 4)
        commands[:, 0] = torch.tensor([.015, -.015, 0., .016])
        commands[:, 3] = .09
        targets = commands.clone()
        targets[3, 0] = 0.
        sensors = torch.zeros(4, 13)
        sensors[:, 5:7] = .09
        root = torch.zeros(4, 13)
        root[:, 0] = torch.tensor([.03, -.03, .03, -.03])
        linear = torch.zeros(4, 3)
        linear[:, 0] = commands[:, 0]
        return SimpleNamespace(
            execution=SimpleNamespace(guard_mask=torch.zeros(4, dtype=torch.long)),
            _sensor_truth=lambda: sensors, commands=commands, command_targets=targets,
            root_states=root, start_xy=torch.zeros(4, 2), pitch=torch.zeros(4), roll=torch.zeros(4),
            lin_vel=linear, ang_vel=torch.zeros(4, 3), random_commands=True,
            locomotion_stationary_from_targets=enabled, obs_buf=torch.randn(4, 132),
        )

    def test_same_target_phase_controls_anchor_and_position_term(self):
        state = self.make_state(True)
        obs = state.obs_buf.clone()
        commands, targets = state.commands.clone(), state.command_targets.clone()
        actual = self.adapter._rewards(state, torch.zeros(4, dtype=torch.bool))
        torch.testing.assert_close(state.start_xy[:2], state.root_states[:2, :2], rtol=0, atol=0)
        torch.testing.assert_close(state.start_xy[2:], torch.zeros(2, 2), rtol=0, atol=0)
        expected = locomotion_reward(
            torch.zeros(4, 2), state.lin_vel, state.ang_vel,
            state.root_states[:, :2] - state.start_xy, torch.zeros(4), torch.zeros(4, dtype=torch.bool),
            commands[:, 0], commands[:, 2], stationary_mask=torch.tensor([False, False, True, True]),
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(state.obs_buf, obs, rtol=0, atol=0)
        torch.testing.assert_close(state.commands, commands, rtol=0, atol=0)
        torch.testing.assert_close(state.command_targets, targets, rtol=0, atol=0)

    def test_disabled_adapter_preserves_legacy_mask_and_anchor(self):
        state = self.make_state(False)
        state.commands[3, 0] = .08
        expected_anchor = state.start_xy.clone()
        expected_anchor[3] = state.root_states[3, :2]
        expected = locomotion_reward(
            torch.zeros(4, 2), state.lin_vel, state.ang_vel,
            state.root_states[:, :2] - expected_anchor, torch.zeros(4), torch.zeros(4, dtype=torch.bool),
            state.commands[:, 0], state.commands[:, 2],
        )
        actual = self.adapter._rewards(state, torch.zeros(4, dtype=torch.bool))
        torch.testing.assert_close(state.start_xy, expected_anchor, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_configuration_defaults_to_false_and_rejects_non_boolean(self):
        for value in (None, 0, 1, 'true', [], {}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'locomotion_stationary_from_targets'):
                    self.adapter({'locomotion_stationary_from_targets': value}, 1, 1, 'cpu', 1.)
        state = self.adapter.__new__(self.adapter)
        with patch('wheelleg.backends.isaacgym.environment.resolve_robot_spec', side_effect=RuntimeError('stop before simulator')):
            with self.assertRaisesRegex(RuntimeError, 'stop before simulator'):
                self.adapter.__init__(state, {}, 1, 1, 'cpu', 1.)
        self.assertIs(state.locomotion_stationary_from_targets, False)


if __name__ == '__main__':
    unittest.main()
