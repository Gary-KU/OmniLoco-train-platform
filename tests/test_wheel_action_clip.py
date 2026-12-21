"""Wheel-only clip opt-in and checkpoint guards; never creates a simulator."""
from dataclasses import asdict
import importlib.util
from types import SimpleNamespace
import unittest

GYM_AVAILABLE = False
if importlib.util.find_spec('isaacgym') is not None:
    try:
        import isaacgym  # noqa: F401; must precede torch
        GYM_AVAILABLE = True
    except ImportError:
        pass

import torch
from wheelleg.core.control.rainforce import (
    RainForceConfig, action_contract, clip_actor_actions,
    position_velocity_targets, validate_checkpoint_action_contract,
    validate_checkpoint_action_transfer,
)


class WheelActionClipTest(unittest.TestCase):
    def config(self, **kwargs):
        return RainForceConfig(action_interface='position_velocity_v1', **kwargs)

    def state(self, config=None):
        config = config or self.config()
        values = asdict(config)
        if values['wheel_action_clip'] == 1.:
            values.pop('wheel_action_clip')  # Existing checkpoints do not have this field.
        return dict(legged_gym_env_config=dict(rainforce=values),
                    policy_action_contract=action_contract(config))

    def actions(self):
        return torch.tensor([[101., -101., 1.1, -1.1, 101., -101.],
                             [.1, -.1, .5, -.5, 1.01, -1.01],
                             [-200., 200., -1., 1., -123.5, 456.25]])

    def test_default_environment_and_decode_are_exact_legacy(self):
        torch.manual_seed(19)
        raw = torch.randn(128, 6) * 200
        inverse = torch.randn(128, 4)
        for config in (self.config(), self.config(wheel_action_clip=1.)):
            actual = clip_actor_actions(raw, config)
            legacy = raw.clamp(-100, 100)
            self.assertTrue(torch.equal(actual, legacy))
            hips, wheels = position_velocity_targets(actual, inverse, config)
            old = legacy.clamp(-1, 1)
            self.assertTrue(torch.equal(hips, inverse + config.hip_position_scale_rad * old[:, :4]))
            self.assertTrue(torch.equal(wheels, config.wheel_velocity_scale_rad_s * old[:, 4:]))

    def test_unclip_bypasses_both_wheel_limits_and_preserves_hip_limits(self):
        raw, cfg = self.actions(), self.config(wheel_action_clip=None)
        outer = clip_actor_actions(raw, cfg)
        self.assertTrue(torch.equal(outer[:, :4], raw[:, :4].clamp(-100, 100)))
        self.assertTrue(torch.equal(outer[:, 4:], raw[:, 4:]))
        inverse = torch.ones(3, 4)
        hip, wheel = position_velocity_targets(outer, inverse, cfg)
        self.assertTrue(torch.equal(hip, inverse + .2 * raw[:, :4].clamp(-1, 1)))
        self.assertTrue(torch.equal(wheel, 10 * raw[:, 4:]))
        self.assertGreater(float(wheel.abs().max()), 1000)
        self.assertTrue(torch.equal(raw, self.actions()), 'Caller-owned raw actions must not be modified')

    def test_nondefault_finite_clip_changes_decoder_only(self):
        cfg, raw = self.config(wheel_action_clip=2.), self.actions()
        outer = clip_actor_actions(raw, cfg)
        self.assertTrue(torch.equal(outer, raw.clamp(-100, 100)))
        _, wheel = position_velocity_targets(outer, torch.zeros(3, 4), cfg)
        self.assertTrue(torch.equal(wheel, 10 * outer[:, 4:].clamp(-2, 2)))

    def test_scale_is_preserved_as_units_not_silently_increased(self):
        cfg = self.config(wheel_action_clip=None, wheel_velocity_scale_rad_s=10.)
        raw = torch.tensor([[0., 0., 0., 0., .25, -2.]])
        _, wheel = position_velocity_targets(raw, torch.zeros(1, 4), cfg)
        self.assertTrue(torch.equal(wheel, torch.tensor([[2.5, -20.]])))

    def test_invalid_clip_configuration(self):
        for value in (False, True, 0, -1., float('nan'), float('inf'), 'none', []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'Wheel action clip'):
                self.config(wheel_action_clip=value)
        with self.assertRaisesRegex(ValueError, 'position_velocity'):
            RainForceConfig(wheel_action_clip=None)

    def test_default_contract_is_exact_old_dictionary(self):
        expected = dict(version='position_velocity_v1', actor_shape=[1, 6], observation_shape=[1, 132],
            control_period_s=.002, policy_period_s=.002, can_order=[1, 2, 5, 6, 3, 7],
            hip_action='IK-relative training-joint angle offset', wheel_action='chassis-forward target angular velocity',
            effective_action_clip=[-1., 1.], hip_scale=.2, hip_scale_unit='rad',
            wheel_scale=10., wheel_scale_unit='rad/s', wheel_velocity_kd_nm_s_rad=.01,
            previous_action='raw Actor output clipped to +/-100; before target/current limits',
            legacy_torque_weights_compatible=False)
        self.assertEqual(action_contract(self.config()), expected)
        self.assertEqual(action_contract(self.config(wheel_action_clip=1.)), expected)
        self.assertEqual(validate_checkpoint_action_contract(self.state()), expected)

    def test_unclip_contract_reports_previous_action_and_distinct_limits(self):
        contract = action_contract(self.config(wheel_action_clip=None))
        self.assertIsNone(contract['wheel_action_clip'])
        self.assertEqual(contract['effective_action_clip'], dict(hips=[-1., 1.], wheels=None))
        self.assertIn('wheels unclipped', contract['previous_action'])
        self.assertEqual(contract['wheel_scale'], 10.)
        self.assertEqual(contract['wheel_scale_unit'], 'rad/s')
        state = self.state(self.config(wheel_action_clip=None))
        self.assertEqual(validate_checkpoint_action_contract(state), contract)

    def test_matching_contract_full_resume_is_unchanged(self):
        for clip in (1., None, 2.):
            state = self.state(self.config(wheel_action_clip=clip))
            self.assertIsNone(validate_checkpoint_action_transfer(state, state['policy_action_contract']))

    def test_changed_clip_full_resume_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'actor-only'):
            validate_checkpoint_action_transfer(self.state(), action_contract(self.config(wheel_action_clip=None)))

    def test_actor_only_clip_change_and_reverse_are_allowed_with_provenance(self):
        for old, new in ((1., None), (None, 1.), (1., 2.)):
            result = validate_checkpoint_action_transfer(self.state(self.config(wheel_action_clip=old)),
                action_contract(self.config(wheel_action_clip=new)), actor_only=True)
            self.assertEqual(result['from_wheel_action_clip'], old)
            self.assertEqual(result['to_wheel_action_clip'], new)
            self.assertTrue(result['actor_only_required'])
            self.assertLessEqual(set(result['changed_contract_keys']),
                {'effective_action_clip', 'previous_action', 'wheel_action_clip'})

    def test_actor_only_rejects_other_contract_changes(self):
        baseline = action_contract(self.config(wheel_action_clip=None))
        for key, value in (('wheel_scale', 20.), ('wheel_scale_unit', 'm/s'),
                           ('version', 'torque_residual_v1'), ('hip_scale', .4),
                           ('wheel_velocity_kd_nm_s_rad', .02), ('can_order', [1, 2, 3, 4, 5, 6])):
            changed = dict(baseline, **{key: value})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'contract mismatch'):
                validate_checkpoint_action_transfer(self.state(), changed, actor_only=True)

    def test_invalid_saved_metadata_cannot_be_bypassed_with_actor_only(self):
        saved = self.state()
        saved['policy_action_contract']['wheel_scale'] = 20.
        with self.assertRaisesRegex(ValueError, 'matching action contract'):
            validate_checkpoint_action_transfer(saved, action_contract(self.config(wheel_action_clip=None)), actor_only=True)


@unittest.skipUnless(importlib.util.find_spec('mujoco') is not None,
                     'MuJoCo runtime required for no-physics adapter hook')
class MujocoClipHookTest(unittest.TestCase):
    def test_shared_hook_without_environment_construction_or_physics(self):
        from wheelleg.backends.mujoco.environment import MujocoWheelLeg
        env = MujocoWheelLeg.__new__(MujocoWheelLeg)
        raw = WheelActionClipTest().actions()
        for clip in (1., None, 2.):
            config = RainForceConfig(action_interface='position_velocity_v1', wheel_action_clip=clip)
            env.rainforce = SimpleNamespace(contract=SimpleNamespace(config=config))
            self.assertTrue(torch.equal(env._clip_actions(raw), clip_actor_actions(raw, config)))
        env.rainforce = None
        self.assertTrue(torch.equal(env._clip_actions(raw), raw.clamp(-100, 100)))


@unittest.skipUnless(GYM_AVAILABLE, 'Isaac Gym runtime required for no-physics adapter hooks')
class GymClipHookTest(unittest.TestCase):
    def test_balance_shared_hook_and_base_default_without_physics(self):
        from wheelleg.backends.isaacgym.environment import IsaacGymBalance
        from wheelleg.backends.isaacgym.robot import WheelLegRobot
        raw = WheelActionClipTest().actions()
        base = WheelLegRobot.__new__(WheelLegRobot)
        self.assertTrue(torch.equal(base._clip_actions(raw), raw.clamp(-100, 100)))
        env = IsaacGymBalance.__new__(IsaacGymBalance)
        for clip in (1., None, 2.):
            config = RainForceConfig(action_interface='position_velocity_v1', wheel_action_clip=clip)
            env.execution = SimpleNamespace(contract=SimpleNamespace(config=config))
            self.assertTrue(torch.equal(env._clip_actions(raw), clip_actor_actions(raw, config)))

    def test_robot_step_uses_adapter_hook_before_control(self):
        from wheelleg.backends.isaacgym.environment import IsaacGymBalance
        from wheelleg.backends.isaacgym.robot import WheelLegRobot
        class ReachedControl(Exception):
            pass
        env = IsaacGymBalance.__new__(IsaacGymBalance)
        env.closed, env.num_envs, env.num_actions, env.device, env.terrain_model = False, 3, 6, 'cpu', None
        env.actions = torch.zeros(3, 6)
        env.execution = SimpleNamespace(contract=SimpleNamespace(config=RainForceConfig(
            action_interface='position_velocity_v1', wheel_action_clip=None)))
        def stop_before_physics():
            raise ReachedControl()
        env._prepare_control = stop_before_physics
        raw = WheelActionClipTest().actions()
        with self.assertRaises(ReachedControl):
            WheelLegRobot.step(env, raw)
        self.assertTrue(torch.equal(env.actions, clip_actor_actions(raw, env.execution.contract.config)))


if __name__ == '__main__':
    unittest.main()
