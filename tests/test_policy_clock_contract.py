"""CPU-only metadata, CLI recipe and export tests; never constructs a simulator."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omniloco.config import load_experiment_config, standing_config
from omniloco.core.control.rainforce import (
    RainForceConfig, action_contract, validate_checkpoint_action_contract,
    validate_checkpoint_action_transfer,
)
from omniloco.deployment.acceptance import write_controller_config
from omniloco.workflows.train import (
    SENSOR_MEASUREMENT_KEYS, apply_controller_override, configure_sensor_measurement,
    main, validate_sensor_measurement_transfer,
)


class PolicyClockContractTest(unittest.TestCase):
    def environment(self, dt=.0005, decimation=20):
        config = standing_config(.09)
        config['sim']['dt'] = dt
        config['control']['decimation'] = decimation
        return config

    def state(self, config=None, *, legacy=False):
        config = self.environment() if config is None else deepcopy(config)
        contract = action_contract(config['rainforce'], environment_config=config)
        if legacy:
            contract['policy_period_s'] = contract['control_period_s']
        return dict(legged_gym_env_config=config, policy_action_contract=contract)

    def test_full_environment_separates_policy_and_actuator_periods(self):
        config = self.environment()
        contract = action_contract(config['rainforce'], environment_config=config)
        self.assertEqual(contract['control_period_s'], .002)
        self.assertEqual(contract['policy_period_s'], .01)
        self.assertEqual(validate_checkpoint_action_contract(self.state(config)), contract)

    def test_actuator_only_and_clockless_legacy_fixtures_keep_old_contract(self):
        actuator = RainForceConfig(action_interface='position_velocity_v1')
        old = action_contract(actuator)
        self.assertEqual(old['policy_period_s'], .002)
        for extra in ({}, {'control': {'leg_kd': .08}}):
            config = dict(rainforce=asdict(actuator), **extra)
            self.assertEqual(validate_checkpoint_action_contract(dict(
                legged_gym_env_config=config, policy_action_contract=old)), old)

    def test_partial_or_invalid_clock_is_rejected(self):
        config = self.environment()
        invalid = ({'sim': {'dt': .0005}}, {'control': {'decimation': 20}},
                   {'sim': None, 'control': {}},
                   {'sim': {'dt': float('nan')}, 'control': {'decimation': 20}},
                   {'sim': {'dt': True}, 'control': {'decimation': 20}},
                   {'sim': {'dt': .0005}, 'control': {'decimation': True}},
                   {'sim': {'dt': .0005}, 'control': {'decimation': 2.}},
                   {'sim': {'dt': .0005}, 'control': {'decimation': 1}})
        for clock in invalid:
            with self.subTest(clock=clock), self.assertRaisesRegex(ValueError, 'Policy period'):
                action_contract(config['rainforce'], environment_config=clock)

    def test_old_period_mislabel_is_warned_normalized_without_mutating_checkpoint(self):
        state = self.state(legacy=True)
        before = deepcopy(state)
        with self.assertWarnsRegex(RuntimeWarning, 'mislabeled policy_period_s'):
            corrected = validate_checkpoint_action_contract(state)
        self.assertEqual(corrected['policy_period_s'], .01)
        self.assertEqual(state, before)

    def test_legacy_period_exception_cannot_hide_other_contract_corruption(self):
        for key, value in (('wheel_scale', 20.), ('wheel_scale_unit', 'm/s'),
                           ('control_period_s', .004), ('policy_period_s', .005),
                           ('can_order', [1, 2, 3, 4, 5, 6]), ('hip_scale', .4)):
            state = self.state(legacy=True)
            state['policy_action_contract'][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'matching action contract'):
                validate_checkpoint_action_contract(state)

    def test_period_change_requires_actor_only_and_records_transition(self):
        state = self.state(self.environment(decimation=4))
        requested = action_contract(self.environment()['rainforce'], environment_config=self.environment())
        with self.assertRaisesRegex(ValueError, 'actor-only'):
            validate_checkpoint_action_transfer(state, requested)
        changed = validate_checkpoint_action_transfer(state, requested, actor_only=True)
        self.assertEqual(changed['changed_contract_keys'], ['policy_period_s'])
        self.assertEqual(changed['from_policy_period_s'], .002)
        self.assertEqual(changed['to_policy_period_s'], .01)
        self.assertTrue(changed['actor_only_required'])

    def test_matching_legacy_clock_can_fully_resume_after_normalization(self):
        state = self.state(legacy=True)
        requested = action_contract(state['legged_gym_env_config']['rainforce'],
                                    environment_config=state['legged_gym_env_config'])
        with self.assertWarns(RuntimeWarning):
            self.assertIsNone(validate_checkpoint_action_transfer(state, requested))

    def test_actor_only_clock_and_clip_change_does_not_allow_unit_changes(self):
        state = self.state(self.environment(decimation=4))
        new_config = self.environment()
        new_config['rainforce']['wheel_action_clip'] = None
        requested = action_contract(new_config['rainforce'], environment_config=new_config)
        result = validate_checkpoint_action_transfer(state, requested, actor_only=True)
        self.assertIsNone(result['to_wheel_action_clip'])
        for key, value in (('wheel_scale', 20.), ('policy_period_s', 0.), ('policy_period_s', True)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_checkpoint_action_transfer(state, dict(requested, **{key: value}), actor_only=True)

    def test_controller_export_uses_validated_clock_instead_of_raw_legacy_metadata(self):
        state = self.state(legacy=True)
        with tempfile.TemporaryDirectory() as tmp, self.assertWarns(RuntimeWarning):
            write_controller_config(tmp, state, dict(simulation_stage_passed=False))
            output = json.loads((Path(tmp) / 'controller_config.json').read_text())
        self.assertEqual(output['policy_action_contract']['policy_period_s'], .01)
        self.assertEqual(output['policy_action_contract']['control_period_s'], .002)
        self.assertEqual(state['policy_action_contract']['policy_period_s'], .002)

    def test_controller_export_rejects_bad_units_before_writing(self):
        state = self.state()
        state['policy_action_contract']['wheel_scale_unit'] = 'm/s'
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_controller_config(tmp, state, dict(simulation_stage_passed=False))
            self.assertFalse((Path(tmp) / 'controller_config.json').exists())


class ControllerRecipeOverrideTest(unittest.TestCase):
    def test_redundant_name_preserves_all_recipe_and_dotted_overrides(self):
        config = load_experiment_config('balance_rainforce', overrides=[
            'env.rainforce.wheel_action_clip=null', 'env.rainforce.wheel_guard_rad_s=null',
            'env.rainforce.wheel_speed_filter_s=0.006366197723675814'])['env']
        before = deepcopy(config)
        self.assertFalse(apply_controller_override(config, 'rainforce', .09))
        self.assertEqual(config, before)

    def test_switching_named_controller_replaces_only_execution_section(self):
        config = standing_config(.09)
        commands = deepcopy(config['commands'])
        self.assertTrue(apply_controller_override(config, 'direct_pd', .09))
        self.assertNotIn('rainforce', config)
        self.assertEqual(config['execution']['type'], 'direct_pd')
        self.assertEqual(config['commands'], commands)
        config['execution']['wheel_kd'] = 123.
        before = deepcopy(config)
        self.assertFalse(apply_controller_override(config, 'direct_pd', .09))
        self.assertEqual(config, before)

    def test_explicit_json_replaces_even_the_same_controller_type(self):
        config = standing_config(.09)
        config['rainforce']['wheel_action_clip'] = None
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / 'rainforce.json'
            profile.write_text(json.dumps(dict(type='rainforce', hip_blend_s=1.25)))
            self.assertTrue(apply_controller_override(config, str(profile), .09))
        self.assertEqual(config['rainforce'], dict(hip_blend_s=1.25))


class _TrainingCaptured(Exception):
    pass


class SensorMeasurementVersionTest(unittest.TestCase):
    def test_backend_draw_schedule_and_physical_delay_are_explicit(self):
        for backend, schedule in (('mujoco_warp', 'policy_block_v1'),
                                  ('isaacgym', 'feedback_inline_v1')):
            config = standing_config(.09)
            model = configure_sensor_measurement(config, backend)
            self.assertEqual(model, dict(measurement_model='feedback_shared_v1',
                sample_period_s=.001, policy_period_s=.01, policy_delay_steps=1,
                noise_draw_schedule=schedule))
            self.assertEqual(config['sensors']['delay_steps'], 1)
            self.assertEqual({key:config['sensors'][key] for key in SENSOR_MEASUREMENT_KEYS}, model)

    def test_execution_feedback_clock_has_priority_and_missing_value_uses_runtime_default(self):
        config = standing_config(.09, controller='direct_pd')
        config['execution']['feedback_period_s'] = .002
        self.assertEqual(configure_sensor_measurement(config, 'isaacgym')['sample_period_s'], .002)
        config['execution'].pop('feedback_period_s')
        self.assertEqual(configure_sensor_measurement(config, 'isaacgym')['sample_period_s'], .001)

    def test_unversioned_source_requires_actor_only_and_is_not_modified(self):
        source = standing_config(.09)
        before = deepcopy(source)
        requested = configure_sensor_measurement(deepcopy(source), 'mujoco_warp')
        with self.assertRaisesRegex(ValueError, 'unversioned.*actor-only'):
            validate_sensor_measurement_transfer(source, requested)
        override = validate_sensor_measurement_transfer(source, requested, actor_only=True)
        self.assertEqual(override['from_sensor_measurement'], dict.fromkeys(SENSOR_MEASUREMENT_KEYS))
        self.assertEqual(override['to_sensor_measurement'], requested)
        self.assertEqual(source, before)

    def test_matching_source_resumes_but_each_semantic_change_requires_actor_only(self):
        source = standing_config(.09)
        requested = configure_sensor_measurement(source, 'mujoco_warp')
        self.assertIsNone(validate_sensor_measurement_transfer(source, requested))
        for key, value in (('measurement_model','old'), ('sample_period_s',.002),
                           ('policy_period_s',.02), ('policy_delay_steps',0),
                           ('noise_draw_schedule','feedback_inline_v1')):
            modified = deepcopy(source)
            modified['sensors'][key] = value
            before = deepcopy(modified)
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, 'actor-only'):
                    validate_sensor_measurement_transfer(modified, requested)
                override = validate_sensor_measurement_transfer(modified, requested, actor_only=True)
                self.assertEqual(override['from_sensor_measurement'][key], value)
                self.assertEqual(modified, before)

    def test_invalid_sampling_clock_is_rejected_before_stamping_metadata(self):
        for value in (0., -.001, True, float('nan'), .003):
            config = standing_config(.09)
            config['rainforce']['feedback_period_s'] = value
            before = deepcopy(config)
            with self.subTest(value=value), self.assertRaises(ValueError):
                configure_sensor_measurement(config, 'mujoco_warp')
            self.assertNotIn('measurement_model', config['sensors'])
            self.assertEqual(config['sensors'], before['sensors'])


class TrainClockWiringTest(unittest.TestCase):
    def run_to_trainer(self, *, saved_clock=None, requested_clock=(.0005, 20), actor_only=False,
                       redundant_controller=False, legacy_sensor_model=False):
        recipe = load_experiment_config('balance_rainforce')
        recipe['run'].update(iterations=1, rollout_steps=4, num_envs=2, device='cpu')
        recipe['env']['sim']['dt'], recipe['env']['control']['decimation'] = requested_clock
        recipe['env']['rainforce'].update(wheel_action_clip=None, wheel_guard_rad_s=None,
                                           wheel_speed_filter_s=.006366197723675814)
        captured = []

        def trainer(*args, **kwargs):
            captured.append(dict(metadata=kwargs['checkpoint_metadata'](), config=deepcopy(kwargs['environment_config'])))
            raise _TrainingCaptured()

        with tempfile.TemporaryDirectory() as tmp:
            args = ['train', '--backend', 'mujoco_warp', '--experiment', 'balance_rainforce',
                    '--device', 'cpu', '--log-root', tmp]
            if redundant_controller:
                args += ['--controller', 'rainforce']
            saved = None
            if saved_clock is not None:
                config = deepcopy(recipe['env'])
                config['sim']['dt'], config['control']['decimation'] = saved_clock
                if not legacy_sensor_model:
                    configure_sensor_measurement(config, 'mujoco_warp')
                saved = dict(simulator='mujoco_warp', asset_fingerprint='fixture',
                    legged_gym_env_config=config, training_config=recipe['train'],
                    policy_action_contract=action_contract(config['rainforce'], environment_config=config))
                checkpoint = Path(tmp) / 'fixture.pt'
                checkpoint.write_bytes(b'fixture identity; torch.load is mocked')
                args += ['--checkpoint', str(checkpoint)]
                if actor_only:
                    args += ['--actor-only']
            with patch.object(sys, 'argv', args), \
                 patch('omniloco.config.load_experiment_config', return_value=recipe), \
                 patch('omniloco.core.model.geometry.asset_fingerprint', return_value='fixture'), \
                 patch('omniloco.backends.make_environment', return_value=SimpleNamespace()) as environment, \
                 patch('omniloco.learning.ppo_trainer.PPOTrainer', side_effect=trainer), \
                 patch('torch.load', return_value=saved), patch('torch.manual_seed'), patch('torch.set_num_threads'):
                try:
                    main()
                except _TrainingCaptured:
                    pass
                except Exception:
                    environment.assert_not_called()
                    raise
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_new_training_metadata_and_redundant_controller_keep_recipe(self):
        result = self.run_to_trainer(redundant_controller=True)
        contract = result['metadata']['policy_action_contract']
        self.assertEqual(contract['policy_period_s'], .01)
        self.assertEqual(contract['control_period_s'], .002)
        self.assertIsNone(result['config']['rainforce']['wheel_action_clip'])
        self.assertIsNone(result['config']['rainforce']['wheel_guard_rad_s'])
        self.assertGreater(result['config']['rainforce']['wheel_speed_filter_s'], 0)
        self.assertEqual(result['metadata']['balance_provenance']['initialization'], 'fresh_actor')
        measurement = result['metadata']['balance_provenance']['sensor_measurement']
        self.assertEqual(measurement['measurement_model'], 'feedback_shared_v1')
        self.assertEqual(measurement['noise_draw_schedule'], 'policy_block_v1')
        self.assertEqual(measurement['sample_period_s'], .001)
        self.assertEqual({key:result['config']['sensors'][key] for key in SENSOR_MEASUREMENT_KEYS}, measurement)
        hashes = result['metadata']['balance_provenance']['source_sha256']
        for relative in ('core/observations/sensors.py', 'core/observations/odometry.py',
                         'core/control/encoder_hold.py', 'core/control/parking_pitch_trim.py'):
            self.assertIn('src/omniloco/' + relative, hashes)

    def test_clock_change_full_resume_rejected_before_environment(self):
        with self.assertRaisesRegex(ValueError, 'actor-only'):
            self.run_to_trainer(saved_clock=(.0005, 4))

    def test_clock_change_actor_only_keeps_requested_actual_clock(self):
        result = self.run_to_trainer(saved_clock=(.0005, 4), actor_only=True)
        self.assertEqual(result['config']['control']['decimation'], 20)
        self.assertEqual(result['metadata']['policy_action_contract']['policy_period_s'], .01)
        override = result['metadata']['balance_provenance']['action_contract_override']
        self.assertEqual(override['from_policy_period_s'], .002)
        self.assertEqual(override['to_policy_period_s'], .01)

    def test_equal_period_different_factorization_cannot_be_changed_by_control_copy(self):
        result = self.run_to_trainer(saved_clock=(.001, 10))
        config = result['config']
        self.assertEqual(config['sim']['dt'] * config['control']['decimation'], .01)
        self.assertEqual(result['metadata']['policy_action_contract']['policy_period_s'], .01)

    def test_unversioned_sensor_full_resume_rejected_before_environment(self):
        with self.assertRaisesRegex(ValueError, 'sensor measurement.*actor-only'):
            self.run_to_trainer(saved_clock=(.0005, 20), legacy_sensor_model=True)

    def test_unversioned_sensor_actor_only_records_explicit_migration(self):
        result = self.run_to_trainer(saved_clock=(.0005, 20), actor_only=True, legacy_sensor_model=True)
        override = result['metadata']['balance_provenance']['sensor_measurement_override']
        self.assertEqual(override['from_sensor_measurement'], dict.fromkeys(SENSOR_MEASUREMENT_KEYS))
        self.assertEqual(override['to_sensor_measurement']['measurement_model'], 'feedback_shared_v1')
        self.assertTrue(override['actor_only_required'])


if __name__ == '__main__':
    unittest.main()
