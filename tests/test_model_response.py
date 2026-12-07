"""Trial gains are explicit and never change actuator protection or source models."""
from copy import deepcopy
import unittest

from wheelleg.core.rewards.model_response import (motor_model_for_trial, apply_trial_damping,
    apply_startup_balance_candidate, apply_startup_assistance_profile)


class ModelResponseTest(unittest.TestCase):
    def test_preserve_saved_channels_when_overriding_one(self):
        source = {'hip_tau_s': .003, 'wheel_tau_s': .002}
        override = motor_model_for_trial(source, .001669)
        self.assertEqual(override, {'hip_tau_s': .001669, 'wheel_tau_s': .002})
        self.assertEqual(source, {'hip_tau_s': .003, 'wheel_tau_s': .002})
        self.assertEqual(motor_model_for_trial({}), {'hip_tau_s': 0., 'wheel_tau_s': 0.})

    def test_invalid_lag_rejected(self):
        for value in [-1., float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                motor_model_for_trial({}, value)

    def test_only_damping_changes(self):
        original = {'control': {'leg_kd': .08, 'leg_differential_kd': .08},
                    'rainforce': {'hip_damping_filter_s': .004, 'wheel_guard_rad_s': 10.,
                                  'hip_iq_limit_a': 2.3, 'wheel_budget_end_nm': .1}}
        candidate = deepcopy(original)
        self.assertEqual(apply_trial_damping(candidate, .01, .01),
                         {'leg_kd': .01, 'leg_differential_kd': .01})
        self.assertEqual(candidate['rainforce'], original['rainforce'])
        before = deepcopy(candidate)
        with self.assertRaises(ValueError):
            apply_trial_damping(candidate, .005, float('nan'))
        self.assertEqual(before, candidate)

    def test_startup_profile_keeps_limits(self):
        from wheelleg.config import standing_config
        source=standing_config(.08)
        candidate=deepcopy(source)
        apply_startup_balance_candidate(candidate,startup_height_m=.08)
        self.assertEqual(candidate['rainforce']['hip_target_length_m'],.08)
        self.assertEqual(candidate['control']['leg_kd'],.008)
        for k in ('wheel_guard_rad_s','wheel_budget_end_nm','hip_iq_limit_a',
                  'hip_iq_slew_a_s','wheel_slew_nm_s','neutral_diff_cap_nm'):
            self.assertEqual(candidate['rainforce'][k],source['rainforce'][k])
        self.assertNotIn('startup_balance',source['control'])

    def test_direct_stage_only_removes_balance_feedback(self):
        from wheelleg.config import standing_config
        full=standing_config(.09)
        direct=deepcopy(full)
        apply_startup_assistance_profile(full,'full',.09)
        apply_startup_assistance_profile(direct,'direct',.09)
        self.assertIn('startup_balance',full['control'])
        self.assertNotIn('startup_balance',direct['control'])
        self.assertEqual(full['rainforce'],direct['rainforce'])
        self.assertEqual({k:v for k,v in full['control'].items() if k!='startup_balance'},direct['control'])


if __name__ == '__main__':
    unittest.main()
