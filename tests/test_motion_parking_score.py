"""Acceptance requires tracking as well as stop/hold, with latched failures."""
import unittest

import numpy as np

from wheelleg.core.rewards.motion_parking_score import score_motion_parking


class MotionParkingScoreTest(unittest.TestCase):
    def trace(self):
        times = np.arange(10201) * .01
        xy = np.zeros((len(times), 1, 2))
        velocity = np.zeros_like(xy)
        forward = np.zeros((len(times), 1))
        forward[(times > 7) & (times <= 17), 0] = .04
        return times, xy, velocity, forward, np.zeros_like(forward, dtype=bool)

    def score(self, values):
        return score_motion_parking(*values, [.04])[0]

    def test_complete_tracking_and_stationary_trace_passes(self):
        result = self.score(self.trace())
        self.assertTrue(result['passed'])
        self.assertEqual(result['tracking_rmse_m_s'], 0.)

    def test_stationary_policy_cannot_pass_without_following_drive_command(self):
        values = list(self.trace())
        values[3][:] = 0.
        result = self.score(values)
        self.assertFalse(result['tracking_pass'])
        self.assertTrue(result['stop_displacement_pass'])
        self.assertFalse(result['passed'])

    def test_one_terminal_speed_spike_fails_sustained_speed_requirement(self):
        values = list(self.trace())
        values[2][2180, 0, 1] = .02  # equality also fails strictly-below condition
        result = self.score(values)
        self.assertFalse(result['terminal_speed_pass'])
        self.assertFalse(result['passed'])

    def test_peak_displacement_and_late_drift_cannot_hide_in_final_pose(self):
        values = list(self.trace())
        values[1][1800, 0, 0] = .051
        values[1][7000, 0, 0] = .051
        result = self.score(values)
        self.assertFalse(result['stop_displacement_pass'])
        self.assertFalse(result['long_hold_pass'])

    def test_reset_after_failure_does_not_allow_pass(self):
        values = list(self.trace())
        values[4][300, 0] = True
        result = self.score(values)
        self.assertEqual(result['first_failure_s'], 3.)
        self.assertFalse(result['completed_protocol'])
        self.assertFalse(result['passed'])

    def test_early_exit_cannot_pass_long_hold(self):
        values = [value[:2300] for value in self.trace()]
        result = self.score(values)
        self.assertIsNone(result['hold_80s_max_displacement_m'])
        self.assertFalse(result['completed_protocol'])
        self.assertFalse(result['passed'])

    def test_long_hold_uses_release_anchor_not_a_fresh_five_centimeter_budget(self):
        values = list(self.trace())
        values[1][1701:2201, 0, 0] = .04
        values[1][2201:, 0, 0] = .08
        result = self.score(values)
        self.assertTrue(result['stop_displacement_pass'])
        self.assertAlmostEqual(result['hold_80s_increment_from_stop_end_m'], .04)
        self.assertAlmostEqual(result['hold_80s_max_displacement_m'], .08)
        self.assertFalse(result['long_hold_pass'])

    def test_late_failure_preserves_earlier_tracking_and_stop_subscores(self):
        values = list(self.trace())
        values[4][5000, 0] = True
        values[1][5001:, 0] = np.nan
        values[2][5001:, 0] = np.nan
        values[3][5001:, 0] = np.nan
        result = self.score(values)
        self.assertTrue(result['tracking_pass'])
        self.assertTrue(result['stop_displacement_pass'])
        self.assertTrue(result['terminal_speed_pass'])
        self.assertFalse(result['long_hold_pass'])
        self.assertFalse(result['passed'])

    def test_last_half_second_of_long_hold_speed_is_required(self):
        values = list(self.trace())
        values[2][-10, 0, 0] = .021
        result = self.score(values)
        self.assertTrue(result['long_hold_pass'])
        self.assertFalse(result['hold_terminal_speed_pass'])
        self.assertFalse(result['passed'])


if __name__ == '__main__':
    unittest.main()
