import unittest

from wheelleg.learning.teacher_protection import validate_wheel_profile_transfer


class GuardedWheelTransferTests(unittest.TestCase):
    def setUp(self):
        self.old = dict(wheel_slew_nm_s=.6, wheel_guard_rad_s=None, allocation='differential_first',
                        wheel_kt_nm_a=.07643, wheel_velocity_scale_rad_s=10., dt=.002)
        self.new = dict(self.old, wheel_slew_nm_s=3., wheel_guard_rad_s=30., allocation='common_first')

    def test_only_explicit_wheel_profile_changes(self):
        validate_wheel_profile_transfer(self.old, self.new)
        self.assertIsNone(self.old['wheel_guard_rad_s'])

    def test_invalid_profile_rejected(self):
        # Simulation-only override requires an explicit None, never an omitted key.
        validate_wheel_profile_transfer(self.old, dict(self.new, wheel_slew_nm_s=None))
        for key in ('wheel_slew_nm_s', 'wheel_guard_rad_s'):
            with self.assertRaises(ValueError):
                validate_wheel_profile_transfer(self.old, {k:v for k,v in self.new.items() if k != key})
            for value in (None, 0, -1, True, float('inf'), float('nan')):
                if key == 'wheel_slew_nm_s' and value is None:
                    continue
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    validate_wheel_profile_transfer(self.old, dict(self.new, **{key: value}))
        with self.assertRaises(ValueError):
            validate_wheel_profile_transfer(self.old, dict(self.new, allocation='unknown'))

    def test_units_and_clock_must_match(self):
        for key in ('wheel_kt_nm_a', 'wheel_velocity_scale_rad_s', 'dt'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_wheel_profile_transfer(self.old, dict(self.new, **{key: 1.}))
