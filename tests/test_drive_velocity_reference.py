"""Command gating and stateless proportional forward-reference feedback."""
import unittest

import torch

from omniloco.core.control.drive_velocity_reference import DriveVelocityReference


class DriveVelocityReferenceTest(unittest.TestCase):
    def inputs(self, commands, measured=None):
        n = len(commands)
        c = torch.zeros(n, 4)
        c[:, 0] = torch.tensor(commands)
        v = torch.zeros(n) if measured is None else torch.tensor(measured)
        return c, c.clone(), v, torch.ones(n, dtype=torch.bool)

    def test_forward_reverse_and_overspeed_are_symmetric(self):
        control = DriveVelocityReference(4, 'cpu', kp=.5)
        inputs = self.inputs([.08, .08, -.08, -.08], [.04, .12, -.04, -.12])
        before = [v.clone() for v in inputs]
        result = control.update(*inputs)
        torch.testing.assert_close(result, torch.tensor([.02, -.02, -.02, .02]))
        self.assertTrue(bool(control.active.all()))
        for value, previous in zip(inputs, before):
            torch.testing.assert_close(value, previous)

    def test_limit_and_reverse_braking_reference_are_allowed(self):
        control = DriveVelocityReference(2, 'cpu', kp=2, limit=.04)
        c, t, v, ready = self.inputs([.01, -.01], [.2, -.2])
        correction = control.update(c, t, v, ready)
        torch.testing.assert_close(correction, torch.tensor([-.04, .04]))
        # A proportional braking request may cross zero; no additional sign
        # clamp is hidden in the controller.
        torch.testing.assert_close(c[:, 0]+correction, torch.tensor([-.03, .03]))

    def test_release_disables_immediately_while_slew_remains_nonzero(self):
        control = DriveVelocityReference(2, 'cpu', kp=1)
        c, t, v, ready = self.inputs([.08, -.08])
        self.assertTrue(bool(control.update(c, t, v, ready).abs().gt(0).all()))
        t[:, 0] = 0
        torch.testing.assert_close(control.update(c, t, v, ready), torch.zeros(2))
        self.assertFalse(bool(control.active.any()))

    def test_feedforward_uses_slewed_command_and_exits_on_release(self):
        control = DriveVelocityReference(3, 'cpu', kp=2., limit=.2, feedforward_scale=1.8)
        c, t, v, ready = self.inputs([.1, -.1, .2], [.1, -.1, .15])
        t[:, 0] = torch.tensor([.25, -.25, .25])
        torch.testing.assert_close(control.update(c, t, v, ready), torch.tensor([.08, -.08, .2]))
        t[:, 0] = 0.
        torch.testing.assert_close(control.update(c, t, v, ready), torch.zeros(3))

    def test_zero_slew_and_reversal_before_zero_are_disabled(self):
        control = DriveVelocityReference(4, 'cpu', kp=1)
        c, t, v, ready = self.inputs([0, 0, .04, -.04])
        t[:, 0] = torch.tensor([.08, -.08, -.08, .08])
        torch.testing.assert_close(control.update(c, t, v, ready), torch.zeros(4))
        self.assertFalse(bool(control.active.any()))

    def test_target_and_slew_turn_or_lateral_gates(self):
        control = DriveVelocityReference(6, 'cpu', kp=1)
        c, t, v, ready = self.inputs([.08]*6)
        t[0, 2] = 1e-5
        t[1, 1] = -1e-5
        c[2, 2] = .02
        c[3, 1] = -.02
        t[4, 2] = 9e-6
        c[4, 2] = .019
        correction = control.update(c, t, v, ready)
        torch.testing.assert_close(correction[:4], torch.zeros(4))
        torch.testing.assert_close(correction[4:], torch.full((2,), .04))
        self.assertEqual(control.active.tolist(), [False, False, False, False, True, True])

    def test_nonzero_threshold_is_inclusive(self):
        control = DriveVelocityReference(3, 'cpu', kp=1)
        inputs = self.inputs([1e-5, -1e-5, 9e-6])
        correction = control.update(*inputs)
        torch.testing.assert_close(correction, torch.tensor([1e-5, -1e-5, 0.]))

    def test_unready_nonfinite_rows_recover_without_memory(self):
        control = DriveVelocityReference(5, 'cpu', kp=.5)
        c, t, v, ready = self.inputs([.08]*5)
        c[0, 0] = float('nan')
        t[1, 3] = float('inf')
        v[2] = float('-inf')
        ready[3] = False
        torch.testing.assert_close(control.update(c, t, v, ready), torch.tensor([0., 0., 0., 0., .04]))
        self.assertEqual(control.active.tolist(), [False, False, False, False, True])
        torch.testing.assert_close(control.update(*self.inputs([.08]*5)), torch.full((5,), .04))

    def test_partial_reset_isolated_and_no_accumulation(self):
        control = DriveVelocityReference(3, 'cpu', kp=.5)
        inputs = self.inputs([.08, -.08, .04], [.04, -.04, 0.])
        result = control.update(*inputs).clone()
        for _ in range(100):
            torch.testing.assert_close(control.update(*inputs), result)
        control.reset(torch.tensor([1]))
        torch.testing.assert_close(control.correction, torch.tensor([.02, 0., .02]))
        self.assertEqual(control.active.tolist(), [True, False, True])
        torch.testing.assert_close(control.update(*inputs), result)

    def test_zero_gain_is_exact_noop(self):
        control = DriveVelocityReference(2, 'cpu', kp=0)
        torch.testing.assert_close(control.update(*self.inputs([.08, -.08], [-.1, .1])), torch.zeros(2), rtol=0, atol=0)
        self.assertFalse(bool(control.active.any()))

    def test_missing_and_invalid_configuration(self):
        with self.assertRaises(TypeError):
            DriveVelocityReference(1, 'cpu')
        for kwargs in [dict(kp=-1), dict(kp=True), dict(kp=float('nan')), dict(kp=float('inf')),
                       dict(kp=None), dict(kp='1'), dict(kp=1, limit=0), dict(kp=1, limit=-1),
                       dict(kp=1, limit=True), dict(kp=1, limit=float('nan'))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DriveVelocityReference(1, 'cpu', **kwargs)
        for n in [0, -1, True, 1.5]:
            with self.subTest(n=n), self.assertRaises(ValueError):
                DriveVelocityReference(n, 'cpu', kp=1)

    def test_bad_shapes_dtypes_missing_values_and_device_leave_state_unchanged(self):
        control = DriveVelocityReference(2, 'cpu', kp=.5)
        inputs = self.inputs([.08, -.08])
        previous = control.update(*inputs).clone()
        invalid = [(0, torch.zeros(2, 3)), (1, torch.zeros(1, 4)), (2, torch.zeros(2, 1)),
                   (3, torch.ones(2)), (3, torch.ones(2, 1, dtype=torch.bool)),
                   (0, torch.zeros(2, 4, dtype=torch.long)), (2, None),
                   (2, torch.zeros(2, device='meta'))]
        for index, value in invalid:
            bad = list(inputs)
            bad[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                control.update(*bad)
            torch.testing.assert_close(control.correction, previous)
            self.assertTrue(bool(control.active.all()))
        with self.assertRaises(TypeError):
            control.update(*inputs[:3])


if __name__ == '__main__':
    unittest.main()
