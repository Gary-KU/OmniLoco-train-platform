"""Unit tests for the optional bounded sensor-only startup request."""

import unittest

import torch

from omniloco.core.control.startup_balance import (
    candidate_startup_balance_config,
    startup_wheel_request,
    validate_startup_balance_config,
)


class StartupBalanceTest(unittest.TestCase):
    def setUp(self):
        self.profile = candidate_startup_balance_config()
        self.elapsed = torch.tensor([0., 1., 1.25, 1.5])
        self.sensors = torch.zeros(4, 13)
        self.sensors[:, 0] = .03834
        self.sensors[:, 1] = -.08309
        self.sensors[:, 3:5] = torch.tensor([.00676, .10500])
        self.sensors[:, 5:7] = torch.tensor([.07082, .07481])
        self.wheels = torch.full((4, 2), .035)
        self.commands = torch.zeros(4, 4)

    def compute(self):
        return startup_wheel_request(self.profile, self.elapsed, self.sensors,
                                     self.wheels, self.commands, self.commands)

    def test_capture_geometry_and_smooth_handover(self):
        validate_startup_balance_config(self.profile)
        result = self.compute()
        self.assertLess(result[0, 0].item(), 0.)
        torch.testing.assert_close(result[0, 0], result[0, 1])
        torch.testing.assert_close(result[0], result[1])
        torch.testing.assert_close(result[2], (result[0] + result[3]) / 2.)
        self.assertTrue(torch.equal(result[3], self.wheels[3]))

    def test_caps_nonfinite_and_nonstationary(self):
        self.sensors[0, 0] = 100.
        self.sensors[1, 0] = float('nan')
        self.commands[2, 0] = .01
        result = self.compute()
        self.assertTrue(torch.equal(result[0], torch.full((2,), .1)))
        self.assertTrue(torch.equal(result[1], torch.zeros(2)))
        self.assertTrue(torch.equal(result[2], self.wheels[2]))
        self.assertTrue(torch.equal(result[3], self.wheels[3]))


if __name__ == '__main__':
    unittest.main()
