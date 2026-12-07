"""Verify the simulation-only wheel overspeed-stop ablation in isolation."""
from dataclasses import replace
import unittest

import torch

from wheelleg.core.control.rainforce import (
    RainForceActuators, RainForceConfig, position_velocity_targets,
)


class WheelSpeedGuardTest(unittest.TestCase):
    def test_original_threshold_latches_and_partial_reset_isolated(self):
        cfg = RainForceConfig()
        self.assertEqual(cfg.wheel_guard_rad_s, 10.)
        core = RainForceActuators(3, config=cfg)
        rates = torch.tensor([[9.99, -9.99], [10., 0.], [0., -11.36]])
        self.assertEqual(core.check_guard(rates).tolist(), [False, True, True])
        self.assertEqual(core.guard_mask.tolist(), [0, 32, 32])
        self.assertEqual(core.check_guard(torch.zeros_like(rates)).tolist(), [False, True, True])
        core.reset(torch.tensor([1]), torch.zeros(3, 4))
        self.assertEqual(core.guard_mask.tolist(), [0, 0, 32])

    def test_no_speed_stop_preserves_existing_fault_bits(self):
        cfg = RainForceConfig(wheel_guard_rad_s=None)
        core = RainForceActuators(3, config=cfg)
        core.guard_mask[:] = torch.tensor([0, 128, 32])
        hit = core.check_guard(torch.tensor([[11.36, -20.], [50., 50.], [-100., 100.]]))
        self.assertEqual(hit.tolist(), [False, True, True])
        self.assertEqual(core.guard_mask.tolist(), [0, 128, 32])

    def test_only_speed_stop_changes_not_current_torque_or_reference(self):
        cfg = RainForceConfig(action_interface="position_velocity_v1", hip_iq_slew_a_s=200.)
        old = RainForceActuators(2, config=cfg)
        ablation = RainForceActuators(2, config=replace(cfg, wheel_guard_rad_s=None))
        rates = torch.tensor([[15., 15.], [-15., 12.]])
        request = torch.tensor([[10., 10.], [-10., 10.]])
        neutral = torch.tensor([False, True])
        # Both modes must preserve startup attenuation, peak torque and slew.
        for elapsed in [0., .25, 1.]:
            old.elapsed[:] = ablation.elapsed[:] = elapsed
            old_wheel = old.allocate_wheels(request, rates, neutral)
            new_wheel = ablation.allocate_wheels(request, rates, neutral)
            for name in old_wheel:
                torch.testing.assert_close(old_wheel[name], new_wheel[name])
            self.assertTrue(bool((new_wheel['allocated_forward_nm'].abs() <= .100001).all()))
            self.assertTrue(bool((new_wheel['slew_limited_forward_nm'].abs() <= .100001).all()))
        # Existing hip current and continuous-torque restrictions stay active.
        old.hip_overload_ms[1] = ablation.hip_overload_ms[1] = 1998
        hip_request = torch.full((2, 4), 10.)
        exhausted = torch.zeros((2, 4), dtype=torch.bool)
        for _ in range(10):
            previous = ablation.previous_hip_iq.clone()
            old_hip = old.limit_hips(hip_request, exhausted)
            new_hip = ablation.limit_hips(hip_request, exhausted)
            for name in old_hip:
                torch.testing.assert_close(old_hip[name], new_hip[name])
            self.assertTrue(bool((new_hip['hip_iq_target_a'].abs() <= 2.300001).all()))
            self.assertTrue(bool(((new_hip['hip_iq_target_a'] - previous).abs() <= .400001).all()))
            self.assertTrue(bool((new_hip['hip_training_nm'][1].abs() <= .320001).all()))
        _, speed_ref = position_velocity_targets(
            torch.full((2, 6), 50.), torch.zeros(2, 4), ablation.config,
        )
        torch.testing.assert_close(speed_ref, torch.full((2, 2), 10.))


if __name__ == '__main__':
    unittest.main()
