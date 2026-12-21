"""Leg length and parked pitch transitions do not bypass actuator limits."""
import unittest

import torch

from omniloco.core.control.execution import RainForceExecution, hip_handover_length
from omniloco.config import standing_config


class HandoverTest(unittest.TestCase):
    def test_ik_target_finishes_at_end_of_hip_takeover(self):
        t = torch.tensor([0., 3.8, 4.4, 4.998, 5., 6.])
        h = torch.full_like(t, .08)
        old = hip_handover_length(t, h, .09, 5.)
        torch.testing.assert_close(old, torch.tensor([.09, .09, .09, .09, .08, .08]))
        smooth = hip_handover_length(t, h, .09, 5., 1.2)
        torch.testing.assert_close(smooth, torch.tensor([.09, .09, .085, .08, .08, .08]), atol=1e-6, rtol=0.)
        self.assertTrue(bool((smooth.diff() <= 0).all()))
        step_before_crossing = hip_handover_length(torch.tensor([4.998]), h[:1], .09, 5., 1.2)
        self.assertLess(abs(float(step_before_crossing - h[:1])), 1e-6)

    def test_smooth_pitch_ramp_does_not_change_heading_or_its_gate(self):
        cfg = standing_config()
        execution = RainForceExecution(4, .0005, cfg["rainforce"])
        execution.warmup[:] = 6
        execution.first_commit[:] = False
        execution.contract.elapsed[:] = torch.tensor([4.9, 5.25, 6., 6.])
        commands = torch.zeros(4, 4)
        commands[:, 3] = .08
        commands[-1, 0] = .3
        sensors = torch.zeros(4, 13)
        sensors[:, 0] = .06
        zeros = torch.zeros(4, 6)
        control = dict(cfg["control"], stationary_pitch_kp_nm_rad=.6, stationary_pitch_target_rad=.04,
                       stationary_pitch_ramp_s=1., stationary_heading_kp_nm_rad=.1)
        execution.prepare(zeros, sensors, zeros, zeros, control,
                          torch.zeros(4, 4, dtype=torch.bool), commands,
                          heading_error_rad=torch.full((4,), .02))
        torch.testing.assert_close(execution.last["stationary_pitch_blend"], torch.tensor([0., .15625, 1., 1.]))
        torch.testing.assert_close(execution.last["allocated_common_nm"], torch.tensor([0., .001875, .012, 0.]))
        torch.testing.assert_close(execution.last["stationary_heading_trim_request_nm"],
                                   torch.tensor([0., -.001, -.002, 0.]))
        self.assertTrue(bool((execution.last["allocated_forward_nm"].abs() <= .1).all()))

    def test_early_angle_feedback_does_not_enable_position_return(self):
        cfg = standing_config()
        execution = RainForceExecution(4, .0005, cfg["rainforce"])
        execution.warmup[:] = 6
        execution.first_commit[:] = False
        execution.contract.elapsed[:] = torch.tensor([.6, 2., 2., 6.])
        commands = torch.zeros(4, 4)
        commands[:, 3] = .08
        commands[2, 0] = .3
        sensors = torch.zeros(4, 13)
        sensors[:, 0] = .06
        zeros = torch.zeros(4, 6)
        control = dict(cfg["control"], stationary_pitch_kp_nm_rad=.6, stationary_pitch_target_rad=.04,
                       stationary_pitch_lead_s=4.25, stationary_pitch_ramp_s=.9,
                       stationary_position_to_pitch_rad_m=.4)
        execution.prepare(zeros, sensors, zeros, zeros, control,
                          torch.zeros(4, 4, dtype=torch.bool), commands,
                          position_error_m=torch.full((4,), .1))
        torch.testing.assert_close(execution.last["stationary_pitch_blend"], torch.tensor([0., 0., 0., 1.]))
        torch.testing.assert_close(execution.last["stationary_pitch_angle_blend"], torch.tensor([0., 1., 1., 1.]))
        torch.testing.assert_close(execution.last["allocated_common_nm"], torch.tensor([0., .012, 0., .02]))


if __name__ == "__main__":
    unittest.main()
