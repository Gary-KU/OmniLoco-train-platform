import unittest
import torch
from wheelleg.config import standing_config
from wheelleg.core.control.execution import RainForceExecution
from wheelleg.learning.teacher_protection import policy_only_control


class PolicyOnlyTest(unittest.TestCase):
    def test_wheel_requests_follow_actor_even_at_zero_command(self):
        cfg = standing_config()
        control = policy_only_control(cfg['control'])
        self.assertFalse(control['encoder_hold'])
        for graph in (True, False):
            profile = dict(cfg['rainforce'], wheel_slew_nm_s=None, wheel_guard_rad_s=40.,
                           allocation='common_first', action_interface='position_velocity_v1')
            ex = RainForceExecution(1, .0001, profile)
            if graph:
                ex.enable_graph_safe()
            ex.warmup.fill_(8)
            ex.first_commit.zero_()
            ex.contract.elapsed.fill_(6.)
            actions = torch.tensor([[0., 0., 0., 0., .4, -.4]])
            ex.prepare(actions, torch.tensor([[.24, 1.]]), torch.zeros_like(actions),
                       torch.zeros_like(actions), control, torch.zeros(1,4,dtype=torch.bool),
                       torch.tensor([[0., 0., 0., .09]]))
            torch.testing.assert_close(ex.last['pitch_correction_nm'], torch.zeros(1))
            torch.testing.assert_close(ex.last['slew_limited_forward_nm'], ex.last['actor_forward_nm'])
            self.assertGreater(ex.last['actor_forward_nm'][0,0].item(), .012)

    def test_conflicting_outer_loop_rejected(self):
        with self.assertRaises(ValueError):
            policy_only_control({'moving_pitch_priority': True})

    def test_wheel_only_reversal_has_both_penalties(self):
        from wheelleg.core.rewards.action_regularization import ActionRegularization
        cost = ActionRegularization(1, 'cpu', .04, .02, smooth_wheels=True)
        a = torch.tensor([[0., 0., 0., 0., 1., -1.]])
        cost.reward(a)
        torch.testing.assert_close(cost.reward(-a), torch.tensor([-(.04*8 + .02*18)]))
        cost.reset(torch.tensor([0]))
        torch.testing.assert_close(cost.reward(a), torch.tensor([-.12]))

    def test_no_startup_torque_ramp_or_speed_attenuation(self):
        from wheelleg.core.control.rainforce import RainForceActuators, RainForceConfig
        core = RainForceActuators(1, config=RainForceConfig(
            wheel_slew_nm_s=None, wheel_guard_rad_s=40., allocation='common_first'))
        for sign in (1., -1.):
            req = torch.full((1,2), sign)
            result = core.allocate_wheels(req, req*20, torch.tensor([False]), startup_ramp=False)
            torch.testing.assert_close(result['slew_limited_forward_nm'], req*.1)
