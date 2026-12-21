import unittest
import torch
from wheelleg.core.control.rainforce import RainForceConfig, RainForceActuators
from wheelleg.learning.teacher_protection import validate_wheel_profile_transfer

class WheelSlewOffTests(unittest.TestCase):
    def test_full_reversal_in_single_control_tick(self):
        core=RainForceActuators(1,config=RainForceConfig(wheel_guard_rad_s=None,wheel_slew_nm_s=None,allocation='common_first'))
        core.elapsed.fill_(1.)
        rates=torch.tensor([[55.,-60.]])
        self.assertFalse(core.check_guard(rates).any())
        for sign in [1.,-1.,1.]:
            result=core.allocate_wheels(torch.full((1,2),sign),rates,torch.tensor([False]))
            torch.testing.assert_close(result['slew_limited_forward_nm'], torch.full((1,2),sign*.1))
            self.assertTrue(torch.equal(result['attenuated_forward_nm'],result['slew_limited_forward_nm']))
    def test_explicit_simulation_transfer_only(self):
        saved=dict(wheel_guard_rad_s=30.,wheel_slew_nm_s=3.,allocation='common_first')
        validate_wheel_profile_transfer(saved,dict(saved,wheel_guard_rad_s=None,wheel_slew_nm_s=None))
        with self.assertRaises(ValueError):
            validate_wheel_profile_transfer(saved,dict(allocation='common_first'))
        profile=dict(saved,wheel_guard_rad_s=40.,wheel_slew_nm_s=None)
        validate_wheel_profile_transfer(saved,profile)
        core=RainForceActuators(1,config=RainForceConfig(**profile))
        core.elapsed.fill_(1.)
        for sign in (1.,-1.):
            out=core.allocate_wheels(torch.full((1,2),sign),torch.zeros(1,2),torch.tensor([False]))
            torch.testing.assert_close(out['slew_limited_forward_nm'],torch.full((1,2),sign*.1))
        self.assertFalse(core.check_guard(torch.tensor([[39.,0.]])).any())
        self.assertTrue(core.check_guard(torch.tensor([[41.,0.]])).any())
    def test_guarded_profile_unchanged(self):
        core=RainForceActuators(1,config=RainForceConfig(wheel_guard_rad_s=30.,wheel_slew_nm_s=3.))
        core.elapsed.fill_(1.)
        result=core.allocate_wheels(torch.ones(1,2),torch.zeros(1,2),torch.tensor([False]))
        torch.testing.assert_close(result['slew_limited_forward_nm'],torch.full((1,2),.006))
        self.assertTrue(core.check_guard(torch.tensor([[31.,0.]])).any())
