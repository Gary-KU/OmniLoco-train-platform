"""Wheel speed cutoff, coherent observations, and reset isolation."""
import math
import unittest
import torch
from omniloco.core.control.execution import RainForceExecution


class WheelFeedbackFilterTest(unittest.TestCase):
    def make(self, tau=1/(2*math.pi*25)):
        env=RainForceExecution(2,.0005,dict(wheel_speed_filter_s=tau))
        self.q=torch.zeros(2,6)
        self.v=torch.zeros(2,6)
        self.s=torch.zeros(2,13)
        env.reset(torch.arange(2),self.q,self.v,self.s)
        return env

    def sample(self, env):
        for _ in range(2):
            env.capture_feedback(self.q,self.v,self.s)

    def test_initial_measurement_is_not_ramped_from_fictitious_zero(self):
        env=self.make()
        self.v[:,4:]=torch.tensor([-2.,3.])
        self.sample(env)
        torch.testing.assert_close(env.feedback_v,self.v)
        torch.testing.assert_close(env.feedback_sensors[:,11:13],torch.tensor([[2.,3.],[2.,3.]]))

    def test_25hz_step_uses_feedback_clock_and_keeps_actor_in_sync(self):
        tau=1/(2*math.pi*25)
        env=self.make(tau)
        self.sample(env)
        self.v[:,4:]=torch.tensor([-10.,10.])
        for _ in range(10):self.sample(env)
        gain=1-math.exp(-.010/tau)
        torch.testing.assert_close(env.feedback_v[:,4:],self.v[:,4:]*gain)
        torch.testing.assert_close(env.feedback_sensors[:,11:13],torch.full((2,2),10*gain))
        torch.testing.assert_close(env.feedback_v[:,:4],self.v[:,:4])

    def test_reset_one_row_reseeds_only_that_row(self):
        env=self.make()
        self.sample(env)
        self.v[:,4:]=4.
        self.sample(env)
        previous=env.feedback_v[1,4:].clone()
        env.reset(torch.tensor([0]),self.q,self.v,self.s)
        torch.testing.assert_close(env.feedback_v[1,4:],previous)
        self.sample(env)
        torch.testing.assert_close(env.feedback_v[0,4:],torch.full((2,),4.))
        self.assertTrue(bool((env.feedback_v[1,4:]<4.).all()))

    def test_zero_setting_preserves_all_raw_feedback_channels_exactly(self):
        env=self.make(0.)
        self.v.copy_(torch.arange(12.).reshape(2,6))
        self.s.copy_(torch.arange(26.).reshape(2,13))
        self.sample(env)
        torch.testing.assert_close(env.feedback_v,self.v,atol=0,rtol=0)
        torch.testing.assert_close(env.feedback_sensors,self.s,atol=0,rtol=0)

    def test_different_feedback_phases_update_only_due_rows(self):
        env=self.make()
        env.feedback_tick[:]=torch.tensor([0,1])
        env.feedback_v[:,4:]=1.
        env.feedback_sensors[:,11:13]=torch.tensor([-1.,1.])
        env.wheel_feedback_initialized[:]=True
        self.v[:,4:]=3.
        env.capture_feedback(self.q,self.v,self.s)
        torch.testing.assert_close(env.feedback_v[0,4:],torch.ones(2),rtol=0,atol=0)
        torch.testing.assert_close(env.feedback_sensors[0,11:13],torch.tensor([-1.,1.]),rtol=0,atol=0)
        self.assertTrue(bool((env.feedback_v[1,4:]>1.).all()))
        self.assertTrue(bool((env.feedback_v[1,4:]<3.).all()))
        torch.testing.assert_close(env.feedback_sample_tick,torch.tensor([0,2]))


if __name__=='__main__':unittest.main()
