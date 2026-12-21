import math
import unittest
from pathlib import Path
import importlib.util
from wheelleg.core.control.drive_locks import DriveLocks

spec = importlib.util.spec_from_file_location('drive_preview', Path(__file__).resolve().parents[1]/'scripts/drive_preview.py')
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)


class DriveLockTest(unittest.TestCase):
    def setUp(self):
        self.ctl = DriveLocks(.0325)
        for _ in range(15):
            self.ctl.update(0,0,0,0,0,.01)
        self.assertTrue(self.ctl.heading and self.ctl.parking)

    def test_rolling_bias_can_relock_without_arming_in_a_turn(self):
        for vx in (-.8, .8):
            for rate in (-.35, .35):
                c = DriveLocks()
                for _ in range(60):
                    self.assertEqual(c.update(vx, 1., rate, 0., 0., .01)[1], 1.)
                for _ in range(29):
                    c.update(vx, 0., rate, 0., 0., .01)
                    self.assertFalse(c.heading)
                _, trim = c.update(vx, 0., rate, 0., 0., .01)
                self.assertTrue(c.heading)
                self.assertAlmostEqual(c.ref, c.yaw)
                self.assertLess(trim * rate, 0.)
                c.update(vx, -1., rate, 0., 0., .01)
                self.assertFalse(c.heading)
                self.assertEqual(c.moving_wait, 0.)

    def test_moving_relock_excludes_static_disturbed_and_fast_turn(self):
        for vx, rate, pitch in [(0., .35, 0.), (.8, .35, .25), (.8, .75, 0.)]:
            c = DriveLocks()
            for _ in range(100):
                c.update(vx, 0., rate, 0., 0., .01, pitch=pitch)
            self.assertFalse(c.heading)

    def test_disturbance_bleeds_yaw_but_freezes_position(self):
        c = self.ctl
        c.update(0,0,.1,-.1,.1,.01)
        self.assertGreater(c.iy,0)
        self.assertGreater(c.ix,0)
        for kwargs in (dict(pitch=math.radians(7.1)), dict(pitch_rate=-.81)):
            ref,iy,ix=c.ref,c.iy,c.ix
            v,w=c.update(0,0,.4,-3,3,.01,**kwargs)
            self.assertLessEqual(abs(v),.08)
            self.assertLessEqual(abs(w),.55)
            self.assertAlmostEqual(c.iy,iy*math.exp(-.01/.3))
            self.assertEqual(c.ix,ix)
            self.assertEqual(c.ref,ref)

    def test_yield_requires_heading_error_and_impact(self):
        for degrees,roll,gyro,expected in [(13,0,0,False),(11,4,0,False),
                (13,3.6,0,True),(13,0,-.46,True),(13,0,.44,False),(9,9,.6,False)]:
            c=self.ctl
            c.ref=math.radians(174)
            c.yaw=math.radians(degrees-186)
            ref=c.ref
            c.update(.45,0,gyro,0,0,.01,roll=math.radians(roll))
            self.assertEqual(c.yielding,expected)
            if expected:
                self.assertGreater(c.ref,ref)
            else:
                self.assertEqual(c.ref,ref)

    def test_yaw_limits_and_new_turn_during_yield(self):
        c=self.ctl
        c.iy=.45
        c.yaw=.30
        self.assertEqual(c.update(.45,0,0,0,0,.01)[1],-.55)
        self.assertEqual(c.iy,.45)
        self.assertFalse(c.yielding)
        c.update(.45,0,0,0,0,.01,roll=.15)
        self.assertTrue(c.yielding)
        self.assertEqual(c.update(.45,-1.2,0,0,0,.01),(.45,-1.2))
        self.assertFalse(c.yielding)
        self.assertEqual(c.iy,0.)

    def test_linear_stop_is_independent_of_yaw_only_when_requested(self):
        import torch
        from wheelleg.core.control.commands import slew_commands
        current=torch.tensor([[.8,0.,0.,.09],[-.8,0.,0.,.09]])
        target=torch.tensor([[0.,0.,.2,.09],[0.,0.,-.2,.09]])
        for separate,expected in [(False,.791),(True,.789)]:
            y=slew_commands(current,target,.01,.9,3.5,linear_stop_deceleration=1.1,
                            reverse_stop_deceleration=1.1,linear_stop_with_yaw=separate)
            torch.testing.assert_close(y[:,0],torch.tensor([expected,-expected]))
            torch.testing.assert_close(y[:,2],torch.tensor([.035,-.035]))

    def test_turn_discards_reference_until_settled(self):
        c=self.ctl
        for _ in range(200):
            self.assertEqual(c.update(0,1.5,1.5,0,0,.01),(0,1.5))
            self.assertEqual((c.ref,c.iy,c.ix),(c.yaw,0,0))
        self.assertFalse(c.heading or c.parking)
        for _ in range(14):
            c.update(0,0,0,0,0,.01)
            self.assertFalse(c.heading)
        for _ in range(50):
            _,yaw=c.update(0,0,0,0,0,.01)
        self.assertTrue(c.heading)
        self.assertAlmostEqual(c.ref,3)
        self.assertLess(abs(yaw),1e-6)

    def test_signs_lpf_and_override(self):
        c=self.ctl
        v,w=c.update(0,0,1,-.5,.5,.01)
        self.assertLess(v,0)
        self.assertLess(w,0)
        self.assertLess(c.rate,.3)
        self.assertEqual(c.update(.45,0,.1,-.6,.6,.01,False,False),(.45,0))
        self.assertFalse(c.heading or c.parking)
        self.assertEqual(c.update(.45,0,math.nan,0,0,.01),(0,0))

    def test_key_release_filter(self):
        k=ui.HeldKeys()
        k.event('W',True,0)
        k.event('W',False,.1)
        self.assertIn('W',k.read(.17,True))
        k.event('W',True,.175)
        self.assertIn('W',k.read(.4,True))
        k.event('W',False,.5)
        self.assertNotIn('W',k.read(.581,True))
        k.event('W',True,.7)
        k.event('SPACE',True,.8)
        self.assertEqual(k.read(.81,True),{'SPACE'})
        self.assertFalse(k.read(.82,False))
        self.assertFalse(k.read(.83,True))

    def test_interpolation_never_rewinds(self):
        player=ui.Playback()
        rendered=[]
        for i in range(100):
            t=i*.01
            if i%7:
                player.add(t,t)
            if player.frames:
                a,b,x=player.sample(t+.002)
                rendered.append(a+(b-a)*x)
                self.assertLessEqual(rendered[-1],t+1e-9)
        self.assertEqual(rendered,sorted(rendered))
        player.add(1.,-2.,True)
        self.assertEqual(player.sample(1.)[0],-2.)


class FeedforwardTests(unittest.TestCase):
    def test_yaw_feedforward_is_opt_in(self):
        from wheelleg.core.control.rainforce import RainForceConfig, action_contract
        cfg = dict(action_interface='position_velocity_v1')
        field = 'yaw_wheel_feedforward_rad_s_per_rad_s'
        self.assertNotIn(field, action_contract(cfg))
        enriched = action_contract(dict(cfg, **{field:3.42}))
        self.assertEqual(enriched[field],3.42)
        self.assertEqual(enriched['yaw_forward_wheel_signs'],[-1,1])
        self.assertEqual(enriched['yaw_source'],'slewed_commands_2')
        for value in (-1.,True,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                RainForceConfig(**cfg,**{field:value})
        with self.assertRaises(ValueError):
            RainForceConfig(**{field:3.42})

    def test_sequence_with_encoder_cannot_use_firmware_slew_bypass(self):
        from unittest.mock import patch
        from wheelleg.deployment import export_actor_c
        state = dict(training_config=dict(policy=dict(policy_class='spatial_sequence_v1')),
                     legged_gym_env_config=dict(rainforce=dict(wheel_slew_nm_s=None)))
        with patch('sys.argv',['export-c','--checkpoint','ignored.pt','--output','unused']), \
             patch.object(export_actor_c.torch,'load',return_value=state):
            with self.assertRaisesRegex(ValueError,'Disabled wheel slew'):
                export_actor_c.main()


class DynamicHoldTest(unittest.TestCase):
    def test_offset_is_not_pitch_rebound(self):
        c = DriveLocks()
        bias = math.radians(7.5)
        for _ in range(20):
            c.update(0,0,0,0,0,.01,pitch=bias)
        self.assertTrue(c.parking and c.heading)
        self.assertFalse(c.disturbed)
        self.assertEqual(c.pitch_lpf,bias)
        c.iy=.1
        c.update(0,0,0,0,0,.01,pitch=bias+math.radians(5))
        self.assertTrue(c.disturbed)
        self.assertAlmostEqual(c.iy,.1*math.exp(-.01/.3))
        c.reset()
        c.update(0,0,0,0,0,.01,pitch=-bias)
        self.assertFalse(c.disturbed)
        self.assertEqual(c.pitch_lpf,-bias)

    def test_config_header_is_generated(self):
        from wheelleg.deployment.sequence_c import lock_header
        self.assertEqual(lock_header(),(Path(__file__).resolve().parents[1] /
            'src/wheelleg/deployment/drive_lock_config.h').read_text())

    def test_filtered_ramp_has_no_feedback_delay_and_flushes(self):
        import torch
        from wheelleg.core.control.commands import PreviewSlew
        x=torch.zeros((2,4))
        target=torch.tensor([[.8,0.,1.,.09],[-.8,0.,-1.,.09]])
        ctl=PreviewSlew(.12)
        args=(.01,.60,3.5,.01)
        for _ in range(100):
            x=ctl(x,target,*args)
        self.assertAlmostEqual(x[0,0].item(),.531,delta=.004)
        self.assertEqual(x[0,2].item(),1.)
        self.assertAlmostEqual(x[1,0].item(),-x[0,0].item())
        ctl.stop_mask=torch.tensor([True,False])
        x=ctl(x,target,*args)
        self.assertEqual(x[0,0].item(),0.)
        self.assertLess(x[1,0].item(),-.5)
        ctl.stop=True
        x=ctl(x,target,*args)
        self.assertFalse(x[:,0].any())
        ctl.stop=False
        x=ctl(x,torch.zeros_like(x),*args)
        self.assertFalse(x[:,0].any())
        ctl=PreviewSlew(0.)
        self.assertAlmostEqual(ctl(x,target,*args)[0,0].item(),.006)


class PreviewTiltResetTest(unittest.TestCase):
    def test_tilt_threshold(self):
        limit = math.pi / 2
        for sign in (-1, 1):
            for angle in (0, 22, 67, 89.99, 90, 91):
                a = sign * math.radians(angle)
                for pitch, roll in ((a, 0), (0, a)):
                    self.assertEqual(ui.reached_tilt(pitch, roll, limit, limit), angle >= 90)
                matrix = (math.cos(a), 0, math.sin(a), 0, 1, 0, -math.sin(a), 0, math.cos(a))
                self.assertEqual(ui.reached_tilt(*ui.passive_angles(matrix), limit, limit), angle >= 90)
