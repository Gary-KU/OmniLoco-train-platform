import math
from pathlib import Path
import tempfile
import unittest
import ctypes
import subprocess
import torch
from omniloco.core.control.drive_locks import DriveLocks
from omniloco.deployment.sequence_c import include_safety,verify_locks
from omniloco.core.rewards.standing import pitch_recovery_cost


class TiltSafetyTests(unittest.TestCase):
    def test_prevent_parking_during_recovery(self):
        for deg in (-15,15):
            c=DriveLocks()
            for i in range(60):
                a=.12*max(0,i-19)
                v,_=c.update(0,0,0,-a,a,.01,pitch=math.radians(deg))
                self.assertFalse(c.parking)
                self.assertEqual((v,c.rest,c.ix,c.anchor),(0,0,0,c.distance))

    def test_release_existing_anchor(self):
        for tilt in [dict(roll=math.radians(-8.1)),dict(pitch=math.radians(12.1))]:
            c=DriveLocks()
            for _ in range(50):
                c.update(0,0,0,0,0,.01,pitch=math.radians(7.43))
            self.assertTrue(c.parking and c.heading)
            c.ix=.1
            v,_=c.update(0,0,0,-1,1,.01,**tilt)
            self.assertFalse(c.parking)
            self.assertEqual((v,c.rest,c.ix,c.anchor),(0,0,0,c.distance))

    def test_c99_faults_and_python_lock_parity(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            self.assertTrue(include_safety(folder)['host_tests_passed'])
            c=Path(__file__).resolve().parents[1]/'src/omniloco/deployment/drive_locks.c'
            so=folder/'locks.so'
            subprocess.run(['gcc','-std=c99','-O2','-ffp-contract=off','-Wall','-Wextra','-Werror',
                            '-shared','-fPIC',str(c),'-lm','-o',str(so)],check=True)
            self.assertLess(verify_locks(ctypes.CDLL(str(so))),1e-4)

    def test_bounded_pitch_cost(self):
        x=torch.tensor([0.,.13,-.18,.28,-.28,.6])
        torch.testing.assert_close(pitch_recovery_cost(x,.25),torch.tensor([0.,0.,0.,.025,.025,.0875]))


class ResetTests(unittest.TestCase):
    def test_recovery_is_per_world(self):
        from types import SimpleNamespace
        from omniloco.backends.continuous_curriculum import ContinuousCurriculum
        c=ContinuousCurriculum(dict(speed_limits=[.8],duration_range_s=[2.,2.],
            push_interval_s=3.,pass_fraction=.9,min_segments_per_direction=4,
            reset_pitch_deg=[-15,0,15],reset_roll_deg=[-4,0,4],reset_lengths_m=[.09]),
            2,.01,'cpu',torch.Generator())
        c.bank=torch.zeros((9,7))
        self.assertEqual(c.pitch_weights([1,0,1]).tolist(),[.5]*3+[0.]*3+[.5]*3)
        for w in ([0,0,0],[1,-1,2],[1,1],[float('nan'),1,2]):
            with self.assertRaises(ValueError):
                c.pitch_weights(w)
        c.release_steps=torch.tensor([180,50])
        c.duration.fill_(200)
        env=SimpleNamespace(episode_length_buf=torch.zeros(2,dtype=torch.long),
            command_age_steps=torch.zeros(2,dtype=torch.long),motion_start_steps=50,
            targets=torch.zeros((2,4)),pending_targets=torch.ones((2,4)))
        ok=torch.zeros(2,dtype=torch.bool)
        for tick in range(1,181):
            env.episode_length_buf.fill_(tick)
            c.advance(env,env.targets.clone(),torch.zeros(2),ok,ok)
            self.assertEqual(env.targets[:,0].tolist(),[float(tick>=180),float(tick>=50)])
        self.assertEqual(env.command_age_steps.tolist(),[0,130])
