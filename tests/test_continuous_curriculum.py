import unittest
from types import SimpleNamespace

import torch

from wheelleg.backends.mujoco.continuous_curriculum import ContinuousCurriculum, reset_poses
from wheelleg.backends.mujoco.warp_environment import MujocoWarpWheelLeg
from wheelleg.config import load_experiment_config
from wheelleg.core.control.rainforce import RainForceConfig, RainForceActuators
from wheelleg.core.model.robot_spec import default_robot_spec


class ContinuousTests(unittest.TestCase):
    def setUp(self):
        self.e = load_experiment_config('continuous_locomotion_100hz')['env']
        self.cfg = self.e['continuous_curriculum']
        self.env = object.__new__(MujocoWarpWheelLeg)
        self.env.device = 'cpu'
        self.env.command_rng = torch.Generator().manual_seed(42)
        self.env.config = self.e
        self.env.commands = torch.zeros(512, 4)
        self.env.initial_length = .09
        self.env.command_resample_steps = 300
        self.c = self.env.curriculum = ContinuousCurriculum(self.cfg, 512, .01, 'cpu', self.env.command_rng)

    def test_continuous_bounds_and_zeros(self):
        x = self.env._sample_targets(torch.arange(512))
        self.assertTrue(200 <= self.c.duration.min() <= self.c.duration.max() <= 400)
        self.assertTrue(.15 < (x[:,0]==0).float().mean() < .25)
        self.assertTrue((x[x[:,0]==0,2]==0).all())
        self.assertTrue(x[:,0].abs().max() <= .3)
        self.assertGreater(x[:,0].unique().numel(), 350)
        self.assertTrue((x[:,3]>=.085).all() and (x[:,3]<=.095).all())

    def test_survival_and_both_directions_required(self):
        c = self.c
        x = self.env.commands
        x[:,0] = .25
        x[:256,0] = -.25
        c.duration.fill_(200)
        fail = torch.zeros(512,dtype=torch.bool)
        for mode, expected in [('fall',.3),('bad_reverse',.3),('good',.6),('old',.6)]:
            c.mse.zero_()
            for i in range(200):
                speed = x[:,0].clone()
                if mode=='bad_reverse':
                    speed[:256] *= -1
                c.record(torch.full_like(c.duration,i), x, x, speed,
                         ~fail if mode=='fall' and i==199 else fail, fail)
            self.assertEqual(c.compute(128)['Curriculum/limit_m_s'], expected)
        c.stage.fill_(1)
        c.counts[:] = torch.tensor([64,64,52,52])
        self.assertEqual(c.compute(128)['Curriculum/limit_m_s'], 1.)

    def test_upright_resets_keep_linkage_closed(self):
        robot = default_robot_spec()
        poses = list(reset_poses(robot, robot.load_loop_metadata(), self.cfg))
        self.assertEqual(len(poses),15)
        for pose in poses:
            self.assertLessEqual(max(pose['closure_error_m_by_constraint'].values()),.0001)
            self.assertGreaterEqual(min(pose['minimum_collision_height_m_by_body'].values()),0.)

    def test_push_not_at_reset_and_bounded(self):
        self.env.physics = SimpleNamespace(qvel=torch.zeros(512,16))
        self.env.episode_length_buf = torch.arange(512)
        self.c.push(self.env)
        self.assertEqual(self.env.physics.qvel.nonzero()[:,0].unique().tolist(),[400])
        self.assertAlmostEqual(self.env.physics.qvel.norm().item(), .08, places=6)

    def test_immediate_hips(self):
        core = RainForceActuators(2,config=RainForceConfig(**self.e['rainforce']))
        targets = torch.ones(2,4)
        torch.testing.assert_close(core.hip_startup(targets, targets)[0], targets)

    def test_friction_and_release_contract(self):
        from wheelleg.core.control.rainforce import action_contract
        from wheelleg.learning.policy import make_policy
        cfg = load_experiment_config('continuous_locomotion_100hz')
        e = cfg['env']
        self.assertEqual(e['friction_randomization']['wheel_frictionloss_nm'], [0., .006])
        self.assertEqual(e['friction_randomization']['wheel_ground_friction'], [.6, 1.4])
        self.assertFalse(e['control']['encoder_hold'])
        self.assertIsNone(e['parking_pitch_trim'])
        self.assertFalse(e['release_signal_observation'])
        self.assertFalse(e.get('release_parking_speed_weight'))
        self.assertEqual(e['zero_command_speed_weight'], .4)
        contract = action_contract(e['rainforce'], environment_config=e)
        self.assertEqual(contract['observation_shape'], [1,125])
        policy = make_policy(125, 6, 'cpu', cfg['train']['policy'], num_critic_obs=58)
        self.assertEqual(policy.actor[0].in_features, 28)
        self.assertEqual(policy.act_inference(torch.zeros(2,125)).shape, (2,6))

    def test_wait_excluded_and_resample_at_350_active_steps(self):
        env = self.env
        env.motion_start_steps = 50
        env.episode_length_buf = torch.zeros(512, dtype=torch.long)
        env.command_age_steps = env.episode_length_buf.clone()
        env.targets = env.commands.clone()
        self.c.low = self.c.high = 350
        self.c.cfg['min_speed_m_s'] = .25
        env.pending_targets = env._sample_targets(torch.arange(512))
        vx = env.pending_targets[:,0].abs()
        self.assertTrue(((vx==0) | ((vx>=.25) & (vx<=.5))).all())
        fail = torch.zeros(512, dtype=torch.bool)
        for step in range(1,401):
            env.episode_length_buf.fill_(step)
            self.c.advance(env, env.commands, env.commands[:,0], fail, fail)
            if step < 50:
                self.assertFalse(env.targets.any())
            if step==50:
                self.assertFalse(self.c.totals.any())
            if 50 <= step < 400:
                torch.testing.assert_close(env.targets, env.pending_targets)
            env.commands.copy_(env.targets)
        self.assertEqual(self.c.totals[3],512)
        self.assertGreater(self.c.totals[4],0)
        self.assertTrue((env.command_age_steps==0).all())

    def test_short_motion_segments_and_releases(self):
        env,c=self.env,self.c
        c.limits=[.25,.4,.6,.8]
        c.low=c.high=200
        env.config['commands'].update(zero_command_fraction=.1,yaw_speed_range=[-.6,.6])
        env.motion_start_steps=50
        env.command_age_steps=torch.zeros(512,dtype=torch.long)
        env.episode_length_buf=torch.full_like(env.command_age_steps,50)
        env.pending_targets=env._sample_targets(torch.arange(512))
        env.targets=env.commands.clone()
        fail=torch.zeros(512,dtype=torch.bool)
        for i in range(201):
            env.episode_length_buf.fill_(50+i)
            c.advance(env,env.commands,env.commands[:,0],fail,fail)
            env.commands.copy_(env.targets)
            if i==0:
                self.assertLessEqual(env.targets[:,0].abs().max(),.25)
                self.assertGreater(env.targets[:,2].abs().max(),.55)
                self.assertTrue(.06 < (env.targets[:,0]==0).float().mean() < .14)
            if i==199:
                self.assertEqual(c.totals[3],0)
        r=c.compute(128)
        self.assertEqual(r['Curriculum/motion_completed']+r['Curriculum/zero_completed'],512)
        self.assertGreater(r['Curriculum/releases'],0)
        self.assertEqual(r['Curriculum/limit_m_s'],.4)
        for bound in [.6,.8]:
            c.counts[:]=torch.tensor([64,64,52,52])
            self.assertEqual(c.compute(128)['Curriculum/limit_m_s'],bound)

    def test_curriculum_resume_preserves_dynamics(self):
        from copy import deepcopy
        from wheelleg.workflows.train import compatible_continuous_change
        new=deepcopy(self.e)
        new['commands'].update(command_resample_seconds=2.,zero_command_fraction=.1,yaw_speed_range=[-.6,.6])
        new['continuous_curriculum'].update(speed_limits=[.25,.4,.6,.8],duration_range_s=[2.,2.])
        self.assertTrue(compatible_continuous_change(self.e,new))
        new['rainforce']['wheel_guard_rad_s']=None
        self.assertFalse(compatible_continuous_change(self.e,new))
