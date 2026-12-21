import contextlib
from copy import deepcopy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import test_spatial_sequence as fixtures
from omniloco.learning.ppo_trainer import PPOTrainer
from omniloco.learning.teacher_protection import TeacherProtection, attach_teacher


class TeacherTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(141)
        env = fixtures.SequenceEnvironment()
        env.targets = torch.zeros(4, 4)
        env.targets[1, 0] = .25
        env.scenario_coverage = SimpleNamespace(
            randomize_forward=False, grid=torch.tensor([[0.,0.],[.25,0.],[-.25,0.],[1.,0.]]),
            scene=torch.arange(4), phase=torch.tensor([0,0,1,1]))
        env.asset_fingerprint = 'test'
        with contextlib.redirect_stdout(io.StringIO()):
            self.t = PPOTrainer(env, None, fixtures.SpatialPPOTest().trainer_config())
        self.guard = TeacherProtection(deepcopy(self.t.policy), .05, 2, 4)

    def test_gates_use_scene_not_slewed_command(self):
        c = self.t.env.scenario_coverage
        self.assertEqual(self.guard.classify(c, self.t.env.targets).tolist(), [1,2,3,0])
        c.grid[0,1] = .2
        c.phase[3] = 0
        self.assertEqual(self.guard.classify(c, self.t.env.targets).tolist(), [0,2,3,0])

    def test_no_gradient_to_teacher_critic_or_estimator(self):
        g, policy = self.guard, self.t.policy
        g.labels.fill_(1)
        g.prepare(torch.randn(2,4,125))
        with torch.no_grad():
            policy.actor[-1].bias.add_(.1)
        g.loss(policy).backward()
        self.assertGreater(policy.actor[-1].bias.grad.min().item(), 0)
        for module in (policy.critic, policy.encoder, g.teacher):
            self.assertTrue(all(p.grad is None for p in module.parameters()))
        self.assertIsNone(policy.std.grad)

    def test_no_rehearsal_when_bank_empty(self):
        self.guard.prepare(torch.randn(2,4,125))
        self.assertEqual(float(self.guard.loss(self.t.policy)),0.)

    def test_ppo_update_and_immutable_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'teacher.pt'
            self.t.checkpoint_metadata = lambda: {'policy_action_contract':'test'}
            self.t.save(p)
            with self.assertRaises(ValueError):
                attach_teacher(self.t,p,.05,'test','bad')
            with self.assertRaises(ValueError):
                attach_teacher(self.t,p,.05,'wrong')
            attach_teacher(self.t,p,.05,'test')
            g = self.t.algorithm.teacher_protection
            before = deepcopy(g.teacher.state_dict())
            with contextlib.redirect_stdout(io.StringIO()):
                self.t.learn(2)
            self.assertEqual(g.summary()['braking_samples'],2)
            self.assertEqual(g.summary()['driving_bank'],4)
            self.assertGreater(g.summary()['normalized_mse'],0.)
            for name, param in g.teacher.state_dict().items():
                self.assertTrue(torch.equal(before[name],param))
            self.assertTrue(all(not p.requires_grad for p in g.teacher.parameters()))
