"""CPU toy-environment checks for guard logging and checkpoint resume wiring."""
import ast
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from wheelleg.learning.ppo_trainer import PPOTrainer


ROOT = Path(__file__).resolve().parents[1]


class TinyEnvironment:
    device = 'cpu'
    num_obs = 4
    num_actions = 2
    num_envs = 2
    dt = .01

    def __init__(self):
        self.observations = torch.zeros(self.num_envs, self.num_obs)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    def reset(self):
        self.episode_length_buf.zero_()
        return self.get_observations()

    def get_observations(self):
        return self.observations, None

    def step(self, actions):
        self.episode_length_buf.add_(1)
        return (self.observations, None, torch.ones(self.num_envs) * .01,
                torch.zeros(self.num_envs, dtype=torch.bool), {})


class PPOGuardLoggingTest(unittest.TestCase):
    def trainer(self, directory, limit=None, critic_rate=3e-4):
        config = dict(
            policy=dict(actor_hidden_dims=[8], critic_hidden_dims=[8], activation='elu',
                        init_noise_std=[.04, .06]),
            algorithm=dict(num_learning_epochs=1, num_mini_batches=2,
                           learning_rate=3e-5, max_learning_rate=3e-5,
                           critic_learning_rate=critic_rate, use_clipped_value_loss=False),
            num_steps_per_env=2, save_interval=1)
        if limit is not None:
            config['algorithm']['max_actor_kl'] = limit
        with contextlib.redirect_stdout(io.StringIO()):
            return PPOTrainer(TinyEnvironment(), directory, config)

    def reject_first_step(self, trainer, invalid=False):
        original = trainer.algorithm.optimizer.step
        called = [False]

        def step(*args, **kwargs):
            result = original(*args, **kwargs)
            if not called[0]:
                called[0] = True
                with torch.no_grad():
                    if invalid:
                        trainer.policy.std.zero_()
                    else:
                        trainer.policy.actor[-1].bias.add_(500.)
            return result

        trainer.algorithm.optimizer.step = step

    def learn_once(self, trainer):
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.learn(1)
        return json.loads((trainer.log_dir / 'progress.json').read_text())

    def assert_tree_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_tree_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for x, y in zip(left, right):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(left, right)

    def test_default_has_no_guard_metrics_or_tensorboard_tags(self):
        torch.manual_seed(401)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = self.trainer(tmp)
            progress = self.learn_once(trainer)
            self.assertIsNone(trainer.algorithm.last_update_guard_stats)
            self.assertFalse(any(k.startswith('ActorGuard/') for k in progress))
            summary = json.loads((Path(tmp) / 'training_summary.json').read_text())
            self.assertEqual(summary['iterations'][0], progress)
            events = EventAccumulator(tmp).Reload()
            self.assertFalse(any(k.startswith('ActorGuard/') for k in events.Tags()['scalars']))

    def test_rejection_counts_and_reason_reach_json_and_tensorboard(self):
        torch.manual_seed(402)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = self.trainer(tmp, limit=1.)
            self.reject_first_step(trainer)
            progress = self.learn_once(trainer)
            self.assertEqual(progress['ActorGuard/actor_steps_rejected'], 1)
            self.assertEqual(progress['ActorGuard/actor_steps_skipped'], 1)
            self.assertEqual(progress['ActorGuard/critic_steps'], 2)
            self.assertEqual(progress['ActorGuard/rejected_max_actor_kl'], 1)
            self.assertEqual(progress['ActorGuard/rejected_invalid_distribution'], 0)
            self.assertLessEqual(progress['ActorGuard/final_full_kl'], 1.)
            events = EventAccumulator(tmp).Reload()
            for key, value in progress.items():
                if key.startswith('ActorGuard/'):
                    self.assertIsInstance(value, (int, float))
                    actual = events.Scalars(key)[0].value
                    self.assertTrue(math.isclose(actual, value, rel_tol=1e-6, abs_tol=1e-10))
            summary = json.loads((Path(tmp) / 'training_summary.json').read_text())
            self.assertEqual(summary['iterations'][0], progress)

    def test_invalid_distribution_reason_is_numeric_and_absent_max_is_not_logged(self):
        torch.manual_seed(403)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = self.trainer(tmp, limit=1.)
            self.reject_first_step(trainer, invalid=True)
            progress = self.learn_once(trainer)
            self.assertEqual(progress['ActorGuard/nonfinite_candidates'], 1)
            self.assertEqual(progress['ActorGuard/rejected_invalid_distribution'], 1)
            self.assertEqual(progress['ActorGuard/rejected_max_actor_kl'], 0)
            self.assertNotIn('ActorGuard/max_attempted_full_kl', progress)
            json.dumps(progress, allow_nan=False)
            tags = EventAccumulator(tmp).Reload().Tags()['scalars']
            self.assertIn('ActorGuard/rejected_invalid_distribution', tags)
            self.assertNotIn('ActorGuard/max_attempted_full_kl', tags)

    def test_resume_restores_model_adam_group_rates_without_new_checkpoint_state(self):
        for critic_rate in (None, 3e-4):
            with self.subTest(critic_rate=critic_rate), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(404)
                original = self.trainer(Path(tmp) / 'original', limit=1., critic_rate=critic_rate)
                self.reject_first_step(original)
                self.learn_once(original)
                checkpoint = original.log_dir / 'model_1.pt'
                state = torch.load(checkpoint, map_location='cpu')
                self.assertEqual(set(state), {'model_state_dict', 'optimizer_state_dict', 'iter',
                                             'total_steps', 'training_config', 'environment_config',
                                             'infos', 'asset_fingerprint'})
                restored = self.trainer(Path(tmp) / 'restored', limit=1., critic_rate=critic_rate)
                with contextlib.redirect_stdout(io.StringIO()):
                    restored.load(checkpoint)
                self.assert_tree_equal(restored.policy.state_dict(), original.policy.state_dict())
                self.assert_tree_equal(restored.algorithm.optimizer.state_dict(), original.algorithm.optimizer.state_dict())
                self.assertEqual(restored.algorithm.learning_rate, original.algorithm.learning_rate)
                self.assertEqual(restored.iteration, 1)
                self.assertEqual(restored.total_steps, 4)
                self.assertIsNone(restored.algorithm.last_update_guard_stats)
                self.learn_once(restored)
                self.assertGreater(restored.algorithm.last_update_guard_stats['actor_steps_attempted'], 0)

    def test_workflow_full_resume_keeps_guard_separated_critic_rate(self):
        tree = ast.parse((ROOT / 'src/wheelleg/workflows/train.py').read_text())
        branch = next(node.body[0] for node in ast.walk(tree)
                      if isinstance(node, ast.If) and node.body
                      and isinstance(node.test, ast.Compare)
                      and isinstance(node.test.left, ast.Name) and node.test.left.id == 'source'
                      and isinstance(node.body[0], ast.If)
                      and isinstance(node.body[0].test, ast.Name) and node.body[0].test.id == 'full_resume')
        code = compile(ast.Module(body=deepcopy(branch.body), type_ignores=[]), '<actual full_resume branch>', 'exec')
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(405)
            original = self.trainer(Path(tmp) / 'original', limit=1., critic_rate=None)
            self.reject_first_step(original)
            self.learn_once(original)
            # Populate a separate Adam state, as the sequence encoder does.
            parameter = torch.nn.Parameter(torch.tensor([.5]))
            original.algorithm.extra_optimizer = torch.optim.Adam([parameter], lr=.001)
            parameter.grad = torch.tensor([.25])
            original.algorithm.extra_optimizer.step()
            original.save(original.log_dir / 'model_1.pt')
            source = torch.load(original.log_dir / 'model_1.pt', map_location='cpu')
            restored = self.trainer(Path(tmp) / 'restored', limit=1., critic_rate=None)
            restored.algorithm.extra_optimizer = torch.optim.Adam(
                [torch.nn.Parameter(torch.tensor([.5]))], lr=.001)
            exec(code, dict(trainer=restored, source=source, learning_rate=3e-5, transition=False,
                            expand_release_signal=False, continuous_change=False, forward_grid_changed=False,
                            yaw_grid_changed=False, scenario_start_changed=False, linear_slew_transition=None))
            self.assert_tree_equal(restored.algorithm.optimizer.state_dict(), original.algorithm.optimizer.state_dict())
            self.assert_tree_equal(restored.algorithm.extra_optimizer.state_dict(),
                                   original.algorithm.extra_optimizer.state_dict())
            self.assert_tree_equal(restored.policy.state_dict(), original.policy.state_dict())
            self.assertEqual(restored.iteration, 1)
            self.assertEqual(restored.total_steps, 4)
            source.pop('encoder_optimizer_state_dict')
            with self.assertRaisesRegex(ValueError, 'encoder optimizer state'):
                exec(code, dict(trainer=restored, source=source, learning_rate=3e-5, transition=False,
                            expand_release_signal=False, continuous_change=False, forward_grid_changed=False,
                            yaw_grid_changed=False, scenario_start_changed=False, linear_slew_transition=None))

    def test_provenance_computes_actual_ppo_source_hash(self):
        tree = ast.parse((ROOT / 'src/wheelleg/workflows/train.py').read_text())
        expression = next(node.value for node in ast.walk(tree)
                          if isinstance(node, ast.keyword) and node.arg == 'source_sha256')
        hashes = eval(compile(ast.Expression(body=deepcopy(expression)), '<actual source hashes>', 'eval'),
                      dict(ROOT=ROOT, hashlib=hashlib))
        relative = 'third_party/rsl_rl/algorithms/ppo.py'
        self.assertEqual(hashes[relative], hashlib.sha256((ROOT / relative).read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
