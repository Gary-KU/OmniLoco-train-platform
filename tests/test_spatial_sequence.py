"""Spatial Actor sensor boundary and supervised PPO integration; no physics."""
import contextlib
import io
import json
import tempfile
import unittest
from unittest.mock import Mock

import torch

from omniloco.core.observations.sensors import SensorSampler
from omniloco.core.observations.spatial import (
    SpatialHistory, auxiliary_from_mylegwheel, build_spatial_frame, projected_gravity,
)
from omniloco.learning.policy import make_policy
from omniloco.learning.ppo_trainer import PPOTrainer
from rsl_rl.algorithms import PPO
import test_mujoco_warp_control as fixtures


class SequenceEnvironment:
    num_envs, num_obs, num_privileged_obs, num_actions, device, dt = 4, 125, 58, 6, 'cpu', .01

    def __init__(self):
        self.obs = torch.randn(4, 125) * .1
        self.privileged = torch.randn(4, 58) * .1
        self.privileged[:, :3] = torch.tensor([.3, -.2, .1])
        self.episode_length_buf = torch.zeros(4, dtype=torch.long)

    def reset(self):
        self.episode_length_buf.zero_()
        return self.get_observations()

    def get_observations(self):
        return self.obs, self.privileged

    def step(self, actions):
        self.episode_length_buf += 1
        terminal = self.privileged.clone()
        done = torch.tensor([True, False, False, False])
        return self.obs, self.privileged, torch.ones(4) * .01, done, dict(
            time_outs=done, terminal_observation=self.obs.clone(),
            terminal_critic_observation=terminal)


class SpatialContractTest(unittest.TestCase):
    def test_projected_gravity_keeps_roll_and_pitch_and_unit_norm(self):
        pitch = torch.tensor([0., .2, -.3])
        roll = torch.tensor([0., -.1, .15])
        gravity = projected_gravity(pitch, roll)
        torch.testing.assert_close(gravity.norm(dim=1), torch.ones(3))
        torch.testing.assert_close(gravity[0], torch.tensor([0., 0., -1.]))
        self.assertLess(float(gravity[2, 0]), 0.)
        self.assertLess(float(gravity[2, 1]), 0.)

    def test_sensor_frame_uses_three_gyros_four_hip_encoders_and_filtered_wheels(self):
        planar, auxiliary = torch.zeros(2, 13), torch.zeros(2, 10)
        planar[:, 1:3] = torch.tensor([2., 3.])
        planar[:, 11:13] = torch.tensor([10., 20.])
        auxiliary[:, 1] = 1.
        auxiliary[:, 2:6] = torch.tensor([.1, .2, .3, .4])
        commands, actions = torch.zeros(2, 4), torch.zeros(2, 6)
        actions[:, 0] = 1000
        frame = build_spatial_frame(planar, auxiliary, commands, actions,
            torch.zeros(4), torch.tensor([-1., 1.]), clip_observations=100)
        self.assertEqual(frame.shape, (2, 25))
        torch.testing.assert_close(frame[0, :3], torch.tensor([.25, .5, .75]))
        torch.testing.assert_close(frame[0, 9:13], auxiliary[0, 2:6])
        torch.testing.assert_close(frame[0, 17:19], torch.tensor([-.5, 1.]))
        self.assertEqual(float(frame[0, 19]), 100.)

    def test_spatial_history_current_frame_and_partial_reset_are_isolated(self):
        history = SpatialHistory(3, 'cpu')
        frame = torch.arange(75.).reshape(3, 25)
        history.reset(torch.arange(3), frame)
        history.advance(frame + 1)
        before = history.observations.clone()
        history.reset(torch.tensor([1]), frame + 20)
        torch.testing.assert_close(history.observations[[0, 2]], before[[0, 2]])
        torch.testing.assert_close(history.frames[1], (frame[1] + 20).expand(5, 25))

    def test_new_actor_observation_builder_never_reads_truth_or_base_velocity(self):
        state = fixtures.WarpControlHookTest().state()
        state.spatial = True
        state.spatial_history = SpatialHistory(3, 'cpu')
        state.history, state.obs = state.spatial_history.frames, torch.zeros(3, 125)
        state._spatial_ref = torch.zeros(3, 4)
        state._nominal_hips = torch.zeros(4)
        state.clip_observations = 100.
        state.spatial_sensor = SensorSampler(3, 'cpu', 0, [0.] * 10, [0.] * 10, 77, field_count=10)
        state.truth = Mock(side_effect=AssertionError('truth cannot enter Actor'))
        state.physical = Mock(side_effect=AssertionError('base velocity cannot enter Actor'))
        result = state.observe(True)
        self.assertEqual(result.shape, (3, 125))
        state.truth.assert_not_called()
        state.physical.assert_not_called()

    def test_pitch_bias_setter_changes_queue_and_sample_once(self):
        state = fixtures.WarpControlHookTest().state()
        state.sensor.bias[:, 0] = .01
        state.sensor.sample[:, 0] = .11
        state.sensor.queue[:, :, 0] = .11
        state.set_pitch_bias(.025)
        torch.testing.assert_close(state.sensor.sample[:, 0], torch.full((3,), .125))
        state.set_pitch_bias(.025)
        torch.testing.assert_close(state.sensor.sample[:, 0], torch.full((3,), .125))
        torch.testing.assert_close(state.sensor.queue[:, :, 0], torch.full((3, 11), .125))

    def test_mcu_auxiliary_requires_measured_roll_and_hip_encoders(self):
        snapshot = dict(body_roll_rad=torch.zeros(2), gyro_rad_s=torch.ones(2, 3),
            hip_position_rad=torch.ones(2, 4), hip_velocity_rad_s=torch.zeros(2, 4),
            imu_valid=torch.ones(2), hip_valid=torch.ones(2, 4))
        self.assertEqual(auxiliary_from_mylegwheel(snapshot).shape, (2, 10))
        del snapshot['body_roll_rad']
        with self.assertRaises(KeyError):
            auxiliary_from_mylegwheel(snapshot)


class SpatialPPOTest(unittest.TestCase):
    def trainer_config(self):
        return dict(policy=dict(policy_class='spatial_sequence_v1', actor_hidden_dims=[16],
            critic_hidden_dims=[16], encoder_hidden_dims=[16], latent_dim=3,
            activation='elu', init_noise_std=[.15] * 4 + [.4] * 2),
            algorithm=dict(num_learning_epochs=1, num_mini_batches=2, learning_rate=3e-4,
                max_learning_rate=3e-4, extra_learning_rate=1e-3,
                use_clipped_value_loss=True, clip_param=.2),
            num_steps_per_env=2, save_interval=1)

    def test_real_ppo_asymmetric_critic_supervises_estimator_and_saves_optimizer(self):
        torch.manual_seed(5001)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            trainer = PPOTrainer(SequenceEnvironment(), directory, self.trainer_config())
            before = {name: p.clone() for name, p in trainer.policy.encoder.named_parameters()}
            trainer.learn(1)
            self.assertTrue(any(not torch.equal(before[name], p) for name, p in trainer.policy.encoder.named_parameters()))
            state = torch.load(trainer.log_dir / 'model_1.pt', weights_only=False)
            self.assertEqual(state['training_config']['policy']['num_critic_obs'], 58)
            self.assertTrue(state['encoder_optimizer_state_dict']['state'])
            metrics = json.loads((trainer.log_dir / 'progress.json').read_text())
            for key in ('Loss/velocity_estimator', 'Gradient/ppo_preclip_norm_max',
                        'Gradient/encoder_preclip_norm_max', 'Gradient/encoder_clip_fraction'):
                self.assertIn(key, metrics)
                self.assertTrue(torch.isfinite(torch.tensor(metrics[key])))
            self.assertEqual(trainer.algorithm.storage.privileged_observations.shape[-1], 58)
            trainer.load(trainer.log_dir / 'model_1.pt')

    def test_actor_is_independent_of_privileged_velocity_and_encoder_detached_from_ppo(self):
        with contextlib.redirect_stdout(io.StringIO()):
            policy = make_policy(125, 6, 'cpu', self.trainer_config()['policy'], num_critic_obs=58)
        measured = torch.randn(4, 125)
        before = policy.act_inference(measured).detach()
        policy.evaluate(torch.ones(4, 58) * 100)
        torch.testing.assert_close(policy.act_inference(measured), before)
        policy.act(measured, measured)
        policy.action_mean.square().sum().backward()
        self.assertTrue(all(p.grad is None for p in policy.encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in policy.actor.parameters()))

    def test_full_policy_kl_sees_encoder_changes_without_sampling_distribution_mutation(self):
        torch.manual_seed(5013)
        with contextlib.redirect_stdout(io.StringIO()):
            trainer = PPOTrainer(SequenceEnvironment(), None, self.trainer_config())
        algorithm, policy = trainer.algorithm, trainer.policy
        observations, privileged = trainer.env.get_observations()
        with torch.inference_mode():
            for _ in range(2):
                algorithm.act(observations, observations, privileged)
                algorithm.process_env_step(torch.zeros(4), torch.zeros(4, dtype=torch.bool), {}, observations)
        self.assertLess(algorithm._full_rollout_policy_kl(), 1e-10)
        distribution, latent = policy.distribution, policy.latent
        mean_before, rng_before = distribution.mean.clone(), torch.get_rng_state().clone()
        with torch.no_grad():
            policy.encoder[-1].bias.add_(5.)
        measured = algorithm._full_rollout_policy_kl()
        self.assertGreater(measured, .001)
        self.assertAlmostEqual(measured, algorithm._full_rollout_policy_kl(), places=12)
        self.assertIs(policy.distribution, distribution)
        self.assertIs(policy.latent, latent)
        torch.testing.assert_close(policy.distribution.mean, mean_before)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

    def test_final_policy_kl_is_measured_after_the_encoder_optimizer_step(self):
        with contextlib.redirect_stdout(io.StringIO()):
            trainer = PPOTrainer(SequenceEnvironment(), None, self.trainer_config())
        algorithm = trainer.algorithm
        encoder_step = algorithm.extra_optimizer.step

        def visibly_shift_encoder(*args, **kwargs):
            result = encoder_step(*args, **kwargs)
            with torch.no_grad():
                trainer.policy.encoder[-1].bias.add_(5.)
            return result

        algorithm.extra_optimizer.step = visibly_shift_encoder
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.learn(1)
        stats = algorithm.last_policy_stats
        self.assertGreater(stats['final_full_policy_kl'], .001)
        self.assertGreater(stats['std_min'], 0.)
        self.assertGreaterEqual(stats['std_max'], stats['std_min'])

    def test_invalid_final_sequence_distribution_fails_before_recording_metrics(self):
        for invalid in ('zero_std', 'nonfinite_std', 'nonfinite_encoder_mean'):
            with self.subTest(invalid=invalid), contextlib.redirect_stdout(io.StringIO()):
                config = self.trainer_config()
                config['algorithm']['num_mini_batches'] = 1
                trainer = PPOTrainer(SequenceEnvironment(), None, config)
                original_step = trainer.algorithm.extra_optimizer.step

                def invalidate_after_encoder(*args, **kwargs):
                    result = original_step(*args, **kwargs)
                    with torch.no_grad():
                        if invalid == 'nonfinite_encoder_mean':
                            trainer.policy.encoder[-1].bias.fill_(float('nan'))
                        else:
                            trainer.policy.std.fill_(0. if invalid == 'zero_std' else float('nan'))
                    return result

                trainer.algorithm.extra_optimizer.step = invalidate_after_encoder
                with self.assertRaisesRegex(RuntimeError, 'Invalid final sequence action distribution'):
                    trainer.learn(1)
                self.assertEqual(trainer.algorithm.last_policy_stats, {})

    def test_value_clip_branch_changes_the_actual_loss(self):
        results = []
        for clipped in (False, True):
            with contextlib.redirect_stdout(io.StringIO()):
                policy = make_policy(4, 2, 'cpu', dict(actor_hidden_dims=[4], critic_hidden_dims=[4]))
            with torch.no_grad():
                for parameter in policy.critic.parameters():
                    parameter.zero_()
                policy.critic[-1].bias.fill_(10.)
            algorithm = PPO(policy, learning_rate=1e-5, max_learning_rate=1e-5,
                use_clipped_value_loss=clipped, num_mini_batches=1, num_learning_epochs=1)
            algorithm.init_storage(2, 1, [4], [4], [4], [2])
            obs = torch.zeros(2, 4)
            with torch.inference_mode():
                algorithm.act(obs, obs, obs)
                algorithm.process_env_step(torch.zeros(2), torch.zeros(2, dtype=torch.bool), {}, obs)
            algorithm.storage.values.zero_()
            algorithm.storage.returns.fill_(20.)
            algorithm.storage.advantages.zero_()
            results.append(algorithm.update()[0])
        self.assertAlmostEqual(results[0], 100., places=3)
        self.assertAlmostEqual(results[1], 19.8**2, places=3)


if __name__ == '__main__':
    unittest.main()
