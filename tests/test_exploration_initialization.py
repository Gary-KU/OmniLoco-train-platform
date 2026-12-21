import unittest
import torch
from wheelleg.learning.policy import make_policy, configure_initial_exploration_std


class ExplorationInitializationTest(unittest.TestCase):
    def policy(self):
        return make_policy(132, 6, 'cpu', dict(actor_hidden_dims=[8], critic_hidden_dims=[8],
                                             activation='elu', init_noise_std=.05))

    def test_override_changes_sampling_but_preserves_deterministic_actions(self):
        policy = self.policy()
        obs = torch.randn(4, 132)
        mean = policy.act_inference(obs).detach().clone()
        critic = policy.evaluate(obs).detach().clone()
        target = [.005]*4 + [.01]*2
        self.assertTrue(configure_initial_exploration_std(policy, target, full_resume=True))
        torch.testing.assert_close(policy.std, torch.tensor(target), rtol=0, atol=0)
        torch.testing.assert_close(policy.act_inference(obs), mean, rtol=0, atol=0)
        torch.testing.assert_close(policy.evaluate(obs), critic, rtol=0, atol=0)
        restored = self.policy()
        restored.load_state_dict(policy.state_dict())
        torch.testing.assert_close(restored.std, policy.std, rtol=0, atol=0)

    def test_matching_resume_keeps_learned_distribution(self):
        policy = self.policy()
        target = [.01]*6
        learned = policy.std.detach().clone()
        self.assertFalse(configure_initial_exploration_std(policy, target,
                                                          resume_values=target, full_resume=True))
        torch.testing.assert_close(policy.std, learned, rtol=0, atol=0)

    def test_unspecified_recipe_preserves_existing_distribution(self):
        policy = self.policy()
        before = policy.std.detach().clone()
        self.assertFalse(configure_initial_exploration_std(policy, None))
        torch.testing.assert_close(policy.std, before, rtol=0, atol=0)

    def test_invalid_distribution_is_rejected_without_mutation(self):
        policy = self.policy()
        before = policy.std.detach().clone()
        for values in ([.01]*5, [0.]*6, [-.01]*6, [float('nan')]*6,
                       [float('inf')]*6, [True]*6, [1e-50]*6, [1e50]*6):
            with self.assertRaises(ValueError):
                configure_initial_exploration_std(policy, values)
            torch.testing.assert_close(policy.std, before, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
