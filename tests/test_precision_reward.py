"""Verify the scoring origin is per environment, after settling and resets."""
import unittest

import torch

from wheelleg.core.rewards.precision import DriftRolloutMetrics, PrecisionStandingReward


class FakeStanding:
    num_envs, device, dt = 2, "cpu", 1.

    def __init__(self):
        self.obs = torch.ones(2, 1)
        self.stand_start_xy = torch.zeros(2, 2)

    def reset(self):
        return self.obs, None

    def step(self, actions):
        x, yaw, done = actions
        return self.obs, None, torch.ones(2), torch.tensor(done), {
            "balance": {
                "position": torch.tensor([[x[0], 0.], [x[1], 0.]]),
                "yaw": torch.tensor(yaw),
                "linear": torch.zeros(2, 3),
            },
        }


class DriftRewardTest(unittest.TestCase):
    def test_captures_after_settling_and_isolates_partial_reset(self):
        env = FakeStanding()
        reward = PrecisionStandingReward(env, drift_target_m=.02, settle_s=2.)
        reward.reset()
        metrics = DriftRolloutMetrics()
        metrics.reset()

        def step(x, yaw=(0., 0.), done=(False, False)):
            obs, _, score, terminal, info = reward.step((x, yaw, done))
            self.assertIs(obs, env.obs)
            metrics.update(obs, score, terminal, info)
            return score, info

        score, info = step([-.12, .24])
        torch.testing.assert_close(score, torch.ones(2))
        self.assertFalse(bool(info["standing_drift_scoring"].any()))
        score, info = step([.10, -.20], yaw=[3.13, 0.])
        self.assertTrue(bool(info["standing_drift_scoring"].all()))
        torch.testing.assert_close(info["standing_forward_drift_m"], torch.zeros(2))
        score, info = step([.12, -.20], yaw=[-3.13, 0.], done=[True, False])
        torch.testing.assert_close(info["standing_forward_drift_m"], torch.tensor([.02, 0.]))
        # Crossing ±pi must add only a small yaw penalty.
        self.assertGreater(float(score[0]), .90)
        self.assertLess(float(score[0]), .92)
        score, info = step([2., -.19])
        self.assertEqual(info["standing_drift_scoring"].tolist(), [False, True])
        torch.testing.assert_close(info["standing_forward_drift_m"], torch.tensor([0., .01]))
        score, info = step([2.4, -.17])
        torch.testing.assert_close(info["standing_forward_drift_m"], torch.tensor([0., .03]))
        self.assertAlmostEqual(metrics.compute(5)["Train/scored_forward_peak_m"], .03)

    def test_startup_penalty_uses_arm_position_then_switches_to_scoring_origin(self):
        env = FakeStanding()
        env.stand_start_xy[:, 0] = torch.tensor([1., -1.])
        reward = PrecisionStandingReward(env, drift_target_m=.02, settle_s=2., startup_cost=.12)
        reward.reset()
        _,_,score,_,info=reward.step(([1.06, -.98], [0., 0.], [False, False]))
        torch.testing.assert_close(score, torch.tensor([.88,.985]))
        torch.testing.assert_close(info['standing_startup_excursion_m'],torch.tensor([.06,.02]))
        reward.step(([1.04, -.97], [0., 0.], [False, False]))
        _,_,score,_,info=reward.step(([1.03, -.97], [0., 0.], [False, False]))
        torch.testing.assert_close(info['standing_startup_excursion_m'],torch.zeros(2))
        torch.testing.assert_close(info['standing_forward_drift_m'],torch.tensor([.01,0.]))
        torch.testing.assert_close(score,torch.tensor([.9775,1.]))


if __name__ == "__main__":
    unittest.main()
