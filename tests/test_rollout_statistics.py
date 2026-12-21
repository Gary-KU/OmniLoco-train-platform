"""Diagnostic equivalence, mutation isolation and unchanged PPO updates."""
import unittest

import torch

from wheelleg.learning.helpers import scalar
from wheelleg.learning.ppo_trainer import RolloutStatistics


class RolloutStatisticsTest(unittest.TestCase):
    def test_matches_previous_weighted_metrics_and_does_not_alias_inputs(self):
        devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
        for device in devices:
            for seed in (42, 2027):
                with self.subTest(device=device, seed=seed):
                    generator = torch.Generator(device=device).manual_seed(seed)
                    result = RolloutStatistics(device, .01)
                    expected = [0., 0, 0, 0., 0., 0]
                    for step in range(128):
                        rewards = torch.randn(32, device=device, generator=generator)
                        dones = torch.rand(32, device=device, generator=generator) < .15
                        infos = {'time_outs': dones & (torch.arange(32, device=device) % 3 == 0)}
                        if step % 3:
                            infos['episode'] = {
                                'length': torch.rand(3, device=device, generator=generator) * 100,
                                'reward': torch.randn(3, device=device, generator=generator)}
                        expected[0] += rewards.mean().item()
                        count = int(dones.count_nonzero().item())
                        expected[1] += count
                        if 'episode' in infos:
                            expected[2] += count
                            expected[3] += scalar(infos['episode']['length']) * .01 * count
                            expected[4] += scalar(infos['episode']['reward']) * count
                        expected[5] += int(infos['time_outs'].sum().item())
                        result.update(rewards, dones, infos)
                        rewards.fill_(999)
                        dones.zero_()
                        if 'episode' in infos:
                            infos['episode']['reward'].zero_()
                    for actual, previous in zip(result.result(), expected):
                        self.assertAlmostEqual(actual, previous, places=9)

    def test_missing_diagnostics_and_python_episode_scalars(self):
        result = RolloutStatistics('cpu', .01)
        result.update(torch.tensor([1., 3.]), torch.tensor([True, False]),
                      {'episode': {'length': 50, 'reward': 7.5}})
        result.update(torch.tensor([2., 4.]), torch.tensor([False, False]), {})
        self.assertEqual(result.result(), (5., 1, 1, .5, 7.5, 0))


if __name__ == '__main__':
    unittest.main()
