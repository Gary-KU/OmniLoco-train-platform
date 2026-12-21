from unittest import TestCase
import torch
from omniloco.core.control.scenario_coverage import ScenarioCoverage
from omniloco.workflows.train import is_forward_scenario_grid_change


def make(**kw):
    cfg = dict(forward_speeds=[0., .5, -.5, .25], yaw_rates=[0., .2], leg_lengths=[.09],
               pitch_bias_degrees=[-1.5, 0., 1.5], motion_seconds=5., stop_seconds=5.,
               stationary_seconds=85., minimum_exposure_seconds=1., minimum_tracking_seconds=1.,
               minimum_completed_segments=1, straight_reset_pair=dict(speed=.5, height=.09))
    return ScenarioCoverage(48, 'cpu', 1., dict(cfg, **kw))


class StraightResetPairTests(TestCase):
    def test_balanced_pair_and_full_grid(self):
        c = make()
        c.reset_worlds(torch.arange(48))
        self.assertEqual(c.scene[1::2].unique().numel(), c.size)
        for offset, speed in [(0, .5), (2, -.5)]:
            self.assertEqual(c.grid[c.scene[offset::4]].tolist(),
                             torch.tensor([[speed, 0., .09, 0.]] * 12).tolist())
        self.assertEqual(int(c.counters[:, 0].sum()), 48)
        self.assertEqual(int(c.counters[:, 1:].sum()), 0)
        for _ in range(5):
            c.advance(torch.zeros(48, dtype=torch.bool))
        self.assertTrue((c.target[::2, 0] == 0).all())

    def test_sparse_resets_and_checkpoint_cursor(self):
        c = make()
        c.reset_worlds(torch.arange(3))
        other = make()
        other.restore_checkpoint(c.checkpoint_metadata())
        ids = torch.tensor([4, 11, 25, 40])
        other.reset_worlds(ids)
        c.reset_worlds(ids)
        torch.testing.assert_close(other.target[ids], c.target[ids])
        torch.testing.assert_close(other.counters, c.counters)
        self.assertEqual(other.next_allocation, 7)
        self.assertEqual(other.target[11, 0], .5)
        self.assertEqual(other.target[40, 0], -.5)

    def test_invalid_or_missing_pair_rejected(self):
        for opt in [dict(speed=.5, height=.08), dict(speed=.25, height=.09),
                    dict(speed=-.5, height=.09), {}, True]:
            with self.assertRaises(ValueError):
                make(straight_reset_pair=opt)
        with self.assertRaises(ValueError):
            make(pitch_bias_degrees=[1.5])

    def test_resume_only_allows_sampling_change(self):
        saved = dict(random_commands=True, forward_speed_range=[-2., 2.],
                     scenario_coverage=make(straight_reset_pair=None).config)
        requested = dict(saved, scenario_coverage=make().config)
        self.assertTrue(is_forward_scenario_grid_change(saved, requested))
        self.assertFalse(is_forward_scenario_grid_change(saved, dict(requested, linear_acceleration=2.)))

    def test_weighted_cycle_preserves_pairs_grid_and_cursor(self):
        opts = dict(forward_speeds=[0., .5, -.5, .25, -.25],
                    straight_reset_pair=dict(speed=[.5, .5, .5, .25], height=.09))
        c = make(**opts)
        c.reset_worlds(torch.arange(13))
        resumed = make(**opts)
        resumed.restore_checkpoint(c.checkpoint_metadata())
        resumed.reset_worlds(torch.arange(13, 48))
        c.reset_worlds(torch.arange(13, 48))
        torch.testing.assert_close(resumed.target[13:], c.target[13:])
        self.assertEqual(c.target[::2, 0].tolist(), [.5, -.5] * 3 + [.25, -.25]
                         + ([.5, -.5] * 3 + [.25, -.25]) * 2)
        self.assertEqual(c.scene[1::2].unique().numel(), 24)
        torch.testing.assert_close(c.counters, resumed.counters)

    def test_invalid_speed_cycles(self):
        for speeds in ([], [.5, 0.], [.5, .25], [.5, True], [.5, float('nan')]):
            with self.assertRaises(ValueError):
                make(straight_reset_pair=dict(speed=speeds, height=.09))
