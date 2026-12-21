"""Coverage quotas must reflect actual survived experience, not allocations."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
from omniloco.core.control.scenario_coverage import ScenarioCoverage

ROOT = Path(__file__).resolve().parents[1]

def config():
    return json.loads((ROOT/'configs/experiments/fudan_balanced_scenarios_100hz.json').read_text())['overrides']['env']['commands']['scenario_coverage']

class ScenarioCoverageTests(unittest.TestCase):
    def test_fixed_targets_share_grid_with_random_speeds_and_stop(self):
        settings = dict(config(), forward_speeds=[0., 1., -1., .25, -.25],
                        randomize_forward_within_grid=True, fixed_forward_speeds=[.25, -.25])
        coverage = ScenarioCoverage(135, 'cpu', 1., settings,
                                    command_rng=torch.Generator().manual_seed(42))
        coverage.reset_worlds(torch.arange(135))
        scenario_speed = coverage.grid[coverage.scene, 0]
        fixed = scenario_speed.abs() == .25
        random = scenario_speed.abs() == 1.
        torch.testing.assert_close(coverage.target[fixed, 0], scenario_speed[fixed])
        self.assertTrue(bool((coverage.target[random, 0].abs() < 1.).all()))
        self.assertTrue(bool((coverage.target[scenario_speed == 0, 0] == 0).all()))
        for _ in range(coverage.drive_ticks):
            coverage.advance(torch.zeros(135, dtype=torch.bool))
        self.assertTrue(bool((coverage.target[fixed, 0] == 0).all()))

    def test_random_forward_speed_preserves_direction_zero_and_seed(self):
        settings = dict(config(), forward_speeds=[0., 1., -1.],
                        randomize_forward_within_grid=True)
        def sample(seed):
            coverage = ScenarioCoverage(81, 'cpu', 1., settings,
                                        command_rng=torch.Generator().manual_seed(seed))
            coverage.reset_worlds(torch.arange(81))
            return coverage
        first = sample(42)
        direction = first.grid[first.scene, 0]
        speed = first.target[:, 0]
        torch.testing.assert_close(speed.sign(), direction.sign())
        self.assertLessEqual(float(speed.abs().max()), 1.)
        self.assertLess(float(speed[speed > 0].min()), .10)
        self.assertTrue(torch.equal(first.target, sample(42).target))
        self.assertFalse(torch.equal(first.target, sample(2027).target))
        ids = (direction != 0).nonzero().flatten()
        for _ in range(first.drive_ticks):
            first.advance(torch.zeros(81, dtype=torch.bool))
        self.assertTrue(bool((first.target[ids, 0] == 0).all()))

    def test_resume_keeps_cumulative_counts_and_rejects_incompatible_quotas(self):
        original = ScenarioCoverage(8, 'cpu', 1., config())
        original.reset_worlds(torch.arange(8))
        original.counters[:, 1] = torch.arange(original.size)
        state = original.checkpoint_metadata()
        restored = ScenarioCoverage(8, 'cpu', 1., config())
        restored.restore_checkpoint(state)
        torch.testing.assert_close(restored.counters, original.counters)
        self.assertEqual(restored.next_allocation, original.next_allocation)
        restored.reset_worlds(torch.tensor([0]))
        self.assertEqual(int(restored.counters[:, 0].sum()), 9)
        # Old saved weights contain counts but no serial allocation cursor.
        state['scenario_coverage_audit'].pop('next_allocation')
        restored.restore_checkpoint(state)
        self.assertEqual(restored.next_allocation, 0)
        state['scenario_coverage_audit']['coverage_requirements']['minimum_completed_segments'] += 1
        with self.assertRaisesRegex(ValueError, 'different scenario'):
            restored.restore_checkpoint(state)

    def test_balanced_allocations_across_partial_resets(self):
        s=ScenarioCoverage(512,'cpu',1.,config())
        s.reset_worlds(torch.arange(512))
        self.assertEqual(s.size,189)
        counts=s.counters[:,0]
        self.assertEqual(int(counts.max()-counts.min()),1)
        s.reset_worlds(torch.tensor([1,8,77,250,511]))
        self.assertEqual(int(s.counters[:,0].sum()),517)
        self.assertEqual(int(s.counters[:,0].max()-s.counters[:,0].min()),1)
        self.assertEqual(s.compute(1)['Coverage/qualified_scenarios'],0)

    def test_drive_then_forced_stop_and_bias_stays_fixed(self):
        s=ScenarioCoverage(1,'cpu',1.,config());s.next_allocation=27
        ids=torch.tensor([0]);s.reset_worlds(ids)
        bias=s.pitch_bias(ids).clone();initial_scene=s.scene.clone()
        self.assertGreater(float(s.target[0,0]),0)
        for _ in range(5):s.advance(torch.tensor([False]))
        self.assertEqual(int(s.phase[0]),1)
        self.assertEqual(float(s.target[0,:3].abs().sum()),0.)
        for _ in range(5):s.advance(torch.tensor([False]))
        self.assertEqual(int(s.phase[0]),0)
        self.assertFalse(torch.equal(s.scene,initial_scene))
        torch.testing.assert_close(s.pitch_bias(ids),bias)

    def test_stationary_segment_really_requires_85_seconds(self):
        s=ScenarioCoverage(1,'cpu',1.,config());s.reset_worlds(torch.tensor([0]))
        v=torch.zeros(1,6);failed=torch.tensor([False])
        for _ in range(84):
            s.record(s.target,v,torch.zeros(1),failed,failed);s.advance(failed)
        self.assertEqual(int(s.counters[:,6].sum()),0)
        s.record(s.target,v,torch.zeros(1),failed,failed);s.advance(failed)
        self.assertEqual(int(s.counters[:,6].sum()),1)
        self.assertEqual(int(s.counters[:,1].sum()),85)
        self.assertEqual(s.compute(1)['Coverage/qualified_scenarios'],0)

    def test_failure_or_timeout_at_boundary_never_counts_as_completion(self):
        for physical in [True,False]:
            s=ScenarioCoverage(1,'cpu',1.,config());s.next_allocation=27;s.reset_worlds(torch.tensor([0]));s.age[0]=4
            old=s.scene.clone()
            s.record(s.target,torch.zeros(1,6),torch.zeros(1),torch.tensor([physical]),torch.tensor([True]))
            s.advance(torch.tensor([True]))
            self.assertEqual(int(s.counters[:,4:7].sum()),0)
            self.assertEqual(int(s.counters[:,7].sum()),int(physical))
            torch.testing.assert_close(s.scene,old)

    def test_completed_motion_and_stop_are_attributed_to_same_case(self):
        s=ScenarioCoverage(1,'cpu',1.,config());s.next_allocation=27;s.reset_worlds(torch.tensor([0]))
        case=int(s.scene[0]);ok=torch.tensor([False])
        for _ in range(10):
            v=torch.zeros(1,6);v[:,3]=s.target[:,0];v[:,2]=s.target[:,2]
            s.record(s.target,v,torch.zeros(1),ok,ok);s.advance(ok)
        self.assertEqual(s.counters[case].tolist()[1:7],[5,5,5,1,1,0])

    def test_startup_wait_does_not_consume_the_first_motion_segment(self):
        from omniloco.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        coverage = ScenarioCoverage(1, 'cpu', 1., config())
        coverage.next_allocation = 27
        coverage.reset_worlds(torch.tensor([0]))
        env = SimpleNamespace(num_envs=1, device='cpu', random_commands=True,
                              scenario_coverage=coverage, motion_start_steps=7,
                              episode_length_buf=torch.zeros(1, dtype=torch.long),
                              targets=torch.zeros(1, 4), pending_targets=coverage.target.clone())
        ok = torch.zeros(1, dtype=torch.bool)
        velocity = torch.zeros(1, 6)
        velocity[:, 3] = env.pending_targets[:, 0]
        velocity[:, 2] = env.pending_targets[:, 2]
        for tick in range(7 + coverage.drive_ticks):
            released = env.episode_length_buf >= env.motion_start_steps
            coverage.record(env.targets, velocity, torch.zeros(1), ok, ok, released=released)
            env.episode_length_buf += 1
            MujocoWarpWheelLeg._advance_targets(env, ok)
            if tick < 6:
                self.assertTrue(torch.equal(env.targets, torch.zeros_like(env.targets)))
            elif tick < 6 + coverage.drive_ticks:
                torch.testing.assert_close(env.targets, env.pending_targets)
        self.assertEqual(int(coverage.age[0]), 0)
        self.assertEqual(int(coverage.phase[0]), 1)
        self.assertEqual(int(coverage.counters[:, 1].sum()), coverage.drive_ticks)
        self.assertEqual(int(coverage.counters[:, 3].sum()), coverage.drive_ticks)

    def test_staged_takeoff_does_not_consume_the_high_speed_segment(self):
        from omniloco.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        coverage = ScenarioCoverage(3, 'cpu', 1., config())
        pending = torch.tensor([[1., 0., .2, .09], [-1., 0., -.2, .09], [1., 0., 0., .09]])
        env = SimpleNamespace(num_envs=3, device='cpu', random_commands=True,
                              scenario_coverage=coverage, motion_start_steps=7,
                              scenario_release_steps=torch.tensor([8, 8, 7]), takeoff_speed=.4,
                              episode_length_buf=torch.full((3,), 7, dtype=torch.long),
                              targets=torch.zeros_like(pending), pending_targets=pending)
        ok = torch.zeros(3, dtype=torch.bool)
        MujocoWarpWheelLeg._advance_targets(env, ok)
        torch.testing.assert_close(env.targets[:, 0], torch.tensor([.4, -.4, 1.]))
        torch.testing.assert_close(env.targets[:, 1:], pending[:, 1:])
        torch.testing.assert_close(coverage.age, torch.zeros(3, dtype=torch.long))
        env.episode_length_buf += 1
        MujocoWarpWheelLeg._advance_targets(env, ok)
        torch.testing.assert_close(env.targets, pending)
        torch.testing.assert_close(coverage.age, torch.tensor([0, 0, 1]))

    def test_rolling_start_advances_motion_without_consuming_the_stationary_gate(self):
        from omniloco.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        coverage = ScenarioCoverage(2, 'cpu', 1., config())
        coverage.next_allocation = 27
        coverage.reset_worlds(torch.arange(2))
        pending = coverage.target.clone()
        targets = pending.clone()
        targets[1, :3] = 0
        env = SimpleNamespace(num_envs=2, device='cpu', random_commands=True, scenario_coverage=coverage,
                              motion_start_steps=7, episode_length_buf=torch.ones(2, dtype=torch.long),
                              targets=targets, pending_targets=pending, rolling_start_fraction=.5,
                              rolling_start=torch.tensor([True, False]))
        alive = torch.zeros(2, dtype=torch.bool)
        MujocoWarpWheelLeg._advance_targets(env, alive)
        torch.testing.assert_close(coverage.age, torch.tensor([1, 0]))
        env.episode_length_buf[:] = 7
        env.targets[0, :3] = 0
        MujocoWarpWheelLeg._advance_targets(env, alive)
        torch.testing.assert_close(coverage.age, torch.tensor([2, 0]))
        torch.testing.assert_close(env.targets[0, :3], torch.zeros(3))
        torch.testing.assert_close(env.targets[1], pending[1])

    def test_coverage_gate_requires_every_case_and_tracking(self):
        s=ScenarioCoverage(1,'cpu',1.,config())
        s.counters[:,1]=s.minimum_steps;s.counters[:,3]=s.minimum_tracking_steps
        s.counters[:,4:7]=s.minimum_completed
        self.assertEqual(s.compute(1)['Coverage/qualified_scenarios'],189)
        s.counters[73,3]=0
        self.assertEqual(s.compute(1)['Coverage/qualified_scenarios'],188)

    def test_leg_length_ramp_does_not_count_as_target_tracking(self):
        s=ScenarioCoverage(1,'cpu',1.,config());s.reset_worlds(torch.tensor([0]))
        command=s.target.clone();command[:,3]+=.004
        # Reward leg error is relative to the ramped command, so it may be zero
        # before the final requested leg length has actually been reached.
        s.record(command,torch.zeros(1,6),torch.zeros(1),torch.tensor([False]),torch.tensor([False]))
        self.assertEqual(int(s.counters[:,3].sum()),0)

    def test_tracking_counts_require_actual_velocity_not_target_only(self):
        s=ScenarioCoverage(1,'cpu',1.,config());s.next_allocation=27;s.reset_worlds(torch.tensor([0]))
        ok=torch.tensor([False]);v=torch.zeros(1,6)
        s.record(s.target,v,torch.zeros(1),ok,ok)
        self.assertEqual(int(s.counters[:,3].sum()),0)
        v[:,3]=s.target[:,0];v[:,2]=s.target[:,2]
        s.record(s.target,v,torch.zeros(1),ok,ok)
        self.assertEqual(int(s.counters[:,3].sum()),1)
        s.reset();self.assertEqual(int(s.counters[:,1].sum()),2)
        self.assertIn('scenario_coverage_audit',s.checkpoint_metadata())

    def test_invalid_durations_and_uncovered_stationary_grid_rejected(self):
        for key,value in [('stop_seconds',0),('stationary_seconds',80),('forward_speeds',[.04]),('pitch_bias_degrees',[0.,0.])]:
            c=config();c[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):ScenarioCoverage(1,'cpu',1.,c)

if __name__=='__main__':unittest.main()
