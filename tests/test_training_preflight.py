"""Preflight failures survive autoresets; no simulator or CUDA allocation."""
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest

import torch

from omniloco.workflows.check_mujoco_gpu import record_step_checks


class TrainingPreflightTest(unittest.TestCase):
    def state(self):
        env = SimpleNamespace(physics=SimpleNamespace(
            qpos=torch.zeros(2, 7), qvel=torch.zeros(2, 6)))
        info = dict(gpu_physics=dict(overflow=torch.zeros(2, dtype=torch.int32)),
                    simulation_invalid=torch.zeros(2, dtype=torch.bool))
        return env, torch.zeros(2, 132), torch.ones(2), info

    def test_early_invalid_and_overflow_are_not_erased_by_recovery(self):
        env, obs, reward, info = self.state()
        info['simulation_invalid'][1] = True
        info['gpu_physics']['overflow'][1] = 2
        checks = {}
        record_step_checks(checks, env, obs, reward, info)
        info['simulation_invalid'].zero_()
        info['gpu_physics']['overflow'].zero_()
        record_step_checks(checks, env, obs, reward, info)
        self.assertFalse(checks['no_invalid_simulation_steps'])
        self.assertFalse(checks['no_gpu_overflow'])
        self.assertTrue(checks['finite_state_and_reward'])

    def test_early_nonfinite_observation_is_not_erased_by_reset(self):
        env, obs, reward, info = self.state()
        checks = {}
        obs[0, 0] = float('nan')
        record_step_checks(checks, env, obs, reward, info)
        obs.zero_()
        record_step_checks(checks, env, obs, reward, info)
        self.assertFalse(checks['finite_state_and_reward'])

    def test_healthy_steps_remain_valid(self):
        env, obs, reward, info = self.state()
        checks = {}
        for _ in range(12):
            record_step_checks(checks, env, obs, reward, info)
        self.assertTrue(all(checks.values()))

    def test_launcher_rejects_unchecked_runtime_and_checkpoint_overrides(self):
        root = Path(__file__).resolve().parents[1]
        for args in (['--override', 'env.control.decimation=4'],
                     ['--controller', 'rainforce'], ['--experiment', 'balance_rainforce'],
                     ['--checkpoint', 'old.pt'], ['--num-envs'], ['--seed=bad']):
            with self.subTest(args=args):
                result = subprocess.run(['bash', str(root/'scripts/retrain_gpu.sh'), *args],
                    cwd=root, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertNotIn('NVIDIA GPU recovery', result.stderr)


if __name__ == '__main__':
    unittest.main()
