"""Export qualification cannot reuse another checkpoint or relaxed/short tests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from omniloco.config import standing_config, load_acceptance_config
from omniloco.deployment.acceptance import validate_export_reports
from omniloco.learning.checkpoints import runtime_profile_digest


class ExportAcceptanceTest(unittest.TestCase):
    def test_strict_report_matching(self):
        config = standing_config(.09)
        state = dict(legged_gym_env_config=config, asset_fingerprint='test-model')
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / 'model.pt'
            ckpt.write_bytes(b'checkpoint identity')
            path = Path(tmp) / 'report.json'
            case = dict(backend='mujoco', seed=17, passed=True, failure=False, guard=False,
                        physical_limits_relaxed=False, wheel_guard_rad_s=10., elapsed_seconds=80.,
                        acceptance_thresholds=load_acceptance_config(),
                        checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                        runtime_profile_sha256=runtime_profile_digest(config, 'test-model'),
                        environments=[dict(passed=True, continuous_scored_seconds=73.) for _ in range(4)])
            report = dict(passed=True, results=[case, dict(case, seed=42)])
            path.write_text(json.dumps(report))
            self.assertTrue(validate_export_reports(ckpt, state, [path])['simulation_stage_passed'])
            self.assertFalse(validate_export_reports(ckpt, state)['simulation_stage_passed'])
            for key, value in [('elapsed_seconds', 3.), ('wheel_guard_rad_s', None),
                               ('ideal_can_simulation_only', True),
                               ('runtime_profile_sha256', 'different'), ('checkpoint_sha256', 'different')]:
                bad = deepcopy(report)
                bad['results'][0][key]=value
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    validate_export_reports(ckpt, state, [path])
            path.write_text(json.dumps(dict(passed=True, results=[case])))
            with self.assertRaises(ValueError):
                validate_export_reports(ckpt, state, [path])

    def test_ideal_can_has_distinct_profile(self):
        config = standing_config(.09)
        ideal = dict(config, simulation_ideal_can=True)
        self.assertNotEqual(runtime_profile_digest(config, 'test-model'),
                            runtime_profile_digest(ideal, 'test-model'))
