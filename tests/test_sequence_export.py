"""Deployment exporters cannot silently omit a sequence velocity encoder."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wheelleg.deployment import export_actor_c, export_policy
from wheelleg.deployment.acceptance import validate_feed_forward_export


class SequenceExportTest(unittest.TestCase):
    def check_entry_point(self, module, state):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'export'
            argv = ['export', '--checkpoint', str(Path(directory) / 'model.pt'), '--output', str(output)]
            with patch('sys.argv', argv), patch.object(module.torch, 'load', return_value=state):
                with self.assertRaisesRegex(ValueError, 'both the history encoder and Actor'):
                    module.main()
            self.assertFalse(output.exists())

    def test_c_export_rejects_sequence_schema_before_writing_actor_only_artifacts(self):
        self.check_entry_point(export_actor_c, dict(legged_gym_env_config=dict(
            sensors=dict(schema='mylegwheel_spatial_sequence_v1'))))

    def test_torchscript_onnx_export_rejects_encoder_weights_and_keeps_legacy_accepted(self):
        self.check_entry_point(export_policy, dict(model_state_dict={'encoder.0.weight': None}))
        self.assertIsNone(validate_feed_forward_export(dict(
            training_config=dict(policy=dict(actor_hidden_dims=[128, 64])),
            legged_gym_env_config=dict(sensors=dict(schema='mylegwheel_planar_v1')),
            model_state_dict={'actor.0.weight': None})))


if __name__ == '__main__':
    unittest.main()
