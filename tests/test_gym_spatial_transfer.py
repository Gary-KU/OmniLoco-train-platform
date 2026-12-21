"""Backend routing and sensor compatibility without loading either physics SDK."""
from unittest import TestCase
from unittest.mock import Mock, patch
from types import SimpleNamespace
from copy import deepcopy
import sys

from wheelleg.backends import make_environment
from wheelleg.workflows.train import configure_sensor_measurement, validate_sensor_measurement_transfer


class GymSpatialTransfer(TestCase):
    def setUp(self):
        self.config = dict(sensors=dict(schema='mylegwheel_spatial_sequence_v1', delay_steps=1),
                           sim=dict(dt=.0005), control=dict(decimation=20),
                           rainforce=dict(action_interface='position_velocity_v1', feedback_period_s=.001),
                           friction_randomization=dict(wheel_ground_friction=[.6,1.4]))

    def test_training_keeps_feedback_period_and_sensor_schedule(self):
        old=deepcopy(self.config)
        a=configure_sensor_measurement(old,'mujoco_warp')
        b=configure_sensor_measurement(self.config,'isaacgym')
        self.assertEqual(a,b)
        self.assertEqual(b['policy_period_s'],.01)
        self.assertEqual(b['sample_period_s'],.001)
        self.assertIsNone(validate_sensor_measurement_transfer(old,b))

    def test_legacy_inline_sensor_stream_remains_distinct(self):
        self.config['sensors'].pop('schema')
        self.assertEqual(configure_sensor_measurement(self.config,'isaacgym')['noise_draw_schedule'],
                         'feedback_inline_v1')

    def test_training_routes_to_physx_spatial_adapter(self):
        spatial=Mock()
        with patch.dict(sys.modules,{'wheelleg.backends.isaacgym.spatial':
                                     SimpleNamespace(IsaacSpatialTraining=spatial)}):
            obj=make_environment('isaacgym',self.config,256,42,episode_seconds=100,
                                 require_rl_contract=True,training='stand')
        self.assertIs(obj,spatial.return_value)
        spatial.assert_called_once_with(self.config,256,42,100,'cuda:0',training='stand',robot=None)

    def test_no_silent_physx_acceptance_or_cpu_fallback(self):
        for kwargs in [dict(training=False),dict(device='cpu'),dict(terrain='stairs')]:
            with self.assertRaises(ValueError):
                make_environment('isaacgym',self.config,4,42,**kwargs)
