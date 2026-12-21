"""CPU tensor contract tests; no simulator or CUDA context is started."""
import math
import unittest

import torch

from wheelleg.config import standing_config
from wheelleg.core.control.execution import RainForceExecution, moving_pitch_priority_torque
from wheelleg.core.model.current_loop import CurrentLoop


def state(execution):
    result = {}
    for prefix, obj in (("execution", execution), ("contract", execution.contract),
                        ("current", execution.current_loop)):
        for key, value in vars(obj).items():
            if isinstance(value, torch.Tensor) and not key.startswith('_'):
                result[prefix + '.' + key] = value
    return result


class GraphSafeExecutionTest(unittest.TestCase):
    def test_moving_pitch_priority_preserves_differential_and_recovering_motion(self):
        actor = torch.tensor([[-.06, -.02], [.02, .06], [-.06, -.02], [-.06, -.02],
                              [-.06, -.02], [.02, .06], [-.06, -.02]])
        pitch = torch.tensor([.25, -.25, .25, .13, .25, .25, .20])
        rate = torch.tensor([.4, -.4, -.4, .4, .4, .4, .4])
        target = torch.tensor([1., -1., 1., 1., .25, 1., 1.])
        drive = torch.tensor([.08, -.08, .08, .08, .08, .08, .08])
        removed = moving_pitch_priority_torque(actor, drive, pitch, rate, target, .16)
        adjusted = actor - removed[:, None]
        torch.testing.assert_close(removed, torch.tensor([-.04, .04, 0., 0., 0., 0., -.02]))
        torch.testing.assert_close(adjusted[:, 1] - adjusted[:, 0], actor[:, 1] - actor[:, 0])

    def pair(self, **overrides):
        config = dict(standing_config()['rainforce'], **overrides)
        a = RainForceExecution(4, .0001, config, motor_model={'hip_tau_s': .001, 'wheel_tau_s': .003})
        b = RainForceExecution(4, .0001, config, motor_model={'hip_tau_s': .001, 'wheel_tau_s': .003})
        b.enable_graph_safe()
        return a, b

    def assert_state_equal(self, a, b):
        left, right = state(a), state(b)
        self.assertEqual(set(left), set(right))
        for key in left:
            torch.testing.assert_close(left[key], right[key], atol=0, rtol=0, equal_nan=True, msg=key)

    def assert_last_equal(self, a, b):
        self.assertEqual(set(a.last), set(b.last))
        for key in a.last:
            torch.testing.assert_close(a.last[key], b.last[key], atol=0, rtol=0, equal_nan=True, msg=key)

    def test_current_loop_ideal_and_lagged_channels_match_bitwise(self):
        generator = torch.Generator().manual_seed(917)
        for hip, wheel in ((0., 0.), (.001, 0.), (0., .003), (.001, .003)):
            a = CurrentLoop(4, .0001, {'hip_tau_s': hip, 'wheel_tau_s': wheel})
            b = CurrentLoop(4, .0001, {'hip_tau_s': hip, 'wheel_tau_s': wheel})
            b.enable_graph_safe()
            pointer = b.current.data_ptr()
            for step in range(24):
                if step == 11:
                    a.reset(torch.tensor([1, 3])); b.reset(torch.tensor([1, 3]))
                target = torch.randn(4, 6, generator=generator) * 3
                self.assertTrue(torch.equal(a.step(target), b.step(target)))
                self.assertEqual(pointer, b.current.data_ptr())

    def test_feedback_asynchronous_phases_nan_reseed_and_filter_match(self):
        for tau in (0., 1/(2*math.pi*25)):
            a, b = self.pair(wheel_speed_filter_s=tau)
            phases = torch.tensor([0, 3, 9, 1])
            a.feedback_tick.copy_(phases); b.feedback_tick.copy_(phases)
            a.wheel_feedback_initialized[:] = True; b.wheel_feedback_initialized[:] = True
            generator = torch.Generator().manual_seed(819)
            for step in range(32):
                q, v, s = (torch.randn(4, size, generator=generator) for size in (6, 6, 13))
                if step == 0:
                    v[2, 4] = float('nan')
                a.capture_feedback(q, v, s); b.capture_feedback(q, v, s)
                self.assert_state_equal(a, b)

    def test_clock_aligned_no_payload_slots_match(self):
        a, b = self.pair(wheel_speed_filter_s=.006)
        q, v, s = torch.ones(4, 6), torch.full((4, 6), 2.), torch.zeros(4, 13)
        for step in range(40):
            args = (q, v, s) if (step+1) % 10 == 0 else ()
            a.capture_feedback(*args); b.capture_feedback(*args)
            self.assert_state_equal(a, b)

    def test_prepare_can_current_guard_partial_reset_match_bitwise(self):
        a, b = self.pair(wheel_speed_filter_s=.006, hip_damping_filter_s=.003,
                         wheel_guard_rad_s=12.)
        for obj in (a, b):
            obj.warmup.copy_(torch.tensor([0, 5, 6, 9]))
            obj.first_commit.copy_(torch.tensor([True, True, True, False]))
            obj.substep.copy_(torch.tensor([1, 15, 39, 60]))
            obj.contract.elapsed.copy_(torch.tensor([0., .3, .7, 5.]))
            obj.contract.hip_overload_ms.copy_(torch.tensor([0, 1997, 1998, 2000])[:, None].expand(-1, 4))
        pointers = {key: value.data_ptr() for key, value in state(b).items()}
        generator = torch.Generator().manual_seed(719)
        config = standing_config()
        control = dict(config['control'], stationary_pitch_kp_nm_rad=.6,
                       stationary_pitch_target_rad=.04, stationary_heading_kp_nm_rad=.1,
                       stationary_position_to_pitch_rad_m=.4)
        commands = torch.tensor([[0., 0., 0., .09], [.1, 0., .1, .09],
                                 [0., 0., 0., .09], [-.08, 0., 0., .09]])
        exhausted = torch.zeros(4, 4, dtype=torch.bool); exhausted[3] = True
        for tick in range(220):
            q = torch.randn(4, 6, generator=generator) * .02
            v = torch.randn(4, 6, generator=generator) * .1
            s = torch.randn(4, 13, generator=generator) * .01
            if tick == 40:
                v[2, 4] = 20.
            if tick == 100:
                ids = torch.tensor([1]); mask = torch.tensor([False, True, False, False])
                a.reset(ids, q, v, s); b.reset_masked(mask, q, v, s)
            if tick % 20 == 0:
                actions = torch.randn(4, 6, generator=generator) * .1
                for obj in (a, b):
                    obj.prepare(actions, s, q, v, control, exhausted, commands,
                                heading_error_rad=torch.full((4,), .02), position_error_m=torch.full((4,), .01))
                self.assert_last_equal(a, b)
            torch.testing.assert_close(a.apply_substep(exhausted), b.apply_substep(exhausted), atol=0, rtol=0)
            self.assert_last_equal(a, b)
            args = (q, v, s) if (tick+1) % 10 == 0 else ()
            a.capture_feedback(*args); b.capture_feedback(*args)
            self.assert_state_equal(a, b)
            for key, value in state(b).items():
                self.assertEqual(pointers[key], value.data_ptr(), key)

    def test_masked_reset_preserves_survivors_and_persistent_overload(self):
        a, b = self.pair()
        generator = torch.Generator().manual_seed(419)
        for key, value in state(a).items():
            if value.dtype == torch.bool:
                value.copy_(torch.rand(value.shape, generator=generator) > .5)
            elif value.is_floating_point():
                value.copy_(torch.randn(value.shape, generator=generator))
            else:
                value.copy_(torch.randint(1, 100, value.shape, generator=generator))
            state(b)[key].copy_(value)
        q, v, s = (torch.randn(4, size, generator=generator) for size in (6, 6, 13))
        old = {k: x.clone() for k, x in state(b).items()}
        mask = torch.tensor([False, True, False, True])
        a.reset(mask.nonzero().flatten(), q, v, s); b.reset_masked(mask, q, v, s)
        self.assert_state_equal(a, b)
        for key, value in state(b).items():
            if value.shape and value.shape[0] == 4:
                self.assertTrue(torch.equal(value[~mask], old[key][~mask]), key)
        self.assertTrue(torch.equal(b.contract.hip_overload_ms, old['contract.hip_overload_ms']))

    def test_masked_reset_rejects_invalid_metadata_without_changes(self):
        _, b = self.pair()
        q = torch.zeros(4, 6)
        before = {key: value.clone() for key, value in state(b).items()}
        for mask, positions in ((torch.ones(4), q), (torch.ones(4, 1, dtype=torch.bool), q),
                                (torch.ones(3, dtype=torch.bool), q), (torch.ones(4, dtype=torch.bool), q[:, :5])):
            with self.assertRaises(ValueError):
                b.reset_masked(mask, positions)
            for key, value in state(b).items():
                self.assertTrue(torch.equal(value, before[key]), key)

    def test_reenable_can_schedule_rebuild_has_no_dynamic_state_effect(self):
        a, b = self.pair()
        b.substep[:] = torch.tensor([0, 1, 20, 30])
        a.substep.copy_(b.substep)
        b.pending_iq.copy_(torch.arange(24.).reshape(4, 6)); a.pending_iq.copy_(b.pending_iq)
        before = {key: value.clone() for key, value in state(b).items()}
        groups = ((0., (0, 1, 4)), (.0002, (2, 3, 5)), (.0001, (4,)))
        a.can_groups = b.can_groups = groups
        b.enable_graph_safe()
        for key, value in state(b).items():
            self.assertTrue(torch.equal(value, before[key]), key)
        for _ in range(45):
            self.assertTrue(torch.equal(a.apply_substep(), b.apply_substep()))
            self.assert_state_equal(a, b)


if __name__ == '__main__':
    unittest.main()
