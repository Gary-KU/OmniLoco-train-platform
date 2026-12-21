"""Offline GPU-backend contract checks; this file never starts physics.

The reset checks execute the production method extracted from its AST against
Torch CPU tensors and a masked-reset substitute. They validate reset wiring and
error atomicity, not MuJoCo Warp's numerical behavior or CUDA execution.
"""

from __future__ import annotations

import ast
from contextlib import nullcontext
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PHYSICS = ROOT / "src/wheelleg/backends/mujoco/warp_physics.py"
ENVIRONMENT = ROOT / "src/wheelleg/backends/spatial_task.py"
ADAPTER = ROOT / "src/wheelleg/backends/mujoco/warp_environment.py"


def method(name):
    tree = ast.parse(PHYSICS.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WarpPhysics")
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def called_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return called_name(node.value) + "." + node.attr
    return ""


def environment_node(name):
    tree = ast.parse(ENVIRONMENT.read_text(encoding="utf-8"))
    if name == "integer_ticks":
        return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SpatialTask")
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def extracted(node, namespace, filename):
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(filename), "exec"), namespace)
    return namespace[node.name]


class GpuSourceContractTest(unittest.TestCase):
    def test_physics_never_calls_cpu_step_or_forward(self):
        forbidden = {"mujoco.mj_step", "mujoco.mj_step1", "mujoco.mj_step2",
                     "mujoco.mj_forward", "mujoco.mj_forwardSkip"}
        for file in (PHYSICS, ENVIRONMENT, ADAPTER):
            tree = ast.parse(file.read_text(encoding="utf-8"))
            calls = {called_name(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
            self.assertFalse(calls & forbidden, (file, calls & forbidden))
            imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
            self.assertNotIn("wheelleg.backends.mujoco.environment", imports)
        step_calls = [called_name(n.func) for n in ast.walk(method("step")) if isinstance(n, ast.Call)]
        self.assertEqual(step_calls.count("self.wp.capture_launch"), 1)
        self.assertNotIn("self.forward", step_calls)
        self.assertNotIn("self.reset", step_calls)

    def test_checked_native_site_loops_and_original_mjcf(self):
        validator = ast.unparse(method("_validate_native_loops"))
        self.assertIn("mjEQ_CONNECT", validator)
        self.assertIn("mjOBJ_SITE", validator)
        xml = ET.parse(ROOT / "assets/wheelleg/mujoco/flat.xml").getroot()
        self.assertEqual(float(xml.find("option").get("timestep")), .0001)
        connects = xml.findall("equality/connect")
        self.assertEqual(len(connects), 4)
        for connect in connects:
            self.assertIn("site1", connect.attrib)
            self.assertIn("site2", connect.attrib)
            self.assertEqual(connect.get("solref"), ".002 1")

    def test_root_velocity_uses_root_subtree_and_body_quaternion(self):
        # A direct qvel/cvel[:3] substitution would silently change the point/frame.
        source = ast.unparse(method("root_velocities"))
        if "self.body_velocities(self.base)" in source:
            source = ast.unparse(method("body_velocities"))
            self.assertIn("self.host_model.body_rootid[body_id]", source)
            self.assertIn("self.cvel[:, body_id]", source)
            self.assertIn("self.xpos[:, body_id]", source)
            self.assertIn("self.subtree_com[:, root]", source)
            self.assertIn("self.xquat[:, body_id]", source)
        else:
            self.assertIn("self.cvel[:, self.base]", source)
            self.assertIn("self.xpos[:, self.base]", source)
            self.assertIn("self.subtree_com[:, self.root_subtree]", source)
            self.assertIn("self.xquat[:, self.base]", source)

    def test_policy_sensor_observation_has_no_base_truth_access(self):
        calls = {called_name(n.func) for n in ast.walk(environment_node("observe"))
                 if isinstance(n, ast.Call)}
        self.assertFalse(any(name.startswith("self.physics") or name in
                             ("self.physical", "self.truth", "self.joints") for name in calls))
        self.assertIn("PlanarWheelOdometry.forward_speed", calls)
        self.assertNotIn("self.sensor.advance", calls)
        self.assertIn("self.wheel_sensor.advance", calls)
        integrate = {called_name(n.func) for n in ast.walk(environment_node("_integrate"))
                     if isinstance(n, ast.Call)}
        self.assertIn("self.sensor.advance", integrate)

    def test_integer_multirate_contract(self):
        integer_ticks = extracted(environment_node("integer_ticks"), {"math": math}, ENVIRONMENT)
        self.assertEqual(integer_ticks(.01, .0001, "policy"), 100)
        self.assertEqual(integer_ticks(.002, .0001, "execution"), 20)
        self.assertEqual(integer_ticks(.001, .0001, "feedback"), 10)
        for period in (0., -.001, .00105, .00001):
            with self.subTest(period=period):
                with self.assertRaises(ValueError):
                    integer_ticks(period, .0001, "invalid period")


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "pure tensor reset checks require Torch; no GPU is used")
class GpuResetWiringTest(unittest.TestCase):
    def make(self):
        # Do not import or instantiate WarpPhysics: that could allocate/step GPU physics.
        reset = ast.Module(body=[method("reset")], type_ignores=[])
        namespace = {"torch": torch}
        exec(compile(ast.fix_missing_locations(reset), str(PHYSICS), "exec"), namespace)
        env = SimpleNamespace(
            device=torch.device("cpu"), num_envs=3,
            host_model=SimpleNamespace(nq=7, nv=6),
            qpos=torch.arange(21, dtype=torch.float32).reshape(3, 7) + 1,
            qvel=torch.arange(18, dtype=torch.float32).reshape(3, 6) + 31,
            qfrc_applied=torch.full((3, 6), 4.),
            qacc_warmstart=torch.full((3, 6), 5.),
            time=torch.tensor([1., 2., 3.]),
            _reset_mask=torch.zeros(3, dtype=torch.bool),
            warp_model=object(), warp_data=object(),
            _stream_scope=nullcontext, reset_calls=0, forward_calls=0,
        )

        def masked_reset(_model, _data, *, reset):
            env.reset_calls += 1
            for name in ("qpos", "qvel", "qfrc_applied", "qacc_warmstart", "time"):
                getattr(env, name)[reset] = 0

        def forward():
            env.forward_calls += 1

        env.mjw = SimpleNamespace(reset_data=masked_reset)
        env.wp = SimpleNamespace(from_torch=lambda tensor: tensor)
        env.forward = forward
        return env, lambda *a, **kw: namespace["reset"](env, *a, **kw)

    @staticmethod
    def snapshot(env):
        return {name: getattr(env, name).clone() for name in
                ("qpos", "qvel", "qfrc_applied", "qacc_warmstart", "time", "_reset_mask")}

    def assert_unchanged(self, env, before):
        for name, expected in before.items():
            self.assertTrue(torch.equal(getattr(env, name), expected), name)
        self.assertEqual(env.reset_calls, 0)
        self.assertEqual(env.forward_calls, 0)

    def test_selected_reset_preserves_survivor_state_and_clock(self):
        env, reset = self.make()
        before = self.snapshot(env)
        qpos, qvel = torch.full((7,), .25), torch.full((6,), -.5)
        reset(torch.tensor([1]), qpos, qvel)
        self.assertTrue(torch.equal(env._reset_mask, torch.tensor([False, True, False])))
        for name in ("qpos", "qvel", "qfrc_applied", "qacc_warmstart", "time"):
            self.assertTrue(torch.equal(getattr(env, name)[[0, 2]], before[name][[0, 2]]), name)
        self.assertTrue(torch.equal(env.qpos[1], qpos))
        self.assertTrue(torch.equal(env.qvel[1], qvel))
        self.assertEqual(float(env.time[1]), 0.)
        self.assertEqual(env.reset_calls, 1)
        self.assertEqual(env.forward_calls, 1)

    def test_state_alias_is_copied_before_masked_reset(self):
        env, reset = self.make()
        expected_qpos = env.qpos[1].clone()
        expected_qvel = env.qvel[1].clone()
        reset([1], env.qpos[1], env.qvel[1])
        self.assertTrue(torch.equal(env.qpos[1], expected_qpos))
        self.assertTrue(torch.equal(env.qvel[1], expected_qvel))

    def test_invalid_indices_and_shapes_cannot_partly_reset(self):
        cases = [([-1], None, None), ([3], None, None), ([1, 1], None, None),
                 ([.5], None, None), ([True], None, None),
                 ([1], torch.zeros(8), None), ([1], None, torch.zeros(7)),
                 ([1], torch.full((7,), float("nan")), None)]
        for ids, qpos, qvel in cases:
            with self.subTest(ids=ids, qpos_shape=None if qpos is None else tuple(qpos.shape)):
                env, reset = self.make()
                before = self.snapshot(env)
                with self.assertRaises((ValueError, IndexError)):
                    reset(ids, qpos, qvel)
                self.assert_unchanged(env, before)

    def test_empty_reset_is_noop(self):
        env, reset = self.make()
        before = self.snapshot(env)
        reset(torch.empty(0, dtype=torch.long))
        self.assert_unchanged(env, before)

    def test_torque_rejects_host_input_before_any_physics_operation(self):
        module = ast.Module(body=[method("step")], type_ignores=[])
        namespace = {"torch": torch}
        exec(compile(ast.fix_missing_locations(module), str(PHYSICS), "exec"), namespace)
        # Any fall-through beyond validation fails: no physics or CUDA object exists.
        env = SimpleNamespace(num_envs=3, device=torch.device("cuda:0"))
        for torque in (torch.zeros(3, 6), torch.zeros(2, 6), None):
            with self.subTest(shape=None if torque is None else tuple(torque.shape)):
                with self.assertRaises(ValueError):
                    namespace["step"](env, torque)

    def test_random_target_age_starts_after_startup_release(self):
        advance = extracted(environment_node("_advance_targets"), {"torch": torch}, ENVIRONMENT)
        env = SimpleNamespace(num_envs=3, device='cpu', random_commands=True, motion_start_steps=500,
            episode_length_buf=torch.tensor([499, 500, 501]),
            command_age_steps=torch.tensor([0, 0, 0]), command_resample_steps=3,
            targets=torch.zeros(3, 4), pending_targets=torch.full((3, 4), .08))
        sampled = []

        def sample(ids):
            sampled.append(ids.clone())
            return torch.full((len(ids), 4), -.08)

        env._sample_targets = sample
        advance(env)
        self.assertTrue(torch.equal(env.command_age_steps, torch.tensor([0, 0, 1])))
        self.assertTrue(torch.equal(env.targets[1], env.pending_targets[1]))
        self.assertFalse(any(ids.numel() for ids in sampled))
        # The row released at 500 does not consume a motion-command age tick
        # until 501. It receives the full three policy intervals before resampling.
        env.episode_length_buf.fill_(501)
        advance(env)
        self.assertEqual(int(env.command_age_steps[1]), 1)
        self.assertTrue(torch.equal(env.targets[1], env.pending_targets[1]))
        env.episode_length_buf.fill_(502)
        advance(env)
        self.assertEqual(int(env.command_age_steps[1]), 2)
        self.assertTrue(torch.equal(env.targets[1], env.pending_targets[1]))
        env.episode_length_buf.fill_(503)
        advance(env)
        self.assertEqual(int(env.command_age_steps[1]), 0)
        self.assertTrue(torch.equal(env.targets[1], torch.full((4,), -.08)))


if __name__ == "__main__":
    unittest.main()
