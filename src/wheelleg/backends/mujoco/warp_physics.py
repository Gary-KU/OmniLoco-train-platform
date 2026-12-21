"""CUDA-only batched MuJoCo Warp physics, retaining the repository MJCF.

The host ``MjModel`` is used for compilation, names and constant recomputation;
``mj_step``/``mj_forward`` are never called on the CPU.  All stepping, including
native site CONNECT equalities, is performed by MuJoCo Warp on CUDA.  The custom
execution chain still supplies six joint torques, rather than being replaced by
MuJoCo position/velocity actuators.
"""

from __future__ import annotations

from copy import copy
from contextlib import contextmanager
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from wheelleg.backends.mujoco.build_model import build
from wheelleg.backends.mujoco.model_randomization import validate_model_randomization
from wheelleg.core.model.robot_spec import resolve_robot_spec


def inverse_rotate_wxyz(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate a world vector into a body frame (unit MuJoCo wxyz quaternion)."""
    xyz = quaternion[..., 1:]
    uv = torch.cross(xyz, vector, dim=-1)
    return vector - 2 * quaternion[..., :1] * uv + 2 * torch.cross(xyz, uv, dim=-1)


def root_point_velocity(cvel, root_position, subtree_com, quaternion):
    """Match ``mj_objectVelocity(mjOBJ_XBODY, local=0/1)`` at the body origin.

    MuJoCo's cvel is expressed in world axes about the root subtree COM, so its
    linear component must first be shifted to the body origin.  Both returned
    tensors use angular-then-linear order; they refer to the same physical point.
    """
    angular = cvel[..., :3]
    linear = cvel[..., 3:] + torch.cross(angular, root_position - subtree_com, dim=-1)
    world = torch.cat((angular, linear), dim=-1)
    body = torch.cat((inverse_rotate_wxyz(quaternion, angular),
                      inverse_rotate_wxyz(quaternion, linear)), dim=-1)
    return world, body


def pitch_roll_wxyz(quaternion):
    """The same pitch/roll convention used by the existing MuJoCo environment."""
    w, x, y, z = quaternion.unbind(-1)
    r20 = 2 * (x * z - w * y)
    r00 = 1 - 2 * (y * y + z * z)
    r10 = 2 * (x * y + w * z)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack((torch.atan2(-r20, torch.hypot(r00, r10)),
                        torch.atan2(r21, r22)), dim=-1)


class WarpPhysics:
    """One batched GPU physics instance with zero-copy CUDA Torch views.

    ``step`` advances exactly one original 0.1 ms physics tick. The caller keeps
    the policy/execution/feedback clocks (100 Hz / 500 Hz / 1 kHz). Like mj_step,
    stepping leaves derived Cartesian fields at the pre-integration state;
    ``forward`` refreshes them without advancing time at feedback boundaries.

    ``models`` are host metadata, independently mutable when randomization is
    configured. After changing model parameters call ``sync_models``; requesting
    constant recomputation invokes only host mj_setConst, never CPU simulation.
    Batched mass, COM, inertia and friction fields are supported explicitly.
    """

    _MASS_FIELDS = (
        "body_ipos", "body_mass", "body_inertia", "body_subtreemass",
        "body_invweight0", "dof_invweight0", "light_poscom0",
    )
    _FRICTION_FIELDS = ("dof_frictionloss", "geom_friction")
    _VIEW_FIELDS = (
        "qpos", "qvel", "qacc", "qacc_warmstart", "qfrc_applied", "xfrc_applied",
        "xpos", "xquat", "xmat", "xipos", "subtree_com", "site_xpos", "site_xmat",
        "cvel", "time", "ctrl", "sensordata", "eq_active", "mocap_pos", "mocap_quat",
        "overflow", "nefc", "solver_niter",
    )

    def __init__(self, robot, config, num_envs, device="cuda:0", *, terrain="flat",
                 wave_height=0.005, wave_length=0.4, ramp_height=0.03,
                 flight_compliance=False, model_path=None, host_model=None):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index not in (None, 0):
            raise ValueError("WarpPhysics requires cuda:0; CPU fallback is forbidden")
        self.device = torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("WarpPhysics requires CUDA-enabled PyTorch and an NVIDIA GPU")
        # Import lazily: importing helpers does not initialize CUDA or require Warp.
        import mujoco_warp as mjw
        import warp as wp

        self.mjw, self.wp = mjw, wp
        wp.init()
        self.warp_device = wp.get_device("cuda:0")
        if not self.warp_device.is_cuda:
            raise RuntimeError("MuJoCo Warp did not select a CUDA device")
        # CUDA cannot capture the legacy null stream. Keep both wrappers alive,
        # and exchange stream dependencies with whichever Torch stream calls us.
        self.torch_stream = torch.cuda.Stream(device=self.device)
        self.warp_stream = wp.stream_from_torch(self.torch_stream)
        self.recording_execution_graph = False
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.num_envs = num_envs
        self.robot = resolve_robot_spec(robot)
        self.config = config
        if flight_compliance:
            raise NotImplementedError("Flight-compliance dynamics have not been ported to CUDA")
        if host_model is not None and model_path is not None:
            raise ValueError("Specify host_model or model_path, not both")
        if host_model is None:
            if model_path is None:
                model_path = build(
                    self.robot.asset_root / f"mujoco/{terrain}.xml", terrain,
                    wave_height, wave_length, ramp_height=ramp_height, robot=self.robot,
                )
            from .mixed_terrain import enabled as mixed_terrain_enabled
            if mixed_terrain_enabled(config):
                tree = ET.parse(model_path)
                ET.SubElement(
                    tree.getroot().find("worldbody"), "geom", name="course_box",
                    type="box", size=".4 1 .06", pos="0 0 -5", contype="2", conaffinity="1",
                    friction="1 0.005 0.0001",
                )
                ET.SubElement(
                    tree.getroot().find("worldbody"), "geom", name="approach_box",
                    type="box", size="1.11 1 .06", pos="0 0 -6", contype="2", conaffinity="1",
                    friction="1 0.005 0.0001",
                )
                model_path = Path(model_path).with_name("mixed_terrain.xml")
                tree.write(model_path)
            fixture = config.get("bench_fixture")
            if fixture is not None:
                if fixture.get("kind") != "rigid_support_bound":
                    raise ValueError("Unknown diagnostic fixture")
                tree = ET.parse(model_path)
                ET.SubElement(tree.getroot().find("worldbody"), "body", name="bench_anchor", mocap="true")
                ET.SubElement(tree.getroot().find("equality"), "weld", name="bench_support",
                              body1=self.robot.root_body, body2="bench_anchor",
                              relpose="0 0 0 1 0 0 0", solref=".002 1")
                host_model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
            else:
                host_model = mujoco.MjModel.from_xml_path(str(Path(model_path)))
        self.host_model = self.model = host_model
        self.physics_dt = float(host_model.opt.timestep)
        if abs(self.physics_dt - 0.0001) > 1e-12:
            raise ValueError("WarpPhysics must retain the original 0.0001 s physics timestep")
        self.qi = np.array([host_model.joint(n).qposadr[0] for n in self.robot.active_joints], dtype=np.int64)
        self.vi = np.array([host_model.joint(n).dofadr[0] for n in self.robot.active_joints], dtype=np.int64)
        if self.vi.shape != (6,):
            raise ValueError("WarpPhysics expects the robot's four hip and two wheel actuators")
        self.base = host_model.body(self.robot.root_body).id
        self.root_subtree = int(host_model.body_rootid[self.base])
        self._apply_joint_physics(config)
        self._validate_native_loops()

        dr, fr = validate_model_randomization(config)
        if dr and (host_model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP):
            raise NotImplementedError("Per-world COM/mass with sleeping needs batched dof_length support")
        self.batched_fields = (() if not dr else self._MASS_FIELDS) + (() if not fr else self._FRICTION_FIELDS)
        # Only mutable arrays are private to each world; reuse one scratch MjModel/MjData
        # to compute identical mj_setConst results without O(num_envs * 64 MiB) host RAM.
        from types import SimpleNamespace
        if self.batched_fields:
            self._scratch = copy(host_model)
            self._data = mujoco.MjData(self._scratch)
            self._arrays = {
                key: np.repeat(getattr(host_model, key)[None], num_envs, axis=0)
                for key in set(self.batched_fields) | set(self._MASS_FIELDS + self._FRICTION_FIELDS)
            }
            self.models = [
                SimpleNamespace(**{k: v[i] for k, v in self._arrays.items()})
                for i in range(num_envs)
            ]
        else:
            self.models = [host_model] * num_envs
        self.qi_tensor = torch.as_tensor(self.qi, dtype=torch.long, device=self.device)
        self.vi_tensor = torch.as_tensor(self.vi, dtype=torch.long, device=self.device)
        options = dict(config.get("mujoco_warp") or {})
        execution_graph = options.pop("execution_graph", True)
        if not isinstance(execution_graph, bool):
            raise ValueError("mujoco_warp.execution_graph must be boolean")
        allowed_options = {"nconmax", "njmax", "naconmax", "nccdmax", "naccdmax", "njmax_nnz", "nvmax"}
        if options.keys() - allowed_options:
            raise ValueError(f"Unknown MuJoCo Warp allocation options: {sorted(options.keys() - allowed_options)}")
        options.setdefault("nconmax", 64)
        options.setdefault("njmax", 256)
        with self._stream_scope():
            self.warp_model = mjw.put_model(host_model, batch_sizes={n: num_envs for n in self.batched_fields})
            self.warp_data = mjw.make_data(host_model, nworld=num_envs, **options)
            for name in self._VIEW_FIELDS:
                if hasattr(self.warp_data, name):
                    value = getattr(self.warp_data, name)
                    if isinstance(value, wp.array):
                        view = wp.to_torch(value)
                        if not view.is_cuda:
                            raise RuntimeError(f"MuJoCo Warp field {name} is not on CUDA")
                        setattr(self, name, view)
            self.model_views = {n: wp.to_torch(getattr(self.warp_model, n)) for n in self.batched_fields}
            self._reset_mask = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
            # No graph launch here: capturing records CUDA work without advancing time.
            with wp.ScopedCapture(stream=self.warp_stream) as capture:
                mjw.step(self.warp_model, self.warp_data)
            self._step_graph = capture.graph
            with wp.ScopedCapture(stream=self.warp_stream) as capture:
                mjw.forward(self.warp_model, self.warp_data)
            self._forward_graph = capture.graph
        tolerance = self.warp_model.opt.tolerance
        if isinstance(tolerance, wp.array):
            tolerance = wp.to_torch(tolerance).reshape(-1)[0].item()
        self.metadata = {
            "backend": "mujoco_warp", "device": "cuda:0", "cpu_step_fallback": False,
            "physics_dt": self.physics_dt, "nworld": num_envs,
            "native_equality_count": int(host_model.neq),
            "native_equality_types": host_model.eq_type.tolist(),
            "native_equality_solref": host_model.eq_solref.tolist(),
            "native_equality_solimp": host_model.eq_solimp.tolist(),
            "solver": int(host_model.opt.solver), "integrator": int(host_model.opt.integrator),
            "host_solver_tolerance": float(host_model.opt.tolerance),
            "gpu_solver_tolerance": float(tolerance),
            "batched_model_fields": list(self.batched_fields), "allocations": options,
            "velocity_point": "root_body_frame_origin", "quaternion_order": "wxyz",
            "state_dtype": str(self.qpos.dtype), "mujoco_warp_version": mjw.__version__,
            "torch_version": torch.__version__,
        }

    @contextmanager
    def _stream_scope(self):
        """Use a persistent non-null stream, ordered with the caller's stream."""
        caller = torch.cuda.current_stream(self.device)
        different = caller.cuda_stream != self.torch_stream.cuda_stream
        if different:
            self.torch_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.torch_stream), self.wp.ScopedStream(self.warp_stream):
                yield
        finally:
            if different:
                caller.wait_stream(self.torch_stream)

    def _validate_native_loops(self):
        expected = len(self.robot.load_loop_metadata()["constraints"]) * 2
        model = self.host_model
        connect = model.eq_type == mujoco.mjtEq.mjEQ_CONNECT
        if int(connect.sum()) != expected:
            raise ValueError(f"Expected {expected} native loop CONNECT constraints, got {int(connect.sum())}")
        if not np.all(model.eq_objtype[connect] == mujoco.mjtObj.mjOBJ_SITE):
            raise ValueError("Loop closures must retain the original site CONNECT constraints")

    def _apply_joint_physics(self, config):
        model = self.host_model
        jp = dict(config.get("joint_physics") or {})
        exec_jp = (config.get("execution") or {}).get("joint_physics")
        if isinstance(exec_jp, dict):
            jp = {**exec_jp, **jp}
        for prefix, indices in (("hip", self.vi[:4]), ("wheel", self.vi[4:])):
            for key, field in (("frictionloss_nm", "dof_frictionloss"), ("damping", "dof_damping"), ("armature", "dof_armature")):
                if f"{prefix}_{key}" in jp:
                    getattr(model, field)[indices] = float(jp[f"{prefix}_{key}"])
        for suffix, index in (("left", self.vi[4]), ("right", self.vi[5])):
            if f"wheel_{suffix}_frictionloss_nm" in jp:
                model.dof_frictionloss[index] = float(jp[f"wheel_{suffix}_frictionloss_nm"])
        if "floor_friction" in jp:
            model.geom_friction[model.geom("floor").id, 0] = float(jp["floor_friction"])

    def sync_models(self, ids=None, *, recompute_constants=False):
        """Upload configured per-world randomization, optionally recomputing host constants.

        CPU mj_setConst is a model-constant operation, not a simulation step.  In
        this rigid, non-sleeping model its physics-relevant changed fields are
        explicitly batched, including equality/contact inverse-weight constants.
        """
        if ids is None:
            selected = list(range(self.num_envs))
        else:
            selected = torch.as_tensor(ids).detach().cpu().reshape(-1).tolist()
        if not self.batched_fields:
            if recompute_constants:
                raise ValueError("Model randomization was not configured at GPU allocation")
            return
        if any(i < 0 or i >= self.num_envs for i in selected):
            raise IndexError("World index outside GPU batch")
        if not selected:
            return
        if recompute_constants:
            for i in selected:
                for k in ('body_ipos', 'body_mass', 'body_inertia', 'dof_frictionloss', 'geom_friction'):
                    getattr(self._scratch, k)[:] = self._arrays[k][i]
                mujoco.mj_setConst(self._scratch, self._data)
                for k in self._MASS_FIELDS[3:]:
                    self._arrays[k][i] = getattr(self._scratch, k)
        idx = torch.as_tensor(selected, device=self.device, dtype=torch.long)
        for name, target in self.model_views.items():
            values = torch.as_tensor(self._arrays[name][selected], device=self.device, dtype=target.dtype)
            target.index_copy_(0, idx, values.reshape(len(selected), *target.shape[1:]))

    def step(self, torque):
        """Apply the six output torques and advance one CUDA physics tick."""
        if not isinstance(torque, torch.Tensor) or torque.shape != (self.num_envs, 6):
            raise ValueError(f"torque must have shape {(self.num_envs, 6)}")
        if torque.device != self.device or torque.dtype != torch.float32:
            raise ValueError("torque must be float32 on cuda:0; implicit host transfer is forbidden")
        self.qfrc_applied.zero_()
        self.qfrc_applied[:, self.vi_tensor] = torque
        with self._stream_scope():
            if self.recording_execution_graph:
                self.mjw.step(self.warp_model, self.warp_data)
            else:
                self.wp.capture_launch(self._step_graph)

    def forward(self):
        """Refresh derived GPU states without changing qpos/qvel/time."""
        with self._stream_scope():
            if self.recording_execution_graph:
                self.mjw.forward(self.warp_model, self.warp_data)
            else:
                self.wp.capture_launch(self._forward_graph)

    def reset(self, ids, qpos=None, qvel=None):
        """Reset selected worlds only; optional state arrays are in MuJoCo order."""
        ids = torch.as_tensor(ids, device=self.device)
        if ids.numel() == 0:
            return
        if ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("Reset world indices must be integers")
        ids = ids.to(dtype=torch.long).reshape(-1)
        if bool(((ids < 0) | (ids >= self.num_envs)).any()):
            raise IndexError("Reset world index outside GPU batch")
        if ids.unique().numel() != ids.numel():
            raise ValueError("Reset world indices must be unique")
        states = {}
        for name, value, size in (("qpos", qpos, self.host_model.nq), ("qvel", qvel, self.host_model.nv)):
            if value is None:
                continue
            state = torch.as_tensor(value, dtype=getattr(self, name).dtype, device=self.device)
            if state.shape == (size,):
                state = state.expand(ids.numel(), -1)
            if state.shape != (ids.numel(), size):
                raise ValueError(f"{name} shape must be (n_reset,{size}) or ({size},)")
            if not bool(torch.isfinite(state).all()):
                raise ValueError(f"Reset {name} must be finite")
            # Clone aliases before reset_data clears the original GPU state.
            states[name] = state.clone()
        self._reset_mask.zero_()
        self._reset_mask[ids] = True
        with self._stream_scope():
            self.mjw.reset_data(self.warp_model, self.warp_data, reset=self.wp.from_torch(self._reset_mask))
        for name, state in states.items():
            getattr(self, name)[ids] = state
        self.forward()

    def joints(self):
        return self.qpos[:, self.qi_tensor], self.qvel[:, self.vi_tensor]

    def root_velocities(self):
        """Return world/body angular+linear velocity at the root body origin."""
        return self.body_velocities(self.base)

    def body_velocities(self, body_id):
        """Velocities at an explicitly selected body origin, never its COM."""
        root = int(self.host_model.body_rootid[body_id])
        return root_point_velocity(self.cvel[:, body_id], self.xpos[:, body_id],
                                   self.subtree_com[:, root], self.xquat[:, body_id])

    def body_physical(self, body_id):
        """Angles and local spatial velocity of an explicitly selected body."""
        _, local_velocity = self.body_velocities(body_id)
        return pitch_roll_wxyz(self.xquat[:, body_id]), local_velocity

    def physical(self):
        """Compatibility with the original angles + local spatial velocity API."""
        return self.body_physical(self.base)

    def truth(self):
        """Diagnostic GPU truth; policy input must continue through sensor sampling."""
        world_velocity, body_velocity = self.root_velocities()
        return {"position": self.xpos[:, self.base], "quaternion_wxyz": self.xquat[:, self.base],
                "pitch_roll": pitch_roll_wxyz(self.xquat[:, self.base]),
                "world_velocity": world_velocity, "body_velocity": body_velocity}
