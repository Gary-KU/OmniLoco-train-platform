"""Declarative specification for arbitrary articulated robots (quadrupeds, wheel-quadrupeds, etc.).

Any open-chain articulated robot (e.g. 12-DOF Unitree Go2 / A1 / Lite3 / MIT Mini Cheetah
or 16-DOF wheel-quadruped) can be plugged in via a JSON profile (`configs/<name>/robot.json`)
and its MJCF (`.xml`) or URDF (`.urdf`) model without modifying environment, PPO, or C99 export code.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from wheelleg import REPO_ROOT

DEFAULT_QUADRUPED_CONFIG = REPO_ROOT / "configs" / "quadruped" / "robot.json"


@dataclass(frozen=True)
class ArticulatedRobotSpec:
    """Single source of truth for an N-DOF articulated robot model."""

    name: str
    morphology: str
    asset_root: Path
    model_relpath: str
    root_body: str
    active_joints: tuple[str, ...]
    foot_bodies: tuple[str, ...]
    default_joint_pos: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    action_scale: tuple[float, ...]
    torque_limits_nm: tuple[float, ...]
    nominal_base_height_m: float
    mirror_joint_perm: tuple[int, ...]
    mirror_joint_sign: tuple[float, ...]
    hip_abduction_indices: tuple[int, ...] = ()
    wheel_joint_indices: tuple[int, ...] = ()
    foot_radius_m: float = 0.022
    total_mass_kg: float | None = None

    def __post_init__(self):
        n = len(self.active_joints)
        if n < 1:
            raise ValueError("ArticulatedRobotSpec requires at least one active joint")
        for field_name in (
            "default_joint_pos", "kp", "kd", "action_scale", "torque_limits_nm",
            "mirror_joint_perm", "mirror_joint_sign",
        ):
            val = getattr(self, field_name)
            if len(val) != n:
                raise ValueError(f"{field_name} length ({len(val)}) must match active_joints ({n})")
        # Verify mirror permutation + sign forms an exact involution: M(M(x)) == x.
        perm = self.mirror_joint_perm
        sign = self.mirror_joint_sign
        if sorted(perm) != list(range(n)):
            raise ValueError("mirror_joint_perm must be a valid permutation of 0..N-1")
        for i in range(n):
            j = perm[i]
            if perm[j] != i:
                raise ValueError(f"mirror_joint_perm is not an involution at index {i}->{j}->{perm[j]}")
            if abs(sign[i] * sign[j] - 1.0) > 1e-6:
                raise ValueError(f"mirror_joint_sign is not an involution at pair ({i}, {j})")

    @property
    def model_path(self) -> Path:
        return self.asset_root / self.model_relpath

    @property
    def num_actions(self) -> int:
        return len(self.active_joints)

    @property
    def num_feet(self) -> int:
        return len(self.foot_bodies)

    def asset_fingerprint(self) -> str:
        digest = hashlib.sha256()
        p = self.model_path
        digest.update(p.name.encode())
        digest.update(p.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(json.dumps(list(self.active_joints)).encode())
        return digest.hexdigest()

    @classmethod
    def from_config(cls, source: Path | str | dict) -> ArticulatedRobotSpec:
        if isinstance(source, dict):
            data = source
            base_dir = REPO_ROOT
        else:
            path = Path(source)
            if not path.is_absolute():
                path = (REPO_ROOT / path).resolve()
            data = json.loads(path.read_text())
            base_dir = REPO_ROOT

        asset_root = Path(data["asset_root"])
        if not asset_root.is_absolute():
            asset_root = (base_dir / asset_root).resolve()

        joints = tuple(str(j) for j in data["active_joints"])
        n = len(joints)

        def _expand(key: str, default=None) -> tuple[float, ...]:
            v = data.get(key, default)
            if isinstance(v, (int, float)):
                return tuple(float(v) for _ in range(n))
            return tuple(float(x) for x in v)

        return cls(
            name=str(data.get("name", asset_root.name)),
            morphology=str(data.get("morphology", "quadruped")),
            asset_root=asset_root,
            model_relpath=str(data["model"]),
            root_body=str(data.get("root_body", "trunk")),
            active_joints=joints,
            foot_bodies=tuple(str(b) for b in data.get("foot_bodies", ())),
            default_joint_pos=_expand("default_joint_pos"),
            kp=_expand("kp"),
            kd=_expand("kd"),
            action_scale=_expand("action_scale", 0.25),
            torque_limits_nm=_expand("torque_limits_nm"),
            nominal_base_height_m=float(data.get("nominal_base_height_m", 0.30)),
            mirror_joint_perm=tuple(int(x) for x in data["mirror_joint_perm"]),
            mirror_joint_sign=tuple(float(x) for x in data["mirror_joint_sign"]),
            hip_abduction_indices=tuple(int(x) for x in data.get("hip_abduction_indices", ())),
            wheel_joint_indices=tuple(int(x) for x in data.get("wheel_joint_indices", ())),
            foot_radius_m=float(data.get("foot_radius_m", 0.022)),
            total_mass_kg=float(data["total_mass_kg"]) if data.get("total_mass_kg") is not None else None,
        )


def resolve_articulated_spec(robot: ArticulatedRobotSpec | Path | str | dict | None = None) -> ArticulatedRobotSpec:
    """Resolve an ArticulatedRobotSpec from an object, config name, file path, or dict."""
    if robot is None:
        return ArticulatedRobotSpec.from_config(DEFAULT_QUADRUPED_CONFIG)
    if isinstance(robot, ArticulatedRobotSpec):
        return robot
    if isinstance(robot, dict):
        return ArticulatedRobotSpec.from_config(robot)
    path = Path(robot)
    if not path.is_absolute():
        named = REPO_ROOT / "configs" / path / "robot.json"
        if named.is_file():
            return ArticulatedRobotSpec.from_config(named)
        path = REPO_ROOT / path
    return ArticulatedRobotSpec.from_config(path)
