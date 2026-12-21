"""Declarative robot specification decoupling kinematics, sensors, and backends from hardcoded CAD paths.

A new five-bar wheel-legged robot can be plugged in by supplying its asset directory
(URDF, meshes, loop_constraints.json) and a small JSON profile like `configs/wheelleg/robot.json`,
without modifying kinematics, sensor, controller, or simulator code.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from omniloco import REPO_ROOT

DEFAULT_ROBOT_CONFIG = REPO_ROOT / "configs" / "wheelleg" / "robot.json"


@dataclass(frozen=True)
class RobotSpec:
    """Single source of truth for a five-bar wheel-legged robot model."""

    name: str
    asset_root: Path
    urdf_relpath: str
    loop_constraints_relpath: str
    model_info_relpath: str | None
    root_body: str
    wheel_bodies: tuple[str, str]
    active_joints: tuple[str, ...]
    passive_joints: tuple[str, ...]
    wheel_forward_signs: tuple[float, float]
    hip_zero_offsets_rad: tuple[float, float]
    hip_phi1_indices: tuple[int, int]
    hip_phi4_indices: tuple[int, int]
    sensor_leg_angle_signs: tuple[float, float]
    upper_m: float
    lower_m: float
    hip_span_m: float
    hip_down_m: float
    wheel_radius_m: float
    wheel_width_m: float
    wheel_track_m: float
    leg_length_range_m: tuple[float, float]
    total_mass_kg: float
    default_support_force_n: float
    hip_peak_nm: float
    hip_continuous_nm: float
    hip_peak_duration_s: float
    wheel_peak_nm: float

    @property
    def urdf_path(self) -> Path:
        return self.asset_root / self.urdf_relpath

    @property
    def meshes_dir(self) -> Path:
        return self.asset_root / "meshes"

    @property
    def loop_constraints_path(self) -> Path:
        return self.asset_root / self.loop_constraints_relpath

    @property
    def model_info_path(self) -> Path | None:
        if not self.model_info_relpath:
            return None
        return self.asset_root / self.model_info_relpath

    @property
    def hip_joints(self) -> tuple[str, ...]:
        return self.active_joints[:4]

    @property
    def wheel_joints(self) -> tuple[str, ...]:
        return self.active_joints[4:]

    @property
    def num_actions(self) -> int:
        return len(self.active_joints)

    @property
    def action_torque_limits(self) -> tuple[float, ...]:
        return (self.hip_peak_nm,) * len(self.hip_joints) + (
            self.wheel_peak_nm,
        ) * len(self.wheel_joints)

    def load_loop_metadata(self) -> dict:
        return json.loads(self.loop_constraints_path.read_text())

    def asset_fingerprint(self) -> str:
        """Hash active robot assets with normalized line endings across platforms."""
        digest = hashlib.sha256()
        info_path = self.model_info_path
        if info_path is not None and info_path.is_file():
            info = json.loads(info_path.read_text())
            for name in sorted(info["files"]):
                rel = Path(name)
                candidate = self.asset_root / rel
                if not candidate.is_file():
                    try:
                        rel_from_assets = rel.relative_to("assets/wheelleg")
                        candidate = self.asset_root / rel_from_assets
                    except ValueError:
                        candidate = REPO_ROOT / rel
                digest.update(name.encode())
                digest.update(candidate.read_bytes().replace(b"\r\n", b"\n"))
            return digest.hexdigest()

        for path in sorted((self.urdf_path, self.loop_constraints_path)):
            digest.update(path.name.encode())
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        return digest.hexdigest()

    @classmethod
    def from_asset_dir(
        cls,
        asset_root: Path | str,
        *,
        name: str | None = None,
        loop_constraints: str = "loop_constraints.json",
        model_info: str | None = "model_info.json",
        wheel_bodies: tuple[str, str] = ("L_lun", "R_lun"),
        wheel_forward_signs: tuple[float, float] = (-1.0, 1.0),
        hip_zero_offsets_rad: tuple[float, float] = (3 * math.pi / 4, math.pi / 4),
        hip_phi1_indices: tuple[int, int] = (0, 3),
        hip_phi4_indices: tuple[int, int] = (1, 2),
        sensor_leg_angle_signs: tuple[float, float] = (1.0, -1.0),
    ) -> RobotSpec:
        root = Path(asset_root)
        if not root.is_absolute():
            root = (REPO_ROOT / root).resolve()
        metadata_path = root / loop_constraints
        metadata = json.loads(metadata_path.read_text())
        cad = metadata["cad_geometry"]
        sides = cad["sides"]
        actuators = metadata["actuator_limits"]

        upper_m = sum(sum(s["upper_m"]) for s in sides.values()) / (2 * len(sides))
        lower_m = sum(sum(s["lower_m"]) for s in sides.values()) / (2 * len(sides))
        hip_span_m = sum(s["hip_span_m"] for s in sides.values()) / len(sides)
        hip_down_m = sum(s["hip4_down_m"] for s in sides.values()) / len(sides)

        urdf_rel = metadata["urdf"]
        urdf_root = ET.parse(root / urdf_rel).getroot()
        link_masses = {
            link.get("name"): float(link.find("inertial/mass").get("value"))
            for link in urdf_root.findall("link")
            if link.find("inertial/mass") is not None
        }
        total_mass = sum(link_masses.values())
        wheel_mass = sum(link_masses.get(body, 0.0) for body in wheel_bodies)
        support_force = (total_mass - wheel_mass) * 9.81 / 2.0

        info_rel = model_info if model_info and (root / model_info).is_file() else None
        min_len, max_len = cad["recommended_validation_command_range_m"]

        return cls(
            name=name or root.name,
            asset_root=root,
            urdf_relpath=urdf_rel,
            loop_constraints_relpath=loop_constraints,
            model_info_relpath=info_rel,
            root_body=metadata.get("root_body", "base_link"),
            wheel_bodies=(str(wheel_bodies[0]), str(wheel_bodies[1])),
            active_joints=tuple(metadata["active_joints"]),
            passive_joints=tuple(metadata.get("passive_joints", ())),
            wheel_forward_signs=(
                float(wheel_forward_signs[0]),
                float(wheel_forward_signs[1]),
            ),
            hip_zero_offsets_rad=(
                float(hip_zero_offsets_rad[0]),
                float(hip_zero_offsets_rad[1]),
            ),
            hip_phi1_indices=(int(hip_phi1_indices[0]), int(hip_phi1_indices[1])),
            hip_phi4_indices=(int(hip_phi4_indices[0]), int(hip_phi4_indices[1])),
            sensor_leg_angle_signs=(
                float(sensor_leg_angle_signs[0]),
                float(sensor_leg_angle_signs[1]),
            ),
            upper_m=float(upper_m),
            lower_m=float(lower_m),
            hip_span_m=float(hip_span_m),
            hip_down_m=float(hip_down_m),
            wheel_radius_m=float(cad["tire_radius_m"]),
            wheel_width_m=float(cad["tire_width_m"]),
            wheel_track_m=float(cad["wheel_track_m"]),
            leg_length_range_m=(float(min_len), float(max_len)),
            total_mass_kg=float(total_mass),
            default_support_force_n=float(support_force),
            hip_peak_nm=float(actuators["hip_peak_nm"]),
            hip_continuous_nm=float(actuators["hip_continuous_nm"]),
            hip_peak_duration_s=float(actuators["hip_peak_duration_s"]),
            wheel_peak_nm=float(actuators["wheel_peak_nm"]),
        )

    @classmethod
    def from_config(cls, source: Path | str | dict) -> RobotSpec:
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

        indices = data.get("hip_left_right_indices", {})
        return cls.from_asset_dir(
            asset_root,
            name=data.get("name"),
            loop_constraints=data.get("loop_constraints", "loop_constraints.json"),
            model_info=data.get("model_info", "model_info.json"),
            wheel_bodies=tuple(data.get("wheel_bodies", ("L_lun", "R_lun"))),
            wheel_forward_signs=tuple(data.get("wheel_forward_signs", (-1.0, 1.0))),
            hip_zero_offsets_rad=tuple(
                data.get("hip_zero_offsets_rad", (3 * math.pi / 4, math.pi / 4))
            ),
            hip_phi1_indices=tuple(indices.get("phi1", (0, 3))),
            hip_phi4_indices=tuple(indices.get("phi4", (1, 2))),
            sensor_leg_angle_signs=tuple(
                data.get("sensor_leg_angle_signs", (1.0, -1.0))
            ),
        )


@lru_cache(maxsize=1)
def default_robot_spec() -> RobotSpec:
    """Return the cached default repository CAD wheel-leg robot specification."""
    if DEFAULT_ROBOT_CONFIG.is_file():
        return RobotSpec.from_config(DEFAULT_ROBOT_CONFIG)
    return RobotSpec.from_asset_dir(REPO_ROOT / "assets" / "wheelleg")


def resolve_robot_spec(robot: RobotSpec | Path | str | dict | None = None) -> RobotSpec:
    """Accept a RobotSpec, config path, inline dict, or None (default robot)."""
    if robot is None:
        return default_robot_spec()
    if isinstance(robot, RobotSpec):
        return robot
    if isinstance(robot, dict):
        return RobotSpec.from_config(robot)
    path = Path(robot)
    if not path.is_absolute():
        named = REPO_ROOT / "configs" / path / "robot.json"
        if named.is_file():
            return RobotSpec.from_config(named)
        path = REPO_ROOT / path
    if path.is_dir():
        return RobotSpec.from_asset_dir(path)
    return RobotSpec.from_config(path)
