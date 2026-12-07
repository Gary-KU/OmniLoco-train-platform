"""可选腿长课程的完整 URDF 姿态；不创建仿真或提供支撑力矩。"""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .geometry import UPPER, LOWER, HIP_SPAN, HIP_DOWN, MIN_LENGTH, MAX_LENGTH


def symmetric_joint_positions(length):
    """Return all ten joint angles on the same assembly branch as kinematics.py."""
    if not math.isfinite(length) or not MIN_LENGTH <= length <= MAX_LENGTH:
        raise ValueError(
            "Initial leg length must be in [{},{}] m".format(MIN_LENGTH, MAX_LENGTH)
        )
    x, y = HIP_SPAN / 2, length + HIP_DOWN / 2
    d1, d4 = math.hypot(x, y), math.hypot(x, y - HIP_DOWN)
    phi1 = math.atan2(y, x) + math.acos(
        (d1 * d1 + UPPER**2 - LOWER**2) / (2 * d1 * UPPER)
    )
    phi4 = math.atan2(y - HIP_DOWN, -x) - math.acos(
        (d4 * d4 + UPPER**2 - LOWER**2) / (2 * d4 * UPPER)
    )

    def lower_angles(p1, p4):
        bx, by = UPPER * math.cos(p1), UPPER * math.sin(p1)
        dx, dy = HIP_SPAN + UPPER * math.cos(p4), HIP_DOWN + UPPER * math.sin(p4)
        ux, uy = dx - bx, dy - by
        d = math.hypot(ux, uy)
        h = math.sqrt(LOWER**2 - d * d / 4)
        cx, cy = (bx + dx) / 2 - h * uy / d, (by + dy) / 2 + h * ux / d
        return math.atan2(cy - by, cx - bx) - p1, math.atan2(cy - dy, cx - dx) - p4

    initial = lower_angles(3 * math.pi / 4, math.pi / 4)
    current = lower_angles(phi1, phi4)
    q1, q4 = phi1 - 3 * math.pi / 4, phi4 - math.pi / 4
    k1, k4 = current[0] - initial[0], current[1] - initial[1]
    return {
        "L_F_Joint1": q1,
        "L_H_Joint1": q4,
        "R_F_Joint1": q4,
        "R_H_Joint1": q1,
        "L_F_Joint2": k1,
        "L_H_Joint2": k4,
        "R_F_Joint2": k4,
        "R_H_Joint2": k1,
        "L_lun_Joint": 0.0,
        "R_lun_Joint": 0.0,
    }


def _axis_rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        raise ValueError("Joint axis must be nonzero")
    x, y, z = axis / norm
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (
        np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross.dot(cross)
    )


def _origin(element):
    transform = np.eye(4)
    if element is not None:
        transform[:3, 3] = [
            float(value) for value in element.get("xyz", "0 0 0").split()
        ]
        r, p, y = [float(value) for value in element.get("rpy", "0 0 0").split()]
        transform[:3, :3] = (
            _axis_rotation([0, 0, 1], y)
            .dot(_axis_rotation([0, 1, 0], p))
            .dot(_axis_rotation([1, 0, 0], r))
        )
    return transform


def _quaternion_rotation(values):
    x, y, z, w = np.asarray(values, dtype=float) / np.linalg.norm(values)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def make_initial_pose(
    urdf_path, metadata, length, clearance=0.001, balance_initial_com=False,
    joint_positions_override=None,
):
    """Compute closed-chain joint angles and root height from collision vertices.

    Returned rigid transforms are relative to root translation and include its
    configured rotation. The SDK must still perform real FK before caching the
    environment's reset states; this function never fabricates that cache.
    """
    if not math.isfinite(clearance) or clearance <= 0:
        raise ValueError("Initial ground clearance must be positive")
    path = Path(urdf_path)
    robot = ET.parse(str(path)).getroot()
    joints = symmetric_joint_positions(length)
    if joint_positions_override is not None:
        if set(joint_positions_override) != set(joints) or not all(
                math.isfinite(v) for v in joint_positions_override.values()):
            raise ValueError("A full finite ten-joint initial pose is required")
        joints = dict(joint_positions_override)
    root_pose = metadata.get("default_root_pose", {})
    quaternion = root_pose.get("quat_xyzw", [0.0, 0.0, 0.0, 1.0])
    if (
        len(quaternion) != 4
        or not np.isfinite(quaternion).all()
        or np.linalg.norm(quaternion) < 1e-12
    ):
        raise ValueError("Root quaternion must be finite and nonzero")
    root_transform = np.eye(4)
    root_transform[:3, :3] = _quaternion_rotation(quaternion)
    transforms = {metadata["root_body"]: root_transform}
    pending = list(robot.findall("joint"))
    while pending:
        progressed = False
        for joint in pending[:]:
            parent = joint.find("parent").get("link")
            if parent not in transforms:
                continue
            name, kind = joint.get("name"), joint.get("type")
            angle = joints.get(name, 0.0)
            limit = joint.find("limit")
            if (
                kind == "revolute"
                and not float(limit.get("lower")) - 1e-6
                <= angle
                <= float(limit.get("upper")) + 1e-6
            ):
                raise ValueError("Initial pose violates the limit of {}".format(name))
            motion = np.eye(4)
            if kind in ("revolute", "continuous"):
                axis = [float(value) for value in joint.find("axis").get("xyz").split()]
                motion[:3, :3] = _axis_rotation(axis, angle)
            elif kind != "fixed":
                raise ValueError("Unsupported initial-pose joint type: {}".format(kind))
            transforms[joint.find("child").get("link")] = (
                transforms[parent].dot(_origin(joint.find("origin"))).dot(motion)
            )
            pending.remove(joint)
            progressed = True
        if not progressed:
            raise ValueError("URDF joint tree is disconnected")
    balance_info = None
    if balance_initial_com:
        # 仅选择初始平衡姿态；后续自由动力学不施加固定姿态或额外支撑。
        mass = 0.0
        weighted_com = np.zeros(3)
        for link in robot.findall("link"):
            inertial = link.find("inertial")
            value = float(inertial.find("mass").get("value"))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "COM-balanced reset requires positive finite link masses"
                )
            weighted_com += (
                value
                * (transforms[link.get("name")].dot(_origin(inertial.find("origin"))))[
                    :3, 3
                ]
            )
            mass += value
        axle = 0.5 * (transforms["L_lun"][:3, 3] + transforms["R_lun"][:3, 3])
        delta = weighted_com / mass - axle
        yaw = math.atan2(root_transform[1, 0], root_transform[0, 0])
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        angle = -math.atan2(float(delta.dot(forward)), float(delta[2]))
        if not math.isfinite(angle) or abs(angle) > 0.35:
            raise ValueError("COM-balanced reset requires a near-upright initial pose")
        correction = np.r_[left * math.sin(angle / 2), math.cos(angle / 2)]
        original = np.asarray(quaternion, dtype=float)
        original /= np.linalg.norm(original)
        quaternion = np.r_[
            correction[3] * original[:3]
            + original[3] * correction[:3]
            + np.cross(correction[:3], original[:3]),
            correction[3] * original[3] - correction[:3].dot(original[:3]),
        ]
        rotation = np.eye(4)
        rotation[:3, :3] = _quaternion_rotation(correction)
        transforms = {name: rotation.dot(value) for name, value in transforms.items()}
        corrected = rotation[:3, :3].dot(delta)
        balance_info = dict(
            total_mass_kg=mass,
            pitch_correction_rad=angle,
            com_relative_axle_before_m=delta.tolist(),
            com_relative_axle_after_m=corrected.tolist(),
            note="Initial pose only; no root locking or runtime support force",
        )
    lowest = {}
    for link in robot.findall("link"):
        body = link.get("name")
        values = []
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                raise ValueError(
                    "Initial pose currently requires mesh collision geometry"
                )
            mesh_path = path.parent / mesh.get("filename")
            vertices = []
            with mesh_path.open() as stream:
                for line in stream:
                    if line.startswith("v "):
                        vertices.append([float(value) for value in line.split()[1:4]])
            if not vertices:
                raise ValueError("Collision mesh has no vertices: {}".format(mesh_path))
            scale = np.array(
                [float(value) for value in mesh.get("scale", "1 1 1").split()]
            )
            transform = transforms[body].dot(_origin(collision.find("origin")))
            points = np.asarray(vertices) * scale
            values.append(
                float(np.min(points.dot(transform[:3, :3].T)[:, 2] + transform[2, 3]))
            )
        if values:
            lowest[body] = min(values)
    wheel_lowest = min(lowest[name] for name in ("L_lun", "R_lun"))
    root_position = list(root_pose.get("pos", [0.0, 0.0, 0.25]))
    root_position[2] = clearance - wheel_lowest
    world_lowest = {name: value + root_position[2] for name, value in lowest.items()}
    if min(world_lowest.values()) < -1e-6:
        raise ValueError(
            "Initial pose places a nonwheel collision mesh below the floor"
        )
    gaps = {}
    axis_errors = {}
    for constraint in metadata["constraints"]:

        def endpoint(body_key, point_key):
            return transforms[constraint[body_key]].dot(
                np.r_[constraint[point_key], 1.0]
            )[:3]

        gaps[constraint["name"]] = float(
            np.linalg.norm(
                endpoint("body0", "local_pos0") - endpoint("body1", "local_pos1")
            )
        )
        axis0 = transforms[constraint["body0"]][:3, :3].dot(constraint["local_axis0"])
        axis1 = transforms[constraint["body1"]][:3, :3].dot(constraint["local_axis1"])
        axis_errors[constraint["name"]] = float(
            np.arccos(np.clip(abs(np.dot(axis0, axis1)), 0.0, 1.0))
        )
    if max(gaps.values()) > 0.0001:
        raise ValueError("Initial closed-chain anchors disagree by more than 0.1mm")
    return {
        "com_balance": balance_info,
        "joint_positions": joints,
        "root_position": root_position,
        "root_quaternion_xyzw": [float(value) for value in quaternion],
        "collision_clearance_m": clearance,
        "minimum_collision_height_m_by_body": world_lowest,
        "closure_axis_error_rad_by_constraint": axis_errors,
        "closure_error_m_by_constraint": gaps,
    }
