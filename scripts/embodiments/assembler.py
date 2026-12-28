"""Pure-Python URDF auto-assembler for non-code-deploy G1-D embodiment iterations.

Supports three hardware drop-in workflows inside a Slurm embodiment workspace
(e.g. `<store_root>/<id>/workspace/`):

1. `single_hand`: Only one dexterous hand URDF (+ meshes) is provided. Automatically
   detects its side, mirrors the URDF and STL/OBJ meshes across the XZ plane (y -> -y)
   for the opposite arm (when `mount_sides == "both"`), and mounts both hands onto
   G1-D's `left_wrist_yaw_link` and `right_wrist_yaw_link`.
2. `dual_hand`: Separate left and right hand URDFs (+ meshes) are provided and mounted
   onto G1-D's left and right wrists.
3. `full_robot`: A pre-assembled full-robot URDF (e.g. G1-D + hands) is provided;
   meshes are gathered, hand/arm joints are extracted, and runtime configs + contracts
   are generated automatically.

CPU-only (stdlib + numpy + pyyaml), safe to run on any CPU host,
compute nodes, or local dev machines without Isaac Sim.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import time
import xml.etree.ElementTree as ET

try:
    import numpy as np
except ImportError:  # bare system Python on Slurm login/compute nodes without numpy
    np = None  # type: ignore[assignment]
import yaml

ROOT = Path(__file__).resolve().parents[2]

G1D_ARM_SUFFIXES = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
    "wrist_pitch_joint",
    "wrist_yaw_joint",
)

G1D_DEFAULT_HEAD_CAMERAS = [
    {
        "link": "head_link",
        "name": "cam_head",
        "type": "g1d_head",
        "mesh": "pinhole",
        "pos": [0.0442, 0.0296, 0.4900],
        "ori": [0.6593, 0.2557, -0.2557, -0.6593],
    },
    {
        "link": "head_link",
        "name": "cam_head_right",
        "type": "g1d_head",
        "mesh": "pinhole",
        "pos": [0.0442, -0.0300, 0.4900],
        "ori": [0.6593, 0.2557, -0.2557, -0.6593],
    },
]

# Preset wrist mount poses on G1-D `{side}_wrist_yaw_link`.
# Left xyz has +y; right xyz automatically mirrors y -> -y unless explicitly overridden.
MOUNT_PRESETS: dict[str, dict] = {
    "generic": {
        "left": {"xyz": [0.0415, 0.003, 0.0], "rpy": [0.0, -math.pi / 2, 0.0]},
        "right": {"xyz": [0.0415, -0.003, 0.0], "rpy": [0.0, -math.pi / 2, 0.0]},
        "actuator": {"type": "implicit", "stiffness": 10.0, "damping": 0.5},
        "tactile_suffixes": ["_tip", "_fingertip", "_distal", "_elastomer", "_tip_sensor_frame"],
    },
    "wuji": {
        "left": {"xyz": [0.0545, 0.003, 0.0], "rpy": [0.0, -math.pi / 2, 0.0]},
        "right": {"xyz": [0.0545, -0.003, 0.0], "rpy": [0.0, -math.pi / 2, 0.0]},
        "actuator": {"type": "implicit", "stiffness": 10.0, "damping": 0.5},
        "tactile_suffixes": ["_tip_sensor_frame", "_distal"],
    },
    "sharpa": {
        "left": {"xyz": [0.0415, 0.003, 0.0], "rpy": [-math.pi / 2, 0.0, -math.pi / 2]},
        "right": {"xyz": [0.0415, -0.003, 0.0], "rpy": [math.pi / 2, 0.0, math.pi / 2]},
        "actuator": {"type": "ideal_pd", "stiffness": 15.0, "damping": 0.8},
        "tactile_suffixes": ["_elastomer", "_DP"],
    },
    "sharpa_w01_se": {
        "left": {"xyz": [0.0495, 0.003, 0.0], "rpy": [-math.pi / 2, 0.0, -math.pi / 2]},
        "right": {"xyz": [0.0495, -0.003, 0.0], "rpy": [math.pi / 2, 0.0, math.pi / 2]},
        "actuator": {"type": "ideal_pd", "stiffness": 15.0, "damping": 0.8},
        "tactile_suffixes": ["_elastomer", "_DP"],
    },
    "inspire": {
        "left": {
            "xyz": [0.1524559088945389, -0.10881005463004112, -0.008326747454702842],
            "rpy": [0.0, math.pi / 2, 0.0],
        },
        "right": {
            "xyz": [0.1524559088945389, 0.10881005463004112, -0.008326747454702842],
            "rpy": [0.0, math.pi / 2, 0.0],
        },
        "actuator": {"type": "implicit", "stiffness": 12.0, "damping": 0.5},
        "tactile_suffixes": ["_tip", "_distal"],
    },
}

LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"
_STL_DTYPE = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]) if np is not None else None

_LEFT_TOKEN = re.compile(r"(?:^|(?<=_)|(?<=-))left(?:$|(?=_)|(?=-))", re.IGNORECASE)
_RIGHT_TOKEN = re.compile(r"(?:^|(?<=_)|(?<=-))right(?:$|(?=_)|(?=-))", re.IGNORECASE)
_L_PREFIX = re.compile(r"^l(?=[_-])", re.IGNORECASE)
_R_PREFIX = re.compile(r"^r(?=[_-])", re.IGNORECASE)
_L_SUFFIX = re.compile(r"(?<=[_-])l$", re.IGNORECASE)
_R_SUFFIX = re.compile(r"(?<=[_-])r$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def is_lfs_pointer(path: Path) -> bool:
    try:
        if path.stat().st_size > 1024:
            return False
        return path.read_bytes().startswith(LFS_PREFIX)
    except OSError:
        return False


def _vec(text: str | None, default: tuple[float, ...] = (0.0, 0.0, 0.0)) -> list[float]:
    if not text:
        return [float(x) for x in default]
    return [float(x) for x in text.split()]


def _fmt_vec(values) -> str:
    return " ".join(f"{float(v):.8g}" for v in values)


def _mat_eye(n: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def _cross3(a, b) -> tuple[float, float, float]:
    return (
        float(a[1]) * float(b[2]) - float(a[2]) * float(b[1]),
        float(a[2]) * float(b[0]) - float(a[0]) * float(b[2]),
        float(a[0]) * float(b[1]) - float(a[1]) * float(b[0]),
    )


def _rotation(axis, angle: float) -> list[list[float]]:
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-12:
        return _mat_eye(3)
    x, y, z = ax / norm, ay / norm, az / norm
    s, c = math.sin(angle), math.cos(angle)
    t = 1.0 - c
    return [
        [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
        [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
        [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
    ]


def _origin_matrix(elem: ET.Element | None) -> list[list[float]]:
    m = _mat_eye(4)
    if elem is None:
        return m
    r, p, y = _vec(elem.get("rpy"))
    rot = _mat_mul(_mat_mul(_rotation((0, 0, 1), y), _rotation((0, 1, 0), p)), _rotation((1, 0, 0), r))
    tx, ty, tz = _vec(elem.get("xyz"))
    for i in range(3):
        m[i][0], m[i][1], m[i][2] = rot[i]
    m[0][3], m[1][3], m[2][3] = tx, ty, tz
    return m


def compute_fk(robot_root: ET.Element, joint_values: dict[str, float] | None = None) -> dict[str, object]:
    """Pure-Python forward kinematics for URDF tree validation (single root, acyclic, connected)."""
    supplied = joint_values or {}
    joints = {j.get("name"): j for j in robot_root.findall("joint")}
    values: dict[str, float] = {}

    def joint_q(name: str, active: tuple[str, ...] = ()) -> float:
        if name in active:
            raise ValueError(f"Mimic joint cycle involving {name}")
        if name in values:
            return values[name]
        mimic = joints[name].find("mimic")
        if mimic is not None:
            ref = mimic.get("joint")
            if ref not in joints:
                raise ValueError(f"Mimic joint {name} references missing joint {ref}")
            val = joint_q(ref, (*active, name)) * float(mimic.get("multiplier", "1")) + float(mimic.get("offset", "0"))
        else:
            val = float(supplied.get(name, 0.0))
        values[name] = val
        return val

    links = [link.get("name") for link in robot_root.findall("link")]
    if len(links) != len(set(links)):
        dups = sorted({n for n in links if links.count(n) > 1})
        raise ValueError(f"Duplicate link names in URDF: {dups[:10]}")
    children = {j.find("child").get("link") for j in joints.values()}
    roots = set(links) - children
    if len(roots) != 1:
        raise ValueError(f"URDF must have exactly 1 root link, found {len(roots)}: {sorted(roots)[:5]}")
    transforms: dict[str, list[list[float]]] = {roots.pop(): _mat_eye(4)}
    pending = list(joints.values())
    while pending:
        progressed = False
        for j in list(pending):
            parent = j.find("parent").get("link")
            child = j.find("child").get("link")
            if parent not in transforms:
                continue
            if child in transforms:
                raise ValueError(f"URDF has multiple parents or cycle at link {child}")
            motion = _mat_eye(4)
            kind = j.get("type", "fixed")
            if kind != "fixed":
                axis_el = j.find("axis")
                axis = _vec(axis_el.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0))
                q = joint_q(j.get("name"))
                if kind == "prismatic":
                    motion[0][3], motion[1][3], motion[2][3] = axis[0] * q, axis[1] * q, axis[2] * q
                elif kind in ("revolute", "continuous"):
                    rot = _rotation(axis, q)
                    for i in range(3):
                        motion[i][0], motion[i][1], motion[i][2] = rot[i]
                else:
                    raise ValueError(f"Unsupported joint type {kind!r} on {j.get('name')}")
            transforms[child] = _mat_mul(_mat_mul(transforms[parent], _origin_matrix(j.find("origin"))), motion)
            pending.remove(j)
            progressed = True
        if not progressed:
            remaining = [j.get("name") for j in pending[:10]]
            raise ValueError(f"Disconnected joint tree in URDF: {remaining}")
    if np is not None:
        return {k: np.array(v, dtype=float) for k, v in transforms.items()}
    return transforms


def mirror_xyz(xyz) -> list[float]:
    return [float(xyz[0]), -float(xyz[1]), float(xyz[2])]


def mirror_rpy(rpy) -> list[float]:
    """Mirror ZYX Euler (roll, pitch, yaw) across XZ (y -> -y): M R_z(y) R_y(p) R_x(r) M = R_z(-y) R_y(p) R_x(-r)."""
    return [-float(rpy[0]), float(rpy[1]), -float(rpy[2])]


def mirror_stl_file(src: Path, dst: Path) -> None:
    """Mirror a binary or ASCII STL file across Y=0 (y -> -y) and flip triangle winding so normals stay outward."""
    data = src.read_bytes()
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Check exact binary STL size first (some binary STLs have "solid" in the 80-byte header).
    if len(data) >= 84:
        n_tris = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n_tris == len(data):
            header = data[:80]
            if np is not None and _STL_DTYPE is not None:
                arr = np.frombuffer(data[84:], dtype=_STL_DTYPE).copy()
                verts = arr["v"].reshape(-1, 3, 3)
                verts[:, :, 1] = -verts[:, :, 1]
                # Swap v1 and v2 to restore right-handed outward winding after reflection.
                verts[:, [1, 2], :] = verts[:, [2, 1], :]
                e1 = verts[:, 1] - verts[:, 0]
                e2 = verts[:, 2] - verts[:, 0]
                normals = np.cross(e1, e2)
                norms = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = np.divide(normals, np.where(norms > 1e-12, norms, 1.0))
                arr["n"] = normals.astype(np.float32)
                arr["v"] = verts.reshape(-1, 9)
                dst.write_bytes(header + struct.pack("<I", n_tris) + arr.tobytes())
                return
            out = bytearray(header)
            out.extend(struct.pack("<I", n_tris))
            tri_st = struct.Struct("<12fH")
            for idx in range(n_tris):
                _, _, _, x0, y0, z0, x1, y1, z1, x2, y2, z2, attr = tri_st.unpack_from(data, 84 + 50 * idx)
                v0 = (x0, -y0, z0)
                v1 = (x2, -y2, z2)
                v2 = (x1, -y1, z1)
                nx, ny, nz = _cross3(
                    (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]),
                    (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]),
                )
                norm = math.sqrt(nx * nx + ny * ny + nz * nz)
                if norm > 1e-12:
                    nx, ny, nz = nx / norm, ny / norm, nz / norm
                out.extend(tri_st.pack(nx, ny, nz, *v0, *v1, *v2, attr))
            dst.write_bytes(bytes(out))
            return

    # ASCII STL path.
    text = data.decode("utf-8", errors="replace")
    out_lines: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("facet normal"):
            facet_verts: list[tuple[float, float, float]] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("endfacet"):
                s = lines[i].strip()
                if s.startswith("vertex "):
                    parts = s.split()
                    if len(parts) >= 4:
                        facet_verts.append((float(parts[1]), -float(parts[2]), float(parts[3])))
                i += 1
            if len(facet_verts) == 3:
                v0, v1, v2 = facet_verts[0], facet_verts[2], facet_verts[1]
                nx, ny, nz = _cross3(
                    (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]),
                    (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]),
                )
                norm = math.sqrt(nx * nx + ny * ny + nz * nz)
                if norm > 1e-12:
                    nx, ny, nz = nx / norm, ny / norm, nz / norm
                out_lines.append(f"  facet normal {nx:.8g} {ny:.8g} {nz:.8g}")
                out_lines.append("    outer loop")
                for v in (v0, v1, v2):
                    out_lines.append(f"      vertex {v[0]:.8g} {v[1]:.8g} {v[2]:.8g}")
                out_lines.append("    endloop")
                out_lines.append("  endfacet")
        else:
            out_lines.append(line)
        i += 1
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def mirror_obj_file(src: Path, dst: Path) -> None:
    """Mirror a Wavefront OBJ file across Y=0 (y -> -y) and reverse face winding."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    out_lines: list[str] = []
    for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if s.startswith("v "):
            parts = s.split()
            if len(parts) >= 4:
                parts[2] = f"{-float(parts[2]):.8g}"
                out_lines.append(" ".join(parts))
                continue
        elif s.startswith("vn "):
            parts = s.split()
            if len(parts) >= 4:
                parts[2] = f"{-float(parts[2]):.8g}"
                out_lines.append(" ".join(parts))
                continue
        elif s.startswith("f "):
            parts = s.split()
            verts = parts[1:]
            if len(verts) >= 3:
                verts = [verts[0], *reversed(verts[1:])]
                out_lines.append("f " + " ".join(verts))
                continue
        out_lines.append(raw)
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def infer_side_from_text(text: str) -> str | None:
    """Guess whether a filename or link name denotes 'left', 'right', or None."""
    low = text.lower()
    has_left = bool(_LEFT_TOKEN.search(low) or _L_PREFIX.search(low) or _L_SUFFIX.search(low))
    has_right = bool(_RIGHT_TOKEN.search(low) or _R_PREFIX.search(low) or _R_SUFFIX.search(low))
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    return None


def infer_hand_side(urdf_path: Path, urdf_root: ET.Element) -> str | None:
    """Infer whether a hand URDF represents the left or right hand from filename and link/joint names."""
    by_name = infer_side_from_text(urdf_path.stem)
    if by_name:
        return by_name
    votes = {"left": 0, "right": 0}
    for el in [*urdf_root.findall("link"), *urdf_root.findall("joint")]:
        side = infer_side_from_text(el.get("name") or "")
        if side:
            votes[side] += 1
    if votes["left"] > votes["right"]:
        return "left"
    if votes["right"] > votes["left"]:
        return "right"
    return None


def _swap_side_name(name: str, src_side: str, dst_side: str) -> str:
    """Rename a link/joint/material from `src_side` to `dst_side`, or prefix with `dst_side_` if untagged."""
    if not name:
        return name
    if src_side == dst_side:
        return name
    if src_side == "left" and dst_side == "right":
        if _LEFT_TOKEN.search(name):
            return _LEFT_TOKEN.sub(
                lambda m: "RIGHT" if m.group(0).isupper() else ("Right" if m.group(0)[0].isupper() else "right"), name
            )
        if _L_PREFIX.search(name):
            return _L_PREFIX.sub(lambda m: "R" if m.group(0).isupper() else "r", name, count=1)
        if _L_SUFFIX.search(name):
            return _L_SUFFIX.sub(lambda m: "R" if m.group(0).isupper() else "r", name, count=1)
        if "Left" in name:
            return name.replace("Left", "Right")
    elif src_side == "right" and dst_side == "left":
        if _RIGHT_TOKEN.search(name):
            return _RIGHT_TOKEN.sub(
                lambda m: "LEFT" if m.group(0).isupper() else ("Left" if m.group(0)[0].isupper() else "left"), name
            )
        if _R_PREFIX.search(name):
            return _R_PREFIX.sub(lambda m: "L" if m.group(0).isupper() else "l", name, count=1)
        if _R_SUFFIX.search(name):
            return _R_SUFFIX.sub(lambda m: "L" if m.group(0).isupper() else "l", name, count=1)
        if "Right" in name:
            return name.replace("Right", "Left")
    return f"{dst_side}_{name}"


def namespace_hand_urdf(
    hand_root: ET.Element,
    side: str,
    *,
    forbidden_links: set[str],
    forbidden_joints: set[str],
    force_prefix: bool = False,
) -> ET.Element:
    """Return a copy of `hand_root` with all link/joint/material names guaranteed unique against forbidden sets."""
    out = copy.deepcopy(hand_root)
    link_map: dict[str, str] = {}
    joint_map: dict[str, str] = {}
    mat_map: dict[str, str] = {}
    for link in out.findall("link"):
        old = link.get("name") or ""
        new = f"{side}_{old}" if (force_prefix or old in forbidden_links) else old
        link_map[old] = new
        link.set("name", new)
    for joint in out.findall("joint"):
        old = joint.get("name") or ""
        new = f"{side}_{old}" if (force_prefix or old in forbidden_joints) else old
        joint_map[old] = new
        joint.set("name", new)
    for mat in out.findall("material"):
        old = mat.get("name") or ""
        if old:
            new = f"{side}_{old}" if force_prefix else old
            mat_map[old] = new
            mat.set("name", new)
    _apply_name_maps(out, link_map, joint_map, mat_map)
    return out


def _apply_name_maps(
    root: ET.Element, link_map: dict[str, str], joint_map: dict[str, str], mat_map: dict[str, str]
) -> None:
    for joint in root.findall("joint"):
        for tag in ("parent", "child"):
            el = joint.find(tag)
            if el is not None and el.get("link") in link_map:
                el.set("link", link_map[el.get("link")])
        mimic = joint.find("mimic")
        if mimic is not None and mimic.get("joint") in joint_map:
            mimic.set("joint", joint_map[mimic.get("joint")])
    for mat in root.findall(".//visual/material"):
        if mat.get("name") in mat_map:
            mat.set("name", mat_map[mat.get("name")])
    for gz in root.findall("gazebo"):
        if gz.get("reference") in link_map:
            gz.set("reference", link_map[gz.get("reference")])
    for tr in root.findall("transmission"):
        for tj in tr.findall("joint"):
            if tj.get("name") in joint_map:
                tj.set("name", joint_map[tj.get("name")])


def mirror_hand_urdf(hand_root: ET.Element, src_side: str, dst_side: str) -> ET.Element:
    """Return a physically consistent Y-mirrored copy of a hand URDF for the opposite arm.

    Reflection M = diag(1, -1, 1):
    - Origins: xyz -> (x, -y, z), rpy -> (-r, p, -yw)
    - Revolute/continuous axis (axial vector): (ax, ay, az) -> (-ax, ay, -az)
    - Prismatic axis (polar vector): (ax, ay, az) -> (ax, -ay, az)
    - Inertia I' = M I M: negate ixy and iyz; ixx, iyy, izz, ixz unchanged.
    """
    mirrored = copy.deepcopy(hand_root)
    link_map: dict[str, str] = {}
    joint_map: dict[str, str] = {}
    mat_map: dict[str, str] = {}

    for link in mirrored.findall("link"):
        old = link.get("name") or ""
        new = _swap_side_name(old, src_side, dst_side)
        if new == old:
            new = f"{dst_side}_{old}"
        link_map[old] = new
        link.set("name", new)
        for origin in (
            link.findall("./inertial/origin") + link.findall("./visual/origin") + link.findall("./collision/origin")
        ):
            if origin.get("xyz"):
                origin.set("xyz", _fmt_vec(mirror_xyz(_vec(origin.get("xyz")))))
            if origin.get("rpy"):
                origin.set("rpy", _fmt_vec(mirror_rpy(_vec(origin.get("rpy")))))
        inertia = link.find("./inertial/inertia")
        if inertia is not None:
            for key in ("ixy", "iyz"):
                if inertia.get(key) is not None:
                    inertia.set(key, f"{-float(inertia.get(key)):.8g}")

    for joint in mirrored.findall("joint"):
        old = joint.get("name") or ""
        new = _swap_side_name(old, src_side, dst_side)
        if new == old:
            new = f"{dst_side}_{old}"
        joint_map[old] = new
        joint.set("name", new)
        origin = joint.find("origin")
        if origin is not None:
            if origin.get("xyz"):
                origin.set("xyz", _fmt_vec(mirror_xyz(_vec(origin.get("xyz")))))
            if origin.get("rpy"):
                origin.set("rpy", _fmt_vec(mirror_rpy(_vec(origin.get("rpy")))))
        kind = joint.get("type", "fixed")
        axis = joint.find("axis")
        if kind == "prismatic":
            if axis is not None and axis.get("xyz"):
                ax, ay, az = _vec(axis.get("xyz"))
                axis.set("xyz", _fmt_vec((ax, -ay, az)))
        elif kind in ("revolute", "continuous"):
            if axis is not None and axis.get("xyz"):
                ax, ay, az = _vec(axis.get("xyz"))
                axis.set("xyz", _fmt_vec((-ax, ay, -az)))
            else:
                # URDF spec defaults omitted <axis> to (1, 0, 0); mirror axial vector to (-1, 0, 0).
                if axis is None:
                    axis = ET.SubElement(joint, "axis")
                axis.set("xyz", "-1 0 0")

    for mat in mirrored.findall("material"):
        old = mat.get("name") or ""
        if old:
            new = _swap_side_name(old, src_side, dst_side)
            if new == old:
                new = f"{dst_side}_{old}"
            mat_map[old] = new
            mat.set("name", new)

    _apply_name_maps(mirrored, link_map, joint_map, mat_map)
    return mirrored


def add_mobile_base(robot: ET.Element) -> None:
    """Mount the G1-D chassis on virtual planar joints (x, y, yaw) and drop wheel colliders, matching g1d_mobile."""
    existing_links = {link.get("name") for link in robot.findall("link")}
    if "base_world" in existing_links:
        return
    for link in robot.findall("link"):
        if (link.get("name") or "").endswith("Wheel_Link"):
            for collision in list(link.findall("collision")):
                link.remove(collision)
    for joint in robot.findall("joint"):
        if (joint.get("name") or "").endswith("Wheel_Joint"):
            joint.set("type", "fixed")
    inertial = (
        '<inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="0.01"/>'
        '<inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/></inertial>'
    )
    chain = [
        ("base_world", None),
        ("base_x_link", ("base_x_joint", "prismatic", "1 0 0")),
        ("base_y_link", ("base_y_joint", "prismatic", "0 1 0")),
        ("AGV_link", ("base_yaw_joint", "revolute", "0 0 1")),
    ]
    for i, (child, joint) in enumerate(chain):
        if child != "AGV_link":
            robot.insert(i, ET.fromstring(f'<link name="{child}">{inertial}</link>'))
        if joint:
            name, kind, axis = joint
            limit = 1000.0 if kind == "prismatic" else 10000.0
            robot.append(
                ET.fromstring(
                    f'<joint name="{name}" type="{kind}"><parent link="{chain[i - 1][0]}"/><child link="{child}"/>'
                    f'<origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="{axis}"/>'
                    f'<limit lower="{-limit}" upper="{limit}" effort="1e4" velocity="10"/></joint>'
                )
            )


def find_g1d_base_urdf(base_dir: Path | None = None) -> tuple[Path, list[Path]]:
    """Locate the G1-D base URDF and candidate directories containing real (non-LFS) G1-D meshes."""
    candidates: list[Path] = []
    if base_dir is not None:
        candidates.append(Path(base_dir))
    if env_dir := os.environ.get("OFW_G1D_BASE_DIR"):
        candidates.append(Path(env_dir))
    user = os.environ.get("USER") or ""
    if user:
        candidates.append(Path(f"/scratch/cache/assets/{user}/asset-tree/Assets/Robots/g1d"))
        candidates.append(Path(f"/scratch/tmp/{user}/asset-tree/Assets/Robots/g1d"))
    candidates.extend(
        [
            Path(os.environ.get("OFW_EMBODIMENT_BASE_G1D", "_base/g1d")),
            Path("/scratch/cache/assets/filler/asset-tree/Assets/Robots/g1d"),
            Path("/scratch/tmp/filler/asset-tree/Assets/Robots/g1d"),
            Path("/data/robodojo-assets/Assets/Robots/g1d"),
            Path("/shared/opt/robodojo/robodojo-assets/Assets/Robots/g1d"),
            Path.cwd() / "Assets/Robots/g1d",
            Path.cwd() / "real2sim/robot/g1d_v4",
            ROOT / "Assets/Robots/g1d",
            ROOT / "real2sim/robot/g1d_v4",
        ]
    )
    urdf_path: Path | None = None
    for d in candidates:
        if d.is_file() and d.suffix.lower() == ".urdf":
            urdf_path = d
            break
        for name in ("g1_d_full_dex1_v4.urdf", "g1d_dex1.urdf", "robot.urdf"):
            p = d / name
            if p.is_file():
                urdf_path = p
                break
        if urdf_path is not None:
            break
    if urdf_path is None:
        raise FileNotFoundError(
            "Cannot locate base G1-D URDF (tried --base-dir, OFW_G1D_BASE_DIR, Assets/Robots/g1d, "
            "real2sim/robot/g1d_v4)"
        )
    mesh_roots = [d if d.is_dir() else d.parent for d in candidates if d.exists()]
    if urdf_path.parent not in mesh_roots:
        mesh_roots.insert(0, urdf_path.parent)
    return urdf_path, mesh_roots


def _resolve_mesh_source(
    filename: str,
    urdf_path: Path,
    search_roots: list[Path],
    *,
    allowed_roots: list[Path],
    allow_lfs_pointers: bool,
) -> Path:
    """Resolve a URDF `<mesh filename>` safely against search_roots, preferring real non-LFS files."""
    raw = filename.strip()
    if raw.startswith("file://"):
        raw = raw.removeprefix("file://")
    pkg_rel: str | None = None
    if raw.startswith("package://"):
        rest = raw.removeprefix("package://")
        parts = rest.split("/", 1)
        pkg_rel = parts[1] if len(parts) == 2 else rest
        raw_candidates = [pkg_rel, rest]
    else:
        raw_candidates = [raw]

    resolved_candidates: list[Path] = []
    for cand in raw_candidates:
        p = Path(cand)
        if p.is_absolute():
            if p.is_file():
                resolved_candidates.append(p.resolve())
            continue
        for base in [urdf_path.parent, urdf_path.parent.parent, *search_roots]:
            for probe in (base / p, base / "meshes" / p.name):
                if probe.is_file():
                    resolved_candidates.append(probe.resolve())

    # Enforce containment inside allowed roots (prevents directory traversal out of workspace/base).
    safe_candidates: list[Path] = []
    resolved_allowed = [r.resolve() for r in allowed_roots]
    for c in resolved_candidates:
        if any(c.is_relative_to(ar) for ar in resolved_allowed):
            if c not in safe_candidates:
                safe_candidates.append(c)

    if not safe_candidates:
        raise FileNotFoundError(
            f"Mesh referenced by {urdf_path.name} not found inside allowed workspace/base: {filename}"
        )

    non_lfs = [c for c in safe_candidates if not is_lfs_pointer(c)]
    if non_lfs:
        return non_lfs[0]
    if allow_lfs_pointers:
        return safe_candidates[0]
    raise ValueError(
        f"Mesh {filename} resolved only to an unpulled Git LFS pointer ({safe_candidates[0]}). "
        "Provide real mesh files or set --base-dir / OFW_G1D_BASE_DIR to a directory with real STLs."
    )


def copy_and_rewrite_meshes(
    root: ET.Element,
    urdf_path: Path,
    destination: Path,
    group: str,
    *,
    search_roots: list[Path],
    allowed_roots: list[Path],
    mirror_y: bool = False,
    allow_lfs_pointers: bool = False,
    inputs: dict[str, str],
    warnings: list[str],
) -> None:
    """Copy (and optionally Y-mirror) every mesh referenced in `root` into `destination/meshes/<group>/`."""
    assigned: dict[Path, Path] = {}
    scale_mirrored: set[Path] = set()
    used_names: set[str] = set()
    for mesh in root.findall(".//mesh"):
        fname = mesh.get("filename")
        if not fname:
            continue
        src = _resolve_mesh_source(
            fname, urdf_path, search_roots, allowed_roots=allowed_roots, allow_lfs_pointers=allow_lfs_pointers
        )
        if src not in assigned:
            out_name = src.name
            if out_name in used_names:
                stem_hash = sha256_file(src)[:8]
                out_name = f"{src.stem}_{stem_hash}{src.suffix}"
                idx = 1
                while out_name in used_names:
                    out_name = f"{src.stem}_{stem_hash}_{idx}{src.suffix}"
                    idx += 1
            used_names.add(out_name)
            rel = Path("meshes") / group / out_name
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if mirror_y:
                suf = src.suffix.lower()
                if suf == ".stl":
                    if is_lfs_pointer(src):
                        shutil.copyfile(src, target)
                        warnings.append(f"LFS pointer mesh copied without geometry mirroring: {rel.as_posix()}")
                    else:
                        mirror_stl_file(src, target)
                elif suf == ".obj":
                    mirror_obj_file(src, target)
                else:
                    shutil.copyfile(src, target)
                    scale_mirrored.add(src)
                    warnings.append(
                        f"Mirrored non-STL/OBJ mesh {src.name} via negative Y scale; prefer STL or OBJ for PhysX."
                    )
            else:
                shutil.copyfile(src, target)
            assigned[src] = rel
            inputs[str(src)] = sha256_file(src)
        if src in scale_mirrored:
            scale = _vec(mesh.get("scale"), (1.0, 1.0, 1.0))
            mesh.set("scale", _fmt_vec((scale[0], -scale[1], scale[2])))
        mesh.set("filename", assigned[src].as_posix())


def is_full_g1d_urdf(urdf_root: ET.Element) -> bool:
    links = {link.get("name") for link in urdf_root.findall("link")}
    joints = {j.get("name") for j in urdf_root.findall("joint")}
    return ("left_wrist_yaw_link" in links and "right_wrist_yaw_link" in links) or (
        "torso_link" in links and "left_shoulder_pitch_joint" in joints and "right_shoulder_pitch_joint" in joints
    )


def _subtree_from_link(urdf_root: ET.Element, root_link: str) -> tuple[list[str], list[ET.Element]]:
    by_parent: dict[str, list[ET.Element]] = {}
    for j in urdf_root.findall("joint"):
        p = j.find("parent").get("link")
        by_parent.setdefault(p, []).append(j)
    links: list[str] = []
    joints: list[ET.Element] = []
    stack = [root_link]
    seen = {root_link}
    while stack:
        cur = stack.pop(0)
        for j in by_parent.get(cur, []):
            joints.append(j)
            child = j.find("child").get("link")
            if child not in seen:
                seen.add(child)
                links.append(child)
                stack.append(child)
    return links, joints


def _extract_joint_limits(
    joints: list[ET.Element], warnings: list[str]
) -> tuple[list[str], dict[str, dict[str, float]], dict[str, dict[str, object]]]:
    """Extract actuated (non-fixed, non-mimic) joints + limits, plus mimic joint specs separately."""
    active_names: list[str] = []
    limits: dict[str, dict[str, float]] = {}
    mimic_joints: dict[str, dict[str, object]] = {}
    for j in joints:
        if j.get("type", "fixed") == "fixed":
            continue
        name = j.get("name")
        mimic = j.find("mimic")
        if mimic is not None:
            mimic_joints[name] = {
                "joint": mimic.get("joint"),
                "multiplier": float(mimic.get("multiplier", "1")),
                "offset": float(mimic.get("offset", "0")),
            }
            continue
        active_names.append(name)
        lim = j.find("limit")
        if lim is None:
            warnings.append(f"Joint {name} lacks <limit>; applying fallback [-3.14159, 3.14159], effort=5, velocity=5")
            limits[name] = {"lower": -math.pi, "upper": math.pi, "effort": 5.0, "velocity": 5.0}
            continue
        lower = float(lim.get("lower", -math.pi))
        upper = float(lim.get("upper", math.pi))
        effort = float(lim.get("effort", 5.0))
        velocity = float(lim.get("velocity", 5.0))
        if effort <= 0:
            warnings.append(f"Joint {name} had non-positive effort {effort}; clamped to 1.0")
            effort = 1.0
        if velocity <= 0:
            warnings.append(f"Joint {name} had non-positive velocity {velocity}; clamped to 1.0")
            velocity = 1.0
        limits[name] = {"lower": lower, "upper": upper, "effort": effort, "velocity": velocity}
    return active_names, limits, mimic_joints


def _select_hand_root_under_wrist(robot: ET.Element, wrist_link: str, sub_links: list[str]) -> str:
    """Pick the direct child of `wrist_link` whose subtree holds the hand's movable joints (skipping flange leaves)."""
    direct_children = [
        j.find("child").get("link")
        for j in robot.findall("joint")
        if j.find("parent") is not None and j.find("parent").get("link") == wrist_link and j.find("child") is not None
    ]
    if len(direct_children) <= 1:
        return direct_children[0] if direct_children else (sub_links[0] if sub_links else wrist_link)
    best_child = direct_children[0]
    best_count = -1
    for child in direct_children:
        _, c_joints = _subtree_from_link(robot, child)
        movable = sum(1 for j in c_joints if j.get("type", "fixed") != "fixed" and j.find("mimic") is None)
        if movable > best_count:
            best_count = movable
            best_child = child
    return best_child


def _load_workspace_config(workspace: Path) -> dict:
    for fname in ("embodiment.yaml", "embodiment.yml", "mount.yaml", "mount.yml", "embodiment.json"):
        p = workspace / fname
        if p.is_file():
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            if data is None:
                return {}
            if not isinstance(data, dict):
                raise ValueError(f"{p.name} must contain a mapping")
            return data
    return {}


def detect_workspace_inputs(workspace: Path, config: dict | None = None) -> dict:
    """Detect whether workspace contains `single_hand`, `dual_hand`, or `full_robot` URDF inputs."""
    cfg = dict(config if config is not None else _load_workspace_config(workspace))
    mode = str(cfg.get("mode", "auto")).strip().lower()
    if mode not in ("auto", "single_hand", "dual_hand", "full_robot"):
        raise ValueError(f"Unsupported mode {mode!r}; expected auto, single_hand, dual_hand, or full_robot")

    def _rel(p_str: str | None) -> Path | None:
        if not p_str:
            return None
        p = (workspace / p_str).resolve()
        if not p.is_relative_to(workspace.resolve()):
            raise ValueError(f"Configured URDF path escapes workspace: {p_str}")
        if not p.is_file():
            raise FileNotFoundError(f"Configured URDF not found: {p_str}")
        return p

    explicit_left = _rel(cfg.get("left_urdf"))
    explicit_right = _rel(cfg.get("right_urdf"))
    explicit_urdf = _rel(cfg.get("urdf"))

    if explicit_left and explicit_right:
        return {"mode": "dual_hand", "left_urdf": explicit_left, "right_urdf": explicit_right, "config": cfg}
    if explicit_urdf:
        root = ET.parse(explicit_urdf).getroot()
        if mode == "auto":
            mode = "full_robot" if is_full_g1d_urdf(root) else "single_hand"
        return {"mode": mode, "urdf": explicit_urdf, "config": cfg}
    if explicit_left or explicit_right:
        chosen = explicit_left or explicit_right
        side = "left" if explicit_left else "right"
        cfg.setdefault("hand_side", side)
        return {"mode": "single_hand", "urdf": chosen, "config": cfg}

    # Auto-discover URDFs under workspace/ and workspace/urdf/
    urdfs = sorted(
        {
            p.resolve()
            for pat in ("*.urdf", "urdf/*.urdf", "urdf/*/*.urdf")
            for p in workspace.glob(pat)
            if p.is_file() and not p.name.startswith(".")
        }
    )
    if not urdfs:
        raise FileNotFoundError(
            f"No .urdf files found in {workspace} (or {workspace / 'urdf'}). "
            "Drop a single-hand URDF, left+right hand URDFs, or a full-robot URDF into workspace/urdf/."
        )
    if len(urdfs) == 1:
        only = urdfs[0]
        root = ET.parse(only).getroot()
        detected = "full_robot" if is_full_g1d_urdf(root) else "single_hand"
        if mode != "auto":
            detected = mode
        return {"mode": detected, "urdf": only, "config": cfg}
    if len(urdfs) == 2:
        sides = [(p, infer_hand_side(p, ET.parse(p).getroot())) for p in urdfs]
        left = [p for p, s in sides if s == "left"]
        right = [p for p, s in sides if s == "right"]
        if len(left) == 1 and len(right) == 1:
            return {"mode": "dual_hand", "left_urdf": left[0], "right_urdf": right[0], "config": cfg}
        raise ValueError(
            f"Found 2 URDFs ({[p.name for p in urdfs]}) but could not identify left vs right. "
            "Name them with left/right or specify left_urdf and right_urdf in embodiment.yaml."
        )
    raise ValueError(
        f"Found {len(urdfs)} URDFs in workspace ({[p.name for p in urdfs[:6]]}); "
        "specify urdf (or left_urdf / right_urdf) in embodiment.yaml."
    )


def _resolve_mount_pose(cfg: dict, side: str, preset_name: str) -> tuple[list[float], list[float], float]:
    preset = MOUNT_PRESETS.get(preset_name)
    if preset is None:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of {sorted(MOUNT_PRESETS)}")
    mount = cfg.get("mount") if isinstance(cfg.get("mount"), dict) else {}
    side_cfg = mount.get(side) if isinstance(mount.get(side), dict) else {}
    flange_offset = float(side_cfg.get("flange_offset_m", mount.get("flange_offset_m", 0.0)))

    # Base xyz/rpy from preset -> shared mount override -> per-side override
    xyz = list(preset[side]["xyz"])
    rpy = list(preset[side]["rpy"])
    if "xyz" in mount and mount["xyz"] is not None:
        shared_xyz = [float(v) for v in mount["xyz"]]
        xyz = shared_xyz if side == "left" else mirror_xyz(shared_xyz)
    if "rpy" in mount and mount["rpy"] is not None:
        shared_rpy = [float(v) for v in mount["rpy"]]
        rpy = shared_rpy if side == "left" else mirror_rpy(shared_rpy)
    if "xyz" in side_cfg and side_cfg["xyz"] is not None:
        xyz = [float(v) for v in side_cfg["xyz"]]
    if "rpy" in side_cfg and side_cfg["rpy"] is not None:
        rpy = [float(v) for v in side_cfg["rpy"]]
    if flange_offset:
        xyz = [xyz[0] + flange_offset, xyz[1], xyz[2]]
    return xyz, rpy, flange_offset


def _load_head_cameras() -> list[dict]:
    cfg_path = ROOT / "scripts/g1d/left_robot_config.yml"
    if cfg_path.is_file():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        cams = [c for c in data.get("camera", []) if c.get("link") == "head_link"]
        if cams:
            return cams
    return copy.deepcopy(G1D_DEFAULT_HEAD_CAMERAS)


def _attach_optional_flange(
    robot: ET.Element,
    side: str,
    mount_xyz: list[float],
    mount_rpy: list[float],
    flange_stl: Path,
    flange_mass_kg: float,
    destination: Path,
    hand_root_link: str,
    collision_exclusions: list[list[str]],
    inputs: dict[str, str],
    *,
    allow_lfs_pointers: bool = False,
) -> None:
    if not allow_lfs_pointers and is_lfs_pointer(flange_stl):
        raise ValueError(f"Flange mesh {flange_stl.name} is an unpulled Git LFS pointer")
    rel = Path("meshes") / "adapter" / f"{side}_{flange_stl.name}"
    target = destination / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    suf = flange_stl.suffix.lower()
    if side == "right" and not is_lfs_pointer(flange_stl) and suf == ".stl":
        mirror_stl_file(flange_stl, target)
    elif side == "right" and not is_lfs_pointer(flange_stl) and suf == ".obj":
        mirror_obj_file(flange_stl, target)
    else:
        shutil.copyfile(flange_stl, target)
    inputs[str(flange_stl)] = sha256_file(flange_stl)
    flange_link_name = f"{side}_adapter_flange"
    flange_link = ET.SubElement(robot, "link", name=flange_link_name)
    inertial = ET.SubElement(flange_link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{flange_mass_kg:.6f}")
    ET.SubElement(inertial, "inertia", ixx="1.2e-5", ixy="0", ixz="0", iyy="1.2e-5", iyz="0", izz="2.0e-5")
    vis = ET.SubElement(flange_link, "visual", name=f"{flange_link_name}_visual")
    ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename=rel.as_posix())
    mat = ET.SubElement(vis, "material", name=f"{flange_link_name}_mat")
    ET.SubElement(mat, "color", rgba="0.18 0.18 0.20 1")
    col = ET.SubElement(flange_link, "collision")
    ET.SubElement(col, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(col, "geometry"), "mesh", filename=rel.as_posix())
    joint = ET.SubElement(robot, "joint", name=f"{side}_adapter_flange_joint", type="fixed")
    ET.SubElement(joint, "parent", link=f"{side}_wrist_yaw_link")
    ET.SubElement(joint, "child", link=flange_link_name)
    ET.SubElement(joint, "origin", xyz=_fmt_vec(mount_xyz), rpy=_fmt_vec(mount_rpy))
    collision_exclusions.append([f"{side}_wrist_yaw_link", flange_link_name])
    collision_exclusions.append([flange_link_name, hand_root_link])


def _load_optional_mjcf(urdf_path: Path, side: str) -> tuple[list[list[str]], dict[str, dict[str, float]]]:
    for cand in (urdf_path.with_suffix(".xml"), urdf_path.parent.parent / "mjcf" / f"{side}.xml"):
        if cand.is_file():
            try:
                xml_root = ET.parse(cand).getroot()
                exclusions = [
                    list(p.attrib.values()) for p in xml_root.findall("contact/exclude") if len(p.attrib) >= 2
                ]
                gains = {
                    p.get("joint"): {k: float(v) for k, v in p.attrib.items() if k in ("kp", "kv")}
                    for p in xml_root.findall("actuator/position")
                    if p.get("joint")
                }
                return exclusions, gains
            except ET.ParseError:
                return [], {}
    return [], {}


def assemble_embodiment(
    embodiment_id: str,
    workspace: Path,
    destination: Path,
    *,
    revision: str = "r0001",
    base_dir: Path | None = None,
    built_by: str = "",
    note: str = "",
    allow_lfs_pointers: bool = False,
) -> dict:
    """Assemble an immutable embodiment revision directory from a hardware workspace.

    Writes `robot.urdf`, `meshes/`, `left_robot_config.yml`, `right_robot_config.yml`,
    `model_contract.json`, `vendor_dynamics.json`, `runtime_spec.json`, `build_report.json`,
    and `sha256.json` into `destination`.
    """
    workspace = Path(workspace).resolve()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    detected = detect_workspace_inputs(workspace)
    mode = detected["mode"]
    cfg = detected["config"]
    preset_name = str(cfg.get("preset", "generic")).strip().lower()
    if preset_name not in MOUNT_PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of {sorted(MOUNT_PRESETS)}")
    preset = MOUNT_PRESETS[preset_name]

    warnings: list[str] = []
    inputs: dict[str, str] = {}
    collision_exclusions: list[list[str]] = []
    hands_contract: dict[str, dict] = {}
    vendor_dynamics: dict[str, dict] = {}
    tactile_contract: dict[str, dict] = {}
    auto_mirrored = False
    hand_side_source: str | None = None
    mount_sides_used: list[str] = []

    if mode in ("single_hand", "dual_hand"):
        base_urdf_path, base_mesh_roots = find_g1d_base_urdf(base_dir)
        robot = ET.parse(base_urdf_path).getroot()
        robot.set("name", embodiment_id)
        inputs[str(base_urdf_path)] = sha256_file(base_urdf_path)
        for element in list(robot):
            if "dex1" in (element.get("name") or "").lower():
                robot.remove(element)
        add_mobile_base(robot)
        copy_and_rewrite_meshes(
            robot,
            base_urdf_path,
            destination,
            "g1d",
            search_roots=base_mesh_roots,
            allowed_roots=base_mesh_roots,
            mirror_y=False,
            allow_lfs_pointers=allow_lfs_pointers,
            inputs=inputs,
            warnings=warnings,
        )
        base_links = {link.get("name") for link in robot.findall("link")}
        base_joints = {j.get("name") for j in robot.findall("joint")}

        side_inputs: dict[str, tuple[Path, ET.Element, bool, str]] = {}
        if mode == "dual_hand":
            left_p: Path = detected["left_urdf"]
            right_p: Path = detected["right_urdf"]
            left_raw = ET.parse(left_p).getroot()
            right_raw = ET.parse(right_p).getroot()
            # Namespace if left & right share any link/joint names.
            shared_links = {link.get("name") for link in left_raw.findall("link")} & {
                link.get("name") for link in right_raw.findall("link")
            }
            shared_joints = {j.get("name") for j in left_raw.findall("joint")} & {
                j.get("name") for j in right_raw.findall("joint")
            }
            force = bool(shared_links or shared_joints)
            side_inputs["left"] = (
                left_p,
                namespace_hand_urdf(
                    left_raw, "left", forbidden_links=base_links, forbidden_joints=base_joints, force_prefix=force
                ),
                False,
                "left",
            )
            side_inputs["right"] = (
                right_p,
                namespace_hand_urdf(
                    right_raw, "right", forbidden_links=base_links, forbidden_joints=base_joints, force_prefix=force
                ),
                False,
                "right",
            )
            mount_sides_used = ["left", "right"]
        else:
            src_urdf: Path = detected["urdf"]
            raw_hand = ET.parse(src_urdf).getroot()
            inferred = str(cfg.get("hand_side", "auto")).strip().lower()
            if inferred == "auto":
                inferred = infer_hand_side(src_urdf, raw_hand) or "right"
                if infer_hand_side(src_urdf, raw_hand) is None:
                    warnings.append(
                        f"Could not infer side of single hand URDF {src_urdf.name}; defaulting to 'right'. "
                        "Set hand_side: left|right in embodiment.yaml to override."
                    )
            if inferred not in ("left", "right"):
                raise ValueError(f"Invalid hand_side {inferred!r}; expected auto, left, or right")
            hand_side_source = inferred
            mount_sides_cfg = str(cfg.get("mount_sides", "both")).strip().lower()
            if mount_sides_cfg == "both":
                mount_sides_used = ["left", "right"]
            elif mount_sides_cfg in ("left", "right"):
                mount_sides_used = [mount_sides_cfg]
            else:
                raise ValueError(f"Invalid mount_sides {mount_sides_cfg!r}; expected both, left, or right")

            # Check whether untagged links need explicit side prefix when mounting both hands.
            raw_link_names = {link.get("name") for link in raw_hand.findall("link")}
            has_side_tags = any(infer_side_from_text(n or "") == inferred for n in raw_link_names)
            force_prefix = len(mount_sides_used) == 2 and not has_side_tags

            native_links: set[str] = set()
            native_joints: set[str] = set()
            if inferred in mount_sides_used:
                native_tree = namespace_hand_urdf(
                    raw_hand,
                    inferred,
                    forbidden_links=base_links,
                    forbidden_joints=base_joints,
                    force_prefix=force_prefix,
                )
                side_inputs[inferred] = (src_urdf, native_tree, False, inferred)
                native_links = {link.get("name") for link in native_tree.findall("link")}
                native_joints = {j.get("name") for j in native_tree.findall("joint")}
            for side in mount_sides_used:
                if side == inferred:
                    continue
                # Mirror the single hand URDF & meshes onto the opposite arm!
                mirrored = mirror_hand_urdf(raw_hand, inferred, side)
                tree = namespace_hand_urdf(
                    mirrored,
                    side,
                    forbidden_links=base_links | native_links,
                    forbidden_joints=base_joints | native_joints,
                    force_prefix=False,
                )
                side_inputs[side] = (src_urdf, tree, True, inferred)
                auto_mirrored = True

        mount_cfg = cfg.get("mount") if isinstance(cfg.get("mount"), dict) else {}
        flange_stl_path: Path | None = None
        if mount_cfg.get("flange_stl"):
            flange_stl_path = (workspace / str(mount_cfg["flange_stl"])).resolve()
            if not flange_stl_path.is_relative_to(workspace) or not flange_stl_path.is_file():
                raise FileNotFoundError(f"Configured flange_stl not found inside workspace: {mount_cfg['flange_stl']}")
        flange_mass_kg = float(mount_cfg.get("flange_mass_kg", 0.045))

        for side in ("left", "right"):
            if side not in side_inputs:
                hands_contract[side] = {
                    "root": f"{side}_wrist_yaw_link",
                    "joints": [],
                    "limits": {},
                    "mount_xyz_m": [0.0, 0.0, 0.0],
                    "mount_rpy_rad": [0.0, 0.0, 0.0],
                    "bridge_flange_thickness_m": 0.0,
                    "configured_mass_kg": 0.0,
                    "mjcf_position_gains": {},
                    "vendor_urdf": None,
                    "mirrored_from": None,
                }
                vendor_dynamics[side] = {"rigid_bodies": {}, "joints": {}, "filtered_pairs": {}}
                tactile_contract[side] = {"frames": [], "mode": "none"}
                continue

            src_path, hand_tree, is_mirrored, src_side = side_inputs[side]
            inputs[str(src_path)] = sha256_file(src_path)
            copy_and_rewrite_meshes(
                hand_tree,
                src_path,
                destination,
                side,
                search_roots=[src_path.parent, workspace, workspace / "meshes", workspace / "urdf"],
                allowed_roots=[workspace],
                mirror_y=is_mirrored,
                allow_lfs_pointers=allow_lfs_pointers,
                inputs=inputs,
                warnings=warnings,
            )

            hand_links = [link.get("name") for link in hand_tree.findall("link")]
            hand_children = {j.find("child").get("link") for j in hand_tree.findall("joint")}
            hand_roots = sorted(set(hand_links) - hand_children)
            if len(hand_roots) != 1:
                raise ValueError(f"{side} hand URDF must have 1 root link, found {hand_roots}")
            hand_root_link = hand_roots[0]

            joint_names, limits, mimic_joints = _extract_joint_limits(hand_tree.findall("joint"), warnings)
            for item in hand_tree:
                if item.tag in ("link", "joint", "material"):
                    robot.append(copy.deepcopy(item))

            xyz, rpy, flange_offset = _resolve_mount_pose(cfg, side, preset_name)
            if flange_stl_path is not None:
                _attach_optional_flange(
                    robot,
                    side,
                    xyz,
                    rpy,
                    flange_stl_path,
                    flange_mass_kg,
                    destination,
                    hand_root_link,
                    collision_exclusions,
                    inputs,
                    allow_lfs_pointers=allow_lfs_pointers,
                )

            mount_joint = ET.SubElement(robot, "joint", name=f"{side}_dexhand_mount", type="fixed")
            ET.SubElement(mount_joint, "parent", link=f"{side}_wrist_yaw_link")
            ET.SubElement(mount_joint, "child", link=hand_root_link)
            ET.SubElement(mount_joint, "origin", xyz=_fmt_vec(xyz), rpy=_fmt_vec(rpy))
            collision_exclusions.append([f"{side}_wrist_yaw_link", hand_root_link])

            mjcf_exclusions, mjcf_gains = _load_optional_mjcf(src_path, side)
            all_robot_links = {link.get("name") for link in robot.findall("link")}
            for pair in mjcf_exclusions:
                if len(pair) == 2 and pair[0] in all_robot_links and pair[1] in all_robot_links:
                    collision_exclusions.append(pair)

            hand_mass = sum(
                float(link.find("inertial/mass").get("value"))
                for link in hand_tree.findall("link")
                if link.find("inertial/mass") is not None and link.find("inertial/mass").get("value") is not None
            )
            hands_contract[side] = {
                "root": hand_root_link,
                "joints": joint_names,
                "limits": limits,
                **({"mimic_joints": mimic_joints} if mimic_joints else {}),
                "mount_xyz_m": xyz,
                "mount_rpy_rad": rpy,
                "bridge_flange_thickness_m": flange_offset,
                "configured_mass_kg": round(hand_mass, 6),
                "mjcf_position_gains": mjcf_gains,
                "vendor_urdf": src_path.relative_to(workspace).as_posix(),
                "mirrored_from": src_side if is_mirrored else None,
            }
            vendor_dynamics[side] = {
                "rigid_bodies": {name: {} for name in hand_links},
                "joints": {},
                "filtered_pairs": {},
            }
            tactile_suffixes = cfg.get("tactile_link_patterns") or preset["tactile_suffixes"]
            tactile_frames = [
                ln for ln in hand_links if any(ln.endswith(suf) or re.search(suf, ln) for suf in tactile_suffixes)
            ]
            tactile_contract[side] = {
                "frames": tactile_frames,
                "mode": "simulation_contact_probe_only" if tactile_frames else "none",
            }
    else:
        # full_robot mode: hardware dropped a pre-assembled full-robot URDF.
        src_urdf = detected["urdf"]
        robot = ET.parse(src_urdf).getroot()
        robot.set("name", embodiment_id)
        inputs[str(src_urdf)] = sha256_file(src_urdf)
        if cfg.get("add_mobile_base", False):
            add_mobile_base(robot)
        search_roots = [src_urdf.parent, workspace, workspace / "meshes", workspace / "urdf"]
        allowed_roots = [workspace]
        if base_dir is not None and Path(base_dir).exists():
            search_roots.append(Path(base_dir))
            allowed_roots.append(Path(base_dir))
        copy_and_rewrite_meshes(
            robot,
            src_urdf,
            destination,
            "robot",
            search_roots=search_roots,
            allowed_roots=allowed_roots,
            mirror_y=False,
            allow_lfs_pointers=allow_lfs_pointers,
            inputs=inputs,
            warnings=warnings,
        )
        link_set = {link.get("name") for link in robot.findall("link")}
        for side in ("left", "right"):
            wrist_link = f"{side}_wrist_yaw_link"
            if wrist_link in link_set:
                sub_links, sub_joints = _subtree_from_link(robot, wrist_link)
                joint_names, limits, mimic_joints = _extract_joint_limits(sub_joints, warnings)
                hand_root = _select_hand_root_under_wrist(robot, wrist_link, sub_links)
                mount_sides_used.append(side)
            else:
                sub_links, joint_names, limits, mimic_joints, hand_root = [], [], {}, {}, f"{side}_wrist_yaw_link"
            hand_mass = sum(
                float(link.find("inertial/mass").get("value"))
                for link in robot.findall("link")
                if link.get("name") in sub_links
                and link.find("inertial/mass") is not None
                and link.find("inertial/mass").get("value") is not None
            )
            hands_contract[side] = {
                "root": hand_root,
                "joints": joint_names,
                "limits": limits,
                **({"mimic_joints": mimic_joints} if mimic_joints else {}),
                "mount_xyz_m": [0.0, 0.0, 0.0],
                "mount_rpy_rad": [0.0, 0.0, 0.0],
                "bridge_flange_thickness_m": 0.0,
                "configured_mass_kg": round(hand_mass, 6),
                "mjcf_position_gains": {},
                "vendor_urdf": src_urdf.relative_to(workspace).as_posix(),
                "mirrored_from": None,
            }
            vendor_dynamics[side] = {
                "rigid_bodies": {name: {} for name in sub_links},
                "joints": {},
                "filtered_pairs": {},
            }
            tactile_suffixes = cfg.get("tactile_link_patterns") or preset["tactile_suffixes"]
            tactile_frames = [
                ln for ln in sub_links if any(ln.endswith(suf) or re.search(suf, ln) for suf in tactile_suffixes)
            ]
            tactile_contract[side] = {
                "frames": tactile_frames,
                "mode": "simulation_contact_probe_only" if tactile_frames else "none",
            }

    # Add user-specified extra collision exclusions
    all_links = {link.get("name") for link in robot.findall("link")}
    for pair in cfg.get("collision_exclusions") or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = str(pair[0]), str(pair[1])
            if a in all_links and b in all_links:
                collision_exclusions.append([a, b])
            else:
                warnings.append(f"Ignored collision_exclusion [{a}, {b}]: link not in assembled URDF")

    # Deduplicate collision exclusions deterministically
    dedup_exclusions = sorted({tuple(sorted((str(a), str(b)))) for a, b in collision_exclusions if a != b})

    # Full CPU FK validation
    poses = compute_fk(robot)
    for name, mat in poses.items():
        if not all(math.isfinite(float(v)) for row in mat for v in row):
            raise ValueError(f"Non-finite FK transform at link {name}")

    # Sanity check wrist-to-hand distance (catch bad millimeter-vs-meter mount offsets)
    wrist_offsets: dict[str, float] = {}
    for side in ("left", "right"):
        wrist = f"{side}_wrist_yaw_link"
        hroot = hands_contract[side]["root"]
        if wrist in poses and hroot in poses and hroot != wrist:
            dx = float(poses[hroot][0][3]) - float(poses[wrist][0][3])
            dy = float(poses[hroot][1][3]) - float(poses[wrist][1][3])
            dz = float(poses[hroot][2][3]) - float(poses[wrist][2][3])
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            wrist_offsets[side] = round(dist, 5)
            if dist > 0.30:
                warnings.append(
                    f"{side} hand root {hroot} is {dist:.3f} m from {wrist} (> 0.30 m); check mount xyz units (meters)."
                )

    # Bake fixed G1-D body finishes and black trim STLs into the assembled URDF so appearance is invariant
    # across Isaac Sim, MuJoCo, RViz, and external URDF viewers without runtime trim synthesis.
    if is_full_g1d_urdf(robot) or "AGV_link" in all_links or "left_elbow_link" in all_links:
        if np is not None:
            import sys

            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from env.robot_manager.robot_config._g1d_bake import (
                DEFAULT_G1D_V4_MESHES,
                bake_g1d_body_appearance,
            )

            fb_meshes = (Path(base_dir) / "meshes") if base_dir is not None else DEFAULT_G1D_V4_MESHES
            if not fb_meshes.is_dir():
                fb_meshes = DEFAULT_G1D_V4_MESHES
            bake_g1d_body_appearance(robot, destination, fallback_mesh_dir=fb_meshes)
        else:
            warnings.append("Skipped G1-D body appearance baking because numpy is unavailable in this Python.")

    # Write assembled robot.urdf
    ET.indent(robot)
    urdf_out = destination / "robot.urdf"
    ET.ElementTree(robot).write(urdf_out, encoding="utf-8", xml_declaration=True)

    # Build model_contract.json (compatible with env/robot_manager/robot_config/_g1d_dexhands.py)
    ee_dim = [len(hands_contract["left"]["joints"]), len(hands_contract["right"]["joints"])]
    arm_dim = [7, 7]
    action_dim = sum(arm_dim) + sum(ee_dim)
    contract = {
        "model": embodiment_id,
        "revision": revision,
        "source_mode": mode,
        "base_embodiment": "g1d" if mode != "full_robot" else "custom_full_robot",
        "preset": preset_name,
        "joint_unit": "rad",
        "length_unit": "m",
        "mount_status": "slurm_hardware_iteration",
        "hands": hands_contract,
        "collision_exclusions": [list(p) for p in dedup_exclusions],
        "tactile": tactile_contract,
        "action_layout": [
            f"{s}_{kind}"
            for s in ("left", "right")
            for kind in ("arm_7_rad", f"hand_{len(hands_contract[s]['joints'])}_rad")
        ],
        "action_dimension": action_dim,
        "optional_body_commands": {"waist_joint_state": 2, "lift_joint_state": 1},
        "forbidden_runtime_interfaces": ["DDS", "real_camera", "hardware_SDK"],
    }
    (destination / "model_contract.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (destination / "vendor_dynamics.json").write_text(
        json.dumps(vendor_dynamics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Write left_robot_config.yml & right_robot_config.yml (required by ArmRobot / DexHandLeft / DexHandRight)
    head_cams = _load_head_cameras()
    for side in ("left", "right"):
        arm_joints = [f"{side}_{s}" for s in G1D_ARM_SUFFIXES]
        side_override_path = workspace / f"{side}_robot_config.yml"
        side_cfg = {
            "urdf_path": "./robot.urdf",
            "ee_joints": f"{side}_wrist_yaw_joint",
            "ee_link": hands_contract[side]["root"],
            "ee_type": "hand" if hands_contract[side]["joints"] else "gripper",
            "base_link": "torso_link",
            "arm_joints_name": arm_joints,
            "gripper_joints_name": hands_contract[side]["joints"],
            "save_gripper_joints_name": hands_contract[side]["joints"],
            "gripper_move": {},
            "gripper_bias": 0.0,
            "gripper_scale": [0.0, 1.0],
            "camera": head_cams if side == "left" else [],
        }
        if side_override_path.is_file():
            user_side = yaml.safe_load(side_override_path.read_text(encoding="utf-8")) or {}
            if isinstance(user_side, dict):
                side_cfg.update(user_side)
                side_cfg["urdf_path"] = "./robot.urdf"
        (destination / f"{side}_robot_config.yml").write_text(
            yaml.safe_dump(side_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    # Actuator config merged from preset + embodiment.yaml
    actuator_cfg = dict(preset["actuator"])
    if isinstance(cfg.get("actuator"), dict):
        actuator_cfg.update(cfg["actuator"])

    robot_class_spec = {"module": "g1d_dexhands", "classes": ["DexHandLeft", "DexHandRight"]}
    if isinstance(cfg.get("robot_class"), dict):
        rc_mod = cfg["robot_class"].get("module")
        rc_cls = cfg["robot_class"].get("classes")
        if (
            isinstance(rc_mod, str)
            and rc_mod.strip()
            and isinstance(rc_cls, list)
            and all(isinstance(c, str) for c in rc_cls)
        ):
            robot_class_spec = {"module": rc_mod.strip(), "classes": rc_cls}

    urdf_sha = sha256_file(urdf_out)
    runtime_spec = {
        "schema_version": 1,
        "embodiment_id": embodiment_id,
        "revision": revision,
        "source_mode": mode,
        "preset": preset_name,
        "base_embodiment": "g1d" if mode != "full_robot" else "full_robot",
        "hand_side": hand_side_source,
        "mount_sides": mount_sides_used,
        "auto_mirrored": auto_mirrored,
        "robot_class": robot_class_spec,
        "arm_dim": arm_dim,
        "ee_dim": ee_dim,
        "action_dimension": action_dim,
        "actuator": actuator_cfg,
        "urdf_sha256": urdf_sha,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "built_by": built_by,
        "note": note,
    }
    (destination / "runtime_spec.json").write_text(
        json.dumps(runtime_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    build_report = {
        "ok": True,
        "embodiment_id": embodiment_id,
        "revision": revision,
        "source_mode": mode,
        "preset": preset_name,
        "hand_side": hand_side_source,
        "mount_sides": mount_sides_used,
        "auto_mirrored": auto_mirrored,
        "link_count": len(poses),
        "joint_count": len(robot.findall("joint")),
        "arm_dim": arm_dim,
        "ee_dim": ee_dim,
        "action_dimension": action_dim,
        "wrist_to_hand_m": wrist_offsets,
        "hand_mass_kg": {s: hands_contract[s]["configured_mass_kg"] for s in ("left", "right")},
        "collision_exclusions_count": len(dedup_exclusions),
        "urdf_sha256": urdf_sha,
        "warnings": warnings,
        "inputs_count": len(inputs),
    }
    (destination / "build_report.json").write_text(
        json.dumps(build_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (destination / "input_sha256.json").write_text(
        json.dumps(inputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Deterministic SHA-256 manifest of all output files
    manifest = {
        p.relative_to(destination).as_posix(): sha256_file(p)
        for p in sorted(destination.rglob("*"))
        if p.is_file() and p.name != "sha256.json"
    }
    (destination / "sha256.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return build_report
