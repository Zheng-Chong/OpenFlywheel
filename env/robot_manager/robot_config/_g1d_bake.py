"""Bake G1-D body finishes and black trim directly into URDF visual meshes and materials (pure numpy).

Every G1-D embodiment (Dex1-1, mobile/calibrated, Aurora Lite, Inspire, Sharpa Wave / W01 SE, Wuji 2.1 / 2.2, and
non-code Slurm embodiments) calls `bake_g1d_body_appearance` at build time so the chassis panel/windows/bumper/lidar,
forearm black ring, elbow motor cap, wrist screws, and canonical link colours are fixed directly in the URDF asset
rather than synthesized only by Isaac Sim spawn hooks. Collisions, inertias, and joints are untouched.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

import numpy as np

from env.robot_manager.robot_config._g1d_trim import (
    BLACK_FACES,
    SCREW_PARTS,
    SCREWS,
    bumper_mesh,
    lidar_mesh,
    panel_meshes,
    screw_mesh,
)
from env.robot_manager.robot_config.g1d_spec import (
    FINISHES,
    LINK_FINISHES,
    URDF_MATERIAL_FINISHES,
    URDF_MATERIAL_PREFIX,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_G1D_V4_MESHES = ROOT / "real2sim" / "robot" / "g1d_v4" / "meshes"

_STL_DTYPE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
_LFS_OID_RE = re.compile(r"^oid sha256:([0-9a-f]{64})$", re.MULTILINE)

BAKED_VISUAL_PREFIX = "g1d_visual_"
_BAKED_TRIM_VISUAL_NAMES = {
    "g1d_visual_front_panel",
    "g1d_visual_panel_windows",
    "g1d_visual_bumper",
    "g1d_visual_lidar",
    "g1d_visual_screw_hole",
    "g1d_visual_screw_head",
    "g1d_visual_screw_socket",
}
_BAKED_SPLIT_VISUAL_NAMES = {"g1d_visual_metal", "g1d_visual_black"}

# Visual names required to consider a G1-D URDF fully baked.
_REQUIRED_CHASSIS_VISUALS = {
    "g1d_visual_front_panel",
    "g1d_visual_panel_windows",
    "g1d_visual_bumper",
    "g1d_visual_lidar",
}


def is_lfs_pointer_bytes(data: bytes) -> bool:
    return data.startswith(b"version https://git-lfs")


def _lfs_oid_sha256(data: bytes) -> str | None:
    if not is_lfs_pointer_bytes(data):
        return None
    m = _LFS_OID_RE.search(data.decode("utf-8", errors="ignore"))
    return m.group(1) if m else None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_binary_stl_records(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if is_lfs_pointer_bytes(data):
        raise ValueError(f"Unpulled Git LFS pointer cannot be parsed as STL: {path}")
    if len(data) < 84:
        raise ValueError(f"Truncated binary STL: {path}")
    count = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + 50 * count
    if len(data) < expected:
        raise ValueError(f"Binary STL length mismatch for {path}: {len(data)} < {expected}")
    return np.frombuffer(data, dtype=_STL_DTYPE, count=count, offset=84).copy()


def _write_binary_stl_records(path: Path, records: np.ndarray, header: str = "g1d baked appearance") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = np.ascontiguousarray(records, dtype=_STL_DTYPE)
    with open(path, "wb") as f:
        f.write(header.encode("ascii", errors="ignore")[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(rec)))
        f.write(rec.tobytes())


def _mesh_data_to_stl_records(mesh_data, *, dome_lift: float = 0.0, corners_per_fan: int | None = None) -> np.ndarray:
    """Pack `(points, counts, indices, normals)` from `_g1d_trim` into outward-wound binary STL records."""
    points = np.asarray(mesh_data[0], dtype=np.float64).copy()
    counts = np.asarray(mesh_data[1], dtype=np.int64)
    indices = np.asarray(mesh_data[2], dtype=np.int64)
    normals = np.asarray(mesh_data[3], dtype=np.float64)

    # For flat screw-head fans, lift each fan's center slightly along its surface normal so STL face normals
    # form a subtle domed bevel that catches specular highlights without relying on per-vertex smooth normals.
    if dome_lift > 0.0 and corners_per_fan is not None:
        stride = corners_per_fan + 1
        centers = np.arange(0, len(points), stride)
        points[centers] += dome_lift * normals[centers]

    tri_idx: list[tuple[int, int, int]] = []
    pos = 0
    for c in counts:
        face = indices[pos : pos + c]
        pos += int(c)
        if c == 3:
            tri_idx.append((int(face[0]), int(face[1]), int(face[2])))
        elif c == 4:
            tri_idx.append((int(face[0]), int(face[1]), int(face[2])))
            tri_idx.append((int(face[0]), int(face[2]), int(face[3])))
        else:
            for k in range(1, int(c) - 1):
                tri_idx.append((int(face[0]), int(face[k]), int(face[k + 1])))

    if not tri_idx:
        return np.zeros(0, dtype=_STL_DTYPE)

    idx_arr = np.asarray(tri_idx, dtype=np.int64)
    verts = points[idx_arr]  # (T, 3, 3)
    cross = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    keep = area2 > 1e-12
    idx_arr = idx_arr[keep]
    verts = verts[keep]
    cross = cross[keep]
    area2 = area2[keep]

    target_n = normals[idx_arr].mean(axis=1)
    flip = np.einsum("ij,ij->i", cross, target_n) < 0.0
    if np.any(flip):
        verts[flip] = verts[flip][:, [0, 2, 1], :]
        cross[flip] = -cross[flip]

    face_n = cross / area2[:, None]
    rec = np.zeros(len(verts), dtype=_STL_DTYPE)
    rec["n"] = face_n.astype(np.float32)
    rec["v"] = verts.astype(np.float32)
    return rec


def _finish_rgba(finish_name: str) -> str:
    r, g, b = FINISHES[finish_name]["diffuse_color"]
    return f"{r:g} {g:g} {b:g} 1"


def _make_material_elem(finish_name: str) -> ET.Element:
    mat = ET.Element("material", name=f"{URDF_MATERIAL_PREFIX}{finish_name}")
    ET.SubElement(mat, "color", rgba=_finish_rgba(finish_name))
    return mat


def _set_visual_material(vis_elem: ET.Element, finish_name: str) -> None:
    for old in list(vis_elem.findall("material")):
        vis_elem.remove(old)
    vis_elem.append(_make_material_elem(finish_name))


def _make_visual_elem(
    name: str,
    mesh_rel: str,
    finish_name: str,
    origin: ET.Element | None = None,
) -> ET.Element:
    vis = ET.Element("visual", name=name)
    if origin is not None:
        vis.append(copy.deepcopy(origin))
    else:
        ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
    geom = ET.SubElement(vis, "geometry")
    ET.SubElement(geom, "mesh", filename=mesh_rel)
    vis.append(_make_material_elem(finish_name))
    return vis


def _resolve_source_stl(
    dest_dir: Path,
    rel_filename: str,
    link_name: str,
    fallback_mesh_dir: Path | None,
) -> Path:
    """Resolve a real binary STL for `link_name`, falling back to `g1d_v4/meshes` if `dest_dir` holds an LFS pointer."""
    candidate = dest_dir / rel_filename
    if candidate.is_file():
        raw = candidate.read_bytes()
        if not is_lfs_pointer_bytes(raw):
            return candidate
        expected_sha = _lfs_oid_sha256(raw)
        if fallback_mesh_dir is not None:
            fb = fallback_mesh_dir / f"{link_name}.STL"
            if fb.is_file() and not is_lfs_pointer_bytes(fb.read_bytes()):
                if expected_sha is None or _sha256_file(fb) == expected_sha:
                    return fb
                raise ValueError(
                    f"Fallback mesh {fb} SHA-256 does not match LFS pointer {candidate} (expected {expected_sha})"
                )
        raise ValueError(f"Unpulled Git LFS pointer for {link_name} at {candidate} and no matching fallback STL")
    if fallback_mesh_dir is not None:
        fb = fallback_mesh_dir / f"{link_name}.STL"
        if fb.is_file() and not is_lfs_pointer_bytes(fb.read_bytes()):
            return fb
    raise FileNotFoundError(f"Source STL for {link_name} not found at {candidate}")


def _link_source_mesh_filename(link: ET.Element) -> str | None:
    """Prefer `<collision>` mesh (always the unmodified full link STL) over `<visual>` for idempotent re-baking."""
    col_mesh = link.find("collision/geometry/mesh")
    if col_mesh is not None and col_mesh.get("filename"):
        return col_mesh.get("filename")
    for vis in link.findall("visual"):
        vname = vis.get("name") or ""
        if vname in _BAKED_TRIM_VISUAL_NAMES or vname == "g1d_visual_black":
            continue
        m = vis.find("geometry/mesh")
        if m is not None and m.get("filename"):
            return m.get("filename")
    return None


def urdf_visual_finish(vis_elem: ET.Element) -> str | None:
    """Return canonical G1-D finish key (`metal`, `black`, `gloss_black`, `rubber`, `screw_steel`) if authored."""
    mat = vis_elem.find("material")
    if mat is None:
        return None
    name = (mat.get("name") or "").strip()
    if name in URDF_MATERIAL_FINISHES:
        return URDF_MATERIAL_FINISHES[name]
    return None


def is_baked_g1d_appearance(urdf_root: ET.Element) -> bool:
    """Return True when the G1-D body links already contain baked black trim and canonical `g1d_*` visuals."""
    links = {link.get("name"): link for link in urdf_root.findall("link") if link.get("name")}
    agv = links.get("AGV_link")
    if agv is not None:
        agv_vis_names = {v.get("name") or "" for v in agv.findall("visual")}
        if not _REQUIRED_CHASSIS_VISUALS.issubset(agv_vis_names):
            return False
    found_arm_split = False
    for side in ("left", "right"):
        for suffix in BLACK_FACES:
            link = links.get(f"{side}_{suffix}")
            if link is None:
                continue
            found_arm_split = True
            vnames = {v.get("name") or "" for v in link.findall("visual")}
            if not _BAKED_SPLIT_VISUAL_NAMES.issubset(vnames):
                return False
    return agv is not None or found_arm_split


def bake_g1d_body_appearance(
    robot: ET.Element,
    dest_dir: Path,
    *,
    trim_subdir: str = "meshes/g1d_trim",
    fallback_mesh_dir: Path | None = DEFAULT_G1D_V4_MESHES,
) -> list[Path]:
    """Bake all G1-D body colours, arm black faces, wrist screws, and chassis black trim into `robot` + STLs.

    Modifies `robot` in place (visual elements only; collisions, inertias, and joints are never changed) and writes
    the baked visual STL files under `dest_dir / trim_subdir`. Returns the list of written STL paths.
    """
    dest_dir = Path(dest_dir)
    trim_dir = dest_dir / trim_subdir
    written: list[Path] = []

    links = {link.get("name"): link for link in robot.findall("link") if link.get("name")}

    # 1. Assign canonical G1-D `<material name="g1d_<finish>">` on all standard G1-D body links.
    for name, link in links.items():
        finish = next((mat for pat, mat in LINK_FINISHES.items() if re.fullmatch(pat, name)), None)
        if finish is None:
            continue
        for vis in link.findall("visual"):
            if (vis.get("name") or "") in _BAKED_TRIM_VISUAL_NAMES or vis.get("name") == "g1d_visual_black":
                continue
            _set_visual_material(vis, finish)

    # 2. Split metal/black faces on elbow_link and shoulder_yaw_link into dedicated visual STLs.
    for side in ("left", "right"):
        for suffix, selector in BLACK_FACES.items():
            link_name = f"{side}_{suffix}"
            link = links.get(link_name)
            if link is None:
                continue
            src_rel = _link_source_mesh_filename(link)
            if not src_rel:
                continue
            src_path = _resolve_source_stl(dest_dir, src_rel, link_name, fallback_mesh_dir)
            records = _read_binary_stl_records(src_path)
            centroids = records["v"].astype(np.float64).mean(axis=1)
            mask = np.asarray(selector(centroids), dtype=bool)
            if not np.any(mask) or np.all(mask):
                raise ValueError(f"BLACK_FACES selector produced degenerate split on {link_name}")

            metal_rel = f"{trim_subdir}/g1d_{link_name}_metal.STL"
            black_rel = f"{trim_subdir}/g1d_{link_name}_black.STL"
            metal_path = dest_dir / metal_rel
            black_path = dest_dir / black_rel
            _write_binary_stl_records(metal_path, records[~mask], f"g1d {link_name} metal")
            _write_binary_stl_records(black_path, records[mask], f"g1d {link_name} black")
            written.extend([metal_path, black_path])

            first_vis = link.find("visual")
            origin = first_vis.find("origin") if first_vis is not None else None
            insert_idx = list(link).index(first_vis) if first_vis is not None else len(list(link))
            for vis in list(link.findall("visual")):
                link.remove(vis)
            link.insert(insert_idx, _make_visual_elem("g1d_visual_metal", metal_rel, "metal", origin))
            link.insert(insert_idx + 1, _make_visual_elem("g1d_visual_black", black_rel, "black", origin))

    # 3. Bake wrist socket-head screws (visual-only STLs) onto wrist_pitch_link and wrist_yaw_link.
    for suffix, sides, centres, radius in SCREWS:
        for side in sides:
            link_name = f"{side}_{suffix}"
            link = links.get(link_name)
            if link is None:
                continue
            src_rel = _link_source_mesh_filename(link)
            if not src_rel:
                continue
            src_path = _resolve_source_stl(dest_dir, src_rel, link_name, fallback_mesh_dir)
            tris = _read_binary_stl_records(src_path)["v"].astype(np.float64)
            parts = screw_mesh(tris, centres, radius)

            # Idempotent cleanup of prior baked screw visuals.
            for vis in list(link.findall("visual")):
                if (vis.get("name") or "").startswith("g1d_visual_screw_"):
                    link.remove(vis)
            base_vis = link.find("visual")
            if base_vis is not None:
                if not base_vis.get("name"):
                    base_vis.set("name", "g1d_visual_metal")
                _set_visual_material(base_vis, "metal")

            for part_name, mesh_data in parts.items():
                scale, _lift, corners, _lean = SCREW_PARTS[part_name]
                dome_lift = 0.25 * scale * radius if part_name == "head" else 0.0
                rec = _mesh_data_to_stl_records(mesh_data, dome_lift=dome_lift, corners_per_fan=corners)
                if len(rec) == 0:
                    continue
                part_rel = f"{trim_subdir}/g1d_{link_name}_screw_{part_name}.STL"
                part_path = dest_dir / part_rel
                _write_binary_stl_records(part_path, rec, f"g1d {link_name} screw {part_name}")
                written.append(part_path)
                finish = "screw_steel" if part_name == "head" else "rubber"
                link.append(_make_visual_elem(f"g1d_visual_screw_{part_name}", part_rel, finish))

    # 4. Bake chassis front panel, sensor windows, rubber bumper, and top lidar puck onto AGV_link.
    agv = links.get("AGV_link")
    if agv is not None:
        src_rel = _link_source_mesh_filename(agv)
        if src_rel:
            src_path = _resolve_source_stl(dest_dir, src_rel, "AGV_link", fallback_mesh_dir)
            shell_tris = _read_binary_stl_records(src_path)["v"].astype(np.float64)
            panel, windows = panel_meshes(shell_tris)
            chassis_parts = (
                ("front_panel", panel, "gloss_black"),
                ("panel_windows", windows, "rubber"),
                ("bumper", bumper_mesh(), "rubber"),
                ("lidar", lidar_mesh(), "gloss_black"),
            )
            for vis in list(agv.findall("visual")):
                if (vis.get("name") or "") in _REQUIRED_CHASSIS_VISUALS:
                    agv.remove(vis)
            base_vis = agv.find("visual")
            if base_vis is not None:
                if not base_vis.get("name"):
                    base_vis.set("name", "g1d_visual_metal")
                _set_visual_material(base_vis, "metal")
            for part_name, mesh_data, finish in chassis_parts:
                rec = _mesh_data_to_stl_records(mesh_data)
                part_rel = f"{trim_subdir}/g1d_AGV_link_{part_name}.STL"
                part_path = dest_dir / part_rel
                _write_binary_stl_records(part_path, rec, f"g1d AGV_link {part_name}")
                written.append(part_path)
                agv.append(_make_visual_elem(f"g1d_visual_{part_name}", part_rel, finish))

    # Keep trim_dir only if files were actually written.
    if not written and trim_dir.exists() and not any(trim_dir.iterdir()):
        trim_dir.rmdir()
    return written
