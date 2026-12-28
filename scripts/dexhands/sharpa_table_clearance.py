"""Exact 68-link URDF collision-hull tabletop clearance auditor for G1-D Sharpa Wave W01 SE.

Evaluates EVERY arm, wrist, palm, and finger collision mesh/cylinder across both arms (`left_*` and `right_*`,
68 links total) against a rectangular tabletop footprint (`x in [-x_half, +x_half]`, `y in [y_front, y_back]`,
top surface `z = table_z`).

Key guarantees:
- Compact per-link support-hull vertices + exact conservative radial pad (`pad_m`) are precomputed directly from
  `real2sim/robot/g1d_sharpa_wave_w01_se/robot.urdf` and its STL collision meshes into
  `sharpa_w01_se_collision_hulls.json`, so live 5090 Slurm runs and LFS-less CI checkouts achieve sub-millimeter
  conservative accuracy with zero runtime STL/LFS dependency.
- Exact convex-hull edge-clipping against the table boundary planes (`y = y_front`, `y = y_back`, `x = ±x_half`)
  ensures long links straddling the table edge (such as `wrist_pitch_link` or `wrist_yaw_link`) never slip between
  vertices.
- Automatically resolves fixed-joint child links (`*_hand_wrist`, `*_hand_C_MC`, `*_elastomer`) through their movable
  parent link when Isaac Sim merges fixed joints into a single rigid body.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import struct
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
URDF_DIR = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
URDF_PATH = URDF_DIR / "robot.urdf"
HULLS_JSON_PATH = Path(__file__).resolve().with_name("sharpa_w01_se_collision_hulls.json")

# ShenZhen Lab (`real_scene5_shenzhen_lab`) tabletop footprint: 1.20 x 0.60 m centered at (0, -0.30), top at z=0.75 m.
SHENZHEN_ROOM_POS = (0.0, -0.30, 0.0)
SHENZHEN_TABLE_Z = 0.75
SHENZHEN_TABLE_Y_FRONT = -0.60
SHENZHEN_TABLE_Y_BACK = 0.00
SHENZHEN_TABLE_X_HALF = 0.60

MIN_ARM_HAND_TABLE_CLEARANCE_MM = 8.0


def room_world_to_desk_transform(
    room_pos: Any = None,
    room_ori: Any = None,
    *,
    canonical_room_pos: tuple[float, float, float] = SHENZHEN_ROOM_POS,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(R_inv, t_inv)` mapping world points `pw` into desk-canonical frame (`p_desk = pw @ R_inv.T + t_inv`).

    When `room_pos` and `room_ori` are None (or match canonical Shenzhen lab pose), returns None (identity fast path).
    """
    if room_pos is None and room_ori is None:
        return None
    rp = np.asarray(canonical_room_pos if room_pos is None else room_pos, dtype=np.float64).reshape(3)
    canon = np.asarray(canonical_room_pos, dtype=np.float64).reshape(3)
    if room_ori is None:
        rot_m = np.eye(3, dtype=np.float64)
    else:
        w, x, y, z = np.asarray(room_ori, dtype=np.float64).reshape(4)
        rot_m = Rotation.from_quat([x, y, z, w]).as_matrix()
    if np.allclose(rp, canon, atol=1e-7) and np.allclose(rot_m, np.eye(3), atol=1e-7):
        return None
    r_inv = rot_m.T
    t_inv = canon - r_inv @ rp
    return r_inv, t_inv


def _read_stl_vertices(path: Path) -> np.ndarray | None:
    """Read binary or ASCII STL vertex coordinates; return None if missing or a git-lfs pointer."""
    if not path.exists():
        return None
    data = path.read_bytes()
    if data[:5] == b"solid" and len(data) < 2000 and b"git-lfs" in data:
        return None
    if len(data) >= 84:
        ntri = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + ntri * 50:
            dtype = np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("a", "<u2")])
            arr = np.frombuffer(data[84:], dtype=dtype)
            return np.unique(arr["v"].reshape(-1, 3).astype(np.float64), axis=0)
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            verts.append([float(x) for x in s.split()[1:4]])
    if not verts:
        return None
    return np.unique(np.asarray(verts, dtype=np.float64), axis=0)


def _fib_sphere(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def _greedy_support_subset(
    hull_verts: np.ndarray, *, max_err_m: float = 0.00025, max_k: int = 96
) -> tuple[np.ndarray, float]:
    """Select <= max_k convex-hull vertices minimizing directional error; return (subset, conservative_pad_m)."""
    dirs = np.vstack([_fib_sphere(480), np.eye(3), -np.eye(3)])
    proj = hull_verts @ dirs.T
    target = proj.max(axis=0)
    chosen = list(np.unique(np.concatenate([np.argmax(hull_verts, axis=0), np.argmin(hull_verts, axis=0)])))
    cur = proj[chosen].max(axis=0)
    while len(chosen) < min(max_k, len(hull_verts)):
        diff = target - cur
        worst_d = int(np.argmax(diff))
        if diff[worst_d] <= max_err_m:
            break
        best_v = int(np.argmax(proj[:, worst_d]))
        if best_v in chosen:
            break
        chosen.append(best_v)
        cur = np.maximum(cur, proj[best_v])
    subset = hull_verts[chosen]
    # Verify conservative pad against a dense 1,000-direction Fibonacci sphere (+0.05 mm safety cushion)
    test_dirs = np.vstack([_fib_sphere(1000), np.eye(3), -np.eye(3)])
    err_m = float(max(0.0, ((hull_verts @ test_dirs.T).max(axis=0) - (subset @ test_dirs.T).max(axis=0)).max()))
    return subset, round(err_m + 5e-5, 6)


def _tf_matrix(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    mat[:3, 3] = xyz
    return mat


def _link_group(link_name: str) -> str:
    if any(k in link_name for k in ("shoulder", "elbow")):
        return "arm"
    if "wrist" in link_name:
        return "wrist"
    if "hand_C_MC" in link_name:
        return "palm"
    return "fingers"


def build_collision_hulls_from_urdf(urdf_path: Path = URDF_PATH) -> dict[str, Any]:
    """Extract deduplicated compact collision hulls + fixed-parent transforms for all 68 arm/hand links."""
    urdf_dir = urdf_path.parent
    root = ET.parse(urdf_path).getroot()

    # Map child_link -> (parent_link, is_fixed, T_parent_to_child)
    parent_map: dict[str, tuple[str, bool, np.ndarray]] = {}
    for joint in root.findall("joint"):
        pa = joint.find("parent").get("link")
        ch = joint.find("child").get("link")
        orig = joint.find("origin")
        xyz = np.array([float(x) for x in orig.get("xyz", "0 0 0").split()]) if orig is not None else np.zeros(3)
        rpy = np.array([float(x) for x in orig.get("rpy", "0 0 0").split()]) if orig is not None else np.zeros(3)
        parent_map[ch] = (pa, joint.get("type") == "fixed", _tf_matrix(xyz, rpy))

    def resolve_movable_parent(link_name: str) -> tuple[str, np.ndarray]:
        cur = link_name
        tf = np.eye(4, dtype=np.float64)
        while cur in parent_map and parent_map[cur][1]:
            pa, _, t_step = parent_map[cur]
            tf = t_step @ tf
            cur = pa
        return cur, tf

    meshes_out: dict[str, dict[str, Any]] = {}
    links_out: dict[str, dict[str, Any]] = {}

    for link in root.findall("link"):
        name = link.get("name", "")
        if not name.startswith(("left_", "right_")):
            continue
        cols = link.findall("collision")
        if not cols:
            continue
        col = cols[0]
        orig = col.find("origin")
        xyz = np.array([float(x) for x in orig.get("xyz", "0 0 0").split()]) if orig is not None else np.zeros(3)
        rpy = np.array([float(x) for x in orig.get("rpy", "0 0 0").split()]) if orig is not None else np.zeros(3)
        t_col = _tf_matrix(xyz, rpy)

        geom = col.find("geometry")
        mesh_el = geom.find("mesh") if geom is not None else None
        cyl_el = geom.find("cylinder") if geom is not None else None
        if mesh_el is not None:
            mesh_key = mesh_el.get("filename")
            if mesh_key not in meshes_out:
                verts = _read_stl_vertices(urdf_dir / mesh_key)
                if verts is None:
                    raise RuntimeError(f"STL mesh missing or LFS pointer: {urdf_dir / mesh_key}")
                hull_v = verts[ConvexHull(verts).vertices]
                sub_v, pad_m = _greedy_support_subset(hull_v)
                meshes_out[mesh_key] = {
                    "pad_m": pad_m,
                    "verts": np.round(sub_v, 5).tolist(),
                }
        elif cyl_el is not None:
            r = float(cyl_el.get("radius"))
            length = float(cyl_el.get("length"))
            mesh_key = f"cylinder:{r:.5f}:{length:.5f}"
            if mesh_key not in meshes_out:
                ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
                cpts = np.vstack(
                    [
                        np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, -length / 2.0)]),
                        np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, +length / 2.0)]),
                    ]
                )
                # 24-gon inscribed in radius r has sagitta r * (1 - cos(pi/24)) ≈ 0.26 mm
                pad_m = round(float(r * (1.0 - np.cos(np.pi / 24.0)) + 5e-5), 6)
                meshes_out[mesh_key] = {
                    "pad_m": pad_m,
                    "verts": np.round(cpts, 5).tolist(),
                }
        else:
            continue

        parent_mov, t_parent = resolve_movable_parent(name)
        entry: dict[str, Any] = {
            "mesh": mesh_key,
            "group": _link_group(name),
            "parent_movable": parent_mov,
        }
        if not np.allclose(t_col, np.eye(4), atol=1e-7):
            entry["col_tf"] = np.round(t_col, 6).tolist()
        if parent_mov != name:
            entry["parent_tf"] = np.round(t_parent, 6).tolist()
        links_out[name] = entry

    return {
        "urdf": "real2sim/robot/g1d_sharpa_wave_w01_se/robot.urdf",
        "meshes": meshes_out,
        "links": links_out,
    }


@lru_cache(maxsize=1)
def load_collision_hulls() -> dict[str, dict[str, Any]]:
    """Load precomputed link local-frame collision hull vertices and parent transforms."""
    raw = json.loads(HULLS_JSON_PATH.read_text(encoding="utf-8"))
    meshes = {k: (np.asarray(v["verts"], dtype=np.float64), float(v["pad_m"])) for k, v in raw["meshes"].items()}
    out: dict[str, dict[str, Any]] = {}
    for lname, meta in raw["links"].items():
        pts, pad_m = meshes[meta["mesh"]]
        if "col_tf" in meta:
            t_col = np.asarray(meta["col_tf"], dtype=np.float64)
            pts = pts @ t_col[:3, :3].T + t_col[:3, 3]
        parent_tf = np.asarray(meta["parent_tf"], dtype=np.float64) if "parent_tf" in meta else None
        out[lname] = {
            "verts": pts,
            "pad_m": pad_m,
            "group": str(meta["group"]),
            "parent_movable": str(meta["parent_movable"]),
            "parent_tf": parent_tf,
        }
    return out


def _edge_plane_min_z(
    pw: np.ndarray,
    axis: int,
    plane_val: float,
    other_axis: int,
    other_min: float,
    other_max: float,
) -> tuple[float, np.ndarray | None]:
    """Minimum z (and xyz point) along convex-hull segments crossing `pw[:, axis] == plane_val` within other bounds."""
    neg = pw[:, axis] < plane_val
    pos = pw[:, axis] > plane_val
    if not (np.any(neg) and np.any(pos)):
        return np.inf, None
    pn = pw[neg]
    pp = pw[pos]
    da = pp[None, :, axis] - pn[:, None, axis]
    t = (plane_val - pn[:, None, axis]) / np.maximum(da, 1e-12)
    other = pn[:, None, other_axis] + t * (pp[None, :, other_axis] - pn[:, None, other_axis])
    valid = (other >= other_min) & (other <= other_max)
    if not np.any(valid):
        return np.inf, None
    z_int = pn[:, None, 2] + t * (pp[None, :, 2] - pn[:, None, 2])
    z_masked = np.where(valid, z_int, np.inf)
    flat_idx = int(np.argmin(z_masked))
    z_best = float(z_masked.reshape(-1)[flat_idx])
    if not np.isfinite(z_best):
        return np.inf, None
    i_n, i_p = divmod(flat_idx, pp.shape[0])
    t_best = float(t[i_n, i_p])
    pt = pn[i_n] + t_best * (pp[i_p] - pn[i_n])
    return z_best, pt


def _corner_face_min_z(
    pw: np.ndarray,
    cx: float,
    cy: float,
) -> tuple[float, np.ndarray | None]:
    """Minimum z of convex hull `pw` along the vertical line `(x, y) == (cx, cy)`."""
    if len(pw) < 4:
        return np.inf, None
    try:
        simplices = ConvexHull(pw).simplices
    except Exception:
        return np.inf, None
    best_z = np.inf
    for tri in simplices:
        p0, p1, p2 = pw[tri[0]], pw[tri[1]], pw[tri[2]]
        v0x, v0y = p1[0] - p0[0], p1[1] - p0[1]
        v1x, v1y = p2[0] - p0[0], p2[1] - p0[1]
        det = v0x * v1y - v1x * v0y
        if abs(det) < 1e-12:
            continue
        dx, dy = cx - p0[0], cy - p0[1]
        u = (dx * v1y - v1x * dy) / det
        v = (v0x * dy - dx * v0y) / det
        if u >= -1e-9 and v >= -1e-9 and (u + v) <= 1.0 + 1e-9:
            z = float(p0[2] + u * (p1[2] - p0[2]) + v * (p2[2] - p0[2]))
            if z < best_z:
                best_z = z
    if not np.isfinite(best_z):
        return np.inf, None
    return best_z, np.array([cx, cy, best_z], dtype=np.float64)


def link_table_clearance_mm(
    pts_world: np.ndarray,
    *,
    pad_m: float = 0.0,
    table_z: float = SHENZHEN_TABLE_Z,
    y_front: float = SHENZHEN_TABLE_Y_FRONT,
    y_back: float = SHENZHEN_TABLE_Y_BACK,
    x_half: float = SHENZHEN_TABLE_X_HALF,
) -> tuple[float | None, np.ndarray | None]:
    """Return conservative `(clearance_mm, worst_xyz)` of a link's world hull over the tabletop, or `(None, None)`."""
    if len(pts_world) == 0:
        return None, None
    yf = y_front - pad_m
    yb = y_back + pad_m
    xh = x_half + pad_m

    # Fast horizontal AABB reject
    xmin = float(pts_world[:, 0].min())
    xmax = float(pts_world[:, 0].max())
    ymin = float(pts_world[:, 1].min())
    ymax = float(pts_world[:, 1].max())
    if ymax < yf or ymin > yb or xmax < -xh or xmin > xh:
        return None, None

    over = (pts_world[:, 1] >= yf) & (pts_world[:, 1] <= yb) & (np.abs(pts_world[:, 0]) <= xh)
    best_z = np.inf
    best_pt: np.ndarray | None = None
    if np.any(over):
        cand = pts_world[over]
        idx = int(np.argmin(cand[:, 2]))
        best_z = float(cand[idx, 2])
        best_pt = cand[idx].copy()

    # Exact convex-hull edge intersections with the 4 vertical tabletop boundary planes
    for axis, plane_val, other_axis, omin, omax in (
        (1, yf, 0, -xh, xh),
        (1, yb, 0, -xh, xh),
        (0, -xh, 1, yf, yb),
        (0, xh, 1, yf, yb),
    ):
        z_e, pt_e = _edge_plane_min_z(pts_world, axis, plane_val, other_axis, omin, omax)
        if z_e < best_z:
            best_z = z_e
            best_pt = pt_e

    # Exact convex-hull face intersections with any tabletop corner line inside the link's XY AABB
    for cx, cy in ((-xh, yf), (xh, yf), (-xh, yb), (xh, yb)):
        if xmin <= cx <= xmax and ymin <= cy <= ymax:
            z_c, pt_c = _corner_face_min_z(pts_world, cx, cy)
            if z_c < best_z:
                best_z = z_c
                best_pt = pt_c

    if not np.isfinite(best_z) or best_pt is None:
        return None, None
    return float((best_z - pad_m - table_z) * 1000.0), best_pt


def _as_transform(pose_val: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert either a 4x4 transform matrix or `(pos_3, quat_wxyz)` into `(rot_3x3, pos_3)`."""
    if isinstance(pose_val, tuple) and len(pose_val) == 2:
        pos = np.asarray(pose_val[0], dtype=np.float64).reshape(3)
        q_or_r = np.asarray(pose_val[1], dtype=np.float64)
        if q_or_r.shape == (3, 3):
            return q_or_r, pos
        w, x, y, z = q_or_r.reshape(4)
        rot = Rotation.from_quat([x, y, z, w]).as_matrix()
        return rot, pos
    mat = np.asarray(pose_val, dtype=np.float64)
    if mat.shape == (4, 4):
        return mat[:3, :3], mat[:3, 3]
    if mat.shape == (7,):
        w, x, y, z = mat[3:7]
        return Rotation.from_quat([x, y, z, w]).as_matrix(), mat[:3]
    raise ValueError(f"Unsupported pose shape: {mat.shape}")


def measure_arm_hand_table_clearance(
    link_poses_w: dict[str, Any],
    *,
    table_z: float = SHENZHEN_TABLE_Z,
    y_front: float = SHENZHEN_TABLE_Y_FRONT,
    y_back: float = SHENZHEN_TABLE_Y_BACK,
    x_half: float = SHENZHEN_TABLE_X_HALF,
    room_pos: Any = None,
    room_ori: Any = None,
) -> dict[str, Any]:
    """Compute exact conservative tabletop clearance across all 68 arm, wrist, palm, and finger links."""
    hulls = load_collision_hulls()
    pose_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    desk_tf = room_world_to_desk_transform(room_pos, room_ori)

    def get_rt(name: str) -> tuple[np.ndarray, np.ndarray] | None:
        if name in pose_cache:
            return pose_cache[name]
        if name in link_poses_w:
            rt = _as_transform(link_poses_w[name])
            pose_cache[name] = rt
            return rt
        return None

    min_clr = 999.0
    worst_link = "none"
    worst_xyz = [0.0, 0.0, float(table_z + 0.999)]
    overlapping = 0
    resolved = 0
    per_group = {"arm": 999.0, "wrist": 999.0, "palm": 999.0, "fingers": 999.0}

    for lname, entry in hulls.items():
        rt = get_rt(lname)
        if rt is None and entry["parent_tf"] is not None:
            parent_rt = get_rt(entry["parent_movable"])
            if parent_rt is not None:
                p_rot, p_pos = parent_rt
                t_rel = entry["parent_tf"]
                rt = (p_rot @ t_rel[:3, :3], p_pos + p_rot @ t_rel[:3, 3])
                pose_cache[lname] = rt
        if rt is None:
            continue
        resolved += 1
        rot, pos = rt
        pw = entry["verts"] @ rot.T + pos
        if desk_tf is not None:
            r_inv, t_inv = desk_tf
            pw = pw @ r_inv.T + t_inv
        clr_mm, pt_w = link_table_clearance_mm(
            pw,
            pad_m=entry["pad_m"],
            table_z=table_z,
            y_front=y_front,
            y_back=y_back,
            x_half=x_half,
        )
        if clr_mm is None:
            continue
        overlapping += 1
        grp = entry["group"]
        if clr_mm < per_group[grp]:
            per_group[grp] = clr_mm
        if clr_mm < min_clr:
            min_clr = clr_mm
            worst_link = lname
            if pt_w is not None:
                worst_xyz = [round(float(pt_w[0]), 4), round(float(pt_w[1]), 4), round(float(pt_w[2]), 4)]

    return {
        "min_clearance_mm": round(float(min_clr), 2),
        "worst_link": worst_link,
        "worst_xyz": worst_xyz,
        "overlapping_links": int(overlapping),
        "resolved_links": int(resolved),
        "per_group_min_mm": {k: round(float(v), 2) for k, v in per_group.items()},
    }


def measure_articulation_table_clearance(
    art: Any,
    origin: np.ndarray,
    *,
    table_z: float = SHENZHEN_TABLE_Z,
    y_front: float = SHENZHEN_TABLE_Y_FRONT,
    y_back: float = SHENZHEN_TABLE_Y_BACK,
    x_half: float = SHENZHEN_TABLE_X_HALF,
    room_pos: Any = None,
    room_ori: Any = None,
) -> dict[str, Any]:
    """Fast live Isaac Sim wrapper reading `art.data.body_link_pose_w[0]` in one tensor transfer."""
    from env.environment.isaaclab_compat import pose_wxyz

    names = list(getattr(art, "body_names", []) or [])
    if not names:
        raise RuntimeError("sharpa_table_clearance: articulation has empty body_names")
    raw_poses = pose_wxyz(art.data.body_link_pose_w[0])
    if hasattr(raw_poses, "detach"):
        poses_np = raw_poses.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        poses_np = np.asarray(raw_poses, dtype=np.float64)
    origin_np = np.asarray(origin, dtype=np.float64).reshape(3)
    hulls = load_collision_hulls()
    wanted = set(hulls.keys()) | {e["parent_movable"] for e in hulls.values()}
    link_poses_w: dict[str, np.ndarray] = {}
    for idx, name in enumerate(names):
        if name in wanted:
            p7 = poses_np[idx].copy()
            p7[:3] -= origin_np
            link_poses_w[name] = p7
    res = measure_arm_hand_table_clearance(
        link_poses_w,
        table_z=table_z,
        y_front=y_front,
        y_back=y_back,
        x_half=x_half,
        room_pos=room_pos,
        room_ori=room_ori,
    )
    if res["resolved_links"] == 0:
        raise RuntimeError("sharpa_table_clearance: 0/68 arm/hand links resolved from articulation body_names")
    return res


def main() -> None:
    data = build_collision_hulls_from_urdf(URDF_PATH)
    HULLS_JSON_PATH.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    n_links = len(data["links"])
    n_meshes = len(data["meshes"])
    max_pad = max(float(m["pad_m"]) for m in data["meshes"].values()) * 1000.0
    print(
        f"[sharpa_table_clearance] wrote {HULLS_JSON_PATH} ({HULLS_JSON_PATH.stat().st_size / 1024:.1f} KB): "
        f"{n_links} links, {n_meshes} unique meshes, max_pad={max_pad:.3f} mm"
    )


if __name__ == "__main__":
    main()
