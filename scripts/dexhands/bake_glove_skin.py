"""Pre-bake continuous tight-fit knit cloth glove meshes & soft-weight skinning tables.

Generates `glove_skin.npz` for `g1d_wuji_hand2_{1,2}_with_glove` so runtime rendering in
`env/robot_manager/robot_config/_g1d_dexhands.py` requires only `numpy` + `pxr` (no runtime
voxelization, no `trimesh`/`skimage`/`scipy` dependency at simulation time).

Design (verified across Open / Tight Fist / Pinch / Spread x 4 views):
- Retains all 7 official anatomical palm muscle fill covers on `{side}_wrist`
  (thenar, hypothenar, adductor_pollicis, midpalm, palm_{index,middle,ring}_cover)
  plus finger covers on their own finger bones; excludes only the 4 duplicate
  `*_palm_cover` shells attached to moving proximal finger bones.
- Independent per-component voxelization (palm + 5 fingers) with Taubin smoothing
  and nail-cap subtraction (zero inter-finger webbing, watertight shell).
- Soft-weight skinning on palm (`{side}_wrist` <-> `{side}_thumb_proximal/_abd`,
  capped at 55% in thumb-web, 100% rigid at wrist cuff) so the thumb web folds
  inward naturally during fist/pinch without protruding on the radial edge.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from kinematics import fk
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
import trimesh


def classify_part(lname: str, side: str = "r", owner: str | None = None) -> str | None:
    if not lname.startswith(f"{side}_") or lname == f"{side}_mount":
        return None
    if lname.endswith("_palm_cover"):
        return None
    key = owner or lname
    if key == f"{side}_wrist":
        return "palm"
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        if key.startswith(f"{side}_{finger}"):
            return finger
    return "palm"


def voxelize_tight_component(
    body_meshes: list[trimesh.Trimesh],
    nail_meshes: list[trimesh.Trimesh],
    *,
    pitch: float = 0.00085,
    close_r: int = 2,
    dilate_it: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    combined = trimesh.util.concatenate(body_meshes)
    pad = 0.006
    bmin = combined.bounds[0] - pad
    bmax = combined.bounds[1] + pad
    shape = np.ceil((bmax - bmin) / pitch).astype(int) + 1

    n_samples = min(90000, max(25000, int(combined.area * 3e7)))
    pts, _ = trimesh.sample.sample_surface(combined, n_samples)
    ijk = np.clip(np.round((pts - bmin) / pitch).astype(int), 0, shape - 1)
    grid = np.zeros(shape, dtype=bool)
    grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    s1 = ndimage.generate_binary_structure(3, 1)
    if dilate_it > 0:
        grid = ndimage.binary_dilation(grid, structure=s1, iterations=dilate_it)
    grid = ndimage.binary_fill_holes(grid)

    zz, yy, xx = np.ogrid[-close_r : close_r + 1, -close_r : close_r + 1, -close_r : close_r + 1]
    sph = (xx * xx + yy * yy + zz * zz) <= close_r * close_r
    grid = ndimage.binary_closing(grid, structure=sph)
    grid = ndimage.binary_fill_holes(grid)

    sdf = ndimage.gaussian_filter(grid.astype(np.float32), sigma=0.95)
    if nail_meshes:
        nc = trimesh.util.concatenate(nail_meshes)
        npts, _ = trimesh.sample.sample_surface(nc, 12000)
        nijk = np.clip(np.round((npts - bmin) / pitch).astype(int), 0, shape - 1)
        ngrid = np.zeros(shape, dtype=bool)
        ngrid[nijk[:, 0], nijk[:, 1], nijk[:, 2]] = True
        ngrid = ndimage.binary_dilation(ngrid, structure=s1, iterations=1)
        sdf[ngrid] = np.minimum(sdf[ngrid], 0.12)
        sdf = ndimage.gaussian_filter(sdf, sigma=0.45)

    verts, faces, _, _ = marching_cubes(sdf, level=0.47)
    verts = verts * pitch + bmin
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=-0.48, iterations=6)
    return mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32)


def build_tight_glove_parts(urdf_path: Path, side: str = "r") -> dict[str, tuple]:
    root = ET.parse(urdf_path).getroot()
    poses = fk(root, {})
    mount_name = f"{side}_mount"
    inv_mount = np.linalg.inv(poses[mount_name])
    hand_dir = urdf_path.parent
    parent_of = {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}

    parts: dict[str, dict] = {
        k: {"meshes": [], "nails": [], "bones": {}} for k in ("palm", "thumb", "index", "middle", "ring", "pinky")
    }
    for link in root.findall("link"):
        lname = link.get("name")
        if lname == mount_name:
            # Include distal mount neck (z <= -20.5 mm, covering the big round screw boss) in the
            # palm knit cuff so the sleeve terminates cleanly just above the dorsal QR code (~-19.5 mm).
            T = inv_mount @ poses[lname]
            for vis in link.findall("visual"):
                m_el = vis.find("geometry/mesh")
                if m_el is None:
                    continue
                mpath = hand_dir / m_el.get("filename")
                mesh = trimesh.load(mpath, force="mesh").copy()
                orig = vis.find("origin")
                T_vis = np.eye(4)
                if orig is not None:
                    xyz = [float(v) for v in orig.get("xyz", "0 0 0").split()]
                    rpy = [float(v) for v in orig.get("rpy", "0 0 0").split()]
                    T_vis[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
                    T_vis[:3, 3] = xyz
                mesh.apply_transform(T @ T_vis)
                f_z = mesh.vertices[mesh.faces, 2].mean(axis=1)
                keep = f_z <= -0.0205
                if keep.any():
                    sub = mesh.submesh([np.nonzero(keep)[0]], append=True)
                    parts["palm"]["meshes"].append(sub)
            continue
        owner = parent_of.get(lname, lname) if lname.endswith("_cover") else lname
        part = classify_part(lname, side, owner=owner)
        if part is None:
            continue
        T = inv_mount @ poses[lname]
        for vis in link.findall("visual"):
            m_el = vis.find("geometry/mesh")
            if m_el is None:
                continue
            vname = vis.get("name") or ""
            mpath = hand_dir / m_el.get("filename")
            mesh = trimesh.load(mpath, force="mesh").copy()
            orig = vis.find("origin")
            T_vis = np.eye(4)
            if orig is not None:
                xyz = [float(v) for v in orig.get("xyz", "0 0 0").split()]
                rpy = [float(v) for v in orig.get("rpy", "0 0 0").split()]
                T_vis[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
                T_vis[:3, 3] = xyz
            mesh.apply_transform(T @ T_vis)
            if vname.startswith("visual_nail_") or "nail_cap" in mpath.name:
                parts[part]["nails"].append(mesh)
            else:
                parts[part]["meshes"].append(mesh)
                pts, _ = trimesh.sample.sample_surface(mesh, min(250, max(50, len(mesh.faces) // 4)))
                parts[part]["bones"].setdefault(owner, []).append(pts)

    built = {}
    for pname, pdata in parts.items():
        if pname == "palm":
            verts, faces = voxelize_tight_component(pdata["meshes"], [], pitch=0.00085, close_r=2, dilate_it=1)
            wrist_name = f"{side}_wrist"
            t_prox = f"{side}_thumb_proximal"
            t_abd = f"{side}_thumb_proximal_abd"
            bone_names = [wrist_name]
            if t_prox in parts["thumb"]["bones"]:
                bone_names.append(t_prox)
            if t_abd in parts["thumb"]["bones"]:
                bone_names.append(t_abd)
            if len(bone_names) > 1:
                thumb_pts = np.concatenate(
                    [np.concatenate(parts["thumb"]["bones"][b], axis=0) for b in bone_names[1:]], axis=0
                )
                d_thumb = cKDTree(thumb_pts).query(verts)[0]
                w_spatial = np.exp(-((d_thumb / 0.015) ** 2))
                cuff_mask = np.clip((-verts[:, 2] - 0.028) / 0.015, 0.0, 1.0)
                w_t_total = np.clip(0.55 * w_spatial * cuff_mask, 0.0, 0.55)
                w_w = 1.0 - w_t_total
                if len(bone_names) == 3:
                    w = np.stack([w_w, 0.65 * w_t_total, 0.35 * w_t_total], axis=1)
                else:
                    w = np.stack([w_w, w_t_total], axis=1)
            else:
                w = np.ones((len(verts), 1), dtype=np.float64)
        else:
            verts, faces = voxelize_tight_component(
                pdata["meshes"], pdata["nails"], pitch=0.00080, close_r=2, dilate_it=1
            )
            bone_names = list(pdata["bones"].keys())
            bone_pts = [np.concatenate(pdata["bones"][b], axis=0) for b in bone_names]
            if f"{side}_wrist" not in bone_names and f"{side}_wrist" in parts["palm"]["bones"]:
                bone_names.append(f"{side}_wrist")
                bone_pts.append(np.concatenate(parts["palm"]["bones"][f"{side}_wrist"], axis=0))
            dists = np.stack([cKDTree(bp).query(verts)[0] for bp in bone_pts], axis=1)
            logits = -dists / 0.0040
            logits -= logits.max(axis=1, keepdims=True)
            w = np.exp(logits)
            w /= w.sum(axis=1, keepdims=True)

        k_top = min(4, len(bone_names))
        top_idx = np.argsort(-w, axis=1)[:, :k_top].astype(np.uint8)
        top_w = np.take_along_axis(w, top_idx, axis=1)
        top_w = (top_w / top_w.sum(axis=1, keepdims=True)).astype(np.float32)
        bind_inv = np.stack([np.linalg.inv(inv_mount @ poses[bn]) for bn in bone_names], axis=0).astype(np.float32)
        built[pname] = (verts, faces, bone_names, top_idx, top_w, bind_inv)
    return built


def bake_robot_glove_skin(robot_dir: Path, out_npz: Path | None = None) -> Path:
    urdf_path = robot_dir / "robot.urdf"
    target = out_npz or (robot_dir / "glove_skin.npz")
    payload: dict[str, np.ndarray] = {}
    keys = []
    for side in ("l", "r"):
        parts = build_tight_glove_parts(urdf_path, side=side)
        for pname, (verts, faces, bnames, top_i, top_w, bind_inv) in parts.items():
            key = f"{side}_{pname}"
            keys.append(key)
            payload[f"{key}__verts"] = verts
            payload[f"{key}__faces"] = faces
            payload[f"{key}__bones"] = np.array(bnames, dtype="U64")
            payload[f"{key}__top_idx"] = top_i
            payload[f"{key}__top_w"] = top_w
            payload[f"{key}__bind_inv"] = bind_inv
    payload["part_keys"] = np.array(keys, dtype="U32")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    np.savez_compressed(target, **payload)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for d in args.robot_dirs:
        out = bake_robot_glove_skin(d)
        print(f"BAKED {d.name}: {out} ({out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
