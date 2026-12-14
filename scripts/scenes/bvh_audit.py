#!/usr/bin/env python3
"""Cross-layer / cross-zone BVH overlap & penetration auditor for OpenUSD scenes.

Pure Python + NumPy + `pxr` (no Blender, no GPU required). Designed to run both as a
standalone Reviewer audit tool and inside per-scene `check_scene.py` offline gates.

Pipeline:
    1. Flatten visible render meshes (and/or `CollisionAPI` guide colliders) from an OpenUSD
       scene (`usd/scene.usda` or `.usd`/`.usda`/`.usdc`) into world-space triangles, tagging
       each mesh with its defining USD sublayer (`background.usdc`, `table.usdc`, `cars.usdc`,
       `articulated.usdc`, `props.usdc`, ...) and logical object group.
    2. Build an object-level top-down binary AABB BVH to find candidate overlapping mesh pairs
       across layers/zones (filtering out flush contacts with overlap < `min_depth_m`).
    3. For each candidate pair, crop triangles to the AABB intersection box, build a triangle-level
       binary BVH on the larger mesh, and run exact vectorized edge-against-triangle intersection
       plus ray-casting containment detection.
    4. Classify each finding as CRITICAL / WARNING, compute estimated penetration depth and
       world-space centroid, and write a deterministic JSON report.

Usage:
    python scripts/scenes/bvh_audit.py real2sim/scenes/real_scene4_school \\
        --mode collider --out real2sim/scenes/real_scene4_school/bvh_audit.json

    python scripts/scenes/bvh_audit.py real2sim/scenes/real_scene1_office \\
        --mode render --scope cross-layer --min-depth-mm 5 --fail-on critical
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

try:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
except ImportError as exc:  # pragma: no cover
    raise ImportError("pxr (usd-core or Isaac Sim) is required by bvh_audit.py") from exc


@dataclass
class SceneMesh:
    prim_path: str
    layer: str  # defining scene sublayer/reference display name (e.g. 'props.usdc')
    layer_id: str  # canonical layer identifier (prevents basename collisions across directories)
    zone: str  # logical scene zone prefix
    object_group: str  # logical parent object path to prevent self-submesh noise
    is_collider: bool
    points: np.ndarray  # (N, 3) float64 world space
    triangles: np.ndarray  # (F, 3) int64
    aabb_min: np.ndarray  # (3,) float64
    aabb_max: np.ndarray  # (3,) float64
    is_closed: bool | None = None  # lazily computed closed-manifold flag for ray-parity containment


@dataclass
class _BvhNode:
    aabb_min: np.ndarray
    aabb_max: np.ndarray
    left: _BvhNode | None = None
    right: _BvhNode | None = None
    indices: np.ndarray | None = None  # leaf item indices


# ---------------------------------------------------------------- Binary AABB BVH
def build_aabb_bvh(
    mins: np.ndarray,
    maxs: np.ndarray,
    *,
    leaf_size: int = 8,
    max_depth: int = 40,
) -> _BvhNode | None:
    """Build a top-down median-split binary BVH over N AABBs."""
    n = len(mins)
    if n == 0:
        return None
    centers = 0.5 * (mins + maxs)

    def _build(idxs: np.ndarray, depth: int) -> _BvhNode:
        bmin = mins[idxs].min(axis=0)
        bmax = maxs[idxs].max(axis=0)
        if len(idxs) <= leaf_size or depth >= max_depth:
            return _BvhNode(aabb_min=bmin, aabb_max=bmax, indices=idxs)
        c = centers[idxs]
        ext = c.max(axis=0) - c.min(axis=0)
        axis = int(np.argmax(ext))
        if ext[axis] <= 1e-12:
            return _BvhNode(aabb_min=bmin, aabb_max=bmax, indices=idxs)
        order = np.argsort(c[:, axis], kind="mergesort")
        mid = len(order) // 2
        left = _build(idxs[order[:mid]], depth + 1)
        right = _build(idxs[order[mid:]], depth + 1)
        return _BvhNode(aabb_min=bmin, aabb_max=bmax, left=left, right=right)

    return _build(np.arange(n, dtype=np.int64), 0)


def query_bvh_aabb(
    root: _BvhNode | None,
    q_min: np.ndarray,
    q_max: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    *,
    min_overlap: float = 0.0,
) -> list[int]:
    """Return all item indices whose AABB overlaps [q_min, q_max] by >= min_overlap on all 3 axes."""
    if root is None:
        return []
    hits: list[int] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if (
            min(float(q_max[0]), float(node.aabb_max[0])) - max(float(q_min[0]), float(node.aabb_min[0])) < min_overlap
            or min(float(q_max[1]), float(node.aabb_max[1])) - max(float(q_min[1]), float(node.aabb_min[1]))
            < min_overlap
            or min(float(q_max[2]), float(node.aabb_max[2])) - max(float(q_min[2]), float(node.aabb_min[2]))
            < min_overlap
        ):
            continue
        if node.indices is not None:
            idxs = node.indices
            ov = np.minimum(q_max[None, :], maxs[idxs]) - np.maximum(q_min[None, :], mins[idxs])
            keep = np.all(ov >= min_overlap, axis=1)
            if np.any(keep):
                hits.extend(idxs[keep].tolist())
        else:
            if node.left is not None:
                stack.append(node.left)
            if node.right is not None:
                stack.append(node.right)
    return hits


def query_bvh_self_pairs(
    root: _BvhNode | None,
    mins: np.ndarray,
    maxs: np.ndarray,
    *,
    min_overlap: float = 0.0,
) -> list[tuple[int, int]]:
    """Return all unique index pairs (i, j) with i < j whose AABBs overlap by >= min_overlap on all 3 axes."""
    if root is None:
        return []
    pairs: list[tuple[int, int]] = []
    for i in range(len(mins)):
        for j in query_bvh_aabb(root, mins[i], maxs[i], mins, maxs, min_overlap=min_overlap):
            if j > i:
                pairs.append((i, j))
    return pairs


# ---------------------------------------------------------------- Exact narrow-phase triangle geometry
def _edges_intersect_triangles(
    seg_p0: np.ndarray,
    seg_p1: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    *,
    eps_t: float = 1e-5,
    eps_bary: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Möller-Trumbore segment vs triangle interior intersection.

    For K pairs of (segment [p0, p1], triangle (v0, v1, v2)), returns:
        hit_mask (K,) bool, hit_points (M, 3) float64, penetration_depths (M,) float64
    """
    d = seg_p1 - seg_p0  # (K, 3)
    e1 = tri_v1 - tri_v0
    e2 = tri_v2 - tri_v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-12
    inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)

    s = seg_p0 - tri_v0
    u = inv_a * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv_a * np.einsum("ij,ij->i", d, q)
    t = inv_a * np.einsum("ij,ij->i", e2, q)

    hit = valid & (u > eps_bary) & (v > eps_bary) & (u + v < 1.0 - eps_bary) & (t > eps_t) & (t < 1.0 - eps_t)
    if not np.any(hit):
        return hit, np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    p_hit = seg_p0[hit] + t[hit, None] * d[hit]
    # Geometric depth: smaller distance of the two segment endpoints to the pierced triangle's plane.
    tri_n = np.cross(e1[hit], e2[hit])
    tri_n_norm = np.linalg.norm(tri_n, axis=1, keepdims=True)
    unit_n = tri_n / np.maximum(tri_n_norm, 1e-15)
    d0 = np.abs(np.einsum("ij,ij->i", seg_p0[hit] - tri_v0[hit], unit_n))
    d1 = np.abs(np.einsum("ij,ij->i", seg_p1[hit] - tri_v0[hit], unit_n))
    depths = np.minimum(d0, d1)
    return hit, p_hit, depths


def _mesh_is_closed(mesh: SceneMesh) -> bool:
    """Check whether `mesh` is topologically closed (every welded undirected edge has even incidence >= 2)."""
    if mesh.is_closed is not None:
        return mesh.is_closed
    if len(mesh.triangles) < 4:
        mesh.is_closed = False
        return False
    # Weld coincident vertices (handles flat-shaded unwelded boxes cleanly).
    _, inv = np.unique(np.round(mesh.points, 5), axis=0, return_inverse=True)
    wt = inv[mesh.triangles]
    # Drop degenerate triangles with repeated vertices.
    keep = (wt[:, 0] != wt[:, 1]) & (wt[:, 1] != wt[:, 2]) & (wt[:, 2] != wt[:, 0])
    wt = wt[keep]
    if len(wt) < 4:
        mesh.is_closed = False
        return False
    e0 = np.sort(wt[:, [0, 1]], axis=1)
    e1 = np.sort(wt[:, [1, 2]], axis=1)
    e2 = np.sort(wt[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    n_v = int(inv.max()) + 1
    keys = edges[:, 0].astype(np.int64) * n_v + edges[:, 1].astype(np.int64)
    _, counts = np.unique(keys, return_counts=True)
    # Closed solid: every edge is shared by an even number of faces (typically 2).
    mesh.is_closed = bool(np.all((counts % 2) == 0))
    return mesh.is_closed


def _point_inside_mesh_raycast(
    point: np.ndarray,
    pts: np.ndarray,
    tris: np.ndarray,
    *,
    is_closed: bool | None = None,
) -> bool:
    """Bidirectional odd-even ray-casting containment check using 3 opposing ray pairs (majority vote).

    Requires BOTH +d and -d rays to have odd crossing counts along an axis, mathematically eliminating
    false positives on open single-sided architectural planes (ceilings, walls, floor sheets).
    """
    if is_closed is False or len(tris) < 4:
        return False
    v0 = pts[tris[:, 0]]
    v1 = pts[tris[:, 1]]
    v2 = pts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    # Three non-axis-aligned unit ray axes; each axis is tested bidirectionally (+d and -d).
    rays = np.array(
        [
            [0.9231, 0.3117, 0.2252],
            [-0.2719, 0.9142, 0.3004],
            [0.1945, -0.3511, 0.9159],
        ],
        dtype=np.float64,
    )
    votes = 0
    for d in rays:
        d = d / np.linalg.norm(d)
        h = np.cross(np.broadcast_to(d, e2.shape), e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > 1e-12
        inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        s = point[None, :] - v0
        u = inv_a * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = inv_a * np.einsum("ij,ij->i", np.broadcast_to(d, q.shape), q)
        t = inv_a * np.einsum("ij,ij->i", e2, q)
        in_tri = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        hits_pos = int(np.sum(in_tri & (t > 1e-7)))
        hits_neg = int(np.sum(in_tri & (t < -1e-7)))
        if (hits_pos % 2 == 1) and (hits_neg % 2 == 1):
            votes += 1
    return votes >= 2


def _check_strict_containment(
    mesh_a: SceneMesh,
    mesh_b: SceneMesh,
    ov_ext: np.ndarray,
    min_ov: float,
    truncated: bool = False,
) -> dict[str, Any] | None:
    """Check whether mesh_a is strictly contained inside closed mesh_b, or vice versa."""
    a_in_b_aabb = bool(
        np.all(mesh_a.aabb_min >= mesh_b.aabb_min - 1e-5) and np.all(mesh_a.aabb_max <= mesh_b.aabb_max + 1e-5)
    )
    b_in_a_aabb = bool(
        np.all(mesh_b.aabb_min >= mesh_a.aabb_min - 1e-5) and np.all(mesh_b.aabb_max <= mesh_a.aabb_max + 1e-5)
    )
    if a_in_b_aabb and _mesh_is_closed(mesh_b):
        pt = mesh_a.points.mean(axis=0)
        if _point_inside_mesh_raycast(pt, mesh_b.points, mesh_b.triangles, is_closed=True):
            return {
                "kind": "containment",
                "estimated_depth_m": round(min_ov, 4),
                "aabb_overlap_m": [round(float(x), 4) for x in ov_ext],
                "intersecting_tri_pairs": 0,
                "centroid_xyz": [round(float(x), 4) for x in pt],
                "truncated": truncated,
            }
    if b_in_a_aabb and _mesh_is_closed(mesh_a):
        pt = mesh_b.points.mean(axis=0)
        if _point_inside_mesh_raycast(pt, mesh_a.points, mesh_a.triangles, is_closed=True):
            return {
                "kind": "containment",
                "estimated_depth_m": round(min_ov, 4),
                "aabb_overlap_m": [round(float(x), 4) for x in ov_ext],
                "intersecting_tri_pairs": 0,
                "centroid_xyz": [round(float(x), 4) for x in pt],
                "truncated": truncated,
            }
    return None


def _sat_min_overlap_depth(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    sub_a_v: np.ndarray,
    sub_b_v: np.ndarray,
    min_ov: float,
    *,
    max_axes: int = 64,
) -> float:
    """Compute a mathematically sound upper bound on separation depth via SAT projection.

    For any unit vector u, translating mesh B by ov(u) along +/-u completely separates the two
    meshes in 3D, so true penetration depth is always <= min_u ov(u). Evaluating the dominant
    unique face normals of the overlap triangles eliminates false depth inflation from tilted
    world-space AABBs and in-plane grazing edges (e.g. float32 flush contacts on angled planes).
    """
    normals_list: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
    for tri_v in (sub_a_v, sub_b_v):
        if len(tri_v) == 0:
            continue
        fn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
        fn_len = np.linalg.norm(fn, axis=1)
        keep = fn_len > 1e-12
        if not np.any(keep):
            continue
        u = fn[keep] / fn_len[keep, None]
        # Canonicalize hemisphere so u and -u collapse onto one axis.
        flip = (
            (u[:, 0] < -1e-6)
            | ((np.abs(u[:, 0]) <= 1e-6) & (u[:, 1] < -1e-6))
            | ((np.abs(u[:, 0]) <= 1e-6) & (np.abs(u[:, 1]) <= 1e-6) & (u[:, 2] < 0.0))
        )
        u[flip] = -u[flip]
        normals_list.append(u)

    all_u = np.vstack(normals_list)
    _, uniq_idx, counts = np.unique(np.round(all_u, 3), axis=0, return_index=True, return_counts=True)
    if len(uniq_idx) > max_axes:
        top = np.argsort(-counts)[:max_axes]
        uniq_idx = uniq_idx[top]
    axes = all_u[uniq_idx]
    axes = axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-15)

    best = float(min_ov)
    # Chunk axes to keep peak memory small even on multi-million-vertex scene layers.
    step = 16
    for s in range(0, len(axes), step):
        u_blk = axes[s : s + step]  # (B, 3)
        pa = pts_a @ u_blk.T
        pb = pts_b @ u_blk.T
        ov = np.minimum(pa.max(axis=0), pb.max(axis=0)) - np.maximum(pa.min(axis=0), pb.min(axis=0))
        blk_min = float(np.min(ov))
        if blk_min < best:
            best = blk_min
            if best <= 0.0:
                return 0.0
    return max(0.0, best)


def narrow_phase_pair(
    mesh_a: SceneMesh,
    mesh_b: SceneMesh,
    *,
    min_depth_m: float = 0.005,
    max_tri_pairs: int = 150_000,
) -> dict[str, Any] | None:
    """Exact triangle-BVH narrow-phase intersection and containment test for a mesh pair."""
    ov_lo = np.maximum(mesh_a.aabb_min, mesh_b.aabb_min)
    ov_hi = np.minimum(mesh_a.aabb_max, mesh_b.aabb_max)
    ov_ext = ov_hi - ov_lo
    min_ov = float(np.min(ov_ext))
    if min_ov < min_depth_m:
        return None

    # Crop triangles of both meshes to those whose triangle AABB intersects the overlap box.
    ta_v = mesh_a.points[mesh_a.triangles]  # (Fa, 3, 3)
    ta_min = ta_v.min(axis=1)
    ta_max = ta_v.max(axis=1)
    keep_a = np.all((ta_max >= ov_lo[None, :] - 1e-7) & (ta_min <= ov_hi[None, :] + 1e-7), axis=1)

    tb_v = mesh_b.points[mesh_b.triangles]  # (Fb, 3, 3)
    tb_min = tb_v.min(axis=1)
    tb_max = tb_v.max(axis=1)
    keep_b = np.all((tb_max >= ov_lo[None, :] - 1e-7) & (tb_min <= ov_hi[None, :] + 1e-7), axis=1)

    sub_a_v = ta_v[keep_a]
    sub_b_v = tb_v[keep_b]

    # Case 1: One mesh has no triangles in overlap box -> check strict containment!
    if len(sub_a_v) == 0 or len(sub_b_v) == 0:
        return _check_strict_containment(mesh_a, mesh_b, ov_ext, min_ov, truncated=False)

    # Case 2: Build triangle-level binary BVH on the larger cropped mesh and query from the smaller one.
    sub_a_min, sub_a_max = ta_min[keep_a], ta_max[keep_a]
    sub_b_min, sub_b_max = tb_min[keep_b], tb_max[keep_b]

    swapped = False
    if len(sub_a_v) > len(sub_b_v):
        swapped = True
        q_v, q_min, q_max = sub_b_v, sub_b_min, sub_b_max
        t_v, t_min, t_max = sub_a_v, sub_a_min, sub_a_max
    else:
        q_v, q_min, q_max = sub_a_v, sub_a_min, sub_a_max
        t_v, t_min, t_max = sub_b_v, sub_b_min, sub_b_max

    tri_bvh = build_aabb_bvh(t_min, t_max, leaf_size=12, max_depth=28)
    pair_q: list[int] = []
    pair_t: list[int] = []
    truncated = False
    for qi in range(len(q_v)):
        hits = query_bvh_aabb(tri_bvh, q_min[qi], q_max[qi], t_min, t_max, min_overlap=0.0)
        if not hits:
            continue
        if len(pair_q) + len(hits) > max_tri_pairs:
            rem = max_tri_pairs - len(pair_q)
            if rem > 0:
                pair_q.extend([qi] * rem)
                pair_t.extend(hits[:rem])
            truncated = True
            break
        pair_q.extend([qi] * len(hits))
        pair_t.extend(hits)

    if not pair_q:
        # Rotated or subdivided enclosing shell may have zero overlapping triangle AABBs with an inner object.
        return _check_strict_containment(mesh_a, mesh_b, ov_ext, min_ov, truncated=truncated)

    iq = np.asarray(pair_q, dtype=np.int64)
    it = np.asarray(pair_t, dtype=np.int64)
    qa = q_v[iq]  # (P, 3, 3)
    tb = t_v[it]  # (P, 3, 3)
    if swapped:
        qa, tb = tb, qa

    hit_pts_list: list[np.ndarray] = []
    depths_list: list[np.ndarray] = []
    pair_hit_mask = np.zeros(len(iq), dtype=bool)

    # Test all 3 edges of A against B, and all 3 edges of B against A.
    for e0, e1 in ((0, 1), (1, 2), (2, 0)):
        hm, pts_h, dep_h = _edges_intersect_triangles(qa[:, e0], qa[:, e1], tb[:, 0], tb[:, 1], tb[:, 2])
        pair_hit_mask |= hm
        if len(pts_h):
            hit_pts_list.append(pts_h)
            depths_list.append(dep_h)

        hm2, pts_h2, dep_h2 = _edges_intersect_triangles(tb[:, e0], tb[:, e1], qa[:, 0], qa[:, 1], qa[:, 2])
        pair_hit_mask |= hm2
        if len(pts_h2):
            hit_pts_list.append(pts_h2)
            depths_list.append(dep_h2)

    n_tri_pairs = int(np.sum(pair_hit_mask))
    if n_tri_pairs == 0 or not hit_pts_list:
        # Handle coplanar-aligned volumetric overlaps & containment ONLY on closed solid meshes.
        strict = _check_strict_containment(mesh_a, mesh_b, ov_ext, min_ov, truncated=truncated)
        if strict is not None:
            return strict
        if not (_mesh_is_closed(mesh_a) and _mesh_is_closed(mesh_b)):
            return None
        ov_mid = 0.5 * (ov_lo + ov_hi)
        offsets = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.2, 0.15, 0.1],
                [-0.2, -0.15, 0.1],
                [0.15, -0.2, -0.15],
                [-0.15, 0.2, -0.15],
            ],
            dtype=np.float64,
        )
        for off in offsets:
            probe = ov_mid + off * (0.5 * ov_ext)
            if _point_inside_mesh_raycast(
                probe, mesh_a.points, mesh_a.triangles, is_closed=True
            ) and _point_inside_mesh_raycast(probe, mesh_b.points, mesh_b.triangles, is_closed=True):
                a_in_b = bool(
                    np.all(mesh_a.aabb_min >= mesh_b.aabb_min - 1e-5)
                    and np.all(mesh_a.aabb_max <= mesh_b.aabb_max + 1e-5)
                )
                b_in_a = bool(
                    np.all(mesh_b.aabb_min >= mesh_a.aabb_min - 1e-5)
                    and np.all(mesh_b.aabb_max <= mesh_a.aabb_max + 1e-5)
                )
                sat_depth = _sat_min_overlap_depth(mesh_a.points, mesh_b.points, sub_a_v, sub_b_v, min_ov)
                if sat_depth < min_depth_m:
                    return None
                return {
                    "kind": "containment" if (a_in_b or b_in_a) else "coplanar_overlap",
                    "estimated_depth_m": round(sat_depth, 4),
                    "aabb_overlap_m": [round(float(x), 4) for x in ov_ext],
                    "intersecting_tri_pairs": 0,
                    "centroid_xyz": [round(float(x), 4) for x in probe],
                    "truncated": truncated,
                }
        return None

    all_hits = np.vstack(hit_pts_list)
    all_depths = np.concatenate(depths_list)
    # Cap edge penetration depth by SAT directional overlap across dominant face normals so tilted
    # AABBs and in-plane float32 flush grazes cannot exaggerate penetration depth.
    sat_depth = _sat_min_overlap_depth(mesh_a.points, mesh_b.points, sub_a_v, sub_b_v, min_ov)
    est_depth = min(float(np.percentile(all_depths, 95)), sat_depth)
    if est_depth < min_depth_m:
        return None

    return {
        "kind": "mesh_intersection",
        "estimated_depth_m": round(est_depth, 4),
        "aabb_overlap_m": [round(float(x), 4) for x in ov_ext],
        "intersecting_tri_pairs": n_tri_pairs,
        "centroid_xyz": [round(float(x), 4) for x in all_hits.mean(axis=0)],
        "truncated": truncated,
    }


# ---------------------------------------------------------------- USD scene extraction
def _fan_triangulate(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if len(counts) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    if np.all(counts == 3):
        return indices.reshape(-1, 3)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris = [
        [indices[s], indices[s + k], indices[s + k + 1]] for s, n in zip(starts, counts) for k in range(1, int(n) - 1)
    ]
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def _canonical_layer_id(layer: Sdf.Layer) -> str:
    real = layer.realPath or layer.identifier
    if real and not real.startswith("anon:"):
        try:
            return str(Path(real).resolve())
        except Exception:
            return real
    return layer.identifier or ""


def _collect_direct_scene_layers(stage: Usd.Stage) -> dict[str, str]:
    """Map canonical layer IDs of direct scene sublayers & root-layer references/payloads to display names.

    This ensures meshes deep inside referenced assets (e.g. `Assets/.../object.usdz`) are attributed
    to the scene layer that placed them (`props.usdc`, `background.usdc`, ...) rather than colliding
    under the generic basename `object.usdz`, and prevents `scene.usda` `over` specs from masking
    the defining sublayer.
    """
    root_layer = stage.GetRootLayer()
    root_dir = Path(root_layer.realPath).parent if root_layer.realPath else Path.cwd()
    raw_ids: list[str] = []

    def _resolve_asset(asset_path: str) -> str | None:
        if not asset_path:
            return None
        resolved = root_layer.ComputeAbsolutePath(asset_path) or str((root_dir / asset_path).resolve())
        try:
            return str(Path(resolved).resolve())
        except Exception:
            return resolved

    for sp in root_layer.subLayerPaths:
        rid = _resolve_asset(sp)
        if rid and rid not in raw_ids:
            raw_ids.append(rid)

    def _walk_spec(spec: Sdf.PrimSpec) -> None:
        for ref_list in (spec.referenceList, spec.payloadList):
            for item in ref_list.GetAddedOrExplicitItems():
                rid = _resolve_asset(item.assetPath)
                if rid and rid not in raw_ids:
                    raw_ids.append(rid)
        for child in spec.nameChildren:
            _walk_spec(child)

    for child in root_layer.rootPrims:
        _walk_spec(child)

    # Disambiguate display names if two distinct direct scene layers share the same filename.
    base_counts: dict[str, int] = {}
    for rid in raw_ids:
        bn = Path(rid).name
        base_counts[bn] = base_counts.get(bn, 0) + 1

    out: dict[str, str] = {}
    for rid in raw_ids:
        p = Path(rid)
        out[rid] = f"{p.parent.name}/{p.name}" if base_counts[p.name] > 1 and p.parent.name else p.name
    return out


def _defining_layer_info(
    prim: Usd.Prim,
    direct_layers: dict[str, str],
    root_id: str,
) -> tuple[str, str]:
    """Return `(display_name, canonical_id)` of the scene layer authoring `prim`."""
    # Walk from prim up through ancestors (starting at the owning instance prim for instance proxies).
    cur = prim
    while cur and cur.IsValid() and cur.IsInstanceProxy():
        cur = cur.GetParent()

    if direct_layers:
        p = cur
        while p and p.IsValid() and str(p.GetPath()) != "/":
            stack = p.GetPrimStack()
            # Prefer Sdf.SpecifierDef over Sdf.SpecifierOver in direct scene layers.
            best_over: tuple[str, str] | None = None
            for spec in stack:
                lid = _canonical_layer_id(spec.layer)
                if lid in direct_layers:
                    if spec.specifier == Sdf.SpecifierDef:
                        return direct_layers[lid], lid
                    if best_over is None:
                        best_over = (direct_layers[lid], lid)
            if best_over is not None:
                return best_over
            p = p.GetParent()

    # Single-layer stage or prim defined directly on root layer: use strongest non-anon defining spec.
    stack = cur.GetPrimStack() if cur and cur.IsValid() else []
    for want_def in (True, False):
        for spec in stack:
            if want_def and spec.specifier != Sdf.SpecifierDef:
                continue
            lid = _canonical_layer_id(spec.layer)
            if lid and not lid.startswith("anon:"):
                return Path(lid).name, lid
    if root_id and not root_id.startswith("anon:"):
        return Path(root_id).name, root_id
    parts = [p for p in str(prim.GetPath()).split("/") if p]
    name = parts[1] if len(parts) > 1 else "root"
    return name, name


def _tessellate_gprim(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert a UsdGeom.Mesh or analytical Gprim (Cube, Cylinder, Sphere, Capsule) to local (pts, tris)."""
    if prim.IsA(UsdGeom.Mesh):
        usd_mesh = UsdGeom.Mesh(prim)
        raw_pts = usd_mesh.GetPointsAttr().Get()
        raw_counts = usd_mesh.GetFaceVertexCountsAttr().Get()
        raw_indices = usd_mesh.GetFaceVertexIndicesAttr().Get()
        if not raw_pts or not raw_counts or not raw_indices:
            return None
        pts = np.asarray(raw_pts, dtype=np.float64)
        tris = _fan_triangulate(np.asarray(raw_counts, dtype=np.int64), np.asarray(raw_indices, dtype=np.int64))
        if len(tris) == 0:
            return None
        if usd_mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            tris = tris[:, ::-1]
        return pts, tris

    if prim.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) * 0.5
        pts = np.array(
            [
                [-s, -s, -s],
                [s, -s, -s],
                [s, s, -s],
                [-s, s, -s],
                [-s, -s, s],
                [s, -s, s],
                [s, s, s],
                [-s, s, s],
            ],
            dtype=np.float64,
        )
        tris = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [1, 2, 6],
                [1, 6, 5],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.int64,
        )
        return pts, tris

    if prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        r = float(cyl.GetRadiusAttr().Get() or 1.0)
        h = float(cyl.GetHeightAttr().Get() or 2.0) * 0.5
        axis = str(cyl.GetAxisAttr().Get() or "Z").upper()
        n = 20
        ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        c, s = r * np.cos(ang), r * np.sin(ang)
        pts = np.vstack(
            [
                np.column_stack([c, s, np.full(n, -h)]),
                np.column_stack([c, s, np.full(n, h)]),
                np.array([[0.0, 0.0, -h], [0.0, 0.0, h]]),
            ]
        )
        if axis == "X":
            pts = pts[:, [2, 0, 1]]
        elif axis == "Y":
            pts = pts[:, [0, 2, 1]]
        tris = []
        bot_c, top_c = 2 * n, 2 * n + 1
        for i in range(n):
            j = (i + 1) % n
            tris.append([bot_c, j, i])
            tris.append([top_c, n + i, n + j])
            tris.append([i, j, n + j])
            tris.append([i, n + j, n + i])
        return pts, np.asarray(tris, dtype=np.int64)

    if prim.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
        nu, nv = 16, 10
        pts_list = [[0.0, 0.0, -r]]
        for iv in range(1, nv):
            phi = -0.5 * np.pi + np.pi * iv / nv
            cp, sp = np.cos(phi), np.sin(phi)
            for iu in range(nu):
                th = 2.0 * np.pi * iu / nu
                pts_list.append([r * cp * np.cos(th), r * cp * np.sin(th), r * sp])
        pts_list.append([0.0, 0.0, r])
        tris = []
        top_idx = len(pts_list) - 1
        for iu in range(nu):
            j = (iu + 1) % nu
            tris.append([0, 1 + j, 1 + iu])
            base_last = 1 + (nv - 2) * nu
            tris.append([top_idx, base_last + iu, base_last + j])
        for iv in range(nv - 2):
            b0 = 1 + iv * nu
            b1 = 1 + (iv + 1) * nu
            for iu in range(nu):
                j = (iu + 1) % nu
                tris.append([b0 + iu, b0 + j, b1 + j])
                tris.append([b0 + iu, b1 + j, b1 + iu])
        return np.asarray(pts_list, dtype=np.float64), np.asarray(tris, dtype=np.int64)

    return None


def _zone_and_group(prim_path: str, group_depth: int = 3) -> tuple[str, str]:
    parts = [p for p in prim_path.split("/") if p]
    if (
        len(parts) >= 3
        and parts[1].lower() == "background"
        and parts[2].lower()
        in (
            "cars",
            "articulated",
            "props",
            "furniture",
        )
    ):
        zone = "/" + "/".join(parts[:3])
    else:
        zone = "/" + "/".join(parts[:2]) if len(parts) >= 2 else prim_path
    # Logical object group: e.g. /World/Props/Cup_01 (depth 3) or /World/Background/Furniture/Chair_01 (depth 4)
    if len(parts) >= 4 and parts[1].lower() in ("background", "furniture", "zones"):
        depth = max(group_depth, 4)
    else:
        depth = group_depth
    # If this mesh is directly under the zone (e.g. /World/Background/Floor), keep its full prim path as its own group.
    if len(parts) <= depth:
        group = "/" + "/".join(parts)
    else:
        group = "/" + "/".join(parts[:depth])
    return zone, group


def resolve_stage_path(scene_or_usd: Path) -> Path:
    p = Path(scene_or_usd)
    if p.is_dir():
        cand = p / "usd" / "scene.usda"
        if cand.is_file():
            return cand
        for ext in ("*.usda", "*.usdc", "*.usd"):
            found = sorted(p.glob(ext))
            if found:
                return found[0]
        raise FileNotFoundError(f"No USD scene found under directory: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"USD file not found: {p}")
    return p


def extract_scene_meshes(
    stage_path: Path,
    *,
    mode: str = "render",
    group_depth: int = 3,
    ignore_patterns: list[str] | None = None,
) -> tuple[list[SceneMesh], set[str]]:
    """Extract world-space meshes from an OpenUSD stage for BVH overlap auditing."""
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {stage_path}")
    cache = UsdGeom.XformCache()
    compiled_ignore = [re.compile(pat) for pat in (ignore_patterns or [])]
    direct_layers = _collect_direct_scene_layers(stage)
    root_id = _canonical_layer_id(stage.GetRootLayer())

    meshes: list[SceneMesh] = []
    layers_seen: set[str] = set()
    layer_ids_seen: set[str] = set()

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not (
            prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Sphere)
        ):
            continue
        prim_path = str(prim.GetPath())
        if any(rx.search(prim_path) for rx in compiled_ignore):
            continue

        img = UsdGeom.Imageable(prim)
        has_col_api = bool(prim.HasAPI(UsdPhysics.CollisionAPI))
        col_enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() if has_col_api else False
        is_collider = has_col_api and (col_enabled is not False)
        purpose = img.ComputePurpose()
        is_render = (not has_col_api) and (purpose in ("default", "render"))

        if mode == "render":
            if not is_render or img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
        elif mode == "collider":
            if not is_collider:
                continue
        elif mode == "both":
            if not is_collider and (not is_render or img.ComputeVisibility() == UsdGeom.Tokens.invisible):
                continue
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected render|collider|both")

        geom = _tessellate_gprim(prim)
        if geom is None:
            continue
        pts, tris = geom

        world = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
        pts_w = pts @ world[:3, :3].T + world[:3, 3]
        if not np.all(np.isfinite(pts_w)):
            continue

        layer, layer_id = _defining_layer_info(prim, direct_layers, root_id)
        layers_seen.add(layer)
        layer_ids_seen.add(layer_id)
        zone, group = _zone_and_group(prim_path, group_depth=group_depth)
        meshes.append(
            SceneMesh(
                prim_path=prim_path,
                layer=layer,
                layer_id=layer_id,
                zone=zone,
                object_group=group,
                is_collider=is_collider,
                points=pts_w,
                triangles=tris,
                aabb_min=pts_w.min(axis=0),
                aabb_max=pts_w.max(axis=0),
            )
        )
    return meshes, layers_seen


# ---------------------------------------------------------------- Top-level audit entry point
def audit_stage(
    scene_or_usd: Path,
    *,
    mode: str = "render",
    scope: str = "cross-layer",
    min_depth_m: float = 0.005,
    critical_depth_m: float = 0.020,
    group_depth: int = 3,
    ignore_patterns: list[str] | None = None,
    max_tri_pairs: int = 150_000,
) -> dict[str, Any]:
    """Run full cross-layer / cross-zone BVH overlap & penetration audit on a USD scene.

    `scope`:
        - `"cross-layer"`: audit pairs authored in different USD sublayers (or different `/World/<Zone>`
          if the stage has only a single layer).
        - `"cross-zone"`: audit pairs belonging to different `/World/<Zone>` subtrees.
        - `"all"`: audit all pairs belonging to different logical `object_group`s.
    """
    t0 = time.perf_counter()
    stage_path = resolve_stage_path(scene_or_usd)
    meshes, layers_seen = extract_scene_meshes(
        stage_path,
        mode=mode,
        group_depth=group_depth,
        ignore_patterns=ignore_patterns,
    )

    if not meshes:
        return {
            "stage": str(stage_path),
            "mode": mode,
            "scope": scope,
            "meshes_audited": 0,
            "layers": [],
            "broadphase_pairs": 0,
            "summary": {"total": 0, "critical": 0, "warning": 0},
            "findings": [],
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    # If scope is cross-layer on a single-layer stage, automatically fall back to cross-zone so it remains useful.
    effective_scope = scope
    distinct_layer_ids = {m.layer_id for m in meshes}
    if scope == "cross-layer" and len(distinct_layer_ids) <= 1:
        effective_scope = "cross-zone"

    mins = np.vstack([m.aabb_min for m in meshes])
    maxs = np.vstack([m.aabb_max for m in meshes])
    root = build_aabb_bvh(mins, maxs, leaf_size=8)
    raw_pairs = query_bvh_self_pairs(root, mins, maxs, min_overlap=min_depth_m)

    candidate_pairs: list[tuple[int, int]] = []
    for i, j in raw_pairs:
        ma, mb = meshes[i], meshes[j]
        if ma.object_group == mb.object_group:
            continue
        if mode == "both" and ma.is_collider != mb.is_collider:
            # Don't compare a visual mesh against a collider proxy.
            continue
        if effective_scope == "cross-layer" and ma.layer_id == mb.layer_id:
            continue
        if effective_scope == "cross-zone" and ma.zone == mb.zone:
            continue
        candidate_pairs.append((i, j))

    findings: list[dict[str, Any]] = []
    for i, j in candidate_pairs:
        ma, mb = meshes[i], meshes[j]
        hit = narrow_phase_pair(ma, mb, min_depth_m=min_depth_m, max_tri_pairs=max_tri_pairs)
        if hit is None:
            continue
        sev = "CRITICAL" if hit["kind"] == "containment" or hit["estimated_depth_m"] >= critical_depth_m else "WARNING"
        findings.append(
            {
                "severity": sev,
                "kind": hit["kind"],
                "prim_a": ma.prim_path,
                "layer_a": ma.layer,
                "zone_a": ma.zone,
                "prim_b": mb.prim_path,
                "layer_b": mb.layer,
                "zone_b": mb.zone,
                "estimated_depth_m": hit["estimated_depth_m"],
                "aabb_overlap_m": hit["aabb_overlap_m"],
                "intersecting_tri_pairs": hit["intersecting_tri_pairs"],
                "centroid_xyz": hit["centroid_xyz"],
                "truncated": hit["truncated"],
            }
        )

    sev_rank = {"CRITICAL": 0, "WARNING": 1}
    findings.sort(key=lambda f: (sev_rank.get(f["severity"], 9), -f["estimated_depth_m"], f["prim_a"], f["prim_b"]))

    n_crit = sum(1 for f in findings if f["severity"] == "CRITICAL")
    n_warn = sum(1 for f in findings if f["severity"] == "WARNING")
    return {
        "stage": str(stage_path),
        "mode": mode,
        "scope": effective_scope,
        "min_depth_m": min_depth_m,
        "critical_depth_m": critical_depth_m,
        "meshes_audited": len(meshes),
        "layers": sorted(layers_seen),
        "broadphase_pairs": len(candidate_pairs),
        "summary": {"total": len(findings), "critical": n_crit, "warning": n_warn},
        "findings": findings,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path, help="Scene directory (real2sim/scenes/<scene>) or .usd/.usda/.usdc file")
    parser.add_argument("--mode", choices=("render", "collider", "both"), default="render")
    parser.add_argument("--scope", choices=("cross-layer", "cross-zone", "all"), default="cross-layer")
    parser.add_argument(
        "--min-depth-mm", type=float, default=5.0, help="Ignore overlaps shallower than this (mm, default 5)"
    )
    parser.add_argument(
        "--critical-depth-mm",
        type=float,
        default=20.0,
        help="Threshold for CRITICAL penetration severity (mm, default 20)",
    )
    parser.add_argument(
        "--group-depth", type=int, default=3, help="Prim path depth for logical object grouping (default 3)"
    )
    parser.add_argument(
        "--ignore", action="append", default=[], help="Regex pattern of prim paths to skip (repeatable)"
    )
    parser.add_argument("--max-tri-pairs", type=int, default=150_000, help="Cap triangle-pair checks per object pair")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument(
        "--fail-on",
        choices=("none", "critical", "warning"),
        default="none",
        help="Exit non-zero if findings meet threshold (default: none)",
    )
    parser.add_argument("--top", type=int, default=15, help="Max findings to print to stdout summary (default: 15)")
    args = parser.parse_args(argv)

    report = audit_stage(
        args.scene,
        mode=args.mode,
        scope=args.scope,
        min_depth_m=args.min_depth_mm / 1000.0,
        critical_depth_m=args.critical_depth_mm / 1000.0,
        group_depth=args.group_depth,
        ignore_patterns=args.ignore,
        max_tri_pairs=args.max_tri_pairs,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    s = report["summary"]
    print(
        f"BVH AUDIT [{report['mode']}/{report['scope']}] {report['stage']}: "
        f"meshes={report['meshes_audited']} layers={len(report['layers'])} "
        f"broadphase_pairs={report['broadphase_pairs']} -> "
        f"total={s['total']} (CRITICAL={s['critical']}, WARNING={s['warning']}) "
        f"in {report['elapsed_s']:.2f}s"
    )
    for f in report["findings"][: args.top]:
        print(
            f"  [{f['severity']:8s}] {f['estimated_depth_m'] * 1000:6.1f}mm "
            f"({f['kind']}, {f['intersecting_tri_pairs']} tris) "
            f"{f['layer_a']}:{f['prim_a']} <-> {f['layer_b']}:{f['prim_b']} @ {f['centroid_xyz']}"
        )
    if len(report["findings"]) > args.top:
        print(f"  ... ({len(report['findings']) - args.top} more; see --out JSON)")

    if args.fail_on == "critical" and s["critical"] > 0:
        return 1
    if args.fail_on == "warning" and s["total"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
