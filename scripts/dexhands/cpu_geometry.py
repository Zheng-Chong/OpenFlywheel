"""Pure-CPU geometric primitives, STL convex-hull loading, and URDF forward kinematics.

Adapted under the MIT License from dexagent1/DexAgent
(https://github.com/dexagent1/DexAgent) for CPU validation without Isaac Sim,
MuJoCo, trimesh, or Open3D runtime dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from scripts.dexhands import kinematics as dex_kin
from scripts.dexhands.hand_registry import DexHandSpec, get_dexhand_spec

try:
    from src import ofw_native as _ofw_native
except Exception:  # pragma: no cover - optional native extension
    _ofw_native = None


def _normalize_T(T: np.ndarray | None) -> np.ndarray:
    if T is None:
        return np.eye(4, dtype=np.float64)
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform matrix, got {arr.shape}")
    return arr


def _world_to_local(points: np.ndarray, T_world: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    if T_world is None:
        return pts, np.eye(3, dtype=np.float64)
    T = _normalize_T(T_world)
    R = T[:3, :3]
    t = T[:3, 3]
    local = (pts - t) @ R
    return local, R


def _points_to_triangles_dist(points: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum Euclidean distance & closest point from points [N, 3] to triangles [F, 3, 3]."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    n = len(pts)
    if len(tris) == 0:
        return np.full(n, np.inf, dtype=np.float64), np.zeros((n, 3), dtype=np.float64)

    if _ofw_native is not None and _ofw_native.HAS_NATIVE_KIN_GEOM:
        return _ofw_native.points_to_triangles_dist(pts, tris)

    a = tris[:, 0, :]  # [F, 3]
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    ab = b - a
    ac = c - a

    d11 = np.einsum("fi,fi->f", ab, ab)
    d12 = np.einsum("fi,fi->f", ab, ac)
    d22 = np.einsum("fi,fi->f", ac, ac)

    best_d2 = np.full(n, np.inf, dtype=np.float64)
    best_cp = np.zeros((n, 3), dtype=np.float64)

    # Chunk points to keep memory bounded even for large meshes
    chunk = max(1, min(64, n))
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        p = pts[s:e, None, :]  # [B, 1, 3]
        ap = p - a[None, :, :]  # [B, F, 3]
        bp = p - b[None, :, :]
        cp_v = p - c[None, :, :]

        d1 = np.einsum("bfi,fi->bf", ap, ab)
        d2 = np.einsum("bfi,fi->bf", ap, ac)
        d3 = np.einsum("bfi,fi->bf", bp, ab)
        d4 = np.einsum("bfi,fi->bf", bp, ac)
        d5 = np.einsum("bfi,fi->bf", cp_v, ab)
        d6 = np.einsum("bfi,fi->bf", cp_v, ac)

        # Region masks (Ericson real-time collision detection ClosestPtPointTriangle)
        out_cp = np.empty((e - s, len(tris), 3), dtype=np.float64)

        # Vertex region A
        mask_a = (d1 <= 0.0) & (d2 <= 0.0)
        out_cp[mask_a] = np.broadcast_to(a[None, :, :], out_cp.shape)[mask_a]

        # Vertex region B
        mask_b = (~mask_a) & (d3 >= 0.0) & (d4 <= d3)
        out_cp[mask_b] = np.broadcast_to(b[None, :, :], out_cp.shape)[mask_b]

        # Edge AB
        vc = d1 * d4 - d3 * d2
        mask_ab = (~mask_a) & (~mask_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        v_ab = np.divide(d1, np.maximum(d1 - d3, 1e-18))
        cp_ab = a[None, :, :] + v_ab[:, :, None] * ab[None, :, :]
        out_cp[mask_ab] = cp_ab[mask_ab]

        # Vertex region C
        mask_c = (~mask_a) & (~mask_b) & (~mask_ab) & (d6 >= 0.0) & (d5 <= d6)
        out_cp[mask_c] = np.broadcast_to(c[None, :, :], out_cp.shape)[mask_c]

        # Edge AC
        vb = d5 * d2 - d1 * d6
        mask_ac = (~mask_a) & (~mask_b) & (~mask_ab) & (~mask_c) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        w_ac = np.divide(d2, np.maximum(d2 - d6, 1e-18))
        cp_ac = a[None, :, :] + w_ac[:, :, None] * ac[None, :, :]
        out_cp[mask_ac] = cp_ac[mask_ac]

        # Edge BC
        va = d3 * d6 - d5 * d4
        mask_bc = (
            (~mask_a)
            & (~mask_b)
            & (~mask_ab)
            & (~mask_c)
            & (~mask_ac)
            & (va <= 0.0)
            & ((d4 - d3) >= 0.0)
            & ((d5 - d6) >= 0.0)
        )
        num_bc = d4 - d3
        den_bc = num_bc + (d5 - d6)
        w_bc = np.divide(num_bc, np.maximum(den_bc, 1e-18))
        cp_bc = b[None, :, :] + w_bc[:, :, None] * (c - b)[None, :, :]
        out_cp[mask_bc] = cp_bc[mask_bc]

        # Face interior
        mask_face = ~(mask_a | mask_b | mask_ab | mask_c | mask_ac | mask_bc)
        denom = np.maximum(va + vb + vc, 1e-18)
        v_f = vb / denom
        w_f = vc / denom
        cp_face = a[None, :, :] + v_f[:, :, None] * ab[None, :, :] + w_f[:, :, None] * ac[None, :, :]
        out_cp[mask_face] = cp_face[mask_face]

        diff = p - out_cp
        d2_all = np.einsum("bfi,bfi->bf", diff, diff)
        best_idx = np.argmin(d2_all, axis=1)
        row_idx = np.arange(e - s)
        best_d2[s:e] = d2_all[row_idx, best_idx]
        best_cp[s:e] = out_cp[row_idx, best_idx]

    del d11, d12, d22
    return np.sqrt(np.maximum(best_d2, 0.0)), best_cp


@dataclass(frozen=True)
class PrimitiveGeom:
    """Base class for analytic and convex-hull CPU collision geometries."""

    T: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))

    def _effective_T(self, T_world: np.ndarray | None) -> np.ndarray:
        if T_world is None:
            return _normalize_T(self.T)
        return _normalize_T(T_world) @ _normalize_T(self.T)

    def bounds_radius(self) -> float:
        raise NotImplementedError

    def world_bounding_sphere(self, T_world: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        T_eff = self._effective_T(T_world)
        return T_eff[:3, 3].copy(), float(self.bounds_radius())

    def local_signed_distance(self, pts_local: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def local_closest_points(self, pts_local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (signed_dist [N], closest_local [N,3], outward_normal_local [N,3])."""
        raise NotImplementedError

    def signed_distance(self, points: np.ndarray, T_world: np.ndarray | None = None) -> np.ndarray:
        T_eff = self._effective_T(T_world)
        pts_local, _ = _world_to_local(points, T_eff)
        return self.local_signed_distance(pts_local)

    def closest_points(
        self,
        points: np.ndarray,
        T_world: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T_eff = self._effective_T(T_world)
        pts_local, R = _world_to_local(points, T_eff)
        dists, cp_local, n_local = self.local_closest_points(pts_local)
        cp_world = cp_local @ R.T + T_eff[:3, 3]
        n_world = n_local @ R.T
        n_norm = np.linalg.norm(n_world, axis=1, keepdims=True)
        n_world = np.divide(n_world, np.maximum(n_norm, 1e-12))
        return dists, cp_world, n_world

    def surface_samples(self, n: int = 64, T_world: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True)
class SphereGeom(PrimitiveGeom):
    radius: float = 0.01

    def bounds_radius(self) -> float:
        return float(self.radius)

    def local_signed_distance(self, pts_local: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pts_local, axis=1) - float(self.radius)

    def local_closest_points(self, pts_local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        norms = np.linalg.norm(pts_local, axis=1, keepdims=True)
        dirs = np.where(norms > 1e-12, pts_local / np.maximum(norms, 1e-12), np.array([[0.0, 0.0, 1.0]]))
        cp = dirs * float(self.radius)
        sd = norms[:, 0] - float(self.radius)
        return sd, cp, dirs

    def surface_samples(self, n: int = 64, T_world: np.ndarray | None = None) -> np.ndarray:
        T_eff = self._effective_T(T_world)
        idx = np.arange(max(1, n), dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * idx / len(idx))
        theta = np.pi * (1.0 + 5.0**0.5) * idx
        pts = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)
        pts *= float(self.radius)
        return pts @ T_eff[:3, :3].T + T_eff[:3, 3]


@dataclass(frozen=True)
class BoxGeom(PrimitiveGeom):
    half_extents: tuple[float, float, float] = (0.01, 0.01, 0.01)

    def bounds_radius(self) -> float:
        return float(np.linalg.norm(self.half_extents))

    def local_signed_distance(self, pts_local: np.ndarray) -> np.ndarray:
        b = np.asarray(self.half_extents, dtype=np.float64)
        q = np.abs(pts_local) - b[None, :]
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    def local_closest_points(self, pts_local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = np.asarray(self.half_extents, dtype=np.float64)
        q = np.abs(pts_local) - b[None, :]
        sd = self.local_signed_distance(pts_local)
        cp = np.clip(pts_local, -b[None, :], b[None, :])
        normals = np.zeros_like(pts_local)

        is_out = np.max(q, axis=1) > 0.0
        if np.any(is_out):
            diff = pts_local[is_out] - cp[is_out]
            dn = np.linalg.norm(diff, axis=1, keepdims=True)
            normals[is_out] = np.divide(diff, np.maximum(dn, 1e-12))

        if np.any(~is_out):
            p_in = pts_local[~is_out]
            q_in = q[~is_out]
            axis = np.argmax(q_in, axis=1)
            cp_in = p_in.copy()
            n_in = np.zeros_like(p_in)
            rows = np.arange(len(p_in))
            sgn = np.where(p_in[rows, axis] >= 0.0, 1.0, -1.0)
            cp_in[rows, axis] = sgn * b[axis]
            n_in[rows, axis] = sgn
            cp[~is_out] = cp_in
            normals[~is_out] = n_in
        return sd, cp, normals

    def surface_samples(self, n: int = 64, T_world: np.ndarray | None = None) -> np.ndarray:
        T_eff = self._effective_T(T_world)
        hx, hy, hz = self.half_extents
        corners = np.array(
            [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
            dtype=np.float64,
        )
        face_centers = np.array(
            [
                [hx, 0.0, 0.0],
                [-hx, 0.0, 0.0],
                [0.0, hy, 0.0],
                [0.0, -hy, 0.0],
                [0.0, 0.0, hz],
                [0.0, 0.0, -hz],
            ],
            dtype=np.float64,
        )
        rng = np.random.default_rng(0)
        extra = max(0, int(n) - len(corners) - len(face_centers))
        pts_list = [corners, face_centers]
        if extra > 0:
            rand = rng.uniform(-1.0, 1.0, size=(extra, 3))
            face_idx = rng.integers(0, 6, size=extra)
            for i, f in enumerate(face_idx):
                ax = f // 2
                rand[i, ax] = 1.0 if f % 2 == 0 else -1.0
            rand *= np.asarray(self.half_extents)[None, :]
            pts_list.append(rand)
        pts = np.concatenate(pts_list, axis=0)
        return pts @ T_eff[:3, :3].T + T_eff[:3, 3]


@dataclass(frozen=True)
class CapsuleGeom(PrimitiveGeom):
    radius: float = 0.01
    half_length: float = 0.015
    axis: str = "z"

    def _axis_idx(self) -> int:
        return {"x": 0, "y": 1, "z": 2}[self.axis]

    def bounds_radius(self) -> float:
        return float(self.half_length + self.radius)

    def local_signed_distance(self, pts_local: np.ndarray) -> np.ndarray:
        ax = self._axis_idx()
        p_proj = np.zeros_like(pts_local)
        p_proj[:, ax] = np.clip(pts_local[:, ax], -float(self.half_length), float(self.half_length))
        return np.linalg.norm(pts_local - p_proj, axis=1) - float(self.radius)

    def local_closest_points(self, pts_local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ax = self._axis_idx()
        seg = np.zeros_like(pts_local)
        seg[:, ax] = np.clip(pts_local[:, ax], -float(self.half_length), float(self.half_length))
        diff = pts_local - seg
        dist = np.linalg.norm(diff, axis=1, keepdims=True)
        fallback = np.zeros_like(diff)
        fallback[:, (ax + 1) % 3] = 1.0
        n_local = np.where(dist > 1e-12, diff / np.maximum(dist, 1e-12), fallback)
        cp = seg + n_local * float(self.radius)
        return dist[:, 0] - float(self.radius), cp, n_local

    def endpoints_world(self, T_world: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        T_eff = self._effective_T(T_world)
        ax = self._axis_idx()
        e = np.zeros(3, dtype=np.float64)
        e[ax] = float(self.half_length)
        a = T_eff[:3, :3] @ (-e) + T_eff[:3, 3]
        b = T_eff[:3, :3] @ e + T_eff[:3, 3]
        return a, b

    def surface_samples(self, n: int = 64, T_world: np.ndarray | None = None) -> np.ndarray:
        T_eff = self._effective_T(T_world)
        ax = self._axis_idx()
        u1, u2 = (ax + 1) % 3, (ax + 2) % 3
        rings = max(4, n // 8)
        angles = 8
        zs = np.linspace(-self.half_length, self.half_length, rings)
        th = np.linspace(0.0, 2.0 * np.pi, angles, endpoint=False)
        pts = []
        for z in zs:
            for t in th:
                v = np.zeros(3, dtype=np.float64)
                v[ax] = z
                v[u1] = self.radius * np.cos(t)
                v[u2] = self.radius * np.sin(t)
                pts.append(v)
        for sgn in (-1.0, 1.0):
            v = np.zeros(3, dtype=np.float64)
            v[ax] = sgn * (self.half_length + self.radius)
            pts.append(v)
        arr = np.asarray(pts, dtype=np.float64)
        return arr @ T_eff[:3, :3].T + T_eff[:3, 3]


@dataclass(frozen=True)
class CylinderGeom(PrimitiveGeom):
    radius: float = 0.01
    half_length: float = 0.015
    axis: str = "z"

    def _axis_idx(self) -> int:
        return {"x": 0, "y": 1, "z": 2}[self.axis]

    def bounds_radius(self) -> float:
        return float(np.hypot(self.radius, self.half_length))

    def local_signed_distance(self, pts_local: np.ndarray) -> np.ndarray:
        ax = self._axis_idx()
        u1, u2 = (ax + 1) % 3, (ax + 2) % 3
        r_radial = np.hypot(pts_local[:, u1], pts_local[:, u2]) - float(self.radius)
        z_axial = np.abs(pts_local[:, ax]) - float(self.half_length)
        outside = np.hypot(np.maximum(r_radial, 0.0), np.maximum(z_axial, 0.0))
        inside = np.minimum(np.maximum(r_radial, z_axial), 0.0)
        return outside + inside

    def local_closest_points(self, pts_local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ax = self._axis_idx()
        u1, u2 = (ax + 1) % 3, (ax + 2) % 3
        sd = self.local_signed_distance(pts_local)
        rad = np.hypot(pts_local[:, u1], pts_local[:, u2])
        cp = pts_local.copy()
        normals = np.zeros_like(pts_local)

        # Radial unit vector
        r_dir1 = np.where(rad > 1e-12, pts_local[:, u1] / np.maximum(rad, 1e-12), 1.0)
        r_dir2 = np.where(rad > 1e-12, pts_local[:, u2] / np.maximum(rad, 1e-12), 0.0)

        r_dist = rad - float(self.radius)
        z_abs = np.abs(pts_local[:, ax])
        z_dist = z_abs - float(self.half_length)
        z_sgn = np.where(pts_local[:, ax] >= 0.0, 1.0, -1.0)

        in_cyl = (r_dist <= 0.0) & (z_dist <= 0.0)
        cap_closer = in_cyl & (z_dist >= r_dist)
        wall_closer = in_cyl & (r_dist > z_dist)
        out_wall = (~in_cyl) & (r_dist > 0.0) & (z_dist <= 0.0)
        out_cap = (~in_cyl) & (r_dist <= 0.0) & (z_dist > 0.0)
        out_rim = (~in_cyl) & (r_dist > 0.0) & (z_dist > 0.0)

        if np.any(wall_closer | out_wall):
            m = wall_closer | out_wall
            cp[m, u1] = float(self.radius) * r_dir1[m]
            cp[m, u2] = float(self.radius) * r_dir2[m]
            normals[m, u1] = r_dir1[m]
            normals[m, u2] = r_dir2[m]
        if np.any(cap_closer | out_cap):
            m = cap_closer | out_cap
            cp[m, ax] = z_sgn[m] * float(self.half_length)
            normals[m, ax] = z_sgn[m]
        if np.any(out_rim):
            m = out_rim
            cp[m, u1] = float(self.radius) * r_dir1[m]
            cp[m, u2] = float(self.radius) * r_dir2[m]
            cp[m, ax] = z_sgn[m] * float(self.half_length)
            d_rim = pts_local[m] - cp[m]
            dn = np.linalg.norm(d_rim, axis=1, keepdims=True)
            normals[m] = np.divide(d_rim, np.maximum(dn, 1e-12))

        return sd, cp, normals

    def surface_samples(self, n: int = 64, T_world: np.ndarray | None = None) -> np.ndarray:
        T_eff = self._effective_T(T_world)
        ax = self._axis_idx()
        u1, u2 = (ax + 1) % 3, (ax + 2) % 3
        angles = 12
        rings = max(3, n // angles)
        zs = np.linspace(-self.half_length, self.half_length, rings)
        th = np.linspace(0.0, 2.0 * np.pi, angles, endpoint=False)
        pts = []
        for z in zs:
            for t in th:
                v = np.zeros(3, dtype=np.float64)
                v[ax] = z
                v[u1] = self.radius * np.cos(t)
                v[u2] = self.radius * np.sin(t)
                pts.append(v)
        for sgn in (-1.0, 1.0):
            v = np.zeros(3, dtype=np.float64)
            v[ax] = sgn * self.half_length
            pts.append(v)
        arr = np.asarray(pts, dtype=np.float64)
        return arr @ T_eff[:3, :3].T + T_eff[:3, 3]


@dataclass(frozen=True)
class ConvexHullGeom(PrimitiveGeom):
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    hull_vertices: np.ndarray = field(init=False, repr=False)
    hull_tris: np.ndarray = field(init=False, repr=False)
    hull_equations: np.ndarray = field(init=False, repr=False)
    tri_centers: np.ndarray = field(init=False, repr=False)
    tri_radii: np.ndarray = field(init=False, repr=False)
    center: np.ndarray = field(init=False, repr=False)
    radius_bound: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        verts = np.asarray(self.vertices, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4:
            raise ValueError("ConvexHullGeom requires at least 4 3D vertices")
        hull = ConvexHull(verts, qhull_options="QJ")
        unique_idx = np.unique(hull.vertices)
        hv = verts[unique_idx]
        tris = verts[hull.simplices]
        eq = np.asarray(hull.equations, dtype=np.float64)
        norms = np.maximum(np.linalg.norm(eq[:, :3], axis=1, keepdims=True), 1e-12)
        eq = eq / norms
        tc = tris.mean(axis=1)
        tr = np.max(np.linalg.norm(tris - tc[:, None, :], axis=2), axis=1)
        center = 0.5 * (hv.max(axis=0) + hv.min(axis=0))
        rad = float(np.max(np.linalg.norm(hv - center[None, :], axis=1)))
        object.__setattr__(self, "vertices", hv)
        object.__setattr__(self, "hull_vertices", hv)
        object.__setattr__(self, "hull_tris", tris)
        object.__setattr__(self, "hull_equations", eq)
        object.__setattr__(self, "tri_centers", tc)
        object.__setattr__(self, "tri_radii", tr)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "radius_bound", rad)

    def bounds_radius(self) -> float:
        return self.radius_bound + float(np.linalg.norm(self.center))

    def world_bounding_sphere(self, T_world: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        T_eff = self._effective_T(T_world)
        c_world = T_eff[:3, :3] @ self.center + T_eff[:3, 3]
        return c_world, float(self.radius_bound)

    def local_signed_distance(self, pts_local: np.ndarray) -> np.ndarray:
        sd, _, _ = self.local_closest_points(pts_local)
        return sd

    def local_closest_points(self, pts_local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(pts_local, dtype=np.float64)
        eq = self.hull_equations
        # Signed half-space values: <= 0 everywhere means inside convex hull
        vals = pts @ eq[:, :3].T + eq[:, 3][None, :]  # [N, F]
        max_h = np.max(vals, axis=1)
        best_face = np.argmax(vals, axis=1)
        inside = max_h <= 0.0

        sd = np.empty(len(pts), dtype=np.float64)
        cp = np.empty((len(pts), 3), dtype=np.float64)
        normals = np.empty((len(pts), 3), dtype=np.float64)

        if np.any(inside):
            f_in = best_face[inside]
            n_in = eq[f_in, :3]
            h_in = max_h[inside]  # <= 0
            sd[inside] = h_in
            normals[inside] = n_in
            cp[inside] = pts[inside] - h_in[:, None] * n_in

        if np.any(~inside):
            out_idx = np.flatnonzero(~inside)
            p_out = pts[out_idx]
            vals_out = vals[out_idx]
            # Exact upper bound from nearest hull vertex shrinks candidate triangles to a tiny subset
            d_verts = np.linalg.norm(p_out[:, None, :] - self.hull_vertices[None, :, :], axis=2)
            v_best_idx = np.argmin(d_verts, axis=1)
            d_upper = d_verts[np.arange(len(p_out)), v_best_idx]
            c_dist = np.linalg.norm(p_out[:, None, :] - self.tri_centers[None, :, :], axis=2)
            cand_mask = (vals_out > -1e-9) & ((c_dist - self.tri_radii[None, :]) <= (d_upper[:, None] + 1e-7))

            d_out = np.empty(len(p_out), dtype=np.float64)
            cp_out = np.empty((len(p_out), 3), dtype=np.float64)
            for i in range(len(p_out)):
                tris_i = self.hull_tris[cand_mask[i]]
                if len(tris_i) == 0:
                    d_out[i] = d_upper[i]
                    cp_out[i] = self.hull_vertices[v_best_idx[i]]
                else:
                    di, cpi = _points_to_triangles_dist(p_out[i : i + 1], tris_i)
                    d_out[i] = di[0]
                    cp_out[i] = cpi[0]

            diff = p_out - cp_out
            dn = np.linalg.norm(diff, axis=1, keepdims=True)
            f_out = best_face[out_idx]
            n_fallback = eq[f_out, :3]
            n_out = np.where(dn > 1e-10, diff / np.maximum(dn, 1e-12), n_fallback)
            sd[out_idx] = d_out
            cp[out_idx] = cp_out
            normals[out_idx] = n_out

        return sd, cp, normals

    def surface_samples(self, n: int = 64, T_world: np.ndarray | None = None) -> np.ndarray:
        T_eff = self._effective_T(T_world)
        hv = self.hull_vertices
        if len(hv) > max(8, n):
            idx = np.linspace(0, len(hv) - 1, max(8, n), dtype=int)
            hv = hv[idx]
        return hv @ T_eff[:3, :3].T + T_eff[:3, 3]


def _load_stl_triangles_pure(path: Path) -> np.ndarray:
    """Parse binary or ASCII STL without trimesh; returns triangle vertices [F, 3, 3]."""
    data = path.read_bytes()
    file_size = len(data)
    if file_size >= 84:
        n_tris = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * int(n_tris) == file_size:
            rec_dtype = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("v0", "<f4", (3,)),
                    ("v1", "<f4", (3,)),
                    ("v2", "<f4", (3,)),
                    ("attr", "<u2"),
                ]
            )
            arr = np.frombuffer(data, dtype=rec_dtype, count=int(n_tris), offset=84)
            tris = np.stack([arr["v0"], arr["v1"], arr["v2"]], axis=1).astype(np.float64)
            return tris

    # ASCII STL fallback
    text = data.decode("utf-8", errors="ignore")
    verts = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError(f"Unable to parse STL triangles from {path}")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def load_stl_hull_vertices(path: str | Path, *, allow_trimesh: bool = False) -> np.ndarray:
    """Load convex-hull vertices [V, 3] from an STL file on CPU without requiring trimesh."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"STL file not found: {p}")

    if allow_trimesh:
        try:
            import trimesh  # type: ignore[import-not-found]

            mesh = trimesh.load(str(p), force="mesh")
            hull = mesh.convex_hull
            return np.asarray(hull.vertices, dtype=np.float64)
        except ImportError:
            pass

    tris = _load_stl_triangles_pure(p)
    pts = tris.reshape(-1, 3)
    rounded = np.unique(np.round(pts, 7), axis=0)
    if len(rounded) < 4:
        return rounded
    hull = ConvexHull(rounded, qhull_options="QJ")
    return rounded[np.unique(hull.vertices)]


def geom_signed_distance(
    geom: PrimitiveGeom,
    points: np.ndarray,
    T_world: np.ndarray | None = None,
) -> np.ndarray:
    """Query signed distance (m; negative inside, positive outside) for world points [N, 3] or [3]."""
    return geom.signed_distance(points, T_world=T_world)


def _closest_segment_pair(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Closest points between segments [a0, a1] and [b0, b1] (Ericson algorithm)."""
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    eps = 1e-12
    if a <= eps and e <= eps:
        return a0.copy(), b0.copy()
    if a <= eps:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= eps:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
    return a0 + s * d1, b0 + t * d2


def pair_closest_distance(
    geom_a: PrimitiveGeom,
    T_a: np.ndarray | None,
    geom_b: PrimitiveGeom,
    T_b: np.ndarray | None,
    *,
    n_samples: int = 96,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Approximate/exact signed closest distance & witness points (pa, pb) between two geometries.

    Returns ``(signed_distance_m, point_on_a_world, point_on_b_world)``. Negative
    signed distance indicates interpenetration.
    """
    Ta = geom_a._effective_T(T_a)
    Tb = geom_b._effective_T(T_b)

    # Exact analytic Sphere-Sphere
    if isinstance(geom_a, SphereGeom) and isinstance(geom_b, SphereGeom):
        ca, cb = Ta[:3, 3], Tb[:3, 3]
        dvec = cb - ca
        d = float(np.linalg.norm(dvec))
        u = dvec / d if d > 1e-12 else np.array([0.0, 0.0, 1.0])
        pa = ca + u * geom_a.radius
        pb = cb - u * geom_b.radius
        return d - (geom_a.radius + geom_b.radius), pa, pb

    # Exact analytic Sphere vs any PrimitiveGeom
    if isinstance(geom_a, SphereGeom):
        sd_c, pb, nb = geom_b.closest_points(Ta[:3, 3][None, :], T_world=T_b)
        d = float(sd_c[0]) - float(geom_a.radius)
        n = nb[0]
        pa = Ta[:3, 3] - n * float(geom_a.radius)
        return d, pa, pb[0]
    if isinstance(geom_b, SphereGeom):
        sd_c, pa, na = geom_a.closest_points(Tb[:3, 3][None, :], T_world=T_a)
        d = float(sd_c[0]) - float(geom_b.radius)
        n = na[0]
        pb = Tb[:3, 3] - n * float(geom_b.radius)
        return d, pa[0], pb

    # Exact analytic Capsule vs Capsule
    if isinstance(geom_a, CapsuleGeom) and isinstance(geom_b, CapsuleGeom):
        a0, a1 = geom_a.endpoints_world(T_a)
        b0, b1 = geom_b.endpoints_world(T_b)
        ca, cb = _closest_segment_pair(a0, a1, b0, b1)
        dvec = cb - ca
        d = float(np.linalg.norm(dvec))
        u = dvec / d if d > 1e-12 else np.array([0.0, 0.0, 1.0])
        pa = ca + u * geom_a.radius
        pb = cb - u * geom_b.radius
        return d - (geom_a.radius + geom_b.radius), pa, pb

    # Capsule vs general PrimitiveGeom: evaluate exact SDF along the capsule spine
    if isinstance(geom_a, CapsuleGeom):
        a0, a1 = geom_a.endpoints_world(T_a)
        ts = np.linspace(0.0, 1.0, 25)[:, None]
        spine = (1.0 - ts) * a0[None, :] + ts * a1[None, :]
        sd, cp_b, nb = geom_b.closest_points(spine, T_world=T_b)
        idx = int(np.argmin(sd))
        d = float(sd[idx]) - float(geom_a.radius)
        pa = spine[idx] - nb[idx] * float(geom_a.radius)
        return d, pa, cp_b[idx]

    if isinstance(geom_b, CapsuleGeom):
        b0, b1 = geom_b.endpoints_world(T_b)
        ts = np.linspace(0.0, 1.0, 25)[:, None]
        spine = (1.0 - ts) * b0[None, :] + ts * b1[None, :]
        sd, cp_a, na = geom_a.closest_points(spine, T_world=T_a)
        idx = int(np.argmin(sd))
        d = float(sd[idx]) - float(geom_b.radius)
        pb = spine[idx] - na[idx] * float(geom_b.radius)
        return d, cp_a[idx], pb

    # Symmetric sample projection between general convex/box/cylinder geometries
    pts_a = geom_a.surface_samples(n=n_samples, T_world=T_a)
    sd_ab, cp_b_from_a, _ = geom_b.closest_points(pts_a, T_world=T_b)
    ia = int(np.argmin(sd_ab))

    pts_b = geom_b.surface_samples(n=n_samples, T_world=T_b)
    sd_ba, cp_a_from_b, _ = geom_a.closest_points(pts_b, T_world=T_a)
    ib = int(np.argmin(sd_ba))

    if float(sd_ab[ia]) <= float(sd_ba[ib]):
        return float(sd_ab[ia]), pts_a[ia], cp_b_from_a[ia]
    return float(sd_ba[ib]), cp_a_from_b[ib], pts_b[ib]


def _parse_origin(elem: ET.Element | None) -> np.ndarray:
    if elem is None:
        return np.eye(4, dtype=np.float64)
    return dex_kin.origin_transform(elem)


def _urdf_geom_to_primitive(geom_el: ET.Element, origin_el: ET.Element | None, robot_dir: Path) -> PrimitiveGeom | None:
    T = _parse_origin(origin_el)
    box = geom_el.find("box")
    if box is not None:
        sx, sy, sz = (float(v) for v in box.attrib["size"].split())
        return BoxGeom(T=T, half_extents=(0.5 * sx, 0.5 * sy, 0.5 * sz))
    sph = geom_el.find("sphere")
    if sph is not None:
        return SphereGeom(T=T, radius=float(sph.attrib["radius"]))
    cyl = geom_el.find("cylinder")
    if cyl is not None:
        return CylinderGeom(T=T, radius=float(cyl.attrib["radius"]), half_length=0.5 * float(cyl.attrib["length"]))
    cap = geom_el.find("capsule")
    if cap is not None:
        return CapsuleGeom(T=T, radius=float(cap.attrib["radius"]), half_length=0.5 * float(cap.attrib["length"]))
    mesh = geom_el.find("mesh")
    if mesh is not None:
        fn = mesh.attrib.get("filename", "")
        if not fn:
            return None
        mesh_path = Path(fn)
        if not mesh_path.is_absolute():
            mesh_path = robot_dir / fn
        if not mesh_path.is_file():
            return None
        scale_str = mesh.attrib.get("scale", "1 1 1")
        scale = np.array([float(v) for v in scale_str.split()], dtype=np.float64)
        verts = load_stl_hull_vertices(mesh_path) * scale[None, :]
        if len(verts) < 4:
            return None
        return ConvexHullGeom(T=T, vertices=verts)
    return None


@dataclass
class LinkGeomEntry:
    link: str
    geom_name: str
    geom: PrimitiveGeom
    is_hull: bool = False


class CpuHandKinematics:
    """Pure-CPU URDF forward kinematics + link collision/hull geometry cache."""

    def __init__(self, spec_or_name: str | DexHandSpec = "sharpa_wave") -> None:
        self.spec: DexHandSpec = (
            spec_or_name if isinstance(spec_or_name, DexHandSpec) else get_dexhand_spec(spec_or_name)
        )
        self.robot_dir: Path = self.spec.resolved_robot_dir(require_meshes=False)
        self.urdf_path: Path = self.robot_dir / "robot.urdf"
        self.urdf_root: ET.Element = ET.parse(self.urdf_path).getroot()
        self._compiled_urdf: dex_kin.CompiledURDF = dex_kin.compile_urdf(self.urdf_root)
        self._link_elements_cache: dict[str, ET.Element] = {
            el.attrib["name"]: el for el in self.urdf_root.findall("link") if el.attrib.get("name")
        }
        self.joint_limits: dict[str, dict[str, tuple[str, ...]]] = {}
        self._collision_cache: dict[tuple[str, bool], list[LinkGeomEntry]] = {}
        self._visual_hull_cache: dict[str, ConvexHullGeom] = {}
        self._rest_tf: dict[str, np.ndarray] = self._compiled_urdf.fk({})

    def rest_transforms(self) -> dict[str, np.ndarray]:
        return self._rest_tf

    def fk(self, qpos: dict[str, float] | None = None, T_root_world: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Return ``{link_name: 4x4 transform}`` using precompiled native/NumPy FK (respecting mimic joints)."""
        Tw = None if T_root_world is None else _normalize_T(T_root_world)
        return self._compiled_urdf.fk(qpos, t_root=Tw)

    def fk_batch(
        self,
        qpos_batch: np.ndarray | list[dict[str, float]],
        T_root_world: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate batch FK returning ``(B, num_links, 4, 4)`` transforms without GIL."""
        if isinstance(qpos_batch, np.ndarray):
            qb = qpos_batch
        else:
            qb = (
                np.stack([self._compiled_urdf.pack_q(q) for q in qpos_batch], axis=0)
                if qpos_batch
                else np.zeros((0, self._compiled_urdf.num_active), dtype=np.float64)
            )
        Tw = None if T_root_world is None else np.asarray(T_root_world, dtype=np.float64)
        return self._compiled_urdf.fk_batch(qb, t_root=Tw)

    def link_elements(self) -> dict[str, ET.Element]:
        return self._link_elements_cache

    def link_visual_hull(self, link_name: str) -> ConvexHullGeom | None:
        if link_name in self._visual_hull_cache:
            return self._visual_hull_cache[link_name]
        link_el = self.link_elements().get(link_name)
        if link_el is None:
            return None
        for vis in link_el.findall("visual"):
            geom_el = vis.find("geometry")
            if geom_el is None:
                continue
            mesh = geom_el.find("mesh")
            if mesh is not None and "elastomer" in (mesh.attrib.get("filename", "")).lower():
                continue
            prim = _urdf_geom_to_primitive(geom_el, vis.find("origin"), self.robot_dir)
            if isinstance(prim, ConvexHullGeom):
                self._visual_hull_cache[link_name] = prim
                return prim
        return None

    def link_collision_geoms(self, link_name: str, *, include_hull_fallback: bool = True) -> list[LinkGeomEntry]:
        cache_key = (link_name, bool(include_hull_fallback))
        if cache_key in self._collision_cache:
            return self._collision_cache[cache_key]
        link_el = self.link_elements().get(link_name)
        if link_el is None:
            return []
        entries: list[LinkGeomEntry] = []
        for idx, col in enumerate(link_el.findall("collision")):
            geom_el = col.find("geometry")
            if geom_el is None:
                continue
            prim = _urdf_geom_to_primitive(geom_el, col.find("origin"), self.robot_dir)
            if prim is not None:
                gname = col.attrib.get("name") or f"{link_name}_col_{idx}"
                entries.append(LinkGeomEntry(link=link_name, geom_name=gname, geom=prim, is_hull=False))
        if include_hull_fallback and not entries:
            hull = self.link_visual_hull(link_name)
            if hull is not None:
                entries.append(
                    LinkGeomEntry(link=link_name, geom_name=f"{link_name}_vis_hull", geom=hull, is_hull=True)
                )
        self._collision_cache[cache_key] = entries
        return entries


def check_no_banned_sim_imports() -> bool:
    """Self-check helper confirming no Isaac/MuJoCo/Open3D modules were imported by cpu_geometry."""
    import sys

    banned = ("isaacsim", "omni", "pxr", "mujoco", "open3d", "trimesh")
    return not any(m == b or m.startswith(b + ".") for m in sys.modules for b in banned)


__all__ = [
    "BoxGeom",
    "CapsuleGeom",
    "ConvexHullGeom",
    "CpuHandKinematics",
    "CylinderGeom",
    "LinkGeomEntry",
    "PrimitiveGeom",
    "SphereGeom",
    "geom_signed_distance",
    "load_stl_hull_vertices",
    "pair_closest_distance",
]


if os.environ.get("OFW_VERIFY_CPU_GEOMETRY") == "1":
    assert check_no_banned_sim_imports()
