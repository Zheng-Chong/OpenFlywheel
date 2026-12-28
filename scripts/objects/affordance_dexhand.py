"""Stage 1 offline dexterous-hand (Sharpa Wave) affordance annotator (CPU-only).

Generates 22-DoF Sharpa Wave grasp candidates in the canonical object local frame
(`scale_ref = 1.0`, `left_hand_flange`) and validates them against:
  - `real2sim/robot/g1d_sharpa_wave/model_contract.json` joint limits
  - `|MCP_AA| <= 0.04 rad` inter-finger collision safety window
  - URDF FK 18-capsule (wrist + palm + 15 phalanges) zero-penetration & tabletop clearance
  - Bucketed pose NMS across 4 task-oriented grasp primitives:
      1. `power_cylindrical` (side wrap, `thumb_first_joints=5`)
      2. `power_spherical`   (top/oblique 5-finger dome wrap)
      3. `tripod_pinch`      (refitted wide-opening >= 75 mm pad clearance, ring/pinky tucked)
      4. `handle_hook`       (handle/loop hook wrap for mugs/baskets or Stage 3 `handle` tags)

Also provides deterministic left -> right hand mirroring locked to < 1 mm FK error
against `real2sim/robot/g1d_sharpa_wave/robot.urdf`.

CLI usage:
    python scripts/objects/affordance_dexhand.py annotate path/to/object.obj -o affordance.json
    python scripts/objects/affordance_dexhand.py annotate path/to/object.obj -o affordance.json --merge
    python scripts/objects/affordance_dexhand.py verify-pinch
    python scripts/objects/affordance_dexhand.py inspect affordance.json --validate
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dexhands import kinematics as dex_kin  # noqa: E402
from scripts.dexhands.cpu_geometry import (  # noqa: E402
    PrimitiveGeom,
    _points_to_triangles_dist,
)
from scripts.dexhands.dexagent_tools import (  # noqa: E402
    HAND_PAIR_FRICTION,
    PEN_OK_M,
    HandRig,
    check_palm_thumb_hull_clearance,
    grasp_opposition_test,
    grip_hold_quality,
    press_fraction,
    press_targets,
    q1_metric,
)
from scripts.objects import affordance as aff  # noqa: E402
from scripts.objects.dexhand_spec import (  # noqa: E402
    DEXHAND_REGISTRY,
    INSPIRE_RH56DFTP_SPEC,
    SHARPA_WAVE_SPEC,
    WUJI_HAND2_1_SPEC,
    WUJI_HAND2_2_SPEC,
    CapsuleSpec,
    DexHandSpec,
    SynergyPoseTemplate,
    get_dexhand_spec,
    list_dexhand_specs,
    register_dexhand_spec,
)

SHARPA_URDF_PATH = SHARPA_WAVE_SPEC.urdf_path
SHARPA_CONTRACT_PATH = aff.SHARPA_WAVE_CONTRACT_PATH

SHARPA_DOF = aff.SHARPA_WAVE_DOF
MCP_AA_INDICES = aff.SHARPA_WAVE_MCP_AA_INDICES  # (6, 10, 14, 19)
MCP_AA_SAFE_LIMIT = SHARPA_WAVE_SPEC.mcp_aa_safe_limit  # 0.04 rad (hard inter-finger collision safety bound)

# Empirically verified against real2sim/robot/g1d_sharpa_wave/robot.urdf FK:
# right-hand joint axes in robot.urdf are already mirrored relative to right_hand_flange,
# so q_right = +1.0 * q_left reproduces diag(1, -1, 1) Y-reflection to ~1.2e-6 m.
RIGHT_JOINT_SIGNS = SHARPA_WAVE_SPEC.right_joint_signs_array()
HAND_MIRROR_Y = SHARPA_WAVE_SPEC.hand_mirror_matrix()

# Elastomer pad centers & outward contact normals in each `*_elastomer` link frame
# (derived from real2sim/robot/g1d_sharpa_wave/meshes/left/*_elastomer_*.STL).
THUMB_PAD_LOCAL = np.asarray(SHARPA_WAVE_SPEC.thumb_pad_local, dtype=np.float64)
FINGER_PAD_LOCAL = np.asarray(SHARPA_WAVE_SPEC.finger_pad_local, dtype=np.float64)
PAD_NORMAL_LOCAL = np.asarray(SHARPA_WAVE_SPEC.pad_normal_local, dtype=np.float64)

# Refitted wide-opening Sharpa Wave tripod_pinch template (backward-compatible module constants)
TRIPOD_PINCH_CLOSED_Q = np.asarray(SHARPA_WAVE_SPEC.tripod_pinch_closed_q, dtype=np.float64)
TRIPOD_PINCH_OPEN_Q = np.asarray(SHARPA_WAVE_SPEC.tripod_pinch_open_q, dtype=np.float64)

# Canonical left_hand_flange geometric anchors (matching cup_grasp_demo.py).
PALM_FINGERS_AXIS = np.asarray(SHARPA_WAVE_SPEC.palm_fingers_axis, dtype=np.float64)
PALM_NORMAL_AXIS = np.asarray(SHARPA_WAVE_SPEC.palm_normal_axis, dtype=np.float64)
PALM_THUMB_AXIS = np.asarray(SHARPA_WAVE_SPEC.palm_thumb_axis, dtype=np.float64)
PALM_SURFACE_POINT = np.asarray(SHARPA_WAVE_SPEC.palm_surface_point, dtype=np.float64)

_CAPSULE_SPECS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float, bool], ...] = tuple(
    (c.link_suffix, c.p0, c.p1, c.radius, c.is_palm_or_wrist) for c in SHARPA_WAVE_SPEC.capsules
)
_PALM_CAPSULE_COUNT = SHARPA_WAVE_SPEC.palm_capsule_count

__all__ = [
    "DEXHAND_REGISTRY",
    "INSPIRE_RH56DFTP_SPEC",
    "SHARPA_WAVE_SPEC",
    "WUJI_HAND2_1_SPEC",
    "WUJI_HAND2_2_SPEC",
    "CapsuleSpec",
    "DexHandKinematics",
    "DexHandSpec",
    "SharpaWaveKinematics",
    "SynergyPoseTemplate",
    "TriangleMeshGeom",
    "TripodPinchGeometry",
    "annotate_asset_dexhand",
    "annotate_asset_sharpa_wave",
    "annotate_mesh_dexhand",
    "annotate_mesh_sharpa_wave",
    "bucketed_nms_dexhand",
    "check_hand_capsules_collision",
    "generate_dexhand_grasps",
    "generate_sharpa_wave_grasps",
    "get_dexhand_kinematics",
    "get_dexhand_spec",
    "get_sharpa_kinematics",
    "handle_hook_qpos",
    "list_dexhand_specs",
    "mirror_grasp_left_to_right",
    "power_cylindrical_qpos",
    "power_spherical_qpos",
    "refit_tripod_pinch_template",
    "register_dexhand_spec",
    "tripod_pinch_qpos",
]


@dataclass(frozen=True, init=False)
class TriangleMeshGeom(PrimitiveGeom):
    """Pure-CPU concave-safe triangle mesh geometry backed by ``_points_to_triangles_dist``.

    Preserves concavities (hollow cup interiors, mug handle loops) unlike ``ConvexHullGeom``.
    """

    vertices: np.ndarray
    faces: np.ndarray
    tris: np.ndarray = field(init=False, repr=False)
    tri_normals: np.ndarray = field(init=False, repr=False)
    tri_areas: np.ndarray = field(init=False, repr=False)
    tri_centers: np.ndarray = field(init=False, repr=False)
    tri_radii: np.ndarray = field(init=False, repr=False)
    center: np.ndarray = field(init=False, repr=False)
    radius_bound: float = field(init=False, repr=False)
    _vert_tree: Any = field(init=False, repr=False)
    _center_tree: Any = field(init=False, repr=False)
    _cached_samples: np.ndarray = field(init=False, repr=False)
    _bvh: Any = field(init=False, repr=False)

    def __init__(
        self,
        vertices: np.ndarray | None = None,
        faces: np.ndarray | None = None,
        T: np.ndarray | None = None,
    ) -> None:
        object.__setattr__(self, "T", T)
        object.__setattr__(
            self,
            "vertices",
            np.zeros((0, 3), dtype=np.float64) if vertices is None else vertices,
        )
        object.__setattr__(
            self,
            "faces",
            np.zeros((0, 3), dtype=np.int64) if faces is None else faces,
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        verts = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        tris, tri_normals, areas, centers = aff.triangle_geometry(verts, faces)
        if len(tris) > 0:
            com = (centers * areas[:, None]).sum(axis=0) / max(float(areas.sum()), 1e-12)
            signed_vol_proxy = float(np.sum(areas * np.einsum("ij,ij->i", centers - com, tri_normals)))
            if signed_vol_proxy < -1e-12:
                tri_normals = -tri_normals
            radii = np.linalg.norm(tris - centers[:, None, :], axis=2).max(axis=1)
            b_min = verts.min(axis=0)
            b_max = verts.max(axis=0)
            center = 0.5 * (b_min + b_max)
            rad_bound = float(np.max(np.linalg.norm(verts - center[None, :], axis=1)))
            vert_tree = cKDTree(verts)
            center_tree = cKDTree(centers)
            rng = np.random.default_rng(0)
            s_pts, _, _ = aff.sample_surface_points(tris, tri_normals, areas, min(256, max(64, len(tris))), rng)
        else:
            radii = np.zeros((0,), dtype=np.float64)
            center = np.zeros(3, dtype=np.float64)
            rad_bound = 0.0
            vert_tree = None
            center_tree = None
            s_pts = np.zeros((0, 3), dtype=np.float64)

        bvh_handle = None
        if len(tris) > 0:
            try:
                from src import ofw_native as _ofw_native

                if _ofw_native.HAS_NATIVE_KIN_GEOM:
                    bvh_handle = _ofw_native.bvh_build(tris, tri_normals)
            except Exception:
                bvh_handle = None

        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "tris", tris)
        object.__setattr__(self, "tri_normals", tri_normals)
        object.__setattr__(self, "tri_areas", areas)
        object.__setattr__(self, "tri_centers", centers)
        object.__setattr__(self, "tri_radii", radii)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "radius_bound", rad_bound)
        object.__setattr__(self, "_vert_tree", vert_tree)
        object.__setattr__(self, "_center_tree", center_tree)
        object.__setattr__(self, "_cached_samples", s_pts)
        object.__setattr__(self, "_bvh", bvh_handle)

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
        pts = np.asarray(pts_local, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        if n == 0 or len(self.tris) == 0:
            return (
                np.full(n, np.inf, dtype=np.float64),
                np.zeros((n, 3), dtype=np.float64),
                np.zeros((n, 3), dtype=np.float64),
            )

        if self._bvh is not None:
            from src import ofw_native as _ofw_native

            return _ofw_native.bvh_query(self._bvh, pts)

        if len(self.tris) <= 64:
            cand_idx = np.arange(len(self.tris), dtype=np.int64)
        else:
            d_vert, _ = self._vert_tree.query(pts, k=1)
            max_r = float(np.max(self.tri_radii))
            if len(self.tris) > 256:
                r_per_pt = np.minimum(d_vert, 0.045) + max_r + 1e-5
                sets = self._center_tree.query_ball_point(pts, r=r_per_pt)
                far_mask = d_vert > 0.045
                if np.any(far_mask):
                    _, far_nn = self._center_tree.query(pts[far_mask], k=min(8, len(self.tris)))
                    flat_set = {idx for sub in sets for idx in sub} | {int(i) for i in np.asarray(far_nn).reshape(-1)}
                else:
                    flat_set = {idx for sub in sets for idx in sub}
                flat = sorted(flat_set)
                if not flat:
                    _, nn_idx = self._center_tree.query(pts, k=min(16, len(self.tris)))
                    cand_idx = np.unique(np.asarray(nn_idx, dtype=np.int64).reshape(-1))
                elif len(flat) > 1024:
                    k_nn = max(16, min(48, 1024 // max(1, len(pts))))
                    _, nn_idx = self._center_tree.query(pts, k=min(k_nn, len(self.tris)))
                    cand_idx = np.unique(np.asarray(nn_idx, dtype=np.int64).reshape(-1))
                else:
                    cand_idx = np.asarray(flat, dtype=np.int64)
            else:
                c_dists = np.linalg.norm(pts[:, None, :] - self.tri_centers[None, :, :], axis=2)
                cand_mask = np.any((c_dists - self.tri_radii[None, :]) <= (d_vert[:, None] + 1e-5), axis=0)
                cand_idx = np.flatnonzero(cand_mask)
                if len(cand_idx) == 0:
                    cand_idx = np.arange(len(self.tris), dtype=np.int64)

        tris_c = self.tris[cand_idx]
        nrms_c = self.tri_normals[cand_idx]
        ctrs_c = self.tri_centers[cand_idx]
        rads_c = self.tri_radii[cand_idx]

        dists, cp = _points_to_triangles_dist(pts, tris_c)
        # Identify exact triangle(s) containing cp via plane + barycentric edge tests
        a = tris_c[:, 0, :]
        b = tris_c[:, 1, :]
        c = tris_c[:, 2, :]
        e_ab = b - a
        e_bc = c - b
        e_ca = a - c
        raw_cross = np.cross(e_ab, c - a)
        raw_len = np.linalg.norm(raw_cross, axis=1, keepdims=True)
        raw_n = np.divide(raw_cross, np.maximum(raw_len, 1e-12))
        # Broadcast [N, C, 3]
        d_plane = np.abs(np.einsum("nci,ci->nc", cp[:, None, :] - a[None, :, :], raw_n))
        s1 = np.einsum("nci,ci->nc", np.cross(e_ab[None, :, :], cp[:, None, :] - a[None, :, :]), raw_n)
        s2 = np.einsum("nci,ci->nc", np.cross(e_bc[None, :, :], cp[:, None, :] - b[None, :, :]), raw_n)
        s3 = np.einsum("nci,ci->nc", np.cross(e_ca[None, :, :], cp[:, None, :] - c[None, :, :]), raw_n)
        tol = 1e-6
        on_tri = (d_plane <= tol) & (s1 >= -tol) & (s2 >= -tol) & (s3 >= -tol)
        # Sum outward normals of all triangles containing cp (exact outward pseudonormal at edges/vertices)
        n_sum = on_tri.astype(np.float64) @ nrms_c  # [N, 3]
        n_sum_norm = np.linalg.norm(n_sum, axis=1, keepdims=True)
        # Fallback to closest-center triangle if numeric tolerance missed
        d_cp_ctr = np.linalg.norm(cp[:, None, :] - ctrs_c[None, :, :], axis=2) - rads_c[None, :]
        n_fb = nrms_c[np.argmin(d_cp_ctr, axis=1)]
        n_ref = np.where(n_sum_norm > 1e-9, n_sum / np.maximum(n_sum_norm, 1e-12), n_fb)

        diff = pts - cp
        proj = np.einsum("ij,ij->i", diff, n_ref)
        sign = np.where(proj >= -1e-12, 1.0, -1.0)
        sd = sign * dists

        dn = np.linalg.norm(diff, axis=1, keepdims=True)
        out_dir = np.where(dn > 1e-10, diff / np.maximum(dn, 1e-12), n_ref)
        normals = np.where(sign[:, None] >= 0.0, out_dir, n_ref)
        n_norm = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, np.maximum(n_norm, 1e-12))
        return sd, cp, normals

    def surface_samples(self, n: int = 64, T_world: np.ndarray | None = None) -> np.ndarray:
        T_eff = self._effective_T(T_world)
        pts = self._cached_samples
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        k = max(8, int(n))
        if len(pts) > k:
            idx = np.linspace(0, len(pts) - 1, k, dtype=int)
            pts = pts[idx]
        return pts @ T_eff[:3, :3].T + T_eff[:3, 3]


@dataclass(frozen=True)
class _CompiledJoint:
    parent: str
    child: str
    origin: np.ndarray
    kind: str
    axis: np.ndarray
    q_idx: int | None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0


@dataclass(frozen=True)
class TripodPinchGeometry:
    """FK-derived reference geometry of the refitted tripod_pinch template in left_hand_flange."""

    open_qpos: np.ndarray
    closed_qpos: np.ndarray
    pinch_center: np.ndarray
    closing_axis: np.ndarray
    approach_dir: np.ndarray
    thumb_dir: np.ndarray
    open_pad_clearance_m: float
    closed_pad_gap_m: float
    mp_corridor_clearance_m: float


class DexHandKinematics:
    """Fast pre-compiled CPU URDF forward kinematics for any registered ``DexHandSpec``."""

    def __init__(
        self,
        spec: DexHandSpec | str = SHARPA_WAVE_SPEC,
        *,
        urdf_path: Path | None = None,
        contract_path: Path | None = None,
    ) -> None:
        self.spec: DexHandSpec = get_dexhand_spec(spec) if isinstance(spec, str) else spec
        self.urdf_path = Path(urdf_path) if urdf_path is not None else self.spec.urdf_path
        self.contract_path = Path(contract_path) if contract_path is not None else self.spec.contract_path
        self._root = ET.parse(self.urdf_path).getroot()

        self.joints: dict[str, tuple[str, ...]] = {}
        self.lower: dict[str, np.ndarray] = {}
        self.upper: dict[str, np.ndarray] = {}
        self._chains: dict[str, list[_CompiledJoint]] = {}

        for side in ("left", "right"):
            names, lo, hi = self.spec.load_joint_limits(side=side, contract_path=self.contract_path)
            self.joints[side] = names
            self.lower[side] = np.asarray(lo, dtype=np.float64)
            self.upper[side] = np.asarray(hi, dtype=np.float64)
            self._chains[side] = self._compile_subtree(self.spec.ee_frame(side), names)

        # Precompute exact 3x3 per-link local reflection matrices M_link = R_r^T @ M_hand @ R_l
        # from the URDF so right-hand capsules and contact pads match M_hand reflection to < 0.01 mm.
        tf_l0 = self.fk(side="left")
        tf_r0 = self.fk(side="right")
        M_hand = self.spec.hand_mirror_matrix()
        self._right_link_mirror: dict[str, np.ndarray] = {}
        mirror_suffixes = [cap.link_suffix for cap in self.spec.capsules] + list(
            self.spec.contact_link_suffixes.values()
        )
        for suffix in mirror_suffixes:
            if suffix in self._right_link_mirror:
                continue
            lname = self.spec.link_name("left", suffix)
            rname = self.spec.link_name("right", suffix)
            if lname not in tf_l0 or rname not in tf_r0:
                continue
            Rl = tf_l0[lname][:3, :3]
            Rr = tf_r0[rname][:3, :3]
            self._right_link_mirror[suffix] = (Rr.T @ M_hand @ Rl).astype(np.float64)

        self._tripod_geom: TripodPinchGeometry | None = None
        self._rig_cache: dict[str, HandRig] = {}

    def _compile_subtree(self, root_link: str, joint_names: tuple[str, ...]) -> list[_CompiledJoint]:
        name_to_idx = {n: i for i, n in enumerate(joint_names)}
        all_joints = {j.get("name", ""): j for j in self._root.findall("joint")}
        by_parent: dict[str, list[ET.Element]] = {}
        for j in all_joints.values():
            parent = j.find("parent").get("link")
            by_parent.setdefault(parent, []).append(j)

        def _resolve_joint_driver(jname: str, active: tuple[str, ...] = ()) -> tuple[int | None, float, float]:
            if jname in active:
                raise ValueError(f"Mimic joint cycle detected at {jname!r}")
            jel = all_joints.get(jname)
            if jel is None:
                return None, 1.0, 0.0
            mimic = jel.find("mimic")
            if mimic is not None:
                src_name = str(mimic.get("joint", ""))
                mult = float(mimic.get("multiplier", "1"))
                off = float(mimic.get("offset", "0"))
                src_idx, src_mult, src_off = _resolve_joint_driver(src_name, (*active, jname))
                return src_idx, src_mult * mult, src_off * mult + off
            return name_to_idx.get(jname), 1.0, 0.0

        chain: list[_CompiledJoint] = []
        queue = [root_link]
        visited = {root_link}
        while queue:
            cur = queue.pop(0)
            for j in by_parent.get(cur, ()):
                child = j.find("child").get("link")
                if child in visited:
                    continue
                visited.add(child)
                kind = str(j.get("type", "fixed"))
                axis_el = j.find("axis")
                axis = (
                    dex_kin.vector(axis_el.get("xyz"), (1.0, 0.0, 0.0))
                    if axis_el is not None
                    else np.array([1.0, 0.0, 0.0])
                )
                norm = float(np.linalg.norm(axis))
                if norm > 1e-12:
                    axis = axis / norm
                q_idx, mimic_mult, mimic_off = _resolve_joint_driver(str(j.get("name", "")))
                chain.append(
                    _CompiledJoint(
                        parent=cur,
                        child=child,
                        origin=dex_kin.origin_transform(j.find("origin")),
                        kind=kind,
                        axis=axis,
                        q_idx=q_idx,
                        mimic_multiplier=mimic_mult,
                        mimic_offset=mimic_off,
                    )
                )
                queue.append(child)
        return chain

    def clip_qpos(
        self,
        qpos: np.ndarray | list[float],
        *,
        side: str = "left",
        enforce_mcp_aa: bool = True,
        enforce_mcp_abd: bool | None = None,
    ) -> np.ndarray:
        """Clip DoF joint vector to model_contract.json limits (and optional |MCP_AA| safety bound)."""
        if enforce_mcp_abd is not None:
            enforce_mcp_aa = bool(enforce_mcp_abd)
        q = np.asarray(qpos, dtype=np.float64).copy()
        if q.shape != (self.spec.dof,):
            raise ValueError(f"Expected qpos shape ({self.spec.dof},) for {self.spec.name}, got {q.shape}")
        from scripts.dexhands import human_limits as _hl

        eff = _hl.apply_human_limits_by_name(
            self.joints[side],
            np.column_stack([self.lower[side], self.upper[side]]),
        )
        q = np.clip(q, eff[:, 0], eff[:, 1])
        if enforce_mcp_aa and self.spec.mcp_aa_indices:
            lim = self.spec.mcp_aa_safe_limit
            for idx in self.spec.mcp_aa_indices:
                q[idx] = float(np.clip(q[idx], -lim, lim))
        return q

    def fk(self, qpos: np.ndarray | list[float] | None = None, *, side: str = "left") -> dict[str, np.ndarray]:
        """Compute 4x4 link transforms relative to ``spec.ee_frame(side)``."""
        q = np.zeros(self.spec.dof, dtype=np.float64) if qpos is None else np.asarray(qpos, dtype=np.float64)
        if q.shape != (self.spec.dof,):
            raise ValueError(f"Expected qpos shape ({self.spec.dof},) for {self.spec.name}, got {q.shape}")
        flange = self.spec.ee_frame(side)
        transforms: dict[str, np.ndarray] = {flange: np.eye(4, dtype=np.float64)}
        for step in self._chains[side]:
            T_parent = transforms[step.parent]
            if step.kind == "fixed" or (step.q_idx is None and abs(step.mimic_offset) < 1e-12):
                transforms[step.child] = T_parent @ step.origin
            else:
                base_q = float(q[step.q_idx]) if step.q_idx is not None else 0.0
                angle = base_q * step.mimic_multiplier + step.mimic_offset
                if abs(angle) < 1e-12:
                    transforms[step.child] = T_parent @ step.origin
                else:
                    motion = np.eye(4, dtype=np.float64)
                    if step.kind in ("revolute", "continuous"):
                        motion[:3, :3] = dex_kin.rotation(step.axis, angle)
                    elif step.kind == "prismatic":
                        motion[:3, 3] = step.axis * angle
                    transforms[step.child] = T_parent @ step.origin @ motion
        return transforms

    def elastomer_pads(
        self, qpos: np.ndarray | list[float], *, side: str = "left"
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return ``{finger: (pad_pos, pad_normal)}`` in ``spec.ee_frame(side)`` frame."""
        tf = self.fk(qpos, side=side)
        thumb_pad = np.asarray(self.spec.thumb_pad_local, dtype=np.float64)
        finger_pad = np.asarray(self.spec.finger_pad_local, dtype=np.float64)
        pad_nrm = np.asarray(self.spec.pad_normal_local, dtype=np.float64)
        is_right = side == "right"
        lmap = self.spec.contact_link_map(side)
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for finger in self.spec.fingers:
            suffix = self.spec.contact_link_suffixes.get(finger, "")
            link_name = lmap.get(finger) or self.spec.link_name(side, suffix)
            T = tf[link_name]
            local_p = thumb_pad if finger == "thumb" else finger_pad
            local_n = pad_nrm
            if is_right and suffix in self._right_link_mirror:
                m_link = self._right_link_mirror[suffix]
                local_p = m_link @ local_p
                local_n = m_link @ local_n
            p = T[:3, :3] @ local_p + T[:3, 3]
            n = T[:3, :3] @ local_n
            n_norm = float(np.linalg.norm(n))
            if n_norm > 1e-12:
                n = n / n_norm
            out[finger] = (p, n)
        return out

    def link_capsules(
        self, qpos: np.ndarray | list[float], *, side: str = "left"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(p0s, p1s, radii)`` of hand collision capsules in ``spec.ee_frame(side)`` frame."""
        tf = self.fk(qpos, side=side)
        caps = self.spec.capsules
        n = len(caps)
        p0s = np.empty((n, 3), dtype=np.float64)
        p1s = np.empty((n, 3), dtype=np.float64)
        radii = np.empty(n, dtype=np.float64)
        is_right = side == "right"
        for i, cap in enumerate(caps):
            T = tf[self.spec.link_name(side, cap.link_suffix)]
            a = np.asarray(cap.p0, dtype=np.float64)
            b = np.asarray(cap.p1, dtype=np.float64)
            if is_right and cap.link_suffix in self._right_link_mirror:
                m_link = self._right_link_mirror[cap.link_suffix]
                a = m_link @ a
                b = m_link @ b
            p0s[i] = T[:3, :3] @ a + T[:3, 3]
            p1s[i] = T[:3, :3] @ b + T[:3, 3]
            radii[i] = cap.radius
        return p0s, p1s, radii

    def tripod_pinch_geometry(self) -> TripodPinchGeometry:
        """Return cached FK-derived geometry for the wide-opening tripod_pinch template."""
        if self._tripod_geom is not None:
            return self._tripod_geom
        q_closed = self.clip_qpos(self.spec.tripod_pinch_closed_q, side="left", enforce_mcp_aa=True)
        q_open = self.clip_qpos(self.spec.tripod_pinch_open_q, side="left", enforce_mcp_aa=True)

        pads_c = self.elastomer_pads(q_closed, side="left")
        p_th_c, n_th_c = pads_c["thumb"]
        idx_key = "index" if "index" in pads_c else next((f for f in pads_c if f != "thumb"), "thumb")
        mid_key = "middle" if "middle" in pads_c else idx_key
        p_f_c = 0.5 * (pads_c[idx_key][0] + pads_c[mid_key][0])
        n_f_c = 0.5 * (pads_c[idx_key][1] + pads_c[mid_key][1])
        pinch_center = 0.5 * (p_th_c + p_f_c)

        closing_axis = n_th_c - n_f_c
        closing_axis = closing_axis / max(float(np.linalg.norm(closing_axis)), 1e-12)

        # Approach direction: from wrist/palm toward pinch point, orthogonalized to closing_axis
        app_origin = self.spec.pinch_approach_origin
        if self.spec.name == "wuji_hand2_1" and tuple(round(float(x), 4) for x in app_origin) == (
            -0.0686,
            -0.105,
            -0.0931,
        ):
            app_origin = (0.0, -0.02, -0.04)
        raw_app = pinch_center - np.asarray(app_origin, dtype=np.float64)
        raw_app = raw_app - float(np.dot(raw_app, closing_axis)) * closing_axis
        approach_dir = raw_app / max(float(np.linalg.norm(raw_app)), 1e-12)
        thumb_dir = np.cross(approach_dir, closing_axis)
        thumb_dir = thumb_dir / max(float(np.linalg.norm(thumb_dir)), 1e-12)

        pads_o = self.elastomer_pads(q_open, side="left")
        p_th_o = pads_o["thumb"][0]
        p_ix_o = pads_o[idx_key][0]
        p_mi_o = pads_o[mid_key][0]
        open_clear = float(min(np.linalg.norm(p_th_o - p_ix_o), np.linalg.norm(p_th_o - p_mi_o)))
        closed_gap = float(np.linalg.norm(p_th_c - p_f_c))

        tf_o = self.fk(q_open, side="left")
        mid_o = 0.5 * (p_th_o + 0.5 * (p_ix_o + p_mi_o))
        ix_mp_link = self.spec.link_name("left", self.spec.mp_corridor_link_suffixes[0])
        mi_mp_link = self.spec.link_name("left", self.spec.mp_corridor_link_suffixes[1])
        mp_dists = [float(np.linalg.norm(tf_o[lk][:3, 3] - mid_o)) for lk in (ix_mp_link, mi_mp_link) if lk in tf_o]
        mp_clear = min(mp_dists) if mp_dists else open_clear

        self._tripod_geom = TripodPinchGeometry(
            open_qpos=q_open,
            closed_qpos=q_closed,
            pinch_center=pinch_center,
            closing_axis=closing_axis,
            approach_dir=approach_dir,
            thumb_dir=thumb_dir,
            open_pad_clearance_m=open_clear,
            closed_pad_gap_m=closed_gap,
            mp_corridor_clearance_m=mp_clear,
        )
        return self._tripod_geom


class SharpaWaveKinematics(DexHandKinematics):
    """Backward-compatible Sharpa Wave kinematics class."""

    def __init__(
        self,
        urdf_path: Path | None = None,
        contract_path: Path | None = None,
    ) -> None:
        super().__init__(SHARPA_WAVE_SPEC, urdf_path=urdf_path, contract_path=contract_path)


_KIN_CACHE: dict[str, DexHandKinematics] = {}


def get_dexhand_kinematics(hand: str | DexHandSpec = "sharpa_wave") -> DexHandKinematics:
    """Return a lazily initialized singleton ``DexHandKinematics`` for ``hand``."""
    spec = get_dexhand_spec(hand) if isinstance(hand, str) else hand
    cached = _KIN_CACHE.get(spec.name)
    if cached is not None and cached.spec == spec:
        return cached
    kin = SharpaWaveKinematics() if spec.name == "sharpa_wave" and spec == SHARPA_WAVE_SPEC else DexHandKinematics(spec)
    _KIN_CACHE[spec.name] = kin
    return kin


def get_sharpa_kinematics() -> DexHandKinematics:
    """Return a lazily initialized singleton Sharpa Wave kinematics instance."""
    return get_dexhand_kinematics("sharpa_wave")


def refit_tripod_pinch_template(
    kin: DexHandKinematics | None = None,
    *,
    target_open_m: float = 0.092,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Re-solve wide-opening tripod_pinch ``(closed_q, open_q, open_clearance_m)`` via URDF FK."""
    kin = kin or get_sharpa_kinematics()
    spec = kin.spec
    k_act = spec.pinch_active_joints
    from scripts.dexhands import human_limits as _hl

    eff_left = _hl.apply_human_limits_by_name(
        kin.joints["left"][:k_act],
        np.column_stack([kin.lower["left"][:k_act], kin.upper["left"][:k_act]]),
    )
    lo = eff_left[:, 0].copy()
    hi = eff_left[:, 1].copy()
    aa_active = tuple(idx for idx in spec.mcp_aa_indices if idx < k_act)
    for aa_idx in aa_active:
        lo[aa_idx] = max(lo[aa_idx], -spec.mcp_aa_safe_limit)
        hi[aa_idx] = min(hi[aa_idx], spec.mcp_aa_safe_limit)
    tuck = np.asarray(spec.tuck_ring_pinky_q, dtype=np.float64)
    ix_mp_link = spec.link_name("left", spec.mp_corridor_link_suffixes[0])
    mi_mp_link = spec.link_name("left", spec.mp_corridor_link_suffixes[1])
    palm_fingers = np.asarray(spec.palm_fingers_axis, dtype=np.float64)
    palm_normal = np.asarray(spec.palm_normal_axis, dtype=np.float64)

    def _eval(q_act: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
        q_full = np.concatenate([q_act, tuck]) if len(tuck) > 0 else q_act
        pads = kin.elastomer_pads(q_full, side="left")
        tf = kin.fk(q_full, side="left")
        return (
            pads["thumb"][0],
            pads["index"][0],
            pads["middle"][0],
            pads["thumb"][1],
            pads["index"][1],
            pads["middle"][1],
            tf,
        )

    def _res_closed(q_act: np.ndarray) -> np.ndarray:
        p_th, p_ix, p_mi, n_th, n_ix, n_mi, _ = _eval(q_act)
        p_f = 0.5 * (p_ix + p_mi)
        diff_im = p_ix - p_mi
        return np.concatenate(
            [
                (p_th - p_f) * 20.0,
                np.array([float(np.dot(diff_im, palm_normal)), float(np.dot(diff_im, palm_fingers))]) * 15.0,
                np.array([float(np.dot(n_th, n_ix)) + 1.0, float(np.dot(n_th, n_mi)) + 1.0]) * 2.0,
                np.array(
                    [
                        max(0.0, 0.08 - float(np.dot(p_f, palm_normal))) * 5.0,
                        max(0.0, 0.14 - float(np.dot(p_f, palm_fingers))) * 5.0,
                        *[float(q_act[i]) for i in aa_active],
                    ]
                ),
            ]
        )

    x0_c = np.clip(np.asarray(spec.tripod_pinch_closed_q[:k_act], dtype=np.float64), lo, hi)
    sol_c = least_squares(_res_closed, x0_c, bounds=(lo, hi), max_nfev=600)
    q_closed_full = np.concatenate([sol_c.x, tuck]) if len(tuck) > 0 else sol_c.x
    q_closed = kin.clip_qpos(q_closed_full, side="left", enforce_mcp_aa=True)
    p_th_c, p_ix_c, p_mi_c, n_th_c, n_ix_c, n_mi_c, _ = _eval(q_closed[:k_act])
    center = 0.5 * (p_th_c + 0.5 * (p_ix_c + p_mi_c))
    axis = n_th_c - 0.5 * (n_ix_c + n_mi_c)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)

    def _res_open(q_act: np.ndarray) -> np.ndarray:
        p_th, p_ix, p_mi, n_th, n_ix, n_mi, tf = _eval(q_act)
        p_f = 0.5 * (p_ix + p_mi)
        d = p_f - p_th
        proj = float(np.dot(d, axis))
        perp = d - proj * axis
        mid = 0.5 * (p_th + p_f)
        d_mp_ix = float(np.linalg.norm(tf[ix_mp_link][:3, 3] - mid))
        d_mp_mi = float(np.linalg.norm(tf[mi_mp_link][:3, 3] - mid))
        return np.concatenate(
            [
                np.array([(proj - target_open_m) * 25.0]),
                perp * 12.0,
                (mid - center) * 8.0,
                np.array([float(np.dot(p_ix - p_mi, axis)), float(np.dot(p_ix - p_mi, palm_fingers))]) * 15.0,
                np.array(
                    [
                        float(np.dot(n_th, axis)) - 0.85,
                        float(np.dot(n_ix, -axis)) - 0.85,
                        float(np.dot(n_mi, -axis)) - 0.85,
                    ]
                )
                * 1.5,
                np.array([max(0.0, 0.055 - d_mp_ix) * 20.0, max(0.0, 0.055 - d_mp_mi) * 20.0]),
            ]
        )

    x0_o = np.clip(np.asarray(spec.tripod_pinch_open_q[:k_act], dtype=np.float64), lo, hi)
    sol_o = least_squares(_res_open, x0_o, bounds=(lo, hi), max_nfev=800)
    q_open_full = np.concatenate([sol_o.x, tuck]) if len(tuck) > 0 else sol_o.x
    q_open = kin.clip_qpos(q_open_full, side="left", enforce_mcp_aa=True)
    pads_o = kin.elastomer_pads(q_open, side="left")
    open_clear = float(
        min(
            np.linalg.norm(pads_o["thumb"][0] - pads_o["index"][0]),
            np.linalg.norm(pads_o["thumb"][0] - pads_o["middle"][0]),
        )
    )
    return q_closed, q_open, open_clear


# ---------------------------------------------------------------------------
# Deterministic Left -> Right Mirroring
# ---------------------------------------------------------------------------


def _rot_to_quat_wxyz(rot_mat: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(rot_mat).as_quat()
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


def _quat_wxyz_to_rot(q_wxyz: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _resolve_spec_for_grasp(grasp: dict[str, Any], hand: str | DexHandSpec | None) -> DexHandSpec:
    if isinstance(hand, DexHandSpec):
        return hand
    if isinstance(hand, str):
        return get_dexhand_spec(hand)
    ht = grasp.get("hand_type")
    if isinstance(ht, str):
        try:
            return get_dexhand_spec(ht)
        except KeyError:
            pass
    ee = grasp.get("ee_frame")
    if isinstance(ee, str):
        for spec in DEXHAND_REGISTRY.values():
            if ee in spec.ee_frames.values():
                return spec
    return SHARPA_WAVE_SPEC


def _clip_right_qpos(
    q_arr: np.ndarray,
    spec: DexHandSpec,
    kin: DexHandKinematics | None,
) -> np.ndarray:
    """Clip a right-hand joint vector to right contract limits (supports unregistered DexHandSpec clones)."""
    if kin is not None:
        return kin.clip_qpos(q_arr, side="right", enforce_mcp_aa=True)
    if spec.name in DEXHAND_REGISTRY and DEXHAND_REGISTRY.get_spec(spec.name) == spec:
        return get_dexhand_kinematics(spec).clip_qpos(q_arr, side="right", enforce_mcp_aa=True)
    raw = json.loads(spec.contract_path.read_text(encoding="utf-8"))
    hand_cfg = raw["hands"]["right"]
    joints = tuple(str(j) for j in hand_cfg["joints"])
    limits = hand_cfg["limits"]
    eff = hand_cfg.get("effective_active_limits") if spec.mimic_source_priority else None
    lo = np.array([float((eff[j] if eff and j in eff else limits[j])["lower"]) for j in joints], dtype=np.float64)
    hi = np.array([float((eff[j] if eff and j in eff else limits[j])["upper"]) for j in joints], dtype=np.float64)
    from scripts.dexhands import human_limits as _hl

    eff_r = _hl.apply_human_limits_by_name(joints, np.column_stack([lo, hi]))
    q = np.clip(np.asarray(q_arr, dtype=np.float64).copy(), eff_r[:, 0], eff_r[:, 1])
    if spec.mcp_aa_indices:
        lim = spec.mcp_aa_safe_limit
        for idx in spec.mcp_aa_indices:
            q[idx] = float(np.clip(q[idx], -lim, lim))
    return q


def mirror_grasp_left_to_right(
    grasp: dict[str, Any],
    *,
    hand: str | DexHandSpec | None = None,
    kin: DexHandKinematics | None = None,
    mirror_normal: np.ndarray | list[float] | None = None,
    mirror_origin: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    """Deterministically mirror a canonical `left` dexterous-hand grasp to `right`.

    Reflects the left hand across the plane passing through `mirror_origin`
    (default: `grasp["position"]`) with unit normal `u = mirror_normal`
    (default: `closing_axis` for `tripod_pinch`/`power_spherical`, or
    `approach_dir` for `power_cylindrical`/`handle_hook`).

    Uses the hand's `DexHandSpec` (inferred from `ee_frame` if `hand` is None):
        R_wrist_R = M_u @ R_wrist_L @ M_hand    (det = (-1)*(+1)*(-1) = +1 in SO(3))
        p_wrist_R = c + M_u @ (p_wrist_L - c)
        q_right = right_joint_signs * q_left
    """
    if grasp.get("hand_side") != "left":
        raise ValueError(f"mirror_grasp_left_to_right requires hand_side='left', got {grasp.get('hand_side')!r}")
    if hand is None and kin is not None:
        hand = kin.spec
    spec = _resolve_spec_for_grasp(grasp, hand)
    M_hand = spec.hand_mirror_matrix()
    joint_signs = spec.right_joint_signs_array()

    out = dict(grasp)
    c = np.asarray(grasp["position"] if mirror_origin is None else mirror_origin, dtype=np.float64)
    if mirror_normal is None:
        gtype = str(grasp.get("grasp_type", ""))
        default_key = "approach_dir" if gtype in ("power_cylindrical", "handle_hook") else "closing_axis"
        u = np.asarray(grasp[default_key], dtype=np.float64)
    else:
        u = np.asarray(mirror_normal, dtype=np.float64)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-12:
        raise ValueError("mirror_normal must be non-zero")
    u = u / u_norm
    M_u = np.eye(3, dtype=np.float64) - 2.0 * np.outer(u, u)

    p_pos = np.asarray(grasp["position"], dtype=np.float64)
    p_pos_r = c + M_u @ (p_pos - c)
    R_pos_l = _quat_wxyz_to_rot(grasp["quaternion_wxyz"])
    # Semantic frame [approach_dir, closing_axis, thumb_dir] always flips closing_axis (col 1)
    # to preserve approach_dir/thumb_dir reflection and det = +1 regardless of hand_mirror_diag.
    M_sem = np.diag([1.0, -1.0, 1.0])
    R_pos_r = M_u @ R_pos_l @ M_sem

    p_w = np.asarray(grasp["wrist_position"], dtype=np.float64)
    p_w_r = c + M_u @ (p_w - c)
    R_w_l = _quat_wxyz_to_rot(grasp["wrist_quaternion_wxyz"])
    R_w_r = M_u @ R_w_l @ M_hand

    # Semantic frame columns [approach_dir, closing_axis, thumb_dir] match R_pos_r (right-handed SO(3))
    app_r = R_pos_r[:, 0]
    cls_r = R_pos_r[:, 1]
    thm_r = R_pos_r[:, 2]

    q_pre_src = grasp["qpos_pre"] if "qpos_pre" in grasp else grasp["preshape_qpos"]
    q_tgt_src = grasp["qpos_squeeze"] if "qpos_squeeze" in grasp else grasp["target_qpos"]
    q_pre_r = _clip_right_qpos(joint_signs * np.asarray(q_pre_src, dtype=np.float64), spec, kin)
    q_tgt_r = _clip_right_qpos(joint_signs * np.asarray(q_tgt_src, dtype=np.float64), spec, kin)
    q_pre_list = [round(float(v), 4) for v in q_pre_r]
    q_tgt_list = [round(float(v), 4) for v in q_tgt_r]

    out["hand_side"] = "right"
    out["ee_frame"] = spec.ee_frame("right")
    out["position"] = [round(float(v), 5) for v in p_pos_r]
    out["quaternion_wxyz"] = [round(float(v), 5) for v in _rot_to_quat_wxyz(R_pos_r)]
    out["wrist_position"] = [round(float(v), 5) for v in p_w_r]
    out["wrist_quaternion_wxyz"] = [round(float(v), 5) for v in _rot_to_quat_wxyz(R_w_r)]
    out["approach_dir"] = [round(float(v), 5) for v in (app_r / max(float(np.linalg.norm(app_r)), 1e-12))]
    out["closing_axis"] = [round(float(v), 5) for v in (cls_r / max(float(np.linalg.norm(cls_r)), 1e-12))]
    out["thumb_dir"] = [round(float(v), 5) for v in (thm_r / max(float(np.linalg.norm(thm_r)), 1e-12))]
    if "preshape_qpos" in grasp or "qpos_pre" not in grasp:
        out["preshape_qpos"] = list(q_pre_list)
    if "qpos_pre" in grasp:
        out["qpos_pre"] = list(q_pre_list)
    if "target_qpos" in grasp or "qpos_squeeze" not in grasp:
        out["target_qpos"] = list(q_tgt_list)
    if "qpos_squeeze" in grasp:
        out["qpos_squeeze"] = list(q_tgt_list)
    if "qpos_grasp" in grasp and grasp["qpos_grasp"] is not None:
        q_grasp_r = _clip_right_qpos(joint_signs * np.asarray(grasp["qpos_grasp"], dtype=np.float64), spec, kin)
        out["qpos_grasp"] = [round(float(v), 4) for v in q_grasp_r]
    if "contact_points_local" in grasp and isinstance(grasp["contact_points_local"], list):
        out["contact_points_local"] = [
            [round(float(v), 5) for v in (c + M_u @ (np.asarray(pt, dtype=np.float64) - c))]
            for pt in grasp["contact_points_local"]
        ]
    if "contact_normals_local" in grasp and isinstance(grasp["contact_normals_local"], list):
        mirrored_nrms = []
        for n in grasp["contact_normals_local"]:
            mn = M_u @ np.asarray(n, dtype=np.float64)
            mn_norm = float(np.linalg.norm(mn))
            if mn_norm > 1e-12:
                mn = mn / mn_norm
            mirrored_nrms.append([round(float(v), 5) for v in mn])
        out["contact_normals_local"] = mirrored_nrms
    return out


# ---------------------------------------------------------------------------
# Synergy Pose Parameterizations (all 4 primitives, config-driven via DexHandSpec)
# ---------------------------------------------------------------------------


def _eval_synergy_template(
    tmpl: SynergyPoseTemplate,
    tightness: float,
    kin: DexHandKinematics,
) -> tuple[np.ndarray, np.ndarray]:
    t = float(np.clip(tightness, 0.0, 1.0))
    q_pre = np.asarray(tmpl.preshape_q, dtype=np.float64)
    q_t0 = np.asarray(tmpl.target_t0_q, dtype=np.float64)
    q_t1 = np.asarray(tmpl.target_t1_q, dtype=np.float64)
    q_tgt = (1.0 - t) * q_t0 + t * q_t1
    return (
        kin.clip_qpos(q_pre, side="left", enforce_mcp_aa=True),
        kin.clip_qpos(q_tgt, side="left", enforce_mcp_aa=True),
    )


def power_cylindrical_qpos(radius_m: float, kin: DexHandKinematics) -> tuple[np.ndarray, np.ndarray]:
    """Radius-adapted DoF (preshape, target) for side cylindrical power wrap."""
    r = float(np.clip(radius_m, 0.0225, 0.0575))
    t = (0.0575 - r) / (0.0575 - 0.0225)
    return _eval_synergy_template(kin.spec.power_cylindrical, t, kin)


def power_spherical_qpos(radius_m: float, kin: DexHandKinematics) -> tuple[np.ndarray, np.ndarray]:
    """Radius-adapted DoF (preshape, target) for 5-finger spherical dome grasp."""
    r = float(np.clip(radius_m, 0.0225, 0.0525))
    t = (0.0525 - r) / (0.0525 - 0.0225)
    return _eval_synergy_template(kin.spec.power_spherical, t, kin)


def tripod_pinch_qpos(
    width_m: float,
    kin: DexHandKinematics,
    *,
    clear_m: float = 0.018,
    squeeze_m: float = 0.006,
) -> tuple[np.ndarray, np.ndarray]:
    """Width-adapted DoF (preshape, target) from the wide-opening tripod_pinch template."""
    geom = kin.tripod_pinch_geometry()
    span = max(geom.open_pad_clearance_m - geom.closed_pad_gap_m, 1e-3)
    w = float(np.clip(width_m, 0.008, 0.070))

    alpha_pre = float(np.clip((w + clear_m - geom.closed_pad_gap_m) / span, 0.15, 1.0))
    alpha_tgt = float(np.clip((w - squeeze_m - geom.closed_pad_gap_m) / span, 0.0, 0.95))

    q_pre = (1.0 - alpha_pre) * geom.closed_qpos + alpha_pre * geom.open_qpos
    q_tgt = (1.0 - alpha_tgt) * geom.closed_qpos + alpha_tgt * geom.open_qpos
    return (
        kin.clip_qpos(q_pre, side="left", enforce_mcp_aa=True),
        kin.clip_qpos(q_tgt, side="left", enforce_mcp_aa=True),
    )


def handle_hook_qpos(thickness_m: float, kin: DexHandKinematics) -> tuple[np.ndarray, np.ndarray]:
    """DoF (preshape, target) for index+middle+ring handle hook + thumb brace."""
    w = float(np.clip(thickness_m, 0.012, 0.045))
    t = (0.045 - w) / (0.045 - 0.012)
    return _eval_synergy_template(kin.spec.handle_hook, t, kin)


# ---------------------------------------------------------------------------
# Vectorized 3D Capsule Collision & Tabletop Clearance
# ---------------------------------------------------------------------------


def check_hand_capsules_collision(
    surface_pts: np.ndarray,
    cap_p0_hand: np.ndarray,
    cap_p1_hand: np.ndarray,
    cap_r: np.ndarray,
    wrist_pos: np.ndarray,
    wrist_rot: np.ndarray,
    *,
    support_z: float,
    palm_capsule_count: int = _PALM_CAPSULE_COUNT,
    palm_pen_tol: float = 0.003,
    finger_pen_tol: float = 0.006,
    table_tol: float = 0.005,
) -> tuple[bool, float, float]:
    """Vectorized collision check of hand capsules against object surface points & tabletop.

    Returns ``(collision_free, palm_min_clearance_m, table_clearance_m)``.
    """
    a = cap_p0_hand @ wrist_rot.T + wrist_pos  # (K, 3)
    b = cap_p1_hand @ wrist_rot.T + wrist_pos  # (K, 3)

    min_z = float(min(np.min(a[:, 2] - cap_r), np.min(b[:, 2] - cap_r)))
    table_clear = min_z - support_z
    if table_clear < -table_tol:
        return False, -1.0, table_clear

    if len(surface_pts) == 0:
        return True, float("inf"), table_clear

    ab = b - a  # (K, 3)
    ab2 = np.sum(ab * ab, axis=-1)  # (K,)
    ap = surface_pts[:, None, :] - a[None, :, :]  # (M, K, 3)
    t = np.sum(ap * ab[None, :, :], axis=-1) / np.maximum(ab2[None, :], 1e-12)
    t = np.clip(t, 0.0, 1.0)
    closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(surface_pts[:, None, :] - closest, axis=-1) - cap_r[None, :]  # (M, K)

    palm_min = float(np.min(dists[:, :palm_capsule_count]))
    if palm_min < -palm_pen_tol:
        return False, palm_min, table_clear
    if palm_capsule_count < dists.shape[1]:
        finger_min = float(np.min(dists[:, palm_capsule_count:]))
        if finger_min < -finger_pen_tol:
            return False, palm_min, table_clear
    return True, palm_min, table_clear


# ---------------------------------------------------------------------------
# Candidate Generators (4 Primitives)
# ---------------------------------------------------------------------------


def _build_hand_frame(approach_dir: np.ndarray, closing_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build orthonormal (approach, closing, thumb) basis from approach & closing vectors."""
    x = approach_dir / max(float(np.linalg.norm(approach_dir)), 1e-12)
    y = closing_axis - float(np.dot(closing_axis, x)) * x
    yn = float(np.linalg.norm(y))
    if yn < 1e-9:
        ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        y = np.cross(ref, x)
        yn = float(np.linalg.norm(y))
    y = y / max(yn, 1e-12)
    z = np.cross(x, y)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    return x, y, z


def _make_grasp_entry(
    *,
    grasp_type: str,
    position: np.ndarray,
    approach_dir: np.ndarray,
    closing_axis: np.ndarray,
    thumb_dir: np.ndarray,
    wrist_pos: np.ndarray,
    wrist_rot: np.ndarray,
    width: float,
    preshape_qpos: np.ndarray,
    target_qpos: np.ndarray,
    thumb_first_joints: int,
    thumb_lead_ratio: float,
    contact_fingers: list[str],
    part_tag: str,
    score: float,
    ee_frame: str = "left_hand_flange",
    hand_type: str = "sharpa_wave",
    qpos_grasp: np.ndarray | None = None,
    contact_points_local: list[list[float]] | None = None,
    contact_normals_local: list[list[float]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    R_sem = np.column_stack([approach_dir, closing_axis, thumb_dir])
    if float(np.linalg.det(R_sem)) < 0.0:
        R_sem[:, 2] = -R_sem[:, 2]
        thumb_dir = R_sem[:, 2]
    q_pre_list = [round(float(v), 4) for v in preshape_qpos]
    q_sq_list = [round(float(v), 4) for v in target_qpos]
    q_grasp_list = [round(float(v), 4) for v in (target_qpos if qpos_grasp is None else qpos_grasp)]
    fingers_list = list(contact_fingers)
    return {
        "id": "",
        "hand_type": str(hand_type),
        "hand_side": "left",
        "ee_frame": ee_frame,
        "grasp_type": grasp_type,
        "position": [round(float(v), 5) for v in position],
        "quaternion_wxyz": [round(float(v), 5) for v in _rot_to_quat_wxyz(R_sem)],
        "wrist_position": [round(float(v), 5) for v in wrist_pos],
        "wrist_quaternion_wxyz": [round(float(v), 5) for v in _rot_to_quat_wxyz(wrist_rot)],
        "approach_dir": [round(float(v), 5) for v in approach_dir],
        "closing_axis": [round(float(v), 5) for v in closing_axis],
        "thumb_dir": [round(float(v), 5) for v in thumb_dir],
        "width": round(float(width), 5),
        "preshape_qpos": q_pre_list,
        "target_qpos": q_sq_list,
        "qpos_pre": list(q_pre_list),
        "qpos_grasp": q_grasp_list,
        "qpos_squeeze": list(q_sq_list),
        "close_schedule": {
            "thumb_first_joints": int(thumb_first_joints),
            "thumb_lead_ratio": round(float(thumb_lead_ratio), 3),
        },
        "contact_fingers": fingers_list,
        "grip_fingers": list(fingers_list),
        "contact_points_local": list(contact_points_local or []),
        "contact_normals_local": list(contact_normals_local or []),
        "metrics": dict(
            metrics
            or {
                "q1": 0.0,
                "press_fraction": 0.0,
                "opposition_deg": 0.0,
                "need_n": None,
                "penetration_mm": 0.0,
            }
        ),
        "part_tag": part_tag,
        "tag_source": "geometry",
        "score": round(float(np.clip(score, 0.0, 1.0)), 4),
        "source": "dexonomy_cleanroom_geom",
        "verified": False,
        "sim_score": None,
    }


def _generate_power_cylindrical(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: DexHandKinematics,
    *,
    n_azimuths: int = 12,
) -> list[dict[str, Any]]:
    spec = kin.spec
    ext = bounds_max - bounds_min
    height = float(ext[2])
    if height < 0.055:
        return []
    support_z = float(bounds_min[2])

    # Sample 3 candidate grasp heights along object body/neck, keeping thumb (+20 mm) & index (+30 mm)
    # below the top rim on short 7.5-9 cm cups while keeping pinky clear of the tabletop.
    z_lo = max(support_z + 0.038, support_z + 0.35 * height)
    z_hi = min(float(bounds_max[2]) - 0.032, support_z + 0.65 * height)
    if z_lo > z_hi:
        z_levels = [float(np.clip(support_z + 0.48 * height, support_z + 0.036, float(bounds_max[2]) - 0.024))]
    else:
        z_levels = list(np.linspace(z_lo, z_hi, 3))

    palm_fingers = np.asarray(spec.palm_fingers_axis, dtype=np.float64)
    palm_normal = np.asarray(spec.palm_normal_axis, dtype=np.float64)
    palm_thumb = np.asarray(spec.palm_thumb_axis, dtype=np.float64)
    palm_surface = np.asarray(spec.palm_surface_point, dtype=np.float64)
    H_local = np.column_stack([palm_fingers, palm_normal, palm_thumb])
    ee_frame = spec.ee_frame("left")
    palm_cap_n = spec.palm_capsule_count
    tmpl = spec.power_cylindrical
    candidates: list[dict[str, Any]] = []

    for z_lvl in z_levels:
        band = np.abs(pts[:, 2] - z_lvl) <= max(0.018, 0.14 * height)
        if int(np.sum(band)) < 8:
            continue
        band_pts = pts[band]
        c_xy = np.mean(band_pts[:, :2], axis=0)
        radii_xy = np.linalg.norm(band_pts[:, :2] - c_xy[None, :], axis=-1)
        r_local = float(np.percentile(radii_xy, 80))
        width = 2.0 * r_local
        if width < 0.045 or width > 0.115:
            continue

        q_pre, q_tgt = power_cylindrical_qpos(r_local, kin)
        cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")
        part_tag = "neck" if (z_lvl > support_z + 0.65 * height and width < 0.068) else "body"
        pos = np.array([c_xy[0], c_xy[1], z_lvl], dtype=np.float64)

        for k in range(n_azimuths):
            theta = 2.0 * math.pi * k / n_azimuths
            palm_in = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
            thumb_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            fingers_dir = np.cross(thumb_up, palm_in)
            fingers_dir = fingers_dir / max(float(np.linalg.norm(fingers_dir)), 1e-12)

            # wrist_rot maps H_local columns [fingers, palm, thumb] -> [fingers_dir, palm_in, thumb_up]
            W_target = np.column_stack([fingers_dir, palm_in, thumb_up])
            wrist_rot = W_target @ H_local.T

            # Place palm_surface + (r_local + 0.001) along palm_in at pos (flush palm preload)
            reach_hand = palm_surface + (r_local + 0.001) * palm_normal
            wrist_pos = pos - wrist_rot @ reach_hand

            ok, palm_clear, table_clear = check_hand_capsules_collision(
                pts,
                cap_p0,
                cap_p1,
                cap_r,
                wrist_pos,
                wrist_rot,
                support_z=support_z,
                palm_capsule_count=palm_cap_n,
            )
            if not ok:
                continue

            com_dist = float(np.linalg.norm(pos - com))
            com_score = math.exp(-((com_dist / max(float(np.linalg.norm(ext)), 0.05)) ** 2))
            clear_score = float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
            table_score = float(np.clip(table_clear / 0.03, 0.0, 1.0))
            width_opt = 1.0 - abs(width - 0.075) / 0.06
            score = 0.35 * com_score + 0.25 * clear_score + 0.20 * table_score + 0.20 * np.clip(width_opt, 0.0, 1.0)

            candidates.append(
                _make_grasp_entry(
                    grasp_type="power_cylindrical",
                    position=pos,
                    approach_dir=palm_in,
                    closing_axis=fingers_dir,
                    thumb_dir=thumb_up,
                    wrist_pos=wrist_pos,
                    wrist_rot=wrist_rot,
                    width=width,
                    preshape_qpos=q_pre,
                    target_qpos=q_tgt,
                    thumb_first_joints=tmpl.thumb_first_joints,
                    thumb_lead_ratio=tmpl.thumb_lead_ratio,
                    contact_fingers=list(spec.fingers),
                    part_tag=part_tag,
                    score=score,
                    ee_frame=ee_frame,
                    hand_type=spec.name,
                )
            )
    return candidates


def _generate_power_spherical(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: DexHandKinematics,
    *,
    n_azimuths: int = 8,
) -> list[dict[str, Any]]:
    spec = kin.spec
    ext = bounds_max - bounds_min
    support_z = float(bounds_min[2])
    xy_span = float(0.5 * (ext[0] + ext[1]))
    if xy_span < 0.045 or xy_span > 0.105:
        return []

    r_est = 0.5 * xy_span
    q_pre, q_tgt = power_spherical_qpos(r_est, kin)
    cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")

    # Anchor near upper center of object
    pos = np.array([com[0], com[1], float(bounds_min[2] + 0.60 * ext[2])], dtype=np.float64)
    palm_fingers = np.asarray(spec.palm_fingers_axis, dtype=np.float64)
    palm_normal = np.asarray(spec.palm_normal_axis, dtype=np.float64)
    palm_thumb = np.asarray(spec.palm_thumb_axis, dtype=np.float64)
    dome_base = np.asarray(spec.dome_anchor_base, dtype=np.float64)
    H_local = np.column_stack([palm_fingers, palm_normal, palm_thumb])
    ee_frame = spec.ee_frame("left")
    palm_cap_n = spec.palm_capsule_count
    tmpl = spec.power_spherical
    candidates: list[dict[str, Any]] = []

    for tilt_deg in (0.0, 35.0, 55.0):
        tilt = math.radians(tilt_deg)
        az_count = 4 if tilt_deg == 0.0 else n_azimuths
        for k in range(az_count):
            theta = 2.0 * math.pi * k / az_count
            # Palm normal points downward/oblique into object center
            palm_in = np.array(
                [math.sin(tilt) * math.cos(theta), math.sin(tilt) * math.sin(theta), -math.cos(tilt)],
                dtype=np.float64,
            )
            palm_in = palm_in / max(float(np.linalg.norm(palm_in)), 1e-12)
            ref = np.array([-math.sin(theta), math.cos(theta), 0.0], dtype=np.float64)
            fingers_dir = np.cross(palm_in, ref)
            fingers_dir = fingers_dir / max(float(np.linalg.norm(fingers_dir)), 1e-12)
            thumb_dir = np.cross(palm_in, fingers_dir)
            thumb_dir = thumb_dir / max(float(np.linalg.norm(thumb_dir)), 1e-12)

            W_target = np.column_stack([fingers_dir, palm_in, thumb_dir])
            wrist_rot = W_target @ H_local.T

            # Palm dome sits r_est + 0.012 above pos along -palm_in, centered at mid-palm
            dome_anchor = dome_base + (r_est + 0.012) * palm_normal
            wrist_pos = pos - wrist_rot @ dome_anchor

            ok, palm_clear, table_clear = check_hand_capsules_collision(
                pts,
                cap_p0,
                cap_p1,
                cap_r,
                wrist_pos,
                wrist_rot,
                support_z=support_z,
                palm_capsule_count=palm_cap_n,
            )
            if not ok:
                continue

            top_pref = 1.0 - 0.25 * (tilt_deg / 60.0)
            clear_score = float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
            table_score = float(np.clip(table_clear / 0.03, 0.0, 1.0))
            score = 0.40 * top_pref + 0.30 * clear_score + 0.30 * table_score

            candidates.append(
                _make_grasp_entry(
                    grasp_type="power_spherical",
                    position=pos,
                    approach_dir=palm_in,
                    closing_axis=fingers_dir,
                    thumb_dir=thumb_dir,
                    wrist_pos=wrist_pos,
                    wrist_rot=wrist_rot,
                    width=xy_span,
                    preshape_qpos=q_pre,
                    target_qpos=q_tgt,
                    thumb_first_joints=tmpl.thumb_first_joints,
                    thumb_lead_ratio=tmpl.thumb_lead_ratio,
                    contact_fingers=list(spec.fingers),
                    part_tag="body_top",
                    score=score,
                    ee_frame=ee_frame,
                    hand_type=spec.name,
                )
            )
    return candidates


def _generate_tripod_pinch(
    pts: np.ndarray,
    nrms: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: DexHandKinematics,
    rng: np.random.Generator,
    *,
    max_pairs: int = 80,
    n_angles: int = 8,
) -> list[dict[str, Any]]:
    spec = kin.spec
    ext = bounds_max - bounds_min
    support_z = float(bounds_min[2])
    geom = kin.tripod_pinch_geometry()
    H_pinch = np.column_stack([geom.approach_dir, geom.closing_axis, geom.thumb_dir])
    ee_frame = spec.ee_frame("left")
    palm_cap_n = spec.palm_capsule_count

    # Vectorized antipodal pair search over sampled surface points
    n_pts = len(pts)
    if n_pts < 4:
        return []
    sub_n = min(n_pts, 180)
    idx_sub = rng.choice(n_pts, size=sub_n, replace=False) if n_pts > sub_n else np.arange(n_pts)
    p_sub = pts[idx_sub]
    n_sub = nrms[idx_sub]

    diff = p_sub[None, :, :] - p_sub[:, None, :]  # (S, S, 3): p_j - p_i
    dist = np.linalg.norm(diff, axis=-1)  # (S, S)
    valid_w = (dist >= 0.008) & (dist <= 0.070)
    iu, ju = np.where(np.triu(valid_w, k=1))
    if len(iu) == 0:
        return []

    dirs = diff[iu, ju] / dist[iu, ju, None]  # p_i -> p_j
    # Outward normals should oppose each other along dirs: n_i . dirs < -cos_cone and n_j . dirs > cos_cone
    cos_cone = 1.0 / math.sqrt(1.0 + 0.45 * 0.45)  # ~0.91 (mu=0.45)
    c1 = -np.einsum("ij,ij->i", n_sub[iu], dirs)
    c2 = np.einsum("ij,ij->i", n_sub[ju], dirs)
    anti = (c1 >= cos_cone) & (c2 >= cos_cone)
    iu, ju, dirs = iu[anti], ju[anti], dirs[anti]
    c1, c2 = c1[anti], c2[anti]
    if len(iu) == 0:
        return []

    widths = dist[iu, ju]
    mids = 0.5 * (p_sub[iu] + p_sub[ju])
    # Rank pairs by antipodal alignment & upper-half accessibility
    align = 0.5 * (c1 + c2)
    z_rel = (mids[:, 2] - support_z) / max(float(ext[2]), 1e-4)
    pair_score = 0.6 * align + 0.4 * np.clip(z_rel, 0.0, 1.0)
    order = np.argsort(-pair_score)[:max_pairs]

    candidates: list[dict[str, Any]] = []
    # Cache capsule sets by quantized width (2 mm buckets) for speed
    cap_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for idx in order:
        mid = mids[idx]
        w = float(widths[idx])
        cls_axis = dirs[idx]
        w_bin = int(round(w * 500.0))
        if w_bin not in cap_cache:
            q_pre, q_tgt = tripod_pinch_qpos(w, kin)
            cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")
            cap_cache[w_bin] = (q_pre, q_tgt, cap_p0, cap_p1, cap_r)
        q_pre, q_tgt, cap_p0, cap_p1, cap_r = cap_cache[w_bin]

        # Build orthonormal frame perpendicular to closing_axis and test top/angled approaches
        ref = np.array([0.0, 0.0, 1.0]) if abs(cls_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u1 = np.cross(cls_axis, ref)
        u1 = u1 / max(float(np.linalg.norm(u1)), 1e-12)
        u2 = np.cross(cls_axis, u1)
        u2 = u2 / max(float(np.linalg.norm(u2)), 1e-12)

        for a_i in range(n_angles):
            phi = 2.0 * math.pi * a_i / n_angles
            app = math.cos(phi) * u1 + math.sin(phi) * u2
            if app[2] > -0.15:
                continue  # reject upward/shallow approaches that collide with tabletop
            for cls_sign in (1.0, -1.0):
                app_u, cls_u, thm_u = _build_hand_frame(app, cls_sign * cls_axis)
                W_target = np.column_stack([app_u, cls_u, thm_u])
                wrist_rot = W_target @ H_pinch.T
                wrist_pos = mid - wrist_rot @ geom.pinch_center

                ok, palm_clear, table_clear = check_hand_capsules_collision(
                    pts,
                    cap_p0,
                    cap_p1,
                    cap_r,
                    wrist_pos,
                    wrist_rot,
                    support_z=support_z,
                    palm_capsule_count=palm_cap_n,
                )
                if not ok:
                    continue

                z_norm = (mid[2] - support_z) / max(float(ext[2]), 1e-4)
                part_tag = "rim" if (z_norm > 0.78 and w < 0.025) else ("lid" if z_norm > 0.82 else "body_top")
                com_dist = float(np.linalg.norm(mid - com))
                com_s = math.exp(-((com_dist / max(float(np.linalg.norm(ext)), 0.05)) ** 2))
                top_s = float(np.clip(-app_u[2], 0.0, 1.0))
                clear_s = float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
                score = 0.35 * float(align[idx]) + 0.25 * top_s + 0.20 * com_s + 0.20 * clear_s

                pinch_fingers = [f for f in ("thumb", "index", "middle") if f in spec.fingers] or list(spec.fingers[:3])
                candidates.append(
                    _make_grasp_entry(
                        grasp_type="tripod_pinch",
                        position=mid,
                        approach_dir=app_u,
                        closing_axis=cls_u,
                        thumb_dir=thm_u,
                        wrist_pos=wrist_pos,
                        wrist_rot=wrist_rot,
                        width=w,
                        preshape_qpos=q_pre,
                        target_qpos=q_tgt,
                        thumb_first_joints=0,
                        thumb_lead_ratio=0.0,
                        contact_fingers=pinch_fingers,
                        part_tag=part_tag,
                        score=score,
                        ee_frame=ee_frame,
                        hand_type=spec.name,
                    )
                )
    return candidates


def _generate_elongated_tripod_pinch(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: DexHandKinematics,
    *,
    mass_kg: float | None = None,
) -> list[dict[str, Any]]:
    """Systematic cross-axis top-down & tilted tripod_pinch generator for elongated, flat, or tall-narrow objects.

    Random surface-pair sampling often misses opposite narrow walls on thin bars (pens, tools, cutlery,
    remotes) and tall narrow boxes, and concentrates near CoM rather than off-center handover stations.
    This generator projects surface points onto 2D horizontal PCA axes `(u_long, u_narrow)` and samples
    center + `±shift` stations along `u_long`, measuring each slice's actual local cross-section width
    and height before URDF capsule collision checking.
    """
    spec = kin.spec
    ext = bounds_max - bounds_min
    height = float(ext[2])
    narrow_xy = float(min(ext[0], ext[1]))
    long_xy = float(max(ext[0], ext[1]))
    if len(pts) < 12 or narrow_xy > 0.074 or (long_xy < 0.082 and height > 0.042):
        return []

    support_z = float(bounds_min[2])
    geom = kin.tripod_pinch_geometry()
    H_pinch = np.column_stack([geom.approach_dir, geom.closing_axis, geom.thumb_dir])
    ee_frame = spec.ee_frame("left")
    palm_cap_n = spec.palm_capsule_count

    # 2D horizontal PCA for exact (u_long, u_narrow) regardless of mesh yaw
    xy = pts[:, :2]
    xy_mean = np.mean(xy, axis=0)
    xy_centered = xy - xy_mean[None, :]
    cov = (xy_centered.T @ xy_centered) / max(len(xy), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    long_2d = eigvecs[:, 1]
    narrow_2d = eigvecs[:, 0]
    u_long = np.array([float(long_2d[0]), float(long_2d[1]), 0.0], dtype=np.float64)
    u_long /= max(float(np.linalg.norm(u_long)), 1e-12)
    u_narrow = np.array([float(narrow_2d[0]), float(narrow_2d[1]), 0.0], dtype=np.float64)
    u_narrow /= max(float(np.linalg.norm(u_narrow)), 1e-12)

    proj_long = (pts - np.array([xy_mean[0], xy_mean[1], 0.0])) @ u_long
    l_min = float(np.percentile(proj_long, 2))
    l_max = float(np.percentile(proj_long, 98))
    l_span = l_max - l_min
    if l_span < 0.040:
        return []
    l_mid = 0.5 * (l_min + l_max)

    # Sample center + off-center handover stations along u_long
    if l_span >= 0.095:
        shift = float(np.clip(0.28 * l_span, 0.030, max(0.030, 0.5 * l_span - 0.015)))
        stations = [0.0, shift, -shift, 0.5 * shift, -0.5 * shift]
    else:
        stations = [0.0]

    slice_half = max(0.015, 0.11 * l_span)
    candidates: list[dict[str, Any]] = []
    cap_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for s_off in stations:
        s_pos = l_mid + s_off
        mask = np.abs(proj_long - s_pos) <= slice_half
        if int(np.sum(mask)) < 6:
            continue
        s_pts = pts[mask]
        z_top = float(np.percentile(s_pts[:, 2], 95))
        local_h = z_top - support_z
        if local_h < 0.012:
            continue

        # Measure narrow cross-section on upper portion of the slice (where tripod fingers pinch)
        upper = s_pts[s_pts[:, 2] >= support_z + 0.35 * local_h]
        if len(upper) < 4:
            upper = s_pts
        proj_n = (upper - np.array([xy_mean[0], xy_mean[1], 0.0])) @ u_narrow
        n_lo = float(np.percentile(proj_n, 5))
        n_hi = float(np.percentile(proj_n, 95))
        w_loc = n_hi - n_lo
        if w_loc < 0.008 or w_loc > 0.070:
            continue
        n_mid = 0.5 * (n_lo + n_hi)

        # Firmer elastomer preload on heavier or wider elongated bars to resist off-center torque slip
        squeeze_m = 0.010 if (w_loc >= 0.025 or (mass_kg is not None and mass_kg > 0.20)) else 0.007
        cache_key = (int(round(w_loc * 500.0)), int(round(squeeze_m * 1000.0)))
        if cache_key not in cap_cache:
            q_pre, q_tgt = tripod_pinch_qpos(w_loc, kin, clear_m=0.018, squeeze_m=squeeze_m)
            cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")
            cap_cache[cache_key] = (q_pre, q_tgt, cap_p0, cap_p1, cap_r)
        q_pre, q_tgt, cap_p0, cap_p1, cap_r = cap_cache[cache_key]

        if local_h > 0.060:
            z_levels = [z_top - 0.018, max(support_z + 0.032, z_top - 0.034)]
        else:
            z_lo = max(support_z + 0.010, support_z + 0.52 * local_h)
            z_hi = max(support_z + 0.015, z_top - 0.004)
            z_levels = [z_lo] if abs(z_hi - z_lo) < 0.004 else [z_lo, z_hi]

        table_tol = 0.012 if local_h <= 0.038 else 0.006
        finger_tol = 0.008 if local_h <= 0.038 else 0.006
        base_xy = np.array([xy_mean[0], xy_mean[1], 0.0], dtype=np.float64) + s_pos * u_long + n_mid * u_narrow

        # Pure top-down + gentle 18-deg tilt leaning wrist outward along s_off (ideal for handover clearance)
        tilt_sign = 1.0 if s_off >= 0.0 else -1.0
        app_dirs = [np.array([0.0, 0.0, -1.0], dtype=np.float64)]
        if abs(s_off) >= 0.020:
            app_tilt = -0.31 * tilt_sign * u_long + np.array([0.0, 0.0, -0.95], dtype=np.float64)
            app_tilt /= max(float(np.linalg.norm(app_tilt)), 1e-12)
            app_dirs.append(app_tilt)

        is_end = abs(s_off) >= 0.025
        part_tag = "end_grip" if is_end else ("rim" if local_h > 0.085 else "body_top")

        for z_lvl in z_levels:
            mid = np.array([base_xy[0], base_xy[1], float(z_lvl)], dtype=np.float64)
            for app_raw in app_dirs:
                for cls_sign in (1.0, -1.0):
                    app_u, cls_u, thm_u = _build_hand_frame(app_raw, cls_sign * u_narrow)
                    W_target = np.column_stack([app_u, cls_u, thm_u])
                    wrist_rot = W_target @ H_pinch.T
                    wrist_pos = mid - wrist_rot @ geom.pinch_center

                    ok, palm_clear, table_clear = check_hand_capsules_collision(
                        pts,
                        cap_p0,
                        cap_p1,
                        cap_r,
                        wrist_pos,
                        wrist_rot,
                        support_z=support_z,
                        palm_capsule_count=palm_cap_n,
                        finger_pen_tol=finger_tol,
                        table_tol=table_tol,
                    )
                    if not ok:
                        continue

                    com_dist = float(np.linalg.norm(mid - com))
                    com_s = math.exp(-((com_dist / max(float(np.linalg.norm(ext)), 0.06)) ** 2))
                    top_s = float(np.clip(-app_u[2], 0.0, 1.0))
                    clear_s = float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
                    # Keep end_grip competitive with center grasps so NMS preserves both ends & center
                    end_bonus = 0.06 if is_end else 0.0
                    score = 0.34 * top_s + 0.24 * com_s + 0.22 * clear_s + 0.14 + end_bonus

                    pinch_fingers = [f for f in ("thumb", "index", "middle") if f in spec.fingers] or list(
                        spec.fingers[:3]
                    )
                    candidates.append(
                        _make_grasp_entry(
                            grasp_type="tripod_pinch",
                            position=mid,
                            approach_dir=app_u,
                            closing_axis=cls_u,
                            thumb_dir=thm_u,
                            wrist_pos=wrist_pos,
                            wrist_rot=wrist_rot,
                            width=w_loc,
                            preshape_qpos=q_pre,
                            target_qpos=q_tgt,
                            thumb_first_joints=0,
                            thumb_lead_ratio=0.0,
                            contact_fingers=pinch_fingers,
                            part_tag=part_tag,
                            score=score,
                            ee_frame=ee_frame,
                            hand_type=spec.name,
                        )
                    )
    return candidates


def _detect_handle_points(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
) -> np.ndarray:
    """Detect off-center thin handle protrusion points (e.g. mug handle) from geometry."""
    ext = bounds_max - bounds_min
    if float(ext[2]) < 0.05 or max(float(ext[0]), float(ext[1])) < 0.06:
        return np.empty((0, 3), dtype=np.float64)
    # Estimate main-body radial envelope from median XY; handle points protrude radially
    c_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - c_xy[None, :], axis=-1)
    r_med = float(np.median(r_xy))
    if r_med < 0.015:
        return np.empty((0, 3), dtype=np.float64)
    protrusion = pts[r_xy > r_med + max(0.016, 0.28 * r_med)]
    if len(protrusion) < 8:
        return np.empty((0, 3), dtype=np.float64)
    # Check angular concentration: a handle occupies a narrow angular sector (< 90 deg)
    ang = np.arctan2(protrusion[:, 1] - c_xy[1], protrusion[:, 0] - c_xy[0])
    mean_dir = np.array([float(np.mean(np.cos(ang))), float(np.mean(np.sin(ang)))])
    concentration = float(np.linalg.norm(mean_dir))
    if concentration < 0.75:
        return np.empty((0, 3), dtype=np.float64)
    # Check handle bar cross-section is genuinely compact (not a wide box face/corner)
    out_dir = mean_dir / concentration
    tang_dir = np.array([-out_dir[1], out_dir[0]])
    rel_xy = protrusion[:, :2] - np.mean(protrusion[:, :2], axis=0)[None, :]
    if float(np.ptp(rel_xy @ tang_dir)) > 0.060 or float(np.ptp(rel_xy @ out_dir)) > 0.060:
        return np.empty((0, 3), dtype=np.float64)
    return protrusion


def _generate_handle_hook(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: DexHandKinematics,
    *,
    handle_pts: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    spec = kin.spec
    h_pts = (
        handle_pts
        if (handle_pts is not None and len(handle_pts) >= 4)
        else _detect_handle_points(pts, bounds_min, bounds_max, com)
    )
    if len(h_pts) < 4:
        return []

    support_z = float(bounds_min[2])
    h_center = np.mean(h_pts, axis=0)
    # Radial outward direction from object center to handle
    out_xy = h_center[:2] - com[:2]
    out_norm = float(np.linalg.norm(out_xy))
    if out_norm < 1e-4:
        return []
    out_dir = np.array([out_xy[0] / out_norm, out_xy[1] / out_norm, 0.0], dtype=np.float64)

    # Estimate handle bar thickness perpendicular to radial & vertical axes
    tang = np.array([-out_dir[1], out_dir[0], 0.0], dtype=np.float64)
    tang_proj = (h_pts - h_center[None, :]) @ tang
    rad_proj = (h_pts - h_center[None, :]) @ out_dir
    thickness = float(np.clip(min(np.ptp(tang_proj), np.ptp(rad_proj)), 0.012, 0.045))

    q_pre, q_tgt = handle_hook_qpos(thickness, kin)
    cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")
    palm_fingers = np.asarray(spec.palm_fingers_axis, dtype=np.float64)
    palm_normal = np.asarray(spec.palm_normal_axis, dtype=np.float64)
    palm_thumb = np.asarray(spec.palm_thumb_axis, dtype=np.float64)
    palm_surface = np.asarray(spec.palm_surface_point, dtype=np.float64)
    H_local = np.column_stack([palm_fingers, palm_normal, palm_thumb])
    ee_frame = spec.ee_frame("left")
    palm_cap_n = spec.palm_capsule_count
    tmpl = spec.handle_hook
    candidates: list[dict[str, Any]] = []

    # Approach handle from outside (-out_dir) with slight pitch variations and both tangent sides
    for sign in (1.0, -1.0):
        for pitch_deg in (0.0, 20.0):
            pitch = math.radians(pitch_deg)
            palm_in = -math.cos(pitch) * out_dir + np.array([0.0, 0.0, -math.sin(pitch)], dtype=np.float64)
            palm_in = palm_in / max(float(np.linalg.norm(palm_in)), 1e-12)
            fingers_dir = sign * tang
            thumb_dir = np.cross(palm_in, fingers_dir)
            thumb_dir = thumb_dir / max(float(np.linalg.norm(thumb_dir)), 1e-12)
            if thumb_dir[2] < 0.0:
                continue  # keep thumb up

            W_target = np.column_stack([fingers_dir, palm_in, thumb_dir])
            wrist_rot = W_target @ H_local.T
            reach_hand = palm_surface + (0.5 * thickness + 0.010) * palm_normal
            wrist_pos = h_center - wrist_rot @ reach_hand

            ok, palm_clear, table_clear = check_hand_capsules_collision(
                pts,
                cap_p0,
                cap_p1,
                cap_r,
                wrist_pos,
                wrist_rot,
                support_z=support_z,
                palm_capsule_count=palm_cap_n,
            )
            if not ok:
                continue

            clear_s = float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
            table_s = float(np.clip(table_clear / 0.03, 0.0, 1.0))
            score = 0.50 + 0.25 * clear_s + 0.25 * table_s

            hook_fingers = [f for f in ("thumb", "index", "middle", "ring") if f in spec.fingers] or list(spec.fingers)
            candidates.append(
                _make_grasp_entry(
                    grasp_type="handle_hook",
                    position=h_center,
                    approach_dir=palm_in,
                    closing_axis=fingers_dir,
                    thumb_dir=thumb_dir,
                    wrist_pos=wrist_pos,
                    wrist_rot=wrist_rot,
                    width=thickness,
                    preshape_qpos=q_pre,
                    target_qpos=q_tgt,
                    thumb_first_joints=tmpl.thumb_first_joints,
                    thumb_lead_ratio=tmpl.thumb_lead_ratio,
                    contact_fingers=hook_fingers,
                    part_tag="handle",
                    score=score,
                    ee_frame=ee_frame,
                    hand_type=spec.name,
                )
            )
    return candidates


# ---------------------------------------------------------------------------
# Bucketed Pose NMS & Top-level Pipeline
# ---------------------------------------------------------------------------


def _fps_order_bucket(
    bucket: list[dict[str, Any]],
    *,
    pos_tol_m: float,
    angle_tol_deg: float,
    rot_weight: float = 0.04,
) -> list[dict[str, Any]]:
    """Score-seeded NMS followed by weighted (R, t) farthest-point diversity ordering."""
    if not bucket:
        return []
    cos_tol = math.cos(math.radians(angle_tol_deg))
    bucket_sorted = sorted(bucket, key=lambda g: -float(g["score"]))
    kept: list[dict[str, Any]] = []
    kept_pos: list[np.ndarray] = []
    kept_app: list[np.ndarray] = []
    for g in bucket_sorted:
        p = np.asarray(g["position"], dtype=np.float64)
        a = np.asarray(g["approach_dir"], dtype=np.float64)
        dup = False
        for kp, ka in zip(kept_pos, kept_app):
            if float(np.linalg.norm(p - kp)) < pos_tol_m and float(np.dot(a, ka)) > cos_tol:
                dup = True
                break
        if not dup:
            kept.append(g)
            kept_pos.append(p)
            kept_app.append(a)
    if len(kept) <= 2:
        return kept

    # Keep the #1 highest-scoring grasp first, then order remaining diverse poses via weighted (R, t) FPS
    pos_arr = np.asarray([g["position"] for g in kept], dtype=np.float64)
    app_arr = np.asarray([g["approach_dir"] for g in kept], dtype=np.float64)
    ordered_idx = [0]
    min_d = np.linalg.norm(pos_arr - pos_arr[0], axis=1) + rot_weight * np.arccos(
        np.clip(app_arr @ app_arr[0], -1.0, 1.0)
    )
    used = {0}
    while len(ordered_idx) < len(kept):
        # Blend diversity distance with score so low-score outliers don't jump ahead of strong diverse poses
        best_i = -1
        best_val = -1e9
        for i in range(len(kept)):
            if i in used:
                continue
            val = 0.65 * float(kept[i]["score"]) + 0.35 * min(float(min_d[i]) / 0.12, 1.0)
            if val > best_val:
                best_val = val
                best_i = i
        if best_i < 0:
            break
        ordered_idx.append(best_i)
        used.add(best_i)
        d_new = np.linalg.norm(pos_arr - pos_arr[best_i], axis=1) + rot_weight * np.arccos(
            np.clip(app_arr @ app_arr[best_i], -1.0, 1.0)
        )
        min_d = np.minimum(min_d, d_new)
    return [kept[i] for i in ordered_idx]


def bucketed_nms_dexhand(
    candidates: list[dict[str, Any]],
    *,
    max_grasps: int = 28,
    pos_tol_m: float = 0.018,
    angle_tol_deg: float = 25.0,
    id_prefix: str = "sw",
) -> list[dict[str, Any]]:
    """Per-`grasp_type` pose NMS + weighted (R, t) FPS diversity with balanced round-robin quota selection."""
    if not candidates:
        return []
    by_type: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_type.setdefault(str(c["grasp_type"]), []).append(c)

    kept_by_type: dict[str, list[dict[str, Any]]] = {}
    for gtype, bucket in by_type.items():
        kept_by_type[gtype] = _fps_order_bucket(bucket, pos_tol_m=pos_tol_m, angle_tol_deg=angle_tol_deg)

    # Round-robin across non-empty buckets ordered by each bucket's top score
    active_types = sorted(kept_by_type, key=lambda t: -float(kept_by_type[t][0]["score"]))
    selected: list[dict[str, Any]] = []
    cursors = {t: 0 for t in active_types}
    while len(selected) < max_grasps:
        progressed = False
        for t in active_types:
            if len(selected) >= max_grasps:
                break
            idx = cursors[t]
            if idx < len(kept_by_type[t]):
                selected.append(kept_by_type[t][idx])
                cursors[t] = idx + 1
                progressed = True
        if not progressed:
            break

    selected.sort(key=lambda g: -float(g["score"]))
    for i, g in enumerate(selected):
        g["id"] = f"{id_prefix}{i:03d}"
    return selected


class _FastKinProxy:
    """Delegate URDF FK to pre-compiled ``DexHandKinematics`` inside ``HandRig``."""

    def __init__(self, fast_kin: DexHandKinematics, slow_kin: Any) -> None:
        self._fast = fast_kin
        self._slow = slow_kin
        self.spec = slow_kin.spec
        self.robot_dir = slow_kin.robot_dir
        self.urdf_path = slow_kin.urdf_path
        self.urdf_root = slow_kin.urdf_root

    def rest_transforms(self) -> dict[str, np.ndarray]:
        return self._slow.rest_transforms()

    def link_elements(self) -> dict[str, ET.Element]:
        return self._slow.link_elements()

    def link_visual_hull(self, name: str) -> Any:
        return self._slow.link_visual_hull(name)

    def link_collision_geoms(self, name: str, **kw: Any) -> Any:
        return self._slow.link_collision_geoms(name, **kw)

    def fk(self, qpos: dict[str, float] | None = None, T_root_world: np.ndarray | None = None) -> dict[str, np.ndarray]:
        q_vec = np.zeros(self._fast.spec.dof, dtype=np.float64)
        if qpos:
            for idx, jn in enumerate(self._fast.joints["left"]):
                if jn in qpos:
                    q_vec[idx] = float(qpos[jn])
        tf = self._fast.fk(q_vec, side="left")
        if T_root_world is not None:
            Tw = np.asarray(T_root_world, dtype=np.float64)
            tf = {k: Tw @ v for k, v in tf.items()}
        return tf


_RIG_CACHE: dict[str, tuple[DexHandSpec, HandRig]] = {}


def _get_hand_rig(kin: DexHandKinematics) -> HandRig:
    spec = kin.spec
    cached = _RIG_CACHE.get(spec.name)
    if cached is not None and cached[0] == spec:
        return cached[1]
    rig = HandRig.from_spec(spec, side="left")
    rig.kin = _FastKinProxy(kin, rig.kin)
    _RIG_CACHE[spec.name] = (spec, rig)
    return rig


def _inverted_contact_alignment_score(
    candidates: list[dict[str, Any]],
    pts: np.ndarray,
    nrms: np.ndarray,
    surf_tree: cKDTree,
    kin: DexHandKinematics,
    support_z: float,
) -> list[dict[str, Any]]:
    """Clean-room Dexonomy-inspired inverted contact alignment scoring & bounded SE(3) snap."""
    if not candidates or len(pts) == 0:
        return candidates
    pad_cache: dict[tuple[float, ...], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    cap_cache: dict[tuple[float, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    palm_cap_n = kin.spec.palm_capsule_count

    for g in candidates:
        q_tgt = tuple(float(v) for v in g["target_qpos"])
        q_pre = tuple(float(v) for v in g["preshape_qpos"])
        if q_tgt not in pad_cache:
            pad_cache[q_tgt] = kin.elastomer_pads(np.asarray(q_tgt, dtype=np.float64), side="left")
        pads = pad_cache[q_tgt]
        fingers = [f for f in g.get("contact_fingers", ()) if f in pads]
        if not fingers:
            continue

        wrist_pos = np.asarray(g["wrist_position"], dtype=np.float64)
        wrist_rot = _quat_wxyz_to_rot(g["wrist_quaternion_wxyz"])
        p_h = np.asarray([wrist_rot @ pads[f][0] + wrist_pos for f in fingers], dtype=np.float64)
        n_h = np.asarray([wrist_rot @ pads[f][1] for f in fingers], dtype=np.float64)

        dists, nn_idx = surf_tree.query(p_h, k=1)
        p_o = pts[nn_idx]
        n_o_in = -nrms[nn_idx]

        # Bounded SE(3) translation snap toward matched surface anchors (preserving capsule clearance)
        delta_t = np.mean(p_o - p_h, axis=0)
        dnorm = float(np.linalg.norm(delta_t))
        if 1e-4 < dnorm:
            if dnorm > 0.004:
                delta_t = delta_t * (0.004 / dnorm)
            if q_pre not in cap_cache:
                cap_cache[q_pre] = kin.link_capsules(np.asarray(q_pre, dtype=np.float64), side="left")
            cp0, cp1, cr = cap_cache[q_pre]
            ok_snap, _, _ = check_hand_capsules_collision(
                pts,
                cp0,
                cp1,
                cr,
                wrist_pos + delta_t,
                wrist_rot,
                support_z=support_z,
                palm_capsule_count=palm_cap_n,
            )
            if ok_snap:
                wrist_pos = wrist_pos + delta_t
                pos_new = np.asarray(g["position"], dtype=np.float64) + delta_t
                g["wrist_position"] = [round(float(v), 5) for v in wrist_pos]
                g["position"] = [round(float(v), 5) for v in pos_new]
                p_h = p_h + delta_t[None, :]
                dists, nn_idx = surf_tree.query(p_h, k=1)
                n_o_in = -nrms[nn_idx]

        dots = np.einsum("ij,ij->i", n_h, n_o_in)
        align_terms = np.clip(0.5 + 0.5 * dots, 0.0, 1.0) * np.exp(-((dists / 0.015) ** 2))
        align_score = float(np.mean(align_terms))
        g["score"] = round(float(np.clip(0.75 * float(g["score"]) + 0.25 * align_score, 0.0, 1.0)), 4)

    return candidates


def _finger_joint_indices(finger: str, rig: HandRig) -> list[int]:
    """Return joint indices belonging to ``finger`` (fall back to ``rig.flexion_joints``)."""
    j_to_idx = {jn: idx for idx, jn in enumerate(rig.joints)}
    prefix = f"{rig.side}_{finger}_"
    idxs = [idx for idx, jn in enumerate(rig.joints) if jn.startswith(prefix) or f"_{finger}_" in jn]
    if idxs:
        return idxs
    return [j_to_idx[jn] for jn in rig.flexion_joints(finger) if jn in j_to_idx]


def _warm_start_pad_touch(
    q_init: np.ndarray,
    q_pre: np.ndarray,
    q_tgt: np.ndarray,
    wrist_pos: np.ndarray,
    wrist_rot: np.ndarray,
    fingers: list[str],
    kin: DexHandKinematics,
    rig: HandRig,
    obj_geom: TriangleMeshGeom,
    *,
    finger_cap_masks: dict[str, np.ndarray] | None = None,
    floor_limit: float | None = None,
) -> np.ndarray:
    """Fast bisection from ``q_pre`` -> ``q_tgt`` using single-FK pad+capsule queries."""
    q = q_pre.copy()
    spec = kin.spec
    if finger_cap_masks is None:
        finger_cap_masks = {
            fin: np.array([fin in c.link_suffix for c in spec.capsules], dtype=bool) for fin in spec.fingers
        }
    pad_local_by_fin = {
        fin: (
            f"l_{spec.contact_link_suffixes[fin]}",
            np.asarray(spec.thumb_pad_local if fin == "thumb" else spec.finger_pad_local, dtype=np.float64),
        )
        for fin in fingers
        if fin in spec.contact_link_suffixes
    }

    def _fin_pad_sd(q_cand: np.ndarray, fin: str) -> float:
        entry = pad_local_by_fin.get(fin)
        if entry is None:
            return 0.0
        lname, pad_loc = entry
        tf = kin.fk(q_cand, side="left")
        T = tf.get(lname)
        if T is None:
            return 0.0
        p_w = wrist_rot @ (T[:3, :3] @ pad_loc + T[:3, 3]) + wrist_pos
        return float(obj_geom.local_signed_distance(p_w[None, :])[0])

    for fin in fingers:
        j_idxs = _finger_joint_indices(fin, rig)
        if not j_idxs:
            continue

        def _q_at(alpha: float) -> np.ndarray:
            qc = q.copy()
            for idx in j_idxs:
                qc[idx] = float((1.0 - alpha) * q_pre[idx] + alpha * q_tgt[idx])
            return kin.clip_qpos(qc, side="left", enforce_mcp_aa=True)

        # Fast-path: check full target closure first
        sd_full = _fin_pad_sd(_q_at(1.0), fin)
        if 0.0 <= sd_full <= 0.002:
            best_a = 1.0
        else:
            lo, hi = 0.0, 1.0
            best_a = 1.0 if sd_full >= -0.0015 else 0.0
            if best_a == 0.0:
                sd_lo = _fin_pad_sd(_q_at(0.0), fin)
                if sd_lo >= -0.0015:
                    for _ in range(4):
                        mid = 0.5 * (lo + hi)
                        sd_m = _fin_pad_sd(_q_at(mid), fin)
                        if sd_m >= -0.0015:
                            best_a = mid
                            if sd_m <= 0.0008:
                                break
                            lo = mid
                        else:
                            hi = mid
                else:
                    best_a = 0.25

        # Back off alpha slightly if finger capsules penetrate object or floor
        fmask = finger_cap_masks.get(fin)
        if fmask is not None and bool(np.any(fmask)):
            for _ in range(3):
                qc = _q_at(best_a)
                cp0, cp1, cr = kin.link_capsules(qc, side="left")
                fa = cp0[fmask] @ wrist_rot.T + wrist_pos
                fb = cp1[fmask] @ wrist_rot.T + wrist_pos
                fr = cr[fmask]
                f_pts = np.concatenate([fa, 0.5 * (fa + fb), fb], axis=0)
                f_r = np.concatenate([fr, fr, fr], axis=0)
                f_pen = max(0.0, float(np.max(f_r - obj_geom.local_signed_distance(f_pts))))
                f_floor = (
                    0.0
                    if floor_limit is None
                    else max(0.0, floor_limit - float(min(np.min(fa[:, 2] - fr), np.min(fb[:, 2] - fr))))
                )
                if f_pen <= 0.002 and f_floor <= 0.001:
                    break
                if best_a <= 0.1:
                    break
                best_a *= 0.65

        q = _q_at(best_a)
    return q


def _refine_and_score_candidates(
    pool: list[dict[str, Any]],
    obj_geom: TriangleMeshGeom,
    com: np.ndarray,
    support_z: float,
    kin: DexHandKinematics,
    *,
    mass_kg: float | None = None,
    max_grasps: int = 28,
) -> list[dict[str, Any]]:
    """Clean-room Dexonomy Stage 2 refinement: contact cinch, press_targets 3-pose, anti-penetration, Q1/LP."""
    if not pool:
        return []
    rig = _get_hand_rig(kin)
    hulls = rig.hull_geoms()
    spec = kin.spec
    mass_val = float(mass_kg) if (mass_kg is not None and mass_kg > 0.0) else 0.15

    # Identify non-tip capsules & palm/thumb capsules for fast TriangleMeshGeom penetration gate
    tip_suffixes = set(spec.contact_link_suffixes.values()) | {f"{f}_DP" for f in spec.fingers}
    non_tip_mask = np.array([c.link_suffix not in tip_suffixes for c in spec.capsules], dtype=bool)
    non_tip_caps = [c for c in spec.capsules if c.link_suffix not in tip_suffixes]
    palm_thumb_mask = np.array(
        [c.is_palm_or_wrist or ("thumb_MC" in c.link_suffix) for c in spec.capsules],
        dtype=bool,
    )
    finger_cap_masks = {
        fin: np.array([fin in c.link_suffix for c in spec.capsules], dtype=bool) for fin in spec.fingers
    }
    non_tip_hull_links = [ln for ln in hulls if not ln.endswith("_DP")]

    refined: list[dict[str, Any]] = []
    refined_types: set[str] = set()
    fallbacks_by_type: dict[str, list[dict[str, Any]]] = {}

    for g in pool:
        if len(refined) >= max_grasps:
            break
        g_out = dict(g)
        gtype = str(g_out["grasp_type"])
        fingers = [f for f in g_out.get("contact_fingers", list(spec.fingers)) if f in spec.fingers]
        if not fingers:
            fingers = list(spec.fingers)

        wrist_pos = np.asarray(g_out["wrist_position"], dtype=np.float64)
        wrist_rot = _quat_wxyz_to_rot(g_out["wrist_quaternion_wxyz"])
        T_wrist = np.eye(4, dtype=np.float64)
        T_wrist[:3, :3] = wrist_rot
        T_wrist[:3, 3] = wrist_pos

        q_pre_arr = kin.clip_qpos(
            np.asarray(g_out["preshape_qpos"], dtype=np.float64), side="left", enforce_mcp_aa=True
        )
        q_tgt_arr = kin.clip_qpos(np.asarray(g_out["target_qpos"], dtype=np.float64), side="left", enforce_mcp_aa=True)

        # 1. Fast TriangleMeshGeom bisection contact cinch -> qpos_grasp
        floor_limit = support_z - 0.005
        q_grasp_arr = _warm_start_pad_touch(
            q_tgt_arr,
            q_pre_arr,
            q_tgt_arr,
            wrist_pos,
            wrist_rot,
            fingers,
            kin,
            rig,
            obj_geom,
            finger_cap_masks=finger_cap_masks,
            floor_limit=floor_limit,
        )
        q_grasp_dict = {jn: float(q_grasp_arr[i]) for i, jn in enumerate(rig.joints)}

        # 2. press_targets -> qpos_squeeze (respecting negative-closing thumb joints & template closure;
        #    lock finger MCP abduction/AA joints during squeeze while keeping thumb CMC opposition active)
        sq_dict = press_targets(rig, q_grasp_dict, grip_fingers=fingers, depth_rad=0.35, max_travel_m=0.014)
        q_sq_arr = np.array([sq_dict[jn] for jn in rig.joints], dtype=np.float64)
        active_j_idxs = {idx for fin in fingers for idx in _finger_joint_indices(fin, rig)}
        aa_j_idxs = set(getattr(kin.spec, "mcp_aa_indices", ()))
        for idx in active_j_idxs:
            if idx in aa_j_idxs:
                q_sq_arr[idx] = float(q_grasp_arr[idx])
                continue
            delta = float(q_tgt_arr[idx] - q_pre_arr[idx])
            rem = float(q_tgt_arr[idx] - q_grasp_arr[idx])
            if delta < -0.05:
                q_sq_arr[idx] = float(q_grasp_arr[idx] + (0.65 * rem if rem < -1e-4 else 0.18 * delta))
            elif rem > 1e-4 and (q_sq_arr[idx] - q_grasp_arr[idx]) < 0.55 * rem:
                q_sq_arr[idx] = float(q_grasp_arr[idx] + 0.55 * rem)
        q_sq_arr = kin.clip_qpos(q_sq_arr, side="left", enforce_mcp_aa=True)

        # 3. Anti-penetration check against TriangleMeshGeom + visual hulls + tabletop
        # Capsule clearance = sdf - radius; penetration = radius - sdf = -(sdf - radius).
        cap_p0, cap_p1, cap_r = kin.link_capsules(q_grasp_arr, side="left")
        a_w = cap_p0 @ wrist_rot.T + wrist_pos
        b_w = cap_p1 @ wrist_rot.T + wrist_pos
        min_z = float(min(np.min(a_w[:, 2] - cap_r), np.min(b_w[:, 2] - cap_r)))
        floor_pen_m = max(0.0, floor_limit - min_z)

        cap_pen_m = 0.0
        palm_thumb_clear = 1.0
        if non_tip_caps:
            a_nt = a_w[non_tip_mask]
            b_nt = b_w[non_tip_mask]
            r_nt = cap_r[non_tip_mask]
            spine = np.concatenate([a_nt, 0.5 * (a_nt + b_nt), b_nt], axis=0)
            r_rep = np.concatenate([r_nt, r_nt, r_nt], axis=0)
            sd_cap = obj_geom.local_signed_distance(spine)
            cap_pen_m = max(0.0, float(np.max(r_rep - sd_cap)) if len(sd_cap) else 0.0)
        if np.any(palm_thumb_mask):
            a_pt = a_w[palm_thumb_mask]
            b_pt = b_w[palm_thumb_mask]
            r_pt = cap_r[palm_thumb_mask]
            pt_spine = np.concatenate([a_pt, 0.5 * (a_pt + b_pt), b_pt], axis=0)
            pt_r = np.concatenate([r_pt, r_pt, r_pt], axis=0)
            palm_thumb_clear = float(np.min(obj_geom.local_signed_distance(pt_spine) - pt_r))

        hull_pen_m = 0.0
        if non_tip_hull_links and palm_thumb_clear < 0.004:
            hc = check_palm_thumb_hull_clearance(
                rig, q_grasp_dict, obj_geom, T_wrist=T_wrist, min_clearance_m=-PEN_OK_M, links=non_tip_hull_links
            )
            hull_pen_m = max(0.0, -float(hc["min_clearance_m"]))

        max_pen_m = max(cap_pen_m, hull_pen_m, floor_pen_m)
        pen_mm = round(max_pen_m * 1000.0, 3)

        # 4. Extract local contacts at qpos_grasp and evaluate Q1, press_fraction, opposition, hold LP
        pads_g = kin.elastomer_pads(q_grasp_arr, side="left")
        contacts: list[dict[str, Any]] = []
        fallback_contacts: list[dict[str, Any]] = []
        for fin in fingers:
            if fin not in pads_g:
                continue
            p_pad_w = wrist_rot @ pads_g[fin][0] + wrist_pos
            sd_p, cp_p, n_out = obj_geom.local_closest_points(p_pad_w[None, :])
            n_in = -n_out[0]
            n_in_norm = float(np.linalg.norm(n_in))
            if n_in_norm > 1e-12:
                n_in = n_in / n_in_norm
            c_entry = {
                "link": fin,
                "geom": f"{fin}_pad",
                "point": cp_p[0],
                "pos": cp_p[0],
                "normal": n_in,
                "distance": float(sd_p[0]),
                "force": 1.0,
                "mu": HAND_PAIR_FRICTION[0],
                "mu_torsion": HAND_PAIR_FRICTION[1],
            }
            fallback_contacts.append(c_entry)
            if float(sd_p[0]) <= 0.008:
                contacts.append(c_entry)

        if gtype in ("power_cylindrical", "power_spherical"):
            p_palm_w = wrist_rot @ np.asarray(spec.palm_surface_point, dtype=np.float64) + wrist_pos
            sd_plm, cp_plm, n_plm = obj_geom.local_closest_points(p_palm_w[None, :])
            if float(sd_plm[0]) <= 0.012:
                contacts.append(
                    {
                        "link": "palm",
                        "geom": "palm",
                        "point": cp_plm[0],
                        "pos": cp_plm[0],
                        "normal": -n_plm[0],
                        "distance": float(sd_plm[0]),
                        "force": 1.0,
                        "mu": HAND_PAIR_FRICTION[0],
                        "mu_torsion": HAND_PAIR_FRICTION[1],
                    }
                )

        if len(contacts) < 2 and len(fallback_contacts) >= 2:
            contacts = fallback_contacts

        q1 = q1_metric(contacts, com) if len(contacts) >= 2 else 0.0
        pf = press_fraction(contacts) if contacts else 1.0
        hold = grip_hold_quality(contacts, com, mass=mass_val) if contacts else {"need_n": None, "opposition_deg": 0.0}
        opp = grasp_opposition_test(contacts, com, seated=False) if len(contacts) >= 2 else {"opposition_deg": 0.0}
        opp_deg = float(opp.get("opposition_deg", hold.get("opposition_deg", 0.0)))

        # Update dual-compatible 3-pose & contact/metric fields
        q_pre_list = [round(float(v), 4) for v in q_pre_arr]
        q_grasp_list = [round(float(v), 4) for v in q_grasp_arr]
        q_sq_list = [round(float(v), 4) for v in q_sq_arr]

        g_out["hand_type"] = spec.name
        g_out["preshape_qpos"] = q_pre_list
        g_out["qpos_pre"] = list(q_pre_list)
        g_out["qpos_grasp"] = q_grasp_list
        g_out["target_qpos"] = q_sq_list
        g_out["qpos_squeeze"] = list(q_sq_list)
        g_out["grip_fingers"] = list(fingers)
        g_out["contact_fingers"] = list(fingers)
        g_out["contact_points_local"] = [[round(float(v), 5) for v in c["point"]] for c in contacts]
        g_out["contact_normals_local"] = [[round(float(v), 5) for v in c["normal"]] for c in contacts]
        g_out["metrics"] = {
            "q1": round(float(q1), 4),
            "press_fraction": round(float(pf), 4),
            "opposition_deg": round(float(opp_deg), 1),
            "need_n": hold.get("need_n"),
            "penetration_mm": pen_mm,
        }

        # Blend force-closure & anti-penetration quality into final score
        q1_bonus = min(1.0, float(q1) / 0.25)
        opp_bonus = float(np.clip(opp_deg / 180.0, 0.0, 1.0))
        pen_penalty = min(0.25, 0.03 * pen_mm)
        g_out["score"] = round(
            float(np.clip(0.55 * float(g_out["score"]) + 0.25 * q1_bonus + 0.20 * opp_bonus - pen_penalty, 0.0, 1.0)),
            4,
        )

        one_sided_bad = gtype != "handle_hook" and len(contacts) >= 2 and (pf > 0.94 or opp_deg < 75.0)
        pen_bad = pen_mm > (PEN_OK_M * 1000.0 + 1.5)
        if not one_sided_bad and not pen_bad:
            refined.append(g_out)
            refined_types.add(gtype)
        else:
            fallbacks_by_type.setdefault(gtype, []).append(g_out)

    # Preserve primitive coverage: if a grasp_type in pool got 0 strict survivors, keep its cleanest candidate(s)
    for gtype, fb_list in fallbacks_by_type.items():
        if gtype not in refined_types and fb_list:
            fb_list.sort(key=lambda g: (float(g["metrics"]["penetration_mm"]), -float(g["score"])))
            refined.extend(fb_list[: max(1, min(3, len(fb_list)))])

    if not refined and fallbacks_by_type:
        all_fb = [g for lst in fallbacks_by_type.values() for g in lst]
        all_fb.sort(key=lambda g: (float(g["metrics"]["penetration_mm"]), -float(g["score"])))
        refined = all_fb[: min(len(all_fb), max_grasps)]

    return refined


HEAVY_OBJECT_MASS_KG = 0.30


def _extract_mass_kg(metadata: dict[str, Any] | None) -> float | None:
    if not isinstance(metadata, dict):
        return None
    for key in ("mass_kg", "mass"):
        val = metadata.get(key)
        if isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0:
            return float(val)
    return None


def generate_dexhand_grasps(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    hand: str | DexHandSpec = "sharpa_wave",
    max_grasps: int = 28,
    n_surface_samples: int = 400,
    seed: int = 0,
    kin: DexHandKinematics | None = None,
    handle_points: np.ndarray | None = None,
    mass_kg: float | None = None,
) -> list[dict[str, Any]]:
    """Generate collision-free, contract-compliant dexterous-hand grasps for a mesh."""
    kin = kin or get_dexhand_kinematics(hand)
    tris, tri_normals, areas, tri_centers = aff.triangle_geometry(vertices, faces)
    if len(tris) == 0:
        return []

    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)
    com = (tri_centers * areas[:, None]).sum(axis=0) / areas.sum()

    signed_vol_proxy = float(np.sum(areas * np.einsum("ij,ij->i", tri_centers - com, tri_normals)))
    if signed_vol_proxy < -1e-12:
        tri_normals = -tri_normals

    rng = np.random.default_rng(seed)
    pts, nrms, _ = aff.sample_surface_points(tris, tri_normals, areas, n_surface_samples, rng)

    power_raw: list[dict[str, Any]] = []
    power_raw.extend(_generate_power_cylindrical(pts, bounds_min, bounds_max, com, kin))
    power_raw.extend(_generate_power_spherical(pts, bounds_min, bounds_max, com, kin))
    power_raw.extend(_generate_handle_hook(pts, bounds_min, bounds_max, com, kin, handle_pts=handle_points))
    pinch_raw = _generate_tripod_pinch(pts, nrms, bounds_min, bounds_max, com, kin, rng)
    pinch_raw.extend(_generate_elongated_tripod_pinch(pts, bounds_min, bounds_max, com, kin, mass_kg=mass_kg))

    # Mass-aware taxonomy routing (plan §8.4): DIP torque limit is small, so heavy objects (> 0.3 kg)
    # with palm-supported cylindrical/handle grasps prioritize power/handle grasps and restrict tripod_pinch
    # to rim/lid/cap features. Flat heavy bars without cylindrical/handle options retain tripod_pinch.
    has_palm_wrap = any(g["grasp_type"] in ("power_cylindrical", "handle_hook") for g in power_raw)
    heavy_palm_mode = bool(mass_kg is not None and mass_kg > HEAVY_OBJECT_MASS_KG and has_palm_wrap)
    if heavy_palm_mode:
        pinch_raw = [dict(g) for g in pinch_raw if g.get("part_tag") in ("rim", "lid", "cap")]

    raw = power_raw + pinch_raw
    if not raw:
        return []

    obj_geom = TriangleMeshGeom(vertices=vertices, faces=faces)
    surf_tree = cKDTree(pts) if len(pts) > 0 else None
    if surf_tree is not None:
        raw = _inverted_contact_alignment_score(raw, pts, nrms, surf_tree, kin, float(bounds_min[2]))

    pre_pool = bucketed_nms_dexhand(
        raw,
        max_grasps=max(max_grasps, 20),
        pos_tol_m=0.015,
        angle_tol_deg=22.0,
        id_prefix=kin.spec.id_prefix,
    )
    refined = _refine_and_score_candidates(
        pre_pool,
        obj_geom,
        com,
        float(bounds_min[2]),
        kin,
        mass_kg=mass_kg,
        max_grasps=max(max_grasps, 20),
    )
    if heavy_palm_mode:
        for g in refined:
            if g.get("grasp_type") == "tripod_pinch":
                g["score"] = round(float(g["score"]) * 0.7, 4)
    return bucketed_nms_dexhand(refined, max_grasps=max_grasps, id_prefix=kin.spec.id_prefix)


def generate_sharpa_wave_grasps(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_grasps: int = 28,
    n_surface_samples: int = 400,
    seed: int = 0,
    kin: DexHandKinematics | None = None,
    handle_points: np.ndarray | None = None,
    mass_kg: float | None = None,
) -> list[dict[str, Any]]:
    """Generate collision-free, contract-compliant Sharpa Wave grasps for a mesh."""
    return generate_dexhand_grasps(
        vertices,
        faces,
        hand="sharpa_wave",
        max_grasps=max_grasps,
        n_surface_samples=n_surface_samples,
        seed=seed,
        kin=kin,
        handle_points=handle_points,
        mass_kg=mass_kg,
    )


def annotate_mesh_dexhand(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    asset_id: str,
    hand: str | DexHandSpec = "sharpa_wave",
    metadata: dict[str, Any] | None = None,
    max_grasps: int = 28,
    n_surface_samples: int = 400,
    seed: int = 0,
    existing_payload: dict[str, Any] | None = None,
    kin: DexHandKinematics | None = None,
) -> dict[str, Any]:
    """Build or merge a schema_version=1 affordance payload containing ``grasps[hand]``."""
    kin = kin or get_dexhand_kinematics(hand)
    hand_key = kin.spec.name
    mesh_hash = aff.compute_mesh_hash(vertices, faces)
    dex_grasps = generate_dexhand_grasps(
        vertices,
        faces,
        hand=kin.spec,
        max_grasps=max_grasps,
        n_surface_samples=n_surface_samples,
        seed=seed,
        kin=kin,
        mass_kg=_extract_mass_kg(metadata),
    )
    if existing_payload is not None:
        payload = json.loads(json.dumps(existing_payload))
        payload["mesh_hash"] = mesh_hash
        payload.setdefault("grasps", {})[hand_key] = dex_grasps
        return payload

    tris, _, areas, centers = aff.triangle_geometry(vertices, faces)
    if len(vertices) > 0:
        b_min = vertices.min(axis=0)
        b_max = vertices.max(axis=0)
        ext = b_max - b_min
    else:
        b_min = np.zeros(3)
        b_max = np.zeros(3)
        ext = np.zeros(3)
    return {
        "schema_version": aff.SCHEMA_VERSION,
        "asset_id": asset_id,
        "mesh_hash": mesh_hash,
        "scale_ref": 1.0,
        "mesh_stats": {
            "vertices": int(len(vertices)),
            "faces": int(len(faces)),
            "valid_triangles": int(len(tris)),
        },
        "bounds": {
            "min": [round(float(x), 5) for x in b_min],
            "max": [round(float(x), 5) for x in b_max],
            "extents": [round(float(x), 5) for x in ext],
        },
        "symmetry": aff.detect_symmetry(vertices),
        "functional_frames": aff.extract_functional_frames(vertices, areas, centers, metadata=metadata),
        "grasps": {hand_key: dex_grasps},
    }


def annotate_mesh_sharpa_wave(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    asset_id: str,
    metadata: dict[str, Any] | None = None,
    max_grasps: int = 28,
    n_surface_samples: int = 400,
    seed: int = 0,
    existing_payload: dict[str, Any] | None = None,
    kin: DexHandKinematics | None = None,
) -> dict[str, Any]:
    """Build or merge a schema_version=1 affordance payload containing ``grasps['sharpa_wave']``."""
    return annotate_mesh_dexhand(
        vertices,
        faces,
        asset_id=asset_id,
        hand="sharpa_wave",
        metadata=metadata,
        max_grasps=max_grasps,
        n_surface_samples=n_surface_samples,
        seed=seed,
        existing_payload=existing_payload,
        kin=kin,
    )


def annotate_asset_dexhand(
    path: Path | str,
    *,
    hand: str | DexHandSpec = "sharpa_wave",
    output: Path | str | None = None,
    asset_id: str | None = None,
    merge: bool = False,
    max_grasps: int = 28,
    n_surface_samples: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Load an object asset (.obj/.stl/.usd*) and annotate ``grasps[hand]``."""
    p = Path(path)
    mesh_path = aff.resolve_mesh_path(p)
    asset_dir = p if p.is_dir() else p.parent
    metadata = None
    meta_file = asset_dir / "metadata.json"
    if meta_file.is_file():
        try:
            metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = None
    aid = asset_id or str(asset_dir.name if p.is_dir() else mesh_path.stem)
    verts, faces = aff.load_mesh(mesh_path)
    existing: dict[str, Any] | None = None
    if merge and output is not None and Path(output).is_file():
        existing = json.loads(Path(output).read_text(encoding="utf-8"))
    result = annotate_mesh_dexhand(
        verts,
        faces,
        asset_id=aid,
        hand=hand,
        metadata=metadata,
        max_grasps=max_grasps,
        n_surface_samples=n_surface_samples,
        seed=seed,
        existing_payload=existing,
    )
    if output is not None:
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def annotate_asset_sharpa_wave(
    path: Path | str,
    *,
    output: Path | str | None = None,
    asset_id: str | None = None,
    merge: bool = False,
    max_grasps: int = 28,
    n_surface_samples: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Load an object asset (.obj/.stl/.usd*) and annotate ``grasps['sharpa_wave']``."""
    return annotate_asset_dexhand(
        path,
        hand="sharpa_wave",
        output=output,
        asset_id=asset_id,
        merge=merge,
        max_grasps=max_grasps,
        n_surface_samples=n_surface_samples,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Batch annotation & CLI
# ---------------------------------------------------------------------------


def _run_batch_dexhand(args: argparse.Namespace) -> int:
    hand_name = str(getattr(args, "hand", "sharpa_wave"))
    spec = get_dexhand_spec(hand_name)
    pool_data = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    objects = pool_data["objects"] if isinstance(pool_data, dict) else pool_data
    if args.commercial_only:
        objects = [o for o in objects if not str(o["cat"]).startswith(("geniesim_", "partnet_"))]
    if args.offset > 0:
        objects = objects[args.offset :]
    if args.limit > 0:
        objects = objects[: args.limit]

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    kin = get_dexhand_kinematics(spec)
    count_key = "grasps_sharpa" if spec.name == "sharpa_wave" else f"grasps_{spec.name}"

    manifest: list[dict[str, Any]] = []
    ok_count = 0
    zero_count = 0
    err_count = 0
    skip_count = 0

    for obj in objects:
        cat = str(obj["cat"])
        idx = int(obj["idx"])
        asset_id = f"Rigid/{cat}/{idx:05d}"
        out_path = out_root / cat / f"{idx:05d}" / "affordance.json"
        asset_dir = aff._resolve_pool_asset_dir(Path(args.assets_root), cat, idx)
        if asset_dir is None:
            manifest.append({"asset_id": asset_id, "status": "missing_asset", "affordance_path": str(out_path)})
            err_count += 1
            continue
        if args.skip_existing and out_path.is_file():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
            dex_existing = (existing.get("grasps") or {}).get(spec.name) if isinstance(existing, dict) else None
            if dex_existing is not None:
                manifest.append(
                    {
                        "asset_id": asset_id,
                        "asset_dir": str(asset_dir),
                        "affordance_path": str(out_path),
                        "status": "skipped",
                        count_key: len(dex_existing),
                    }
                )
                skip_count += 1
                continue
        try:
            mesh_path = aff.resolve_mesh_path(asset_dir)
            meta_file = asset_dir / "metadata.json"
            metadata = None
            if meta_file.is_file():
                try:
                    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    metadata = None
            verts, faces = aff.load_mesh(mesh_path)
            existing_payload = (
                json.loads(out_path.read_text(encoding="utf-8")) if (args.merge and out_path.is_file()) else None
            )
            res = annotate_mesh_dexhand(
                verts,
                faces,
                asset_id=asset_id,
                hand=spec,
                metadata=metadata,
                max_grasps=args.max_grasps,
                n_surface_samples=args.samples,
                seed=args.seed,
                existing_payload=existing_payload,
                kin=kin,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            dex_g = res["grasps"].get(spec.name, [])
            n_g = len(dex_g)
            if n_g > 0:
                ok_count += 1
            else:
                zero_count += 1
            breakdown: dict[str, int] = {}
            for g in dex_g:
                gt = str(g.get("grasp_type", ""))
                breakdown[gt] = breakdown.get(gt, 0) + 1
            manifest.append(
                {
                    "asset_id": asset_id,
                    "asset_dir": str(asset_dir),
                    "affordance_path": str(out_path),
                    "status": "ok" if n_g > 0 else "zero_grasps",
                    count_key: n_g,
                    "breakdown": breakdown,
                    "extents": res["bounds"]["extents"],
                }
            )
        except Exception as exc:
            err_count += 1
            manifest.append(
                {
                    "asset_id": asset_id,
                    "asset_dir": str(asset_dir),
                    "affordance_path": str(out_path),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    manifest_path = Path(args.manifest_path) if args.manifest_path else (out_root / "manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[affordance-dexhand batch] hand={spec.name} total={len(objects)} ok={ok_count} zero={zero_count} "
        f"skipped={skip_count} err={err_count} manifest={manifest_path}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenFlywheel multi-dexhand affordance annotator (Stage 1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ann = sub.add_parser("annotate", help="Annotate a mesh or asset directory for a dexterous hand")
    p_ann.add_argument("path", type=Path, help="Mesh file (.obj/.stl/.usd[a|z]) or asset directory")
    p_ann.add_argument(
        "--hand",
        default="sharpa_wave",
        help=f"Registered dexhand spec (default: sharpa_wave; available: {', '.join(list_dexhand_specs())})",
    )
    p_ann.add_argument("--output", "-o", type=Path, default=None, help="Output affordance.json path")
    p_ann.add_argument("--asset-id", default=None, help="Override asset_id")
    p_ann.add_argument("--merge", action="store_true", help="Merge into existing output affordance.json if present")
    p_ann.add_argument("--max-grasps", type=int, default=28, help="Max grasps after bucketed NMS")
    p_ann.add_argument("--samples", type=int, default=400, help="Surface points to sample")
    p_ann.add_argument("--seed", type=int, default=0, help="Random seed")

    p_batch = sub.add_parser("batch", help="Batch annotate a pool JSON for a dexterous hand")
    p_batch.add_argument("--pool", type=Path, required=True, help="Pool JSON (e.g. pick_anything_pool.json)")
    p_batch.add_argument("--assets-root", type=Path, required=True, help="Assets root directory")
    p_batch.add_argument("--output-dir", type=Path, required=True, help="Output directory for affordance.json files")
    p_batch.add_argument(
        "--hand",
        default="sharpa_wave",
        help=f"Registered dexhand spec (default: sharpa_wave; available: {', '.join(list_dexhand_specs())})",
    )
    p_batch.add_argument("--manifest-path", type=Path, default=None, help="Output manifest.json path")
    p_batch.add_argument("--commercial-only", action="store_true", help="Exclude geniesim_* and partnet_*")
    p_batch.add_argument("--offset", type=int, default=0, help="Start offset into pool")
    p_batch.add_argument("--limit", type=int, default=0, help="Max objects to annotate (0 = all)")
    p_batch.add_argument("--max-grasps", type=int, default=24, help="Max grasps per object")
    p_batch.add_argument("--samples", type=int, default=400, help="Surface points to sample")
    p_batch.add_argument("--seed", type=int, default=0, help="Random seed")
    p_batch.add_argument("--merge", action="store_true", help="Merge into existing affordance.json")
    p_batch.add_argument("--skip-existing", action="store_true", help="Skip if hand grasps already present")

    p_vp = sub.add_parser("verify-pinch", help="Verify tripod_pinch pad clearance & limits for a dexterous hand")
    p_vp.add_argument(
        "--hand",
        default="sharpa_wave",
        help=f"Registered dexhand spec (default: sharpa_wave; available: {', '.join(list_dexhand_specs())})",
    )

    p_ins = sub.add_parser("inspect", help="Inspect and optionally validate an affordance.json")
    p_ins.add_argument("path", type=Path, help="Path to affordance.json")
    p_ins.add_argument("--hand", default="sharpa_wave", help="Gripper key to summarize (default: sharpa_wave)")
    p_ins.add_argument("--validate", action="store_true", help="Validate schema invariants (exit 1 on error)")

    args = parser.parse_args(argv)
    if args.cmd == "batch":
        return _run_batch_dexhand(args)
    if args.cmd == "verify-pinch":
        kin = get_dexhand_kinematics(args.hand)
        geom = kin.tripod_pinch_geometry()
        print(
            f"[{kin.spec.name}] tripod_pinch open_pad_clearance={geom.open_pad_clearance_m * 1000:.1f} mm "
            f"(target >= 75.0 mm), closed_gap={geom.closed_pad_gap_m * 1000:.1f} mm, "
            f"mp_corridor_clear={geom.mp_corridor_clearance_m * 1000:.1f} mm"
        )
        return 0 if geom.open_pad_clearance_m >= 0.075 else 1

    if args.cmd == "annotate":
        spec = get_dexhand_spec(args.hand)
        res = annotate_asset_dexhand(
            args.path,
            hand=spec,
            output=args.output,
            asset_id=args.asset_id,
            merge=args.merge,
            max_grasps=args.max_grasps,
            n_surface_samples=args.samples,
            seed=args.seed,
        )
        dex_g = res["grasps"][spec.name]
        counts: dict[str, int] = {}
        for g in dex_g:
            counts[g["grasp_type"]] = counts.get(g["grasp_type"], 0) + 1
        print(f"asset={res['asset_id']} {spec.name}={len(dex_g)} breakdown={counts}")
        if args.output is not None:
            print(f"wrote {args.output}")
        return 0

    if args.cmd == "inspect":
        data = json.loads(args.path.read_text(encoding="utf-8"))
        hand_key = str(args.hand)
        dex_g = data.get("grasps", {}).get(hand_key, [])
        counts: dict[str, int] = {}
        for g in dex_g:
            if isinstance(g, dict) and "grasp_type" in g:
                counts[g["grasp_type"]] = counts.get(g["grasp_type"], 0) + 1
        print(f"asset={data.get('asset_id')} {hand_key}={len(dex_g)} breakdown={counts}")
        if args.validate:
            errs, warns = aff.validate_affordance(data)
            for w in warns:
                print(f"WARN: {w}")
            for e in errs:
                print(f"ERROR: {e}")
            return 1 if errs else 0
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
