"""Pure-CPU DexAgent toolset, validators, geometry checks, and grasp priors.

Adapted under the MIT License from dexagent1/DexAgent
(https://github.com/dexagent1/DexAgent), Copyright (c) 2026 dexagent1.
All functions operate on CPU without Isaac Sim, MuJoCo, trimesh, or Open3D.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from scripts.dexhands.cpu_geometry import (
    ConvexHullGeom,
    CpuHandKinematics,
    LinkGeomEntry,
    PrimitiveGeom,
    pair_closest_distance,
)
from scripts.dexhands.hand_registry import DexHandSpec, get_dexhand_spec

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
WRIST: tuple[str, ...] = ("x", "y", "z", "rx", "ry", "rz")

# Soft-finger contact friction parameters from DexAgent common/hand.py
HAND_PAIR_FRICTION: tuple[float, float, float] = (1.2, 0.02, 0.001)
PRESS_DEPTH_RAD: float = 0.3
ONE_SIDED_PRESS_M: float = 0.004
IDLE_SPREAD_RAD: tuple[float, ...] = (0.0, 0.15, -0.15, 0.3, -0.3)
TIP_STANDOFF_M: float = 0.004
PEN_OK_M: float = 0.003
HOLD_NEED_OK_N: float = 4.0
OPPOSITION_MIN_DEG: float = 100.0

# Sharpa hand links where primitive collision boxes/capsules under-bound visual hulls
SHARPA_HULL_LINKS: tuple[str, ...] = ("hand_C_MC", "thumb_MC", "thumb_DP")
SHARPA_FLANGE_TO_PALM_Z_M: float = 0.0295
SHARPA_HULL_DISCREPANCY_MM: dict[str, float] = {
    "palm": 17.5,
    "thumb_MC": 13.5,
    "thumb_DP": 5.7,
    "finger_capsules_max": 2.4,
}

_FLEX_SUFFIXES = ("_FE", "_PIP", "_DIP", "_IP", "pinky_CMC", "_flex", "_pip", "_dip", "_ip", "_mcp")
_THUMB_OPPOSE = ("thumb_CMC_AA", "thumb_MCP_AA", "thumb_swing")
_SHADOW_ABDUCT = re.compile(r"^(FF|MF|RF|LF)J4$")
_SHADOW_JOINT = re.compile(r"^(FF|MF|RF|LF|TH)J[1-5]$")
_SHADOW_FINGER = {"FF": "index", "MF": "middle", "RF": "ring", "LF": "pinky", "TH": "thumb"}
_INSPIRE_JOINT = re.compile(r"^(?:left_|right_)?(thumb|index|middle|ring|little)_(swing|[1-4])(?:_joint)?$")


def _strip_side_prefix(name: str) -> str:
    for pfx in ("left_", "right_", "l_", "r_"):
        if name.startswith(pfx):
            return name[len(pfx) :]
    return name


def joint_role(
    short: str,
    *,
    spec: DexHandSpec | None = None,
    side: str | None = None,
) -> str:
    """Return 'flex' | 'abduct' | 'thumb_oppose' | 'pinky_arch' | 'other' for a finger joint."""
    raw = str(short)
    s = _strip_side_prefix(raw)
    if raw == "right_thumb_1_joint" or (
        spec is not None and spec.name == "inspire_rh56dftp" and side == "right" and s == "thumb_1_joint"
    ):
        return "thumb_oppose"
    if any(tok in s for tok in _THUMB_OPPOSE) or s in ("THJ5", "thumb_cmc_abd"):
        return "thumb_oppose"
    if s.endswith(("_AA", "_abd")) or _SHADOW_ABDUCT.match(s) or s == "THJ3":
        return "abduct"
    if s == "LFJ5":
        return "pinky_arch"
    if any(tok in s for tok in _FLEX_SUFFIXES) or _SHADOW_JOINT.match(s) or _INSPIRE_JOINT.match(s):
        return "flex"
    return "other"


def finger_of_joint(short: str) -> str | None:
    """Identify which canonical finger ('thumb'..'pinky') a joint name belongs to, or None."""
    s = _strip_side_prefix(str(short))
    for f in FINGERS:
        if f in s:
            return f
    if "little" in s:
        return "pinky"
    m = re.match(r"^(FF|MF|RF|LF|TH)J", s)
    if m:
        return _SHADOW_FINGER[m.group(1)]
    # Fallback for generic finger1..finger5 style names (Wuji URDF convention)
    m2 = re.match(r"^finger([1-5])_", s)
    if m2:
        return FINGERS[int(m2.group(1)) - 1]
    return None


def euler_to_mat(e: Sequence[float]) -> np.ndarray:
    """Rotation matrix for intrinsic XYZ Euler angles (rx, ry, rz)."""
    return Rotation.from_euler("XYZ", np.asarray(e, dtype=np.float64)).as_matrix()


def mat_to_euler(R: np.ndarray) -> np.ndarray:
    """Intrinsic XYZ Euler angles from a 3x3 rotation matrix."""
    return Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_euler("XYZ")


def nearest_euler_branch(e: Sequence[float], prev: Sequence[float]) -> np.ndarray:
    """Return an intrinsic-XYZ Euler triple equivalent to ``e`` nearest to ``prev`` joint-by-joint."""
    e_arr = np.asarray(e, dtype=np.float64)
    prev_arr = np.asarray(prev, dtype=np.float64)
    alt = np.array(
        [
            e_arr[0] - np.sign(e_arr[0] or 1.0) * np.pi,
            np.pi - e_arr[1] if e_arr[1] >= 0 else -np.pi - e_arr[1],
            e_arr[2] - np.sign(e_arr[2] or 1.0) * np.pi,
        ],
        dtype=np.float64,
    )
    best = e_arr
    bd: float | None = None
    for cand in (e_arr, alt):
        for k0 in (-1, 0, 1):
            for k2 in (-1, 0, 1):
                c = cand + np.array([2.0 * np.pi * k0, 0.0, 2.0 * np.pi * k2], dtype=np.float64)
                d = float(np.abs(c - prev_arr).max())
                if bd is None or d < bd:
                    bd = d
                    best = c
    return best


def _body_finger(link_name: str, spec: DexHandSpec, side: str) -> str | None:
    finger = spec.finger_for_link(link_name, side=side)
    if finger is not None:
        return finger
    s = _strip_side_prefix(link_name).lower()
    for f in FINGERS:
        if f in s:
            return f
    if "little" in s:
        return "pinky"
    return None


@dataclass
class HandRig:
    """Pure-CPU dexterous hand rig built from ``DexHandSpec``, URDF FK, and contract limits."""

    spec: DexHandSpec
    side: str = "left"
    kin: CpuHandKinematics = field(init=False)
    joints: tuple[str, ...] = field(init=False)
    lower: np.ndarray = field(init=False)
    upper: np.ndarray = field(init=False)
    finger_range: dict[str, tuple[float, float]] = field(init=False)
    short_to_full: dict[str, str] = field(init=False)
    ee_frame: str = field(init=False)
    palm_link: str = field(init=False)
    flange_to_palm_z_m: float = field(init=False)
    tip_links: dict[str, str] = field(init=False)
    pad_links: dict[str, str] = field(init=False)
    pad_to_tip_offsets: dict[str, np.ndarray] = field(init=False)
    _adj_clusters: dict[str, int] = field(init=False, repr=False)
    _adj_pairs: set[tuple[str, str]] = field(init=False, repr=False)
    _side_links: set[str] = field(init=False, repr=False)
    _self_pairs: list[tuple[LinkGeomEntry, LinkGeomEntry]] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {self.side!r}")
        self.kin = CpuHandKinematics(self.spec)
        joints, lo, hi = self.spec.load_joint_limits(self.side)
        self.joints = tuple(joints)
        self.lower = np.asarray(lo, dtype=np.float64)
        self.upper = np.asarray(hi, dtype=np.float64)
        self.finger_range = {}
        self.short_to_full = {}
        for j, l_v, u_v in zip(self.joints, self.lower, self.upper):
            self.finger_range[j] = (float(l_v), float(u_v))
            short = _strip_side_prefix(j)
            self.short_to_full[short] = j
            self.short_to_full[j] = j

        self.ee_frame = self.spec.ee_frame(self.side)
        all_links = set(self.kin.link_elements())
        pfx = self.spec.side_prefixes[self.side]
        self._side_links = {lk for lk in all_links if lk.startswith(pfx)}
        self._resolve_palm_and_tips(all_links, pfx)
        self._build_urdf_adjacency()

    @classmethod
    def from_spec(cls, spec_or_name: str | DexHandSpec = "sharpa_wave", side: str = "left") -> HandRig:
        spec = spec_or_name if isinstance(spec_or_name, DexHandSpec) else get_dexhand_spec(spec_or_name)
        return cls(spec=spec, side=side)

    def _resolve_palm_and_tips(self, all_links: set[str], pfx: str) -> None:
        rest = self.kin.rest_transforms()
        palm_cand = next(
            (
                lk
                for lk in (f"{pfx}{self.spec.palm_link_suffix}", f"{pfx}hand_C_MC", f"{pfx}mount", self.ee_frame)
                if lk in all_links
            ),
            self.ee_frame,
        )
        self.palm_link = palm_cand
        if self.ee_frame in rest and self.palm_link in rest:
            rel = np.linalg.inv(rest[self.ee_frame]) @ rest[self.palm_link]
            self.flange_to_palm_z_m = float(rel[2, 3])
        else:
            self.flange_to_palm_z_m = 0.0

        pad_map = self.spec.contact_link_map(self.side)
        self.pad_links = {f: link for f, link in pad_map.items() if link in all_links}
        self.tip_links = {}
        self.pad_to_tip_offsets = {}
        for f in FINGERS:
            tip_cand = f"{pfx}{f}_fingertip"
            if tip_cand in all_links:
                self.tip_links[f] = tip_cand
            elif f in self.pad_links:
                self.tip_links[f] = self.pad_links[f]
            if f in self.pad_links and f in self.tip_links and self.pad_links[f] in rest and self.tip_links[f] in rest:
                rel_pt = np.linalg.inv(rest[self.pad_links[f]]) @ rest[self.tip_links[f]]
                self.pad_to_tip_offsets[f] = rel_pt[:3, 3].copy()
            else:
                self.pad_to_tip_offsets[f] = np.zeros(3, dtype=np.float64)

    def _build_urdf_adjacency(self) -> None:
        parent_map: dict[str, int] = {}
        uf_idx = 0
        for lk in self.kin.link_elements():
            parent_map[lk] = uf_idx
            uf_idx += 1

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        parent = list(range(uf_idx))
        adj_pairs: set[tuple[str, str]] = set()
        link_parent: dict[str, str] = {}
        for j_el in self.kin.urdf_root.findall("joint"):
            p_el = j_el.find("parent")
            c_el = j_el.find("child")
            if p_el is None or c_el is None:
                continue
            pl = p_el.attrib.get("link", "")
            cl = c_el.attrib.get("link", "")
            if pl not in parent_map or cl not in parent_map:
                continue
            link_parent[cl] = pl
            adj_pairs.add((pl, cl))
            adj_pairs.add((cl, pl))
            if j_el.attrib.get("type") == "fixed":
                ra, rb = find(parent_map[pl]), find(parent_map[cl])
                if ra != rb:
                    parent[rb] = ra

        # Exclude 2-hop grandparent links when joint axes coincide (e.g. MCP AA + FE or palm + MC)
        for cl, pl in link_parent.items():
            gp = link_parent.get(pl)
            if gp:
                adj_pairs.add((gp, cl))
                adj_pairs.add((cl, gp))

        self._adj_clusters = {lk: find(idx) for lk, idx in parent_map.items()}
        self._adj_pairs = adj_pairs

    def normalize_qpos(self, targets: Mapping[str, float] | Sequence[float] | np.ndarray | None) -> dict[str, float]:
        """Resolve full or short joint names (or ordered vector) into ``{full_joint_name: float}``."""
        out = {j: float(np.clip(0.0, lo, hi)) for j, lo, hi in zip(self.joints, self.lower, self.upper)}
        if targets is None:
            return out
        if isinstance(targets, Mapping):
            for k, v in targets.items():
                full = self.short_to_full.get(str(k))
                if full is not None and full in self.finger_range:
                    lo, hi = self.finger_range[full]
                    out[full] = float(np.clip(float(v), min(lo, hi), max(lo, hi)))
            return out
        arr = np.asarray(targets, dtype=np.float64).ravel()
        if len(arr) != len(self.joints):
            raise ValueError(f"Expected {len(self.joints)} joint values for {self.spec.name}, got {len(arr)}")
        for j, v, lo, hi in zip(self.joints, arr, self.lower, self.upper):
            out[j] = float(np.clip(float(v), min(lo, hi), max(lo, hi)))
        return out

    def link_transforms(
        self,
        qpos: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        *,
        T_wrist: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Return world transforms for hand links expressed relative to ``ee_frame`` when ``T_wrist`` is provided."""
        q_dict = self.normalize_qpos(qpos)
        raw_tf = self.kin.fk(q_dict)
        if self.ee_frame not in raw_tf:
            if T_wrist is None:
                return raw_tf
            Tw = np.asarray(T_wrist, dtype=np.float64)
            return {lk: Tw @ T for lk, T in raw_tf.items()}
        T_ee_inv = np.linalg.inv(raw_tf[self.ee_frame])
        Tw = np.eye(4, dtype=np.float64) if T_wrist is None else np.asarray(T_wrist, dtype=np.float64)
        T_base = Tw @ T_ee_inv
        return {lk: T_base @ T for lk, T in raw_tf.items() if lk in self._side_links}

    def tip_positions(
        self,
        qpos: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        *,
        T_wrist: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        tf = self.link_transforms(qpos, T_wrist=T_wrist)
        return {f: tf[lk][:3, 3].copy() for f, lk in self.tip_links.items() if lk in tf}

    def pad_positions(
        self,
        qpos: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        *,
        T_wrist: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        tf = self.link_transforms(qpos, T_wrist=T_wrist)
        return {f: tf[lk][:3, 3].copy() for f, lk in self.pad_links.items() if lk in tf}

    def flexion_joints(self, finger: str) -> list[str]:
        return [
            j
            for j in self.joints
            if finger_of_joint(j) == finger and joint_role(j, spec=self.spec, side=self.side) in ("flex", "pinky_arch")
        ]

    def abduction_joints(self, finger: str) -> list[str]:
        return [
            j
            for j in self.joints
            if finger_of_joint(j) == finger and joint_role(j, spec=self.spec, side=self.side) == "abduct"
        ]

    def finger_targets(self, grip: float) -> dict[str, float]:
        """Uniform closure target dictionary across all active joints."""
        g = float(np.clip(grip, 0.0, 1.0))
        out: dict[str, float] = {}
        for j, lo, hi in zip(self.joints, self.lower, self.upper):
            role = joint_role(j, spec=self.spec, side=self.side)
            if role == "thumb_oppose":
                out[j] = float(lo + 0.4 * (hi - lo))
            elif role == "abduct":
                out[j] = 0.0 if lo <= 0.0 <= hi else float(0.5 * (lo + hi))
            elif role == "pinky_arch":
                out[j] = float(lo + 0.3 * g * (hi - lo))
            else:
                out[j] = float(lo + g * (hi - lo))
        return out

    def collision_geoms(self, link_filter: Iterable[str] | None = None) -> list[LinkGeomEntry]:
        """Return CPU collision geometries for this side's links."""
        links = (
            sorted(self._side_links) if link_filter is None else [lk for lk in link_filter if lk in self._side_links]
        )
        entries: list[LinkGeomEntry] = []
        for lk in links:
            entries.extend(self.kin.link_collision_geoms(lk, include_hull_fallback=False))
        return entries

    def tip_geoms(self, finger: str | None = None) -> list[LinkGeomEntry]:
        targets = (
            [self.pad_links[finger]]
            if finger is not None and finger in self.pad_links
            else list(self.pad_links.values())
        )
        out: list[LinkGeomEntry] = []
        for lk in targets:
            out.extend(self.kin.link_collision_geoms(lk, include_hull_fallback=True))
        return out

    def hull_geoms(self, links: Iterable[str] = SHARPA_HULL_LINKS) -> dict[str, ConvexHullGeom]:
        """Return visual convex-hull geometries for specified link suffixes (e.g. Sharpa hull links)."""
        out: dict[str, ConvexHullGeom] = {}
        for suffix in links:
            matches = [lk for lk in sorted(self._side_links) if lk.endswith(suffix)]
            for lk in matches:
                hull = self.kin.link_visual_hull(lk)
                if hull is not None:
                    out[lk] = hull
        return out

    def self_collision_pairs(self) -> list[tuple[LinkGeomEntry, LinkGeomEntry]]:
        if self._self_pairs is not None:
            return self._self_pairs
        entries = self.collision_geoms()
        pairs: list[tuple[LinkGeomEntry, LinkGeomEntry]] = []
        for i in range(len(entries)):
            ea = entries[i]
            ca = self._adj_clusters.get(ea.link, -1)
            fa = _body_finger(ea.link, self.spec, self.side)
            for j in range(i + 1, len(entries)):
                eb = entries[j]
                if ea.link == eb.link:
                    continue
                cb = self._adj_clusters.get(eb.link, -2)
                if ca == cb or (ea.link, eb.link) in self._adj_pairs:
                    continue
                fb = _body_finger(eb.link, self.spec, self.side)
                if fa is not None and fb is not None and fa == fb:
                    continue
                pairs.append((ea, eb))
        self._self_pairs = pairs
        return pairs


def _resolve_T_wrist(pose_or_T: np.ndarray | Mapping[str, Any] | None) -> np.ndarray:
    if pose_or_T is None:
        return np.eye(4, dtype=np.float64)
    if isinstance(pose_or_T, Mapping):
        T = np.eye(4, dtype=np.float64)
        if "euler" in pose_or_T:
            T[:3, :3] = euler_to_mat(pose_or_T["euler"])
        elif "quat_wxyz" in pose_or_T:
            qw, qx, qy, qz = (float(v) for v in pose_or_T["quat_wxyz"])
            T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        if "pos" in pose_or_T:
            T[:3, 3] = np.asarray(pose_or_T["pos"], dtype=np.float64)
        return T
    arr = np.asarray(pose_or_T, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 wrist matrix, got {arr.shape}")
    return arr


def _normalize_obj_geoms(
    obj_geoms: PrimitiveGeom
    | tuple[PrimitiveGeom, np.ndarray]
    | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]],
) -> list[tuple[PrimitiveGeom, np.ndarray | None]]:
    if isinstance(obj_geoms, PrimitiveGeom):
        return [(obj_geoms, None)]
    if isinstance(obj_geoms, tuple) and len(obj_geoms) == 2 and isinstance(obj_geoms[0], PrimitiveGeom):
        return [(obj_geoms[0], None if obj_geoms[1] is None else np.asarray(obj_geoms[1], dtype=np.float64))]
    out: list[tuple[PrimitiveGeom, np.ndarray | None]] = []
    for item in obj_geoms:
        if isinstance(item, PrimitiveGeom):
            out.append((item, None))
        elif isinstance(item, tuple) and len(item) == 2:
            out.append((item[0], None if item[1] is None else np.asarray(item[1], dtype=np.float64)))
        else:
            raise TypeError(f"Unsupported object geom entry: {type(item)!r}")
    return out


def hand_self_overlap(
    rig: HandRig,
    targets: Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    fingers: Iterable[str] | None = None,
    T_wrist: np.ndarray | None = None,
) -> float:
    """Deepest non-adjacent hand self-intersection depth (m) on CPU."""
    tf = rig.link_transforms(targets, T_wrist=T_wrist)
    fset = None if fingers is None else set(fingers)
    worst = 0.0
    for ea, eb in rig.self_collision_pairs():
        if fset is not None:
            fa = _body_finger(ea.link, rig.spec, rig.side)
            fb = _body_finger(eb.link, rig.spec, rig.side)
            if fa not in fset and fb not in fset:
                continue
        Ta = tf.get(ea.link)
        Tb = tf.get(eb.link)
        if Ta is None or Tb is None:
            continue
        ca, ra = ea.geom.world_bounding_sphere(Ta)
        cb, rb = eb.geom.world_bounding_sphere(Tb)
        if float(np.linalg.norm(ca - cb)) > ra + rb + 1e-4:
            continue
        dist, _, _ = pair_closest_distance(ea.geom, Ta, eb.geom, Tb, n_samples=32)
        if dist < 0.0:
            worst = max(worst, -float(dist))
    return float(worst)


def deepest_overlap(
    rig: HandRig,
    targets: Mapping[str, float] | Sequence[float] | np.ndarray,
    obj_geoms: PrimitiveGeom | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]],
    *,
    T_wrist: np.ndarray | None = None,
    floor_z: float | None = None,
    keep_tips: Iterable[str] = FINGERS,
    self_fingers: Iterable[str] | None = None,
) -> float:
    """Deepest hand-vs-object/floor/self penetration depth (m) on CPU."""
    Tw = _resolve_T_wrist(T_wrist)
    tf = rig.link_transforms(targets, T_wrist=Tw)
    tip_links = {rig.pad_links[f] for f in keep_tips if f in rig.pad_links}
    objs = _normalize_obj_geoms(obj_geoms)

    worst = hand_self_overlap(rig, targets, fingers=self_fingers, T_wrist=Tw)
    for entry in rig.collision_geoms():
        Th = tf.get(entry.link)
        if Th is None:
            continue
        if floor_z is not None:
            if isinstance(entry.geom, ConvexHullGeom):
                T_eff = entry.geom._effective_T(Th)
                min_z = float(np.min(entry.geom.hull_vertices @ T_eff[2, :3] + T_eff[2, 3]))
            else:
                pts = entry.geom.surface_samples(n=48, T_world=Th)
                min_z = float(np.min(pts[:, 2]))
            if min_z < float(floor_z):
                worst = max(worst, float(floor_z) - min_z)
        if entry.link in tip_links:
            continue
        for og, To in objs:
            dist, _, _ = pair_closest_distance(entry.geom, Th, og, To)
            if dist < -worst:
                worst = -float(dist)
    return float(worst)


def spread_idle_fingers(
    rig: HandRig,
    targets: Mapping[str, float],
    idle_fingers: Iterable[str],
    tol_m: float = 0.001,
) -> dict[str, float]:
    """Abduct curled idle fingers apart until their self-overlap drops below ``tol_m``."""
    out = rig.normalize_qpos(targets)
    idle_set = set(idle_fingers)
    idle = [f for f in ("pinky", "ring", "middle", "index") if f in idle_set]
    depth = hand_self_overlap(rig, out, fingers=idle)
    for f in idle:
        if depth <= float(tol_m):
            break
        abd_keys = rig.abduction_joints(f)
        if not abd_keys:
            continue
        key = abd_keys[0]
        lo, hi = rig.finger_range[key]
        best = (depth, float(out[key]))
        for a in IDLE_SPREAD_RAD[1:]:
            cand = dict(out)
            cand[key] = float(np.clip(a, min(lo, hi), max(lo, hi)))
            v = hand_self_overlap(rig, cand, fingers=idle)
            if v < best[0] - 1e-5:
                best = (v, cand[key])
        out[key] = best[1]
        depth = best[0]
    return out


def open_targets(
    rig: HandRig,
    closed: Mapping[str, float],
    frac: float = 0.55,
    curl: Iterable[str] = (),
) -> dict[str, float]:
    """Back flexion joints off toward their extended limits while curling idle fingers safely."""
    norm_closed = rig.normalize_qpos(closed)
    curl_set = set(curl or ())
    out: dict[str, float] = {}
    for k, v in norm_closed.items():
        lo, hi = rig.finger_range[k]
        role = joint_role(k, spec=rig.spec, side=rig.side)
        fin = finger_of_joint(k)
        if fin in curl_set and fin != "thumb":
            if role == "abduct":
                out[k] = float(np.clip(0.0, min(lo, hi), max(lo, hi)))
            elif role in ("flex", "pinky_arch"):
                out[k] = float(hi)
            else:
                out[k] = float(v)
            continue
        if role in ("flex", "pinky_arch"):
            out[k] = float(v + (lo - v) * float(frac))
        else:
            out[k] = float(v)

    if curl_set:
        idle = [k for k in out if finger_of_joint(k) in curl_set and finger_of_joint(k) != "thumb"]
        best: tuple[float, dict[str, float]] | None = None
        for fold in (0.95, 0.85, 0.65, 0.45, 0.25, 0.1, 0.0):
            cand = dict(out)
            for key in idle:
                lo, hi = rig.finger_range[key]
                if joint_role(key, spec=rig.spec, side=rig.side) in ("flex", "pinky_arch"):
                    cand[key] = float(lo + fold * (hi - lo))
            depth = hand_self_overlap(rig, cand)
            if best is None or depth < best[0]:
                best = (depth, cand)
            if depth <= 0.001:
                break
        if best is not None:
            out = best[1]
    return out


def press_targets(
    rig: HandRig,
    closed: Mapping[str, float],
    grip_fingers: Iterable[str] = (),
    depth_rad: float = PRESS_DEPTH_RAD,
    squeezed: Mapping[str, float] | None = None,
    max_travel_m: float | None = None,
) -> dict[str, float]:
    """Push gripping flexion joints ``depth_rad`` past touch, capping travel with ``max_travel_m``."""
    norm_closed = rig.normalize_qpos(closed)
    grip = set(grip_fingers or FINGERS)

    if max_travel_m is not None and depth_rad > 0.0:
        tips0 = rig.tip_positions(norm_closed)
        lo_s, hi_s = 0.0, float(depth_rad)
        for _ in range(12):
            mid = 0.5 * (lo_s + hi_s)
            trial = press_targets(rig, norm_closed, grip, mid, squeezed=None, max_travel_m=None)
            tips_mid = rig.tip_positions(trial)
            travel = max(
                (float(np.linalg.norm(tips_mid[f] - tips0[f])) for f in grip if f in tips0 and f in tips_mid),
                default=0.0,
            )
            if travel > float(max_travel_m):
                hi_s = mid
            else:
                lo_s = mid
        depth_rad = lo_s

    out = dict(norm_closed)
    for k, v in norm_closed.items():
        fin = finger_of_joint(k)
        if fin in grip and joint_role(k, spec=rig.spec, side=rig.side) in ("flex", "pinky_arch"):
            lo, hi = rig.finger_range[k]
            sgn = 1.0 if hi >= lo else -1.0
            out[k] = float(np.clip(v + float(depth_rad) * sgn, min(lo, hi), max(lo, hi)))

    if squeezed and float(depth_rad) >= 0.0:
        norm_sq = rig.normalize_qpos(squeezed)
        for k, v in norm_sq.items():
            if (
                k in out
                and finger_of_joint(k) in grip
                and joint_role(k, spec=rig.spec, side=rig.side) in ("flex", "pinky_arch")
            ):
                lo, hi = rig.finger_range[k]
                out[k] = float(max(out[k], v)) if hi >= lo else float(min(out[k], v))
    return out


def pad_shift_world(
    rig: HandRig,
    closed: Mapping[str, float],
    press: Mapping[str, float],
    euler: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    """World displacement (m) of each pad/tip from ``closed`` to ``press`` at wrist orientation ``euler``."""
    p0 = rig.tip_positions(closed)
    p1 = rig.tip_positions(press)
    R = euler_to_mat(euler)
    return {f: R @ (p1[f] - p0[f]) for f in p0 if f in p1}


def executor_clamp(rig: HandRig, pose: Mapping[str, Any]) -> dict[str, Any]:
    """Compute collision-free clamp trajectory matching DexAgent Stage-3 executor semantics."""
    closed = rig.normalize_qpos(pose.get("finger_targets") or {})
    squeezed_raw = pose.get("finger_targets_squeezed")
    squeezed = rig.normalize_qpos(squeezed_raw) if squeezed_raw else None
    grip = list(pose.get("grip_fingers") or [])
    one_sided = bool(grip) and "thumb" not in grip
    travel = pose.get("press_travel_m", ONE_SIDED_PRESS_M if one_sided else None)
    press = press_targets(
        rig,
        closed,
        grip,
        depth_rad=float(pose.get("press_depth_rad", PRESS_DEPTH_RAD)),
        squeezed=squeezed,
        max_travel_m=None if travel is None else float(travel),
    )

    wrist_press: list[float] | None = None
    posed = False
    into: float | None = None
    normals = {str(f): np.asarray(n, dtype=np.float64) for f, n in (pose.get("normals") or {}).items()}
    if one_sided and normals and pose.get("euler") is not None:
        shift = pad_shift_world(rig, closed, press, pose["euler"])
        along = [float(shift[f] @ -(n / max(float(np.linalg.norm(n)), 1e-9))) for f, n in normals.items() if f in shift]
        if along:
            into = float(np.mean(along))
        if along and into is not None and into < 0.0:
            press = dict(closed)
            posed = True
            nbar = np.mean([n / max(float(np.linalg.norm(n)), 1e-9) for n in normals.values()], axis=0)
            norm_nb = float(np.linalg.norm(nbar))
            if travel and float(travel) > 0.0 and norm_nb > 0.5:
                wrist_press = [float(v) for v in (-nbar / norm_nb) * float(travel)]

    if hand_self_overlap(rig, closed) <= 0.001:
        previous = 0.0
        for alpha in np.linspace(0.05, 1.0, 20):
            cand = {k: closed.get(k, v) + float(alpha) * (v - closed.get(k, v)) for k, v in press.items()}
            if hand_self_overlap(rig, cand) > 0.001:
                press = {k: closed.get(k, v) + previous * (v - closed.get(k, v)) for k, v in press.items()}
                break
            previous = float(alpha)

    return {
        "closed": closed,
        "press": press,
        "wrist_press": wrist_press,
        "one_sided": one_sided,
        "grip_fingers": grip,
        "grip_posed": posed,
        "pad_into_m": into,
    }


def approach_open_targets(
    rig: HandRig,
    closed: Mapping[str, float],
    frac: float = 0.55,
    grip_fingers: Iterable[str] = (),
    grip_posed: bool = False,
) -> dict[str, float]:
    """Approach pre-shape with idle fingers curled and posed one-sided grip fingers preserved."""
    grip = list(grip_fingers or [])
    opened = open_targets(rig, closed, float(frac), curl=[f for f in FINGERS if grip and f not in grip])
    if grip_posed:
        norm_closed = rig.normalize_qpos(closed)
        for k, v in norm_closed.items():
            if k in opened and finger_of_joint(k) in grip:
                opened[k] = float(v)
    return opened


def cinch_fingers(
    rig: HandRig,
    targets_or_pose: Mapping[str, Any],
    obj_geoms: PrimitiveGeom | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]],
    *,
    fingers: Iterable[str] | None = None,
    T_wrist: np.ndarray | None = None,
    step_rad: float = 0.012,
    max_steps: int = 200,
    touch_m: float = -0.0008,
    max_pen_m: float = 0.0018,
    max_link_pen_m: float = 0.006,
    floor_z: float | None = None,
) -> dict[str, Any]:
    """Curl each finger toward closed synergy until its pad touches without deep link penetration."""
    if isinstance(targets_or_pose, Mapping) and "finger_targets" in targets_or_pose:
        q = rig.normalize_qpos(targets_or_pose["finger_targets"])
        Tw = _resolve_T_wrist(T_wrist if T_wrist is not None else targets_or_pose)
    else:
        q = rig.normalize_qpos(targets_or_pose)
        Tw = _resolve_T_wrist(T_wrist)

    objs = _normalize_obj_geoms(obj_geoms)
    closed = rig.finger_targets(0.98)
    per_finger: dict[str, dict[str, float]] = {}

    for fin in fingers or list(rig.pad_links):
        tip_geoms = rig.tip_geoms(fin)
        if not tip_geoms:
            continue
        flex_keys = rig.flexion_joints(fin)
        link_entries = [
            e for e in rig.collision_geoms() if _body_finger(e.link, rig.spec, rig.side) == fin
        ] or tip_geoms

        def _gap(q_cur: dict[str, float], entries: list[LinkGeomEntry]) -> float:
            tf = rig.link_transforms(q_cur, T_wrist=Tw)
            best = 1e9
            for e in entries:
                Th = tf.get(e.link)
                if Th is None:
                    continue
                for og, To in objs:
                    d, _, _ = pair_closest_distance(e.geom, Th, og, To)
                    if d < best:
                        best = d
            return float(best)

        def _floor_gap(q_cur: dict[str, float], entries: list[LinkGeomEntry]) -> float:
            if floor_z is None:
                return 1e9
            tf = rig.link_transforms(q_cur, T_wrist=Tw)
            best = 1e9
            for e in entries:
                Th = tf.get(e.link)
                if Th is None:
                    continue
                pts = e.geom.surface_samples(n=32, T_world=Th)
                best = min(best, float(np.min(pts[:, 2])) - float(floor_z))
            return float(best)

        moved = 0.0
        for _ in range(40):
            if _gap(q, tip_geoms) >= -float(max_pen_m):
                break
            for k in flex_keys:
                lo, hi = rig.finger_range[k]
                sgn = 1.0 if closed.get(k, q[k]) >= lo else -1.0
                q[k] = float(np.clip(q[k] - float(step_rad) * sgn, min(lo, hi), max(lo, hi)))
            moved -= float(step_rad)

        for _ in range(int(max_steps)):
            g0 = _gap(q, tip_geoms)
            if g0 <= float(touch_m):
                break
            gl0 = _gap(q, link_entries)
            saved = {k: q[k] for k in flex_keys}
            advanced = False
            for k in flex_keys:
                span = float(closed.get(k, q[k])) - float(q[k])
                if abs(span) < 1e-4:
                    continue
                lo, hi = rig.finger_range[k]
                q[k] = float(np.clip(q[k] + np.sign(span) * min(float(step_rad), abs(span)), min(lo, hi), max(lo, hi)))
                advanced = True
            if not advanced:
                break
            g1 = _gap(q, tip_geoms)
            gl1 = _gap(q, link_entries)
            ga1 = _floor_gap(q, link_entries)
            if (
                g1 < -float(max_pen_m)
                or g1 > g0 + 1e-5
                or (gl1 < -float(max_link_pen_m) and gl1 < gl0 - 1e-6)
                or ga1 < -0.001
                or hand_self_overlap(rig, q, T_wrist=Tw) > 0.001
            ):
                for k, v in saved.items():
                    q[k] = v
                break
            moved += float(step_rad)

        per_finger[fin] = {"curled_rad": round(moved, 4), "gap_mm": round(1000.0 * _gap(q, tip_geoms), 2)}

    return {"finger_targets": q, "per_finger": per_finger}


def _is_valid_vec3(arr: np.ndarray) -> bool:
    return arr.shape == (3,) and bool(np.all(np.isfinite(arr)))


def _partition_contacts(contacts: Iterable[Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize contacts and collect explicit issue strings for non-finite or zero-norm entries."""
    valid: list[dict[str, Any]] = []
    bad_issues: list[str] = []
    for idx, c in enumerate(contacts or ()):
        if hasattr(c, "to_dexagent_contact") and callable(c.to_dexagent_contact):
            item = dict(c.to_dexagent_contact())
        elif isinstance(c, Mapping):
            item = dict(c)
        else:
            raise TypeError(f"Unsupported contact item: {type(c)!r}")
        pos = item.get("pos") if item.get("pos") is not None else item.get("point")
        if pos is None:
            raise KeyError("Contact entry must define 'pos' or 'point'")
        pos_arr = np.asarray(pos, dtype=np.float64)
        n_arr = np.asarray(item["normal"], dtype=np.float64)
        force_val = float(item.get("force", 1.0))
        mu_val = float(item.get("mu", HAND_PAIR_FRICTION[0]))
        mu_t_val = float(item.get("mu_torsion", HAND_PAIR_FRICTION[1]))
        link_lbl = str(item.get("link", "unknown"))

        if not _is_valid_vec3(pos_arr) or not _is_valid_vec3(n_arr):
            bad_issues.append(f"non-finite or degenerate contact[{idx}] ({link_lbl}): non-finite or invalid vector")
            continue
        if not (np.isfinite(force_val) and np.isfinite(mu_val) and np.isfinite(mu_t_val)):
            bad_issues.append(f"non-finite or degenerate contact[{idx}] ({link_lbl}): non-finite scalar field")
            continue
        norm = float(np.linalg.norm(n_arr))
        if not np.isfinite(norm) or norm <= 1e-12:
            bad_issues.append(f"non-finite or degenerate contact[{idx}] ({link_lbl}): zero-norm normal")
            continue
        n_unit = n_arr / norm
        valid.append(
            {
                "pos": pos_arr,
                "point": pos_arr,
                "normal": n_unit,
                "force": force_val,
                "mu": mu_val,
                "mu_torsion": mu_t_val,
                "link": link_lbl,
                "geom": str(item.get("geom", item.get("link", "unknown"))),
            }
        )
    return valid, bad_issues


def _coerce_contacts(contacts: Iterable[Any]) -> list[dict[str, Any]]:
    """Normalize contact dicts or ``ContactObservation`` items into canonical DexAgent schema."""
    valid, _ = _partition_contacts(contacts)
    return valid


def friction_cone_edges(normal: Sequence[float] | np.ndarray, mu: float, m: int = 8) -> list[np.ndarray]:
    """Polyhedral friction-cone generator vectors for inward contact normal ``normal``."""
    n = np.asarray(normal, dtype=np.float64)
    if not _is_valid_vec3(n) or not np.isfinite(float(mu)):
        return []
    norm = float(np.linalg.norm(n))
    if not np.isfinite(norm) or norm <= 1e-12:
        return []
    n = n / norm
    a = np.array([1.0, 0.0, 0.0]) if abs(float(n[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1_norm = float(np.linalg.norm(t1))
    if not np.isfinite(t1_norm) or t1_norm <= 1e-12:
        return []
    t1 /= t1_norm
    t2 = np.cross(n, t1)
    return [
        n + float(mu) * (np.cos(th) * t1 + np.sin(th) * t2)
        for th in np.linspace(0.0, 2.0 * np.pi, int(m), endpoint=False)
    ]


def q1_metric(
    contacts: Iterable[Any],
    com: Sequence[float] | np.ndarray,
    radius: float | None = None,
    m: int = 8,
) -> float:
    """Ferrari-Canny Q1 grasp wrench ball radius (Q1 > 0 indicates force closure)."""
    norm_c, bad_issues = _partition_contacts(contacts)
    com_arr = np.asarray(com, dtype=np.float64)
    if bad_issues or len(norm_c) < 2 or not _is_valid_vec3(com_arr):
        return 0.0
    if radius is not None and (not np.isfinite(float(radius)) or float(radius) <= 0.0):
        return 0.0
    pts = np.asarray([c["pos"] for c in norm_c], dtype=np.float64)
    rad = float(radius) if radius is not None else max(float(np.max(np.linalg.norm(pts - com_arr, axis=1))), 1e-3)
    if not np.isfinite(rad) or rad <= 0.0:
        return 0.0
    W: list[np.ndarray] = []
    for c in norm_c:
        n = c["normal"]
        mu_t = float(c.get("mu_torsion", 0.0))
        edges = friction_cone_edges(n, max(float(c["mu"]), 1e-3), m=m)
        if not edges:
            return 0.0
        for f in edges:
            tau = np.cross(c["pos"] - com_arr, f) / rad
            W.append(np.concatenate([f, tau]))
            if mu_t > 0.0:
                W.append(np.concatenate([f, tau + mu_t * n / rad]))
                W.append(np.concatenate([f, tau - mu_t * n / rad]))
    if not W:
        return 0.0
    W_arr = np.asarray(W, dtype=np.float64)
    if not np.all(np.isfinite(W_arr)):
        return 0.0
    try:
        if np.linalg.matrix_rank(W_arr - W_arr.mean(axis=0)) < 6:
            return 0.0
        hull = ConvexHull(W_arr, qhull_options="QJ")
    except Exception:
        return 0.0
    d = -hull.equations[:, -1] / np.maximum(np.linalg.norm(hull.equations[:, :-1], axis=1), 1e-12)
    return float(max(0.0, float(d.min())))


def press_fraction(contacts: Iterable[Any]) -> float:
    """Return ``|sum F| / sum |F|`` (~1 = one-sided press, ~0 = balanced opposition)."""
    norm_c, bad_issues = _partition_contacts(contacts)
    if bad_issues or not norm_c:
        return 1.0
    forces = np.asarray([c["normal"] * c["force"] for c in norm_c], dtype=np.float64)
    if not np.all(np.isfinite(forces)):
        return 1.0
    denom = float(np.sum(np.linalg.norm(forces, axis=1)))
    if not np.isfinite(denom) or denom <= 1e-12:
        return 1.0
    return float(np.linalg.norm(forces.sum(axis=0)) / denom)


def _hold_lp(
    contacts: Iterable[Any],
    com: Sequence[float] | np.ndarray,
    wrench: Sequence[float] | np.ndarray,
    mu: float,
    mu_spin: float,
    m_edges: int = 8,
) -> float | None:
    """Minimum per-contact normal force ``t`` resisting ``wrench`` under linearized soft-finger cone."""
    norm_c, bad_issues = _partition_contacts(contacts)
    com_arr = np.asarray(com, dtype=np.float64)
    b_eq = -np.asarray(wrench, dtype=np.float64)
    if (
        bad_issues
        or not norm_c
        or not _is_valid_vec3(com_arr)
        or b_eq.shape != (6,)
        or not np.all(np.isfinite(b_eq))
        or not (np.isfinite(float(mu)) and np.isfinite(float(mu_spin)))
    ):
        return None
    k = len(norm_c)
    nv_c = 1 + int(m_edges) + 2
    nvar = k * nv_c + 1
    A_eq = np.zeros((6, nvar), dtype=np.float64)
    A_ub: list[np.ndarray] = []
    b_ub: list[float] = []

    for j, c in enumerate(norm_c):
        n = c["normal"]
        a = np.array([1.0, 0.0, 0.0]) if abs(float(n[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(n, a)
        t1_norm = float(np.linalg.norm(t1))
        if not np.isfinite(t1_norm) or t1_norm <= 1e-12:
            return None
        t1 /= t1_norm
        t2 = np.cross(n, t1)
        r = c["point"] - com_arr
        o = j * nv_c
        A_eq[:3, o] = n
        A_eq[3:, o] = np.cross(r, n)
        for e in range(int(m_edges)):
            th = 2.0 * np.pi * e / int(m_edges)
            f = float(mu) * (np.cos(th) * t1 + np.sin(th) * t2)
            A_eq[:3, o + 1 + e] = f
            A_eq[3:, o + 1 + e] = np.cross(r, f)
        A_eq[3:, o + 1 + int(m_edges)] = float(mu_spin) * n
        A_eq[3:, o + 2 + int(m_edges)] = -float(mu_spin) * n
        row_cone = np.zeros(nvar, dtype=np.float64)
        row_cone[o + 1 : o + nv_c] = 1.0
        row_cone[o] = -1.0
        A_ub.append(row_cone)
        b_ub.append(0.0)
        row_cap = np.zeros(nvar, dtype=np.float64)
        row_cap[o] = 1.0
        row_cap[-1] = -1.0
        A_ub.append(row_cap)
        b_ub.append(0.0)

    if not np.all(np.isfinite(A_eq)):
        return None
    cost = np.zeros(nvar, dtype=np.float64)
    cost[-1] = 1.0
    try:
        res = linprog(
            cost,
            A_ub=np.asarray(A_ub, dtype=np.float64),
            b_ub=np.asarray(b_ub, dtype=np.float64),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=[(0.0, None)] * nvar,
            method="highs",
        )
    except Exception:
        return None
    return float(res.x[-1]) if res.status == 0 else None


def grip_hold_quality(
    contacts: Iterable[Any],
    com: Sequence[float] | np.ndarray,
    mass: float,
    size_m: float | None = None,
    mu: float | None = None,
    mu_spin: float | None = None,
    g_scale: float = 1.5,
    tilt_deg: float = 30.0,
) -> dict[str, Any]:
    """Evaluate per-contact force ``need_n`` to resist tilted ``g_scale * g`` weight & contact opposition."""
    norm_c, bad_issues = _partition_contacts(contacts)
    mu_val = HAND_PAIR_FRICTION[0] if mu is None else float(mu)
    mu_spin_val = HAND_PAIR_FRICTION[1] if mu_spin is None else float(mu_spin)
    com_arr = np.asarray(com, dtype=np.float64)
    out: dict[str, Any] = {
        "n_contacts": len(norm_c),
        "links": sorted({c["link"] for c in norm_c}),
        "need_n": None,
        "opposed": False,
        "opposition_deg": 0.0,
        "pair": None,
    }
    if (
        bad_issues
        or not norm_c
        or not _is_valid_vec3(com_arr)
        or not (np.isfinite(float(mass)) and np.isfinite(float(g_scale)) and np.isfinite(float(tilt_deg)))
        or not (np.isfinite(mu_val) and np.isfinite(mu_spin_val))
        or (size_m is not None and not np.isfinite(float(size_m)))
    ):
        return out

    pts = np.array([c["point"] for c in norm_c], dtype=np.float64)
    size = float(size_m) if size_m else max(float(np.max(np.linalg.norm(pts - com_arr, axis=1))) * 2.0, 0.01)
    best: tuple[tuple[bool, float], list[str], float] | None = None
    for i in range(len(norm_c)):
        for j in range(i + 1, len(norm_c)):
            li, lj = norm_c[i]["link"], norm_c[j]["link"]
            if li == lj:
                continue
            ni, nj = norm_c[i]["normal"], norm_c[j]["normal"]
            ang = float(np.degrees(np.arccos(np.clip(float(ni @ nj), -1.0, 1.0))))
            si = float((com_arr - pts[i]) @ ni)
            sj = float((com_arr - pts[j]) @ nj)
            inside = min(si, sj) >= -0.1 * size
            key = (ang >= OPPOSITION_MIN_DEG and inside, ang)
            if best is None or key > best[0]:
                best = (key, [li, lj], ang)
    if best is not None:
        out.update(opposed=bool(best[0][0]), opposition_deg=round(best[2], 1), pair=best[1])

    weight = float(mass) * 9.81 * float(g_scale)
    need: float | None = 0.0
    dirs = [np.array([0.0, 0.0, -1.0], dtype=np.float64)]
    if tilt_deg:
        sn, cs = float(np.sin(np.radians(tilt_deg))), float(np.cos(np.radians(tilt_deg)))
        dirs += [
            np.array([sn, 0.0, -cs], dtype=np.float64),
            np.array([-sn, 0.0, -cs], dtype=np.float64),
            np.array([0.0, sn, -cs], dtype=np.float64),
            np.array([0.0, -sn, -cs], dtype=np.float64),
        ]
    for gdir in dirs:
        t = _hold_lp(norm_c, com_arr, np.concatenate([weight * gdir, np.zeros(3)]), mu_val, mu_spin_val)
        if t is None:
            need = None
            break
        need = max(float(need), t)
    out["need_n"] = None if need is None else round(float(need), 2)
    return out


def static_grip(
    rig: HandRig,
    targets: Mapping[str, float] | Sequence[float] | np.ndarray,
    obj_geoms: PrimitiveGeom | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]],
    *,
    T_wrist: np.ndarray | None = None,
    band_m: float = 0.0015,
    fingers: Iterable[str] | None = None,
    mu: float = HAND_PAIR_FRICTION[0],
    mu_torsion: float = HAND_PAIR_FRICTION[1],
) -> list[dict[str, Any]]:
    """Read geometric hand-object contacts within ``band_m`` on CPU (no physics step)."""
    Tw = _resolve_T_wrist(T_wrist)
    tf = rig.link_transforms(targets, T_wrist=Tw)
    objs = _normalize_obj_geoms(obj_geoms)
    grip = None if fingers is None else set(fingers)
    out: list[dict[str, Any]] = []

    for entry in rig.collision_geoms():
        fin = _body_finger(entry.link, rig.spec, rig.side)
        link_label = fin if fin is not None else "palm"
        if grip is not None and link_label != "palm":
            if link_label == "thumb" and (entry.link.endswith("thumb_MC") or entry.link.endswith("thumb_CMC_VL")):
                link_label = "palm"
            elif link_label not in grip:
                continue
        Th = tf.get(entry.link)
        if Th is None:
            continue
        best: tuple[float, np.ndarray, np.ndarray, int] | None = None
        for idx, (og, To) in enumerate(objs):
            dist, ph, po = pair_closest_distance(entry.geom, Th, og, To)
            if dist <= float(band_m) and (best is None or dist < best[0]):
                best = (float(dist), ph, po, idx)
        if best is None:
            continue
        dist, ph, po, _ = best
        nvec = (po - ph) if dist > 0.0 else (ph - po)
        if float(np.linalg.norm(nvec)) < 1e-6:
            center_h = Th[:3, :3] @ entry.geom.T[:3, 3] + Th[:3, 3]
            nvec = po - center_h
        norm_n = max(float(np.linalg.norm(nvec)), 1e-12)
        nvec = nvec / norm_n
        out.append(
            {
                "link": link_label,
                "geom": entry.geom_name,
                "point": po,
                "pos": po,
                "normal": nvec,
                "distance": dist,
                "force": 1.0,
                "mu": float(mu),
                "mu_torsion": float(mu_torsion),
            }
        )
    return out


def check_palm_thumb_hull_clearance(
    rig: HandRig,
    targets: Mapping[str, float] | Sequence[float] | np.ndarray,
    obj_geoms: PrimitiveGeom | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]],
    *,
    T_wrist: np.ndarray | None = None,
    min_clearance_m: float = 0.0,
    links: Iterable[str] = SHARPA_HULL_LINKS,
) -> dict[str, Any]:
    """Check visual convex-hull clearance for Sharpa palm/thumb links where primitives under-bound meshes."""
    Tw = _resolve_T_wrist(T_wrist)
    tf = rig.link_transforms(targets, T_wrist=Tw)
    hulls = rig.hull_geoms(links=links)
    objs = _normalize_obj_geoms(obj_geoms)

    per_link: dict[str, float] = {}
    min_dist = float("inf")
    issues: list[str] = []

    for link_name, hull in hulls.items():
        Th = tf.get(link_name)
        if Th is None:
            continue
        link_min = float("inf")
        for og, To in objs:
            d, _, _ = pair_closest_distance(hull, Th, og, To, n_samples=128)
            link_min = min(link_min, float(d))
        per_link[link_name] = round(link_min, 6)
        min_dist = min(min_dist, link_min)
        if link_min < float(min_clearance_m):
            issues.append(
                f"visual hull of {link_name} clears object by "
                f"{link_min * 1000:.2f} mm (< {min_clearance_m * 1000:.2f} mm)"
            )

    if min_dist == float("inf"):
        min_dist = 0.0
    return {
        "ok": not issues,
        "min_clearance_m": float(min_dist),
        "per_link_m": per_link,
        "issues": issues,
    }


def check_penetration(
    rig: HandRig,
    targets: Mapping[str, float] | Sequence[float] | np.ndarray,
    obj_geoms: PrimitiveGeom | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]],
    *,
    T_wrist: np.ndarray | None = None,
    pen_ok_m: float = PEN_OK_M,
    floor_z: float | None = None,
    keep_tips: Iterable[str] = FINGERS,
    include_hulls: bool = True,
) -> dict[str, Any]:
    """Verify hand self-overlap, non-tip object penetration, floor clearance, and visual hulls."""
    Tw = _resolve_T_wrist(T_wrist)
    self_ov = hand_self_overlap(rig, targets, T_wrist=Tw)
    obj_pen = deepest_overlap(rig, targets, obj_geoms, T_wrist=Tw, floor_z=None, keep_tips=keep_tips)

    floor_pen = 0.0
    if floor_z is not None:
        tf = rig.link_transforms(targets, T_wrist=Tw)
        fz = float(floor_z)
        for entry in rig.collision_geoms():
            Th = tf.get(entry.link)
            if Th is None:
                continue
            if isinstance(entry.geom, ConvexHullGeom):
                T_eff = entry.geom._effective_T(Th)
                min_z = float(np.min(entry.geom.hull_vertices @ T_eff[2, :3] + T_eff[2, 3]))
            else:
                pts = entry.geom.surface_samples(n=48, T_world=Th)
                min_z = float(np.min(pts[:, 2]))
            floor_pen = max(floor_pen, max(0.0, fz - min_z))
        if include_hulls:
            for link_name, hull in rig.hull_geoms().items():
                Th = tf.get(link_name)
                if Th is None:
                    continue
                T_eff = hull._effective_T(Th)
                min_z = float(np.min(hull.hull_vertices @ T_eff[2, :3] + T_eff[2, 3]))
                floor_pen = max(floor_pen, max(0.0, fz - min_z))

    hull_pen = 0.0
    if include_hulls:
        hc = check_palm_thumb_hull_clearance(rig, targets, obj_geoms, T_wrist=Tw, min_clearance_m=-float(pen_ok_m))
        hull_pen = max(0.0, -float(hc["min_clearance_m"]))

    max_pen = max(self_ov, obj_pen, floor_pen, hull_pen)
    issues: list[str] = []
    if self_ov > float(pen_ok_m):
        issues.append(f"hand self-overlap {self_ov * 1000:.2f} mm > {pen_ok_m * 1000:.2f} mm")
    if obj_pen > float(pen_ok_m):
        issues.append(f"hand-object penetration {obj_pen * 1000:.2f} mm > {pen_ok_m * 1000:.2f} mm")
    if floor_pen > float(pen_ok_m):
        issues.append(f"hand-floor penetration {floor_pen * 1000:.2f} mm > {pen_ok_m * 1000:.2f} mm")
    if hull_pen > float(pen_ok_m):
        issues.append(f"palm/thumb visual hull penetration {hull_pen * 1000:.2f} mm > {pen_ok_m * 1000:.2f} mm")

    return {
        "ok": not issues,
        "max_pen_m": round(max_pen, 6),
        "self_overlap_m": round(self_ov, 6),
        "object_pen_m": round(obj_pen, 6),
        "floor_pen_m": round(floor_pen, 6),
        "hull_pen_m": round(hull_pen, 6),
        "issues": issues,
    }


def grasp_opposition_test(
    contacts: Iterable[Any],
    com: Sequence[float] | np.ndarray,
    *,
    min_opposition_deg: float = OPPOSITION_MIN_DEG,
    min_force_N: float = 0.3,
    max_press_frac: float = 0.7,
    com_margin_frac: float = 0.1,
    size_m: float | None = None,
    seated: bool = True,
) -> dict[str, Any]:
    """Check DexAgent contact opposition, COM bracketing, and press fraction on CPU."""
    if not (0.0 < float(min_opposition_deg) <= 180.0):
        raise ValueError("min_opposition_deg must be in (0, 180]")
    cons, bad_issues = _partition_contacts(contacts)
    com_arr = np.asarray(com, dtype=np.float64)
    com_ok = _is_valid_vec3(com_arr)
    if bad_issues or not com_ok:
        issues = list(bad_issues)
        if not com_ok:
            issues.append("non-finite or invalid com")
        return {
            "ok": False,
            "issues": issues,
            "groups": [],
            "best_pair": None,
            "opposition_deg": 0.0,
            "com_inside_mm": None,
            "press_frac": 1.0,
            "total_force_N": round(sum(float(c["force"]) for c in cons), 2),
        }

    groups: dict[str, dict[str, Any]] = {}
    for c in cons:
        g = groups.setdefault(
            c["link"], {"F": 0.0, "n": np.zeros(3, dtype=np.float64), "p": np.zeros(3, dtype=np.float64)}
        )
        f = max(float(c["force"]), 0.0)
        g["F"] += f
        g["n"] += c["normal"] * f
        g["p"] += c["pos"] * f

    rows: list[dict[str, Any]] = []
    for k, g in groups.items():
        if g["F"] <= 0.0 or g["F"] < float(min_force_N):
            continue
        n = g["n"] / max(float(np.linalg.norm(g["n"])), 1e-12)
        rows.append(
            {
                "link": k,
                "force_N": round(g["F"], 2),
                "normal": [round(float(v), 3) for v in n],
                "point": [round(float(v), 4) for v in g["p"] / g["F"]],
            }
        )

    pts_all = np.asarray([c["pos"] for c in cons], dtype=np.float64) if cons else np.zeros((0, 3))
    size = (
        float(size_m)
        if size_m is not None
        else (max(float(np.max(np.linalg.norm(pts_all - com_arr, axis=1))) * 2.0, 0.01) if len(pts_all) else 0.05)
    )
    tol_mm = float(com_margin_frac) * size * 1000.0

    N = np.asarray([r["normal"] for r in rows], dtype=np.float64).reshape(-1, 3)
    Fw = np.asarray([r["force_N"] for r in rows], dtype=np.float64)
    net = (N * Fw[:, None]).sum(axis=0) if len(rows) else np.zeros(3, dtype=np.float64)
    u = net / np.linalg.norm(net) if len(rows) and float(np.linalg.norm(net)) > 0.2 * float(Fw.sum()) else None

    best: dict[str, Any] | None = None
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            ni, nj = N[i], N[j]
            ang = float(np.degrees(np.arccos(np.clip(float(ni @ nj), -1.0, 1.0))))
            across: float | None = None
            if u is not None:
                pi = ni - float(ni @ u) * u
                pj = nj - float(nj @ u) * u
                if float(np.linalg.norm(pi)) >= 0.3 and float(np.linalg.norm(pj)) >= 0.3:
                    across = float(
                        np.degrees(
                            np.arccos(np.clip(float((pi / np.linalg.norm(pi)) @ (pj / np.linalg.norm(pj))), -1.0, 1.0))
                        )
                    )
            opp = max(ang, across or 0.0)
            si = float((com_arr - np.asarray(rows[i]["point"], dtype=np.float64)) @ ni)
            sj = float((com_arr - np.asarray(rows[j]["point"], dtype=np.float64)) @ nj)
            if best is None or opp > best["opposition_deg"] + 1e-9:
                best = {
                    "pair": [rows[i]["link"], rows[j]["link"]],
                    "opposition_deg": round(opp, 1),
                    "normal_angle_deg": round(ang, 1),
                    "across_common_push_deg": None if across is None else round(across, 1),
                    "com_inside_mm": [round(si * 1000.0, 1), round(sj * 1000.0, 1)],
                }

    pf = press_fraction(cons) if cons else 1.0
    issues: list[str] = []
    if len(rows) < 2 or best is None:
        issues.append(f"fewer than 2 loaded contact links (>= {min_force_N:g} N); need opposing contacts")
    else:
        if best["opposition_deg"] < float(min_opposition_deg):
            issues.append(
                f"most opposed contacts ({best['pair'][0]} vs {best['pair'][1]}) "
                f"push {best['opposition_deg']:.1f} deg apart (< {min_opposition_deg:g})"
            )
        if min(best["com_inside_mm"]) < -tol_mm:
            issues.append(f"object COM outside contact plane by {-min(best['com_inside_mm']):.1f} mm")
    if seated and pf > float(max_press_frac) and rows:
        issues.append(f"contact press_frac {pf:.2f} > {max_press_frac:g} (one-sided push)")

    return {
        "ok": not issues,
        "issues": issues,
        "groups": rows,
        "best_pair": best,
        "opposition_deg": best["opposition_deg"] if best else 0.0,
        "com_inside_mm": best["com_inside_mm"] if best else None,
        "press_frac": round(float(pf), 3),
        "total_force_N": round(sum(float(c["force"]) for c in cons), 2),
    }


def force_closure_check(
    contacts: Iterable[Any],
    com: Sequence[float] | np.ndarray,
    *,
    q1_min: float = 0.01,
    press_max: float = 0.85,
    min_fingers: int = 2,
    radius: float | None = None,
) -> dict[str, Any]:
    """Check force closure (Ferrari-Canny Q1 >= q1_min), press fraction, and active fingers/links."""
    cons, bad_issues = _partition_contacts(contacts)
    com_arr = np.asarray(com, dtype=np.float64)
    com_ok = _is_valid_vec3(com_arr)
    links = sorted({c["link"] for c in cons})
    fingers = sorted({f for c in cons for f in FINGERS if f == c["link"] or f"_{f}_" in c["geom"] or f in c["link"]})
    total_force = round(sum(float(c["force"]) for c in cons), 2)
    if bad_issues or not com_ok:
        issues = list(bad_issues)
        if not com_ok:
            issues.append("non-finite or invalid com")
        return {
            "ok": False,
            "q1": 0.0,
            "press_frac": 1.0,
            "n_contacts": len(cons),
            "links": links,
            "fingers": fingers,
            "total_force_N": total_force,
            "issues": issues,
        }
    q1 = q1_metric(cons, com_arr, radius=radius)
    pf = press_fraction(cons)
    n_distinct = max(len(fingers), len(links))
    issues = []
    if q1 < float(q1_min):
        issues.append(f"q1 {q1:.4f} < {q1_min:g}")
    if pf > float(press_max):
        issues.append(f"press_frac {pf:.3f} > {press_max:g}")
    if n_distinct < int(min_fingers):
        issues.append(f"active fingers/links {n_distinct} < {min_fingers}")
    ok = not issues
    return {
        "ok": ok,
        "q1": round(float(q1), 4),
        "press_frac": round(float(pf), 3),
        "n_contacts": len(cons),
        "links": links,
        "fingers": fingers,
        "total_force_N": total_force,
        "issues": issues,
    }


def check_contact(
    contacts: Iterable[Any],
    *,
    min_contacts: int = 2,
    min_links: int = 2,
    required_links: Iterable[str] = (),
) -> dict[str, Any]:
    """Check minimum contact count, distinct links, and required links."""
    cons, bad_issues = _partition_contacts(contacts)
    links = sorted({c["link"] for c in cons})
    missing = [rk for rk in required_links if rk not in links]
    issues = list(bad_issues)
    if len(cons) < int(min_contacts):
        issues.append(f"contact count {len(cons)} < {min_contacts}")
    if len(links) < int(min_links):
        issues.append(f"distinct contact links {len(links)} < {min_links}")
    if missing:
        issues.append(f"missing required contact links: {missing}")
    return {
        "ok": not issues,
        "n_contacts": len(cons),
        "links": links,
        "missing_links": missing,
        "issues": issues,
    }


def check_contact_force(
    contacts: Iterable[Any],
    *,
    min_force_N: float = 0.1,
    max_force_N: float = 100.0,
    max_press_frac: float = 0.85,
) -> dict[str, Any]:
    """Check net/per-link contact normal forces and press fraction."""
    cons, bad_issues = _partition_contacts(contacts)
    total = sum(float(c["force"]) for c in cons)
    pf = press_fraction(cons)
    issues = list(bad_issues)
    if not cons:
        issues.append("no active contacts")
    if total < float(min_force_N):
        issues.append(f"total contact force {total:.2f} N < {min_force_N:g} N")
    if total > float(max_force_N):
        issues.append(f"total contact force {total:.2f} N > {max_force_N:g} N")
    if pf > float(max_press_frac) and cons:
        issues.append(f"press_frac {pf:.2f} > {max_press_frac:g}")
    return {
        "ok": not issues,
        "total_force_N": round(total, 3),
        "press_frac": round(pf, 3),
        "n_contacts": len(cons),
        "issues": issues,
    }


@dataclass(frozen=True)
class DexAgentGraspPrior:
    """Normalized grasp prior ready for CPU verification or affordance export."""

    side: str
    pos: tuple[float, float, float]
    euler: tuple[float, float, float]
    finger_targets: dict[str, float]
    finger_targets_squeezed: dict[str, float]
    grip_fingers: tuple[str, ...]
    source: str
    grasp_error: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_affordance_dict(
        self,
        spec: DexHandSpec,
        *,
        grasp_type: str = "power_cylindrical",
        score: float = 0.8,
        verified: bool = False,
        width: float = 0.06,
        part_tag: str = "body",
        preshape_qpos: Sequence[float] | Mapping[str, float] | None = None,
        open_frac: float = 0.55,
    ) -> dict[str, Any]:
        """Serialize into canonical OpenFlywheel dexhand affordance schema."""
        joints, lowers, uppers = spec.load_joint_limits(self.side)
        q_grasp = [
            round(float(np.clip(self.finger_targets.get(j, 0.0), lo, hi)), 4)
            for j, lo, hi in zip(joints, lowers, uppers)
        ]
        q_target = [
            round(
                float(np.clip(self.finger_targets_squeezed.get(j, self.finger_targets.get(j, 0.0)), lo, hi)),
                4,
            )
            for j, lo, hi in zip(joints, lowers, uppers)
        ]
        if preshape_qpos is not None:
            if isinstance(preshape_qpos, Mapping):
                q_pre = [
                    round(float(np.clip(preshape_qpos.get(j, 0.0), lo, hi)), 4)
                    for j, lo, hi in zip(joints, lowers, uppers)
                ]
            else:
                arr_pre = np.asarray(preshape_qpos, dtype=np.float64).reshape(spec.dof)
                q_pre = [round(float(np.clip(v, lo, hi)), 4) for v, lo, hi in zip(arr_pre, lowers, uppers)]
        else:
            rig = HandRig(spec=spec, side=self.side)
            seed_targets = self.finger_targets if self.finger_targets else rig.finger_targets(0.5)
            opened = open_targets(rig, seed_targets, frac=float(open_frac))
            q_pre = [round(float(np.clip(opened.get(j, 0.0), lo, hi)), 4) for j, lo, hi in zip(joints, lowers, uppers)]

        R_w = euler_to_mat(self.euler)
        w_pos = np.asarray(self.pos, dtype=np.float64).reshape(3)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_w
        T[:3, 3] = w_pos
        q_w_xyzw = Rotation.from_matrix(R_w).as_quat()
        w_quat_wxyz = [round(float(v), 5) for v in (q_w_xyzw[3], q_w_xyzw[0], q_w_xyzw[1], q_w_xyzw[2])]

        m_side = spec.hand_mirror_matrix() if self.side == "right" else np.eye(3, dtype=np.float64)
        palm_pt = m_side @ np.asarray(spec.palm_surface_point, dtype=np.float64)
        palm_n = m_side @ np.asarray(spec.palm_normal_axis, dtype=np.float64)
        palm_f = m_side @ np.asarray(spec.palm_fingers_axis, dtype=np.float64)
        app_w = R_w @ (palm_n / max(float(np.linalg.norm(palm_n)), 1e-12))
        cls_raw = R_w @ (palm_f / max(float(np.linalg.norm(palm_f)), 1e-12))
        cls_orth = cls_raw - float(np.dot(cls_raw, app_w)) * app_w
        cls_w = cls_orth / max(float(np.linalg.norm(cls_orth)), 1e-12)
        thm_w = np.cross(app_w, cls_w)
        thm_w = thm_w / max(float(np.linalg.norm(thm_w)), 1e-12)
        R_sem = np.column_stack([app_w, cls_w, thm_w])
        q_sem_xyzw = Rotation.from_matrix(R_sem).as_quat()
        sem_quat_wxyz = [round(float(v), 5) for v in (q_sem_xyzw[3], q_sem_xyzw[0], q_sem_xyzw[1], q_sem_xyzw[2])]

        w_val = float(width)
        if not np.isfinite(w_val) or w_val <= 0.0:
            raise ValueError(f"width must be positive finite, got {width!r}")
        tag_str = str(part_tag).strip() or "body"
        anchor_pos = w_pos + R_w @ palm_pt + (0.5 * w_val) * app_w

        cf_dedup: list[str] = []
        valid_f = set(spec.fingers)
        for f in self.grip_fingers:
            if f in valid_f and f not in cf_dedup:
                cf_dedup.append(f)
        if not cf_dedup:
            cf_dedup = [f for f in ("thumb", "index", "middle") if f in valid_f] or list(spec.fingers)

        return {
            "hand_type": spec.name,
            "hand_side": self.side,
            "ee_frame": spec.ee_frame(self.side),
            "grasp_type": grasp_type,
            "position": [round(float(v), 5) for v in anchor_pos],
            "quaternion_wxyz": sem_quat_wxyz,
            "wrist_position": [round(float(v), 5) for v in w_pos],
            "wrist_quaternion_wxyz": w_quat_wxyz,
            "approach_dir": [round(float(v), 5) for v in app_w],
            "closing_axis": [round(float(v), 5) for v in cls_w],
            "thumb_dir": [round(float(v), 5) for v in thm_w],
            "width": round(w_val, 5),
            "part_tag": tag_str,
            "tag_source": "geometry",
            "ee_pose": T.tolist(),
            "preshape_qpos": q_pre,
            "target_qpos": q_target,
            "qpos_pre": list(q_pre),
            "qpos_grasp": q_grasp,
            "qpos_squeeze": list(q_target),
            "contact_fingers": cf_dedup,
            "grip_fingers": list(cf_dedup),
            "close_schedule": {
                "thumb_first_joints": int(spec.thumb_joint_count),
                "thumb_lead_ratio": float(spec.power_cylindrical.thumb_lead_ratio),
            },
            "score": float(score),
            "verified": bool(verified),
            "source": self.source,
        }


def joint_sign_from_urdf(
    urdf_path_or_root: str | Path | ET.Element,
    joint_prefix: str,
    rig: HandRig,
) -> float:
    """Return +1.0 when URDF joint limits align with ``rig.finger_range``, -1.0 when mirrored."""
    root = (
        urdf_path_or_root if isinstance(urdf_path_or_root, ET.Element) else ET.parse(Path(urdf_path_or_root)).getroot()
    )
    votes: list[float] = []
    for j_el in root.iter("joint"):
        lim = j_el.find("limit")
        if lim is None:
            continue
        name = j_el.attrib.get("name", "")
        short = name[len(joint_prefix) :] if joint_prefix and name.startswith(joint_prefix) else name
        full = rig.short_to_full.get(short)
        if full is None or full not in rig.finger_range:
            continue
        lo_u, hi_u = float(lim.attrib.get("lower", 0.0)), float(lim.attrib.get("upper", 0.0))
        lo, hi = rig.finger_range[full]
        if abs(hi - lo) < 1e-6 or abs(lo + hi) < 0.05:
            continue
        same = abs(lo_u - lo) + abs(hi_u - hi)
        mirror = abs(lo_u + hi) + abs(hi_u + lo)
        votes.append(1.0 if same <= mirror else -1.0)
    return 1.0 if not votes or sum(votes) >= 0.0 else -1.0


def adapt_bodex_prior(
    npz_or_dict: str | Path | Mapping[str, Any],
    rig: HandRig,
    *,
    T_settled: np.ndarray | None = None,
    top_k: int = 8,
    joint_prefix: str = "",
    base_body: str = "hand_C_MC",
    joint_sign: float | str = "auto",
) -> list[DexAgentGraspPrior]:
    """Convert BODex ``.npz`` / dict outputs into ``DexAgentGraspPrior`` candidates."""
    data = np.load(str(npz_or_dict), allow_pickle=True) if isinstance(npz_or_dict, str | Path) else npz_or_dict
    ge = np.asarray(data["grasp_error"], dtype=np.float64)
    joint_names = [str(x) for x in data["joint_names"]]
    base_pose_rel = np.asarray(data["base_pose_rel"], dtype=np.float64)
    joints_arr = np.asarray(data["joints"], dtype=np.float64)

    T_set = np.eye(4, dtype=np.float64) if T_settled is None else np.asarray(T_settled, dtype=np.float64)
    rest_tf = rig.link_transforms()
    palm_key = next((lk for lk in rest_tf if lk.endswith(base_body)), rig.palm_link)
    T_wp = rest_tf.get(palm_key, np.eye(4, dtype=np.float64))
    T_wp_inv = np.linalg.inv(T_wp)

    sign = joint_sign_from_urdf(rig.kin.urdf_root, joint_prefix, rig) if joint_sign == "auto" else float(joint_sign)
    n_stage = base_pose_rel.shape[1]
    g_stage = 1 if n_stage >= 3 else n_stage - 1

    def _extract_targets(si: int, stage: int) -> dict[str, float]:
        out: dict[str, float] = {}
        for jn, val in zip(joint_names, joints_arr[si, stage]):
            short = jn[len(joint_prefix) :] if joint_prefix and jn.startswith(joint_prefix) else jn
            full = rig.short_to_full.get(short)
            if full is not None and full in rig.finger_range:
                lo, hi = rig.finger_range[full]
                out[full] = float(np.clip(sign * float(val), min(lo, hi), max(lo, hi)))
        return rig.normalize_qpos(out)

    cands: list[DexAgentGraspPrior] = []
    for si in np.argsort(ge)[: int(top_k)]:
        si_int = int(si)
        T_palm = T_set @ base_pose_rel[si_int, g_stage]
        T_wrist = T_palm @ T_wp_inv
        ft = _extract_targets(si_int, g_stage)
        sq = _extract_targets(si_int, n_stage - 1)
        euler = tuple(float(v) for v in mat_to_euler(T_wrist[:3, :3]))
        pos = tuple(float(v) for v in T_wrist[:3, 3])
        cands.append(
            DexAgentGraspPrior(
                side=rig.side,
                pos=pos,
                euler=euler,
                finger_targets=ft,
                finger_targets_squeezed=sq,
                grip_fingers=tuple(rig.pad_links.keys()),
                source="bodex",
                grasp_error=float(ge[si_int]),
                meta={"seed": si_int, "joint_sign": sign},
            )
        )
    return cands


def adapt_dexgraspnet_prior(
    grasps_or_json: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any],
    rig: HandRig,
    *,
    T_obj: np.ndarray | None = None,
    obj_center: Sequence[float] | None = None,
    min_wrist_z: float = 0.01,
    top_k: int = 8,
) -> list[DexAgentGraspPrior]:
    """Convert DexGraspNet grasp dicts/JSON into ``DexAgentGraspPrior`` candidates."""
    if isinstance(grasps_or_json, str | Path):
        raw = json.loads(Path(grasps_or_json).read_text(encoding="utf-8"))
    else:
        raw = grasps_or_json
    grasps = list(raw["grasps"] if isinstance(raw, Mapping) else raw)
    grasps.sort(key=lambda g: float(g.get("energy", 0.0)))

    T_o = np.eye(4, dtype=np.float64) if T_obj is None else np.asarray(T_obj, dtype=np.float64)
    p_obj, R_obj = T_o[:3, 3], T_o[:3, :3]
    centre = np.zeros(3, dtype=np.float64) if obj_center is None else np.asarray(obj_center, dtype=np.float64)
    rest_tf = rig.link_transforms()
    T_palm0 = rest_tf.get(rig.palm_link, np.eye(4, dtype=np.float64))
    p_palm0, R_palm0 = T_palm0[:3, 3], T_palm0[:3, :3]

    passing = [
        g
        for g in grasps
        if float(g.get("E_fc", 0.0)) < 0.3 and float(g.get("E_dis", 0.0)) < 0.005 and float(g.get("E_pen", 0.0)) < 0.001
    ]
    cands: list[DexAgentGraspPrior] = []
    for g in passing or grasps:
        if len(cands) >= int(top_k):
            break
        t = np.asarray(g["translation"], dtype=np.float64)
        Rr = np.asarray(g["rotation"], dtype=np.float64)
        p_root = p_obj + R_obj @ (centre + t)
        R_root = R_obj @ Rr
        R_w = R_root @ R_palm0.T
        p_w = p_root - R_w @ p_palm0
        if float(p_w[2]) < float(min_wrist_z):
            continue
        q_raw = g.get("qpos") or {}
        closed = rig.normalize_qpos(q_raw)
        squeezed = press_targets(rig, closed, FINGERS, depth_rad=0.15)
        cands.append(
            DexAgentGraspPrior(
                side=rig.side,
                pos=tuple(float(v) for v in p_w),
                euler=tuple(float(v) for v in mat_to_euler(R_w)),
                finger_targets=closed,
                finger_targets_squeezed=squeezed,
                grip_fingers=tuple(rig.pad_links.keys()),
                source="dexgraspnet",
                grasp_error=float(g.get("energy", 0.0)),
                meta={k: float(g[k]) for k in ("energy", "E_fc", "E_dis", "E_pen") if k in g},
            )
        )
    return cands


def _anatomical_frame(kp: Mapping[str, Any], side: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute anatomical hand frame (R [3,3], knuckle centroid [3]) from EgoDex/MANO keypoints."""
    wrist = np.asarray(kp["wrist"], dtype=np.float64)
    base = {f: np.asarray(kp[f], dtype=np.float64)[0] for f in ("index", "middle", "ring", "pinky")}
    center = np.mean([base[f] for f in base], axis=0)
    z = base["middle"] - wrist
    nz = float(np.linalg.norm(z))
    if nz < 1e-6:
        raise ValueError("Degenerate video keypoints: wrist and middle knuckle coincide")
    z /= nz
    across = base["index"] - base["pinky"]
    y = across if side == "right" else -across
    y = y - z * float(z @ y)
    ny = float(np.linalg.norm(y))
    if ny < 1e-6:
        raise ValueError("Degenerate video keypoints: knuckles collinear with wrist")
    y /= ny
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1), center


def adapt_video_prior(
    keypoints: Mapping[str, Any],
    rig: HandRig,
    *,
    T_world_cam: np.ndarray | None = None,
    grip: float = 0.55,
) -> DexAgentGraspPrior:
    """Map EgoDex/ARKit or MANO hand keypoints to a robot ``DexAgentGraspPrior``."""
    R_cam, c_cam = _anatomical_frame(keypoints, rig.side)
    Tw = np.eye(4, dtype=np.float64) if T_world_cam is None else np.asarray(T_world_cam, dtype=np.float64)
    R_world = Tw[:3, :3] @ R_cam
    p_knuckle = Tw[:3, :3] @ c_cam + Tw[:3, 3]

    # Offset back from knuckle centroid to robot EE frame
    rest_tf = rig.link_transforms()
    palm_pt = rest_tf.get(rig.palm_link, np.eye(4, dtype=np.float64))[:3, 3]
    p_wrist = p_knuckle - R_world @ (palm_pt + np.array([0.0, 0.0, 0.04], dtype=np.float64))
    ft = rig.finger_targets(grip)
    sq = press_targets(rig, ft, FINGERS, depth_rad=0.2)
    return DexAgentGraspPrior(
        side=rig.side,
        pos=tuple(float(v) for v in p_wrist),
        euler=tuple(float(v) for v in mat_to_euler(R_world)),
        finger_targets=ft,
        finger_targets_squeezed=sq,
        grip_fingers=tuple(rig.pad_links.keys()),
        source="video_prior",
        grasp_error=0.0,
    )


__all__ = [
    "FINGERS",
    "HAND_PAIR_FRICTION",
    "HOLD_NEED_OK_N",
    "IDLE_SPREAD_RAD",
    "ONE_SIDED_PRESS_M",
    "OPPOSITION_MIN_DEG",
    "PEN_OK_M",
    "PRESS_DEPTH_RAD",
    "SHARPA_FLANGE_TO_PALM_Z_M",
    "SHARPA_HULL_DISCREPANCY_MM",
    "SHARPA_HULL_LINKS",
    "TIP_STANDOFF_M",
    "WRIST",
    "DexAgentGraspPrior",
    "HandRig",
    "_hold_lp",
    "adapt_bodex_prior",
    "adapt_dexgraspnet_prior",
    "adapt_video_prior",
    "approach_open_targets",
    "check_contact",
    "check_contact_force",
    "check_palm_thumb_hull_clearance",
    "check_penetration",
    "cinch_fingers",
    "deepest_overlap",
    "euler_to_mat",
    "executor_clamp",
    "finger_of_joint",
    "force_closure_check",
    "friction_cone_edges",
    "grasp_opposition_test",
    "grip_hold_quality",
    "hand_self_overlap",
    "joint_role",
    "joint_sign_from_urdf",
    "mat_to_euler",
    "nearest_euler_branch",
    "open_targets",
    "pad_shift_world",
    "press_fraction",
    "press_targets",
    "q1_metric",
    "spread_idle_fingers",
    "static_grip",
]
