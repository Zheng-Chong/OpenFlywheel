"""Stage 1 offline Wuji Hand 2.1 (20-DoF) affordance annotator (CPU-only).

Generates 20-DoF Wuji Hand 2.1 grasp candidates in the canonical object local frame
(`scale_ref = 1.0`, `l_mount`) and validates them against:
  - `real2sim/robot/g1d_wuji_hand2_1/model_contract.json` joint limits
  - `|MCP_ABD| <= 0.04 rad` inter-finger collision safety window
  - URDF FK 18-capsule (mount + palm + 15 phalanges) zero-penetration & tabletop clearance
  - Bucketed pose NMS across 4 task-oriented grasp primitives:
      1. `power_cylindrical` (side wrap, `thumb_first_joints=4`)
      2. `power_spherical`   (top/oblique 5-finger dome wrap)
      3. `tripod_pinch`      (wide-opening >= 80 mm pad clearance, ring/pinky tucked)
      4. `handle_hook`       (handle/loop hook wrap for mugs/baskets)

Also provides deterministic left -> right hand mirroring locked to < 1 mm FK error
against `real2sim/robot/g1d_wuji_hand2_1/robot.urdf`.

CLI usage:
    python scripts/objects/affordance_wuji.py annotate path/to/object.obj -o affordance.json
    python scripts/objects/affordance_wuji.py annotate path/to/object.obj -o affordance.json --merge
    python scripts/objects/affordance_wuji.py verify-pinch
    python scripts/objects/affordance_wuji.py inspect affordance.json --validate
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dexhands import kinematics as dex_kin  # noqa: E402
from scripts.objects import affordance as aff, affordance_dexhand as dex_aff  # noqa: E402
from scripts.objects.dexhand_spec import get_dexhand_spec  # noqa: E402

WUJI_GRIPPER_KEY = "wuji_hand2_1"
WUJI_URDF_PATH = ROOT / "real2sim" / "robot" / "g1d_wuji_hand2_1" / "robot.urdf"
WUJI_CONTRACT_PATH = aff.WUJI_HAND2_1_CONTRACT_PATH

WUJI_DOF = aff.WUJI_HAND2_1_DOF
MCP_ABD_INDICES = aff.WUJI_HAND2_1_MCP_ABD_INDICES  # (5, 9, 13, 17)
MCP_ABD_SAFE_LIMIT = 0.04  # rad
THUMB_COUNT = 4
HEAVY_OBJECT_MASS_KG = 0.30

# Verified against real2sim/robot/g1d_wuji_hand2_1/robot.urdf FK (1.6 nm mirror error):
# right-hand joint axes in robot.urdf are already mirrored relative to r_mount,
# so q_right = +1.0 * q_left reproduces diag(1, -1, 1) Y-reflection.
RIGHT_JOINT_SIGNS = np.ones(WUJI_DOF, dtype=np.float64)
HAND_MIRROR_Y = np.diag([1.0, -1.0, 1.0])

# Distal pad centers & outward contact normals in each `l_*_distal` link frame
# (derived from real2sim/robot/g1d_wuji_hand2_1/meshes/left/*.STL).
THUMB_PAD_LOCAL = np.array([0.0, -0.009, -0.020], dtype=np.float64)
FINGER_PAD_LOCAL = np.array([0.0, -0.008, -0.017], dtype=np.float64)
PAD_NORMAL_LOCAL = np.array([0.0, -1.0, 0.0], dtype=np.float64)

_FINGER_DISTAL_SUFFIX: dict[str, str] = {
    "thumb": "thumb_distal",
    "index": "index_finger_distal",
    "middle": "middle_finger_distal",
    "ring": "ring_finger_distal",
    "pinky": "pinky_distal",
}

# Ring & pinky tucked pose used during tripod_pinch to clear tabletop & object body.
_TUCK_FINGER = (1.35, 0.0, 1.65, 1.25)

# FK-optimized wide-opening tripod_pinch template (|MCP_ABD| <= 0.04 rad):
#   - Open pad-to-pad clearance: ~91.3 mm (>= 80 mm)
#   - Closed pad-to-pad gap:     ~2.8 mm (monotonic interpolation 2.8..91.3 mm)
#   - Monotonic positive closing on all flexion joints (no DIP reverse-extension)
TRIPOD_PINCH_CLOSED_Q = np.array(
    [
        1.291,
        -0.4531,
        -0.3,
        -0.3,
        1.3543,
        -0.04,
        0.0,
        0.45,
        1.3546,
        0.04,
        0.0,
        0.45,
        *_TUCK_FINGER,
        *_TUCK_FINGER,
    ],
    dtype=np.float64,
)
TRIPOD_PINCH_OPEN_Q = np.array(
    [
        1.0936,
        -0.7684,
        -0.6,
        -0.3894,
        1.0043,
        0.04,
        0.0,
        0.0,
        1.0046,
        -0.04,
        0.0,
        0.0,
        *_TUCK_FINGER,
        *_TUCK_FINGER,
    ],
    dtype=np.float64,
)

# Canonical l_mount geometric anchors (matching cup_grasp_demo.py:WUJI).
PALM_FINGERS_AXIS = np.array([0.0, 0.0, -1.0], dtype=np.float64)
PALM_NORMAL_AXIS = np.array([0.0, -1.0, 0.0], dtype=np.float64)
PALM_THUMB_AXIS = np.array([1.0, 0.0, 0.0], dtype=np.float64)
PALM_SURFACE_POINT = np.array([0.0, -0.015, -0.105], dtype=np.float64)

# Link-local capsule segments (p0, p1, radius) derived from Wuji Hand 2.1 collision STLs.
_CAPSULE_SPECS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float, bool], ...] = (
    # (link_suffix, p0, p1, radius, is_palm_or_wrist)
    ("mount", (0.0, 0.0, -0.004), (0.0, 0.0, -0.032), 0.024, True),
    ("wrist", (-0.022, 0.0, -0.015), (-0.022, 0.0, -0.068), 0.018, True),
    ("wrist", (0.016, 0.0, -0.015), (0.016, 0.0, -0.068), 0.018, True),
    ("thumb_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.034), 0.010, False),
    ("thumb_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.035), 0.009, False),
    ("thumb_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.025), 0.009, False),
    ("index_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.038), 0.008, False),
    ("index_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.030), 0.0075, False),
    ("index_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
    ("middle_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.038), 0.008, False),
    ("middle_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.030), 0.0075, False),
    ("middle_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
    ("ring_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.038), 0.008, False),
    ("ring_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.030), 0.0075, False),
    ("ring_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
    ("pinky_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.034), 0.008, False),
    ("pinky_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.028), 0.0075, False),
    ("pinky_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
)

_PALM_CAPSULE_COUNT = sum(1 for spec in _CAPSULE_SPECS if spec[4])


@dataclass(frozen=True)
class _CompiledJoint:
    parent: str
    child: str
    origin: np.ndarray
    kind: str
    axis: np.ndarray
    q_idx: int | None


class WujiHandKinematics:
    """Fast pre-compiled CPU URDF forward kinematics for Wuji Hand 2.1 left & right hands."""

    def __init__(
        self,
        urdf_path: Path | None = None,
        contract_path: Path | None = None,
    ) -> None:
        self.urdf_path = Path(urdf_path) if urdf_path is not None else WUJI_URDF_PATH
        self.contract_path = Path(contract_path) if contract_path is not None else WUJI_CONTRACT_PATH
        self.spec = get_dexhand_spec(WUJI_GRIPPER_KEY)
        self._root = ET.parse(self.urdf_path).getroot()

        self.joints: dict[str, tuple[str, ...]] = {}
        self.lower: dict[str, np.ndarray] = {}
        self.upper: dict[str, np.ndarray] = {}
        self._chains: dict[str, list[_CompiledJoint]] = {}

        for side, prefix in (("left", "l_"), ("right", "r_")):
            names, lo, hi = aff.load_wuji_hand2_1_joint_limits(side=side, contract_path=self.contract_path)
            self.joints[side] = names
            self.lower[side] = np.asarray(lo, dtype=np.float64)
            self.upper[side] = np.asarray(hi, dtype=np.float64)
            self._chains[side] = self._compile_subtree(f"{prefix}mount", names)

        tf_l0 = self.fk(side="left")
        tf_r0 = self.fk(side="right")
        self._right_link_mirror: dict[str, np.ndarray] = {}
        for suffix, *_ in _CAPSULE_SPECS:
            if suffix in self._right_link_mirror:
                continue
            Rl = tf_l0[f"l_{suffix}"][:3, :3]
            Rr = tf_r0[f"r_{suffix}"][:3, :3]
            D = Rl.T @ HAND_MIRROR_Y @ Rr
            self._right_link_mirror[suffix] = np.sign(np.diag(D)).astype(np.float64)

        self._tripod_geom: dex_aff.TripodPinchGeometry | None = None

    def _compile_subtree(self, root_link: str, joint_names: tuple[str, ...]) -> list[_CompiledJoint]:
        name_to_idx = {n: i for i, n in enumerate(joint_names)}
        by_parent: dict[str, list[ET.Element]] = {}
        for j in self._root.findall("joint"):
            parent = j.find("parent").get("link")
            by_parent.setdefault(parent, []).append(j)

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
                chain.append(
                    _CompiledJoint(
                        parent=cur,
                        child=child,
                        origin=dex_kin.origin_transform(j.find("origin")),
                        kind=kind,
                        axis=axis,
                        q_idx=name_to_idx.get(j.get("name")),
                    )
                )
                queue.append(child)
        return chain

    def clip_qpos(
        self,
        qpos: np.ndarray | list[float],
        *,
        side: str = "left",
        enforce_mcp_abd: bool = True,
        enforce_mcp_aa: bool | None = None,
    ) -> np.ndarray:
        """Clip 20-DoF joint vector to model_contract.json limits (and optional |MCP_ABD| <= 0.04)."""
        if enforce_mcp_aa is not None:
            enforce_mcp_abd = bool(enforce_mcp_aa)
        q = np.asarray(qpos, dtype=np.float64).copy()
        if q.shape != (WUJI_DOF,):
            raise ValueError(f"Expected qpos shape ({WUJI_DOF},), got {q.shape}")
        q = np.clip(q, self.lower[side], self.upper[side])
        if enforce_mcp_abd:
            for idx in MCP_ABD_INDICES:
                q[idx] = float(np.clip(q[idx], -MCP_ABD_SAFE_LIMIT, MCP_ABD_SAFE_LIMIT))
        return q

    def fk(self, qpos: np.ndarray | list[float] | None = None, *, side: str = "left") -> dict[str, np.ndarray]:
        """Compute 4x4 link transforms relative to `l_mount` / `r_mount`."""
        q = np.zeros(WUJI_DOF, dtype=np.float64) if qpos is None else np.asarray(qpos, dtype=np.float64)
        prefix = "l_" if side == "left" else "r_"
        mount = f"{prefix}mount"
        transforms: dict[str, np.ndarray] = {mount: np.eye(4, dtype=np.float64)}
        for step in self._chains[side]:
            T_parent = transforms[step.parent]
            if step.kind == "fixed" or step.q_idx is None:
                transforms[step.child] = T_parent @ step.origin
            else:
                angle = float(q[step.q_idx])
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

    def distal_pads(
        self, qpos: np.ndarray | list[float], *, side: str = "left"
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return `{finger: (pad_pos, pad_normal)}` in `l_mount` / `r_mount` frame."""
        tf = self.fk(qpos, side=side)
        prefix = "l_" if side == "left" else "r_"
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for finger, suffix in _FINGER_DISTAL_SUFFIX.items():
            T = tf[f"{prefix}{suffix}"]
            local_p = THUMB_PAD_LOCAL if finger == "thumb" else FINGER_PAD_LOCAL
            local_n = PAD_NORMAL_LOCAL
            if side == "right":
                mirror = self._right_link_mirror[suffix]
                local_p = local_p * mirror
                local_n = local_n * mirror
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
        """Return `(p0s, p1s, radii)` of 18 hand capsules in `l_mount` / `r_mount` frame."""
        tf = self.fk(qpos, side=side)
        prefix = "l_" if side == "left" else "r_"
        n = len(_CAPSULE_SPECS)
        p0s = np.empty((n, 3), dtype=np.float64)
        p1s = np.empty((n, 3), dtype=np.float64)
        radii = np.empty(n, dtype=np.float64)
        is_right = side == "right"
        for i, (suffix, a_loc, b_loc, r, _is_palm) in enumerate(_CAPSULE_SPECS):
            T = tf[f"{prefix}{suffix}"]
            a = np.asarray(a_loc, dtype=np.float64)
            b = np.asarray(b_loc, dtype=np.float64)
            if is_right:
                mirror = self._right_link_mirror[suffix]
                a = a * mirror
                b = b * mirror
            p0s[i] = T[:3, :3] @ a + T[:3, 3]
            p1s[i] = T[:3, :3] @ b + T[:3, 3]
            radii[i] = r
        return p0s, p1s, radii

    def tripod_pinch_geometry(self) -> dex_aff.TripodPinchGeometry:
        """Return cached FK-derived geometry for the wide-opening Wuji Hand 2.1 tripod_pinch template."""
        if self._tripod_geom is not None:
            return self._tripod_geom
        q_closed = self.clip_qpos(TRIPOD_PINCH_CLOSED_Q, side="left", enforce_mcp_abd=True)
        q_open = self.clip_qpos(TRIPOD_PINCH_OPEN_Q, side="left", enforce_mcp_abd=True)

        pads_c = self.distal_pads(q_closed, side="left")
        p_th_c, n_th_c = pads_c["thumb"]
        p_f_c = 0.5 * (pads_c["index"][0] + pads_c["middle"][0])
        n_f_c = 0.5 * (pads_c["index"][1] + pads_c["middle"][1])
        pinch_center = 0.5 * (p_th_c + p_f_c)

        closing_axis = n_th_c - n_f_c
        closing_axis = closing_axis / max(float(np.linalg.norm(closing_axis)), 1e-12)

        raw_app = pinch_center - np.array([0.0, -0.02, -0.04], dtype=np.float64)
        raw_app = raw_app - float(np.dot(raw_app, closing_axis)) * closing_axis
        approach_dir = raw_app / max(float(np.linalg.norm(raw_app)), 1e-12)
        thumb_dir = np.cross(approach_dir, closing_axis)
        thumb_dir = thumb_dir / max(float(np.linalg.norm(thumb_dir)), 1e-12)

        pads_o = self.distal_pads(q_open, side="left")
        p_th_o = pads_o["thumb"][0]
        p_ix_o = pads_o["index"][0]
        p_mi_o = pads_o["middle"][0]
        open_clear = float(min(np.linalg.norm(p_th_o - p_ix_o), np.linalg.norm(p_th_o - p_mi_o)))
        closed_gap = float(
            min(np.linalg.norm(p_th_c - pads_c["index"][0]), np.linalg.norm(p_th_c - pads_c["middle"][0]))
        )

        tf_o = self.fk(q_open, side="left")
        mid_o = 0.5 * (p_th_o + 0.5 * (p_ix_o + p_mi_o))
        mp_clear = float(
            min(
                np.linalg.norm(tf_o["l_index_finger_middle"][:3, 3] - mid_o),
                np.linalg.norm(tf_o["l_middle_finger_middle"][:3, 3] - mid_o),
            )
        )

        self._tripod_geom = dex_aff.TripodPinchGeometry(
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


_DEFAULT_KIN: WujiHandKinematics | None = None


def get_wuji_kinematics() -> WujiHandKinematics:
    """Return a lazily initialized singleton WujiHandKinematics instance."""
    global _DEFAULT_KIN
    if _DEFAULT_KIN is None:
        _DEFAULT_KIN = WujiHandKinematics()
    return _DEFAULT_KIN


def _rot_to_quat_wxyz(rot_mat: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(rot_mat).as_quat()
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


def _quat_wxyz_to_rot(q_wxyz: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def mirror_grasp_left_to_right(
    grasp_left: dict[str, Any],
    *,
    kin: WujiHandKinematics | None = None,
    mirror_normal: np.ndarray | list[float] | None = None,
    mirror_origin: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    """Deterministically mirror a canonical left-hand Wuji Hand 2.1 grasp to the right hand.

    Reflects across the plane through `mirror_origin` (default `grasp_left['position']`) with
    unit normal `u` = `approach_dir` for side grasps (`power_cylindrical`/`handle_hook`) or
    `closing_axis` for top-down grasps (`tripod_pinch`/`power_spherical`), preserving downward
    approach direction and exact URDF FK mirror symmetry (`< 0.01 mm` error).
    """
    kin = kin or get_wuji_kinematics()
    out = json.loads(json.dumps(grasp_left))
    out["hand_side"] = "right"
    out["ee_frame"] = "r_mount"

    pos_l = np.asarray(grasp_left["position"], dtype=np.float64)
    c = pos_l if mirror_origin is None else np.asarray(mirror_origin, dtype=np.float64)
    if mirror_normal is None:
        gtype = str(grasp_left.get("grasp_type", ""))
        default_key = "approach_dir" if gtype in ("power_cylindrical", "handle_hook") else "closing_axis"
        u = np.asarray(grasp_left[default_key], dtype=np.float64)
    else:
        u = np.asarray(mirror_normal, dtype=np.float64)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-12:
        raise ValueError("mirror_normal must be non-zero")
    u = u / u_norm
    M_obj = np.eye(3, dtype=np.float64) - 2.0 * np.outer(u, u)

    pos_r = c + M_obj @ (pos_l - c)
    w_pos_l = np.asarray(grasp_left["wrist_position"], dtype=np.float64)
    w_pos_r = c + M_obj @ (w_pos_l - c)

    w_rot_l = _quat_wxyz_to_rot(grasp_left["wrist_quaternion_wxyz"])
    w_rot_r = M_obj @ w_rot_l @ HAND_MIRROR_Y
    U, _, Vt = np.linalg.svd(w_rot_r)
    w_rot_r = U @ Vt
    if float(np.linalg.det(w_rot_r)) < 0.0:
        U[:, -1] *= -1.0
        w_rot_r = U @ Vt

    R_sem_l = _quat_wxyz_to_rot(grasp_left["quaternion_wxyz"])
    R_sem_r = M_obj @ R_sem_l @ HAND_MIRROR_Y
    Us, _, Vts = np.linalg.svd(R_sem_r)
    R_sem_r = Us @ Vts
    if float(np.linalg.det(R_sem_r)) < 0.0:
        Us[:, -1] *= -1.0
        R_sem_r = Us @ Vts
    app_r = R_sem_r[:, 0]
    cls_r = R_sem_r[:, 1]
    thm_r = R_sem_r[:, 2]

    q_pre_src = grasp_left["qpos_pre"] if "qpos_pre" in grasp_left else grasp_left["preshape_qpos"]
    q_tgt_src = grasp_left["qpos_squeeze"] if "qpos_squeeze" in grasp_left else grasp_left["target_qpos"]
    q_pre_r = kin.clip_qpos(
        RIGHT_JOINT_SIGNS * np.asarray(q_pre_src, dtype=np.float64),
        side="right",
        enforce_mcp_abd=True,
    )
    q_tgt_r = kin.clip_qpos(
        RIGHT_JOINT_SIGNS * np.asarray(q_tgt_src, dtype=np.float64),
        side="right",
        enforce_mcp_abd=True,
    )
    q_pre_list = [round(float(v), 4) for v in q_pre_r]
    q_tgt_list = [round(float(v), 4) for v in q_tgt_r]

    out["position"] = [round(float(v), 5) for v in pos_r]
    out["quaternion_wxyz"] = [round(float(v), 5) for v in _rot_to_quat_wxyz(R_sem_r)]
    out["wrist_position"] = [round(float(v), 5) for v in w_pos_r]
    out["wrist_quaternion_wxyz"] = [round(float(v), 5) for v in _rot_to_quat_wxyz(w_rot_r)]
    out["approach_dir"] = [round(float(v), 5) for v in (app_r / max(float(np.linalg.norm(app_r)), 1e-12))]
    out["closing_axis"] = [round(float(v), 5) for v in (cls_r / max(float(np.linalg.norm(cls_r)), 1e-12))]
    out["thumb_dir"] = [round(float(v), 5) for v in (thm_r / max(float(np.linalg.norm(thm_r)), 1e-12))]
    if "preshape_qpos" in grasp_left or "qpos_pre" not in grasp_left:
        out["preshape_qpos"] = list(q_pre_list)
    if "target_qpos" in grasp_left or "qpos_squeeze" not in grasp_left:
        out["target_qpos"] = list(q_tgt_list)
    if "qpos_pre" in out:
        out["qpos_pre"] = list(q_pre_list)
    if "qpos_grasp" in out and out["qpos_grasp"] is not None:
        q_gr_r = kin.clip_qpos(
            RIGHT_JOINT_SIGNS * np.asarray(out["qpos_grasp"], dtype=np.float64),
            side="right",
            enforce_mcp_abd=True,
        )
        out["qpos_grasp"] = [round(float(v), 4) for v in q_gr_r]
    if "qpos_squeeze" in out:
        out["qpos_squeeze"] = list(q_tgt_list)
    if isinstance(out.get("contact_points_local"), list):
        out["contact_points_local"] = [
            [round(float(v), 5) for v in (c + M_obj @ (np.asarray(pt, dtype=np.float64) - c))]
            for pt in out["contact_points_local"]
        ]
    if isinstance(out.get("contact_normals_local"), list):
        out["contact_normals_local"] = [
            [round(float(v), 5) for v in (M_obj @ np.asarray(nrm, dtype=np.float64))]
            for nrm in out["contact_normals_local"]
        ]
    return out


# ---------------------------------------------------------------------------
# 20-DoF Synergy Presets
# ---------------------------------------------------------------------------


def power_cylindrical_qpos(radius_m: float, kin: WujiHandKinematics) -> tuple[np.ndarray, np.ndarray]:
    """Radius-adapted 20-DoF (preshape, target) for side cylindrical power wrap."""
    r = float(np.clip(radius_m, 0.018, 0.055))
    t = float(np.clip((0.055 - r) / (0.055 - 0.018), 0.0, 1.0))

    preshape = np.r_[[0.0, -1.45, 0.0, 0.0], [0.0, 0.0, 0.28, 0.18] * 4].astype(np.float64)
    th_flex = 0.08 + 0.16 * t
    th_mcp = 0.95 + 0.42 * t
    th_ip = 1.00 + 0.45 * t
    mcp = 0.85 + 0.45 * t
    pip = 1.05 + 0.55 * t
    dip = 0.78 + 0.40 * t
    target = np.r_[[th_flex, -1.45, th_mcp, th_ip], [mcp, 0.0, pip, dip] * 4].astype(np.float64)
    return (
        kin.clip_qpos(preshape, side="left", enforce_mcp_abd=True),
        kin.clip_qpos(target, side="left", enforce_mcp_abd=True),
    )


def power_spherical_qpos(radius_m: float, kin: WujiHandKinematics) -> tuple[np.ndarray, np.ndarray]:
    """Radius-adapted 20-DoF (preshape, target) for 5-finger spherical dome grasp (|MCP_ABD| <= 0.04)."""
    r = float(np.clip(radius_m, 0.020, 0.0525))
    t = float(np.clip((0.0525 - r) / (0.0525 - 0.020), 0.0, 1.0))
    aa = (-0.03, -0.01, 0.01, 0.03)
    preshape = np.array(
        [
            0.15,
            -1.20,
            0.10,
            0.10,
            0.15,
            aa[0],
            0.22,
            0.15,
            0.15,
            aa[1],
            0.22,
            0.15,
            0.15,
            aa[2],
            0.22,
            0.15,
            0.15,
            aa[3],
            0.22,
            0.15,
        ],
        dtype=np.float64,
    )
    mcp = 0.82 + 0.48 * t
    pip = 0.95 + 0.52 * t
    dip = 0.68 + 0.42 * t
    target = np.array(
        [
            0.25 + 0.25 * t,
            -1.20,
            0.85 + 0.40 * t,
            0.85 + 0.40 * t,
            mcp,
            aa[0],
            pip,
            dip,
            mcp,
            aa[1],
            pip,
            dip,
            mcp,
            aa[2],
            pip,
            dip,
            mcp,
            aa[3],
            pip,
            dip,
        ],
        dtype=np.float64,
    )
    return (
        kin.clip_qpos(preshape, side="left", enforce_mcp_abd=True),
        kin.clip_qpos(target, side="left", enforce_mcp_abd=True),
    )


def tripod_pinch_qpos(
    width_m: float,
    kin: WujiHandKinematics,
    *,
    clear_m: float = 0.022,
    squeeze_m: float = 0.008,
) -> tuple[np.ndarray, np.ndarray]:
    """Width-adapted 20-DoF (preshape, target) from the wide-opening tripod_pinch template."""
    geom = kin.tripod_pinch_geometry()
    span = max(geom.open_pad_clearance_m - geom.closed_pad_gap_m, 1e-3)
    w = float(np.clip(width_m, 0.008, 0.072))
    alpha_pre = float(np.clip((w + clear_m - geom.closed_pad_gap_m) / span, 0.18, 1.0))
    alpha_tgt = float(np.clip((w - squeeze_m - geom.closed_pad_gap_m) / span, 0.0, 0.92))
    q_pre = (1.0 - alpha_pre) * geom.closed_qpos + alpha_pre * geom.open_qpos
    q_tgt = (1.0 - alpha_tgt) * geom.closed_qpos + alpha_tgt * geom.open_qpos
    return (
        kin.clip_qpos(q_pre, side="left", enforce_mcp_abd=True),
        kin.clip_qpos(q_tgt, side="left", enforce_mcp_abd=True),
    )


def handle_hook_qpos(thickness_m: float, kin: WujiHandKinematics) -> tuple[np.ndarray, np.ndarray]:
    """20-DoF (preshape, target) for index+middle+ring handle hook + thumb brace."""
    w = float(np.clip(thickness_m, 0.012, 0.045))
    t = float(np.clip((0.045 - w) / (0.045 - 0.012), 0.0, 1.0))
    preshape = np.r_[[0.05, -1.35, 0.10, 0.10], [0.10, 0.0, 0.25, 0.15] * 3, _TUCK_FINGER].astype(np.float64)
    mcp = 0.95 + 0.35 * t
    pip = 1.20 + 0.38 * t
    dip = 0.85 + 0.32 * t
    target = np.r_[[0.22 + 0.18 * t, -1.35, 0.95 + 0.30 * t, 0.95 + 0.30 * t], [mcp, 0.0, pip, dip] * 3, _TUCK_FINGER]
    return (
        kin.clip_qpos(preshape, side="left", enforce_mcp_abd=True),
        kin.clip_qpos(target.astype(np.float64), side="left", enforce_mcp_abd=True),
    )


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
) -> dict[str, Any]:
    R_sem = np.column_stack([approach_dir, closing_axis, thumb_dir])
    if float(np.linalg.det(R_sem)) < 0.0:
        R_sem[:, 2] = -R_sem[:, 2]
        thumb_dir = R_sem[:, 2]
    return {
        "id": "",
        "hand_side": "left",
        "ee_frame": "l_mount",
        "grasp_type": grasp_type,
        "position": [round(float(v), 5) for v in position],
        "quaternion_wxyz": [round(float(v), 5) for v in _rot_to_quat_wxyz(R_sem)],
        "wrist_position": [round(float(v), 5) for v in wrist_pos],
        "wrist_quaternion_wxyz": [round(float(v), 5) for v in _rot_to_quat_wxyz(wrist_rot)],
        "approach_dir": [round(float(v), 5) for v in approach_dir],
        "closing_axis": [round(float(v), 5) for v in closing_axis],
        "thumb_dir": [round(float(v), 5) for v in thumb_dir],
        "width": round(float(width), 5),
        "preshape_qpos": [round(float(v), 4) for v in preshape_qpos],
        "target_qpos": [round(float(v), 4) for v in target_qpos],
        "close_schedule": {
            "thumb_first_joints": int(thumb_first_joints),
            "thumb_lead_ratio": round(float(thumb_lead_ratio), 3),
        },
        "contact_fingers": list(contact_fingers),
        "part_tag": part_tag,
        "tag_source": "geometry",
        "score": round(float(np.clip(score, 0.0, 1.0)), 4),
        "source": "dex_synergy_geom",
        "verified": False,
        "sim_score": None,
    }


def _generate_power_cylindrical(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: WujiHandKinematics,
    *,
    n_azimuths: int = 12,
) -> list[dict[str, Any]]:
    ext = bounds_max - bounds_min
    height = float(ext[2])
    if height < 0.050:
        return []
    support_z = float(bounds_min[2])

    z_lo = max(support_z + 0.036, support_z + 0.35 * height)
    z_hi = min(float(bounds_max[2]) - 0.026, support_z + 0.65 * height)
    if z_lo > z_hi:
        z_levels = [float(np.clip(support_z + 0.48 * height, support_z + 0.034, float(bounds_max[2]) - 0.020))]
    else:
        z_levels = list(np.linspace(z_lo, z_hi, 3))

    H_local = np.column_stack([PALM_FINGERS_AXIS, PALM_NORMAL_AXIS, PALM_THUMB_AXIS])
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
        if width < 0.036 or width > 0.110:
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

            W_target = np.column_stack([fingers_dir, palm_in, thumb_up])
            wrist_rot = W_target @ H_local.T
            reach_hand = PALM_SURFACE_POINT + (r_local + 0.001) * PALM_NORMAL_AXIS
            wrist_pos = pos - wrist_rot @ reach_hand

            ok, palm_clear, table_clear = dex_aff.check_hand_capsules_collision(
                pts, cap_p0, cap_p1, cap_r, wrist_pos, wrist_rot, support_z=support_z
            )
            if not ok:
                continue

            com_dist = float(np.linalg.norm(pos - com))
            com_score = math.exp(-((com_dist / max(float(np.linalg.norm(ext)), 0.05)) ** 2))
            clear_score = float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
            table_score = float(np.clip(table_clear / 0.03, 0.0, 1.0))
            width_opt = 1.0 - abs(width - 0.070) / 0.06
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
                    thumb_first_joints=THUMB_COUNT,
                    thumb_lead_ratio=0.35,
                    contact_fingers=["thumb", "index", "middle", "ring", "pinky"],
                    part_tag=part_tag,
                    score=score,
                )
            )
    return candidates


def _generate_power_spherical(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: WujiHandKinematics,
    *,
    n_azimuths: int = 8,
) -> list[dict[str, Any]]:
    ext = bounds_max - bounds_min
    support_z = float(bounds_min[2])
    xy_span = float(0.5 * (ext[0] + ext[1]))
    if xy_span < 0.042 or xy_span > 0.105:
        return []

    r_est = 0.5 * xy_span
    q_pre, q_tgt = power_spherical_qpos(r_est, kin)
    cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")
    H_local = np.column_stack([PALM_FINGERS_AXIS, PALM_NORMAL_AXIS, PALM_THUMB_AXIS])
    pos = np.array([com[0], com[1], float(bounds_min[2] + 0.58 * ext[2])], dtype=np.float64)
    candidates: list[dict[str, Any]] = []

    for tilt_deg in (0.0, 22.0):
        tilt = math.radians(tilt_deg)
        for k in range(n_azimuths):
            theta = 2.0 * math.pi * k / n_azimuths
            palm_in = np.array(
                [math.sin(tilt) * math.cos(theta), math.sin(tilt) * math.sin(theta), -math.cos(tilt)],
                dtype=np.float64,
            )
            palm_in /= max(float(np.linalg.norm(palm_in)), 1e-12)
            ref = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
            fingers_dir = ref - float(np.dot(ref, palm_in)) * palm_in
            fn = float(np.linalg.norm(fingers_dir))
            if fn < 1e-6:
                fingers_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                fingers_dir /= fn
            thumb_dir = np.cross(palm_in, fingers_dir)
            thumb_dir /= max(float(np.linalg.norm(thumb_dir)), 1e-12)

            W_target = np.column_stack([fingers_dir, palm_in, thumb_dir])
            wrist_rot = W_target @ H_local.T
            reach_hand = PALM_SURFACE_POINT + (r_est + 0.008) * PALM_NORMAL_AXIS
            wrist_pos = pos - wrist_rot @ reach_hand

            ok, palm_clear, table_clear = dex_aff.check_hand_capsules_collision(
                pts, cap_p0, cap_p1, cap_r, wrist_pos, wrist_rot, support_z=support_z
            )
            if not ok:
                continue

            clear_score = float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
            table_score = float(np.clip(table_clear / 0.03, 0.0, 1.0))
            score = 0.50 * clear_score + 0.30 * table_score + 0.20 * (1.0 - tilt_deg / 45.0)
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
                    thumb_first_joints=THUMB_COUNT,
                    thumb_lead_ratio=0.30,
                    contact_fingers=["thumb", "index", "middle", "ring", "pinky"],
                    part_tag="body",
                    score=score,
                )
            )
    return candidates


def _generate_tripod_pinch(
    pts: np.ndarray,
    nrms: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: WujiHandKinematics,
    rng: np.random.Generator,
    *,
    n_pairs: int = 160,
) -> list[dict[str, Any]]:
    ext = bounds_max - bounds_min
    support_z = float(bounds_min[2])
    geom = kin.tripod_pinch_geometry()
    H_local = np.column_stack([geom.approach_dir, geom.closing_axis, geom.thumb_dir])

    n_pts = len(pts)
    if n_pts < 12:
        return []
    candidates: list[dict[str, Any]] = []
    idx_a = rng.integers(0, n_pts, size=n_pairs)

    for ia in idx_a:
        pa = pts[ia]
        na = nrms[ia]
        diff = pts - pa[None, :]
        dists = np.linalg.norm(diff, axis=-1)
        valid = (dists >= 0.010) & (dists <= 0.072)
        if not np.any(valid):
            continue
        dirs = diff / np.maximum(dists[:, None], 1e-9)
        anti_a = -np.einsum("ij,j->i", dirs, na)
        anti_b = np.einsum("ij,ij->i", dirs, nrms)
        mask = valid & (anti_a > 0.72) & (anti_b > 0.72)
        cand_idx = np.flatnonzero(mask)
        if len(cand_idx) == 0:
            continue
        scores_b = anti_a[cand_idx] + anti_b[cand_idx]
        ib = int(cand_idx[int(np.argmax(scores_b))])
        pb = pts[ib]
        w = float(dists[ib])
        center = 0.5 * (pa + pb)
        c_ax = (pb - pa) / max(w, 1e-9)

        q_pre, q_tgt = tripod_pinch_qpos(w, kin)
        cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")

        # Try top-down and 30 deg oblique approaches
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        app_top = -world_up + float(np.dot(world_up, c_ax)) * c_ax
        if float(np.linalg.norm(app_top)) < 0.25:
            continue
        app_top /= float(np.linalg.norm(app_top))

        for sign in (1.0, -1.0):
            cls = sign * c_ax
            thm = np.cross(app_top, cls)
            tn = float(np.linalg.norm(thm))
            if tn < 1e-6:
                continue
            thm /= tn
            W_target = np.column_stack([app_top, cls, thm])
            wrist_rot = W_target @ H_local.T
            wrist_pos = center - wrist_rot @ geom.pinch_center

            ok, palm_clear, table_clear = dex_aff.check_hand_capsules_collision(
                pts, cap_p0, cap_p1, cap_r, wrist_pos, wrist_rot, support_z=support_z
            )
            if not ok:
                continue

            com_dist = float(np.linalg.norm(center - com))
            com_score = math.exp(-((com_dist / max(float(np.linalg.norm(ext)), 0.04)) ** 2))
            anti_score = 0.5 * (float(anti_a[ib]) + float(anti_b[ib]))
            clear_score = float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
            table_score = float(np.clip(table_clear / 0.03, 0.0, 1.0))
            score = 0.35 * com_score + 0.25 * anti_score + 0.20 * clear_score + 0.20 * table_score
            part_tag = "rim" if center[2] > bounds_max[2] - 0.022 else "body"

            candidates.append(
                _make_grasp_entry(
                    grasp_type="tripod_pinch",
                    position=center,
                    approach_dir=app_top,
                    closing_axis=cls,
                    thumb_dir=thm,
                    wrist_pos=wrist_pos,
                    wrist_rot=wrist_rot,
                    width=w,
                    preshape_qpos=q_pre,
                    target_qpos=q_tgt,
                    thumb_first_joints=0,
                    thumb_lead_ratio=0.0,
                    contact_fingers=["thumb", "index", "middle"],
                    part_tag=part_tag,
                    score=score,
                )
            )
    return candidates


def _generate_elongated_tripod_pinch(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: WujiHandKinematics,
) -> list[dict[str, Any]]:
    """Deterministic top-down pinch candidates along the narrow axis of flat/elongated objects."""
    ext = bounds_max - bounds_min
    support_z = float(bounds_min[2])
    horiz_ext = ext[:2]
    narrow_ax = int(np.argmin(horiz_ext))
    long_ax = 1 - narrow_ax
    w_narrow = float(horiz_ext[narrow_ax])
    if w_narrow < 0.010 or w_narrow > 0.072:
        return []

    geom = kin.tripod_pinch_geometry()
    H_local = np.column_stack([geom.approach_dir, geom.closing_axis, geom.thumb_dir])
    q_pre, q_tgt = tripod_pinch_qpos(w_narrow, kin)
    cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")

    c_ax = np.zeros(3, dtype=np.float64)
    c_ax[narrow_ax] = 1.0
    l_ax = np.zeros(3, dtype=np.float64)
    l_ax[long_ax] = 1.0
    app_top = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    z_grip = float(np.clip(support_z + 0.55 * ext[2], support_z + 0.008, bounds_max[2] - 0.005))

    candidates: list[dict[str, Any]] = []
    for frac in (-0.22, 0.0, 0.22):
        center = np.array([com[0], com[1], z_grip], dtype=np.float64) + frac * float(ext[long_ax]) * l_ax
        for sign in (1.0, -1.0):
            cls = sign * c_ax
            thm = np.cross(app_top, cls)
            W_target = np.column_stack([app_top, cls, thm])
            wrist_rot = W_target @ H_local.T
            wrist_pos = center - wrist_rot @ geom.pinch_center
            ok, palm_clear, table_clear = dex_aff.check_hand_capsules_collision(
                pts, cap_p0, cap_p1, cap_r, wrist_pos, wrist_rot, support_z=support_z
            )
            if not ok:
                continue
            score = (
                0.55
                + 0.25 * (1.0 - abs(frac))
                + 0.10 * float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
                + 0.10 * float(np.clip(table_clear / 0.03, 0.0, 1.0))
            )
            candidates.append(
                _make_grasp_entry(
                    grasp_type="tripod_pinch",
                    position=center,
                    approach_dir=app_top,
                    closing_axis=cls,
                    thumb_dir=thm,
                    wrist_pos=wrist_pos,
                    wrist_rot=wrist_rot,
                    width=w_narrow,
                    preshape_qpos=q_pre,
                    target_qpos=q_tgt,
                    thumb_first_joints=0,
                    thumb_lead_ratio=0.0,
                    contact_fingers=["thumb", "index", "middle"],
                    part_tag="body",
                    score=score,
                )
            )
    return candidates


def _generate_handle_hook(
    pts: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    com: np.ndarray,
    kin: WujiHandKinematics,
    *,
    handle_pts: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    h_pts = handle_pts if handle_pts is not None else dex_aff._detect_handle_points(pts, bounds_min, bounds_max, com)
    if h_pts is None or len(h_pts) < 6:
        return []
    support_z = float(bounds_min[2])
    h_center = np.mean(h_pts, axis=0)
    radial = h_center[:2] - com[:2]
    rnorm = float(np.linalg.norm(radial))
    if rnorm < 1e-4:
        return []
    out_xy = radial / rnorm
    palm_in = np.array([-out_xy[0], -out_xy[1], 0.0], dtype=np.float64)
    thumb_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fingers_dir = np.cross(thumb_up, palm_in)
    fingers_dir /= max(float(np.linalg.norm(fingers_dir)), 1e-12)

    thickness = float(np.clip(np.percentile(np.linalg.norm(h_pts - h_center[None, :], axis=-1), 75), 0.015, 0.042))
    q_pre, q_tgt = handle_hook_qpos(thickness, kin)
    cap_p0, cap_p1, cap_r = kin.link_capsules(q_pre, side="left")

    H_local = np.column_stack([PALM_FINGERS_AXIS, PALM_NORMAL_AXIS, PALM_THUMB_AXIS])
    W_target = np.column_stack([fingers_dir, palm_in, thumb_up])
    wrist_rot = W_target @ H_local.T
    reach_hand = PALM_SURFACE_POINT + (0.5 * thickness + 0.008) * PALM_NORMAL_AXIS
    wrist_pos = h_center - wrist_rot @ reach_hand

    ok, palm_clear, table_clear = dex_aff.check_hand_capsules_collision(
        pts, cap_p0, cap_p1, cap_r, wrist_pos, wrist_rot, support_z=support_z
    )
    if not ok:
        return []
    score = (
        0.65
        + 0.20 * float(np.clip((palm_clear + 0.003) / 0.025, 0.0, 1.0))
        + 0.15 * float(np.clip(table_clear / 0.03, 0.0, 1.0))
    )
    return [
        _make_grasp_entry(
            grasp_type="handle_hook",
            position=h_center,
            approach_dir=palm_in,
            closing_axis=fingers_dir,
            thumb_dir=thumb_up,
            wrist_pos=wrist_pos,
            wrist_rot=wrist_rot,
            width=thickness,
            preshape_qpos=q_pre,
            target_qpos=q_tgt,
            thumb_first_joints=THUMB_COUNT,
            thumb_lead_ratio=0.35,
            contact_fingers=["thumb", "index", "middle", "ring"],
            part_tag="handle",
            score=score,
        )
    ]


def generate_wuji_hand2_1_grasps(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_grasps: int = 24,
    n_surface_samples: int = 400,
    seed: int = 0,
    kin: WujiHandKinematics | dex_aff.DexHandKinematics | None = None,
    handle_points: np.ndarray | None = None,
    mass_kg: float | None = None,
) -> list[dict[str, Any]]:
    """Generate collision-free, contract-compliant Wuji Hand 2.1 grasps for a mesh."""
    dex_kin_arg = kin if isinstance(kin, dex_aff.DexHandKinematics) else None
    return dex_aff.generate_dexhand_grasps(
        vertices,
        faces,
        hand=WUJI_GRIPPER_KEY,
        max_grasps=max_grasps,
        n_surface_samples=n_surface_samples,
        seed=seed,
        kin=dex_kin_arg,
        handle_points=handle_points,
        mass_kg=mass_kg,
    )


def annotate_mesh_wuji_hand2_1(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    asset_id: str,
    metadata: dict[str, Any] | None = None,
    max_grasps: int = 24,
    n_surface_samples: int = 400,
    seed: int = 0,
    existing_payload: dict[str, Any] | None = None,
    kin: WujiHandKinematics | None = None,
) -> dict[str, Any]:
    """Build or merge a schema_version=1 affordance payload containing `grasps['wuji_hand2_1']`."""
    mesh_hash = aff.compute_mesh_hash(vertices, faces)
    wj_grasps = generate_wuji_hand2_1_grasps(
        vertices,
        faces,
        max_grasps=max_grasps,
        n_surface_samples=n_surface_samples,
        seed=seed,
        kin=kin,
        mass_kg=dex_aff._extract_mass_kg(metadata),
    )
    if existing_payload is not None:
        payload = json.loads(json.dumps(existing_payload))
        payload["mesh_hash"] = mesh_hash
        payload.setdefault("grasps", {})[WUJI_GRIPPER_KEY] = wj_grasps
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
        "grasps": {WUJI_GRIPPER_KEY: wj_grasps},
    }


def annotate_asset_wuji_hand2_1(
    path: Path | str,
    *,
    output: Path | str | None = None,
    asset_id: str | None = None,
    merge: bool = False,
    max_grasps: int = 24,
    n_surface_samples: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Load an object asset (.obj/.stl/.usd*) and annotate `grasps['wuji_hand2_1']`."""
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
    result = annotate_mesh_wuji_hand2_1(
        verts,
        faces,
        asset_id=aid,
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


def _run_batch_wuji(args: argparse.Namespace) -> int:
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
    assets_root = Path(args.assets_root)
    from env.global_configs import object_dir  # noqa: E402

    manifest: list[dict[str, Any]] = []
    n_ok, n_skip, n_err = 0, 0, 0
    for i, obj in enumerate(objects):
        cat = str(obj["cat"])
        idx = int(obj["idx"])
        aid = f"Rigid/{cat}/{idx:05d}"
        out_path = out_root / cat / f"{idx:05d}" / "affordance.json"
        try:
            asset_dir = Path(object_dir(aid, assets=str(assets_root)))
        except Exception as exc:
            n_err += 1
            manifest.append({"asset_id": aid, "status": "missing_asset", "error": str(exc)})
            continue

        if args.skip_existing and out_path.is_file():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if existing.get("grasps", {}).get(WUJI_GRIPPER_KEY):
                    n_skip += 1
                    manifest.append(
                        {
                            "asset_id": aid,
                            "status": "skipped",
                            "affordance_path": str(out_path),
                            "asset_dir": str(asset_dir),
                            "n_grasps": len(existing["grasps"][WUJI_GRIPPER_KEY]),
                        }
                    )
                    continue
            except Exception:
                pass

        try:
            res = annotate_asset_wuji_hand2_1(
                asset_dir,
                output=out_path,
                asset_id=aid,
                merge=True,
                max_grasps=args.max_grasps,
                seed=args.seed,
            )
            n_grasps = len(res.get("grasps", {}).get(WUJI_GRIPPER_KEY, []))
            status = "ok" if n_grasps > 0 else "empty"
            if n_grasps > 0:
                n_ok += 1
            manifest.append(
                {
                    "asset_id": aid,
                    "status": status,
                    "affordance_path": str(out_path),
                    "asset_dir": str(asset_dir),
                    "n_grasps": n_grasps,
                }
            )
        except Exception as exc:
            n_err += 1
            manifest.append({"asset_id": aid, "status": "error", "error": str(exc)})

        if (i + 1) % 50 == 0 or (i + 1) == len(objects):
            print(f"[wuji-stage1] {i + 1}/{len(objects)} ok={n_ok} skip={n_skip} err={n_err}", flush=True)

    manifest_path = Path(args.manifest_path) if args.manifest_path else (out_root / "manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[wuji-stage1] done: total={len(objects)} ok={n_ok} skip={n_skip} err={n_err} -> {manifest_path}", flush=True
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Wuji Hand 2.1 (20-DoF) affordance annotator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ann = sub.add_parser("annotate", help="Annotate a single mesh/asset")
    p_ann.add_argument("path", type=Path)
    p_ann.add_argument("-o", "--output", type=Path, required=True)
    p_ann.add_argument("--asset-id", default=None)
    p_ann.add_argument("--merge", action="store_true")
    p_ann.add_argument("--max-grasps", type=int, default=24)
    p_ann.add_argument("--seed", type=int, default=0)

    p_batch = sub.add_parser("batch", help="Batch-annotate an object pool JSON")
    p_batch.add_argument("--pool", type=Path, required=True)
    p_batch.add_argument("--assets-root", type=Path, required=True)
    p_batch.add_argument("--output-dir", type=Path, required=True)
    p_batch.add_argument("--manifest-path", type=Path, default=None)
    p_batch.add_argument("--commercial-only", action="store_true")
    p_batch.add_argument("--offset", type=int, default=0)
    p_batch.add_argument("--limit", type=int, default=0)
    p_batch.add_argument("--max-grasps", type=int, default=20)
    p_batch.add_argument("--seed", type=int, default=0)
    p_batch.add_argument("--skip-existing", action="store_true")

    sub.add_parser("verify-pinch", help="Verify Wuji Hand 2.1 tripod_pinch FK geometry")

    p_ins = sub.add_parser("inspect", help="Inspect and validate an affordance.json")
    p_ins.add_argument("path", type=Path)
    p_ins.add_argument("--validate", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "annotate":
        res = annotate_asset_wuji_hand2_1(
            args.path,
            output=args.output,
            asset_id=args.asset_id,
            merge=args.merge,
            max_grasps=args.max_grasps,
            seed=args.seed,
        )
        print(f"Wrote {len(res['grasps'][WUJI_GRIPPER_KEY])} Wuji Hand 2.1 grasps -> {args.output}")
        return 0
    if args.cmd == "batch":
        return _run_batch_wuji(args)
    if args.cmd == "verify-pinch":
        kin = get_wuji_kinematics()
        g = kin.tripod_pinch_geometry()
        print(
            f"Wuji tripod_pinch: open_clear={g.open_pad_clearance_m * 1000:.1f} mm, "
            f"closed_gap={g.closed_pad_gap_m * 1000:.1f} mm, mp_clear={g.mp_corridor_clearance_m * 1000:.1f} mm"
        )
        return 0
    if args.cmd == "inspect":
        data = json.loads(args.path.read_text(encoding="utf-8"))
        grasps = (data.get("grasps") or {}).get(WUJI_GRIPPER_KEY, [])
        print(f"asset_id={data.get('asset_id')} wuji_hand2_1 grasps={len(grasps)}")
        if args.validate:
            errs, warns = aff.validate_affordance(data)
            for w in warns:
                print(f"WARN: {w}")
            if errs:
                for e in errs:
                    print(f"ERROR: {e}")
                return 1
            print("Schema validation: OK")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
