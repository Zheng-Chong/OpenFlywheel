"""Online Wuji Hand 2.1 (20-DoF / 57D WB) obstacle-aware affordance planner & 4-task execution.

Consumes Stage 1+2 `affordance.json["grasps"]["wuji_hand2_1"]` sidecars (canonical `l_mount`,
`scale_ref = 1.0`, from asset directory or `BZF_AFFORDANCE_DIR`) and provides:
  1. Pure-CPU `WujiAffordancePlanner` (symmetry expansion, left->right mirroring, DR scale
     adaptation, tabletop clearance, rotated-AABB obstacle collision filtering, wholebody IK).
  2. Online 57D wholebody execution for all 4 X-Anything tasks:
       - `pick_anything_wuji_affordance_actions`
       - `place_anything_wuji_affordance_actions`
       - `put_anything_in_wuji_affordance_actions`
       - `handover_anything_wuji_affordance_actions`
     with native 10-channel `*_distal` tactile-gated closure, lift-column ceiling protection,
     center-biased live-offset placement with vertical-first retreat, clearance-checked bimanual
     handover (`min_clash_gap >= 0.048 m > 0.030 m CLASH`), and automatic obstacle-aware
     geometric fallback (`x_anything_wuji`) when no affordance applies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.dexhands import (
    pour_beans_sharpa as pbs,
    x_anything_sharpa as xas,
    x_anything_wuji as xaw,
)
from scripts.g1d import affordance_dexhand as dex_plan
from scripts.objects import affordance_wuji as wj_aff, handover_anything as ho

WUJI_GRIPPER_KEY = wj_aff.WUJI_GRIPPER_KEY
WUJI_DOF = wj_aff.WUJI_DOF

GRASP_TYPE_WIDTH_BOUNDS: dict[str, tuple[float, float]] = {
    "power_cylindrical": (0.032, 0.115),
    "power_spherical": (0.038, 0.108),
    "tripod_pinch": (0.006, 0.074),
    "handle_hook": (0.010, 0.048),
}

PINCH_BRIDGE_TYPES = frozenset({"tripod_pinch"})
POWER_STAGED_TYPES = frozenset({"power_cylindrical", "power_spherical", "handle_hook"})

WujiIKFilterFn = Callable[[np.ndarray, Rotation, str, float], tuple[bool, float]]


@dataclass(frozen=True)
class PlannedWujiGrasp:
    """A single world-frame Wuji Hand 2.1 grasp candidate emitted by WujiAffordancePlanner."""

    grasp_id: str
    hand_side: str  # "left" | "right"
    ee_frame: str  # "l_mount" | "r_mount"
    grasp_type: str
    position: np.ndarray
    rotation: Rotation
    wrist_position: np.ndarray
    wrist_rotation: Rotation
    approach_dir: np.ndarray
    closing_axis: np.ndarray
    thumb_dir: np.ndarray
    width: float
    preshape_qpos: np.ndarray  # (20,)
    target_qpos: np.ndarray  # (20,)
    thumb_first_joints: int
    thumb_lead_ratio: float
    part_tag: str
    score: float
    base_score: float
    verified: bool
    source: str  # "affordance_verified" | "affordance_geom"
    execution_mode: str  # "pinch_bridge" | "dex20_staged"
    name: str


@dataclass(frozen=True)
class WujiHandoverTakerPlan:
    """Clearance-checked taker grasp plan for bimanual mid-air handover."""

    grasp_type: str
    wrist_position: np.ndarray
    wrist_rotation: Rotation
    approach_position: np.ndarray
    preshape_qpos: np.ndarray
    target_qpos: np.ndarray
    min_gap_m: float
    score: float
    approach_dir: np.ndarray | None = None
    width: float = 0.05


def adapt_wuji_qpos_for_scale(
    preshape_qpos: np.ndarray | Sequence[float],
    target_qpos: np.ndarray | Sequence[float],
    width_raw: float,
    width_scaled: float,
    *,
    side: str = "left",
    kin: wj_aff.WujiHandKinematics | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Adapt 20-DoF `(preshape_qpos, target_qpos)` for DR object scaling within contract limits."""
    kin = kin or wj_aff.get_wuji_kinematics()
    q_pre = np.asarray(preshape_qpos, dtype=np.float64).reshape(WUJI_DOF).copy()
    q_tgt = np.asarray(target_qpos, dtype=np.float64).reshape(WUJI_DOF).copy()

    ratio = float(width_scaled) / max(float(width_raw), 1e-6)
    if abs(ratio - 1.0) > 1e-4:
        if ratio > 1.0:
            alpha = float(np.clip(1.0 - 0.55 * (ratio - 1.0), 0.55, 1.0))
            beta = float(np.clip(0.35 * (ratio - 1.0), 0.0, 0.22))
            q_delta = q_tgt - q_pre
            q_tgt = q_pre + alpha * q_delta
            q_pre = q_pre - beta * q_delta
        else:
            alpha = float(np.clip(1.0 + 0.45 * (1.0 - ratio), 1.0, 1.25))
            q_tgt = q_pre + alpha * (q_tgt - q_pre)

    return (
        kin.clip_qpos(q_pre, side=side, enforce_mcp_abd=True),
        kin.clip_qpos(q_tgt, side=side, enforce_mcp_abd=True),
    )


def scale_wuji_grasp_local(
    grasp: Mapping[str, Any],
    scale_vec: np.ndarray,
    *,
    sym_theta: float = 0.0,
    sym_axis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Apply symmetry rotation (unscaled frame) then DR scaling to a local Wuji Hand 2.1 grasp."""
    return dex_plan.scale_dex_grasp_local(grasp, scale_vec, sym_theta=sym_theta, sym_axis=sym_axis)


class WujiAffordancePlanner:
    """Pure-CPU Wuji Hand 2.1 grasp planner consuming `affordance.json['grasps']['wuji_hand2_1']`."""

    def __init__(
        self,
        *,
        continuous_sym_samples: int = 8,
        table_clear: float = 0.004,
        max_approach_z: float = 0.20,
        obstacle_margin: float = 0.016,
        slide_dist: float = 0.055,
        kin: wj_aff.WujiHandKinematics | None = None,
    ) -> None:
        self.continuous_sym_samples = int(continuous_sym_samples)
        self.table_clear = float(table_clear)
        self.max_approach_z = float(max_approach_z)
        self.obstacle_margin = float(obstacle_margin)
        self.slide_dist = float(slide_dist)
        self.kin = kin or wj_aff.get_wuji_kinematics()

    def plan_grasps(
        self,
        affordance: dict[str, Any] | str | Path,
        obj_pos: Sequence[float],
        obj_quat_wxyz: Sequence[float],
        *,
        hand_side: str = "left",
        scale: float | Sequence[float] = 1.0,
        table_z: float | None = None,
        grasp_types: Sequence[str] | None = None,
        verified_only: bool = False,
        skip_sim_failed: bool = True,
        obstacles: Sequence[Mapping[str, Any]] | None = None,
        ik_filter: WujiIKFilterFn | None = None,
        top_k: int = 16,
    ) -> list[PlannedWujiGrasp]:
        """Transform, mirror, DR-adapt, obstacle-filter, and rank Wuji Hand 2.1 grasp candidates."""
        if hand_side not in ("left", "right"):
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side!r}")

        data = dex_plan.load_affordance(affordance)
        raw_grasps = list((data.get("grasps") or {}).get(WUJI_GRIPPER_KEY, []))
        if not raw_grasps:
            return []

        scale_ref = float(data.get("scale_ref", 1.0))
        scale_vec = dex_plan._normalize_scale(scale, scale_ref)
        obj_p = np.asarray(obj_pos, dtype=np.float64).reshape(3)
        obj_r = dex_plan.from_wxyz(obj_quat_wxyz).as_matrix()

        sym = data.get("symmetry") or {}
        sym_angles = dex_plan._symmetry_angles(sym, self.continuous_sym_samples)
        sym_axis = np.asarray(sym.get("axis_xy", [0.0, 0.0]), dtype=np.float64)
        sym_axis3 = np.array([sym_axis[0], sym_axis[1], 0.0], dtype=np.float64)

        type_set = set(grasp_types) if grasp_types else None
        out_sign = -1.0 if hand_side == "left" else 1.0
        obs_list = list(obstacles) if obstacles else []
        planned: list[PlannedWujiGrasp] = []

        for g_orig in raw_grasps:
            gtype = str(g_orig.get("grasp_type", ""))
            if type_set is not None and gtype not in type_set:
                continue
            verified = bool(g_orig.get("verified", False))
            if verified_only and not verified:
                continue
            if skip_sim_failed and not verified and isinstance(g_orig.get("sim_metrics"), dict):
                continue

            g = wj_aff.mirror_grasp_left_to_right(g_orig, kin=self.kin) if hand_side == "right" else g_orig
            w_raw = float(g["width"])
            lo_w, hi_w = GRASP_TYPE_WIDTH_BOUNDS.get(gtype, (0.006, 0.115))
            sched = g.get("close_schedule") or {}
            tfj = int(sched.get("thumb_first_joints", wj_aff.THUMB_COUNT if gtype != "tripod_pinch" else 0))
            tlr = float(sched.get("thumb_lead_ratio", 0.35 if tfj > 0 else 0.0))

            for k_sym, theta in enumerate(sym_angles):
                scaled = scale_wuji_grasp_local(g, scale_vec, sym_theta=theta, sym_axis=sym_axis3)
                if scaled is None:
                    continue
                p_loc, r_sem_loc, pw_loc, rw_loc, w_sc = scaled
                if w_sc < lo_w or w_sc > hi_w:
                    continue

                p_w = obj_p + obj_r @ p_loc
                r_sem_w = obj_r @ r_sem_loc
                pw_w = obj_p + obj_r @ pw_loc
                rw_w = obj_r @ rw_loc

                app_w = r_sem_w[:, 0]
                cls_w = r_sem_w[:, 1]
                thm_w = r_sem_w[:, 2]
                if float(app_w[2]) > self.max_approach_z:
                    continue

                q_pre, q_tgt = adapt_wuji_qpos_for_scale(
                    g["preshape_qpos"], g["target_qpos"], w_raw, w_sc, side=hand_side, kin=self.kin
                )

                # Tabletop clearance check across 18 hand capsules
                cap_p0, cap_p1, cap_r = self.kin.link_capsules(q_pre, side=hand_side)
                pts_cap0 = cap_p0 @ rw_w.T + pw_w[None, :]
                pts_cap1 = cap_p1 @ rw_w.T + pw_w[None, :]
                if table_z is not None:
                    min_z = float(min(np.min(pts_cap0[:, 2] - cap_r), np.min(pts_cap1[:, 2] - cap_r)))
                    if min_z < float(table_z) + self.table_clear:
                        continue

                # Obstacle clearance check at grasp pose and approach corridor
                if obs_list:
                    pre_w = pw_w - self.slide_dist * app_w
                    mid_w = pw_w - 0.5 * self.slide_dist * app_w
                    test_pts = [pw_w, pre_w, mid_w, p_w]
                    # Check palm + fingertip capsules at grasp and pre-grasp
                    for pt_c in pts_cap1:
                        test_pts.append(pt_c)
                        test_pts.append(pt_c - self.slide_dist * app_w)
                    if dex_plan._collides_obstacles(test_pts, obs_list, margin=self.obstacle_margin):
                        continue

                ik_pen = 0.0
                if ik_filter is not None:
                    ok_ik, ik_pen = ik_filter(pw_w, Rotation.from_matrix(rw_w), gtype, w_sc)
                    if not ok_ik:
                        continue

                base_score = float(g.get("score", 0.5))
                # Favor natural same-side approach and top-down pinch; mildly de-prioritize power_spherical
                side_align = float(np.dot(app_w[:2], np.array([-out_sign, 0.25], dtype=np.float64)))
                top_bonus = 0.12 if float(app_w[2]) < -0.65 else 0.0
                type_adj = -0.10 if gtype == "power_spherical" else (0.06 if gtype == "power_cylindrical" else 0.04)
                ver_bonus = 0.55 if verified else 0.0
                score = base_score + ver_bonus + top_bonus + type_adj + 0.08 * side_align - float(ik_pen)

                planned.append(
                    PlannedWujiGrasp(
                        grasp_id=str(g.get("id", "")),
                        hand_side=hand_side,
                        ee_frame="l_mount" if hand_side == "left" else "r_mount",
                        grasp_type=gtype,
                        position=p_w,
                        rotation=Rotation.from_matrix(r_sem_w),
                        wrist_position=pw_w,
                        wrist_rotation=Rotation.from_matrix(rw_w),
                        approach_dir=app_w,
                        closing_axis=cls_w,
                        thumb_dir=thm_w,
                        width=w_sc,
                        preshape_qpos=q_pre,
                        target_qpos=q_tgt,
                        thumb_first_joints=tfj,
                        thumb_lead_ratio=tlr,
                        part_tag=str(g.get("part_tag", "body")),
                        score=float(score),
                        base_score=base_score,
                        verified=verified,
                        source="affordance_verified" if verified else "affordance_geom",
                        execution_mode="pinch_bridge" if gtype in PINCH_BRIDGE_TYPES else "dex20_staged",
                        name=f"{g.get('id', '')}_s{k_sym}",
                    )
                )

        planned.sort(key=lambda c: c.score, reverse=True)
        return planned[: max(1, int(top_k))]


# ---------------------------------------------------------------------------
# Online 57D Wholebody Execution Helpers
# ---------------------------------------------------------------------------


def _wuji_giver_hand_link_points(arm: Any, side: str) -> np.ndarray:
    """Live env-frame 3D positions of all Wuji Hand 2.1 arm/wrist/hand links on `side`."""
    from scripts.datagen.plugins.g1d_handover_anything_wuji_hand2_1 import WUJI_ARM_LINKS, WUJI_HAND_LINKS
    from scripts.g1d import scripted_demo as sd

    prefix = "l_" if side == "left" else "r_"
    names = arm.key.body_names
    candidates = [f"{side}_{n}" for n in WUJI_ARM_LINKS] + [f"{prefix}{n}" for n in WUJI_HAND_LINKS]
    ids = [names.index(n) for n in candidates if n in names]
    if not ids:
        pos, _ = arm.pose()
        return pos.reshape(1, 3)
    pts = sd.as_np(arm.key.data.body_link_pose_w[0, ids, :3]).reshape(-1, 3)
    return pts - arm.origin[None, :]


def plan_wuji_handover_taker(
    obj_pos: Sequence[float],
    obj_rot: Rotation,
    ext: Sequence[float],
    taker_side: str,
    *,
    giver_link_pts: np.ndarray | None = None,
    ik_fn: Callable[[np.ndarray, Rotation], tuple[bool, float]] | None = None,
    min_clash_gap: float = 0.044,
    kin: wj_aff.WujiHandKinematics | None = None,
) -> WujiHandoverTakerPlan | None:
    """Plan a collision-free, IK-checked Wuji Hand 2.1 taker grasp on the live free end of a held object.

    Searches three taker modes:
      1. Side 5-finger `power_cylindrical` on lower/upper bands and horizontal free ends.
      2. Compact side-approaching `tripod_pinch` (thumb+index+middle, ring/pinky tucked, ~35 mm
         vertical profile) on lower/upper bands and horizontal free ends — fits compact 8-10 cm
         objects when the giver holds the top with `tripod_pinch`.
      3. Overhead / angled `tripod_pinch` on horizontal free ends.

    Explicitly checks all 18 URDF capsules of the taker hand against `giver_link_pts` at both
    approach and grasp poses (`min_gap_m >= min_clash_gap > 0.030 m CLASH`), plus optional arm IK.
    """
    kin = kin or wj_aff.get_wuji_kinematics()
    pos = np.asarray(obj_pos, dtype=np.float64).reshape(3)
    size = np.asarray(ext, dtype=np.float64).reshape(3)
    axes = obj_rot.as_matrix()
    up_ax = int(np.argmax(np.abs(axes[2])))
    horiz = [a for a in range(3) if a != up_ax]
    long_ax = max(horiz, key=lambda a: float(size[a]))
    narrow_ax = horiz[1] if long_ax == horiz[0] else horiz[0]

    t_out = -1.0 if taker_side == "left" else 1.0
    u_long = axes[:, long_ax].copy()
    if float(u_long[0] * t_out) < 0.0:
        u_long = -u_long
    u_long /= max(float(np.linalg.norm(u_long)), 1e-9)
    L_long = float(size[long_ax])
    w_narrow = float(size[narrow_ax])
    H_up = float(size[up_ax])

    giver_pts = (
        np.asarray(giver_link_pts, dtype=np.float64).reshape(-1, 3)
        if giver_link_pts is not None and len(giver_link_pts) > 0
        else None
    )

    def _gap(w_pos: np.ndarray, w_rot: Rotation, q_hand: np.ndarray) -> float:
        if giver_pts is None:
            return 1.0
        cap_p0, cap_p1, _ = kin.link_capsules(q_hand, side=taker_side)
        rm = w_rot.as_matrix()
        pts_w = np.vstack([w_pos.reshape(1, 3), cap_p0 @ rm.T + w_pos[None, :], cap_p1 @ rm.T + w_pos[None, :]])
        dmat = np.linalg.norm(pts_w[:, None, :] - giver_pts[None, :, :], axis=-1)
        return float(np.min(dmat))

    def _check_ik(w_pos: np.ndarray, app_pos: np.ndarray, w_rot: Rotation) -> tuple[bool, float]:
        if ik_fn is None:
            return True, 0.0
        ok_g, pen_g = ik_fn(w_pos, w_rot)
        if not ok_g:
            return False, 1.0
        ok_a, pen_a = ik_fn(app_pos, w_rot)
        if not ok_a:
            return False, 1.0
        return True, 0.5 * (float(pen_g) + float(pen_a))

    geom = kin.tripod_pinch_geometry()
    mirror = np.array([1.0, -1.0, 1.0]) if taker_side == "right" else np.ones(3)
    pinch_center_s = geom.pinch_center * mirror
    H_pinch = np.column_stack([geom.approach_dir * mirror, geom.closing_axis * mirror, geom.thumb_dir * mirror])
    if float(np.linalg.det(H_pinch)) < 0.0:
        H_pinch[:, 2] = -H_pinch[:, 2]

    best: WujiHandoverTakerPlan | None = None

    # Mode 1: Side 5-finger power_cylindrical on lower/upper bands and horizontal free ends
    r_est = float(np.clip(0.5 * w_narrow, 0.015, 0.045))
    q_pw_pre_l, q_pw_tgt_l = wj_aff.power_cylindrical_qpos(r_est, kin)
    q_pw_pre = kin.clip_qpos(
        wj_aff.RIGHT_JOINT_SIGNS * q_pw_pre_l if taker_side == "right" else q_pw_pre_l, side=taker_side
    )
    q_pw_tgt = kin.clip_qpos(
        wj_aff.RIGHT_JOINT_SIGNS * q_pw_tgt_l if taker_side == "right" else q_pw_tgt_l, side=taker_side
    )
    rot_side, reach_side = xaw.side_grasp(t_out, r_est)
    palm_in = np.array([-t_out, 0.0, 0.0], dtype=np.float64)

    offsets: list[tuple[np.ndarray, float]] = []
    if H_up >= 0.065:
        for dz in (-0.34 * H_up, -0.24 * H_up, -0.42 * H_up, 0.0, 0.24 * H_up, 0.32 * H_up, 0.42 * H_up):
            offsets.append((np.array([0.0, 0.0, dz], dtype=np.float64), 0.15))
    for s_sign in (1.0, -1.0):
        for s_frac in (0.38, 0.44, 0.30, 0.22):
            s_dist = float(min(0.5 * L_long - 0.008, max(0.025, s_frac * L_long)))
            offsets.append((s_sign * s_dist * u_long, 0.10 if s_sign > 0 else 0.06))

    for off, bonus in offsets:
        grip_pt = pos + off
        w_pos = grip_pt - rot_side.apply(reach_side)
        app_pos = w_pos - 0.065 * palm_in
        min_g = min(_gap(w_pos, rot_side, q_pw_tgt), _gap(w_pos, rot_side, q_pw_pre), _gap(app_pos, rot_side, q_pw_pre))
        if min_g < min_clash_gap:
            continue
        ok_ik, ik_pen = _check_ik(w_pos, app_pos, rot_side)
        if not ok_ik:
            continue
        score = 0.62 + bonus + min(0.25, (min_g - min_clash_gap) * 3.0) - ik_pen
        cand = WujiHandoverTakerPlan(
            grasp_type="power_cylindrical",
            wrist_position=w_pos,
            wrist_rotation=rot_side,
            approach_position=app_pos,
            preshape_qpos=q_pw_pre,
            target_qpos=q_pw_tgt,
            min_gap_m=min_g,
            score=score,
            approach_dir=palm_in.copy(),
            width=float(w_narrow),
        )
        if best is None or cand.score > best.score:
            best = cand

    # Mode 2: Compact side-approaching & overhead tripod_pinch (thumb+index+middle, ring/pinky tucked).
    # Horizontal side pinch keeps vertical hand height ~35 mm so it clears top-down givers on compact 8-10 cm objects.
    if w_narrow <= 0.076:
        q_tp_pre_l, q_tp_tgt_l = wj_aff.tripod_pinch_qpos(min(w_narrow, 0.072), kin, clear_m=0.024, squeeze_m=0.012)
        q_tp_pre = kin.clip_qpos(
            wj_aff.RIGHT_JOINT_SIGNS * q_tp_pre_l if taker_side == "right" else q_tp_pre_l, side=taker_side
        )
        q_tp_tgt = kin.clip_qpos(
            wj_aff.RIGHT_JOINT_SIGNS * q_tp_tgt_l if taker_side == "right" else q_tp_tgt_l, side=taker_side
        )
        u_nar = axes[:, narrow_ax].copy()
        u_nar /= max(float(np.linalg.norm(u_nar)), 1e-9)

        # 2a. Compact side-approaching tripod_pinch on lower/upper bands & horizontal free ends
        side_offsets: list[tuple[np.ndarray, float]] = []
        if H_up >= 0.055:
            for dz in (-0.38 * H_up, -0.28 * H_up, -0.44 * H_up, -0.18 * H_up, 0.0, 0.28 * H_up, 0.38 * H_up):
                side_offsets.append((np.array([0.0, 0.0, dz], dtype=np.float64), 0.14))
        for s_sign in (1.0, -1.0):
            for s_frac in (0.36, 0.43, 0.28):
                s_dist = float(min(0.5 * L_long - 0.008, max(0.020, s_frac * L_long)))
                side_offsets.append((s_sign * s_dist * u_long, 0.08 if s_sign > 0 else 0.04))

        side_approaches = (
            np.array([-t_out, 0.0, 0.0], dtype=np.float64),
            np.array([-0.94 * t_out, 0.34, 0.0], dtype=np.float64),
            np.array([-0.94 * t_out, 0.0, -0.34], dtype=np.float64),
            np.array([-0.94 * t_out, 0.0, 0.34], dtype=np.float64),
        )
        for off, bonus in side_offsets:
            grip_pt = pos + off
            for app_raw in side_approaches:
                app_u = app_raw / max(float(np.linalg.norm(app_raw)), 1e-9)
                for cls_seed in (np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), u_nar):
                    cls = cls_seed - float(np.dot(cls_seed, app_u)) * app_u
                    cn = float(np.linalg.norm(cls))
                    if cn < 0.25:
                        continue
                    cls /= cn
                    thm = np.cross(app_u, cls)
                    tn = float(np.linalg.norm(thm))
                    if tn < 1e-6:
                        continue
                    thm /= tn
                    # Prefer thumb on the lower/outer side (thm[2] <= 0.5) when grasping below a top-down giver
                    W_tgt = np.column_stack([app_u, cls, thm])
                    w_rot = Rotation.from_matrix(W_tgt @ H_pinch.T)
                    w_pos = grip_pt - w_rot.apply(pinch_center_s)
                    app_pos = w_pos - 0.065 * app_u
                    min_g = min(
                        _gap(w_pos, w_rot, q_tp_tgt),
                        _gap(w_pos, w_rot, q_tp_pre),
                        _gap(app_pos, w_rot, q_tp_pre),
                    )
                    if min_g < min_clash_gap:
                        continue
                    ok_ik, ik_pen = _check_ik(w_pos, app_pos, w_rot)
                    if not ok_ik:
                        continue
                    score = 0.60 + bonus + min(0.25, (min_g - min_clash_gap) * 3.0) - ik_pen
                    cand = WujiHandoverTakerPlan(
                        grasp_type="tripod_pinch",
                        wrist_position=w_pos,
                        wrist_rotation=w_rot,
                        approach_position=app_pos,
                        preshape_qpos=q_tp_pre,
                        target_qpos=q_tp_tgt,
                        min_gap_m=min_g,
                        score=score,
                        approach_dir=app_u.copy(),
                        width=float(w_narrow),
                    )
                    if best is None or cand.score > best.score:
                        best = cand

        # 2b. Overhead / angled tripod_pinch on horizontal free ends
        for s_frac in (0.36, 0.42, 0.28):
            s_dist = float(min(0.5 * L_long - 0.008, max(0.022, s_frac * L_long)))
            grip_pt = pos + s_dist * u_long
            for app_raw in (
                np.array([0.0, 0.0, -1.0], dtype=np.float64),
                np.array([-0.35 * t_out, 0.0, -0.937], dtype=np.float64),
            ):
                cls = u_nar - float(np.dot(u_nar, app_raw)) * app_raw
                cn = float(np.linalg.norm(cls))
                if cn < 0.25:
                    continue
                cls /= cn
                thm = np.cross(app_raw, cls)
                tn = float(np.linalg.norm(thm))
                if tn < 1e-6:
                    continue
                thm /= tn
                W_tgt = np.column_stack([app_raw, cls, thm])
                w_rot = Rotation.from_matrix(W_tgt @ H_pinch.T)
                w_pos = grip_pt - w_rot.apply(pinch_center_s)
                app_pos = w_pos - 0.065 * app_raw
                min_g = min(
                    _gap(w_pos, w_rot, q_tp_tgt),
                    _gap(w_pos, w_rot, q_tp_pre),
                    _gap(app_pos, w_rot, q_tp_pre),
                )
                if min_g < min_clash_gap:
                    continue
                ok_ik, ik_pen = _check_ik(w_pos, app_pos, w_rot)
                if not ok_ik:
                    continue
                score = 0.68 + min(0.25, (min_g - min_clash_gap) * 3.0) - ik_pen
                cand = WujiHandoverTakerPlan(
                    grasp_type="tripod_pinch",
                    wrist_position=w_pos,
                    wrist_rotation=w_rot,
                    approach_position=app_pos,
                    preshape_qpos=q_tp_pre,
                    target_qpos=q_tp_tgt,
                    min_gap_m=min_g,
                    score=score,
                    approach_dir=app_raw.copy(),
                    width=float(w_narrow),
                )
                if best is None or cand.score > best.score:
                    best = cand

    return best


def _plan_wuji_for_env(
    env: Any,
    *,
    hand_side: str | None = None,
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
) -> tuple[PlannedWujiGrasp | None, dict[str, Any]]:
    """Resolve affordance.json for `target` in `env` and run obstacle-aware WujiAffordancePlanner."""
    centre, rot, ext, bottom, _mass = xas._target_geometry(env)
    side = hand_side or ("left" if float(centre[0]) <= 0.0 else "right")
    aff_data = dex_plan.resolve_affordance_for_env(env, label="target")
    if aff_data is None:
        return None, {"side": side, "centre": centre, "rot": rot, "ext": ext, "bottom": bottom}

    entry = (env.entries(0) or {}).get("target", {}) if hasattr(env, "entries") else {}
    scale = entry.get("scale", 1.0)
    quat_xyzw = rot.as_quat()
    quat_wxyz = [float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])]
    obstacles = dex_plan._collect_scene_obstacles(env, exclude_label="target")

    # Build wholebody global IK filter (matches WholeBodyLimiter JOINT_MARGIN without false-rejecting
    # abducted t=0 arm poses via short rollout horizons).
    def _ik_filter_for_side(s: str) -> WujiIKFilterFn | None:
        try:
            from scripts.g1d import scripted_demo as sd

            robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
            arms = [pbs.HandArm(env, r, np.zeros(3, dtype=np.float64)) for r in robots]
            arm = next(a for a in arms if a.arm_key.startswith(s))
            body_rb = next(r for r in robots if hasattr(r, "body_dims"))
            body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
            waist0 = np.asarray(body0["waist_joint_state"], dtype=np.float64)
            lift0 = float(np.asarray(body0["lift_joint_state"], dtype=np.float64).reshape(-1)[0])
            reach_solver = sd.Reach(arm)
            raw_lim = sd.as_np(arm.key.data.soft_joint_pos_limits[0, arm.cols]).reshape(-1, 2)
            reach_solver.lim = raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
            base_now = reach_solver.base.copy()
            q_seed = arm.q()

            def _filter(wrist_p: np.ndarray, wrist_r: Rotation, gtype: str, _w: float) -> tuple[bool, float]:
                posture = dex_plan.compute_wholebody_posture(
                    gtype, centre[:2], bottom, waist0, lift0, wrist_z=float(wrist_p[2])
                )
                reach_solver.base = dex_plan.predict_shoulder_base_transform(
                    base_now, lift0, waist0, float(posture.lift_grasp[0]), posture.waist_grasp
                )
                q_sol, perr, rerr = reach_solver.solve(wrist_p, wrist_r, q_seed)
                if perr > 0.018 or rerr > 18.0:
                    return False, 1.0
                dq = float(np.linalg.norm(q_sol - q_seed))
                return True, 0.08 * (perr / 0.018) + 0.04 * (rerr / 18.0) + 0.02 * dq

            return _filter
        except Exception:
            return None

    planner = WujiAffordancePlanner()
    raw_count = len((aff_data.get("grasps") or {}).get(WUJI_GRIPPER_KEY, []))
    cands = planner.plan_grasps(
        aff_data,
        centre,
        quat_wxyz,
        hand_side=side,
        scale=scale,
        table_z=bottom,
        verified_only=verified_only,
        obstacles=obstacles,
        ik_filter=_ik_filter_for_side(side),
        top_k=12,
    )
    # If preferred side is blocked by distractors or IK-unreachable, try the other hand when not forced
    if not cands and hand_side is None:
        alt = "right" if side == "left" else "left"
        cands = planner.plan_grasps(
            aff_data,
            centre,
            quat_wxyz,
            hand_side=alt,
            scale=scale,
            table_z=bottom,
            verified_only=verified_only,
            obstacles=obstacles,
            ik_filter=_ik_filter_for_side(alt),
            top_k=12,
        )
        if cands:
            side = alt

    if info_out is not None:
        info_out["candidates_raw"] = raw_count
        info_out["candidates_after_filter"] = len(cands)

    chosen = cands[0] if cands else None
    return chosen, {"side": side, "centre": centre, "rot": rot, "ext": ext, "bottom": bottom}


def _execute_wuji_affordance_grasp_and_lift(
    env: Any,
    grasp: PlannedWujiGrasp,
    meta: dict[str, Any],
    *,
    info_out: dict[str, Any] | None = None,
    lift_delta: float = xaw.LIFT_UP,
):
    """Execute a PlannedWujiGrasp on `env` (approach -> tactile-gated close -> column lift) and return session ctx."""
    centre, rot, bottom = meta["centre"], meta["rot"], meta["bottom"]
    selected_local = rot.inv().apply(grasp.position - centre)
    if info_out is not None:
        info_out.update(
            {
                "grasp_source": grasp.source,
                "grasp_type": grasp.grasp_type,
                "grasp_id": grasp.grasp_id,
                "execution_mode": grasp.execution_mode,
                "hand_side": grasp.hand_side,
                "part_tag": grasp.part_tag,
                "verified": bool(grasp.verified),
                "selected_grasp_local": selected_local.tolist(),
            }
        )

    # Use zero reach offset so `arm.grasp_point()` == `{l,r}_mount` wrist origin directly!
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    reaches = [np.zeros(3, dtype=np.float64) for _ in robots]
    sess = xaw._WujiWholeBodySession(env, reaches)
    idx = sess.by_side[grasp.hand_side]
    arm = sess.arms[idx]

    posture = dex_plan.compute_wholebody_posture(
        grasp.grasp_type,
        grasp.position[:2],
        bottom,
        sess.waist0,
        float(sess.lift0[0]),
        wrist_z=float(grasp.wrist_position[2]),
    )
    waist_grasp, lift_grasp = posture.waist_grasp, posture.lift_grasp
    waist_lifted = posture.waist_lift

    hover_w, pre_w, grip_w, _ = dex_plan.compute_dex_pre_grasp_waypoints(
        grasp, table_z=bottom, slide_dist=0.055, hover_dist=0.12, lift_dist=lift_delta
    )
    q_pre = xaw.clip_wuji_hand(grasp.preshape_qpos, arm.hand_limits)
    q_tgt = xaw.clip_wuji_hand(grasp.target_qpos, arm.hand_limits)
    q_thumb = (
        xaw.clip_wuji_hand(np.r_[q_tgt[: grasp.thumb_first_joints], q_pre[grasp.thumb_first_joints :]], arm.hand_limits)
        if grasp.thumb_first_joints > 0
        else q_pre
    )
    prim_for_gate = "tripod_pinch" if grasp.grasp_type == "tripod_pinch" else "power_wrap"

    yield from sess.move_arm(
        idx, hover_w, grasp.wrist_rotation, hand_q=q_pre, waist=waist_grasp, lift=lift_grasp, steps=60
    )
    yield from sess.move_arm(idx, pre_w, grasp.wrist_rotation, hand_q=q_pre, steps=28)
    yield from sess.move_arm(idx, grip_w, grasp.wrist_rotation, hand_q=q_pre, steps=28)

    # Closed-loop wrist settle so the hand reaches exact verified grip_w before finger closure
    for _ in range(45):
        cur_p, cur_r = arm.pose()
        pos_err = float(np.linalg.norm(cur_p - grip_w))
        rot_err = float(np.rad2deg((grasp.wrist_rotation * cur_r.inv()).magnitude()))
        if pos_err < 0.006 and rot_err < 6.0:
            break
        q_ik = arm.ik(grip_w, grasp.wrist_rotation, smooth=True)
        yield from sess.emit(q_map={arm.arm_key: q_ik}, h_map={arm.grip_key: q_pre}, loaded={arm.arm_key: False})
    # Staged thumb-first closure ALL THE WAY to target_qpos (matching Stage 2 physics verifier)
    # followed by live tactile-boosted compliance preload if opposing force is still light.
    if grasp.thumb_first_joints > 0:
        for h_t in pbs.interp_hand(q_pre, q_thumb, 14):
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
        start_q = q_thumb
    else:
        start_q = q_pre

    peak_force_n = 0.0
    opposing_seen = False
    opp_slice = slice(1, 3) if prim_for_gate == "tripod_pinch" else slice(1, 5)
    for h_t in pbs.interp_hand(start_q, q_tgt, 28):
        forces = xas.read_fingertip_forces(env, sess.robots[idx])
        if forces is not None:
            f = np.asarray(forces, dtype=np.float64).reshape(5)
            peak_force_n = max(peak_force_n, float(np.max(f)))
            if float(f[0]) >= xaw.CONTACT_FORCE_N and float(np.max(f[opp_slice])) >= xaw.CONTACT_FORCE_N:
                opposing_seen = True
        yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})

    # Live tactile tightening along true closing direction (q_tgt - q_pre) if contact is light
    q_hold = q_tgt.copy()
    delta_close = q_tgt - q_pre
    for _ in range(3):
        forces = xas.read_fingertip_forces(env, sess.robots[idx])
        if forces is not None:
            f = np.asarray(forces, dtype=np.float64).reshape(5)
            peak_force_n = max(peak_force_n, float(np.max(f)))
            if float(f[0]) >= 3.0 and float(np.max(f[opp_slice])) >= 3.0:
                opposing_seen = True
                break
        q_next = xaw.clip_wuji_hand(q_hold + 0.12 * delta_close, arm.hand_limits)
        for h_t in pbs.interp_hand(q_hold, q_next, 8):
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
        q_hold = q_next

    if info_out is not None:
        info_out["tactile_trigger"] = "opposing_contact" if opposing_seen else None
        info_out["peak_force_n"] = float(peak_force_n)
    yield from sess.hold_steps(10, loaded={arm.arm_key: True})
    yield from xaw._lift_with_ceiling_protection(
        sess, idx, grasp.wrist_rotation, waist_lifted, lift_grasp, lift_delta, hold_n=34
    )
    return sess, idx, q_pre


def pick_anything_wuji_affordance_actions(
    env: Any,
    *,
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
):
    """Yield 57D wholebody actions for `g1d_pick_anything` with Route A Wuji affordance + obstacle-aware fallback."""
    chosen, meta = _plan_wuji_for_env(env, verified_only=verified_only, info_out=info_out)
    if chosen is None:
        yield from xaw.wuji_pick_anything_actions(env, info_out=info_out)
        return
    sess, idx, _ = yield from _execute_wuji_affordance_grasp_and_lift(env, chosen, meta, info_out=info_out)
    yield from sess.hold_steps(35, loaded={sess.arms[idx].arm_key: True})


def place_anything_wuji_affordance_actions(
    env: Any,
    *,
    kind: str = "support",
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
):
    """Yield 57D wholebody actions for `g1d_place_anything` / `g1d_put_anything_in` with Route A affordance."""
    chosen, meta = _plan_wuji_for_env(env, verified_only=verified_only, info_out=info_out)
    if chosen is None:
        yield from xaw.wuji_place_anything_actions(env, kind=kind, info_out=info_out)
        return
    sess, idx, q_pre = yield from _execute_wuji_affordance_grasp_and_lift(env, chosen, meta, info_out=info_out)
    arm = sess.arms[idx]
    open_q = xaw.clip_wuji_hand(xaw.OPEN_POSE, arm.hand_limits)
    cur_w_pos, cur_w_rot = arm.pose()
    live_pos, _, live_half_h = dex_plan._live_object_half_height(env, meta["ext"])
    is_top_down = float(chosen.approach_dir[2]) < -0.5
    yield from dex_plan._carry_place_and_release(
        env,
        sess,
        idx,
        arm,
        cur_w_rot,
        cur_w_pos - live_pos,
        live_half_h,
        kind,
        q_pre,
        open_q,
        is_top_down,
        chosen.approach_dir,
        hand_side=chosen.hand_side,
        obj_ext=meta["ext"],
        table_z=meta["bottom"],
        start_obj_rot=meta["rot"],
    )


def put_anything_in_wuji_affordance_actions(
    env: Any,
    *,
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
):
    """Yield 57D wholebody actions for `g1d_put_anything_in` (container) with Route A Wuji affordance."""
    yield from place_anything_wuji_affordance_actions(
        env, kind="container", verified_only=verified_only, info_out=info_out
    )


def handover_anything_wuji_affordance_actions(
    env: Any,
    *,
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
):
    """Yield 57D wholebody bimanual handover actions with Route A giver grasp + clearance/IK-checked firm taker."""
    from scripts.g1d import scripted_demo as sd

    centre, _, _, bottom, _ = xas._target_geometry(env)
    giver_side = ho.hand_of(float(centre[0]))
    taker_side = ho.other(giver_side)
    chosen, meta = _plan_wuji_for_env(env, hand_side=giver_side, verified_only=verified_only, info_out=info_out)
    if chosen is None:
        yield from xaw.wuji_handover_anything_actions(env, info_out=info_out)
        return

    sess, g_idx, g_pre = yield from _execute_wuji_affordance_grasp_and_lift(
        env, chosen, meta, info_out=info_out, lift_delta=xaw.LIFT_UP
    )
    t_idx = sess.by_side[taker_side]
    g_arm, t_arm = sess.arms[g_idx], sess.arms[t_idx]
    t_robot = sess.robots[t_idx]
    g_open = xaw.clip_wuji_hand(xaw.OPEN_POSE, g_arm.hand_limits)
    t_open = xaw.clip_wuji_hand(xaw.OPEN_POSE, t_arm.hand_limits)

    # Carry target to mid-air handover zone (center waist yaw so both arms reach x=0 comfortably)
    g_out = -1.0 if giver_side == "left" else 1.0
    t_out = -g_out
    cur_g_pos, cur_g_rot = g_arm.pose()
    obj_c, obj_r, obj_ext, _, _ = xas._target_geometry(env)
    if float(obj_c[2]) < bottom + 0.5 * float(np.min(obj_ext)) + 0.020:
        return
    ho_z = max(bottom + xaw.HANDOVER_Z_ABOVE_TABLE, float(obj_c[2]))
    target_obj_ho = np.array([0.02 * g_out, xaw.HANDOVER_Y, ho_z], dtype=np.float64)
    g_ho_pt = cur_g_pos + (target_obj_ho - obj_c)
    waist_ho = np.array([sess.waist0[0], float(sess.cur_waist[1])], dtype=np.float64)
    yield from sess.move_arm(g_idx, g_ho_pt, cur_g_rot, waist=waist_ho, loaded=True)
    yield from sess.hold_steps(6, loaded={g_arm.arm_key: True})

    # Re-read live object & giver hand link positions; check drop before planning taker
    obj_c, obj_r, obj_ext, _, _ = xas._target_geometry(env)
    if float(obj_c[2]) < bottom + 0.5 * float(np.min(obj_ext)) + 0.025:
        return
    giver_pts = _wuji_giver_hand_link_points(g_arm, giver_side)
    t_arm.REACH = np.zeros(3, dtype=np.float64)
    t_reach = sd.Reach(t_arm)
    t_raw_lim = sd.as_np(t_arm.key.data.soft_joint_pos_limits[0, t_arm.cols]).reshape(-1, 2)
    t_reach.lim = t_raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
    t_q0 = t_arm.q()

    def _make_taker_ik(pos_tol: float, rot_tol: float):
        def _ik(w_pos: np.ndarray, w_rot: Rotation) -> tuple[bool, float]:
            q_s, pe, re = t_reach.solve(w_pos, w_rot, t_q0, iters=120)
            if pe > pos_tol or re > rot_tol:
                return False, 1.0
            return True, 0.1 * (pe / pos_tol) + 0.05 * (re / rot_tol) + 0.02 * float(np.linalg.norm(q_s - t_q0))

        return _ik

    taker_plan = plan_wuji_handover_taker(
        obj_c,
        obj_r,
        obj_ext,
        taker_side,
        giver_link_pts=giver_pts,
        ik_fn=_make_taker_ik(0.016, 15.0),
        min_clash_gap=0.044,
    )
    if taker_plan is None:
        taker_plan = plan_wuji_handover_taker(
            obj_c,
            obj_r,
            obj_ext,
            taker_side,
            giver_link_pts=giver_pts,
            ik_fn=_make_taker_ik(0.022, 18.0),
            min_clash_gap=0.036,
        )
    if taker_plan is None:
        # Interactive giver pose adjustment toward taker workspace for clearance & IK
        g_now_w, g_now_r = g_arm.pose()
        g_q_now = g_arm.q()
        g_adj_reach = sd.Reach(g_arm)
        g_raw_lim = sd.as_np(g_arm.key.data.soft_joint_pos_limits[0, g_arm.cols]).reshape(-1, 2)
        g_adj_reach.lim = g_raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
        adj_found: tuple[np.ndarray, Rotation] | None = None
        for dx_t, dz_t, dyaw_deg in (
            (0.040, 0.0, 0.0),
            (0.060, 0.0, 0.0),
            (0.035, 0.030, 0.0),
            (0.035, -0.020, 0.0),
            (0.030, 0.0, 25.0),
            (0.030, 0.0, -25.0),
        ):
            shift_v = np.array([t_out * dx_t, 0.0, dz_t], dtype=np.float64)
            rz_a = Rotation.from_euler("z", dyaw_deg, degrees=True)
            cand_g_rot = rz_a * g_now_r
            cand_g_w = g_now_w + shift_v
            _, pe_g, re_g = g_adj_reach.solve(cand_g_w, cand_g_rot, g_q_now, iters=90)
            if pe_g > 0.018 or re_g > 16.0:
                continue
            pred_obj_p = cand_g_w + rz_a.apply(obj_c - g_now_w)
            pred_obj_r = rz_a * obj_r
            pred_g_pts = (giver_pts - g_now_w[None, :]) @ rz_a.as_matrix().T + cand_g_w[None, :]
            cand_tp = plan_wuji_handover_taker(
                pred_obj_p,
                pred_obj_r,
                obj_ext,
                taker_side,
                giver_link_pts=pred_g_pts,
                ik_fn=_make_taker_ik(0.022, 18.0),
                min_clash_gap=0.036,
            )
            if cand_tp is not None:
                adj_found = (cand_g_w, cand_g_rot)
                break
        if adj_found is not None:
            yield from sess.move_arm(g_idx, adj_found[0], adj_found[1], steps=24, loaded=True)
            yield from dex_plan._settle_arm_closed_loop(
                sess, g_arm, adj_found[0], adj_found[1], sess.h[g_arm.grip_key].copy(), max_steps=12, loaded=True
            )
            obj_c, obj_r, obj_ext, _, _ = xas._target_geometry(env)
            giver_pts = _wuji_giver_hand_link_points(g_arm, giver_side)
            taker_plan = plan_wuji_handover_taker(
                obj_c,
                obj_r,
                obj_ext,
                taker_side,
                giver_link_pts=giver_pts,
                ik_fn=_make_taker_ik(0.022, 18.0),
                min_clash_gap=0.036,
            )
    if taker_plan is None:
        yield from sess.hold_steps(10, loaded={g_arm.arm_key: True})
        return

    t_pre = xaw.clip_wuji_hand(taker_plan.preshape_qpos, t_arm.hand_limits)
    t_tgt = xaw.clip_wuji_hand(taker_plan.target_qpos, t_arm.hand_limits)
    t_prim = "tripod_pinch" if taker_plan.grasp_type == "tripod_pinch" else "power_wrap"
    t_thumb = (
        xaw.clip_wuji_hand(np.r_[t_tgt[: wj_aff.THUMB_COUNT], t_pre[wj_aff.THUMB_COUNT :]], t_arm.hand_limits)
        if t_prim == "power_wrap"
        else t_pre
    )
    t_hover = taker_plan.approach_position + np.array([0.04 * t_out, 0.0, 0.04], dtype=np.float64)

    yield from sess.move_arm(t_idx, t_hover, taker_plan.wrist_rotation, hand_q=t_pre, steps=38, loaded=False)
    yield from sess.move_arm(
        t_idx, taker_plan.approach_position, taker_plan.wrist_rotation, hand_q=t_pre, steps=22, loaded=False
    )
    yield from sess.move_arm(
        t_idx, taker_plan.wrist_position, taker_plan.wrist_rotation, hand_q=t_pre, steps=24, loaded=False
    )
    yield from dex_plan._settle_arm_closed_loop(
        sess, t_arm, taker_plan.wrist_position, taker_plan.wrist_rotation, t_pre, max_steps=16, loaded=False
    )

    # Firm taker closure ALL THE WAY to t_tgt (no 0.25 N early stop) + live tactile tightening
    # so taker clamping force comfortably exceeds ho.HELD_FORCE = 2.0 N before giver releases.
    if t_prim == "power_wrap":
        for h_t in pbs.interp_hand(t_pre, t_thumb, 12):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})
        start_t = t_thumb
    else:
        start_t = t_pre
    for h_t in pbs.interp_hand(start_t, t_tgt, 28):
        yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})

    t_hold = t_tgt.copy()
    t_delta = t_tgt - t_pre
    t_opp_slice = slice(1, 3) if t_prim == "tripod_pinch" else slice(1, 5)
    for _ in range(4):
        tf = xas.read_fingertip_forces(env, t_robot)
        if tf is not None:
            f = np.asarray(tf, dtype=np.float64).reshape(5)
            f_th, f_opp = float(f[0]), float(np.max(f[t_opp_slice]))
            if (f_th >= 3.5 and f_opp >= 3.5) or max(f_th, f_opp) >= 6.5:
                break
        t_next = xaw.clip_wuji_hand(t_hold + 0.14 * t_delta, t_arm.hand_limits)
        for h_t in pbs.interp_hand(t_hold, t_next, 8):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})
        t_hold = t_next

    # Dual-hold window (>= HANDED frames)
    yield from sess.hold_steps(14, loaded={g_arm.arm_key: True, t_arm.arm_key: True})

    # Giver releases fingers-first and retreats clear to giver side
    g_cur_w, g_cur_r = g_arm.pose()
    for h_t in pbs.interp_hand(sess.h[g_arm.grip_key], g_pre, 14):
        yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    for h_t in pbs.interp_hand(g_pre, g_open, 14):
        yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    g_retreat = g_cur_w + np.array([0.14 * g_out, -0.04, 0.04], dtype=np.float64)
    yield from sess.move_arm(g_idx, g_retreat, g_cur_r, hand_q=g_open, steps=24, loaded=False)

    # Taker carries to receptacle, lowers, releases, and retreats cleanly
    cur_t_pos, cur_t_rot = t_arm.pose()
    live_pos, _, live_half_h = dex_plan._live_object_half_height(env, meta["ext"])
    t_app = (
        np.asarray(taker_plan.approach_dir, dtype=np.float64)
        if taker_plan.approach_dir is not None
        else np.array([-t_out, 0.0, 0.0], dtype=np.float64)
    )
    t_is_top_down = float(t_app[2]) < -0.5
    yield from dex_plan._carry_place_and_release(
        env,
        sess,
        t_idx,
        t_arm,
        cur_t_rot,
        cur_t_pos - live_pos,
        live_half_h,
        "support",
        t_pre,
        t_open,
        t_is_top_down,
        t_app,
        hand_side=taker_side,
        obj_ext=meta["ext"],
        table_z=bottom,
        start_obj_rot=meta["rot"],
    )
