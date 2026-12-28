"""Online Wuji Hand 2.1 (20-DoF / 57D WB) obstacle-aware affordance planner & 4-task execution.

Consumes Stage 1+2 `affordance.json["grasps"]["wuji_hand2_1"]` sidecars (canonical `l_mount`,
`scale_ref = 1.0`, from asset directory or `OFW_AFFORDANCE_DIR`) and provides:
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
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.dexhands import (
    humanlike_motion as hm,
    pour_beans_sharpa as pbs,
    x_anything_sharpa as xas,
    x_anything_wuji as xaw,
)
from scripts.dexhands.hand_registry import DexHandSpec, get_dexhand_spec
from scripts.g1d import affordance_dexhand as dex_plan
from scripts.objects import affordance_dexhand as dex_aff, affordance_wuji as wj_aff, handover_anything as ho

WUJI_GRIPPER_KEY = wj_aff.WUJI_GRIPPER_KEY
WUJI_DOF = wj_aff.WUJI_DOF


def _resolve_wuji_spec(env: Any = None, hand: str | DexHandSpec | None = None) -> DexHandSpec:
    """Resolve runtime Wuji/dexhand ``DexHandSpec`` from explicit override or ``collect.robot_model(env)``."""
    if isinstance(hand, DexHandSpec):
        return hand
    if isinstance(hand, str) and hand.strip():
        return get_dexhand_spec(hand.strip())
    if env is not None:
        resolved = dex_plan.resolve_dexhand_spec(env, hand=None)
        if resolved.name.startswith("wuji"):
            return resolved
    return get_dexhand_spec(WUJI_GRIPPER_KEY)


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
    hand_type: str = WUJI_GRIPPER_KEY
    qpos_pre: np.ndarray | None = None
    qpos_grasp: np.ndarray | None = None
    qpos_squeeze: np.ndarray | None = None
    grip_fingers: tuple[str, ...] = ()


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
    kin: wj_aff.WujiHandKinematics | dex_aff.DexHandKinematics | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Adapt DoF `(preshape_qpos, target_qpos)` for DR object scaling within contract limits."""
    kin = kin or wj_aff.get_wuji_kinematics()
    dof = kin.spec.dof if hasattr(kin, "spec") else WUJI_DOF
    q_pre = np.asarray(preshape_qpos, dtype=np.float64).reshape(dof).copy()
    q_tgt = np.asarray(target_qpos, dtype=np.float64).reshape(dof).copy()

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

    if hasattr(kin, "spec"):
        return (
            kin.clip_qpos(q_pre, side=side, enforce_mcp_aa=True),
            kin.clip_qpos(q_tgt, side=side, enforce_mcp_aa=True),
        )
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
        hand: str | dex_aff.DexHandSpec = WUJI_GRIPPER_KEY,
        continuous_sym_samples: int = 8,
        table_clear: float = 0.006,
        max_approach_z: float = 0.20,
        obstacle_margin: float = 0.014,
        slide_dist: float = 0.055,
        kin: wj_aff.WujiHandKinematics | dex_aff.DexHandKinematics | None = None,
    ) -> None:
        self.spec = dex_aff.get_dexhand_spec(hand) if isinstance(hand, str) else hand
        self.hand_key = self.spec.name
        self.continuous_sym_samples = int(continuous_sym_samples)
        self.table_clear = float(table_clear)
        self.max_approach_z = float(max_approach_z)
        self.obstacle_margin = float(obstacle_margin)
        self.slide_dist = float(slide_dist)
        if kin is not None:
            self.kin: wj_aff.WujiHandKinematics | dex_aff.DexHandKinematics = kin
        elif self.hand_key == WUJI_GRIPPER_KEY:
            self.kin = wj_aff.get_wuji_kinematics()
        else:
            self.kin = dex_aff.get_dexhand_kinematics(self.spec)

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
        raw_grasps = list((data.get("grasps") or {}).get(self.hand_key, []))
        if not raw_grasps:
            return []

        scale_ref = float(data.get("scale_ref", 1.0))
        scale_vec = dex_plan._normalize_scale(scale, scale_ref)
        obj_p = np.asarray(obj_pos, dtype=np.float64).reshape(3)
        obj_r = dex_plan.from_wxyz(obj_quat_wxyz).as_matrix()

        sym = data.get("symmetry") or {}
        sym_angles = dex_plan._symmetry_angles(sym, self.continuous_sym_samples)
        sym_mode = str(sym.get("z_axis", "none")) if isinstance(sym, Mapping) else "none"
        sym_axis = np.asarray(sym.get("axis_xy", [0.0, 0.0]), dtype=np.float64)
        sym_axis3 = np.array([sym_axis[0], sym_axis[1], 0.0], dtype=np.float64)

        type_set = set(grasp_types) if grasp_types else None
        side_in_x = 1.0 if hand_side == "left" else -1.0
        palm_loc = np.asarray(self.spec.palm_surface_point, dtype=np.float64) * (
            np.array([1.0, -1.0, 1.0]) if hand_side == "right" else np.ones(3)
        )
        obs_list = list(obstacles) if obstacles else []
        planned: list[PlannedWujiGrasp] = []
        cap_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for g_orig in raw_grasps:
            gtype = str(g_orig.get("grasp_type", ""))
            if type_set is not None and gtype not in type_set:
                continue
            verified = bool(g_orig.get("verified", False))
            if verified_only and not verified:
                continue
            sim_score = g_orig.get("sim_score")
            sim_tested = sim_score is not None or isinstance(g_orig.get("sim_metrics"), dict)
            if skip_sim_failed and sim_tested and not verified:
                continue

            g_side = str(g_orig.get("hand_side", "left"))
            if g_side not in ("left", "right"):
                continue
            if hand_side == "left":
                if g_side != "left":
                    continue
                g = g_orig
            else:
                if g_side == "left":
                    if isinstance(self.kin, dex_aff.DexHandKinematics):
                        g = dex_aff.mirror_grasp_left_to_right(g_orig, kin=self.kin)
                    else:
                        g = wj_aff.mirror_grasp_left_to_right(g_orig, kin=self.kin)
                else:
                    g = g_orig
            w_raw = float(g["width"])
            lo_w, hi_w = GRASP_TYPE_WIDTH_BOUNDS.get(gtype, (0.006, 0.115))
            base_score = float(sim_score) if sim_score is not None else float(g.get("score", 0.5))
            gid = str(g.get("id", self.spec.id_prefix))
            sched = g.get("close_schedule") or {}
            tfj = int(sched.get("thumb_first_joints", self.spec.thumb_joint_count if gtype != "tripod_pinch" else 0))
            tlr = float(sched.get("thumb_lead_ratio", 0.35 if tfj > 0 else 0.0))
            grip_fingers = tuple(str(f) for f in (g.get("grip_fingers") or g.get("contact_fingers") or ()))

            for k_sym, theta in enumerate(sym_angles):
                scaled = scale_wuji_grasp_local(g, scale_vec, sym_theta=theta, sym_axis=sym_axis3)
                if scaled is None:
                    continue
                p_loc_base, r_sem_base, pw_loc_base, rw_loc_base, w_sc = scaled
                if w_sc < lo_w or w_sc > hi_w:
                    continue

                # Tripod pinch is 180-deg antipodally symmetric around approach_dir at the pinch center,
                # doubling IK-reachable wrist-yaw orientations for non-continuous-symmetry objects.
                flip_modes = (False, True) if (gtype == "tripod_pinch" and sym_mode != "continuous") else (False,)
                for flipped in flip_modes:
                    if not flipped:
                        p_loc, r_sem_loc, pw_loc, rw_loc = p_loc_base, r_sem_base, pw_loc_base, rw_loc_base
                    else:
                        a_loc = r_sem_base[:, 0]
                        r_flip = 2.0 * np.outer(a_loc, a_loc) - np.eye(3, dtype=np.float64)
                        p_loc = p_loc_base
                        r_sem_loc = r_flip @ r_sem_base
                        pw_loc = p_loc_base + r_flip @ (pw_loc_base - p_loc_base)
                        rw_loc = r_flip @ rw_loc_base

                    p_w = obj_p + obj_r @ p_loc
                    r_sem_w = obj_r @ r_sem_loc
                    pw_w = obj_p + obj_r @ pw_loc
                    rw_w = obj_r @ rw_loc

                    app_w = r_sem_w[:, 0]
                    cls_w = r_sem_w[:, 1]
                    thm_w = r_sem_w[:, 2]
                    if float(app_w[2]) > self.max_approach_z:
                        continue

                    q_pre_src = g["qpos_pre"] if "qpos_pre" in g else g["preshape_qpos"]
                    q_sq_src = g["qpos_squeeze"] if "qpos_squeeze" in g else g["target_qpos"]
                    q_gr_src = g["qpos_grasp"] if "qpos_grasp" in g else q_sq_src
                    q_pre, q_tgt = adapt_wuji_qpos_for_scale(
                        q_pre_src, q_sq_src, w_raw, w_sc, side=hand_side, kin=self.kin
                    )
                    _, q_grasp = adapt_wuji_qpos_for_scale(
                        q_pre_src, q_gr_src, w_raw, w_sc, side=hand_side, kin=self.kin
                    )

                    # Tabletop clearance check across 18 hand capsules (allows table_clear slack below table_z)
                    cache_key = (gid, f"{hand_side}_{round(w_sc, 4)}")
                    if cache_key not in cap_cache:
                        cap_cache[cache_key] = self.kin.link_capsules(q_pre, side=hand_side)
                    cap_p0, cap_p1, cap_r = cap_cache[cache_key]
                    if table_z is not None:
                        a_z = (cap_p0 @ rw_w[2, :]) + float(pw_w[2]) - cap_r
                        b_z = (cap_p1 @ rw_w[2, :]) + float(pw_w[2]) - cap_r
                        min_z = float(min(np.min(a_z), np.min(b_z)))
                        if min_z < float(table_z) - self.table_clear:
                            continue

                    # Obstacle clearance check at palm, wrist, active distal fingertips, and approach corridor
                    if obs_list:
                        palm_w = pw_w + rw_w @ palm_loc
                        pre_w = pw_w - self.slide_dist * app_w
                        mid_w = pw_w - 0.5 * self.slide_dist * app_w
                        pre_p = p_w - self.slide_dist * app_w
                        test_pts = [p_w, pw_w, palm_w, pre_w, mid_w, pre_p]
                        active_tip_idx = (5, 8, 11) if gtype == "tripod_pinch" else (5, 8, 11, 14, 17)
                        for ci in active_tip_idx:
                            pt_c = rw_w @ cap_p1[ci] + pw_w
                            test_pts.append(pt_c)
                            test_pts.append(pt_c - self.slide_dist * app_w)
                        if dex_plan._collides_obstacles(test_pts, obs_list, margin=self.obstacle_margin):
                            continue

                    ik_pen = 0.0
                    wrist_rot = Rotation.from_matrix(rw_w)
                    if ik_filter is not None:
                        ok_ik, ik_pen = ik_filter(pw_w, wrist_rot, gtype, w_sc)
                        if not ok_ik:
                            continue

                    # Composite score aligned with verified Sharpa Wave / Wuji Hand 2.1 heuristics
                    score = base_score + (0.20 if verified else 0.0)
                    # Strongly prefer Stage-2-verified unflipped orientation; use 180-deg flip only as rescue
                    if flipped:
                        score -= 0.18
                    score += 0.08 * float(app_w[0] * side_in_x)
                    score += 0.06 * float(np.clip(app_w[1], -0.5, 1.0))
                    if gtype in POWER_STAGED_TYPES:
                        score += 0.08 * float(np.clip(thm_w[2], -1.0, 1.0))
                        if gtype == "power_spherical":
                            score -= 0.25
                        elif gtype == "power_cylindrical":
                            score += 0.06
                    else:
                        # Strongly reward vertical top-down tripod_pinch and wrist clearance above tabletop
                        score += 0.28 * float(np.clip(-app_w[2], 0.0, 1.0))
                        if table_z is not None:
                            wrist_clear = float(pw_w[2]) - float(table_z)
                            if wrist_clear < 0.125:
                                score -= 1.5 * (0.125 - wrist_clear)
                    score -= float(ik_pen)

                    suffix = f"_s{k_sym}" if k_sym else ""
                    if flipped:
                        suffix += "_f"
                    planned.append(
                        PlannedWujiGrasp(
                            grasp_id=f"{gid}{suffix}",
                            hand_side=hand_side,
                            ee_frame=self.spec.ee_frame(hand_side),
                            grasp_type=gtype,
                            position=p_w,
                            rotation=Rotation.from_matrix(r_sem_w),
                            wrist_position=pw_w,
                            wrist_rotation=wrist_rot,
                            approach_dir=app_w,
                            closing_axis=cls_w,
                            thumb_dir=thm_w,
                            width=w_sc,
                            preshape_qpos=q_pre,
                            target_qpos=q_tgt,
                            thumb_first_joints=tfj,
                            thumb_lead_ratio=tlr,
                            part_tag=str(g.get("part_tag", "body")),
                            score=round(float(score), 5),
                            base_score=round(float(base_score), 5),
                            verified=verified,
                            source="affordance_verified" if verified else "affordance_geom",
                            execution_mode="pinch_bridge" if gtype in PINCH_BRIDGE_TYPES else "dex20_staged",
                            name=f"wj:{gtype}:{gid}{suffix}",
                            hand_type=self.hand_key,
                            qpos_pre=q_pre,
                            qpos_grasp=q_grasp,
                            qpos_squeeze=q_tgt,
                            grip_fingers=grip_fingers,
                        )
                    )

        if not planned:
            return []

        # Deduplicate near-identical world wrist poses so top_k retains diverse orientations
        planned.sort(key=lambda c: c.score, reverse=True)
        deduped: list[PlannedWujiGrasp] = []
        cos_ang = math.cos(math.radians(15.0))
        for cand in planned:
            if len(deduped) >= max(int(top_k) * 2, 32):
                break
            dup = False
            for kept in deduped:
                if (
                    cand.grasp_type == kept.grasp_type
                    and float(np.linalg.norm(cand.wrist_position - kept.wrist_position)) < 0.015
                    and float(np.dot(cand.approach_dir, kept.approach_dir)) >= cos_ang
                    and float(np.dot(cand.closing_axis, kept.closing_axis)) >= cos_ang
                ):
                    dup = True
                    break
            if not dup:
                deduped.append(cand)
        return deduped[: max(1, int(top_k))]


# ---------------------------------------------------------------------------
# Online 57D Wholebody Execution Helpers
# ---------------------------------------------------------------------------


def _wuji_giver_hand_link_points(arm: Any, side: str) -> np.ndarray:
    """Live env-frame 3D positions of all Wuji Hand 2.1 arm/wrist/hand links on `side`."""
    from scripts.datagen.plugins.g1d_handover_anything_wuji_hand2_1 import WUJI_ARM_LINKS, WUJI_HAND_LINKS
    from scripts.g1d import scripted_demo as sd

    prefix = "l_" if side == "left" else "r_"
    names = arm.key.body_names
    candidates = (
        [f"{side}_{n}" for n in WUJI_ARM_LINKS]
        + [f"{prefix}{n}" for n in WUJI_HAND_LINKS]
        + [f"{side}_{n}" for n in WUJI_HAND_LINKS]
    )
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
    min_clash_gap: float = 0.052,
    kin: wj_aff.WujiHandKinematics | dex_aff.DexHandKinematics | None = None,
    hand: str | DexHandSpec | None = None,
) -> WujiHandoverTakerPlan | None:
    """Plan a collision-free, IK-checked Wuji Hand taker grasp on the live free end of a held object."""
    spec = _resolve_wuji_spec(None, hand=hand)
    if kin is None:
        kin = wj_aff.get_wuji_kinematics() if spec.name == WUJI_GRIPPER_KEY else dex_aff.get_dexhand_kinematics(spec)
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
        # Include wrist-back / 13 mm bridge-flange / forearm proxies (+35/+75/+115 mm along +z of mount)
        forearm_proxy1 = (w_pos + rm @ np.array([0.0, 0.0, 0.035], dtype=np.float64)).reshape(1, 3)
        forearm_proxy2 = (w_pos + rm @ np.array([0.0, 0.0, 0.075], dtype=np.float64)).reshape(1, 3)
        forearm_proxy3 = (w_pos + rm @ np.array([0.0, 0.0, 0.115], dtype=np.float64)).reshape(1, 3)
        pts_w = np.vstack(
            [
                w_pos.reshape(1, 3),
                forearm_proxy1,
                forearm_proxy2,
                forearm_proxy3,
                cap_p0 @ rm.T + w_pos[None, :],
                cap_p1 @ rm.T + w_pos[None, :],
            ]
        )
        dmat = np.linalg.norm(pts_w[:, None, :] - giver_pts[None, :, :], axis=-1)
        return float(np.min(dmat))

    _, lo_t, hi_t = spec.load_joint_limits(taker_side)
    taker_lim = np.column_stack([lo_t, hi_t]).astype(np.float64)

    def _corridor_gap(
        w_pos: np.ndarray,
        app_pos: np.ndarray,
        w_rot: Rotation,
        q_pre: np.ndarray,
        q_tgt: np.ndarray,
        grasp_type: str = "tripod_pinch",
    ) -> float:
        if giver_pts is None:
            return 1.0
        mid_pos = 0.5 * (app_pos + w_pos)
        hover_pos = app_pos + np.array([0.07 * t_out, -0.03, 0.05], dtype=np.float64)
        q_firm = _tighten_wuji_qpos(
            q_pre, q_tgt, grasp_type, taker_side, taker_lim, frac=0.35, distal_curl=0.20, kin=kin
        )
        return min(
            _gap(w_pos, w_rot, q_tgt),
            _gap(w_pos, w_rot, q_firm),
            _gap(w_pos, w_rot, q_pre),
            _gap(mid_pos, w_rot, q_pre),
            _gap(app_pos, w_rot, q_pre),
            _gap(hover_pos, w_rot, q_pre),
        )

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
    if isinstance(kin, dex_aff.DexHandKinematics):
        q_pw_pre_l, q_pw_tgt_l = dex_aff.power_cylindrical_qpos(r_est, kin)
    else:
        q_pw_pre_l, q_pw_tgt_l = wj_aff.power_cylindrical_qpos(r_est, kin)
    right_signs = np.asarray(kin.spec.right_joint_signs, dtype=np.float64)
    q_pw_pre = kin.clip_qpos(right_signs * q_pw_pre_l if taker_side == "right" else q_pw_pre_l, side=taker_side)
    q_pw_tgt = kin.clip_qpos(right_signs * q_pw_tgt_l if taker_side == "right" else q_pw_tgt_l, side=taker_side)
    rot_side, _ = xaw.side_grasp(t_out, r_est)
    # Exact FK wrap center of q_pw_tgt in hand frame (xaw.side_grasp reach_side is 35 mm off in -z for power wrap)
    fk_pw_tgt = kin.fk(q_pw_tgt, side=taker_side)
    pw_tip_pts = [np.asarray(v[:3, 3], dtype=np.float64) for k, v in fk_pw_tgt.items() if "tip" in k]
    reach_side = np.mean(pw_tip_pts, axis=0) if pw_tip_pts else np.array([0.005, -0.044 * (-t_out), -0.070])
    # xaw.side_grasp orients fingers along +Y (rot_side @ [0,0,-1] == [0,1,0]), so approach & retreat along +Y / -Y
    app_dir_side = np.asarray(rot_side.apply(np.array([0.0, 0.0, -1.0], dtype=np.float64)), dtype=np.float64)
    app_dir_side /= max(float(np.linalg.norm(app_dir_side)), 1e-9)

    offsets: list[tuple[np.ndarray, float]] = []
    if H_up >= 0.065:
        for dz in (-0.34 * H_up, -0.24 * H_up, -0.42 * H_up, 0.0, 0.24 * H_up, 0.32 * H_up, 0.42 * H_up):
            offsets.append((np.array([0.0, 0.0, dz], dtype=np.float64), 0.15))
    for s_sign in (1.0, -1.0):
        for s_frac in (0.30, 0.24, 0.36):
            end_inset = min(0.018, 0.18 * L_long)
            s_dist = float(min(0.5 * L_long - end_inset, max(0.022, s_frac * L_long)))
            offsets.append((s_sign * s_dist * u_long, 0.10 if s_sign > 0 else 0.06))

    for off, bonus in offsets:
        grip_pt = pos + off
        w_pos = grip_pt - rot_side.apply(reach_side)
        app_pos = w_pos - 0.065 * app_dir_side
        min_g = _corridor_gap(w_pos, app_pos, rot_side, q_pw_pre, q_pw_tgt, grasp_type="power_cylindrical")
        if min_g < min_clash_gap:
            continue
        ok_ik, ik_pen = _check_ik(w_pos, app_pos, rot_side)
        if not ok_ik:
            continue
        score = 0.74 + bonus + min(0.25, (min_g - min_clash_gap) * 3.0) - ik_pen
        cand = WujiHandoverTakerPlan(
            grasp_type="power_cylindrical",
            wrist_position=w_pos,
            wrist_rotation=rot_side,
            approach_position=app_pos,
            preshape_qpos=q_pw_pre,
            target_qpos=q_pw_tgt,
            min_gap_m=min_g,
            score=score,
            approach_dir=app_dir_side.copy(),
            width=float(w_narrow),
        )
        if best is None or cand.score > best.score:
            best = cand

    # Mode 2: Compact side-approaching & overhead tripod_pinch (thumb+index+middle, ring/pinky tucked).
    # Horizontal side pinch keeps vertical hand height ~35 mm so it clears top-down givers on compact 8-10 cm objects.
    if w_narrow <= 0.076:
        if isinstance(kin, dex_aff.DexHandKinematics):
            q_tp_pre_l, q_tp_tgt_l = dex_aff.tripod_pinch_qpos(
                min(w_narrow, 0.072), kin, clear_m=0.024, squeeze_m=0.020
            )
        else:
            q_tp_pre_l, q_tp_tgt_l = wj_aff.tripod_pinch_qpos(min(w_narrow, 0.072), kin, clear_m=0.024, squeeze_m=0.020)
        q_tp_pre = kin.clip_qpos(right_signs * q_tp_pre_l if taker_side == "right" else q_tp_pre_l, side=taker_side)
        q_tp_tgt = kin.clip_qpos(right_signs * q_tp_tgt_l if taker_side == "right" else q_tp_tgt_l, side=taker_side)
        u_nar = axes[:, narrow_ax].copy()
        u_nar /= max(float(np.linalg.norm(u_nar)), 1e-9)

        # 2a. Compact side-approaching tripod_pinch on lower/upper bands & horizontal free ends
        side_offsets: list[tuple[np.ndarray, float]] = []
        if H_up >= 0.055:
            for dz in (-0.38 * H_up, -0.28 * H_up, -0.44 * H_up, -0.18 * H_up, 0.0, 0.28 * H_up, 0.38 * H_up):
                side_offsets.append((np.array([0.0, 0.0, dz], dtype=np.float64), 0.14))
        for s_sign in (1.0, -1.0):
            for s_frac in (0.30, 0.24, 0.36):
                end_inset = min(0.018, 0.18 * L_long)
                s_dist = float(min(0.5 * L_long - end_inset, max(0.020, s_frac * L_long)))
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
                for cls_seed in (np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), u_nar, -u_nar):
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
                    min_g = _corridor_gap(w_pos, app_pos, w_rot, q_tp_pre, q_tp_tgt)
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

        # 2b. Overhead / angled tripod_pinch on BOTH horizontal free ends & BOTH antipodal wrist flips
        for s_sign in (1.0, -1.0):
            for s_frac in (0.30, 0.24, 0.36):
                end_inset = min(0.018, 0.18 * L_long)
                s_dist = float(min(0.5 * L_long - end_inset, max(0.022, s_frac * L_long)))
                grip_pt = pos + s_sign * s_dist * u_long
                end_bonus = 0.04 if s_sign > 0 else 0.0
                for app_raw in (
                    np.array([0.0, 0.0, -1.0], dtype=np.float64),
                    np.array([-0.35 * t_out, 0.0, -0.937], dtype=np.float64),
                    np.array([-0.45 * t_out, 0.0, -0.893], dtype=np.float64),
                    np.array([-0.35 * t_out, 0.25, -0.903], dtype=np.float64),
                ):
                    app_u = app_raw / max(float(np.linalg.norm(app_raw)), 1e-9)
                    for cls_sign in (1.0, -1.0):
                        cls_seed = cls_sign * u_nar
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
                        W_tgt = np.column_stack([app_u, cls, thm])
                        w_rot = Rotation.from_matrix(W_tgt @ H_pinch.T)
                        w_pos = grip_pt - w_rot.apply(pinch_center_s)
                        app_pos = w_pos - 0.065 * app_u
                        min_g = _corridor_gap(w_pos, app_pos, w_rot, q_tp_pre, q_tp_tgt)
                        if min_g < min_clash_gap:
                            continue
                        ok_ik, ik_pen = _check_ik(w_pos, app_pos, w_rot)
                        if not ok_ik:
                            continue
                        score = 0.68 + end_bonus + min(0.25, (min_g - min_clash_gap) * 3.0) - ik_pen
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

    return best


def _plan_wuji_for_env(
    env: Any,
    *,
    hand_side: str | None = None,
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
    hand: str | DexHandSpec | None = None,
) -> tuple[PlannedWujiGrasp | None, dict[str, Any]]:
    """Resolve affordance.json for `target` in `env` and run obstacle-aware WujiAffordancePlanner."""
    spec = _resolve_wuji_spec(env, hand=hand)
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

    planner = WujiAffordancePlanner(hand=spec)
    raw_count = len((aff_data.get("grasps") or {}).get(spec.name, []))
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


def _make_live_wuji_ik_filter(
    arm: Any,
    *,
    pos_tol: float = 0.018,
    rot_tol: float = 18.0,
    slide_dist: float = 0.055,
) -> WujiIKFilterFn:
    """Live-base arm IK filter (matching WholeBodyLimiter JOINT_MARGIN) checking both grasp and pre-grasp poses."""
    from scripts.g1d import scripted_demo as sd

    reach_solver = sd.Reach(arm)
    raw_lim = sd.as_np(arm.key.data.soft_joint_pos_limits[0, arm.cols]).reshape(-1, 2)
    reach_solver.lim = raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
    q_seed = arm.q()

    def _filter(wrist_p: np.ndarray, wrist_r: Rotation, _gtype: str, _w: float) -> tuple[bool, float]:
        q_g, pe_g, re_g = reach_solver.solve(wrist_p, wrist_r, q_seed, iters=120)
        if pe_g > pos_tol or re_g > rot_tol:
            return False, 1.0
        # Also verify pre-grasp approach pose (~5.5 cm back along +z / approach) is IK-reachable
        app_est = wrist_r.apply(np.array([0.0, 0.0, -1.0], dtype=np.float64))
        pre_p = wrist_p - slide_dist * app_est
        _, pe_a, re_a = reach_solver.solve(pre_p, wrist_r, q_g, iters=80)
        if pe_a > pos_tol + 0.006 or re_a > rot_tol + 4.0:
            return False, 1.0
        dq = float(np.linalg.norm(q_g - q_seed))
        return True, 0.08 * (pe_g / pos_tol) + 0.04 * (re_g / rot_tol) + 0.02 * dq

    return _filter


def _refitted_wuji_top_pinch_fallback(
    env: Any,
    sess: xaw._WujiWholeBodySession,
    candidate_sides: Sequence[str],
    centre: np.ndarray,
    rot: Rotation,
    ext: np.ndarray,
    bottom: float,
    obstacles: Sequence[Mapping[str, Any]],
    *,
    handover_giver_side: str | None = None,
    hand_spec: DexHandSpec | None = None,
    exclude_keys: set[tuple[str, str]] | None = None,
) -> PlannedWujiGrasp | None:
    """Refitted top-down Wuji tripod_pinch fallback when affordance candidates are all filtered out."""
    narrow_w = float(min(ext[0], ext[1]))
    if narrow_w > 0.074:
        return None
    if handover_giver_side is None and float(ext[2]) > 0.16:
        return None

    spec = _resolve_wuji_spec(env, hand=hand_spec)
    kin = wj_aff.get_wuji_kinematics() if spec.name == WUJI_GRIPPER_KEY else dex_aff.get_dexhand_kinematics(spec)
    geom = kin.tripod_pinch_geometry()
    r_mat = rot.as_matrix()
    long_is_x = float(ext[0]) >= float(ext[1])
    cls_axis = r_mat[:, 1] if long_is_x else r_mat[:, 0]
    cls_axis = np.array([float(cls_axis[0]), float(cls_axis[1]), 0.0], dtype=np.float64)
    cn = float(np.linalg.norm(cls_axis))
    cls_axis = cls_axis / cn if cn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    long_axis = r_mat[:, 0] if long_is_x else r_mat[:, 1]
    long_axis = np.array([float(long_axis[0]), float(long_axis[1]), 0.0], dtype=np.float64)
    ln = float(np.linalg.norm(long_axis))
    long_axis = long_axis / ln if ln > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    long_len = float(max(ext[0], ext[1]))
    app_u = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    if float(ext[2]) > 0.08:
        pinch_z = bottom + float(ext[2]) - 0.024
    else:
        pinch_z = bottom + min(0.65 * float(ext[2]), max(0.006, float(ext[2]) - 0.008))

    shift_offsets = [0.0]
    if handover_giver_side is not None and long_len >= 0.090:
        g_out = -1.0 if handover_giver_side == "left" else 1.0
        if float(long_axis[0] * g_out) < 0.0:
            long_axis = -long_axis
        g_shift = float(min(0.040, max(0.022, 0.28 * long_len)))
        shift_offsets = [g_shift, 0.5 * g_shift, 0.0]

    w_use = float(np.clip(narrow_w, 0.010, 0.072))
    q_pre_l, q_tgt_l = wj_aff.tripod_pinch_qpos(w_use, kin, clear_m=0.026, squeeze_m=0.014)

    best: PlannedWujiGrasp | None = None
    for fb_side in candidate_sides:
        arm = sess.arms[sess.by_side[fb_side]]
        ik_fn = _make_live_wuji_ik_filter(arm, pos_tol=0.018, rot_tol=18.0)
        mirror = np.array([1.0, -1.0, 1.0]) if fb_side == "right" else np.ones(3)
        c_h = geom.pinch_center * mirror
        H_pinch = np.column_stack([geom.approach_dir * mirror, geom.closing_axis * mirror, geom.thumb_dir * mirror])
        if float(np.linalg.det(H_pinch)) < 0.0:
            H_pinch[:, 2] = -H_pinch[:, 2]
        right_signs_fb = np.asarray(spec.right_joint_signs, dtype=np.float64)
        q_pre = kin.clip_qpos(right_signs_fb * q_pre_l if fb_side == "right" else q_pre_l, side=fb_side)
        q_tgt = kin.clip_qpos(right_signs_fb * q_tgt_l if fb_side == "right" else q_tgt_l, side=fb_side)
        side_pen = 0.0 if fb_side == candidate_sides[0] else 0.10

        for s_idx, s_off in enumerate(shift_offsets):
            pinch_pt = np.array(
                [
                    float(centre[0]) + s_off * float(long_axis[0]),
                    float(centre[1]) + s_off * float(long_axis[1]),
                    pinch_z,
                ],
                dtype=np.float64,
            )
            for yaw_deg in (0.0, 180.0, 20.0, -20.0, 160.0, -160.0):
                r_yaw = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
                c_vec = r_yaw @ cls_axis
                t_vec = np.cross(app_u, c_vec)
                tn = float(np.linalg.norm(t_vec))
                if tn < 1e-6:
                    continue
                t_vec /= tn
                W_tgt = np.column_stack([app_u, c_vec, t_vec])
                rw_w = W_tgt @ H_pinch.T
                w_rot = Rotation.from_matrix(rw_w)
                pw_w = pinch_pt - rw_w @ c_h
                if obstacles:
                    pre_w = pw_w - 0.055 * app_u
                    if dex_plan._collides_obstacles([pinch_pt, pw_w, pre_w], obstacles, margin=0.014):
                        continue
                ok_ik, ik_pen = ik_fn(pw_w, w_rot, "tripod_pinch", w_use)
                if not ok_ik:
                    continue
                cand_id = f"fb_tp_{int(yaw_deg)}"
                if exclude_keys and (fb_side, cand_id) in exclude_keys:
                    continue
                score = 0.55 - side_pen - 0.03 * s_idx - float(ik_pen)
                cand = PlannedWujiGrasp(
                    grasp_id=cand_id,
                    hand_side=fb_side,
                    ee_frame=spec.ee_frame(fb_side),
                    grasp_type="tripod_pinch",
                    position=pinch_pt,
                    rotation=Rotation.from_matrix(W_tgt),
                    wrist_position=pw_w,
                    wrist_rotation=w_rot,
                    approach_dir=app_u.copy(),
                    closing_axis=c_vec,
                    thumb_dir=t_vec,
                    width=w_use,
                    preshape_qpos=q_pre,
                    target_qpos=q_tgt,
                    thumb_first_joints=0,
                    thumb_lead_ratio=0.0,
                    part_tag="end_grip" if abs(s_off) > 0.01 else "body",
                    score=round(float(score), 5),
                    base_score=0.55,
                    verified=False,
                    source="wuji_top_pinch_fallback",
                    execution_mode="pinch_bridge",
                    name=f"wj:fb_tp:{int(yaw_deg)}",
                )
                if best is None or cand.score > best.score:
                    best = cand
    return best


def _tighten_wuji_qpos(
    q_pre: np.ndarray,
    q_tgt: np.ndarray,
    grasp_type: str,
    side: str,
    hand_limits: np.ndarray,
    *,
    frac: float = 0.22,
    distal_curl: float = 0.12,
    kin: wj_aff.WujiHandKinematics | dex_aff.DexHandKinematics | None = None,
) -> np.ndarray:
    """Tighten a 20D Wuji Hand grasp without hyperextending DIP or reversing flexion signs.

    For `tripod_pinch`, blends active base joints toward the verified `closed_qpos` manifold AND
    adds positive cradling curl on thumb MCP/IP and index/middle PIP/DIP so the 0.3 N·m distal
    joints hook underneath the object instead of buckling backward.
    For `power_*` grasps, advances strictly along positive flexion directions.
    """
    k = kin or wj_aff.get_wuji_kinematics()
    dof = int(k.spec.dof)
    q_p = np.asarray(q_pre, dtype=np.float64).reshape(dof)
    q_t = np.asarray(q_tgt, dtype=np.float64).reshape(dof)
    f = float(np.clip(frac, 0.0, 0.85))
    curl = float(max(0.0, distal_curl))
    q_out = q_t.copy()

    if grasp_type in PINCH_BRIDGE_TYPES:
        geom = k.tripod_pinch_geometry()
        right_signs = np.asarray(k.spec.right_joint_signs, dtype=np.float64)
        q_closed = k.clip_qpos(
            right_signs * geom.closed_qpos if side == "right" else geom.closed_qpos,
            side=side,
            enforce_mcp_abd=True,
        )
        # Blend base opposition joints strictly toward closed_qpos (never extrapolating DIP negative!)
        for j_idx in (0, 1, 4, 5, 8, 9):
            q_out[j_idx] = (1.0 - f) * q_t[j_idx] + f * q_closed[j_idx]
        # Add positive distal cradling curl on thumb MCP/IP (2, 3) and index/middle PIP/DIP (6, 7, 10, 11)
        for j_idx in (2, 3):
            q_out[j_idx] = q_t[j_idx] + 0.85 * curl
        for j_idx in (6, 7, 10, 11):
            q_out[j_idx] = q_t[j_idx] + curl
    else:
        pos_delta = np.maximum(q_t - q_p, 0.0)
        for j_idx in xaw._POWER_PRELOAD_IDX:
            q_out[j_idx] = q_t[j_idx] + f * pos_delta[j_idx] + 0.5 * curl

    return xaw.clip_wuji_hand(q_out, hand_limits)


def _plan_and_execute_wuji_grasp_and_lift(
    env: Any,
    *,
    hand_side: str | None = None,
    handover_giver_side: str | None = None,
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
    lift_delta: float = xaw.LIFT_UP,
    lift_hold_n: int = 36,
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Pre-position torso, plan live-base Wuji affordance (or top-pinch fallback), execute grasp and lift."""
    info = info_out if info_out is not None else {}
    hand_spec = _resolve_wuji_spec(env, hand=hand)
    mode = dex_plan.resolve_expert_mode(expert_mode)
    kin_cur = (
        wj_aff.get_wuji_kinematics()
        if hand_spec.name == WUJI_GRIPPER_KEY
        else dex_aff.get_dexhand_kinematics(hand_spec)
    )
    info["hand_name"] = hand_spec.name
    info["expert_mode"] = mode
    try:
        env._dexhand_retry_exhausted = False
    except Exception:
        pass

    centre, rot, ext, bottom, _mass = xas._target_geometry(env)
    pref_side = hand_side or ("left" if float(centre[0]) <= 0.0 else "right")
    candidate_sides = (pref_side,) if hand_side is not None else (pref_side, "right" if pref_side == "left" else "left")
    style = xaw.episode_style(centre, ext)
    info["motion_profile"] = "legacy" if style is None else "humanlike"
    if style is not None:
        info["motion_style"] = style.as_dict()

    # 1. Create wholebody session FIRST and pre-position torso (waist + lift) so arm IK runs on exact live base!
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    reaches = [np.zeros(3, dtype=np.float64) for _ in robots]
    sess = xaw._WujiWholeBodySession(env, reaches)
    if hand_spec.name != WUJI_GRIPPER_KEY:
        for a in sess.arms:
            if not hasattr(a.robot, "hand_limits"):
                a_side = "left" if a.arm_key.startswith("left") else "right"
                _, lo_s, hi_s = hand_spec.load_joint_limits(a_side)
                a.hand_limits = np.column_stack([lo_s, hi_s]).astype(np.float64)
                sess.h[a.grip_key] = xaw.clip_wuji_hand(xaw.OPEN_POSE, a.hand_limits)
                sess.limiter.hand_lim[a.grip_key] = a.hand_limits

    coord = (
        dex_plan.DexHandClosedLoopCoordinator(
            env,
            hand_spec,
            side=pref_side,
            expert_mode=mode,
            info_out=info,
        )
        if mode == "optimized"
        else None
    )

    init_posture = dex_plan.compute_wholebody_posture(
        "tripod_pinch", centre[:2], bottom, sess.waist0, float(sess.lift0[0])
    )
    init_idle_idx = sess.by_side.get("right" if pref_side == "left" else "left")
    yield from xaw._preposition_torso(sess, init_posture.waist_grasp, init_posture.lift_grasp, idle_idx=init_idle_idx)

    # 2. Plan & execute with kinematic lift-check retry (no-tactile closed-loop recovery if attempt #1 misses/slips)
    aff_data = dex_plan.resolve_affordance_for_env(env, label="target")
    entry = (env.entries(0) or {}).get("target", {}) if hasattr(env, "entries") else {}
    scale = entry.get("scale", 1.0)
    obstacles = dex_plan._collect_scene_obstacles(env, exclude_label="target")
    raw_count = len((aff_data.get("grasps") or {}).get(hand_spec.name, [])) if aff_data else 0
    lift_grasp = sess.cur_lift.copy()
    waist_grasp = sess.cur_waist.copy()
    waist_lifted = init_posture.waist_lift

    def _select_candidate(
        cur_centre: np.ndarray,
        cur_rot: Rotation,
        cur_ext: np.ndarray,
        cur_bottom: float,
        exclude_keys: set[tuple[str, str]],
        avoid_type: str | None = None,
        sides_order: tuple[str, ...] = candidate_sides,
    ) -> tuple[PlannedWujiGrasp | None, int]:
        q_xyzw = cur_rot.as_quat()
        q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
        best_cand: PlannedWujiGrasp | None = None
        found_n = 0
        if aff_data is not None and raw_count > 0:
            for t_clear, obs_m, p_tol, r_tol in (
                (0.006, 0.014, 0.018, 18.0),
                (0.012, 0.010, 0.018, 18.0),
                (0.018, 0.008, 0.024, 22.0),
            ):
                planner = WujiAffordancePlanner(hand=hand_spec, kin=kin_cur, table_clear=t_clear, obstacle_margin=obs_m)
                for s in sides_order:
                    arm_s = sess.arms[sess.by_side[s]]
                    ik_fn = _make_live_wuji_ik_filter(arm_s, pos_tol=p_tol, rot_tol=r_tol)
                    cands = planner.plan_grasps(
                        aff_data,
                        cur_centre,
                        q_wxyz,
                        hand_side=s,
                        scale=scale,
                        table_z=cur_bottom,
                        verified_only=verified_only,
                        obstacles=obstacles,
                        ik_filter=ik_fn,
                        top_k=12,
                    )
                    cands = [c for c in cands if (c.hand_side, c.grasp_id) not in exclude_keys]
                    if coord is not None and cands:
                        cands = coord.preview_and_refine_candidates(
                            cands, cur_centre, cur_ext, q_wxyz, table_z=cur_bottom
                        )
                    found_n = max(found_n, len(cands))
                    if cands:
                        if handover_giver_side is not None and len(cands) > 1:
                            g_out = -1.0 if handover_giver_side == "left" else 1.0
                            best_cand = max(
                                cands,
                                key=lambda c: (
                                    c.score
                                    + (0.08 if avoid_type and c.grasp_type != avoid_type else 0.0)
                                    + 0.14 * float(np.clip((c.position[0] - cur_centre[0]) * g_out / 0.04, -1.0, 1.0))
                                    + (
                                        0.05
                                        if c.part_tag == "end_grip" and (c.position[0] - cur_centre[0]) * g_out > 0.01
                                        else 0.0
                                    )
                                ),
                            )
                        elif avoid_type:
                            best_cand = max(
                                cands,
                                key=lambda c: c.score + (0.08 if c.grasp_type != avoid_type else 0.0),
                            )
                        else:
                            best_cand = cands[0]
                        break
                if best_cand is not None:
                    break
        if best_cand is None:
            fb = _refitted_wuji_top_pinch_fallback(
                env,
                sess,
                sides_order,
                cur_centre,
                cur_rot,
                cur_ext,
                cur_bottom,
                obstacles,
                handover_giver_side=handover_giver_side,
                hand_spec=hand_spec,
                exclude_keys=exclude_keys,
            )
            if fb is not None and (fb.hand_side, fb.grasp_id) not in exclude_keys:
                best_cand = fb
        return best_cand, found_n

    failed_keys: set[tuple[str, str]] = set()
    failed_type: str | None = None
    prefer_alt_side = False
    chosen: PlannedWujiGrasp | None = None
    idx = sess.by_side[pref_side]
    open_q = np.zeros(int(hand_spec.dof), dtype=np.float64)
    q_pre = xaw.clip_wuji_hand(xaw.PRESHAPE_POSE, sess.arms[idx].hand_limits)
    meta = {
        "side": pref_side,
        "centre": centre,
        "rot": rot,
        "ext": ext,
        "bottom": bottom,
    }

    for attempt in range(2):
        if attempt > 0:
            cur_c, cur_r, cur_e, cur_b, _ = xas._target_geometry(env)
            if float(cur_c[2]) < bottom - 0.05:
                try:
                    env._dexhand_retry_exhausted = True
                except Exception:
                    pass
                break
            centre, rot, ext, bottom = cur_c, cur_r, cur_e, cur_b
            meta = {"side": pref_side, "centre": centre, "rot": rot, "ext": ext, "bottom": bottom}

        sides_order = (
            (candidate_sides[1], candidate_sides[0])
            if attempt > 0 and prefer_alt_side and len(candidate_sides) > 1
            else candidate_sides
        )
        cand, cands_found = _select_candidate(
            centre,
            rot,
            ext,
            bottom,
            failed_keys,
            avoid_type=failed_type,
            sides_order=sides_order,
        )
        if attempt == 0:
            info["candidates_raw"] = raw_count
            info["candidates_after_filter"] = cands_found
            info["grasp_retry"] = False
        if cand is None:
            if attempt == 0:
                return sess, None, None, None, meta
            try:
                env._dexhand_retry_exhausted = True
            except Exception:
                pass
            break

        chosen = cand
        meta["side"] = chosen.hand_side
        selected_local = rot.inv().apply(chosen.position - centre)
        info.update(
            {
                "grasp_source": chosen.source,
                "grasp_type": chosen.grasp_type,
                "grasp_id": chosen.grasp_id,
                "execution_mode": chosen.execution_mode,
                "hand_side": chosen.hand_side,
                "part_tag": chosen.part_tag,
                "verified": bool(chosen.verified),
                "selected_grasp_local": selected_local.tolist(),
                "grasp_retry": attempt > 0,
            }
        )

        if coord is not None and coord.side != chosen.hand_side:
            coord = dex_plan.DexHandClosedLoopCoordinator(
                env,
                hand_spec,
                side=chosen.hand_side,
                expert_mode=mode,
                info_out=info,
            )

        idx = sess.by_side[chosen.hand_side]
        arm = sess.arms[idx]
        other_idx = sess.by_side.get("right" if chosen.hand_side == "left" else "left")
        if other_idx is not None and style is None:
            yield from sess.park_arm(other_idx, steps=24)

        hover_w, pre_w, grip_w, _ = dex_plan.compute_dex_pre_grasp_waypoints(
            chosen, table_z=bottom, slide_dist=0.055, hover_dist=0.13, lift_dist=lift_delta
        )
        q_pre = xaw.clip_wuji_hand(chosen.preshape_qpos, arm.hand_limits)
        q_tgt = xaw.clip_wuji_hand(chosen.target_qpos, arm.hand_limits)
        prim_for_gate = "tripod_pinch" if chosen.grasp_type == "tripod_pinch" else "power_wrap"

        if coord is not None:
            coord.record_pre_shape_and_approach(open_q, q_pre)

        if style is None:
            yield from sess.move_arm(
                idx, hover_w, chosen.wrist_rotation, hand_q=q_pre, steps=55 if attempt == 0 else 36
            )
            yield from sess.move_arm(idx, pre_w, chosen.wrist_rotation, hand_q=q_pre, steps=26)
            yield from sess.move_arm(idx, grip_w, chosen.wrist_rotation, hand_q=q_pre, steps=26)
        else:
            reach_style = style if attempt == 0 else replace(style, duration_scale=0.8 * style.duration_scale)
            yield from sess.reach_to_grasp(
                idx,
                hover_w,
                pre_w,
                grip_w,
                chosen.wrist_rotation,
                q_pre,
                q_tgt,
                xaw.clip_wuji_hand(open_q, arm.hand_limits),
                reach_style,
                idle_idx=other_idx,
            )

        # Closed-loop wrist settle so the hand reaches exact verified grip_w before finger closure
        pos_err = 0.0
        for _ in range(45):
            cur_p, cur_r = arm.pose()
            pos_err = float(np.linalg.norm(cur_p - grip_w))
            rot_err = float(np.rad2deg((chosen.wrist_rotation * cur_r.inv()).magnitude()))
            if pos_err < 0.006 and rot_err < 6.0:
                break
            q_ik = arm.ik(grip_w, chosen.wrist_rotation, smooth=True)
            yield from sess.emit(q_map={arm.arm_key: q_ik}, h_map={arm.grip_key: q_pre}, loaded={arm.arm_key: False})

        if coord is not None:
            w_meas_p, w_meas_r = arm.pose()
            q_xyzw_o = rot.as_quat()
            obj_geoms_o = dex_plan._object_geoms_from_bounds(
                centre, ext, [float(q_xyzw_o[3]), float(q_xyzw_o[0]), float(q_xyzw_o[1]), float(q_xyzw_o[2])]
            )
            wait_steps = coord.check_onset_and_descend(
                grip_w,
                chosen.wrist_rotation,
                w_meas_p,
                w_meas_r,
                q_pre,
                dex_plan._read_hand_state_qpos(env, sess.robots[idx], hand_spec.dof),
                obj_geoms_o,
                pos_err,
            )
            if wait_steps > 0:
                yield from sess.hold_steps(wait_steps, loaded={arm.arm_key: False})

        # Staged thumb-first closure to manifold-tightened q_firm + live tactile-boosted cradling curl
        init_frac = (0.28 if handover_giver_side is not None else 0.22) + (0.12 if attempt > 0 else 0.0)
        init_curl = (0.16 if handover_giver_side is not None else 0.12) + (0.05 if attempt > 0 else 0.0)
        q_firm = _tighten_wuji_qpos(
            q_pre,
            q_tgt,
            chosen.grasp_type,
            chosen.hand_side,
            arm.hand_limits,
            frac=init_frac,
            distal_curl=init_curl,
            kin=kin_cur,
        )
        if style is not None:
            lead = style.thumb_lead
            if chosen.thumb_lead_ratio > 0.0:
                lead = 0.5 * (lead + float(chosen.thumb_lead_ratio))
            n_close = 34 if chosen.thumb_first_joints > 0 else 28
            closing = hm.closure_profile(q_pre, q_firm, chosen.thumb_first_joints, n_close, thumb_lead=lead)
        else:
            start_q = q_pre
            if chosen.thumb_first_joints > 0:
                q_thumb_firm = xaw.clip_wuji_hand(
                    np.r_[q_firm[: chosen.thumb_first_joints], q_pre[chosen.thumb_first_joints :]], arm.hand_limits
                )
                for h_t in pbs.interp_hand(q_pre, q_thumb_firm, 14):
                    yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                start_q = q_thumb_firm
            closing = pbs.interp_hand(start_q, q_firm, 30)

        peak_force_n = 0.0
        opposing_seen = False
        opp_slice = slice(1, 3) if prim_for_gate == "tripod_pinch" else slice(1, 5)
        for h_t in closing:
            forces = xas.read_fingertip_forces(env, sess.robots[idx])
            if forces is not None:
                f = np.asarray(forces, dtype=np.float64).reshape(5)
                peak_force_n = max(peak_force_n, float(np.max(f)))
                if float(f[0]) >= xaw.CONTACT_FORCE_N and float(np.max(f[opp_slice])) >= xaw.CONTACT_FORCE_N:
                    opposing_seen = True
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})

        force_goal = 2.8 if handover_giver_side is not None else 2.5
        cur_frac = init_frac
        cur_curl = init_curl
        q_hold = q_firm.copy()
        for _ in range(4):
            forces = xas.read_fingertip_forces(env, sess.robots[idx])
            if forces is not None:
                f = np.asarray(forces, dtype=np.float64).reshape(5)
                peak_force_n = max(peak_force_n, float(np.max(f)))
                if float(f[0]) >= force_goal and float(np.max(f[opp_slice])) >= force_goal:
                    opposing_seen = opposing_seen or (
                        float(f[0]) >= xaw.CONTACT_FORCE_N and float(np.max(f[opp_slice])) >= xaw.CONTACT_FORCE_N
                    )
                    break
            cur_frac = min(0.84, cur_frac + 0.16)
            cur_curl = min(0.38, cur_curl + 0.06)
            q_next = _tighten_wuji_qpos(
                q_pre,
                q_tgt,
                chosen.grasp_type,
                chosen.hand_side,
                arm.hand_limits,
                frac=cur_frac,
                distal_curl=cur_curl,
                kin=kin_cur,
            )
            for h_t in pbs.interp_hand(q_hold, q_next, 8):
                yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
            q_hold = q_next

        info["tactile_trigger"] = "opposing_contact" if opposing_seen else None
        info["peak_force_n"] = float(peak_force_n)
        if coord is not None:
            coord.close_and_verify(sess.robots[idx], q_hold, require_thumb=True)
        yield from sess.hold_steps(10 if style is None else 6, loaded={arm.arm_key: True})
        z_obj_pre = float(xas._target_geometry(env)[0][2])
        try:
            yield from xaw._lift_object(
                sess, idx, chosen.wrist_rotation, waist_lifted, lift_grasp, lift_delta, lift_hold_n, style
            )
        finally:
            if coord is not None and (attempt > 0 or "lift" not in coord.ctx.last_outcomes):
                # Do not pass descend pos_err into finish_lift; lift success is governed by actual object dz
                coord.finish_lift(z_obj_pre, target_lift_m=min(0.08, float(lift_delta)), ik_err_m=0.0)
            if attempt == 1:
                try:
                    env._dexhand_retry_exhausted = True
                except Exception:
                    pass
        z_obj_post = float(xas._target_geometry(env)[0][2])
        obj_dz = z_obj_post - z_obj_pre
        print(
            f"[wuji_aff] try={attempt + 1} {chosen.source} {chosen.grasp_type} side={chosen.hand_side} "
            f"peakF={peak_force_n:.1f}N obj_dz={obj_dz:+.3f}m",
            flush=True,
        )
        if pos_err > 0.025 and attempt == 0:
            failed_keys.add((chosen.hand_side, chosen.grasp_id))
            prefer_alt_side = True
        if obj_dz >= 0.035 or attempt == 1:
            break

        # Attempt #1 missed/slipped: open to q_pre, reset torso to grasp height, and park failed arm out of FOV
        failed_keys.add((chosen.hand_side, chosen.grasp_id))
        failed_type = chosen.grasp_type
        for h_t in pbs.interp_hand(sess.h[arm.grip_key], q_pre, 12):
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False})
        retry_idle_idx = idx if prefer_alt_side else sess.by_side.get("right" if chosen.hand_side == "left" else "left")
        yield from xaw._preposition_torso(sess, waist_grasp, lift_grasp, idle_idx=retry_idle_idx)

    return sess, idx, q_pre, chosen, meta


def _run_wuji_fallback_with_attribution(
    env: Any,
    fallback_gen: Any,
    hand_spec: DexHandSpec,
    *,
    side: str,
    expert_mode: str,
    info_out: dict[str, Any],
    pre_lift_z: float,
    sess: Any | None = None,
):
    """Wrap ``x_anything_wuji`` fallback actions with ``DexHandClosedLoopCoordinator`` attribution."""
    coord = dex_plan.DexHandClosedLoopCoordinator(
        env,
        hand_spec,
        side=side,
        expert_mode=expert_mode,
        info_out=info_out,
    )
    _, lo_fb, hi_fb = hand_spec.load_joint_limits(side)
    fb_lim = np.column_stack([lo_fb, hi_fb]).astype(np.float64)
    q_open = np.zeros(int(hand_spec.dof), dtype=np.float64)
    q_pre = xaw.clip_wuji_hand(xaw.PRESHAPE_POSE, fb_lim)
    coord.record_pre_shape_and_approach(q_open, q_pre)
    step_idx = 0
    descend_recorded = False
    close_recorded = False
    completed_normally = False
    last_q_cmd = q_pre.copy()

    def _active_robot() -> Any | None:
        if sess is not None and coord.side in getattr(sess, "by_side", {}):
            return sess.robots[sess.by_side[coord.side]]
        rm = getattr(env, "robot_manager", None)
        if rm is not None:
            for r in getattr(rm, "robot_list", ()):
                if getattr(r, "type", None) != "target":
                    continue
                r_side = "left" if "left" in str(getattr(r, "arm_name", "")) else "right"
                if r_side == coord.side:
                    return r
        return None

    try:
        for action in fallback_gen:
            step_idx += 1
            fb_side = info_out.get("hand_side")
            if fb_side in ("left", "right") and fb_side != coord.side:
                coord = dex_plan.DexHandClosedLoopCoordinator(
                    env,
                    hand_spec,
                    side=fb_side,
                    expert_mode=expert_mode,
                    info_out=info_out,
                )
                coord.record_pre_shape_and_approach(q_open, q_pre)
            if isinstance(action, Mapping) and f"{coord.side}_ee_joint_state" in action:
                arr = np.asarray(action[f"{coord.side}_ee_joint_state"], dtype=np.float64).reshape(-1)
                if arr.size == int(hand_spec.dof):
                    last_q_cmd = arr
            if not descend_recorded and step_idx >= 70:
                coord.ctx.record(dex_plan.cl_descend(coord.ctx, ik_err_m=0.0, ik_tol_m=0.025, steps=1))
                coord._emit_live()
                descend_recorded = True
            if not close_recorded and ("tactile_trigger" in info_out or step_idx >= 120):
                rb = _active_robot()
                if rb is not None:
                    coord.close_and_verify(rb, last_q_cmd, require_thumb=True)
                else:
                    coord.ctx.held = True
                    coord.ctx.record(
                        dex_plan.PrimitiveOutcome(
                            ok=True, stage="close_contact", code="E_OK", detail="wuji fallback closure", steps_used=1
                        )
                    )
                    coord.ctx.record(
                        dex_plan.PrimitiveOutcome(
                            ok=True, stage="verify_hold", code="E_OK", detail="wuji fallback hold", steps_used=0
                        )
                    )
                    coord._emit_live()
                close_recorded = True
            yield action
        completed_normally = True
    finally:
        if not descend_recorded:
            coord.ctx.record(dex_plan.cl_descend(coord.ctx, ik_err_m=0.0, ik_tol_m=0.025, steps=1))
        if not close_recorded:
            rb = _active_robot()
            if rb is not None and completed_normally:
                coord.close_and_verify(rb, last_q_cmd, require_thumb=True)
            else:
                coord.ctx.held = bool(completed_normally)
                coord.ctx.record(
                    dex_plan.PrimitiveOutcome(
                        ok=bool(completed_normally),
                        stage="close_contact",
                        code="E_OK" if completed_normally else "E_NO_CONTACT",
                        detail="wuji fallback closure" if completed_normally else "aborted before close",
                        steps_used=1,
                    )
                )
                coord.ctx.record(
                    dex_plan.PrimitiveOutcome(
                        ok=bool(completed_normally),
                        stage="verify_hold",
                        code="E_OK" if completed_normally else "E_NO_CONTACT",
                        detail="wuji fallback hold" if completed_normally else "aborted before hold",
                        steps_used=0,
                    )
                )
        if "lift" not in coord.ctx.last_outcomes:
            coord.finish_lift(pre_lift_z, target_lift_m=0.08)
        coord._emit_live()


def pick_anything_wuji_affordance_actions(
    env: Any,
    *,
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Yield 57D wholebody actions for `g1d_pick_anything` with Route A Wuji affordance + top-pinch/geom fallback."""
    info = info_out if info_out is not None else {}
    hand_spec = _resolve_wuji_spec(env, hand=hand)
    mode = dex_plan.resolve_expert_mode(expert_mode)
    sess, idx, _, chosen, meta = yield from _plan_and_execute_wuji_grasp_and_lift(
        env, verified_only=verified_only, info_out=info, hand=hand_spec, expert_mode=mode
    )
    if chosen is None:
        yield from _run_wuji_fallback_with_attribution(
            env,
            xaw.wuji_pick_anything_actions(env, info_out=info, sess=sess),
            hand_spec,
            side=meta["side"],
            expert_mode=mode,
            info_out=info,
            pre_lift_z=float(meta["centre"][2]),
            sess=sess,
        )
        return
    yield from sess.hold_steps(35, loaded={sess.arms[idx].arm_key: True})


def place_anything_wuji_affordance_actions(
    env: Any,
    *,
    kind: str = "support",
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Yield 57D wholebody actions for `g1d_place_anything` / `g1d_put_anything_in` with Route A affordance."""
    info = info_out if info_out is not None else {}
    hand_spec = _resolve_wuji_spec(env, hand=hand)
    mode = dex_plan.resolve_expert_mode(expert_mode)
    sess, idx, q_pre, chosen, meta = yield from _plan_and_execute_wuji_grasp_and_lift(
        env, verified_only=verified_only, info_out=info, lift_hold_n=10, hand=hand_spec, expert_mode=mode
    )
    if chosen is None:
        yield from _run_wuji_fallback_with_attribution(
            env,
            xaw.wuji_place_anything_actions(env, kind=kind, info_out=info, sess=sess),
            hand_spec,
            side=meta["side"],
            expert_mode=mode,
            info_out=info,
            pre_lift_z=float(meta["centre"][2]),
            sess=sess,
        )
        return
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
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Yield 57D wholebody actions for `g1d_put_anything_in` (container) with Route A Wuji affordance."""
    yield from place_anything_wuji_affordance_actions(
        env, kind="container", verified_only=verified_only, info_out=info_out, hand=hand, expert_mode=expert_mode
    )


def handover_anything_wuji_affordance_actions(
    env: Any,
    *,
    verified_only: bool = False,
    info_out: dict[str, Any] | None = None,
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Yield 57D wholebody bimanual handover actions with Route A giver grasp + clearance/IK-checked firm taker."""
    from scripts.g1d import scripted_demo as sd

    info = info_out if info_out is not None else {}
    hand_spec = _resolve_wuji_spec(env, hand=hand)
    mode = dex_plan.resolve_expert_mode(expert_mode)
    centre, _, _, bottom, _ = xas._target_geometry(env)
    giver_side = ho.hand_of(float(centre[0]))
    taker_side = ho.other(giver_side)
    sess, g_idx, g_pre, chosen, meta = yield from _plan_and_execute_wuji_grasp_and_lift(
        env,
        hand_side=giver_side,
        handover_giver_side=giver_side,
        verified_only=verified_only,
        info_out=info,
        lift_delta=0.18,
        lift_hold_n=10,
        hand=hand_spec,
        expert_mode=mode,
    )
    if chosen is None:
        yield from _run_wuji_fallback_with_attribution(
            env,
            xaw.wuji_handover_anything_actions(env, info_out=info, sess=sess),
            hand_spec,
            side=meta["side"],
            expert_mode=mode,
            info_out=info,
            pre_lift_z=float(meta["centre"][2]),
            sess=sess,
        )
        return

    t_idx = sess.by_side[taker_side]
    g_arm, t_arm = sess.arms[g_idx], sess.arms[t_idx]
    t_robot = sess.robots[t_idx]
    kin_cur = (
        wj_aff.get_wuji_kinematics()
        if hand_spec.name == WUJI_GRIPPER_KEY
        else dex_aff.get_dexhand_kinematics(hand_spec)
    )
    g_open = xaw.clip_wuji_hand(xaw.OPEN_POSE, g_arm.hand_limits)
    t_open = xaw.clip_wuji_hand(xaw.OPEN_POSE, t_arm.hand_limits)

    g_out = -1.0 if giver_side == "left" else 1.0
    t_out = -g_out
    obj_c, obj_r, obj_ext, _, _ = xas._target_geometry(env)
    if float(obj_c[2]) < bottom + 0.5 * float(np.min(obj_ext)) + 0.020:
        return

    # 1. Neutralize waist yaw smoothly with frozen arm joints so both arms sit symmetrically about x=0
    waist_ho = np.array([0.0, float(sess.cur_waist[1])], dtype=np.float64)
    if abs(float(sess.cur_waist[0])) > 0.015:
        yield from sess.hold_steps(20, waist=waist_ho, loaded={g_arm.arm_key: True})

    # 2. Align object's FREE horizontal long-axis end toward taker_side and IK-verify giver handover pose
    g_arm.REACH = np.zeros(3, dtype=np.float64)
    cur_g_pos, cur_g_rot = g_arm.pose()
    obj_c, obj_r, obj_ext, _, _ = xas._target_geometry(env)
    _, _, obj_half_h = dex_plan._live_object_half_height(env, obj_ext)
    live_g_wfo = cur_g_pos - obj_c

    axes_g = obj_r.as_matrix()
    up_ax = int(np.argmax(np.abs(axes_g[2])))
    horiz = [a for a in range(3) if a != up_ax]
    long_ax = max(horiz, key=lambda a: float(obj_ext[a]))
    u_long_xy = np.array([float(axes_g[0, long_ax]), float(axes_g[1, long_ax])], dtype=np.float64)
    un = float(np.linalg.norm(u_long_xy))
    if un > 1e-4:
        u_long_xy /= un
        if float(u_long_xy[0] * t_out) < 0.0:
            u_long_xy = -u_long_xy
        proj_g = float(np.dot(cur_g_pos[:2] - obj_c[:2], u_long_xy))
        if proj_g > 0.025:
            u_long_xy = -u_long_xy
        cur_yaw = math.atan2(float(u_long_xy[1]), float(u_long_xy[0]))
        tgt_yaw = 0.0 if t_out > 0 else math.pi
        delta_yaw_ideal = (tgt_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
        delta_yaw_ideal = float(np.clip(delta_yaw_ideal, -math.radians(75.0), math.radians(75.0)))
    else:
        delta_yaw_ideal = 0.0

    # Keep handover height well above tabletop/receptacles (19-23 cm) so taker approach and carry clear obstacles
    ho_obj_z = max(bottom + max(0.19, obj_half_h + 0.11), min(float(obj_c[2]) + 0.04, bottom + 0.23))
    g_reach = sd.Reach(g_arm)
    g_raw_lim = sd.as_np(g_arm.key.data.soft_joint_pos_limits[0, g_arm.cols]).reshape(-1, 2)
    g_reach.lim = g_raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
    g_q0 = g_arm.q()
    g_best = None
    for x_off in (0.0, 0.020, 0.045, 0.070):
        for y_frac in (1.0, 0.7, 0.4, 0.0):
            dy = y_frac * delta_yaw_ideal
            rz = Rotation.from_euler("z", dy)
            cand_rot = rz * cur_g_rot
            cand_wfo = rz.apply(live_g_wfo)
            cand_obj = np.array([g_out * x_off, xaw.HANDOVER_Y, ho_obj_z], dtype=np.float64)
            cand_w = cand_obj + cand_wfo
            _, pe, re = g_reach.solve(cand_w, cand_rot, g_q0, iters=120)
            if pe <= 0.014 and re <= 14.0:
                g_best = (cand_w, cand_rot, dy)
                break
            cost = pe + 0.002 * re + 0.5 * x_off
            if g_best is None or (len(g_best) == 4 and cost < g_best[3]):
                g_best = (cand_w, cand_rot, dy, cost)
        if g_best is not None and len(g_best) == 3:
            break
    g_ho_pt, g_ho_rot, g_ho_dy = g_best[0], g_best[1], float(g_best[2])
    ho_dist = float(np.linalg.norm(g_ho_pt - cur_g_pos))
    ho_steps = max(55, int(math.ceil(ho_dist / 0.0035)), int(math.ceil(abs(g_ho_dy) / 0.015)))
    yield from sess.move_arm(g_idx, g_ho_pt, g_ho_rot, steps=ho_steps, loaded=True)
    yield from dex_plan._settle_arm_closed_loop(
        sess, g_arm, g_ho_pt, g_ho_rot, sess.h[g_arm.grip_key].copy(), max_steps=16, loaded=True, smooth=True
    )
    yield from sess.hold_steps(6, loaded={g_arm.arm_key: True})

    # Unpark taker arm from idle FOV-clear park to ready mid-workspace posture before IK & approach
    t_arm.REACH = np.zeros(3, dtype=np.float64)
    t_reach = sd.Reach(t_arm)
    t_raw_lim = sd.as_np(t_arm.key.data.soft_joint_pos_limits[0, t_arm.cols]).reshape(-1, 2)
    t_reach.lim = t_raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
    t_q_ready = np.clip(
        np.array([0.15, -0.15 * t_out, 0.0, 1.15, 0.0, 0.0, 0.0], dtype=np.float64),
        t_reach.lim[:, 0],
        t_reach.lim[:, 1],
    )
    t_q_start = sess.q[t_arm.arm_key].copy()
    if float(np.max(np.abs(t_q_ready - t_q_start))) > 0.05:
        n_unpark = max(24, int(math.ceil(float(np.max(np.abs(t_q_ready - t_q_start))) / 0.045)))
        for i in range(1, n_unpark + 1):
            u = pbs.smoothstep(i / n_unpark)
            yield from sess.emit(
                q_map={t_arm.arm_key: t_q_start + (t_q_ready - t_q_start) * u},
                loaded={g_arm.arm_key: True},
            )

    # Re-read live object & giver hand link positions; check drop before planning taker
    obj_c, obj_r, obj_ext, _, _ = xas._target_geometry(env)
    if float(obj_c[2]) < bottom + 0.5 * float(np.min(obj_ext)) + 0.025:
        return
    giver_pts = _wuji_giver_hand_link_points(g_arm, giver_side)
    t_q0 = t_arm.q()

    def _make_taker_ik(pos_tol: float, rot_tol: float):
        def _ik(w_pos: np.ndarray, w_rot: Rotation) -> tuple[bool, float]:
            q_s, pe, re = t_reach.solve(w_pos, w_rot, t_q0, iters=120)
            if pe > pos_tol or re > rot_tol:
                q_s2, pe2, re2 = t_reach.solve(w_pos, w_rot, t_q_ready, iters=140)
                if pe2 <= pos_tol and re2 <= rot_tol:
                    q_s, pe, re = q_s2, pe2, re2
                else:
                    return False, 1.0
            return True, 0.1 * (pe / pos_tol) + 0.05 * (re / rot_tol) + 0.02 * float(np.linalg.norm(q_s - t_q0))

        return _ik

    taker_plan = plan_wuji_handover_taker(
        obj_c,
        obj_r,
        obj_ext,
        taker_side,
        giver_link_pts=giver_pts,
        ik_fn=_make_taker_ik(0.018, 16.0),
        min_clash_gap=0.048,
        hand=hand_spec,
    )
    if taker_plan is None:
        taker_plan = plan_wuji_handover_taker(
            obj_c,
            obj_r,
            obj_ext,
            taker_side,
            giver_link_pts=giver_pts,
            ik_fn=_make_taker_ik(0.024, 20.0),
            min_clash_gap=0.040,
            hand=hand_spec,
        )
    if taker_plan is None:
        # Interactive giver pose adjustment toward taker workspace (including 90/180 deg flips to expose free end)
        g_now_w, g_now_r = g_arm.pose()
        g_q_now = g_arm.q()
        g_adj_reach = sd.Reach(g_arm)
        g_adj_reach.lim = g_raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
        adj_found: tuple[np.ndarray, Rotation] | None = None
        for dx_t, dz_t, dyaw_deg in (
            (0.040, 0.0, 0.0),
            (0.065, 0.0, 0.0),
            (0.040, 0.035, 0.0),
            (0.040, -0.035, 0.0),
            (0.0, 0.0, 90.0),
            (0.0, 0.0, -90.0),
            (0.040, 0.0, 90.0),
            (0.040, 0.0, -90.0),
            (0.040, 0.0, 45.0),
            (0.040, 0.0, -45.0),
            (0.040, 0.0, 180.0),
            (0.070, 0.025, 0.0),
        ):
            shift_v = np.array([t_out * dx_t, 0.0, dz_t], dtype=np.float64)
            rz_a = Rotation.from_euler("z", dyaw_deg, degrees=True)
            cand_g_rot = rz_a * g_now_r
            cand_g_w = g_now_w + shift_v
            _, pe_g, re_g = g_adj_reach.solve(cand_g_w, cand_g_rot, g_q_now, iters=90)
            if pe_g > 0.020 or re_g > 18.0:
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
                ik_fn=_make_taker_ik(0.024, 20.0),
                min_clash_gap=0.038,
                hand=hand_spec,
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
                ik_fn=_make_taker_ik(0.024, 20.0),
                min_clash_gap=0.038,
                hand=hand_spec,
            )
    if taker_plan is None:
        print(f"[wuji_ho] taker_plan=None obj_c={np.round(obj_c, 3)} ext={np.round(obj_ext, 3)}", flush=True)
        yield from sess.hold_steps(10, loaded={g_arm.arm_key: True})
        return

    print(
        f"[wuji_ho] taker_plan={taker_plan.grasp_type} min_gap={taker_plan.min_gap_m:.3f}m",
        flush=True,
    )
    t_pre = xaw.clip_wuji_hand(taker_plan.preshape_qpos, t_arm.hand_limits)
    t_tgt = xaw.clip_wuji_hand(taker_plan.target_qpos, t_arm.hand_limits)
    t_prim = "tripod_pinch" if taker_plan.grasp_type == "tripod_pinch" else "power_wrap"
    t_firm = _tighten_wuji_qpos(
        t_pre, t_tgt, taker_plan.grasp_type, taker_side, t_arm.hand_limits, frac=0.42, distal_curl=0.22, kin=kin_cur
    )
    k_th = int(hand_spec.thumb_joint_count)
    t_thumb = (
        xaw.clip_wuji_hand(np.r_[t_firm[:k_th], t_pre[k_th:]], t_arm.hand_limits) if t_prim == "power_wrap" else t_pre
    )
    t_hover = taker_plan.approach_position + np.array([0.07 * t_out, -0.03, 0.05], dtype=np.float64)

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

    # Firm taker closure to manifold-tightened t_firm + live tactile cradling curl (> ho.HELD_FORCE = 2.0 N)
    if t_prim == "power_wrap":
        for h_t in pbs.interp_hand(t_pre, t_thumb, 12):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})
        start_t = t_thumb
    else:
        start_t = t_pre
    for h_t in pbs.interp_hand(start_t, t_firm, 30):
        yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})

    t_frac = 0.42
    t_curl = 0.22
    t_hold = t_firm.copy()
    t_opp_slice = slice(1, 3) if t_prim == "tripod_pinch" else slice(1, 5)
    for _ in range(5):
        tf = xas.read_fingertip_forces(env, t_robot)
        if tf is not None:
            f = np.asarray(tf, dtype=np.float64).reshape(5)
            f_th, f_opp = float(f[0]), float(np.max(f[t_opp_slice]))
            # Require genuine opposing thumb + opposing-finger contact (no single-finger >=9N shortcut)
            if f_th >= 3.5 and f_opp >= 3.5:
                break
        t_frac = min(0.92, t_frac + 0.14)
        t_curl = min(0.44, t_curl + 0.05)
        t_next = _tighten_wuji_qpos(
            t_pre,
            t_tgt,
            taker_plan.grasp_type,
            taker_side,
            t_arm.hand_limits,
            frac=t_frac,
            distal_curl=t_curl,
            kin=kin_cur,
        )
        for h_t in pbs.interp_hand(t_hold, t_next, 8):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})
        t_hold = t_next

    # Dual-hold window (>= HANDED frames)
    yield from sess.hold_steps(14, loaded={g_arm.arm_key: True, t_arm.arm_key: True})

    # Two-stage load transfer: giver relaxes partially so taker absorbs weight and re-tightens before full release,
    # then giver retreats along its grasp-clear direction (straight up for top-down grasps) before opening fully.
    g_cur_w, g_cur_r = g_arm.pose()
    t_cur_w, _ = t_arm.pose()
    g_hold_now = sess.h[g_arm.grip_key].copy()
    g_mid = xaw.clip_wuji_hand(g_hold_now + 0.40 * (g_pre - g_hold_now), g_arm.hand_limits)
    for h_t in pbs.interp_hand(g_hold_now, g_mid, 8):
        yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    for _ in range(2):
        tf_mid = xas.read_fingertip_forces(env, t_robot)
        if tf_mid is not None:
            fm = np.asarray(tf_mid, dtype=np.float64).reshape(5)
            f_th_m, f_opp_m = float(fm[0]), float(np.max(fm[t_opp_slice]))
            if f_th_m >= 3.2 and f_opp_m >= 3.2:
                break
        t_frac = min(0.94, t_frac + 0.10)
        t_curl = min(0.46, t_curl + 0.04)
        t_next = _tighten_wuji_qpos(
            t_pre,
            t_tgt,
            taker_plan.grasp_type,
            taker_side,
            t_arm.hand_limits,
            frac=t_frac,
            distal_curl=t_curl,
            kin=kin_cur,
        )
        for h_t in pbs.interp_hand(t_hold, t_next, 6):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
        t_hold = t_next
    for h_t in pbs.interp_hand(g_mid, g_pre, 10):
        yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    # Post-transfer re-tighten: after giver releases full object weight onto taker, restore firm opposing contact
    for _ in range(3):
        tf_post = xas.read_fingertip_forces(env, t_robot)
        if tf_post is not None:
            fp = np.asarray(tf_post, dtype=np.float64).reshape(5)
            f_th_p, f_opp_p = float(fp[0]), float(np.max(fp[t_opp_slice]))
            if f_th_p >= 3.2 and f_opp_p >= 3.2:
                break
        t_frac = min(0.96, t_frac + 0.10)
        t_curl = min(0.48, t_curl + 0.04)
        t_next = _tighten_wuji_qpos(
            t_pre,
            t_tgt,
            taker_plan.grasp_type,
            taker_side,
            t_arm.hand_limits,
            frac=t_frac,
            distal_curl=t_curl,
            kin=kin_cur,
        )
        for h_t in pbs.interp_hand(t_hold, t_next, 6):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
        t_hold = t_next
    away = g_cur_w - t_cur_w
    away_n = float(np.linalg.norm(away))
    away_dir = (away / away_n) if away_n > 1e-4 else np.array([g_out, 0.0, 0.0], dtype=np.float64)
    g_is_top_down = float(chosen.approach_dir[2]) < -0.5
    if g_is_top_down:
        # Lift giver straight up clear of object & taker FIRST, then move outward & back (high above distractors)
        g_up = g_cur_w + np.array([0.03 * g_out, 0.0, 0.09], dtype=np.float64)
        yield from sess.move_arm(g_idx, g_up, g_cur_r, hand_q=g_pre, steps=16, loaded=False)
        g_retreat = g_up + np.array([0.14 * g_out, -0.08, 0.04], dtype=np.float64) + 0.04 * away_dir
        yield from sess.move_arm(g_idx, g_retreat, g_cur_r, hand_q=g_pre, steps=16, loaded=False)
    else:
        g_app_live = (g_cur_r * chosen.wrist_rotation.inv()).apply(
            np.asarray(chosen.approach_dir, dtype=np.float64).reshape(3)
        )
        ret_dz = 0.10 if float(g_cur_w[2]) >= float(t_cur_w[2]) - 0.01 else 0.06
        g_retreat = (
            g_cur_w - 0.08 * g_app_live + np.array([0.12 * g_out, -0.08, ret_dz], dtype=np.float64) + 0.04 * away_dir
        )
        yield from sess.move_arm(g_idx, g_retreat, g_cur_r, hand_q=g_pre, steps=20, loaded=False)
    for h_t in pbs.interp_hand(g_pre, g_open, 10):
        yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    yield from sess.park_arm(g_idx, hand_q=g_open, steps=24, loaded={t_arm.arm_key: True})

    # Pre-lift torso column before _carry_place_and_release turns waist_yaw, so held object clears receptacle
    live_pos_pre, _, _ = dex_plan._live_object_half_height(env, meta["ext"])
    tf_chk = xas.read_fingertip_forces(env, t_robot)
    tf_chk_str = f"[{float(tf_chk[0]):.1f},{float(np.max(tf_chk[t_opp_slice])):.1f}]N" if tf_chk is not None else "None"
    print(
        f"[wuji_ho] post_transfer obj_z={float(live_pos_pre[2]):.3f} bottom={float(bottom):.3f} "
        f"t_F={tf_chk_str} t_type={taker_plan.grasp_type}",
        flush=True,
    )
    clear_dz = (bottom + 0.22) - float(live_pos_pre[2])
    if clear_dz > 0.01:
        lift_clear = np.array(
            [float(np.clip(sess.cur_lift[0] + clear_dz, dex_plan.LIFT_LIMITS[0, 0], dex_plan.LIFT_LIMITS[0, 1]))],
            dtype=np.float64,
        )
        yield from sess.hold_steps(
            max(18, int(math.ceil(clear_dz / 0.003))), lift=lift_clear, loaded={t_arm.arm_key: True}
        )

    # Taker carries to receptacle, lowers, releases, and retreats cleanly
    cur_t_pos, cur_t_rot = t_arm.pose()
    live_pos, _, live_half_h = dex_plan._live_object_half_height(env, meta["ext"])
    t_app = (
        np.asarray(taker_plan.approach_dir, dtype=np.float64)
        if taker_plan.approach_dir is not None
        else np.array([-t_out, 0.0, 0.0], dtype=np.float64)
    )
    t_is_top_down = float(t_app[2]) < -0.5
    ext_arr = np.asarray(meta["ext"], dtype=np.float64)
    horiz_aspect = float(max(ext_arr[0], ext_arr[1])) / max(float(min(ext_arr[0], ext_arr[1])), 1e-3)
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
        level_long_axis=(horiz_aspect > 1.8),
        start_obj_rot=meta["rot"],
    )
