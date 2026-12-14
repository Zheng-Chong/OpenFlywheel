"""Pure-CPU fingertip/phalanx kinematics preview & grasp-onset timing adaptation.

Clean-room implementation of Demo2Skill (arXiv:2611.39453, §3.2) pre-rollout
kinematic preview, wrist-vs-finger error separation, and continuous onset-timing
adaptation using M1's ``HandRig``, ``CpuHandKinematics``, and ``cpu_geometry``.

Pure-CPU at import and runtime (zero ``isaacsim``, ``omni``, ``pxr``, ``mujoco``,
``trimesh``, or ``open3d`` imports).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np

from scripts.dexhands.cpu_geometry import (
    CapsuleGeom,
    ConvexHullGeom,
    LinkGeomEntry,
    PrimitiveGeom,
    SphereGeom,
    pair_closest_distance,
)
from scripts.dexhands.dexagent_tools import HandRig, _normalize_obj_geoms, _resolve_T_wrist
from scripts.dexhands.hand_registry import CapsuleSpec

DiagnosisType = Literal["ok", "adjust_wrist", "adjust_fingers"]


@dataclass(frozen=True)
class KinematicsPreviewResult:
    """Result of pre-grasp/approach kinematic clearance & reachability preview."""

    clear: bool
    palm_error_m: float
    per_finger_clearance_m: dict[str, float]
    colliding_links: list[str]
    recommended_onset_scale: float
    diagnosis: DiagnosisType
    per_finger_tip_error_m: dict[str, float] = field(default_factory=dict)
    corridor_clearance_m: dict[str, float] = field(default_factory=dict)
    wrist_delta_hint_w: tuple[float, float, float] = (0.0, 0.0, 0.0)
    finger_adjustments_rad: dict[str, float] = field(default_factory=dict)
    used_capsule_fallback: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OnsetTimingDecision:
    """Dynamic grasp-onset gating decision from live tracking lag and clearances."""

    should_trigger_closure: bool
    onset_scale: float
    recommended_step_offset: int
    min_finger_clearance_m: float
    max_finger_clearance_m: float
    hand_tracking_lag_rad: float
    wrist_tracking_lag_m: float
    reason: str


def hand_subtree_links(rig: HandRig) -> set[str]:
    """Return URDF descendant link names strictly rooted at ``rig.ee_frame``.

    Prevents arm/shoulder/elbow/wrist links from leaking into collision checks
    when ``rig.spec.side_prefixes`` is ``'left_'``/``'right_'`` (Sharpa, Inspire).
    """
    children: dict[str, list[str]] = {}
    all_links = set(rig.kin.link_elements())
    for j_el in rig.kin.urdf_root.findall("joint"):
        p_el = j_el.find("parent")
        c_el = j_el.find("child")
        if p_el is None or c_el is None:
            continue
        pl = p_el.attrib.get("link", "")
        cl = c_el.attrib.get("link", "")
        if pl and cl:
            children.setdefault(pl, []).append(cl)

    if rig.ee_frame not in all_links:
        return set(rig._side_links) if rig._side_links else all_links

    visited: set[str] = set()
    queue: deque[str] = deque([rig.ee_frame])
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        if cur in all_links:
            visited.add(cur)
        for nxt in children.get(cur, ()):
            if nxt not in visited:
                queue.append(nxt)
    return visited


def _capsule_spec_to_geom(
    cap: CapsuleSpec,
    *,
    mirror_mat: np.ndarray | None = None,
) -> PrimitiveGeom:
    p0 = np.asarray(cap.p0, dtype=np.float64)
    p1 = np.asarray(cap.p1, dtype=np.float64)
    if mirror_mat is not None:
        p0 = mirror_mat @ p0
        p1 = mirror_mat @ p1
    mid = 0.5 * (p0 + p1)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = mid
    if length < 1e-7:
        return SphereGeom(T=T, radius=float(cap.radius))
    u = d / length
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, u)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(u, x)
    T[:3, :3] = np.column_stack([x, y, u])
    return CapsuleGeom(T=T, radius=float(cap.radius), half_length=0.5 * length, axis="z")


def _is_finite_scalar(val: Any) -> bool:
    try:
        return bool(math.isfinite(float(val)))
    except (TypeError, ValueError):
        return False


def _is_finite_array(arr: Any) -> bool:
    try:
        a = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(np.all(np.isfinite(a)))


def _is_finite_q(q: Mapping[str, float] | Sequence[float] | np.ndarray | None) -> bool:
    if q is None:
        return True
    if isinstance(q, Mapping):
        return all(_is_finite_scalar(v) for v in q.values())
    return _is_finite_array(q)


def _is_finite_T(T: np.ndarray | Mapping[str, Any] | None) -> bool:
    if T is None:
        return True
    if isinstance(T, Mapping):
        for k in ("pos", "euler", "quat_wxyz"):
            if k in T and not _is_finite_array(T[k]):
                return False
        return True
    return _is_finite_array(T)


def _resolve_capsule_link(rig: HandRig, cap: CapsuleSpec, hand_links: set[str]) -> str | None:
    cand = rig.spec.link_name(rig.side, cap.link_suffix)
    # Handle Inspire right_thumb_4 distal pad override BEFORE returning right_thumb_3
    if cap.link_suffix.endswith("_3"):
        finger = rig.spec.finger_for_link(cand, side=rig.side)
        if finger is not None and finger in rig.pad_links:
            pad_lk = rig.pad_links[finger]
            if pad_lk in hand_links and pad_lk != cand:
                return pad_lk
    if cand in hand_links:
        return cand
    if cap.is_palm_or_wrist and rig.palm_link in hand_links:
        return rig.palm_link
    # Fallback when CapsuleSpec link is absent from hand_links
    finger = rig.spec.finger_for_link(cand, side=rig.side)
    if finger is not None and finger in rig.pad_links:
        pad_lk = rig.pad_links[finger]
        if pad_lk in hand_links:
            # Prefer distal pad link only for terminal capsule suffixes (e.g. thumb_3 -> right_thumb_4)
            if cap.link_suffix.endswith(("_3", "_DP", "distal", "elastomer")):
                return pad_lk
    return None


def _build_capsule_entries(rig: HandRig, hand_links: set[str]) -> list[LinkGeomEntry]:
    entries: list[LinkGeomEntry] = []
    mirror = rig.spec.hand_mirror_matrix() if rig.side == "right" else None
    for idx, cap in enumerate(rig.spec.capsules):
        lk = _resolve_capsule_link(rig, cap, hand_links)
        if lk is None:
            continue
        # Right-hand ee_frame / palm links share unmirrored axes in URDF; mirror palm capsules explicitly
        use_mirror = mirror if (cap.is_palm_or_wrist and mirror is not None) else None
        geom = _capsule_spec_to_geom(cap, mirror_mat=use_mirror)
        prefix = "palm_cap_" if cap.is_palm_or_wrist else "finger_cap_"
        entries.append(
            LinkGeomEntry(
                link=lk,
                geom_name=f"{prefix}{idx}_{cap.link_suffix}",
                geom=geom,
                is_hull=False,
            )
        )
    return entries


def get_hand_link_geoms(
    rig: HandRig,
    *,
    geometry_mode: Literal["auto", "mesh", "capsule"] = "auto",
    include_hulls: bool = True,
) -> tuple[list[LinkGeomEntry], bool]:
    """Load URDF-subtree-isolated link geometries, falling back to ``CapsuleSpec`` proxies.

    Catches ``(FileNotFoundError, ValueError)`` from missing STLs or ``<256 B`` Git LFS
    pointer files so pure-CPU checks succeed on any registered or custom ``DexHandSpec``.
    """
    hand_links = hand_subtree_links(rig)
    if geometry_mode == "capsule":
        return _build_capsule_entries(rig, hand_links), True

    entries: list[LinkGeomEntry] = []
    if geometry_mode in ("auto", "mesh"):
        for lk in sorted(hand_links):
            try:
                geoms = rig.kin.link_collision_geoms(lk, include_hull_fallback=True)
            except (FileNotFoundError, ValueError):
                continue
            entries.extend(geoms)

        if include_hulls:
            try:
                hulls = rig.hull_geoms()
            except (FileNotFoundError, ValueError):
                hulls = {}
            for lk, hull in hulls.items():
                if lk in hand_links:
                    entries.append(
                        LinkGeomEntry(
                            link=lk,
                            geom_name=f"{lk}_visual_hull",
                            geom=hull,
                            is_hull=True,
                        )
                    )

    if not entries and geometry_mode == "auto":
        return _build_capsule_entries(rig, hand_links), True
    return entries, False


def _is_palm_entry(entry: LinkGeomEntry, rig: HandRig) -> bool:
    if entry.geom_name.startswith("palm_cap_"):
        return True
    if entry.link in (rig.palm_link, rig.ee_frame):
        return True
    return rig.spec.finger_for_link(entry.link, side=rig.side) == "palm"


def _entry_for_finger(
    rig: HandRig,
    finger: str,
    entries: Sequence[LinkGeomEntry],
    *,
    used_capsule_fallback: bool,
) -> list[LinkGeomEntry]:
    if not used_capsule_fallback and finger in rig.pad_links:
        try:
            tg = rig.tip_geoms(finger)
            if tg:
                return tg
        except (FileNotFoundError, ValueError):
            pass

    pad_lk = rig.pad_links.get(finger)
    if pad_lk:
        exact = [e for e in entries if e.link == pad_lk]
        if exact:
            return exact

    matches = [
        e for e in entries if not _is_palm_entry(e, rig) and rig.spec.finger_for_link(e.link, side=rig.side) == finger
    ]
    if not matches:
        return []
    # Prefer distal / elastomer / tip capsule when multiple phalanges match
    distal = [
        e
        for e in matches
        if any(
            tok in e.link.lower() or tok in e.geom_name.lower()
            for tok in ("dp", "distal", "elastomer", "tip", "_2", "_3", "_4")
        )
    ]
    return distal or [matches[-1]]


def _entry_min_dist_to_objs(
    entry: LinkGeomEntry,
    T_link: np.ndarray,
    objs: Sequence[tuple[PrimitiveGeom, np.ndarray]],
) -> tuple[float, np.ndarray]:
    if not objs:
        return 0.0, np.zeros(3, dtype=np.float64)
    c_a, r_a = entry.geom.world_bounding_sphere(T_link)
    best_d = float("inf")
    best_sep = np.zeros(3, dtype=np.float64)
    for og, To in objs:
        c_b, r_b = og.world_bounding_sphere(To)
        lb = float(np.linalg.norm(c_a - c_b)) - (r_a + r_b)
        if lb > best_d + 0.02 and best_d < float("inf"):
            continue
        dist, ph, po = pair_closest_distance(entry.geom, T_link, og, To)
        if dist < best_d:
            best_d = float(dist)
            sep = ph - po
            nrm = float(np.linalg.norm(sep))
            if nrm > 1e-9:
                best_sep = sep / nrm
            else:
                best_sep = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return (0.0 if best_d == float("inf") else best_d), best_sep


def _entry_min_z(entry: LinkGeomEntry, T_link: np.ndarray) -> float:
    if isinstance(entry.geom, ConvexHullGeom):
        T_eff = entry.geom._effective_T(T_link)
        return float(np.min(entry.geom.hull_vertices @ T_eff[2, :3] + T_eff[2, 3]))
    pts = entry.geom.surface_samples(n=36, T_world=T_link)
    return float(np.min(pts[:, 2]))


def preview_grasp_kinematics(
    rig: HandRig,
    T_wrist_target: np.ndarray | Mapping[str, Any],
    q_preshape: Mapping[str, float] | Sequence[float] | np.ndarray | None,
    obj_geoms: PrimitiveGeom | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]],
    *,
    q_closed: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    active_fingers: Iterable[str] | None = None,
    desired_palm_point_w: Sequence[float] | np.ndarray | None = None,
    desired_tip_points_w: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    trajectory_T_wrist: Sequence[np.ndarray | Mapping[str, Any]] = (),
    floor_z: float | None = None,
    pen_tol_m: float = 0.002,
    palm_err_thresh_m: float = 0.015,
    miss_thresh_m: float = 0.025,
    desired_gap_m: float = 0.002,
    geometry_mode: Literal["auto", "mesh", "capsule"] = "auto",
) -> KinematicsPreviewResult:
    """Preview hand clearances and reachability, separating wrist vs finger adjustments."""
    active = tuple(active_fingers) if active_fingers is not None else rig.spec.fingers
    Tw = _resolve_T_wrist(T_wrist_target)
    objs = _normalize_obj_geoms(obj_geoms)

    traj_ok = all(_is_finite_T(wp) for wp in trajectory_T_wrist)
    tips_ok = desired_tip_points_w is None or all(_is_finite_array(v) for v in desired_tip_points_w.values())
    objs_ok = all(
        _is_finite_T(getattr(og, "T", None)) and (To is None or (To.shape == (4, 4) and _is_finite_array(To)))
        for og, To in objs
    )
    if (
        not _is_finite_array(Tw)
        or not _is_finite_q(q_preshape)
        or not _is_finite_q(q_closed)
        or (desired_palm_point_w is not None and not _is_finite_array(desired_palm_point_w))
        or (floor_z is not None and not _is_finite_scalar(floor_z))
        or not traj_ok
        or not tips_ok
        or not objs_ok
    ):
        return KinematicsPreviewResult(
            clear=False,
            palm_error_m=1.0,
            per_finger_clearance_m={f: 0.0 for f in active},
            colliding_links=[],
            recommended_onset_scale=1.5,
            diagnosis="adjust_wrist",
            details={"error": "non_finite_input"},
        )

    tf_pre = rig.link_transforms(q_preshape, T_wrist=Tw)

    # Step A: Palm surface point alignment error
    p_palm_local = np.asarray(rig.spec.palm_surface_point, dtype=np.float64)
    if rig.side == "right":
        p_palm_local = rig.spec.hand_mirror_matrix() @ p_palm_local
    p_palm_w = Tw[:3, :3] @ p_palm_local + Tw[:3, 3]

    if desired_palm_point_w is not None:
        p_des = np.asarray(desired_palm_point_w, dtype=np.float64).reshape(3)
        palm_error_m = float(np.linalg.norm(p_palm_w - p_des))
        palm_hint_vec = p_des - p_palm_w
    else:
        palm_hint_vec = np.zeros(3, dtype=np.float64)
        if objs:
            palm_sd = min(float(og.signed_distance(p_palm_w[None, :], T_world=To)[0]) for og, To in objs)
            if palm_sd < 0.0:
                palm_error_m = abs(palm_sd)
            elif palm_sd > 0.15:
                palm_error_m = palm_sd - 0.15
            else:
                palm_error_m = 0.0
        else:
            palm_error_m = 0.0

    # Step B: Load subtree-filtered hand geoms (with capsule fallback)
    entries, used_capsule_fallback = get_hand_link_geoms(rig, geometry_mode=geometry_mode)

    per_finger_clearance: dict[str, float] = {}
    for f in active:
        f_entries = _entry_for_finger(rig, f, entries, used_capsule_fallback=used_capsule_fallback)
        min_d = float("inf")
        for e in f_entries:
            Tl = tf_pre.get(e.link)
            if Tl is None:
                continue
            d, _ = _entry_min_dist_to_objs(e, Tl, objs)
            min_d = min(min_d, d)
        per_finger_clearance[f] = round(0.0 if min_d == float("inf") else min_d, 6)

    # MP-corridor link check (catches Sharpa 30 mm cube overhang on index_MP / middle_MP)
    corridor_clearance: dict[str, float] = {}
    corridor_links = tuple(rig.spec.link_name(rig.side, s) for s in rig.spec.mp_corridor_link_suffixes)
    for clk in corridor_links:
        c_entries = [e for e in entries if e.link == clk]
        Tl = tf_pre.get(clk)
        if Tl is None or not c_entries:
            continue
        min_d = min(_entry_min_dist_to_objs(e, Tl, objs)[0] for e in c_entries)
        corridor_clearance[clk] = round(min_d, 6)

    # Collision sweep over trajectory + final wrist target
    pose_seq = [_resolve_T_wrist(Tw_wp) for Tw_wp in trajectory_T_wrist] + [Tw]
    colliding_links: list[str] = []
    palm_col_links: set[str] = set()
    finger_col_links: set[str] = set()
    sep_accum = np.zeros(3, dtype=np.float64)
    sep_count = 0

    for Tw_step in pose_seq:
        tf_step = tf_pre if Tw_step is Tw else rig.link_transforms(q_preshape, T_wrist=Tw_step)
        for e in entries:
            Tl = tf_step.get(e.link)
            if Tl is None:
                continue
            d, sep = _entry_min_dist_to_objs(e, Tl, objs)
            hit_obj = bool(objs) and d < -float(pen_tol_m)
            hit_floor = floor_z is not None and (_entry_min_z(e, Tl) < float(floor_z) - float(pen_tol_m))
            if hit_obj or hit_floor:
                if e.link not in colliding_links:
                    colliding_links.append(e.link)
                if _is_palm_entry(e, rig):
                    palm_col_links.add(e.link)
                else:
                    finger_col_links.add(e.link)
                if hit_obj:
                    sep_accum += sep * max(abs(d), 0.005)
                if hit_floor:
                    sep_accum += np.array([0.0, 0.0, 0.01], dtype=np.float64)
                sep_count += 1

    # Closed-pose fingertip reachability / miss check
    per_finger_tip_error: dict[str, float] = {}
    if q_closed is not None or desired_tip_points_w is not None:
        q_eval = q_closed if q_closed is not None else q_preshape
        tf_closed = rig.link_transforms(q_eval, T_wrist=Tw)
        tip_pos = {f: tf_closed[lk][:3, 3] for f, lk in rig.tip_links.items() if lk in tf_closed}
        pad_pos = {f: tf_closed[lk][:3, 3] for f, lk in rig.pad_links.items() if lk in tf_closed}
        for f in active:
            if desired_tip_points_w is not None and f in desired_tip_points_w:
                p_ref = np.asarray(desired_tip_points_w[f], dtype=np.float64).reshape(3)
                p_f = pad_pos.get(f, tip_pos.get(f))
                if p_f is not None:
                    per_finger_tip_error[f] = round(float(np.linalg.norm(p_f - p_ref)), 6)
            elif q_closed is not None and objs:
                f_entries = _entry_for_finger(rig, f, entries, used_capsule_fallback=used_capsule_fallback)
                min_d = float("inf")
                for e in f_entries:
                    Tl = tf_closed.get(e.link)
                    if Tl is None:
                        continue
                    d, _ = _entry_min_dist_to_objs(e, Tl, objs)
                    min_d = min(min_d, d)
                if min_d < float("inf"):
                    per_finger_tip_error[f] = round(max(0.0, min_d), 6)

    # Step C: Separate wrist-level vs individual-finger errors (Demo2Skill §3.2)
    corridor_col_fingers: set[str] = set()
    for clk, clr in corridor_clearance.items():
        if clr < -float(pen_tol_m):
            fin = rig.spec.finger_for_link(clk, side=rig.side)
            if fin is not None and fin in active:
                corridor_col_fingers.add(fin)

    finger_col_set: set[str] = set(corridor_col_fingers)
    for f in active:
        if per_finger_clearance.get(f, 0.0) < -float(pen_tol_m):
            finger_col_set.add(f)
    for clk in finger_col_links:
        fin = rig.spec.finger_for_link(clk, side=rig.side)
        if fin is not None and fin in active:
            finger_col_set.add(fin)

    finger_miss_set = {f for f, err in per_finger_tip_error.items() if err > float(miss_thresh_m)}
    n_active = max(1, len(active))
    majority_n = max(2, math.ceil(0.6 * n_active)) if n_active >= 2 else 1

    wrist_bad = (
        palm_error_m > float(palm_err_thresh_m)
        or len(palm_col_links) > 0
        or len(finger_col_set) >= majority_n
        or len(finger_miss_set) >= majority_n
    )

    wrist_delta_hint = (0.0, 0.0, 0.0)
    finger_adjustments: dict[str, float] = {}

    if wrist_bad:
        diagnosis: DiagnosisType = "adjust_wrist"
        if desired_palm_point_w is not None and palm_error_m > float(palm_err_thresh_m):
            hint = palm_hint_vec
        elif sep_count > 0 and float(np.linalg.norm(sep_accum)) > 1e-9:
            hint = sep_accum / max(1, sep_count)
            if float(np.linalg.norm(hint)) < 0.01:
                hint = hint / float(np.linalg.norm(hint)) * 0.015
        else:
            hint = np.array([0.0, 0.0, 0.02], dtype=np.float64)
        wrist_delta_hint = (round(float(hint[0]), 6), round(float(hint[1]), 6), round(float(hint[2]), 6))
    elif finger_col_set or finger_miss_set:
        diagnosis = "adjust_fingers"
        for f in sorted(finger_col_set):
            finger_adjustments[f] = -0.20
        for f in sorted(finger_miss_set - finger_col_set):
            finger_adjustments[f] = 0.20
    else:
        diagnosis = "ok"

    clear = diagnosis == "ok" and not colliding_links

    # Step D: Onset scale recommendation in [0.25, 2.0]
    min_clr = min(per_finger_clearance.values(), default=0.01)
    if not clear or min_clr < float(desired_gap_m):
        raw_scale = 1.0 + max(0.15, (float(desired_gap_m) - min_clr) / 0.01)
    elif min_clr > 0.025:
        raw_scale = 0.85
    else:
        raw_scale = 1.0
    onset_scale = float(np.clip(raw_scale, 0.25, 2.0))

    return KinematicsPreviewResult(
        clear=clear,
        palm_error_m=round(float(palm_error_m), 6),
        per_finger_clearance_m=per_finger_clearance,
        colliding_links=colliding_links,
        recommended_onset_scale=round(onset_scale, 4),
        diagnosis=diagnosis,
        per_finger_tip_error_m=per_finger_tip_error,
        corridor_clearance_m=corridor_clearance,
        wrist_delta_hint_w=wrist_delta_hint,
        finger_adjustments_rad=finger_adjustments,
        used_capsule_fallback=used_capsule_fallback,
        details={
            "palm_colliding": sorted(palm_col_links),
            "finger_colliding": sorted(finger_col_set),
            "finger_missing": sorted(finger_miss_set),
            "corridor_colliding": sorted(corridor_col_fingers),
        },
    )


def adapt_grasp_onset(
    rig: HandRig,
    T_wrist_cmd: np.ndarray | Mapping[str, Any],
    T_wrist_meas: np.ndarray | Mapping[str, Any],
    q_hand_cmd: Mapping[str, float] | Sequence[float] | np.ndarray,
    q_hand_meas: Mapping[str, float] | Sequence[float] | np.ndarray,
    obj_geoms: PrimitiveGeom | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]],
    *,
    active_fingers: Iterable[str] | None = None,
    min_clearance_m: float = 0.002,
    max_closure_gap_m: float = 0.045,
    wrist_pos_tol_m: float = 0.015,
    wrist_rot_tol_rad: float = 0.12,
    hand_lag_tol_rad: float | None = None,
    geometry_mode: Literal["auto", "mesh", "capsule"] = "auto",
) -> OnsetTimingDecision:
    """Adapt grasp closure onset from live measured clearances and tracking lag."""
    active = tuple(active_fingers) if active_fingers is not None else rig.spec.fingers
    if len(active) == 0:
        return OnsetTimingDecision(
            should_trigger_closure=False,
            onset_scale=1.5,
            recommended_step_offset=1,
            min_finger_clearance_m=0.0,
            max_finger_clearance_m=0.0,
            hand_tracking_lag_rad=0.0,
            wrist_tracking_lag_m=0.0,
            reason="no_active_fingers",
        )

    Tw_cmd = _resolve_T_wrist(T_wrist_cmd)
    Tw_meas = _resolve_T_wrist(T_wrist_meas)
    if (
        not _is_finite_array(Tw_cmd)
        or not _is_finite_array(Tw_meas)
        or not _is_finite_q(q_hand_cmd)
        or not _is_finite_q(q_hand_meas)
    ):
        return OnsetTimingDecision(
            should_trigger_closure=False,
            onset_scale=1.5,
            recommended_step_offset=1,
            min_finger_clearance_m=0.0,
            max_finger_clearance_m=0.0,
            hand_tracking_lag_rad=0.0,
            wrist_tracking_lag_m=0.0,
            reason="invalid_nonfinite_state",
        )

    q_cmd = rig.normalize_qpos(q_hand_cmd)
    q_meas = rig.normalize_qpos(q_hand_meas)

    lag_tol = float(rig.spec.default_lag_threshold_rad) if hand_lag_tol_rad is None else float(hand_lag_tol_rad)

    flex_joints: list[str] = []
    for f in active:
        flex_joints.extend(rig.flexion_joints(f))
    if not flex_joints:
        flex_joints = list(rig.joints)
    hand_lag = max((abs(q_cmd[j] - q_meas[j]) for j in flex_joints), default=0.0)

    wrist_pos_err = float(np.linalg.norm(Tw_cmd[:3, 3] - Tw_meas[:3, 3]))
    R_rel = Tw_cmd[:3, :3] @ Tw_meas[:3, :3].T
    cos_ang = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    wrist_rot_err = float(np.arccos(cos_ang))

    preview = preview_grasp_kinematics(
        rig,
        Tw_meas,
        q_meas,
        obj_geoms,
        active_fingers=active,
        pen_tol_m=min_clearance_m,
        geometry_mode=geometry_mode,
    )
    if preview.details.get("error") == "non_finite_input":
        return OnsetTimingDecision(
            should_trigger_closure=False,
            onset_scale=1.5,
            recommended_step_offset=1,
            min_finger_clearance_m=0.0,
            max_finger_clearance_m=0.0,
            hand_tracking_lag_rad=round(hand_lag, 6),
            wrist_tracking_lag_m=round(wrist_pos_err, 6),
            reason="invalid_nonfinite_state",
        )
    clrs = list(preview.per_finger_clearance_m.values()) or [0.0]
    min_clr = float(min(clrs))
    max_clr = float(max(clrs))
    corridor_clrs = list(preview.corridor_clearance_m.values())
    min_corridor_clr = float(min(corridor_clrs)) if corridor_clrs else 0.0

    if min_clr < -float(min_clearance_m) or min_corridor_clr < -float(min_clearance_m) or bool(preview.colliding_links):
        worst_pen = max(abs(min(0.0, min_clr)), abs(min(0.0, min_corridor_clr)), float(min_clearance_m))
        return OnsetTimingDecision(
            should_trigger_closure=False,
            onset_scale=1.5,
            recommended_step_offset=max(1, int(math.ceil(worst_pen / 0.005))),
            min_finger_clearance_m=round(min_clr, 6),
            max_finger_clearance_m=round(max_clr, 6),
            hand_tracking_lag_rad=round(hand_lag, 6),
            wrist_tracking_lag_m=round(wrist_pos_err, 6),
            reason="early_collision_on_approach",
        )

    if wrist_pos_err > float(wrist_pos_tol_m) or wrist_rot_err > float(wrist_rot_tol_rad) or hand_lag > lag_tol:
        ratio = max(
            wrist_pos_err / max(float(wrist_pos_tol_m), 1e-6),
            wrist_rot_err / max(float(wrist_rot_tol_rad), 1e-6),
            hand_lag / max(lag_tol, 1e-6),
        )
        scale = float(np.clip(1.0 + 0.5 * (ratio - 1.0 + 0.2), 1.05, 2.0))
        return OnsetTimingDecision(
            should_trigger_closure=False,
            onset_scale=round(scale, 4),
            recommended_step_offset=max(1, int(math.ceil(ratio * 2.0))),
            min_finger_clearance_m=round(min_clr, 6),
            max_finger_clearance_m=round(max_clr, 6),
            hand_tracking_lag_rad=round(hand_lag, 6),
            wrist_tracking_lag_m=round(wrist_pos_err, 6),
            reason="tracking_lag_wait",
        )

    if max_clr > float(max_closure_gap_m):
        return OnsetTimingDecision(
            should_trigger_closure=False,
            onset_scale=1.15,
            recommended_step_offset=max(1, int(math.ceil((max_clr - float(max_closure_gap_m)) / 0.01))),
            min_finger_clearance_m=round(min_clr, 6),
            max_finger_clearance_m=round(max_clr, 6),
            hand_tracking_lag_rad=round(hand_lag, 6),
            wrist_tracking_lag_m=round(wrist_pos_err, 6),
            reason="outside_corridor",
        )

    return OnsetTimingDecision(
        should_trigger_closure=True,
        onset_scale=1.0,
        recommended_step_offset=0,
        min_finger_clearance_m=round(min_clr, 6),
        max_finger_clearance_m=round(max_clr, 6),
        hand_tracking_lag_rad=round(hand_lag, 6),
        wrist_tracking_lag_m=round(wrist_pos_err, 6),
        reason="ready",
    )


def check_no_banned_sim_imports() -> bool:
    """Confirm no Isaac/MuJoCo/Open3D/trimesh modules were imported."""
    import sys

    banned = ("isaacsim", "omni", "pxr", "mujoco", "open3d", "trimesh")
    return not any(m == b or m.startswith(b + ".") for m in sys.modules for b in banned)


__all__ = [
    "DiagnosisType",
    "KinematicsPreviewResult",
    "OnsetTimingDecision",
    "adapt_grasp_onset",
    "check_no_banned_sim_imports",
    "get_hand_link_geoms",
    "hand_subtree_links",
    "preview_grasp_kinematics",
]
