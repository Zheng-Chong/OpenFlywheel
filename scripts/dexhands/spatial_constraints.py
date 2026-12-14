"""Pure-CPU spatial constraint chains, dynamic collision ignore, and STCR repair.

Clean-room reimplementation of spatial hand-object constraint decoupling,
per-stage dynamic collision-ignore management, and Segment-Truncate-Combine-Resume
(STCR) deterministic failure repair inspired by HumanoidGen (arXiv:2507.00833).

No HumanoidGen source code is copied or referenced; all geometry and repair logic
is built cleanly on OpenFlywheel's ``DexHandSpec`` and ``CANONICAL_ERROR_CODES``.
Pure-CPU at import and runtime (zero ``isaacsim``, ``omni``, ``pxr``, ``mujoco``,
``trimesh``, or ``open3d`` imports).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.dexhands.closed_loop_primitives import CANONICAL_ERROR_CODES
from scripts.dexhands.hand_registry import DexHandSpec, get_dexhand_spec

ConstraintKind = Literal["point2point", "point2line", "line2point", "parallel", "axial_arc"]
FrameSpace = Literal["hand", "object", "world"]


def _unit_vec(v: Sequence[float] | np.ndarray, default: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Direction vector must be finite, got {arr.tolist()}")
    n = float(np.linalg.norm(arr))
    if n > 1e-12:
        return arr / n
    return np.asarray(default, dtype=np.float64)


def _normalize_T(T: np.ndarray | None) -> np.ndarray:
    if T is None:
        return np.eye(4, dtype=np.float64)
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform matrix, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Transform matrix must be finite")
    return arr


@dataclass(frozen=True)
class HandSemanticFrame:
    """Semantic keypoints and axes in ``ee_frame`` for any ``DexHandSpec``."""

    side: str
    palm_surface_point: np.ndarray
    palm_normal_axis: np.ndarray
    palm_fingers_axis: np.ndarray
    palm_thumb_axis: np.ndarray
    pinch_point: np.ndarray
    pinch_axis: np.ndarray
    hook_point: np.ndarray
    dome_anchor: np.ndarray


def hand_semantic_frame(spec_or_name: str | DexHandSpec, side: str = "left") -> HandSemanticFrame:
    """Build ``HandSemanticFrame`` from a registered or custom ``DexHandSpec`` (mirrored for right)."""
    spec = spec_or_name if isinstance(spec_or_name, DexHandSpec) else get_dexhand_spec(spec_or_name)
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    M = spec.hand_mirror_matrix() if side == "right" else np.eye(3, dtype=np.float64)

    palm_pt = M @ np.asarray(spec.palm_surface_point, dtype=np.float64)
    palm_normal = _unit_vec(M @ np.asarray(spec.palm_normal_axis, dtype=np.float64))
    palm_fingers = _unit_vec(M @ np.asarray(spec.palm_fingers_axis, dtype=np.float64))
    palm_thumb = _unit_vec(M @ np.asarray(spec.palm_thumb_axis, dtype=np.float64))
    pinch_pt = M @ np.asarray(spec.pinch_approach_origin, dtype=np.float64)
    pinch_axis = _unit_vec(-palm_thumb)
    hook_pt = palm_pt + 0.02 * palm_fingers + 0.020 * palm_normal
    dome_pt = M @ np.asarray(spec.dome_anchor_base, dtype=np.float64)

    return HandSemanticFrame(
        side=side,
        palm_surface_point=palm_pt,
        palm_normal_axis=palm_normal,
        palm_fingers_axis=palm_fingers,
        palm_thumb_axis=palm_thumb,
        pinch_point=pinch_pt,
        pinch_axis=pinch_axis,
        hook_point=hook_pt,
        dome_anchor=dome_pt,
    )


@dataclass(frozen=True)
class SpatialConstraint:
    """Relational geometric constraint decoupled from raw joint-angle arrays."""

    name: str
    kind: ConstraintKind
    act_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    act_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    act_in_object_frame: bool = False
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ref_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    ref_frame: FrameSpace = "world"
    tol_lo: float = 0.0
    tol_hi: float = 0.005
    weight: float = 1.0
    stage_scope: Literal["goal", "path"] = "goal"
    arc_angle_rad: float = 0.0
    arc_radius_m: float | None = None
    arc_start_dir: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class ConstraintEvalResult:
    """Evaluation summary over a ``ConstraintChain``."""

    satisfied: bool
    total_cost: float
    residuals: dict[str, float]
    violations: dict[str, float]


@dataclass
class ConstraintChain:
    """Ordered set of constraints for a stage, supporting dynamic ``F_act`` coupling."""

    stage_name: str
    constraints: tuple[SpatialConstraint, ...]
    nominal_wrist_T: np.ndarray | None = None
    w_reg: float = 0.05
    attached_object_T_in_hand: np.ndarray | None = None


def _transform_point(T: np.ndarray, p: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Point vector must be finite, got {arr.tolist()}")
    return T[:3, :3] @ arr + T[:3, 3]


def _transform_dir(T: np.ndarray, v: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Direction vector must be finite, got {arr.tolist()}")
    return _unit_vec(T[:3, :3] @ arr)


def evaluate_constraint(
    constraint: SpatialConstraint,
    T_hand_world: np.ndarray,
    *,
    T_obj_world: np.ndarray | None = None,
    attached_object_T_in_hand: np.ndarray | None = None,
) -> tuple[float, float]:
    """Evaluate a single ``SpatialConstraint`` returning ``(residual, violation)``."""
    Th = _normalize_T(T_hand_world)
    To = _normalize_T(T_obj_world) if T_obj_world is not None else np.eye(4, dtype=np.float64)

    if constraint.act_in_object_frame:
        if attached_object_T_in_hand is not None:
            T_act = Th @ _normalize_T(attached_object_T_in_hand)
        else:
            T_act = To
    else:
        T_act = Th

    if constraint.ref_frame == "object":
        T_ref = To
    elif constraint.ref_frame == "hand":
        T_ref = Th
    else:
        T_ref = np.eye(4, dtype=np.float64)

    p_act = _transform_point(T_act, constraint.act_point)
    v_act = _transform_dir(T_act, constraint.act_axis)
    p_ref = _transform_point(T_ref, constraint.ref_point)
    v_ref = _transform_dir(T_ref, constraint.ref_axis)

    kind = constraint.kind
    if kind == "point2point":
        residual = float(np.linalg.norm(p_act - p_ref))
    elif kind == "point2line":
        diff = p_act - p_ref
        perp = diff - float(diff @ v_ref) * v_ref
        residual = float(np.linalg.norm(perp))
    elif kind == "line2point":
        diff = p_ref - p_act
        perp = diff - float(diff @ v_act) * v_act
        residual = float(np.linalg.norm(perp))
    elif kind == "parallel":
        residual = float(2.0 * math.atan2(float(np.linalg.norm(v_act - v_ref)), float(np.linalg.norm(v_act + v_ref))))
    elif kind == "axial_arc":
        r = p_act - p_ref
        r_axial = float(r @ v_ref)
        r_perp = r - r_axial * v_ref
        rho = float(np.linalg.norm(r_perp))
        terms = [r_axial]
        if constraint.arc_radius_m is not None:
            terms.append(rho - float(constraint.arc_radius_m))
        if constraint.arc_start_dir is not None:
            d0 = _transform_dir(T_ref, constraint.arc_start_dir)
            d0_perp = d0 - float(d0 @ v_ref) * v_ref
            if float(np.linalg.norm(d0_perp)) > 1e-9 and rho > 1e-9:
                u0 = _unit_vec(d0_perp)
                R_sweep = Rotation.from_rotvec(float(constraint.arc_angle_rad) * v_ref).as_matrix()
                u_tgt = _unit_vec(R_sweep @ u0)
                u_cur = r_perp / rho
                ang_err = float(np.arccos(np.clip(float(u_cur @ u_tgt), -1.0, 1.0)))
                arc_scale = float(constraint.arc_radius_m) if constraint.arc_radius_m is not None else max(rho, 0.1)
                terms.append(ang_err * arc_scale)
        residual = float(np.linalg.norm(terms))
    else:
        raise ValueError(f"Unsupported SpatialConstraint kind: {kind!r}")

    violation = max(0.0, float(constraint.tol_lo) - residual, residual - float(constraint.tol_hi))
    return residual, violation


def evaluate_constraints(
    chain: ConstraintChain,
    T_hand_world: np.ndarray,
    *,
    T_obj_world: np.ndarray | None = None,
) -> ConstraintEvalResult:
    """Evaluate all constraints in ``chain``."""
    residuals: dict[str, float] = {}
    violations: dict[str, float] = {}
    total_cost = 0.0
    for c in chain.constraints:
        res, viol = evaluate_constraint(
            c,
            T_hand_world,
            T_obj_world=T_obj_world,
            attached_object_T_in_hand=chain.attached_object_T_in_hand,
        )
        residuals[c.name] = round(float(res), 8)
        violations[c.name] = round(float(viol), 8)
        total_cost += float(c.weight) * (float(viol) ** 2)

    satisfied = all(v <= 1e-7 for v in violations.values())
    return ConstraintEvalResult(
        satisfied=satisfied,
        total_cost=float(total_cost),
        residuals=residuals,
        violations=violations,
    )


def solve_wrist_pose(
    chain: ConstraintChain,
    T_init: np.ndarray,
    *,
    T_obj: np.ndarray | None = None,
    max_nfev: int = 120,
) -> tuple[np.ndarray, ConstraintEvalResult]:
    """Solve for wrist SE(3) ``T_hand_world`` satisfying ``chain`` with nominal regularization."""
    T0 = _normalize_T(T_init)
    T_nom = _normalize_T(chain.nominal_wrist_T) if chain.nominal_wrist_T is not None else None
    w_reg_sqrt = math.sqrt(max(0.0, float(chain.w_reg)))

    def _apply_delta(delta: np.ndarray) -> np.ndarray:
        T_step = np.eye(4, dtype=np.float64)
        T_step[:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix()
        T_step[:3, 3] = delta[:3]
        return T0 @ T_step

    def _residual_vec(delta: np.ndarray) -> np.ndarray:
        T_cur = _apply_delta(delta)
        vals: list[float] = []
        for c in chain.constraints:
            res_val, _ = evaluate_constraint(
                c,
                T_cur,
                T_obj_world=T_obj,
                attached_object_T_in_hand=chain.attached_object_T_in_hand,
            )
            # Target interior of positive tolerance bands so nominal regularization stays in [tol_lo, tol_hi]
            band = max(0.0, float(c.tol_hi) - float(c.tol_lo))
            eff_lo = float(c.tol_lo) + 0.2 * band if (float(c.tol_lo) > 0.0 and band > 0.0) else float(c.tol_lo)
            eff_hi = float(c.tol_lo) + 0.8 * band if band > 0.0 else float(c.tol_hi)
            eff_viol = max(0.0, eff_lo - res_val, res_val - eff_hi)
            vals.append(math.sqrt(max(0.0, float(c.weight))) * eff_viol)
        if T_nom is not None and w_reg_sqrt > 0.0:
            pos_diff = T_cur[:3, 3] - T_nom[:3, 3]
            rot_diff = Rotation.from_matrix(T_nom[:3, :3].T @ T_cur[:3, :3]).as_rotvec()
            vals.extend((w_reg_sqrt * pos_diff).tolist())
            vals.extend((w_reg_sqrt * 0.2 * rot_diff).tolist())
        if not vals:
            return np.zeros(1, dtype=np.float64)
        return np.asarray(vals, dtype=np.float64)

    def _run_from(x0: np.ndarray) -> tuple[np.ndarray, ConstraintEvalResult]:
        res = least_squares(
            _residual_vec,
            x0,
            method="trf",
            max_nfev=int(max_nfev),
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        T_cand = _apply_delta(res.x)
        return T_cand, evaluate_constraints(chain, T_cand, T_obj_world=T_obj)

    T_best, eval_best = _run_from(np.zeros(6, dtype=np.float64))
    if not eval_best.satisfied:
        # Escape 180-degree antiparallel saddle points via orthogonal 90-degree rotation seeds
        seeds: list[np.ndarray] = []
        T_att = _normalize_T(chain.attached_object_T_in_hand) if chain.attached_object_T_in_hand is not None else None
        for c in chain.constraints:
            if c.kind == "parallel":
                v_loc = np.asarray(c.act_axis, dtype=np.float64).reshape(3)
                if c.act_in_object_frame and T_att is not None:
                    v_loc = T_att[:3, :3] @ v_loc
                v_loc = _unit_vec(v_loc)
                basis = np.array([1.0, 0.0, 0.0]) if abs(v_loc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                u_ortho = _unit_vec(np.cross(v_loc, basis))
                for ang in (0.5 * math.pi, -0.5 * math.pi, math.pi):
                    seed = np.zeros(6, dtype=np.float64)
                    seed[3:] = ang * u_ortho
                    seeds.append(seed)
        if not seeds:
            seeds = [
                np.array([0.0, 0.0, 0.0, 0.5 * math.pi, 0.0, 0.0]),
                np.array([0.0, 0.0, 0.0, 0.0, 0.5 * math.pi, 0.0]),
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * math.pi]),
            ]
        for seed in seeds:
            T_cand, eval_cand = _run_from(seed)
            if (eval_cand.satisfied and not eval_best.satisfied) or (
                eval_cand.satisfied == eval_best.satisfied and eval_cand.total_cost < eval_best.total_cost
            ):
                T_best, eval_best = T_cand, eval_cand
            if eval_best.satisfied:
                break

    return T_best, eval_best


class CollisionIgnoreManager:
    """Per-stage dynamic collision-ignore manager.

    Enforces strict collision avoidance during transit/approach/retract while
    permitting intended contact against explicit target/handle IDs during
    in-contact stages. Non-target distractors and table surfaces are never
    automatically ignored.
    """

    DEFAULT_PERMIT_STAGES: frozenset[str] = frozenset(
        {
            "descend",
            "close_contact",
            "hook_insert",
            "arc_pull",
            "place_release",
            "manipulate",
        }
    )

    def __init__(
        self,
        *,
        permit_stages: Iterable[str] | None = None,
        forbidden_objects: Iterable[str] = (),
    ) -> None:
        self.permit_stages: set[str] = set(permit_stages if permit_stages is not None else self.DEFAULT_PERMIT_STAGES)
        self.forbidden_objects: set[str] = {str(o) for o in forbidden_objects}
        self.current_stage: str = ""
        self.ignored_targets: set[str] = set()
        self.history: list[dict[str, Any]] = []

    def set_stage_rule(self, stage: str, *, permit_targets: bool) -> None:
        if permit_targets:
            self.permit_stages.add(stage)
        else:
            self.permit_stages.discard(stage)

    def enter_stage(self, stage: str, target_ids: Iterable[str] = ()) -> frozenset[str]:
        self.current_stage = str(stage)
        if self.current_stage in self.permit_stages:
            self.ignored_targets = {str(t) for t in target_ids if str(t) not in self.forbidden_objects}
        else:
            self.ignored_targets = set()
        self.history.append(
            {
                "stage": self.current_stage,
                "ignored": sorted(self.ignored_targets),
            }
        )
        return frozenset(self.ignored_targets)

    def permit(self, obj_id: str) -> None:
        oid = str(obj_id)
        if oid not in self.forbidden_objects:
            self.ignored_targets.add(oid)

    def forbid(self, obj_id: str) -> None:
        oid = str(obj_id)
        self.forbidden_objects.add(oid)
        self.ignored_targets.discard(oid)

    def is_ignored(self, obj_id: str, stage: str | None = None) -> bool:
        oid = str(obj_id)
        if oid in self.forbidden_objects:
            return False
        effective_stage = self.current_stage if stage is None else str(stage)
        if effective_stage and effective_stage not in self.permit_stages:
            return False
        return oid in self.ignored_targets

    def active_ignores(self) -> frozenset[str]:
        return frozenset(self.ignored_targets)


@dataclass(frozen=True)
class RepairAction:
    """Bounded deterministic repair action produced by ``RepairPolicy``."""

    code: str
    strategy: str
    param_deltas: dict[str, Any]
    constraint_overrides: tuple[SpatialConstraint, ...] = ()
    fallback_grasp_type: str | None = None
    terminal_abort: bool = False
    note: str = ""


def _delta_base_key(key: str) -> str | None:
    if key.endswith("_delta"):
        return key[:-6]
    if "_delta_" in key:
        return key.replace("_delta_", "_", 1)
    return None


_REPAIR_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "standoff_m": (0.0, 0.20),
    "open_frac": (0.0, 1.0),
    "onset_scale": (0.25, 3.0),
    "approach_up_m": (0.0, 0.15),
    "finger_flex_rad": (0.0, 1.0),
    "pinch_aperture_m": (0.0, 0.12),
    "cinch_depth_rad": (0.0, 0.8),
    "squeeze_depth_rad": (0.0, 1.0),
    "thumb_oppose_rad": (-1.0, 1.0),
    "reorient_wrist_yaw_rad": (-math.pi, math.pi),
    "waist_pitch_rad": (-0.5, 0.5),
    "hook_insert_depth_m": (0.0, 0.08),
    "hook_curl_rad": (0.0, 0.8),
    "place_hover_m": (0.0, 0.15),
    "slide_speed_scale": (0.2, 2.0),
    "lift_speed_scale": (0.2, 2.0),
    "release_steps": (0.5, 4.0),
    "step_budget_scale": (0.5, 3.0),
}


def apply_repair_params(params: Mapping[str, Any] | None, action: RepairAction) -> dict[str, Any]:
    """Return updated parameter dictionary applying ``action`` deltas and flags."""
    updated: dict[str, Any] = dict(params or {})
    for key, val in action.param_deltas.items():
        if key.endswith("_mult") and isinstance(val, int | float) and not isinstance(val, bool):
            base_key = key[:-5]
            base_val = updated.get(base_key, 1.0)
            if isinstance(base_val, int | float) and not isinstance(base_val, bool):
                updated[base_key] = float(base_val) * float(val)
            else:
                updated[key] = val
        else:
            base_key = _delta_base_key(key)
            if base_key is not None and isinstance(val, int | float) and not isinstance(val, bool):
                cur = updated.get(base_key, 0.0)
                if isinstance(cur, int | float) and not isinstance(cur, bool):
                    updated[base_key] = float(cur) + float(val)
                else:
                    updated[key] = val
            else:
                updated[key] = val
    if action.fallback_grasp_type is not None:
        updated["grasp_type"] = action.fallback_grasp_type
    for pkey, (lo, hi) in _REPAIR_PARAM_BOUNDS.items():
        if pkey in updated and isinstance(updated[pkey], int | float) and not isinstance(updated[pkey], bool):
            fval = float(updated[pkey])
            updated[pkey] = lo if not math.isfinite(fval) else min(hi, max(lo, fval))
    return updated


class RepairPolicy:
    """Deterministic STCR failure-triggered repair engine over all canonical ``E_*`` codes."""

    def __init__(
        self,
        *,
        max_attempts_per_stage: int = 3,
        max_total_repairs: int = 6,
    ) -> None:
        if int(max_attempts_per_stage) < 1 or int(max_total_repairs) < 1:
            raise ValueError("max_attempts_per_stage and max_total_repairs must be >= 1")
        self.max_attempts_per_stage: int = int(max_attempts_per_stage)
        self.max_total_repairs: int = int(max_total_repairs)
        self.attempt_counts: dict[tuple[str, str], int] = {}
        self.total_repairs: int = 0
        self.used_signatures: set[tuple[str, str, str]] = set()
        self.repair_log: list[RepairAction] = []

    def reset(self) -> None:
        self.attempt_counts.clear()
        self.total_repairs = 0
        self.used_signatures.clear()
        self.repair_log.clear()

    def _build_candidates(
        self,
        code: str,
        stage: str,
        context_params: Mapping[str, Any],
    ) -> list[RepairAction]:
        if code == "E_PREGRASP_COLLISION":
            return [
                RepairAction(
                    code=code,
                    strategy="raise_approach_and_curl_idle",
                    param_deltas={"approach_up_delta_m": 0.025, "curl_idle_fingers": True},
                    note="raise pregrasp height and tuck idle fingers away from obstacle",
                ),
                RepairAction(
                    code=code,
                    strategy="increase_standoff_narrow_open",
                    param_deltas={"standoff_delta_m": 0.015, "open_frac_delta": -0.10},
                    note="back off wrist standoff and tighten preshape aperture",
                ),
                RepairAction(
                    code=code,
                    strategy="pregrasp_collision_exhausted",
                    param_deltas={},
                    terminal_abort=True,
                    note="pregrasp collision unresolved after bounded repairs",
                ),
            ]
        if code == "E_FINGERTIP_MISS":
            return [
                RepairAction(
                    code=code,
                    strategy="tighten_standoff_and_flex",
                    param_deltas={"standoff_delta_m": -0.010, "finger_flex_delta_rad": 0.12},
                    note="move tips closer and add flexion delta",
                ),
                RepairAction(
                    code=code,
                    strategy="widen_pinch_aperture_with_preview",
                    param_deltas={"pinch_aperture_delta_m": 0.008, "use_kinematics_preview_hint": True},
                    note="widen pinch aperture / avoid MP corridor overhang (Sharpa 30mm cube)",
                ),
            ]
        if code == "E_ONSET_EARLY_COLLISION":
            return [
                RepairAction(
                    code=code,
                    strategy="delay_onset_and_open_preshape",
                    param_deltas={"onset_scale_mult": 1.35, "open_frac_delta": 0.12},
                    note="delay grasp closure onset and widen preshape",
                ),
                RepairAction(
                    code=code,
                    strategy="raise_approach_with_thumb_first",
                    param_deltas={"approach_up_delta_m": 0.015, "thumb_first": True},
                    note="hover slightly higher and lead with thumb opposition",
                ),
            ]
        if code == "E_OBJECT_TOPPLED":
            return [
                RepairAction(
                    code=code,
                    strategy="thumb_first_slow_slide",
                    param_deltas={"thumb_first": True, "onset_scale_mult": 1.30, "slide_speed_scale": 0.70},
                    note="brace opposite wall with thumb first and slow slide-in",
                ),
                RepairAction(
                    code=code,
                    strategy="fallback_tripod_pinch",
                    param_deltas={"thumb_first": True},
                    fallback_grasp_type="tripod_pinch",
                    note="switch from wide wrap to lower-disturbance tripod_pinch",
                ),
            ]
        if code == "E_NO_CONTACT":
            return [
                RepairAction(
                    code=code,
                    strategy="cinch_deeper_reduce_standoff",
                    param_deltas={"cinch_depth_delta_rad": 0.15, "standoff_delta_m": -0.008},
                    note="increase finger cinch depth and step closer",
                ),
                RepairAction(
                    code=code,
                    strategy="squeeze_and_reperceive",
                    param_deltas={"squeeze_depth_delta_rad": 0.20, "re_perceive": True},
                    note="increase squeeze depth and refresh target pose estimate",
                ),
            ]
        if code == "E_LOW_OPPOSITION":
            return [
                RepairAction(
                    code=code,
                    strategy="increase_thumb_oppose_and_yaw",
                    param_deltas={"thumb_oppose_delta_rad": 0.15, "reorient_wrist_yaw_delta_rad": 0.15},
                    note="rotate thumb into opposition and re-center wrist yaw",
                ),
                RepairAction(
                    code=code,
                    strategy="fallback_power_cylindrical",
                    param_deltas={},
                    fallback_grasp_type="power_cylindrical",
                    note="switch to multi-finger power_cylindrical opposition",
                ),
            ]
        if code == "E_IK_UNREACHABLE":
            return [
                RepairAction(
                    code=code,
                    strategy="cycle_symmetry_yaw_90",
                    param_deltas={"symmetry_yaw_rad": math.pi / 2.0},
                    note="try +90 deg symmetry yaw branch",
                ),
                RepairAction(
                    code=code,
                    strategy="pitch_waist_and_flip_yaw",
                    param_deltas={"symmetry_yaw_rad": -math.pi / 2.0, "waist_pitch_delta_rad": 0.08},
                    note="try -90 deg symmetry yaw and slight waist pitch",
                ),
                RepairAction(
                    code=code,
                    strategy="switch_to_alternate_arm",
                    param_deltas={"alternate_arm": True},
                    note="delegate grasp to opposite arm",
                ),
            ]
        if code == "E_SLIP_OR_DROP":
            return [
                RepairAction(
                    code=code,
                    strategy="increase_squeeze_slow_lift",
                    param_deltas={"squeeze_depth_delta_rad": 0.20, "lift_speed_scale": 0.65},
                    note="increase closure squeeze and slow vertical lift",
                ),
                RepairAction(
                    code=code,
                    strategy="enable_column_lift",
                    param_deltas={"use_column_lift": True, "squeeze_depth_delta_rad": 0.25},
                    note="hold arm IK and lift via torso lift column",
                ),
            ]
        if code == "E_INCOMPLETE_HOOK":
            return [
                RepairAction(
                    code=code,
                    strategy="deepen_hook_and_curl",
                    param_deltas={"hook_insert_depth_delta_m": 0.010, "hook_curl_delta_rad": 0.15},
                    note="insert hook deeper into handle pocket and increase curl",
                ),
                RepairAction(
                    code=code,
                    strategy="align_arc_tangent",
                    param_deltas={"arc_tangent_align": True},
                    note="re-align wrist tangent to articulated hinge arc",
                ),
            ]
        if code == "E_PLACE_TILT":
            yaw_comp = context_params.get("measured_yaw_off", 0.0)
            return [
                RepairAction(
                    code=code,
                    strategy="raise_place_hover_and_yaw_comp",
                    param_deltas={"place_hover_delta_m": 0.015, "yaw_comp_rad": yaw_comp},
                    note="compensate in-hand yaw slip and hover slightly before release",
                ),
                RepairAction(
                    code=code,
                    strategy="slow_release_ramps",
                    param_deltas={"release_steps_mult": 1.5},
                    note="extend release ramp duration to avoid tipping block",
                ),
            ]
        if code == "E_TIMEOUT":
            budget_left = int(context_params.get("budget_left", 0))
            if budget_left > 0:
                return [
                    RepairAction(
                        code=code,
                        strategy="expand_step_budget",
                        param_deltas={"step_budget_scale": 1.25},
                        note="extend step budget while remaining margin exists",
                    ),
                ]
            return [
                RepairAction(
                    code=code,
                    strategy="timeout_exhausted",
                    param_deltas={},
                    terminal_abort=True,
                    note="no step budget left for timeout recovery",
                ),
            ]
        raise ValueError(f"Unsupported repair error code: {code!r}")

    def propose_repair(
        self,
        outcome_or_code: Any,
        *,
        stage: str | None = None,
        context_params: Mapping[str, Any] | None = None,
    ) -> RepairAction:
        """Select next bounded repair action for a failed primitive outcome or code."""
        if hasattr(outcome_or_code, "code"):
            code = str(outcome_or_code.code)
            stage_name = stage or str(getattr(outcome_or_code, "stage", "unknown"))
        elif isinstance(outcome_or_code, Mapping) and "code" in outcome_or_code:
            code = str(outcome_or_code["code"])
            stage_name = stage or str(outcome_or_code.get("stage", "unknown"))
        else:
            code = str(outcome_or_code)
            stage_name = stage or "unknown"

        if code not in CANONICAL_ERROR_CODES:
            raise ValueError(f"Unknown canonical error code: {code!r}")
        if code == "E_OK":
            return RepairAction(code="E_OK", strategy="noop", param_deltas={})

        key = (stage_name, code)
        attempt = self.attempt_counts.get(key, 0) + 1
        self.attempt_counts[key] = attempt

        if attempt > self.max_attempts_per_stage or self.total_repairs >= self.max_total_repairs:
            action = RepairAction(
                code=code,
                strategy="exhausted_terminal_abort",
                param_deltas={},
                terminal_abort=True,
                note=f"repair budget exhausted for ({stage_name}, {code}) attempt={attempt}",
            )
            self.repair_log.append(action)
            return action

        candidates = self._build_candidates(code, stage_name, context_params or {})
        chosen: RepairAction | None = None
        for cand in candidates:
            sig = (stage_name, code, cand.strategy)
            if sig not in self.used_signatures:
                chosen = cand
                self.used_signatures.add(sig)
                break

        if chosen is None:
            chosen = RepairAction(
                code=code,
                strategy="exhausted_terminal_abort",
                param_deltas={},
                terminal_abort=True,
                note=f"all repair strategies tried for ({stage_name}, {code})",
            )

        if not chosen.terminal_abort:
            self.total_repairs += 1
        self.repair_log.append(chosen)
        return chosen

    def truncate_and_resume(
        self,
        segments: Sequence[Any],
        failed_idx: int,
        outcome: Any,
        current_params: dict[str, Any] | None = None,
    ) -> tuple[list[Any], RepairAction]:
        """STCR contract: preserve prefix ``[:failed_idx]``, patch params, resume from ``[failed_idx:]``."""
        if failed_idx < 0 or failed_idx >= len(segments):
            raise IndexError(f"failed_idx={failed_idx} out of range for {len(segments)} segments")

        raw_stage = outcome.get("stage") if isinstance(outcome, Mapping) else getattr(outcome, "stage", None)
        stage_name = str(raw_stage or getattr(segments[failed_idx], "stage_name", str(segments[failed_idx])))
        action = self.propose_repair(outcome, stage=stage_name, context_params=current_params)
        if action.terminal_abort:
            return [], action

        if current_params is not None:
            patched = apply_repair_params(current_params, action)
            current_params.clear()
            current_params.update(patched)

        return list(segments[failed_idx:]), action


def check_no_banned_sim_imports() -> bool:
    """Confirm no Isaac/MuJoCo/Open3D/trimesh modules were imported."""
    import sys

    banned = ("isaacsim", "omni", "pxr", "mujoco", "open3d", "trimesh")
    return not any(m == b or m.startswith(b + ".") for m in sys.modules for b in banned)


__all__ = [
    "CollisionIgnoreManager",
    "ConstraintChain",
    "ConstraintEvalResult",
    "ConstraintKind",
    "FrameSpace",
    "HandSemanticFrame",
    "RepairAction",
    "RepairPolicy",
    "SpatialConstraint",
    "apply_repair_params",
    "check_no_banned_sim_imports",
    "evaluate_constraint",
    "evaluate_constraints",
    "hand_semantic_frame",
    "solve_wrist_pose",
]
