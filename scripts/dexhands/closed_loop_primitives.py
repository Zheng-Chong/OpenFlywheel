"""Pure-CPU closed-loop dexterous hand stage primitives & bounded retry runner.

Clean-room implementation of factorized staged execution, entry-precondition checks,
multi-modal tactile + joint-lag ``holding()``, and bounded ``AGAIN`` retry loops
inspired by PyRUA-Dex (arXiv:2611.33144).

Pure-CPU at import and runtime (zero ``isaacsim``, ``omni``, ``pxr``, ``mujoco``,
``trimesh``, or ``open3d`` imports). Works across ``sharpa_wave``, ``wuji_hand2_2``,
``wuji_hand2_1``, ``inspire_rh56dftp``, and any custom registered ``DexHandSpec``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from scripts.dexhands.cpu_geometry import PrimitiveGeom
from scripts.dexhands.dexagent_tools import (
    OPPOSITION_MIN_DEG,
    PEN_OK_M,
    HandRig,
    check_penetration,
    grip_hold_quality,
    q1_metric,
)
from scripts.dexhands.hand_registry import DexHandSpec, get_dexhand_spec
from scripts.dexhands.tactile_bridge_unified import (
    JointLagCalibrator,
    TactileContactBridge,
    UnifiedTactileSnapshot,
)

CANONICAL_ERROR_CODES: tuple[str, ...] = (
    "E_OK",
    "E_IK_UNREACHABLE",
    "E_PREGRASP_COLLISION",
    "E_FINGERTIP_MISS",
    "E_ONSET_EARLY_COLLISION",
    "E_NO_CONTACT",
    "E_LOW_OPPOSITION",
    "E_OBJECT_TOPPLED",
    "E_SLIP_OR_DROP",
    "E_INCOMPLETE_HOOK",
    "E_PLACE_TILT",
    "E_TIMEOUT",
)

RECOVERABLE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "E_FINGERTIP_MISS",
        "E_ONSET_EARLY_COLLISION",
        "E_NO_CONTACT",
        "E_LOW_OPPOSITION",
        "E_INCOMPLETE_HOOK",
    }
)

TERMINAL_ERROR_CODES: frozenset[str] = frozenset(
    {
        "E_IK_UNREACHABLE",
        "E_PREGRASP_COLLISION",
        "E_OBJECT_TOPPLED",
        "E_SLIP_OR_DROP",
        "E_PLACE_TILT",
        "E_TIMEOUT",
    }
)

DEFAULT_STAGES: tuple[str, ...] = (
    "pre_shape",
    "approach",
    "descend",
    "close_contact",
    "verify_hold",
    "lift",
    "hook_insert",
    "arc_pull",
    "place_release",
)


@dataclass(frozen=True)
class PrimitiveOutcome:
    """Structured outcome returned by every closed-loop dexterous stage primitive."""

    ok: bool
    stage: str
    code: str
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    steps_used: int = 0

    def __post_init__(self) -> None:
        if self.code not in CANONICAL_ERROR_CODES:
            raise ValueError(f"Unknown canonical error code {self.code!r}; expected one of {CANONICAL_ERROR_CODES}")
        expected_ok = self.code == "E_OK"
        if bool(self.ok) != expected_ok:
            raise ValueError(
                f"Inconsistent PrimitiveOutcome: ok={self.ok!r} must match code=='E_OK' (got code={self.code!r})"
            )
        if int(self.steps_used) < 0:
            raise ValueError(f"steps_used must be >= 0, got {self.steps_used}")
        object.__setattr__(self, "ok", bool(self.ok))
        object.__setattr__(self, "steps_used", int(self.steps_used))
        object.__setattr__(self, "metrics", dict(self.metrics))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stage": self.stage,
            "code": self.code,
            "detail": self.detail,
            "metrics": dict(self.metrics),
            "steps_used": self.steps_used,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrimitiveOutcome:
        return cls(
            ok=bool(data.get("ok", data.get("code") == "E_OK")),
            stage=str(data.get("stage", "")),
            code=str(data.get("code", "E_TIMEOUT")),
            detail=str(data.get("detail", "")),
            metrics=dict(data.get("metrics") or {}),
            steps_used=int(data.get("steps_used", 0)),
        )


@dataclass
class ClosedLoopHandContext:
    """Mutable per-episode execution context shared across closed-loop stage primitives."""

    spec: DexHandSpec
    side: str
    rig: HandRig
    tactile_bridge: TactileContactBridge
    step_budget: int = 300
    steps_used: int = 0
    last_outcomes: dict[str, PrimitiveOutcome] = field(default_factory=dict)
    history: list[PrimitiveOutcome] = field(default_factory=list)
    again: dict[str, PrimitiveOutcome] = field(default_factory=dict)
    held: bool = False
    state: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        spec_or_name: str | DexHandSpec = "sharpa_wave",
        *,
        side: str = "left",
        step_budget: int = 300,
        rig: HandRig | None = None,
        calibrator: JointLagCalibrator | None = None,
        tactile_bridge: TactileContactBridge | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> ClosedLoopHandContext:
        spec = spec_or_name if isinstance(spec_or_name, DexHandSpec) else get_dexhand_spec(spec_or_name)
        hand_rig = rig if rig is not None else HandRig.from_spec(spec, side=side)
        lag_cal = (
            calibrator
            if calibrator is not None
            else JointLagCalibrator(default_threshold_rad=spec.default_lag_threshold_rad)
        )
        bridge = (
            tactile_bridge if tactile_bridge is not None else TactileContactBridge(spec, side=side, calibrator=lag_cal)
        )
        return cls(
            spec=spec,
            side=side,
            rig=hand_rig,
            tactile_bridge=bridge,
            step_budget=int(step_budget),
            state=dict(state or {}),
        )

    def steps_left(self) -> int:
        return max(0, int(self.step_budget) - int(self.steps_used))

    def consume_steps(self, n: int = 1) -> bool:
        count = int(n)
        if count < 0:
            raise ValueError(f"consume_steps requires n >= 0, got {n}")
        if count == 0:
            return True
        if self.steps_left() < count:
            self.steps_used = int(self.step_budget)
            return False
        self.steps_used += count
        return True

    def record(self, outcome: PrimitiveOutcome) -> PrimitiveOutcome:
        self.last_outcomes[outcome.stage] = outcome
        self.history.append(outcome)
        return outcome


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


def _is_valid_T(T: np.ndarray | Mapping[str, Any] | None) -> bool:
    if T is None:
        return True
    if isinstance(T, Mapping):
        for k in ("pos", "euler", "quat_wxyz"):
            if k in T and not _is_finite_array(T[k]):
                return False
        return True
    try:
        arr = np.asarray(T, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return arr.shape == (4, 4) and bool(np.all(np.isfinite(arr)))


def _validate_obj_geoms_transforms(obj_geoms: Any) -> bool:
    if obj_geoms is None:
        return True
    if isinstance(obj_geoms, PrimitiveGeom):
        return _is_valid_T(getattr(obj_geoms, "T", None))
    if isinstance(obj_geoms, tuple) and len(obj_geoms) == 2 and isinstance(obj_geoms[0], PrimitiveGeom):
        return _is_valid_T(getattr(obj_geoms[0], "T", None)) and _is_valid_T(obj_geoms[1])
    if isinstance(obj_geoms, Sequence) and not isinstance(obj_geoms, str | bytes):
        for item in obj_geoms:
            if isinstance(item, PrimitiveGeom):
                if not _is_valid_T(getattr(item, "T", None)):
                    return False
            elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], PrimitiveGeom):
                if not _is_valid_T(getattr(item[0], "T", None)) or not _is_valid_T(item[1]):
                    return False
            else:
                return False
        return True
    return False


def _q_to_vector(
    rig: HandRig,
    q: Mapping[str, float] | Sequence[float] | np.ndarray,
) -> np.ndarray:
    norm = rig.normalize_qpos(q)
    return np.array([norm[j] for j in rig.joints], dtype=np.float64)


def _timeout_outcome(stage: str, detail: str = "step budget exhausted") -> PrimitiveOutcome:
    return PrimitiveOutcome(ok=False, stage=stage, code="E_TIMEOUT", detail=detail, steps_used=0)


def evaluate_holding(
    ctx: ClosedLoopHandContext,
    snapshot: UnifiedTactileSnapshot | None = None,
    *,
    q_cmd: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    q_meas: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    q_empty_closed: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    empty_close_tol_rad: float = 0.03,
    com: Sequence[float] | np.ndarray | None = None,
    mass: float | None = None,
    require_thumb: bool = True,
    min_opposition_deg: float = OPPOSITION_MIN_DEG,
    max_press_frac: float = 0.85,
    q1_min: float = 0.0,
    min_active_fingers: int = 2,
    stage: str = "verify_hold",
    steps_used: int = 0,
) -> PrimitiveOutcome:
    """Evaluate multi-modal tactile + calibrated joint-lag holding quality."""
    Tw = ctx.state.get("T_wrist")
    scalars_ok = all(
        _is_finite_scalar(v) for v in (empty_close_tol_rad, min_opposition_deg, max_press_frac, q1_min)
    ) and (mass is None or _is_finite_scalar(mass))
    arrays_ok = (
        _is_finite_q(q_cmd)
        and _is_finite_q(q_meas)
        and _is_finite_q(q_empty_closed)
        and (com is None or _is_finite_array(com))
        and _is_valid_T(Tw)
    )
    if not scalars_ok or not arrays_ok:
        was_held = ctx.held
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage=stage,
            code="E_SLIP_OR_DROP" if was_held else "E_NO_CONTACT",
            detail="non-finite telemetry or parameter in evaluate_holding",
            steps_used=steps_used,
        )

    snap = snapshot
    if snap is None and q_cmd is not None and q_meas is not None:
        q_cmd_vec = _q_to_vector(ctx.rig, q_cmd)
        q_meas_vec = _q_to_vector(ctx.rig, q_meas)
        link_poses = ctx.rig.link_transforms(q_meas, T_wrist=Tw)
        lag_obs = ctx.tactile_bridge.from_joint_lag(
            q_cmd_vec,
            q_meas_vec,
            ctx.rig.joints,
            link_poses=link_poses,
        )
        snap = ctx.tactile_bridge.fuse(lag_obs)

    if snap is None:
        if ctx.held:
            ctx.held = False
            return PrimitiveOutcome(
                ok=False,
                stage=stage,
                code="E_SLIP_OR_DROP",
                detail="no tactile or joint-lag telemetry while previously holding",
                steps_used=steps_used,
            )
        return PrimitiveOutcome(
            ok=False,
            stage=stage,
            code="E_NO_CONTACT",
            detail="no tactile snapshot or joint-lag telemetry provided",
            steps_used=steps_used,
        )

    for obs in snap.observations:
        if obs.in_contact and (
            (obs.position_w is not None and not _is_finite_array(obs.position_w))
            or (obs.normal_w is not None and not _is_finite_array(obs.normal_w))
            or (obs.normal_force_N is not None and not _is_finite_scalar(obs.normal_force_N))
            or (obs.metric_depth_m is not None and not _is_finite_scalar(obs.metric_depth_m))
        ):
            was_held = ctx.held
            ctx.held = False
            return PrimitiveOutcome(
                ok=False,
                stage=stage,
                code="E_SLIP_OR_DROP" if was_held else "E_NO_CONTACT",
                detail="non-finite contact observation in tactile snapshot",
                steps_used=steps_used,
            )

    active_fingers = snap.active_fingers
    empty_closed = False
    empty_err: float | None = None
    if q_meas is not None and q_empty_closed is not None:
        q_meas_vec = _q_to_vector(ctx.rig, q_meas)
        q_empty_vec = _q_to_vector(ctx.rig, q_empty_closed)
        empty_err = float(np.max(np.abs(q_meas_vec - q_empty_vec)))
        non_lag_active = [o for o in snap.observations if o.in_contact and o.source != "joint_lag"]
        if empty_err <= float(empty_close_tol_rad) and not non_lag_active:
            empty_closed = True

    if len(active_fingers) == 0 or empty_closed:
        was_held = ctx.held
        ctx.held = False
        code = "E_SLIP_OR_DROP" if was_held else "E_NO_CONTACT"
        detail = (
            "empty-air closure reached without object resistance"
            if empty_closed
            else "zero active contact fingers detected"
        )
        metrics: dict[str, Any] = {
            "active_fingers": list(active_fingers),
            "joint_lag_by_finger": dict(snap.joint_lag_by_finger),
            "sources_present": list(snap.sources_present),
        }
        if empty_err is not None:
            metrics["empty_close_err_rad"] = round(empty_err, 5)
        return PrimitiveOutcome(ok=False, stage=stage, code=code, detail=detail, metrics=metrics, steps_used=steps_used)

    opp = snap.opposing_contact(
        com=com,
        min_opposition_deg=min_opposition_deg,
        require_thumb=require_thumb,
        max_press_frac=max_press_frac,
    )
    contacts = snap.to_dexagent_contacts(active_only=True)
    q1_val: float | None = None
    hold_q: dict[str, Any] | None = None
    if com is not None and contacts:
        q1_val = float(q1_metric(contacts, com))
        if mass is not None:
            hold_q = grip_hold_quality(contacts, com, float(mass))

    metrics = {
        "active_fingers": list(active_fingers),
        "opposition_deg": float(opp["opposition_deg"]),
        "pair": opp.get("pair"),
        "joint_lag_by_finger": dict(snap.joint_lag_by_finger),
        "total_normal_force_N": snap.total_normal_force_N,
        "max_metric_depth_m": snap.max_metric_depth_m,
        "sources_present": list(snap.sources_present),
    }
    if q1_val is not None:
        metrics["q1"] = round(q1_val, 5)
    if hold_q is not None:
        metrics["need_n"] = hold_q.get("need_n")
        metrics["hold_opposed"] = hold_q.get("opposed")

    low_q1 = q1_min > 0.0 and (q1_val is None or q1_val < float(q1_min))
    if len(active_fingers) < int(min_active_fingers) or not opp["ok"] or low_q1:
        reason = opp["reason"]
        if low_q1:
            reason = f"{reason}; q1={q1_val or 0.0:.4f} < {q1_min:.4f}"
        return PrimitiveOutcome(
            ok=False,
            stage=stage,
            code="E_LOW_OPPOSITION",
            detail=reason,
            metrics=metrics,
            steps_used=steps_used,
        )

    ctx.held = True
    return PrimitiveOutcome(
        ok=True,
        stage=stage,
        code="E_OK",
        detail="opposing contact verified",
        metrics=metrics,
        steps_used=steps_used,
    )


def pre_shape(
    ctx: ClosedLoopHandContext,
    q_preshape: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    *,
    obj_geoms: PrimitiveGeom | Sequence[PrimitiveGeom | tuple[PrimitiveGeom, np.ndarray]] | None = None,
    T_wrist: np.ndarray | None = None,
    floor_z: float | None = None,
    pen_ok_m: float = PEN_OK_M,
    steps: int = 1,
) -> PrimitiveOutcome:
    """Configure hand preshape and check initial self/object/floor clearance."""
    if not ctx.consume_steps(steps):
        return _timeout_outcome("pre_shape")

    target_q = q_preshape if q_preshape is not None else ctx.state.get("q_preshape")
    if target_q is None:
        target_q = ctx.rig.finger_targets(0.0)
    Tw = T_wrist if T_wrist is not None else ctx.state.get("T_wrist")
    geoms = obj_geoms if obj_geoms is not None else ctx.state.get("obj_geoms")

    if (
        not _is_finite_q(target_q)
        or not _is_valid_T(Tw)
        or (floor_z is not None and not _is_finite_scalar(floor_z))
        or not _is_finite_scalar(pen_ok_m)
        or not _validate_obj_geoms_transforms(geoms)
    ):
        return PrimitiveOutcome(
            ok=False,
            stage="pre_shape",
            code="E_PREGRASP_COLLISION",
            detail="invalid or non-finite preshape input or object transform",
            steps_used=steps,
        )

    q_norm = ctx.rig.normalize_qpos(target_q)
    ctx.state["q_preshape"] = q_norm

    if geoms is not None or floor_z is not None:
        try:
            pen = check_penetration(
                ctx.rig,
                q_norm,
                geoms if geoms is not None else (),
                T_wrist=Tw,
                floor_z=floor_z,
                pen_ok_m=pen_ok_m,
            )
        except (FileNotFoundError, ValueError) as exc:
            msg = str(exc).lower()
            if isinstance(exc, ValueError) and not any(
                tok in msg for tok in ("stl", "lfs", "unable to parse", "convexhull")
            ):
                raise
            from scripts.dexhands.kinematics_preview import preview_grasp_kinematics

            preview = preview_grasp_kinematics(
                ctx.rig,
                np.eye(4, dtype=np.float64) if Tw is None else Tw,
                q_norm,
                geoms if geoms is not None else (),
                floor_z=floor_z,
                pen_tol_m=pen_ok_m,
                geometry_mode="capsule",
            )
            if preview.colliding_links:
                return PrimitiveOutcome(
                    ok=False,
                    stage="pre_shape",
                    code="E_PREGRASP_COLLISION",
                    detail=f"capsule fallback collision on {preview.colliding_links}",
                    metrics={
                        "colliding_links": list(preview.colliding_links),
                        "used_capsule_fallback": True,
                        "per_finger_clearance_m": dict(preview.per_finger_clearance_m),
                    },
                    steps_used=steps,
                )
            return PrimitiveOutcome(
                ok=True,
                stage="pre_shape",
                code="E_OK",
                detail=f"preshape clear (capsule fallback: {exc})",
                metrics={
                    "used_capsule_fallback": True,
                    "per_finger_clearance_m": dict(preview.per_finger_clearance_m),
                },
                steps_used=steps,
            )
        if not pen["ok"]:
            return PrimitiveOutcome(
                ok=False,
                stage="pre_shape",
                code="E_PREGRASP_COLLISION",
                detail="; ".join(pen["issues"]) or "pregrasp penetration detected",
                metrics=pen,
                steps_used=steps,
            )
        return PrimitiveOutcome(
            ok=True,
            stage="pre_shape",
            code="E_OK",
            detail="preshape clear",
            metrics={"max_pen_m": pen["max_pen_m"]},
            steps_used=steps,
        )

    return PrimitiveOutcome(
        ok=True,
        stage="pre_shape",
        code="E_OK",
        detail="preshape normalized",
        metrics={"dof": len(q_norm)},
        steps_used=steps,
    )


def approach(
    ctx: ClosedLoopHandContext,
    ik_pos_err_m: float = 0.0,
    ik_rot_err_deg: float = 0.0,
    *,
    preview_result: Any = None,
    pen_result: Mapping[str, Any] | None = None,
    ik_pos_tol_m: float = 0.005,
    ik_rot_tol_deg: float = 5.0,
    steps: int = 1,
) -> PrimitiveOutcome:
    """Move wrist to pre-grasp standoff, validating IK and optional kinematics preview."""
    if not ctx.consume_steps(steps):
        return _timeout_outcome("approach")

    if not all(_is_finite_scalar(v) for v in (ik_pos_err_m, ik_rot_err_deg, ik_pos_tol_m, ik_rot_tol_deg)):
        return PrimitiveOutcome(
            ok=False,
            stage="approach",
            code="E_IK_UNREACHABLE",
            detail="non-finite IK error or tolerance in approach",
            steps_used=steps,
        )

    metrics: dict[str, Any] = {
        "ik_pos_err_m": float(ik_pos_err_m),
        "ik_rot_err_deg": float(ik_rot_err_deg),
    }
    if float(ik_pos_err_m) > float(ik_pos_tol_m) or float(ik_rot_err_deg) > float(ik_rot_tol_deg):
        return PrimitiveOutcome(
            ok=False,
            stage="approach",
            code="E_IK_UNREACHABLE",
            detail=f"IK error pos={ik_pos_err_m:.4f}m rot={ik_rot_err_deg:.1f}deg exceeds tolerance",
            metrics=metrics,
            steps_used=steps,
        )

    if preview_result is not None and not bool(getattr(preview_result, "clear", True)):
        diag = str(getattr(preview_result, "diagnosis", "adjust_wrist"))
        metrics.update(
            {
                "diagnosis": diag,
                "palm_error_m": float(getattr(preview_result, "palm_error_m", 0.0)),
                "colliding_links": list(getattr(preview_result, "colliding_links", [])),
            }
        )
        code = "E_PREGRASP_COLLISION" if diag == "adjust_wrist" else "E_FINGERTIP_MISS"
        return PrimitiveOutcome(
            ok=False,
            stage="approach",
            code=code,
            detail=f"kinematics preview flagged {diag}",
            metrics=metrics,
            steps_used=steps,
        )

    if pen_result is not None and not bool(pen_result.get("ok", True)):
        metrics.update(dict(pen_result))
        return PrimitiveOutcome(
            ok=False,
            stage="approach",
            code="E_PREGRASP_COLLISION",
            detail="; ".join(pen_result.get("issues", ())) or "approach collision",
            metrics=metrics,
            steps_used=steps,
        )

    return PrimitiveOutcome(
        ok=True,
        stage="approach",
        code="E_OK",
        detail="approach clear",
        metrics=metrics,
        steps_used=steps,
    )


def descend(
    ctx: ClosedLoopHandContext,
    *,
    obj_tilt_deg: float = 0.0,
    max_tilt_deg: float = 20.0,
    preview_result: Any = None,
    onset_early_collision: bool = False,
    ik_err_m: float = 0.0,
    ik_tol_m: float = 0.005,
    steps: int = 1,
) -> PrimitiveOutcome:
    """Descend or slide in toward grasp onset while guarding toppling and premature contact."""
    if not ctx.consume_steps(steps):
        return _timeout_outcome("descend")

    if not all(_is_finite_scalar(v) for v in (ik_err_m, ik_tol_m)):
        return PrimitiveOutcome(
            ok=False,
            stage="descend",
            code="E_IK_UNREACHABLE",
            detail="non-finite IK error or tolerance in descend",
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (obj_tilt_deg, max_tilt_deg)):
        return PrimitiveOutcome(
            ok=False,
            stage="descend",
            code="E_OBJECT_TOPPLED",
            detail="non-finite object tilt in descend",
            steps_used=steps,
        )

    metrics: dict[str, Any] = {
        "ik_err_m": float(ik_err_m),
        "obj_tilt_deg": float(obj_tilt_deg),
        "onset_early_collision": bool(onset_early_collision),
    }
    if float(ik_err_m) > float(ik_tol_m):
        return PrimitiveOutcome(
            ok=False,
            stage="descend",
            code="E_IK_UNREACHABLE",
            detail=f"descend IK error {ik_err_m:.4f}m > {ik_tol_m:.4f}m",
            metrics=metrics,
            steps_used=steps,
        )
    if onset_early_collision:
        return PrimitiveOutcome(
            ok=False,
            stage="descend",
            code="E_ONSET_EARLY_COLLISION",
            detail="finger or MP corridor collided before grasp onset",
            metrics=metrics,
            steps_used=steps,
        )
    if float(obj_tilt_deg) > float(max_tilt_deg):
        return PrimitiveOutcome(
            ok=False,
            stage="descend",
            code="E_OBJECT_TOPPLED",
            detail=f"object tilted {obj_tilt_deg:.1f}deg > {max_tilt_deg:.1f}deg during descend",
            metrics=metrics,
            steps_used=steps,
        )
    if preview_result is not None and not bool(getattr(preview_result, "clear", True)):
        diag = str(getattr(preview_result, "diagnosis", "adjust_fingers"))
        code = "E_FINGERTIP_MISS" if diag == "adjust_fingers" else "E_PREGRASP_COLLISION"
        metrics["diagnosis"] = diag
        metrics["colliding_links"] = list(getattr(preview_result, "colliding_links", []))
        return PrimitiveOutcome(
            ok=False,
            stage="descend",
            code=code,
            detail=f"descend preview flagged {diag}",
            metrics=metrics,
            steps_used=steps,
        )

    return PrimitiveOutcome(
        ok=True,
        stage="descend",
        code="E_OK",
        detail="descend ready for grasp onset",
        metrics=metrics,
        steps_used=steps,
    )


def close_contact(
    ctx: ClosedLoopHandContext,
    *,
    snapshot: UnifiedTactileSnapshot | None = None,
    q_cmd: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    q_meas: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    q_empty_closed: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    empty_close_tol_rad: float = 0.03,
    com: Sequence[float] | np.ndarray | None = None,
    mass: float | None = None,
    obj_tilt_deg: float = 0.0,
    max_tilt_deg: float = 25.0,
    onset_early_collision: bool = False,
    require_thumb: bool = True,
    min_opposition_deg: float = OPPOSITION_MIN_DEG,
    max_press_frac: float = 0.85,
    q1_min: float = 0.0,
    min_active_fingers: int = 2,
    steps: int = 1,
) -> PrimitiveOutcome:
    """Close fingers around object and verify opposing tactile/lag contact."""
    if not ctx.consume_steps(steps):
        return _timeout_outcome("close_contact")

    if onset_early_collision:
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="close_contact",
            code="E_ONSET_EARLY_COLLISION",
            detail="premature finger collision at closure onset",
            metrics={"onset_early_collision": True},
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (obj_tilt_deg, max_tilt_deg)) or float(obj_tilt_deg) > float(max_tilt_deg):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="close_contact",
            code="E_OBJECT_TOPPLED",
            detail=f"object tilted {obj_tilt_deg}deg > {max_tilt_deg}deg during closure",
            metrics={"obj_tilt_deg": float(obj_tilt_deg) if _is_finite_scalar(obj_tilt_deg) else None},
            steps_used=steps,
        )

    return evaluate_holding(
        ctx,
        snapshot=snapshot,
        q_cmd=q_cmd,
        q_meas=q_meas,
        q_empty_closed=q_empty_closed,
        empty_close_tol_rad=empty_close_tol_rad,
        com=com,
        mass=mass,
        require_thumb=require_thumb,
        min_opposition_deg=min_opposition_deg,
        max_press_frac=max_press_frac,
        q1_min=q1_min,
        min_active_fingers=min_active_fingers,
        stage="close_contact",
        steps_used=steps,
    )


def verify_hold(
    ctx: ClosedLoopHandContext,
    *,
    snapshot: UnifiedTactileSnapshot | None = None,
    q_cmd: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    q_meas: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    q_empty_closed: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    empty_close_tol_rad: float = 0.03,
    com: Sequence[float] | np.ndarray | None = None,
    mass: float | None = None,
    obj_dropped: bool = False,
    obj_tilt_deg: float = 0.0,
    max_tilt_deg: float = 35.0,
    require_thumb: bool = True,
    min_opposition_deg: float = OPPOSITION_MIN_DEG,
    max_press_frac: float = 0.85,
    q1_min: float = 0.0,
    min_active_fingers: int = 2,
    steps: int = 0,
) -> PrimitiveOutcome:
    """Entry-precondition-guarded hold verification before lifting."""
    has_telemetry = snapshot is not None or (q_cmd is not None and q_meas is not None)
    if not ctx.held and not has_telemetry:
        return PrimitiveOutcome(
            ok=False,
            stage="verify_hold",
            code="E_NO_CONTACT",
            detail="precondition failed: hand not holding",
            steps_used=0,
        )

    if not ctx.consume_steps(steps):
        return _timeout_outcome("verify_hold")

    if obj_dropped:
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="verify_hold",
            code="E_SLIP_OR_DROP",
            detail="object dropped during hold verification",
            metrics={"obj_dropped": True},
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (obj_tilt_deg, max_tilt_deg)) or float(obj_tilt_deg) > float(max_tilt_deg):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="verify_hold",
            code="E_OBJECT_TOPPLED",
            detail=f"object tilted {obj_tilt_deg}deg > {max_tilt_deg}deg during hold",
            metrics={"obj_tilt_deg": float(obj_tilt_deg) if _is_finite_scalar(obj_tilt_deg) else None},
            steps_used=steps,
        )

    if has_telemetry:
        return evaluate_holding(
            ctx,
            snapshot=snapshot,
            q_cmd=q_cmd,
            q_meas=q_meas,
            q_empty_closed=q_empty_closed,
            empty_close_tol_rad=empty_close_tol_rad,
            com=com,
            mass=mass,
            require_thumb=require_thumb,
            min_opposition_deg=min_opposition_deg,
            max_press_frac=max_press_frac,
            q1_min=q1_min,
            min_active_fingers=min_active_fingers,
            stage="verify_hold",
            steps_used=steps,
        )

    return PrimitiveOutcome(
        ok=True,
        stage="verify_hold",
        code="E_OK",
        detail="hold state confirmed",
        metrics={"held": True},
        steps_used=steps,
    )


def lift(
    ctx: ClosedLoopHandContext,
    lift_dz_m: float = 0.10,
    *,
    target_lift_m: float = 0.08,
    obj_dropped: bool = False,
    obj_tilt_deg: float = 0.0,
    max_tilt_deg: float = 35.0,
    ik_err_m: float = 0.0,
    ik_tol_m: float = 0.01,
    snapshot: UnifiedTactileSnapshot | None = None,
    q_cmd: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    q_meas: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    com: Sequence[float] | np.ndarray | None = None,
    mass: float | None = None,
    steps: int = 1,
) -> PrimitiveOutcome:
    """Lift grasped object while guarding zero-step hold precondition and slip."""
    if not ctx.held:
        return PrimitiveOutcome(
            ok=False,
            stage="lift",
            code="E_NO_CONTACT",
            detail="precondition failed: hand not holding before lift",
            steps_used=0,
        )

    if not ctx.consume_steps(steps):
        return _timeout_outcome("lift")

    if not all(_is_finite_scalar(v) for v in (ik_err_m, ik_tol_m)):
        return PrimitiveOutcome(
            ok=False,
            stage="lift",
            code="E_IK_UNREACHABLE",
            detail="non-finite IK error or tolerance in lift",
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (obj_tilt_deg, max_tilt_deg)):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="lift",
            code="E_OBJECT_TOPPLED",
            detail="non-finite object tilt in lift",
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (lift_dz_m, target_lift_m)):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="lift",
            code="E_SLIP_OR_DROP",
            detail="non-finite lift displacement in lift",
            steps_used=steps,
        )

    metrics: dict[str, Any] = {
        "lift_dz_m": float(lift_dz_m),
        "target_lift_m": float(target_lift_m),
        "ik_err_m": float(ik_err_m),
        "obj_tilt_deg": float(obj_tilt_deg),
    }
    if float(ik_err_m) > float(ik_tol_m):
        return PrimitiveOutcome(
            ok=False,
            stage="lift",
            code="E_IK_UNREACHABLE",
            detail=f"lift IK error {ik_err_m:.4f}m > {ik_tol_m:.4f}m",
            metrics=metrics,
            steps_used=steps,
        )
    if float(obj_tilt_deg) > float(max_tilt_deg):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="lift",
            code="E_OBJECT_TOPPLED",
            detail=f"object tilted {obj_tilt_deg:.1f}deg > {max_tilt_deg:.1f}deg during lift",
            metrics=metrics,
            steps_used=steps,
        )
    if obj_dropped or float(lift_dz_m) < float(target_lift_m):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="lift",
            code="E_SLIP_OR_DROP",
            detail=f"lift failed (dropped={obj_dropped}, dz={lift_dz_m:.4f}m < {target_lift_m:.4f}m)",
            metrics=metrics,
            steps_used=steps,
        )

    if snapshot is not None or (q_cmd is not None and q_meas is not None):
        hold_res = evaluate_holding(
            ctx,
            snapshot=snapshot,
            q_cmd=q_cmd,
            q_meas=q_meas,
            com=com,
            mass=mass,
            stage="lift",
            steps_used=steps,
        )
        if not hold_res.ok:
            return hold_res
        merged = dict(hold_res.metrics)
        merged.update(metrics)
        return PrimitiveOutcome(
            ok=True,
            stage="lift",
            code="E_OK",
            detail="lift succeeded with retained grip",
            metrics=merged,
            steps_used=steps,
        )

    return PrimitiveOutcome(
        ok=True,
        stage="lift",
        code="E_OK",
        detail="lift succeeded",
        metrics=metrics,
        steps_used=steps,
    )


def hook_insert(
    ctx: ClosedLoopHandContext,
    *,
    insert_depth_m: float = 0.02,
    min_depth_m: float = 0.01,
    clearance_ok: bool = True,
    ik_err_m: float = 0.0,
    ik_tol_m: float = 0.005,
    steps: int = 1,
) -> PrimitiveOutcome:
    """Insert hooked fingers into handle/strap pocket prior to pulling."""
    if not ctx.consume_steps(steps):
        return _timeout_outcome("hook_insert")

    if not all(_is_finite_scalar(v) for v in (ik_err_m, ik_tol_m)):
        return PrimitiveOutcome(
            ok=False,
            stage="hook_insert",
            code="E_IK_UNREACHABLE",
            detail="non-finite IK error or tolerance in hook_insert",
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (insert_depth_m, min_depth_m)):
        ctx.state["hook_inserted"] = False
        return PrimitiveOutcome(
            ok=False,
            stage="hook_insert",
            code="E_INCOMPLETE_HOOK",
            detail="non-finite insert depth in hook_insert",
            steps_used=steps,
        )

    metrics = {
        "insert_depth_m": float(insert_depth_m),
        "min_depth_m": float(min_depth_m),
        "clearance_ok": bool(clearance_ok),
        "ik_err_m": float(ik_err_m),
    }
    if float(ik_err_m) > float(ik_tol_m):
        return PrimitiveOutcome(
            ok=False,
            stage="hook_insert",
            code="E_IK_UNREACHABLE",
            detail=f"hook_insert IK error {ik_err_m:.4f}m > {ik_tol_m:.4f}m",
            metrics=metrics,
            steps_used=steps,
        )
    if not clearance_ok:
        return PrimitiveOutcome(
            ok=False,
            stage="hook_insert",
            code="E_PREGRASP_COLLISION",
            detail="handle pocket approach blocked by collision",
            metrics=metrics,
            steps_used=steps,
        )
    if float(insert_depth_m) < float(min_depth_m):
        ctx.state["hook_inserted"] = False
        return PrimitiveOutcome(
            ok=False,
            stage="hook_insert",
            code="E_INCOMPLETE_HOOK",
            detail=f"hook insertion depth {insert_depth_m:.4f}m < {min_depth_m:.4f}m",
            metrics=metrics,
            steps_used=steps,
        )

    ctx.state["hook_inserted"] = True
    return PrimitiveOutcome(
        ok=True,
        stage="hook_insert",
        code="E_OK",
        detail="hook engaged",
        metrics=metrics,
        steps_used=steps,
    )


def arc_pull(
    ctx: ClosedLoopHandContext,
    *,
    arc_progress: float = 1.0,
    target_progress: float = 0.85,
    hand_gap_m: float = 0.0,
    max_gap_m: float = 0.06,
    ik_err_m: float = 0.0,
    ik_tol_m: float = 0.01,
    steps: int = 1,
) -> PrimitiveOutcome:
    """Execute articulated arc pull (e.g., car door / drawer), checking hook precondition."""
    if "hook_insert" in ctx.last_outcomes and not ctx.last_outcomes["hook_insert"].ok:
        return PrimitiveOutcome(
            ok=False,
            stage="arc_pull",
            code="E_INCOMPLETE_HOOK",
            detail="precondition failed: hook_insert not completed",
            steps_used=0,
        )

    if not ctx.consume_steps(steps):
        return _timeout_outcome("arc_pull")

    if not all(_is_finite_scalar(v) for v in (ik_err_m, ik_tol_m)):
        return PrimitiveOutcome(
            ok=False,
            stage="arc_pull",
            code="E_IK_UNREACHABLE",
            detail="non-finite IK error or tolerance in arc_pull",
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (hand_gap_m, max_gap_m)):
        return PrimitiveOutcome(
            ok=False,
            stage="arc_pull",
            code="E_SLIP_OR_DROP",
            detail="non-finite hand gap in arc_pull",
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (arc_progress, target_progress)):
        return PrimitiveOutcome(
            ok=False,
            stage="arc_pull",
            code="E_INCOMPLETE_HOOK",
            detail="non-finite arc progress in arc_pull",
            steps_used=steps,
        )

    metrics = {
        "arc_progress": float(arc_progress),
        "target_progress": float(target_progress),
        "hand_gap_m": float(hand_gap_m),
        "ik_err_m": float(ik_err_m),
    }
    if float(ik_err_m) > float(ik_tol_m):
        return PrimitiveOutcome(
            ok=False,
            stage="arc_pull",
            code="E_IK_UNREACHABLE",
            detail=f"arc_pull IK error {ik_err_m:.4f}m > {ik_tol_m:.4f}m",
            metrics=metrics,
            steps_used=steps,
        )
    if float(hand_gap_m) > float(max_gap_m):
        return PrimitiveOutcome(
            ok=False,
            stage="arc_pull",
            code="E_SLIP_OR_DROP",
            detail=f"handle slipped: gap {hand_gap_m:.4f}m > {max_gap_m:.4f}m",
            metrics=metrics,
            steps_used=steps,
        )
    if float(arc_progress) < float(target_progress):
        return PrimitiveOutcome(
            ok=False,
            stage="arc_pull",
            code="E_INCOMPLETE_HOOK",
            detail=f"arc pull progress {arc_progress:.2f} < {target_progress:.2f}",
            metrics=metrics,
            steps_used=steps,
        )

    return PrimitiveOutcome(
        ok=True,
        stage="arc_pull",
        code="E_OK",
        detail="arc pull completed",
        metrics=metrics,
        steps_used=steps,
    )


def place_release(
    ctx: ClosedLoopHandContext,
    *,
    xy_err_m: float = 0.0,
    z_err_m: float = 0.0,
    tilt_deg: float = 0.0,
    xy_tol_m: float = 0.015,
    z_tol_m: float = 0.010,
    tilt_tol_deg: float = 10.0,
    dropped_early: bool = False,
    steps: int = 1,
) -> PrimitiveOutcome:
    """Place held object at target pose and release fingers cleanly."""
    if not ctx.held:
        return PrimitiveOutcome(
            ok=False,
            stage="place_release",
            code="E_NO_CONTACT",
            detail="precondition failed: hand not holding object to place",
            steps_used=0,
        )

    if not ctx.consume_steps(steps):
        return _timeout_outcome("place_release")

    if not all(_is_finite_scalar(v) for v in (tilt_deg, tilt_tol_deg)):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="place_release",
            code="E_PLACE_TILT",
            detail="non-finite tilt in place_release",
            steps_used=steps,
        )
    if not all(_is_finite_scalar(v) for v in (xy_err_m, z_err_m, xy_tol_m, z_tol_m)):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="place_release",
            code="E_FINGERTIP_MISS",
            detail="non-finite placement offset in place_release",
            steps_used=steps,
        )

    metrics = {
        "xy_err_m": float(xy_err_m),
        "z_err_m": float(z_err_m),
        "tilt_deg": float(tilt_deg),
        "dropped_early": bool(dropped_early),
    }
    if dropped_early:
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="place_release",
            code="E_SLIP_OR_DROP",
            detail="object dropped before reaching placement zone",
            metrics=metrics,
            steps_used=steps,
        )
    if float(tilt_deg) > float(tilt_tol_deg):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="place_release",
            code="E_PLACE_TILT",
            detail=f"placed object tilt {tilt_deg:.1f}deg > {tilt_tol_deg:.1f}deg",
            metrics=metrics,
            steps_used=steps,
        )
    if float(xy_err_m) > float(xy_tol_m) or float(z_err_m) > float(z_tol_m):
        ctx.held = False
        return PrimitiveOutcome(
            ok=False,
            stage="place_release",
            code="E_FINGERTIP_MISS",
            detail=f"placement offset xy={xy_err_m:.4f}m z={z_err_m:.4f}m exceeds tolerance",
            metrics=metrics,
            steps_used=steps,
        )

    ctx.held = False
    return PrimitiveOutcome(
        ok=True,
        stage="place_release",
        code="E_OK",
        detail="placement and release complete",
        metrics=metrics,
        steps_used=steps,
    )


@dataclass(frozen=True)
class StageRunSummary:
    """Complete execution summary from ``StageRunner.run()``."""

    ok: bool
    stages_ordered: tuple[str, ...]
    entered: tuple[str, ...]
    completed: tuple[str, ...]
    last_outcomes: dict[str, PrimitiveOutcome]
    history: tuple[PrimitiveOutcome, ...]
    passes_used: int
    retries: int
    steps_used: int
    step_budget: int
    budget_left: int
    first_failed_stage: str | None
    terminal_code: str
    aborted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stages_ordered": list(self.stages_ordered),
            "entered": list(self.entered),
            "completed": list(self.completed),
            "last_outcomes": {k: v.to_dict() for k, v in self.last_outcomes.items()},
            "history": [o.to_dict() for o in self.history],
            "passes_used": self.passes_used,
            "retries": self.retries,
            "steps_used": self.steps_used,
            "step_budget": self.step_budget,
            "budget_left": self.budget_left,
            "first_failed_stage": self.first_failed_stage,
            "terminal_code": self.terminal_code,
            "aborted": self.aborted,
        }


StageFn = Callable[[ClosedLoopHandContext], PrimitiveOutcome]


class StageRunner:
    """PyRUA-Dex-style bounded ``AGAIN`` retry runner over ordered stage primitives."""

    def __init__(
        self,
        stages: Sequence[tuple[str, StageFn]],
        *,
        step_budget: int = 300,
        max_passes: int = 3,
        again: bool = True,
        on_outcome: Callable[[PrimitiveOutcome, ClosedLoopHandContext], bool | None] | None = None,
        repair_hook: Callable[[PrimitiveOutcome, ClosedLoopHandContext], Any] | None = None,
    ) -> None:
        if not stages:
            raise ValueError("StageRunner requires at least one (stage_name, fn) pair")
        names = [name for name, _ in stages]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate stage names in StageRunner: {names}")
        if int(max_passes) < 1:
            raise ValueError(f"max_passes must be >= 1, got {max_passes}")
        self.stages: tuple[tuple[str, StageFn], ...] = tuple(stages)
        self.step_budget: int = int(step_budget)
        self.max_passes: int = int(max_passes)
        self.again: bool = bool(again)
        self.on_outcome = on_outcome
        self.repair_hook = repair_hook
        self.history: list[PrimitiveOutcome] = []
        self.last_outcomes: dict[str, PrimitiveOutcome] = {}

    def run(
        self,
        ctx: ClosedLoopHandContext | None = None,
        *,
        spec_or_name: str | DexHandSpec = "sharpa_wave",
        side: str = "left",
    ) -> StageRunSummary:
        if ctx is None:
            ctx = ClosedLoopHandContext.create(spec_or_name, side=side, step_budget=self.step_budget)

        self.history = []
        self.last_outcomes = {}

        ordered_names = tuple(name for name, _ in self.stages)
        stage_map = dict(self.stages)
        todo = list(ordered_names)
        last: dict[str, PrimitiveOutcome] = {}
        entered: list[str] = []
        passes_used = 0
        aborted = False

        while todo and ctx.steps_left() > 0 and passes_used < self.max_passes:
            passes_used += 1
            steps_before = ctx.steps_used
            failed_name: str | None = None

            for name in todo:
                if name not in entered:
                    entered.append(name)
                outcome = stage_map[name](ctx)
                if outcome.stage != name:
                    outcome = PrimitiveOutcome(
                        ok=outcome.ok,
                        stage=name,
                        code=outcome.code,
                        detail=outcome.detail,
                        metrics=outcome.metrics,
                        steps_used=outcome.steps_used,
                    )
                ctx.record(outcome)
                last[name] = outcome
                self.last_outcomes[name] = outcome
                self.history.append(outcome)

                if not outcome.ok and self.repair_hook is not None:
                    self.repair_hook(outcome, ctx)

                if self.on_outcome is not None and bool(self.on_outcome(outcome, ctx)):
                    aborted = True
                    break

                if not outcome.ok:
                    failed_name = name
                    break

                if ctx.steps_left() <= 0:
                    break

            if aborted:
                break

            if failed_name is not None:
                failed_idx = ordered_names.index(failed_name)
                for downstream in ordered_names[failed_idx + 1 :]:
                    last.pop(downstream, None)
                    self.last_outcomes.pop(downstream, None)
                todo = list(ordered_names[failed_idx:])
            else:
                todo = [name for name in ordered_names if name not in last or not last[name].ok]
            steps_used_in_pass = ctx.steps_used - steps_before
            if not todo or not self.again or steps_used_in_pass == 0:
                break
            ctx.again = dict(last)

        completed = tuple(name for name in ordered_names if name in last and last[name].ok)
        ok = len(completed) == len(ordered_names) and not aborted
        first_failed = next((name for name in ordered_names if name not in last or not last[name].ok), None)
        if ok:
            terminal_code = "E_OK"
        elif first_failed is not None and first_failed in last:
            terminal_code = last[first_failed].code
        else:
            terminal_code = "E_TIMEOUT"

        return StageRunSummary(
            ok=ok,
            stages_ordered=ordered_names,
            entered=tuple(entered),
            completed=completed,
            last_outcomes=dict(last),
            history=tuple(ctx.history),
            passes_used=passes_used,
            retries=max(0, passes_used - 1),
            steps_used=ctx.steps_used,
            step_budget=ctx.step_budget,
            budget_left=ctx.steps_left(),
            first_failed_stage=first_failed,
            terminal_code=terminal_code,
            aborted=aborted,
        )


def check_no_banned_sim_imports() -> bool:
    """Confirm no Isaac/MuJoCo/Open3D/trimesh modules were imported."""
    import sys

    banned = ("isaacsim", "omni", "pxr", "mujoco", "open3d", "trimesh")
    return not any(m == b or m.startswith(b + ".") for m in sys.modules for b in banned)


__all__ = [
    "CANONICAL_ERROR_CODES",
    "DEFAULT_STAGES",
    "RECOVERABLE_ERROR_CODES",
    "TERMINAL_ERROR_CODES",
    "ClosedLoopHandContext",
    "PrimitiveOutcome",
    "StageRunSummary",
    "StageRunner",
    "approach",
    "arc_pull",
    "check_no_banned_sim_imports",
    "close_contact",
    "descend",
    "evaluate_holding",
    "hook_insert",
    "lift",
    "place_release",
    "pre_shape",
    "verify_hold",
]
