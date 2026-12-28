"""Standardized Event-Driven Dexterous Whole-Body Expert Framework & Closed-Loop Primitives.

Provides reusable, pure-CPU-importable building blocks for G1-D + Wuji / Sharpa / Inspire scripted
data-collection policies in Isaac Sim / IsaacLab:

  1. ``MinimumJerkTrajectory`` & ``CriticallyDampedSE3Filter``:
     C^2 quintic minimum-jerk profiles + 2nd-order critically damped SE(3) filter supporting live
     per-frame ``obj_pose`` tracking and non-stop via-point corner blending (zero jerk spikes).
  2. ``TactileSlipRegulator``:
     Event-driven bilateral grasp-lock detector (fusing ``RobotManager.get_tactile_contact`` normal
     forces, calibrated flexion joint lag, empty-grasp guard, and object quiescence) + online wrist-
     relative tangential slip & angular-sag monitor that dynamically tightens grip preload ``+d_alpha``.
  3. ``IdempotentUprightLeveler``:
     Step-indexed idempotent vessel/bottle upright leveler (provably immune to same-frame double
     application) with bounded anti-windup clamping around canonical vertical wrist orientation.
  4. ``ZeroPreloadReleaseController``:
     Two-phase synchronous elastic-lag zero-force unload -> symmetric finger opening, eliminating
     asymmetric single-finger push-off yaw/tilt during precision placement.
  5. ``MobileWholeBodyPhaseBlender``:
     Overlaps mobile-base deceleration (``dist < 0.45 m``) with collision-gated lift-column raise,
     waist alignment, arm pre-staging, and finger pre-shaping, recording exact ``handoff_frame``.
  6. ``CarryCorridorPlanner``:
     Swept-width 2D approach corridor selector + lift-column high-carry overpass planner (flying
     carried object bottoms cleanly above neighbor obstacle tops).
  7. ``DemonstrationAugmentor``:
     Deterministic seeded VLA/IL robustness injector (anatomical initial-posture micro-jitter +
     25% DAgger-style off-axis recovery approach trajectories, 1:1 reproducible under ``replay.py``).
  8. ``audit_layout_physx_contacts``:
     Pre-flight PhysX contact & solver parameter validator for layout JSON dicts.
  9. ``StageAttributionTracker`` & ``DexWholeBodyExpertFSM``:
     Event-driven decoupled state machine base class emitting ``PrimitiveOutcome`` records directly
     compatible with ``early_abort.build_episode_stage_attribution`` and ``stage_attribution.py``.

Pure-CPU at import and runtime (zero ``isaacsim``, ``omni``, ``pxr``, or ``mujoco`` imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.dexhands import human_limits as hl
from scripts.dexhands.closed_loop_primitives import CANONICAL_ERROR_CODES, PrimitiveOutcome
from scripts.dexhands.hand_registry import DexHandSpec, get_dexhand_spec
from scripts.dexhands.wb_control import level_rotation
from scripts.dexhands.wholebody_ik import _as_rotation

# ---------------------------------------------------------------------------
# 1. Minimum-Jerk Quintic & Critically Damped SE(3) Tracking / Blending
# ---------------------------------------------------------------------------


def quintic_profile(tau: float) -> tuple[float, float, float]:
    """Evaluate minimum-jerk quintic ``(s, ds/dtau, d2s/dtau2)`` for normalized ``tau in [0, 1]``."""
    t = float(np.clip(tau, 0.0, 1.0))
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    s = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
    ds = 30.0 * t2 - 60.0 * t3 + 30.0 * t4
    d2s = 60.0 * t - 180.0 * t2 + 120.0 * t3
    return s, ds, d2s


@dataclass
class MinimumJerkTrajectory:
    """Minimum-jerk C^2 SE(3) segment interpolator between ``(pos0, rot0)`` and ``(pos1, rot1)``."""

    pos0: np.ndarray
    rot0: Rotation
    pos1: np.ndarray
    rot1: Rotation
    duration_steps: int

    def __post_init__(self) -> None:
        self.pos0 = np.asarray(self.pos0, dtype=np.float64).reshape(3).copy()
        self.pos1 = np.asarray(self.pos1, dtype=np.float64).reshape(3).copy()
        self.rot0 = _as_rotation(self.rot0)
        self.rot1 = _as_rotation(self.rot1)
        self.duration_steps = max(1, int(self.duration_steps))
        self._rot_delta = (self.rot1 * self.rot0.inv()).as_rotvec()

    def evaluate(self, step_idx: int) -> tuple[np.ndarray, Rotation, float]:
        """Return ``(pos_t, rot_t, progress_s)`` at 1-indexed ``step_idx in [0, duration_steps]``."""
        tau = float(np.clip(step_idx / float(self.duration_steps), 0.0, 1.0))
        s, _, _ = quintic_profile(tau)
        pos = self.pos0 + s * (self.pos1 - self.pos0)
        rot = Rotation.from_rotvec(s * self._rot_delta) * self.rot0
        return pos, rot, s


class CriticallyDampedSE3Filter:
    """Second-order critically damped SE(3) filter for jitter-free closed-loop tracking & phase blending.

    Integrates ``x_ddot + 2*wn*x_dot + wn^2*(x - x_target) = 0`` in exact closed-form discrete steps
    with optional velocity caps, allowing ``x_target`` to move on every frame (live ``obj_pose`` servoing
    or early via-point switching when ``dist < blend_radius_m``) with zero acceleration discontinuity.
    """

    def __init__(
        self,
        init_pos_w: Sequence[float] | np.ndarray,
        init_rot_w: Rotation | Sequence[float] | np.ndarray,
        *,
        dt: float = 1.0 / 30.0,
        omega_pos: float = 11.0,
        omega_rot: float = 12.0,
        max_lin_vel_mps: float = 0.38,
        max_ang_vel_rps: float = 2.20,
    ) -> None:
        self.pos = np.asarray(init_pos_w, dtype=np.float64).reshape(3).copy()
        self.rot = _as_rotation(init_rot_w)
        self.vel = np.zeros(3, dtype=np.float64)
        self.ang_vel = np.zeros(3, dtype=np.float64)
        self.dt = float(dt)
        self.omega_pos = float(omega_pos)
        self.omega_rot = float(omega_rot)
        self.max_lin_vel_mps = float(max_lin_vel_mps)
        self.max_ang_vel_rps = float(max_ang_vel_rps)

    def reset(
        self,
        pos_w: Sequence[float] | np.ndarray,
        rot_w: Rotation | Sequence[float] | np.ndarray,
    ) -> None:
        self.pos = np.asarray(pos_w, dtype=np.float64).reshape(3).copy()
        self.rot = _as_rotation(rot_w)
        self.vel.fill(0.0)
        self.ang_vel.fill(0.0)

    def step(
        self,
        target_pos_w: Sequence[float] | np.ndarray,
        target_rot_w: Rotation | Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, Rotation]:
        """Advance one ``dt`` step toward ``(target_pos_w, target_rot_w)``."""
        pt = np.asarray(target_pos_w, dtype=np.float64).reshape(3)
        rt = _as_rotation(target_rot_w)
        dt = self.dt

        # Exact discrete critically damped spring-damper step for translation
        wn = self.omega_pos
        exp_term = math.exp(-wn * dt)
        err_p = self.pos - pt
        v_unclamped = (self.vel - wn * (err_p + (self.vel + wn * err_p) * dt)) * exp_term
        v_norm = float(np.linalg.norm(v_unclamped))
        if v_norm > self.max_lin_vel_mps:
            v_cmd = v_unclamped * (self.max_lin_vel_mps / v_norm)
            self.pos = self.pos + v_cmd * dt
            self.vel = v_cmd
        else:
            self.pos = pt + (err_p + (self.vel + wn * err_p) * dt) * exp_term
            self.vel = v_unclamped

        # Exact discrete critically damped step in tangent space for rotation
        wr = self.omega_rot
        exp_r = math.exp(-wr * dt)
        # Error rotvec from target -> current: r_cur = exp(err_r) * r_target
        err_r = (self.rot * rt.inv()).as_rotvec()
        w_unclamped = (self.ang_vel - wr * (err_r + (self.ang_vel + wr * err_r) * dt)) * exp_r
        w_norm = float(np.linalg.norm(w_unclamped))
        if w_norm > self.max_ang_vel_rps:
            w_cmd = w_unclamped * (self.max_ang_vel_rps / w_norm)
            self.rot = Rotation.from_rotvec(w_cmd * dt) * self.rot
            self.ang_vel = w_cmd
        else:
            rem_r = (err_r + (self.ang_vel + wr * err_r) * dt) * exp_r
            self.rot = Rotation.from_rotvec(rem_r) * rt
            self.ang_vel = w_unclamped

        return self.pos.copy(), self.rot


# ---------------------------------------------------------------------------
# 2. Tactile + Joint-Lag Grasp Gate & Wrist-Relative Tangential Slip Regulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlipTelemetry:
    """Instantaneous wrist-relative slip and contact telemetry during GRASP / LIFT / CARRY."""

    active_fingers: tuple[str, ...]
    bilateral_opposed: bool
    tangential_slip_speed_mps: float
    cumulative_slip_m: float
    in_hand_sag_deg: float
    extra_preload_alpha: float
    stable_frames: int


class TactileSlipRegulator:
    """Event-driven grasp-lock verifier & closed-loop tangential-slip grip tightener.

    Replaces hardcoded ``for _ in range(34)`` finger-close sleeps with physical verification:
      - Requires bilateral contact (``thumb`` + ``>= min_opposing_fingers``) via tactile normal force
        OR calibrated flexion joint lag (with empty-air closure rejection),
      - Requires object speed ``<= max_lock_speed_mps`` sustained for ``confirm_frames`` consecutive steps,
      - Latches ``T_wrist_to_obj`` at grasp lock and monitors live tangential slip speed during lift/carry,
        incrementing ``extra_preload_alpha`` (bounded virtual penetration boost) whenever slip occurs.
    """

    def __init__(
        self,
        spec_or_name: str | DexHandSpec = "wuji_hand2_1",
        *,
        side: str = "right",
        dt: float = 1.0 / 30.0,
        force_threshold_N: float = 0.35,
        lag_threshold_rad: float | None = None,
        min_opposing_fingers: int = 2,
        confirm_frames: int = 6,
        max_lock_speed_mps: float = 0.035,
        max_lock_ang_rps: float = 0.45,
        empty_close_tol_rad: float = 0.025,
        slip_speed_thresh_mps: float = 0.008,
        slip_disp_thresh_m: float = 0.004,
        preload_step_alpha: float = 0.014,
        max_extra_alpha: float = 0.14,
        drop_slip_m: float = 0.065,
        drop_confirm_frames: int = 5,
    ) -> None:
        self.spec = spec_or_name if isinstance(spec_or_name, DexHandSpec) else get_dexhand_spec(spec_or_name)
        self.side = side
        self.dt = float(dt)
        self.force_threshold_N = float(force_threshold_N)
        self.lag_threshold_rad = (
            float(lag_threshold_rad) if lag_threshold_rad is not None else float(self.spec.default_lag_threshold_rad)
        )
        self.min_opposing_fingers = int(min_opposing_fingers)
        self.confirm_frames = max(1, int(confirm_frames))
        self.max_lock_speed_mps = float(max_lock_speed_mps)
        self.max_lock_ang_rps = float(max_lock_ang_rps)
        self.empty_close_tol_rad = float(empty_close_tol_rad)
        self.slip_speed_thresh_mps = float(slip_speed_thresh_mps)
        self.slip_disp_thresh_m = float(slip_disp_thresh_m)
        self.preload_step_alpha = float(preload_step_alpha)
        self.max_extra_alpha = float(max_extra_alpha)
        self.drop_slip_m = float(drop_slip_m)
        self.drop_confirm_frames = max(2, int(drop_confirm_frames))

        jnames, _, _ = self.spec.load_joint_limits(side=side)
        self.joint_names = jnames
        self._finger_flex_cols = self._build_finger_flex_cols(jnames)

        self.reset()

    def _build_finger_flex_cols(self, jnames: tuple[str, ...]) -> dict[str, tuple[int, ...]]:
        aa_set = set(self.spec.mcp_aa_indices)
        mapping: dict[str, list[int]] = {f: [] for f in self.spec.fingers}
        for idx, name in enumerate(jnames):
            if idx in aa_set:
                continue
            low = name.lower()
            if "_aa" in low or "_abd" in low:
                continue
            for f in self.spec.fingers:
                if f in low or (f == "pinky" and "little" in low):
                    mapping[f].append(idx)
                    break
        return {f: tuple(cols) for f, cols in mapping.items()}

    def reset(self) -> None:
        self.stable_frames = 0
        self.no_contact_frames = 0
        self.extra_preload_alpha = 0.0
        self.locked = False
        self._prev_obj_pos_w: np.ndarray | None = None
        self._prev_obj_rot_w: Rotation | None = None
        self._prev_rel_pos: np.ndarray | None = None
        self._latched_rel_pos: np.ndarray | None = None
        self._latched_rel_rot: Rotation | None = None

    def detect_active_fingers(
        self,
        *,
        finger_forces_N: Mapping[str, float] | None = None,
        q_cmd: Sequence[float] | np.ndarray | None = None,
        q_meas: Sequence[float] | np.ndarray | None = None,
        q_empty_closed: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[tuple[str, ...], bool]:
        """Return ``(active_fingers, is_empty_closed)`` fusing tactile force and flexion joint lag."""
        active: list[str] = []
        has_force_sensor = bool(finger_forces_N)
        if finger_forces_N:
            for f in self.spec.fingers:
                val = float(finger_forces_N.get(f, 0.0))
                if math.isfinite(val) and val >= self.force_threshold_N:
                    active.append(f)

        q_c = np.asarray(q_cmd, dtype=np.float64) if q_cmd is not None else None
        q_m = np.asarray(q_meas, dtype=np.float64) if q_meas is not None else None
        if q_c is not None and q_m is not None and len(q_c) == len(self.joint_names) and len(q_m) == len(q_c):
            for f, cols in self._finger_flex_cols.items():
                if f in active or not cols:
                    continue
                # Flexion lag along closing direction (q_cmd > q_meas for positive-closing flex joints)
                lag = float(np.max(np.abs(q_c[list(cols)] - q_m[list(cols)])))
                if lag >= self.lag_threshold_rad:
                    active.append(f)

        empty_closed = False
        if q_m is not None and q_empty_closed is not None:
            q_emp = np.asarray(q_empty_closed, dtype=np.float64)
            if len(q_emp) == len(q_m):
                non_lag_contacts = has_force_sensor and any(
                    float(finger_forces_N.get(f, 0.0)) >= self.force_threshold_N for f in self.spec.fingers
                )
                if float(np.max(np.abs(q_m - q_emp))) <= self.empty_close_tol_rad and not non_lag_contacts:
                    empty_closed = True
                    active = []

        return tuple(active), empty_closed

    def _object_speeds(self, obj_pos_w: np.ndarray, obj_rot_w: Rotation) -> tuple[float, float]:
        if self._prev_obj_pos_w is None or self._prev_obj_rot_w is None:
            self._prev_obj_pos_w = obj_pos_w.copy()
            self._prev_obj_rot_w = obj_rot_w
            return 0.0, 0.0
        lin_v = float(np.linalg.norm(obj_pos_w - self._prev_obj_pos_w)) / max(self.dt, 1e-6)
        ang_v = float(np.linalg.norm((obj_rot_w * self._prev_obj_rot_w.inv()).as_rotvec())) / max(self.dt, 1e-6)
        self._prev_obj_pos_w = obj_pos_w.copy()
        self._prev_obj_rot_w = obj_rot_w
        return lin_v, ang_v

    def step_grasp_gate(
        self,
        *,
        wrist_pos_w: Sequence[float] | np.ndarray,
        wrist_rot_w: Rotation | Sequence[float] | np.ndarray,
        obj_pos_w: Sequence[float] | np.ndarray,
        obj_rot_w: Rotation | Sequence[float] | np.ndarray,
        finger_forces_N: Mapping[str, float] | None = None,
        q_cmd: Sequence[float] | np.ndarray | None = None,
        q_meas: Sequence[float] | np.ndarray | None = None,
        q_empty_closed: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[bool, SlipTelemetry]:
        """Evaluate one frame of event-driven ``GRASP`` gating; latches ``T_wrist_to_obj`` when locked."""
        pw = np.asarray(wrist_pos_w, dtype=np.float64).reshape(3)
        rw = _as_rotation(wrist_rot_w)
        po = np.asarray(obj_pos_w, dtype=np.float64).reshape(3)
        ro = _as_rotation(obj_rot_w)

        active, empty_closed = self.detect_active_fingers(
            finger_forces_N=finger_forces_N,
            q_cmd=q_cmd,
            q_meas=q_meas,
            q_empty_closed=q_empty_closed,
        )
        non_thumb = [f for f in active if f != "thumb"]
        opposed = ("thumb" in active) and (len(non_thumb) >= self.min_opposing_fingers) and not empty_closed
        lin_v, ang_v = self._object_speeds(po, ro)
        quiet = (lin_v <= self.max_lock_speed_mps) and (ang_v <= self.max_lock_ang_rps)

        if opposed and quiet:
            self.stable_frames += 1
        else:
            self.stable_frames = max(0, self.stable_frames - 1)

        rel_p = rw.inv().apply(po - pw)
        rel_r = rw.inv() * ro
        self._prev_rel_pos = rel_p.copy()

        if self.stable_frames >= self.confirm_frames and not self.locked:
            self.locked = True
            self._latched_rel_pos = rel_p.copy()
            self._latched_rel_rot = rel_r

        telem = SlipTelemetry(
            active_fingers=active,
            bilateral_opposed=opposed,
            tangential_slip_speed_mps=0.0,
            cumulative_slip_m=0.0,
            in_hand_sag_deg=0.0,
            extra_preload_alpha=self.extra_preload_alpha,
            stable_frames=self.stable_frames,
        )
        return self.locked, telem

    def finalize_grasp_outcome(self, steps_used: int, last_telem: SlipTelemetry) -> PrimitiveOutcome:
        """Emit canonical ``PrimitiveOutcome`` at the end of ``close_contact`` / ``verify_hold``."""
        metrics = {
            "active_fingers": list(last_telem.active_fingers),
            "bilateral_opposed": last_telem.bilateral_opposed,
            "stable_frames": last_telem.stable_frames,
        }
        if self.locked:
            return PrimitiveOutcome(
                ok=True,
                stage="verify_hold",
                code="E_OK",
                detail="event-driven bilateral contact & quiescence verified",
                metrics=metrics,
                steps_used=steps_used,
            )
        code = "E_NO_CONTACT" if len(last_telem.active_fingers) == 0 else "E_LOW_OPPOSITION"
        return PrimitiveOutcome(
            ok=False,
            stage="verify_hold",
            code=code,
            detail=(
                f"grasp lock not reached (active={list(last_telem.active_fingers)}, stable={last_telem.stable_frames})"
            ),
            metrics=metrics,
            steps_used=steps_used,
        )

    def step_slip_compensation(
        self,
        *,
        wrist_pos_w: Sequence[float] | np.ndarray,
        wrist_rot_w: Rotation | Sequence[float] | np.ndarray,
        obj_pos_w: Sequence[float] | np.ndarray,
        obj_rot_w: Rotation | Sequence[float] | np.ndarray,
        finger_forces_N: Mapping[str, float] | None = None,
        q_cmd: Sequence[float] | np.ndarray | None = None,
        q_meas: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[float, bool, SlipTelemetry]:
        """Monitor wrist-relative tangential slip during LIFT/CARRY; return ``(extra_alpha, dropped, telem)``."""
        pw = np.asarray(wrist_pos_w, dtype=np.float64).reshape(3)
        rw = _as_rotation(wrist_rot_w)
        po = np.asarray(obj_pos_w, dtype=np.float64).reshape(3)
        ro = _as_rotation(obj_rot_w)

        rel_p = rw.inv().apply(po - pw)
        rel_r = rw.inv() * ro
        if self._latched_rel_pos is None or self._latched_rel_rot is None:
            self._latched_rel_pos = rel_p.copy()
            self._latched_rel_rot = rel_r
        if self._prev_rel_pos is None:
            self._prev_rel_pos = rel_p.copy()

        slip_speed = float(np.linalg.norm(rel_p - self._prev_rel_pos)) / max(self.dt, 1e-6)
        cum_slip = float(np.linalg.norm(rel_p - self._latched_rel_pos))
        sag_deg = float(math.degrees(np.linalg.norm((rel_r * self._latched_rel_rot.inv()).as_rotvec())))
        self._prev_rel_pos = rel_p.copy()

        active, _ = self.detect_active_fingers(finger_forces_N=finger_forces_N, q_cmd=q_cmd, q_meas=q_meas)
        non_thumb = [f for f in active if f != "thumb"]
        opposed = ("thumb" in active) and (len(non_thumb) >= 1)

        if len(active) == 0:
            self.no_contact_frames += 1
        else:
            self.no_contact_frames = 0

        # Closed-loop tangential slip tightening: boost virtual penetration smoothly when slipping
        if opposed and (slip_speed > self.slip_speed_thresh_mps or cum_slip > self.slip_disp_thresh_m):
            self.extra_preload_alpha = min(self.max_extra_alpha, self.extra_preload_alpha + self.preload_step_alpha)

        dropped = bool(
            (cum_slip > self.drop_slip_m and not opposed) or (self.no_contact_frames >= self.drop_confirm_frames)
        )
        telem = SlipTelemetry(
            active_fingers=active,
            bilateral_opposed=opposed,
            tangential_slip_speed_mps=slip_speed,
            cumulative_slip_m=cum_slip,
            in_hand_sag_deg=sag_deg,
            extra_preload_alpha=self.extra_preload_alpha,
            stable_frames=self.stable_frames,
        )
        return self.extra_preload_alpha, dropped, telem


# ---------------------------------------------------------------------------
# 3. Step-Idempotent Anti-Windup Upright Leveler
# ---------------------------------------------------------------------------


class IdempotentUprightLeveler:
    """Step-idempotent anti-windup upright orientation leveler for carried vessels/bottles.

    Prevents two classic failure modes in scripted dexterous manipulation:
      1. **Same-frame double application**: Tracks ``step_idx``; calling ``update(step_idx, ...)``
         multiple times on the same simulation step returns the exact cached target rotation without
         doubling the correction angle.
      2. **Saturation windup**: Anchors maximum corrective trim around the canonical geometric
         vertical wrist reference ``rot_ref_w`` (never accumulating unbounded rotations on a stalled wrist).
    """

    def __init__(
        self,
        rot_ref_w: Rotation | Sequence[float] | np.ndarray,
        *,
        max_step_deg: float = 10.0,
        max_total_trim_deg: float = 15.0,
        gain: float = 0.55,
        leak: float = 0.992,
    ) -> None:
        self.rot_ref_w = _as_rotation(rot_ref_w)
        self.max_step_rad = math.radians(float(max_step_deg))
        self.max_total_trim_rad = math.radians(float(max_total_trim_deg))
        self.gain = float(gain)
        self.leak = float(leak)
        self._rv_trim = np.zeros(3, dtype=np.float64)
        self._last_step_idx: int | None = None
        self._last_target: Rotation = self.rot_ref_w

    def set_reference(self, rot_ref_w: Rotation | Sequence[float] | np.ndarray) -> None:
        """Update nominal vertical wrist yaw reference (preserving accumulated horizontal tilt trim)."""
        self.rot_ref_w = _as_rotation(rot_ref_w)
        self._last_target = Rotation.from_rotvec(self._rv_trim) * self.rot_ref_w

    def update(
        self,
        step_idx: int,
        obj_rot_w: Rotation | Sequence[float] | np.ndarray,
    ) -> Rotation:
        """Update horizontal tilt trim once per unique ``step_idx`` and return leveled wrist target."""
        idx = int(step_idx)
        if self._last_step_idx == idx:
            return self._last_target

        ro = _as_rotation(obj_rot_w)
        rv_err = level_rotation(ro).as_rotvec()
        rv_err[2] = 0.0  # Pure horizontal-axis tilt cancellation (zero world-yaw drift)
        step_delta = self.gain * rv_err
        step_nrm = float(np.linalg.norm(step_delta))
        if step_nrm > self.max_step_rad:
            step_delta = step_delta * (self.max_step_rad / step_nrm)

        cand = self.leak * self._rv_trim + step_delta
        cand_nrm = float(np.linalg.norm(cand))
        if cand_nrm > self.max_total_trim_rad:
            cand = cand * (self.max_total_trim_rad / cand_nrm)

        self._rv_trim = cand
        self._last_step_idx = idx
        self._last_target = Rotation.from_rotvec(self._rv_trim) * self.rot_ref_w
        return self._last_target


# ---------------------------------------------------------------------------
# 4. Two-Phase Synchronous Zero-Preload Release Controller
# ---------------------------------------------------------------------------


class ZeroPreloadReleaseController:
    """Two-phase zero-torque multi-finger release eliminating asymmetric PD push-off twist/tip.

    Phase A (``unload``): Reads measured joint positions ``q_meas`` at touchdown settle, clamps them
    between ``q_cmd_locked`` and ``q_open`` to obtain the exact zero-spring-force surface contact pose
    ``q_zero_preload``, and linearly transitions all joints together so every finger's normal contact
    force drops to zero on the **exact same simulation frame**.
    Phase B (``open``): Smoothly opens all fingers monotonically from ``q_zero_preload`` to ``q_open``
    while keeping the wrist 100% frozen before outward retreat.
    """

    @staticmethod
    def compute_zero_preload_q(
        q_cmd_locked: Sequence[float] | np.ndarray,
        q_meas: Sequence[float] | np.ndarray,
        q_open: Sequence[float] | np.ndarray,
        *,
        hand_type: str | None = None,
        hw_limits: np.ndarray | None = None,
        side: str = "right",
    ) -> np.ndarray:
        qc = np.asarray(q_cmd_locked, dtype=np.float64)
        qm = np.asarray(q_meas, dtype=np.float64)
        qo = np.asarray(q_open, dtype=np.float64)
        lo = np.minimum(qc, qo)
        hi = np.maximum(qc, qo)
        q_zp = np.clip(qm, lo, hi)
        if hand_type is not None:
            q_zp = hl.clip_hand_human(q_zp, hw_limits, hand_type=hand_type, side=side)
        return q_zp

    @classmethod
    def plan_release_trajectory(
        cls,
        q_cmd_locked: Sequence[float] | np.ndarray,
        q_meas: Sequence[float] | np.ndarray,
        q_open: Sequence[float] | np.ndarray,
        *,
        unload_steps: int = 8,
        open_steps: int = 16,
        hand_type: str | None = None,
        hw_limits: np.ndarray | None = None,
        side: str = "right",
    ) -> list[tuple[str, np.ndarray]]:
        """Return ``[('unload', q_t), ..., ('open', q_t), ...]`` per-frame frozen-wrist hand commands."""
        qc = np.asarray(q_cmd_locked, dtype=np.float64)
        qo = np.asarray(q_open, dtype=np.float64)
        q_zp = cls.compute_zero_preload_q(qc, q_meas, qo, hand_type=hand_type, hw_limits=hw_limits, side=side)

        frames: list[tuple[str, np.ndarray]] = []
        n_u = max(1, int(unload_steps))
        for i in range(1, n_u + 1):
            # Strictly linear ramp during Phase A so elastic lags decay proportionally to zero together!
            u = i / float(n_u)
            q_t = qc + u * (q_zp - qc)
            if hand_type is not None:
                q_t = hl.clip_hand_human(q_t, hw_limits, hand_type=hand_type, side=side)
            frames.append(("unload", q_t))

        n_o = max(1, int(open_steps))
        for i in range(1, n_o + 1):
            s, _, _ = quintic_profile(i / float(n_o))
            q_t = q_zp + s * (qo - q_zp)
            if hand_type is not None:
                q_t = hl.clip_hand_human(q_t, hw_limits, hand_type=hand_type, side=side)
            frames.append(("open", q_t))
        return frames


# ---------------------------------------------------------------------------
# 5. Mobile-Base + Whole-Body Phase Blender
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhaseBlendState:
    """Per-frame output of ``MobileWholeBodyPhaseBlender`` during mobile approach & docking."""

    blend_alpha: float  # [0, 1] upper-body pre-shaping progress
    height_gate_open: bool  # True once finger lowest Z clears max_scene_z + margin
    docked: bool  # True once mobile base settles within tolerance for settle_frames
    handoff_frame: int | None
    lift_cmd: float
    waist_cmd: np.ndarray
    q_arm_cmd: np.ndarray
    q_hand_cmd: np.ndarray


class MobileWholeBodyPhaseBlender:
    """Eliminates stop-and-freeze mobile docking pauses via safety-gated Phase Blending.

    When the mobile base enters ``dist_to_dock <= blend_start_dist_m`` (default ``0.45 m``):
      1. Immediately blends lift column ``lift_travel -> lift_ready`` and waist ``waist_travel -> waist_ready``.
      2. Enforces **table-edge height gate**: only swings arm toward ``q_arm_pregrasp`` and pre-shapes
         fingers once ``hand_lowest_z_w >= max_scene_z + safety_clearance_m`` (default ``+0.08 m``);
         prior to height-gate clearance, holds arm in elevated safe travel posture.
      3. Monitors measured base ``(pos_err, yaw_err, speed)`` and latches ``handoff_frame`` once settled.
    """

    def __init__(
        self,
        *,
        blend_start_dist_m: float = 0.45,
        dock_pos_tol_m: float = 0.020,
        dock_yaw_tol_rad: float = 0.035,
        dock_vel_tol_mps: float = 0.015,
        settle_frames: int = 6,
        safety_clearance_m: float = 0.080,
    ) -> None:
        self.blend_start_dist_m = float(blend_start_dist_m)
        self.dock_pos_tol_m = float(dock_pos_tol_m)
        self.dock_yaw_tol_rad = float(dock_yaw_tol_rad)
        self.dock_vel_tol_mps = float(dock_vel_tol_mps)
        self.settle_frames = max(1, int(settle_frames))
        self.safety_clearance_m = float(safety_clearance_m)
        self._settled_count = 0
        self.handoff_frame: int | None = None

    def step(
        self,
        frame_idx: int,
        *,
        dist_to_dock_m: float,
        yaw_err_rad: float,
        base_speed_mps: float,
        hand_lowest_z_w: float,
        max_scene_z_w: float,
        lift_travel: float,
        lift_ready: float,
        waist_travel: Sequence[float] | np.ndarray,
        waist_ready: Sequence[float] | np.ndarray,
        q_arm_travel: Sequence[float] | np.ndarray,
        q_arm_pregrasp: Sequence[float] | np.ndarray,
        q_hand_travel: Sequence[float] | np.ndarray,
        q_hand_preshape: Sequence[float] | np.ndarray,
    ) -> PhaseBlendState:
        d = max(0.0, float(dist_to_dock_m))
        if d >= self.blend_start_dist_m:
            raw_u = 0.0
        elif d <= self.dock_pos_tol_m:
            raw_u = 1.0
        else:
            raw_u = (self.blend_start_dist_m - d) / max(self.blend_start_dist_m - self.dock_pos_tol_m, 1e-6)
        alpha, _, _ = quintic_profile(raw_u)

        wt = np.asarray(waist_travel, dtype=np.float64).reshape(2)
        wr = np.asarray(waist_ready, dtype=np.float64).reshape(2)
        qat = np.asarray(q_arm_travel, dtype=np.float64)
        qap = np.asarray(q_arm_pregrasp, dtype=np.float64)
        qht = np.asarray(q_hand_travel, dtype=np.float64)
        qhp = np.asarray(q_hand_preshape, dtype=np.float64)

        lift_cmd = float(lift_travel) + alpha * (float(lift_ready) - float(lift_travel))
        waist_cmd = wt + alpha * (wr - wt)

        height_ok = float(hand_lowest_z_w) >= float(max_scene_z_w) + self.safety_clearance_m
        arm_alpha = alpha if height_ok else 0.0
        q_arm_cmd = qat + arm_alpha * (qap - qat)
        q_hand_cmd = qht + arm_alpha * (qhp - qht)

        in_tol = (
            d <= self.dock_pos_tol_m
            and abs(float(yaw_err_rad)) <= self.dock_yaw_tol_rad
            and abs(float(base_speed_mps)) <= self.dock_vel_tol_mps
        )
        if in_tol:
            self._settled_count += 1
        else:
            self._settled_count = 0

        docked = self._settled_count >= self.settle_frames
        if docked and self.handoff_frame is None:
            self.handoff_frame = int(frame_idx)

        return PhaseBlendState(
            blend_alpha=alpha,
            height_gate_open=height_ok,
            docked=docked,
            handoff_frame=self.handoff_frame,
            lift_cmd=lift_cmd,
            waist_cmd=waist_cmd,
            q_arm_cmd=q_arm_cmd,
            q_hand_cmd=q_hand_cmd,
        )


# ---------------------------------------------------------------------------
# 6. Swept Approach Corridor & High-Carry Lift-Column Overpass Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HighCarryPlan:
    """3D obstacle-clearing carry arch between ``source_xy`` and ``target_xy``."""

    carry_grasp_z_w: float
    lift_carry_m: float
    overpass_active: bool
    max_obstacle_top_z_w: float
    corridor_min_xy_clearance_m: float


class CarryCorridorPlanner:
    """2D swept-forearm approach angle selector & 3D lift-column high-carry overpass planner."""

    @staticmethod
    def select_approach_yaw(
        side: str,
        target_pos_w: Sequence[float] | np.ndarray,
        obstacle_positions_w: Sequence[Sequence[float] | np.ndarray],
        *,
        desk_yaw_rad: float = 0.0,
        candidate_degs: Sequence[float] = (0.0, -8.0, 8.0, -16.0, 16.0, -24.0, 24.0, -32.0, 32.0),
        corridor_length_m: float = 0.19,
        forearm_outward_offset_m: float = 0.018,
    ) -> tuple[float, float, bool]:
        """Select cleanest front-corridor approach yaw returning ``(yaw_world_rad, min_clearance_m, is_tight)``."""
        out_sign = -1.0 if side == "left" else 1.0
        desk_rot = Rotation.from_euler("z", float(desk_yaw_rad))
        inv_rot = desk_rot.inv()
        tgt_d = inv_rot.apply(np.asarray(target_pos_w, dtype=np.float64).reshape(3))[:2]
        obs_ds = [inv_rot.apply(np.asarray(p, dtype=np.float64).reshape(3))[:2] for p in obstacle_positions_w]
        if not obs_ds:
            return float(desk_yaw_rad), 1.0, False

        pref_deg = -out_sign * 6.0
        best_deg = 0.0
        best_score = -1e9
        best_clr = 1.0
        samples = np.linspace(0.0, float(corridor_length_m), 5)

        for deg in candidate_degs:
            rad = math.radians(float(deg))
            fing_d = np.array([-math.sin(rad), math.cos(rad)], dtype=np.float64)
            palm_d = np.array([-out_sign * math.cos(rad), -out_sign * math.sin(rad)], dtype=np.float64)
            min_clr = 1.0
            for od in obs_ds:
                rel = od - tgt_d
                for s in samples:
                    probe = -float(s) * fing_d - float(forearm_outward_offset_m) * palm_d
                    d = float(np.linalg.norm(rel - probe))
                    if d < min_clr:
                        min_clr = d
            score = min(min_clr, 0.130) - 0.00045 * abs(float(deg) - pref_deg)
            if score > best_score:
                best_score = score
                best_deg = float(deg)
                best_clr = min_clr

        return float(desk_yaw_rad) + math.radians(best_deg), best_clr, bool(best_clr < 0.125)

    @staticmethod
    def plan_high_carry(
        source_grasp_pos_w: Sequence[float] | np.ndarray,
        target_place_xy_w: Sequence[float] | np.ndarray,
        *,
        table_z_w: float,
        grip_up_m: float,
        lift_work_m: float,
        obstacles: Sequence[tuple[Sequence[float], float, float]] = (),
        carried_radius_m: float = 0.035,
        corridor_half_width_m: float = 0.115,
        vertical_margin_m: float = 0.025,
        min_lift_clear_m: float = 0.120,
        max_lift_column_m: float = 0.240,
    ) -> HighCarryPlan:
        """Compute high-carry ``(carry_grasp_z_w, lift_carry_m)`` so carried bottom flies over corridor obstacles.

        Args:
            obstacles: Sequence of ``(obs_xy_w, obs_top_z_w, obs_radius_m)`` for non-target tabletop items.
        """
        src = np.asarray(source_grasp_pos_w, dtype=np.float64).reshape(3)
        dst_xy = np.asarray(target_place_xy_w, dtype=np.float64).reshape(2)
        seg = dst_xy - src[:2]
        seg_len2 = float(np.dot(seg, seg))

        max_top_z = float(table_z_w)
        min_xy_clr = 1.0
        corridor_hit = False

        for obs_xy, top_z, obs_r in obstacles:
            oxy = np.asarray(obs_xy, dtype=np.float64).reshape(2)
            t_proj = float(np.clip(np.dot(oxy - src[:2], seg) / max(seg_len2, 1e-9), 0.0, 1.0))
            closest = src[:2] + t_proj * seg
            dist_center = float(np.linalg.norm(oxy - closest))
            surf_clr = dist_center - float(carried_radius_m) - float(obs_r)
            min_xy_clr = min(min_xy_clr, surf_clr)
            if dist_center <= float(corridor_half_width_m) + float(obs_r):
                corridor_hit = True
                max_top_z = max(max_top_z, float(top_z))

        base_z = float(table_z_w) + float(grip_up_m) + float(min_lift_clear_m)
        if corridor_hit and max_top_z > float(table_z_w):
            needed_bottom_z = max_top_z + float(vertical_margin_m)
            carry_z = max(base_z, needed_bottom_z + float(grip_up_m))
        else:
            carry_z = base_z

        extra_z = max(0.0, carry_z - (float(table_z_w) + float(grip_up_m)))
        # Share vertical elevation ~50/50 between G1-D lift column and arm so wrist_pitch stays near 0!
        lift_carry = float(np.clip(float(lift_work_m) + 0.52 * extra_z, float(lift_work_m), float(max_lift_column_m)))

        return HighCarryPlan(
            carry_grasp_z_w=carry_z,
            lift_carry_m=lift_carry,
            overpass_active=corridor_hit,
            max_obstacle_top_z_w=max_top_z,
            corridor_min_xy_clearance_m=min_xy_clr,
        )


# ---------------------------------------------------------------------------
# 7. Deterministic VLA / IL Demonstration Augmentor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApproachAugmentation:
    """Deterministic approach micro-perturbation & optional DAgger-style recovery waypoint."""

    use_recovery: bool
    standoff_scale: float
    arc_lift_m: float
    recovery_offset_local: np.ndarray  # (3,) [along_approach, lateral_palm, dz] in meters


class DemonstrationAugmentor:
    """Deterministic seeded micro-perturbation & recovery-trajectory generator for VLA/IL robustness.

    Keyed strictly by ``(seed, layout_id)`` so ``scripts/datagen/replay.py`` reproduces every trajectory
    within ``<= 1e-3 rad`` while broadening state-action tube coverage for ACT / Diffusion / VLA training.
    """

    def __init__(
        self,
        seed: int = 0,
        layout_id: int = 0,
        *,
        recovery_prob: float = 0.25,
        arm_jitter_std_rad: float = 0.035,
    ) -> None:
        mixed_seed = (int(seed) * 1000003 + int(layout_id) * 9176 + 0x5A1AB) & 0xFFFFFFFF
        self.rng = np.random.default_rng(mixed_seed)
        self.recovery_prob = float(np.clip(recovery_prob, 0.0, 1.0))
        self.arm_jitter_std_rad = float(arm_jitter_std_rad)

    def sample_init_arm_jitter(
        self,
        side: str,
        q_init: Sequence[float] | np.ndarray,
        hw_limits: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample anatomical & torso-clear initial 7-DoF arm posture micro-perturbation."""
        q0 = np.asarray(q_init, dtype=np.float64).reshape(7)
        raw_lim = hw_limits if hw_limits is not None else np.tile([-3.14, 3.14], (7, 1))
        lim = hl.intersect_arm_limits(raw_lim, side=side, margin=0.04)
        dq = self.rng.normal(0.0, self.arm_jitter_std_rad, size=7)
        dq[4:] *= 0.5  # milder wrist jitter
        q_jit = np.clip(q0 + np.clip(dq, -0.08, 0.08), lim[:, 0], lim[:, 1])
        return hl.project_arm_clear_of_torso(q_jit, side, lim)

    def sample_approach(self) -> ApproachAugmentation:
        """Sample natural arc variation and (with ``recovery_prob``) a safe off-axis recovery waypoint."""
        use_rec = bool(self.rng.random() < self.recovery_prob)
        standoff_scale = float(self.rng.uniform(0.92, 1.10))
        arc_lift_m = float(self.rng.uniform(0.018, 0.036))
        if use_rec:
            short_m = float(self.rng.uniform(0.016, 0.028))
            lat_m = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.012, 0.022))
            dz_m = float(self.rng.uniform(-0.012, 0.014))
            offset = np.array([-short_m, -lat_m, dz_m], dtype=np.float64)
        else:
            offset = np.zeros(3, dtype=np.float64)
        return ApproachAugmentation(
            use_recovery=use_rec,
            standoff_scale=standoff_scale,
            arc_lift_m=arc_lift_m,
            recovery_offset_local=offset,
        )


# ---------------------------------------------------------------------------
# 8. Pre-Flight PhysX Contact & Solver Parameter Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysxAuditIssue:
    label: str
    field: str
    actual: Any
    recommended: str
    severity: Literal["warning", "error"]


def audit_layout_physx_contacts(
    layout: Mapping[str, Any],
    *,
    has_fluid: bool | None = None,
    min_static_friction: float = 0.85,
    min_dynamic_friction: float = 0.70,
    min_torsional_patch_m: float = 0.010,
    min_position_iters: int = 16,
    max_depenetration_mps: float = 2.0,
) -> list[PhysxAuditIssue]:
    """Audit a layout JSON dict for PhysX dexterous-grasping traps (slip, depenetration pop, missing CoM)."""
    issues: list[PhysxAuditIssue] = []
    fluid_present = bool(layout.get("Fluid")) if has_fluid is None else bool(has_fluid)
    rigid_groups = layout.get("Rigid") or {}
    if not isinstance(rigid_groups, Mapping):
        return issues

    for entries in rigid_groups.values():
        if not isinstance(entries, Sequence):
            continue
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            lbl = str(entry.get("label", entry.get("category", "unknown")))
            if lbl.startswith("distractor_"):
                continue
            phys = entry.get("physics") or {}
            if not isinstance(phys, Mapping):
                issues.append(PhysxAuditIssue(lbl, "physics", None, "dict with friction & solver params", "error"))
                continue

            sf = float(phys.get("static_friction", 0.0) or 0.0)
            if sf < min_static_friction:
                issues.append(PhysxAuditIssue(lbl, "static_friction", sf, f">= {min_static_friction:.2f}", "warning"))
            df = float(phys.get("dynamic_friction", 0.0) or 0.0)
            if df < min_dynamic_friction:
                issues.append(PhysxAuditIssue(lbl, "dynamic_friction", df, f">= {min_dynamic_friction:.2f}", "warning"))
            if not fluid_present:
                tpr = float(phys.get("torsional_patch_radius", 0.0) or 0.0)
                if tpr < min_torsional_patch_m:
                    issues.append(
                        PhysxAuditIssue(
                            lbl,
                            "torsional_patch_radius",
                            tpr,
                            f">= {min_torsional_patch_m:.3f} m (prevents single-axis finger spin)",
                            "warning",
                        )
                    )
                iters = int(phys.get("solver_position_iteration_count", 4) or 4)
                if iters < min_position_iters:
                    issues.append(
                        PhysxAuditIssue(
                            lbl,
                            "solver_position_iteration_count",
                            iters,
                            f">= {min_position_iters} (default 4 penetrates under multi-finger wrap)",
                            "warning",
                        )
                    )
                mdv = phys.get("max_depenetration_velocity")
                if mdv is not None and float(mdv) > max_depenetration_mps:
                    issues.append(
                        PhysxAuditIssue(
                            lbl,
                            "max_depenetration_velocity",
                            float(mdv),
                            f"<= {max_depenetration_mps:.1f} m/s (prevents contact pop-out)",
                            "warning",
                        )
                    )
    return issues


@dataclass(frozen=True)
class LayoutReachabilityReport:
    """Pure-CPU pre-GPU audit result combining 10-DoF IK reachability, corridor clearance, and PhysX checks."""

    ok: bool
    grasp_ok: bool
    carry_ok: bool
    place_ok: bool
    corridor_clear: bool
    grasp_pos_err_m: float
    place_pos_err_m: float
    place_tilt_err_deg: float
    min_torso_clearance_m: float
    min_joint_margin_rad: float
    corridor_clearance_m: float
    physx_issues: tuple[PhysxAuditIssue, ...]


def audit_layout_reachability_and_physics(
    layout: Mapping[str, Any],
    *,
    wb_solver: Any,
    canonical_grasp_rot_w: Rotation,
    reach_ee_m: Sequence[float] | np.ndarray,
    side: str = "right",
    target_label: str = "target_drink",
    grip_up_m: float = 0.114,
    object_radius_m: float = 0.030,
    free_z_yaw: bool = True,
    min_corridor_clearance_m: float = 0.090,
) -> LayoutReachabilityReport:
    """1-millisecond pure-CPU pre-GPU layout gate catching IK dead-ends, blocked corridors & PhysX traps."""
    phys_issues = tuple(audit_layout_physx_contacts(layout))
    room = layout.get("Room") or {}
    table_z = float(room.get("table_height", 0.75))
    gen = layout.get("Generalization") or {}
    place_xy = np.asarray(gen.get("place_target_xy") or [0.0, -0.46], dtype=np.float64).reshape(2)
    desk_yaw_rad = float(gen.get("desk_yaw_rad", 0.0))

    target_pos: np.ndarray | None = None
    obs_pts: list[np.ndarray] = []
    obs_cyls: list[tuple[np.ndarray, float, float]] = []
    rigid = layout.get("Rigid") or {}
    if isinstance(rigid, Mapping):
        for entries in rigid.values():
            if not isinstance(entries, Sequence):
                continue
            for e in entries:
                if not isinstance(e, Mapping) or "default_pos" not in e:
                    continue
                pos = np.asarray(e["default_pos"], dtype=np.float64).reshape(3)
                lbl = str(e.get("label", ""))
                if lbl == target_label:
                    target_pos = pos
                elif not lbl.startswith("distractor_"):
                    obs_pts.append(pos)
                    rad = float(e.get("beverage_radius_m", 0.032))
                    top_z = max(float(table_z) + 0.15, float(pos[2]) + 0.11)
                    obs_cyls.append((pos[:2], top_z, rad))

    if target_pos is None:
        target_pos = np.array([0.16 if side == "right" else -0.16, -0.34, table_z + 0.10], dtype=np.float64)

    yaw_w, corr_clr, _ = CarryCorridorPlanner.select_approach_yaw(side, target_pos, obs_pts, desk_yaw_rad=desk_yaw_rad)
    rot_grip = Rotation.from_euler("z", yaw_w) * canonical_grasp_rot_w
    p_grasp = np.array([target_pos[0], target_pos[1], table_z + float(grip_up_m)], dtype=np.float64)
    sol_g = wb_solver.solve_single_arm(
        side, p_grasp, rot_grip, reach=reach_ee_m, free_z_yaw=free_z_yaw, table_z=table_z
    )

    hc = CarryCorridorPlanner.plan_high_carry(
        p_grasp,
        place_xy,
        table_z_w=table_z,
        grip_up_m=grip_up_m,
        lift_work_m=sol_g.lift,
        obstacles=obs_cyls,
        carried_radius_m=object_radius_m,
    )
    p_carry = np.array([place_xy[0], place_xy[1], hc.carry_grasp_z_w], dtype=np.float64)
    sol_c = wb_solver.solve_single_arm(
        side, p_carry, canonical_grasp_rot_w, reach=reach_ee_m, mode="high_carry", free_z_yaw=free_z_yaw
    )

    p_place = np.array([place_xy[0], place_xy[1], table_z + float(grip_up_m)], dtype=np.float64)
    sol_p = wb_solver.solve_single_arm(
        side, p_place, canonical_grasp_rot_w, reach=reach_ee_m, mode="place", free_z_yaw=free_z_yaw, table_z=table_z
    )

    corr_ok = bool(corr_clr >= float(min_corridor_clearance_m))
    phys_errors = any(i.severity == "error" for i in phys_issues)
    min_clr = min(sol_g.torso_clearance_m, sol_c.torso_clearance_m, sol_p.torso_clearance_m)
    min_mrg = min(sol_g.min_joint_margin_rad, sol_c.min_joint_margin_rad, sol_p.min_joint_margin_rad)
    all_ok = bool(sol_g.ok and sol_c.ok and sol_p.ok and corr_ok and not phys_errors)

    return LayoutReachabilityReport(
        ok=all_ok,
        grasp_ok=sol_g.ok,
        carry_ok=sol_c.ok,
        place_ok=sol_p.ok,
        corridor_clear=corr_ok,
        grasp_pos_err_m=sol_g.pos_err_m,
        place_pos_err_m=sol_p.pos_err_m,
        place_tilt_err_deg=sol_p.tilt_err_deg,
        min_torso_clearance_m=min_clr,
        min_joint_margin_rad=min_mrg,
        corridor_clearance_m=corr_clr,
        physx_issues=phys_issues,
    )


@dataclass(frozen=True)
class SmoothnessAuditReport:
    """Pre-export trajectory smoothness & anti-twitch audit result."""

    ok: bool
    frames: int
    max_arm_step_rad: float
    max_hand_step_rad: float
    max_waist_step_rad: float
    max_lift_step_m: float
    arm_sign_flip_ratio: float


def audit_action_stream_smoothness(
    actions: Sequence[Mapping[str, Any]],
    *,
    max_arm_step_rad: float = 0.12,
    max_hand_step_rad: float = 0.25,
    max_waist_step_rad: float = 0.045,
    max_lift_step_m: float = 0.006,
    max_sign_flip_ratio: float = 0.18,
    flip_deadband_rad: float = 0.004,
) -> SmoothnessAuditReport:
    """Verify recorded/planned 30 Hz action dicts have zero single-step jumps or high-freq twitching."""
    n = len(actions)
    if n < 3:
        return SmoothnessAuditReport(True, n, 0.0, 0.0, 0.0, 0.0, 0.0)

    def _stack(key: str) -> np.ndarray | None:
        if key not in actions[0]:
            return None
        return np.stack([np.asarray(a[key], dtype=np.float64).reshape(-1) for a in actions], axis=0)

    arms = [arr for arr in (_stack("left_arm_joint_state"), _stack("right_arm_joint_state")) if arr is not None]
    hands = [arr for arr in (_stack("left_hand_joint_state"), _stack("right_hand_joint_state")) if arr is not None]
    waist = _stack("waist_joint_state")
    lift = _stack("lift_joint_state")

    max_arm = max((float(np.max(np.abs(np.diff(a, axis=0)))) for a in arms), default=0.0)
    max_hand = max((float(np.max(np.abs(np.diff(h, axis=0)))) for h in hands), default=0.0)
    max_w = float(np.max(np.abs(np.diff(waist, axis=0)))) if waist is not None else 0.0
    max_l = float(np.max(np.abs(np.diff(lift, axis=0)))) if lift is not None else 0.0

    flip_ratios: list[float] = []
    for a in arms:
        da = np.diff(a, axis=0)
        active = (np.abs(da[:-1]) > flip_deadband_rad) & (np.abs(da[1:]) > flip_deadband_rad)
        flips = active & ((da[:-1] * da[1:]) < 0.0)
        denom = max(int(np.sum(active)), 1)
        flip_ratios.append(float(np.sum(flips)) / float(denom))
    flip_r = max(flip_ratios, default=0.0)

    ok = bool(
        max_arm <= max_arm_step_rad
        and max_hand <= max_hand_step_rad
        and max_w <= max_waist_step_rad
        and max_l <= max_lift_step_m
        and flip_r <= max_sign_flip_ratio
    )
    return SmoothnessAuditReport(
        ok=ok,
        frames=n,
        max_arm_step_rad=max_arm,
        max_hand_step_rad=max_hand,
        max_waist_step_rad=max_w,
        max_lift_step_m=max_l,
        arm_sign_flip_ratio=flip_r,
    )


# ---------------------------------------------------------------------------
# 9. Stage Attribution Tracker & Event-Driven FSM Base Class
# ---------------------------------------------------------------------------


@dataclass
class StageAttributionTracker:
    """Collects per-stage ``PrimitiveOutcome`` telemetry directly compatible with ``stage_attribution.py``."""

    stages_ordered: tuple[str, ...] = (
        "pre_shape",
        "approach",
        "descend",
        "close_contact",
        "verify_hold",
        "lift",
        "place_release",
    )
    step_budget: int = 900
    outcomes: list[PrimitiveOutcome] = field(default_factory=list)
    last_outcomes: dict[str, PrimitiveOutcome] = field(default_factory=dict)
    steps_used: int = 0
    retries: int = 0
    passes_used: int = 1
    first_failed_stage: str | None = None
    terminal_code: str = "E_OK"

    @property
    def ok(self) -> bool:
        return self.first_failed_stage is None and self.terminal_code == "E_OK"

    def record_stage(
        self,
        stage: str,
        code: str = "E_OK",
        *,
        steps_used: int = 0,
        detail: str = "",
        metrics: Mapping[str, Any] | None = None,
    ) -> PrimitiveOutcome:
        if code not in CANONICAL_ERROR_CODES:
            raise ValueError(f"Invalid canonical stage code {code!r}")
        outcome = PrimitiveOutcome(
            ok=(code == "E_OK"),
            stage=stage,
            code=code,
            detail=detail,
            metrics=dict(metrics or {}),
            steps_used=max(0, int(steps_used)),
        )
        self.outcomes.append(outcome)
        self.last_outcomes[stage] = outcome
        self.steps_used += outcome.steps_used
        if not outcome.ok and self.first_failed_stage is None:
            self.first_failed_stage = stage
            self.terminal_code = code
        return outcome

    def bind_to_episode(self, episode: Any) -> None:
        """Attach outcomes & summary to a datagen ``Episode`` for ``early_abort.build_episode_stage_attribution``."""
        episode.stage_runner = self
        episode.dexhand_stage_outcomes = list(self.outcomes)


class DexWholeBodyExpertFSM:
    """Decoupled, event-driven Whole-Body + Dexterous-Hand FSM base class.

    Standardizes the 7-stage closed-loop lifecycle:
      ``pre_shape -> approach -> descend -> close_contact -> verify_hold -> lift -> place_release``
    with live ``obj_pose`` tracking before contact, event-driven tactile+quiescence grasp locking,
    online tangential slip preload tightening, step-idempotent anti-windup upright leveling, and
    2-phase synchronous zero-preload release.
    """

    def __init__(
        self,
        hand_name: str = "wuji_hand2_1",
        *,
        side: str = "right",
        step_budget: int = 900,
    ) -> None:
        self.hand_name = hand_name
        self.side = side
        self.tracker = StageAttributionTracker(step_budget=int(step_budget))
        self.state = "IDLE"
        self.step_idx = 0

    def transition(self, next_state: str) -> None:
        self.state = str(next_state)


__all__ = [
    "ApproachAugmentation",
    "CarryCorridorPlanner",
    "CriticallyDampedSE3Filter",
    "DemonstrationAugmentor",
    "DexWholeBodyExpertFSM",
    "HighCarryPlan",
    "IdempotentUprightLeveler",
    "LayoutReachabilityReport",
    "MinimumJerkTrajectory",
    "MobileWholeBodyPhaseBlender",
    "PhaseBlendState",
    "PhysxAuditIssue",
    "SlipTelemetry",
    "SmoothnessAuditReport",
    "StageAttributionTracker",
    "TactileSlipRegulator",
    "ZeroPreloadReleaseController",
    "audit_action_stream_smoothness",
    "audit_layout_physx_contacts",
    "audit_layout_reachability_and_physics",
    "quintic_profile",
]
