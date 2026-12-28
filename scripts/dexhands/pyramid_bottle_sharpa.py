"""Scripted 61D fixed-base / 66D-state 63D-action mobile wholebody expert for G1-D + Sharpa Wave W01 SE
picking a full silver-capped water bottle from a 1+2+3 pyramid on the ShenZhen lab tabletop without touching any
of the other 5 bottles, then grasping the bottle body firmly with the other hand.

Motion sequence:
  Phase -1 (mobile_approach, when mobile_base present):
                            Closed-loop differential-drive approach from far collision-free ShenZhen lab spawn
                            to the layout's randomized desk-front stopping pose (`base_velocity` emitted every
                            step; concurrent lift/waist ramp + clearance gate before entering desk reach +
                            stall back-off recovery; post-approach live world-to-robot frame alignment).
  Phase 0 (pre_shape):      Same-side picking arm raises cleanly above tabletop to high hover directly over target
                            bottle's silver metallic cap, rotating smoothly to palm-down overhead orientation
                            (aligned to live `base_yaw`) with CPU-FK-calibrated CAP_OPEN tripod preshape.
  Phase 1 (approach):       Pure vertical descent (dx=0, dy=0) straight onto the 33.4 mm silver metallic cap.
  Phase 2 (cap_grasp):      Symmetric zero-drift tripod pinch closure (CAP_OPEN -> CAP_CLOSED -> CAP_HOLD;
                            < 1.8 mm pinch center drift so target bottle never tilts or nudges neighbors).
  Phase 3 (vertical_lift):  Pure vertical extraction (+0.252 m via synchronized lift-column + arm IK) lifting
                            the bottle straight up until its bottom completely clears the 230 mm neighbor caps.
  Phase 4 (carry_transfer): Smoothly carry the vertically suspended bottle to a chest-front mid-air handover
                            zone in the robot's live local frame while the second hand unfolds & pre-shapes
                            a C-cradle side-wrap laterally clear of the body.
  Phase 5 (body_grasp):     Second hand tracks the LIVE bottle body center, slides horizontally inward onto
                            BODY_GRIP_UP=105 mm, and executes a symmetric 5-finger cylindrical power wrap + preload.
  Phase 6 (verify_hold):    Brief bimanual hold (cap + body), then opens & lifts the top hand clear above the cap
                            so the second hand alone holds the full 0.55 kg bottle rock-steady & upright.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from env.environment.isaaclab_compat import pose_wxyz  # noqa: E402
from scripts.datagen import dexhand_policy  # noqa: E402
from scripts.dexhands import pour_beans_sharpa as pbs, wb_control, x_anything_sharpa as xas  # noqa: E402
from scripts.dexhands.wb_control import TorsoStabilizer  # noqa: E402, F401
from scripts.g1d import scripted_demo as sd  # noqa: E402
from scripts.objects import plastic_bottle_shape as bottle_shape  # noqa: E402

# ── CPU-FK-calibrated Palm-Down Overhead Silver-Cap Tripod Grasp poses (Sharpa Wave W01 SE 22D) ──
# Ring [13..16] and pinky [17..21] stay tucked high inside the palm (>= +46 mm above all bottle caps).
_TUCK_RING = (1.45, 0.0, 1.60, 1.25)
_TUCK_PINKY = (0.15, 1.45, 0.0, 1.60, 1.25)

# Open curved claw preshape: 45.6 mm flange span (+8.7 mm STL cap descent gap on all sides), +6.9 mm nbr clr.
CAP_OPEN_POSE = np.array(
    [
        1.5779,
        -0.3191,
        0.1825,
        0.2500,
        0.4804,  # thumb [0..4]
        0.6896,
        -0.0163,
        0.5526,
        0.1478,  # index [5..8]
        0.7063,
        0.0490,
        0.5983,
        0.1156,  # middle [9..12]
        *_TUCK_RING,
        *_TUCK_PINKY,
    ],
    dtype=float,
)

# Contact closure: zero-climb Z-matched under-cap neck clamp (z=207.0 mm, r=8.5 mm, 1.1 mm drift, +18.5 mm nbr clr).
CAP_CLOSED_POSE = np.array(
    [
        1.6003,
        -0.1575,
        0.2789,
        0.2500,
        0.0500,
        0.8913,
        0.0891,
        0.5135,
        0.1665,
        0.9172,
        -0.0577,
        0.5452,
        0.1308,
        *_TUCK_RING,
        *_TUCK_PINKY,
    ],
    dtype=float,
)

# High-force under-cap form-closure hold: vendor-Kp static-equilibrium 3-finger clamp beneath the z=210 mm
# silver cap/ring lip (F_thumb=16.0 N, F_index=9.32 N, F_middle=8.84 N -> 34.2 N total radial clamp,
# NET_XY=[0.00, 0.00] N, uniform +0.5..+0.8 N upward lip lock, max tau/eff<=0.59, zero index slip-off).
CAP_HOLD_POSE = np.array(
    [
        1.5997,
        -0.0601,
        0.3954,
        0.3069,
        0.3473,  # thumb [0..4]
        0.9947,
        0.1203,
        0.9247,
        0.2863,  # index [5..8]
        1.0102,
        -0.0842,
        0.9390,
        0.2454,  # middle [9..12]
        *_TUCK_RING,
        *_TUCK_PINKY,
    ],
    dtype=float,
)

# C-shaped loosened overhead cap release (+6 mm radial clearance outside 33.4 mm silver cap lip on all 3 digits)
CAP_RELEASE_POSE = CAP_OPEN_POSE + 0.15 * (CAP_OPEN_POSE - CAP_CLOSED_POSE)

# Right-hand flange-frame curved-claw midpoint (left hand mirrors Y -> -0.01883).
CAP_PINCH_REACH_RIGHT = np.array([0.08858, 0.01883, 0.14615], dtype=float)

# Top-cap orientation & approach geometry
CAP_INWARD_YAW_DEG = 22.0  # comfortable inward yaw keeping wrist & elbow well inside joint limits
CAP_PITCH_DOWN_DEG = 24.0  # aligns thumb + index + middle pads at identical Z (dz < 0.2 mm) for zero-tilt neck clamp
CAP_GRIP_Z_ABOVE_BOTTOM = 0.2055  # m (lower half of z=205..210 mm neck undercut beneath z=210..230 mm cap/ring lip)
CAP_HOVER_DZ = 0.105  # m vertical hover above cap before pure vertical descent (+80 mm above caps, high L3 margin)
VERTICAL_EXTRACT_DZ = 0.252  # m pure vertical extraction (bottle bottom rises +252 mm > 230 mm neighbor caps!)

# Wholebody ergonomics referenced to nominal ShenZhen lab table z = 0.75 m (adapted automatically for table_top_z):
TABLE_Z_REF = 0.75
LIFT_GRASP = 0.100  # m gentle grasp lift at table_z=0.75 m (shifts 1:1 with table_z - 0.75)
LIFT_EXTRACT = 0.275  # m single steady extraction & handover lift at table_z=0.75 m
LIFT_HANDOVER = 0.275  # m identical to LIFT_EXTRACT: zero drop-back bobbing!
WAIST_GRASP_PITCH = 0.00  # rad command -> ~+1.6..+2.0 deg actual torso pitch under 1-arm gravity sag
WAIST_LIFT_PITCH = -0.012  # rad base feedforward counter-trim for 0.55 kg bottle lift (scaled with reach)
WAIST_CARRY_PITCH = -0.009  # rad feedforward trim once bottle is pulled back to chest (prevents backward pitch rock!)
WAIST_HANDOVER_PITCH = -0.024  # rad feedforward counter-trim for 2nd-arm gravity sag (holds torso flat at ~+1.5 deg!)

# Mid-air handover & second-hand body wrap geometry (robot-local frame, invariant to base_xy & base_yaw!)
HANDOVER_X_OFFSET = 0.015  # m slight shift toward picking-arm side so both arms have symmetric reach
HANDOVER_FWD = 0.385  # m forward from live AGV root (at root_y=-0.84 -> y=-0.455; 0.0 mm / 0.0 deg dual-arm IK!)
HANDOVER_Y = -0.455  # m legacy world-Y constant kept for backward compatibility
BODY_GRIP_UP = 0.105  # m above bottle bottom (full-bottle CoM on straight cylinder below Z_SH=0.158 m)
BODY_INWARD_YAW_DEG = 22.0  # inward yaw for body-grasping hand
BODY_SLIDE_CLEAR = 0.090  # m wide horizontal standoff during carry_transfer (clears b_pre thumb +67 mm protrusion!)
BODY_APPROACH_NEAR = 0.022  # m calm final lateral glide distance onto bottle center
BODY_REACH_Z_OFFSET = -0.008  # m seat bottle 8 mm closer to palm saddle (+6.3 mm preshape clr, zero thumb graze!)
PALM_APPROACH_RELIEF = 0.001  # m gentle palm relief offsetting pbs.PALM_CLEAR=-0.002 (zero shove, zero play!)
# URDF FK-balanced 5-digit cylindrical body grasp (upright hold: firm 10-12 N symmetric clamp, near-zero Z-couple!)
BODY_CLOSED_EXTRA = dict(extra_pip=0.04, extra_dip=0.06, extra_thumb=0.22, extra_mcp=-0.02)
BODY_HOLD_EXTRA = dict(extra_pip=0.26, extra_dip=0.28, extra_thumb=0.40, extra_mcp=0.03)
# Nullspace posture bias acts on shoulder + elbow ONLY so nullspace never fights wrist orientation!
ARM_NULL_MASK = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)

# Motion smoothing & pacing (calm C2 S-curve ramps below rate limits -> zero limiter sawtooth & zero waist sway)
IK_GAIN_MOVE = 0.65
ARM_VMAX_LOADED = 0.72  # rad/s calm loaded motion (low reaction torque on compliant waist_yaw kp=80, kd=3)
ARM_VMAX_EMPTY = 0.80  # rad/s smooth unloaded approach/retract (matches real-robot speed cap)
HAND_VMAX = 3.40  # rad/s smooth finger open/close
WAIST_SMOOTH_VMAX = 0.16  # rad/s ultra-gentle waist ramp during manipulation
LIFT_SMOOTH_VMAX = 0.068  # m/s smooth lift column cap (below 0.0765 m/s hardware clamp -> zero saturation shocks)
CARRY_SPEED = 0.0055  # m/action (~0.165 m/s) calm mid-air carry speed


def scurve(u: float, ramp: float = 0.25) -> float:
    """C2-smooth trapezoidal S-curve (quintic accel/decel ramps + constant cruise; peak vel = 1/(1-ramp) avg)."""
    u = float(np.clip(u, 0.0, 1.0))
    r = float(np.clip(ramp, 0.0, 0.5))
    if r <= 1e-9:
        return u

    def _q_int(t: float) -> float:
        return (t**4) * (2.5 - 3.0 * t + t * t)

    area = 1.0 - r
    if u < r:
        return (r * _q_int(u / r)) / area
    if u <= 1.0 - r:
        return (0.5 * r + (u - r)) / area
    t = (1.0 - u) / r
    return 1.0 - (r * _q_int(t)) / area


def cap_hover_seed_q(out_sign: float) -> np.ndarray:
    """CPU-URDF-verified high overhead hover seed above pyramid center (`out_sign`: -1 left, +1 right)."""
    s = -float(np.sign(out_sign))  # +1 left, -1 right
    return np.array([-0.94, s * 0.18, -s * 0.01, -0.03, s * 1.21, 0.0, -s * 1.29], dtype=float)


def body_ready_q(out_sign: float) -> np.ndarray:
    """CPU-URDF-verified side-wrap standoff pose at lift_extract (`out_sign`: -1 left, +1 right)."""
    s = -float(np.sign(out_sign))  # +1 left, -1 right
    return np.array([-0.22, s * 0.12, s * 0.03, 0.74, -s * 0.14, -0.56, -s * 0.45], dtype=float)


def clear_park_q(out_sign: float) -> np.ndarray:
    """Abducted table- and bottle-clearing intermediate arm pose (`out_sign`: -1 left, +1 right)."""
    s = -float(np.sign(out_sign))  # +1 left, -1 right
    return np.array([0.55, s * 0.45, s * 0.90, -0.15, 0.0, 0.0, 0.0], dtype=float)


def phase0b_swing_q(u: float, p_park_q: np.ndarray, p_hover_seed_q: np.ndarray, pick_out: float) -> np.ndarray:
    """C2-smooth high overhead + outward-abducted swing pose from `p_park_q` to `p_hover_seed_q`.

    Early-lifting asymmetric `sin^2(pi*u) * (1 + 0.4*(1 - 2*u))` arc keeps arm/hand links >= +75 mm
    kinematic (>= +50 mm under gravity sag) above all 6 pyramid bottle caps even when mobile stops
    place the pyramid directly in front of the picking shoulder.
    """
    u = float(np.clip(u, 0.0, 1.0))
    s_pick = -float(np.sign(pick_out))  # +1 left, -1 right
    q = np.asarray(p_park_q, dtype=float) + u * (
        np.asarray(p_hover_seed_q, dtype=float) - np.asarray(p_park_q, dtype=float)
    )
    bump = (math.sin(math.pi * u) ** 2) * (1.0 + 0.4 * (1.0 - 2.0 * u))
    q[0] -= 0.40 * bump
    q[1] += s_pick * 0.25 * bump
    return q


def cap_arm_pref_q(out_sign: float) -> np.ndarray:
    """CPU-verified natural pronated overhead-cap arm posture (`out_sign`: -1 left, +1 right)."""
    s = -float(np.sign(out_sign))  # +1 left, -1 right
    return np.array([-0.36, s * 0.14, -s * 0.09, -0.28, s * 1.32, -0.12, -s * 0.67], dtype=float)


def side_arm_pref_q(out_sign: float) -> np.ndarray:
    """Ergonomic horizontal forearm posture for side-wrapping the bottle body."""
    s = -float(np.sign(out_sign))
    return np.array([0.10, s * 0.15, s * 0.12, 0.25, 0.0, -0.20, -s * 0.10], dtype=float)


def top_cap_grasp(
    out_sign: float,
    inward_yaw_deg: float = CAP_INWARD_YAW_DEG,
    pitch_down_deg: float = CAP_PITCH_DOWN_DEG,
    base_yaw: float = 0.0,
) -> tuple[Rotation, np.ndarray]:
    """Return `(hand_rot, reach_flange)` for palm-down overhead silver-cap tripod grasp.

    `out_sign` is `-1.0` for the left arm (`-X` robot-local) and `+1.0` for the right arm (`+X` robot-local).
    `base_yaw` rotates the grasp frame into world coordinates when the mobile base is turned by `base_yaw` (rad).
    """
    out = float(np.sign(out_sign))
    r0 = np.array(
        [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    rx = Rotation.from_euler("x", -np.deg2rad(float(pitch_down_deg)))
    rz = Rotation.from_euler("z", out * np.deg2rad(float(inward_yaw_deg)))
    rot = rz * rx * Rotation.from_matrix(r0)
    if abs(float(base_yaw)) > 1e-9:
        rot = Rotation.from_euler("z", float(base_yaw)) * rot
    reach = CAP_PINCH_REACH_RIGHT.copy()
    reach[1] *= out  # +0.01883 right, -0.01883 left
    return rot, reach


def body_side_grasp(
    out_sign: float,
    radius: float,
    inward_yaw_deg: float = BODY_INWARD_YAW_DEG,
    base_yaw: float = 0.0,
):
    """Return `(hand_rot, reach_flange, palm_in_dir)` for side-wrapping the suspended bottle body."""
    out = float(np.sign(out_sign))
    base_rot, reach = pbs.side_grasp(out, float(radius))
    reach = reach.copy()
    reach[2] += BODY_REACH_Z_OFFSET
    rz = Rotation.from_euler("z", out * np.deg2rad(float(inward_yaw_deg)))
    rot = rz * base_rot
    palm_in = rz.apply(np.array([-out, 0.0, 0.0]))
    if abs(float(base_yaw)) > 1e-9:
        r_base = Rotation.from_euler("z", float(base_yaw))
        rot = r_base * rot
        palm_in = r_base.apply(palm_in)
    palm_in /= max(float(np.linalg.norm(palm_in)), 1e-6)
    return rot, reach, palm_in


def robot_frame_axes(base_yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(right_w, fwd_w)` unit 3D vectors in world frame for a robot with heading offset `base_yaw` (rad).

    At `base_yaw == 0`: `right_w = [+1, 0, 0]`, `fwd_w = [0, +1, 0]`.
    """
    c, s = math.cos(float(base_yaw)), math.sin(float(base_yaw))
    return np.array([c, s, 0.0], dtype=float), np.array([-s, c, 0.0], dtype=float)


def compute_handover_cap_point(
    base_xy_w: np.ndarray,
    base_yaw: float,
    pick_out: float,
    cap_z: float,
    *,
    x_offset: float = HANDOVER_X_OFFSET,
    fwd_offset: float = HANDOVER_FWD,
) -> np.ndarray:
    """Compute chest-front mid-air handover target in world coordinates from live `(base_xy_w, base_yaw)`."""
    right_w, fwd_w = robot_frame_axes(base_yaw)
    xy = (
        np.asarray(base_xy_w, dtype=float)[:2]
        + float(pick_out) * float(x_offset) * right_w[:2]
        + float(fwd_offset) * fwd_w[:2]
    )
    return np.array([float(xy[0]), float(xy[1]), float(cap_z)], dtype=float)


def compute_adaptive_lifts(table_z: float) -> tuple[float, float]:
    """Return `(lift_grasp, lift_extract)` adapted 1:1 to arbitrary ShenZhen lab tabletop height `table_z`."""
    dz = float(table_z) - TABLE_Z_REF
    lift_grasp = float(np.clip(LIFT_GRASP + dz, 0.010, 0.340))
    lift_extract = float(np.clip(LIFT_EXTRACT + dz, 0.160, 0.410))
    return lift_grasp, lift_extract


class ContinuousVesselLeveler(wb_control.ContinuousVesselLeveler):
    """Smooth bounded world-frame horizontal-axis orientation leveler for upright bottle hold."""

    def __init__(self, hand_rot_ref: Rotation, *, max_trim_deg: float = 14.0, alpha: float = 0.24, leak: float = 0.995):
        super().__init__(hand_rot_ref, max_trim_deg=max_trim_deg, alpha=alpha, leak=leak)


def damped_ik(
    arm,
    point: np.ndarray,
    rot_t: Rotation,
    *,
    stabilizer: TorsoStabilizer | None = None,
    waist_cmd: np.ndarray | None = None,
    gain: float = IK_GAIN_MOVE,
    compensate_pitch: bool = True,
    q_pref: np.ndarray | None = None,
    null_gain: float = 0.0,
    rot_weight: float = 0.42,
    null_mask: np.ndarray | None = ARM_NULL_MASK,
) -> np.ndarray:
    """Torso-stabilized critically damped IK step with optional wrist-safe nullspace posture bias."""
    return wb_control.damped_ik(
        arm,
        point,
        rot_t,
        stabilizer=stabilizer,
        waist_cmd=waist_cmd,
        gain=gain,
        compensate_pitch=compensate_pitch,
        q_pref=q_pref,
        null_gain=null_gain,
        rot_weight=rot_weight,
        null_mask=null_mask,
    )


def _carry_steps(p0: np.ndarray, p1: np.ndarray, min_steps: int = 16) -> int:
    return max(int(np.ceil(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) / CARRY_SPEED)), min_steps)


def _current_layout_doc(env) -> dict:
    lm = getattr(getattr(env, "scene_manager", None), "layout_manager", None)
    saved = getattr(lm, "saved_layouts", None)
    if saved and len(saved) > 0 and isinstance(saved[0], dict):
        return saved[0]
    sm = getattr(env, "seed_manager", None)
    smap = getattr(env, "current_env_seed_map", None) or {}
    if sm is not None and 0 in smap and hasattr(sm, "get_seed_scene_info"):
        doc = sm.get_seed_scene_info(smap[0])
        if isinstance(doc, dict):
            return doc
    return {}


def _read_live_base_world_pose(env, body_rb, art, env_origin: np.ndarray) -> tuple[np.ndarray, float]:
    """Return `(base_xy_w, base_yaw)` of the robot AGV root in world coordinates."""
    bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    bp = bst.get("base_pose", (0.0, 0.0, 0.0))
    bx, by, byaw = float(bp[0]), float(bp[1]), float(bp[2])
    art_names = list(getattr(art, "body_names", ()) or ()) if art is not None else []
    if "AGV_link" in art_names:
        agv_idx = art_names.index("AGV_link")
        agv_pose = sd.as_np(pose_wxyz(art.data.body_link_pose_w[0, agv_idx]))
        agv_xy = agv_pose[:2] - env_origin[:2]
        return np.array([float(agv_xy[0]), float(agv_xy[1])], dtype=float), byaw
    root_pos = getattr(body_rb, "default_root_pos", None)
    r0 = (
        np.array([float(root_pos[0]), float(root_pos[1])], dtype=float)
        if root_pos is not None and len(root_pos) >= 2
        else np.array([0.0, -0.73], dtype=float)
    )
    return np.array([float(r0[0] - by), float(r0[1] + bx)], dtype=float), byaw


class _MobileDriveSessionAdapter:
    """Thin session adapter allowing `xas.drive_session_to_base_pose` to drive `WholeBodyLimiter` in Phase-0."""

    def __init__(self, env, body_rb, arms, q_hold, h_hold, limiter, *, emit_base_velocity: bool) -> None:
        self.env = env
        self.body_rb = body_rb
        self.arms = arms
        self.q_hold = {k: np.asarray(v, dtype=float).copy() for k, v in q_hold.items()}
        self.h_hold = {k: np.asarray(v, dtype=float).copy() for k, v in h_hold.items()}
        self.limiter = limiter
        self.cur_waist = limiter.waist.copy()
        self.cur_lift = limiter.lift.copy()
        self.emit_base_velocity = bool(emit_base_velocity)

    def read_base_pose(self) -> tuple[float, float, float]:
        bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        bp = bst.get("base_pose", (0.0, 0.0, 0.0))
        return float(bp[0]), float(bp[1]), float(bp[2])

    def read_base_velocity(self) -> tuple[float, float]:
        bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        bv = bst.get("base_velocity", (0.0, 0.0))
        return float(bv[0]), float(bv[1])

    def read_body_posture(self) -> tuple[np.ndarray, float]:
        bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        w = np.asarray(bst.get("waist_joint_state", self.cur_waist), dtype=float).reshape(2)
        lv = np.asarray(bst.get("lift_joint_state", self.cur_lift), dtype=float).reshape(-1)
        return w, float(lv[0])

    def emit(self, waist=None, lift=None, base_vel=(0.0, 0.0)):
        if waist is not None:
            self.cur_waist = np.asarray(waist, dtype=float).reshape(2).copy()
        if lift is not None:
            self.cur_lift = np.asarray(lift, dtype=float).reshape(1).copy()
        raw = {
            **{a.arm_key: self.q_hold[a.arm_key] for a in self.arms},
            **{a.grip_key: self.h_hold[a.grip_key] for a in self.arms},
            "waist_joint_state": self.cur_waist.tolist(),
            "lift_joint_state": self.cur_lift.tolist(),
        }
        bv = [float(base_vel[0]), float(base_vel[1])]
        want_bv = self.emit_base_velocity or any(abs(v) > 1e-9 for v in bv)
        for out_cmd in self.limiter.step(raw, loaded={a.arm_key: False for a in self.arms}):
            if want_bv:
                out_cmd["base_velocity"] = bv
            yield out_cmd


def sharpa_pyramid_bottle_actions(
    env,
    target_label: str = "target_bottle",
    *,
    release_cap_after_body_grasp: bool = True,
    state: dict[str, Any] | None = None,
):
    """Yield 61D fixed-base or 63D-action mobile wholebody actions for G1-D Sharpa Wave W01 SE picking a bottle
    from the 1+2+3 pyramid by its silver metallic cap without touching other bottles, then grasping its body
    with the other hand."""
    expert_mode = dexhand_policy.resolve_expert_mode()
    if state is not None:
        state["expert_mode"] = expert_mode
        state["phase"] = "init"
        state["stages"] = {}
        state["release_cap_after_body_grasp"] = bool(release_cap_after_body_grasp)

    def mark_stage(name: str, ok: bool = True, reason: str | None = None) -> None:
        if state is not None:
            state["phase"] = name
            state["stages"][name] = {"ok": bool(ok), "reason": reason}

    lm = env.scene_manager.layout_manager
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    base_arms = [sd.Arm(env, r) for r in robots]
    body_rb = next(r for r in robots if hasattr(r, "body_dims"))
    emit_base_velocity = xas._mobile_base_recording_enabled(env, body_rb)
    env_origin = (
        sd.as_np(env.scene_manager.env_origins[0])
        if getattr(getattr(env, "scene_manager", None), "env_origins", None) is not None
        else np.zeros(3, dtype=float)
    )

    tgt_obj = lm.get_scene_object(0, lm.get_instance_name(0, target_label))
    scale = float(np.asarray(getattr(tgt_obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
    cavity = tgt_obj.instance_config.get("cavity") or bottle_shape.bottle_cavity_profile(with_cap=True)
    pos_init, _ = lm.get_instance_pose(0, label=target_label)
    pos_init = sd.as_np(pos_init)
    bottom_local = float(cavity["bottom"]) * scale
    bottom_z_init = float(pos_init[2] + bottom_local)
    lift_grasp_val, lift_extract_val = compute_adaptive_lifts(bottom_z_init)

    # Read actual initial body state so action[0] matches state[0] with zero lift/waist jump!
    body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    waist0 = np.asarray(body0["waist_joint_state"], dtype=float).reshape(2)
    lift0 = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1)

    # Pre-phase hand/arm limiter initialized on both arms (before Phase-0 mobile approach)
    pre_arms = [pbs.HandArm(env, r, np.zeros(3, dtype=float)) for r in robots]
    init_q_all = {a.arm_key: a.q() for a in pre_arms}
    init_h_all = {a.grip_key: pbs.clip_hand(pbs.OPEN_POSE, a.hand_limits) for a in pre_arms}
    arm_limits_all = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in pre_arms}
    limiter = pbs.WholeBodyLimiter(pre_arms, init_q_all, init_h_all, waist0, lift0, arm_limits_all)
    # Preserve exact measured state[0] for lift/waist (do not pre-jump 0.000 -> 0.002 before step 0, which
    # causes a 0.0044 m = 0.132 m/s > 0.0765 m/s motion violation when init_lift < LIFT_LIMITS[0,0]!).
    limiter.lift = np.clip(lift0, 0.0, 0.42).reshape(1).copy()
    limiter.waist = waist0.copy()
    limiter.dq_loaded = ARM_VMAX_LOADED / pbs.FPS
    limiter.dq_empty = ARM_VMAX_EMPTY / pbs.FPS
    limiter.dh_max = HAND_VMAX / pbs.FPS

    step = 0
    layout_doc = _current_layout_doc(env)
    stop_base = ((layout_doc.get("Generalization") or {}).get("mobile_base") or {}).get("stop_base")

    # ── Phase -1 (Mobile Approach): Closed-loop differential-drive approach to randomized desk-front stop ──
    if stop_base is not None and len(stop_base) == 3 and (emit_base_velocity or getattr(body_rb, "mobile", False)):
        mark_stage("mobile_approach", True)
        # Match limiter waist/lift step rate to drive_session_to_base_pose during transit (n=1, within real limits!)
        limiter.dw_max = pbs.WAIST_VMAX / pbs.FPS
        limiter.dl_max = pbs.LIFT_VMAX / pbs.FPS
        drive_sess = _MobileDriveSessionAdapter(
            env,
            body_rb,
            pre_arms,
            init_q_all,
            init_h_all,
            limiter,
            emit_base_velocity=emit_base_velocity,
        )
        # Concurrent lift ramp to `lift_grasp_val` (guarantees fingertips >= +57 mm above all 6 bottle caps!)
        # and waist return to [0.0, 0.0], gated at clear_dist_m=0.52 m before entering desk reach.
        approach_info = yield from xas.drive_session_to_base_pose(
            drive_sess,
            float(stop_base[0]),
            float(stop_base[1]),
            float(stop_base[2]),
            drive_lift=lift_grasp_val,
            drive_waist=[0.0, 0.0],
            clear_dist_m=0.52,
        )
        step += int(approach_info.get("steps", 0))
        if state is not None:
            state["mobile_approach"] = approach_info
        print(
            f"[pyramid_bottle] mobile_approach steps={approach_info['steps']} "
            f"pos_err={approach_info['pos_err_m'] * 100:.2f}cm yaw_err={approach_info['yaw_err_deg']:.2f}deg "
            f"backoffs={approach_info['stall_backoffs']} final={approach_info['final_base_pose']}",
            flush=True,
        )

    # Tighten limiter waist/lift rates for ultra-smooth manipulation phases
    limiter.dw_max = WAIST_SMOOTH_VMAX / pbs.FPS
    limiter.dl_max = LIFT_SMOOTH_VMAX / pbs.FPS

    # ── Post-Approach Live World-to-Robot Frame Alignment ──
    art0 = base_arms[0].key if base_arms else None
    base_xy_w, base_yaw = _read_live_base_world_pose(env, body_rb, art0, env_origin)
    right_w, fwd_w = robot_frame_axes(base_yaw)

    # Re-read live target bottle pose & body state after mobile approach
    pos0, _ = lm.get_instance_pose(0, label=target_label)
    pos0 = sd.as_np(pos0)
    bottom_z0 = float(pos0[2] + bottom_local)
    lift_grasp_val, lift_extract_val = compute_adaptive_lifts(bottom_z0)
    cap_meta = cavity.get("cap") or {}
    cap_z_above = float(cap_meta.get("z_center_above_bottom", CAP_GRIP_Z_ABOVE_BOTTOM)) * scale
    cap_grip_z0 = bottom_z0 + min(cap_z_above, CAP_GRIP_Z_ABOVE_BOTTOM * scale)
    r_body = float(bottle_shape.R * scale)
    grip_up = float(BODY_GRIP_UP) * scale

    rel_xy = pos0[:2] - base_xy_w
    tgt_local_x = float(np.dot(rel_xy, right_w[:2]))
    tgt_local_fwd = float(np.dot(rel_xy, fwd_w[:2]))

    # Rule 1 (dexhand-expert.md §5): strict same-side arm selection in live robot local frame!
    right_idx = next(i for i, a in enumerate(base_arms) if a.arm_key.startswith("right"))
    left_idx = next(i for i, a in enumerate(base_arms) if a.arm_key.startswith("left"))
    pick_idx = right_idx if tgt_local_x >= -1e-4 else left_idx
    body_idx = left_idx if pick_idx == right_idx else right_idx

    pick_out = -1.0 if base_arms[pick_idx].arm_key.startswith("left") else 1.0
    body_out = -pick_out

    cap_rot, cap_reach = top_cap_grasp(pick_out, base_yaw=base_yaw)
    body_rot, body_reach, body_palm_in = body_side_grasp(body_out, r_body, base_yaw=base_yaw)
    pick_arm = pbs.HandArm(env, robots[pick_idx], cap_reach)
    body_arm = pbs.HandArm(env, robots[body_idx], body_reach)
    arms = [pick_arm, body_arm]
    limiter.arms = arms

    if state is not None:
        state["pick_arm_key"] = pick_arm.arm_key
        state["body_arm_key"] = body_arm.arm_key
        state["pick_hand_key"] = pick_arm.grip_key
        state["body_hand_key"] = body_arm.grip_key
        state["base_world_xy"] = [round(float(base_xy_w[0]), 4), round(float(base_xy_w[1]), 4)]
        state["base_yaw_deg"] = round(float(math.degrees(base_yaw)), 2)
        state["target_local_xy"] = [round(tgt_local_x, 4), round(tgt_local_fwd, 4)]

    # Hand poses
    p_open_flat = pbs.clip_hand(pbs.OPEN_POSE, pick_arm.hand_limits)
    p_cap_open = pbs.clip_hand(CAP_OPEN_POSE, pick_arm.hand_limits)
    p_cap_release = pbs.clip_hand(CAP_RELEASE_POSE, pick_arm.hand_limits)
    p_cap_closed = pbs.clip_hand(CAP_CLOSED_POSE, pick_arm.hand_limits)
    p_cap_hold = pbs.clip_hand(CAP_HOLD_POSE, pick_arm.hand_limits)
    p_cap_mid = pbs.clip_hand(0.50 * p_cap_open + 0.50 * p_cap_closed, pick_arm.hand_limits)

    b_radii = pbs.finger_radii(cavity, scale, grip_up)
    b_open = pbs.clip_hand(pbs.OPEN_POSE, body_arm.hand_limits)
    b_pre = pbs.adapted_preshape_pose(b_radii, body_arm.hand_limits)
    b_closed = pbs.adapted_closed_pose(b_radii, body_arm.hand_limits, **BODY_CLOSED_EXTRA)
    b_hold = pbs.adapted_closed_pose(b_radii, body_arm.hand_limits, **BODY_HOLD_EXTRA)
    b_mid_raw = 0.55 * b_pre + 0.45 * b_closed
    b_mid_raw[: pbs.THUMB_COUNT] = 0.35 * b_pre[: pbs.THUMB_COUNT] + 0.65 * b_closed[: pbs.THUMB_COUNT]
    b_mid = pbs.clip_hand(b_mid_raw, body_arm.hand_limits)

    # Current body posture after Phase-0 (or initial state in fixed-base mode)
    cur_waist = limiter.waist.copy()
    cur_lift = limiter.lift.copy()

    # Adaptive waist trim for edge stops after mobile approach (zero cross-body, strictly desk-clear)
    waist_yaw_grasp = 0.0
    if abs(tgt_local_x) > 0.165:
        # +yaw turns torso left (-x_local), -yaw turns torso right (+x_local)
        waist_yaw_grasp = float(np.clip(-np.sign(tgt_local_x) * 0.40 * (abs(tgt_local_x) - 0.165), -0.10, 0.10))
    waist_pitch_grasp = WAIST_GRASP_PITCH
    if tgt_local_fwd > 0.515:
        waist_pitch_grasp = float(np.clip(0.45 * (tgt_local_fwd - 0.515), 0.0, 0.045))

    waist_grasp = np.array([waist_yaw_grasp, waist_pitch_grasp], dtype=float)
    y_reach = float(np.clip(tgt_local_fwd - HANDOVER_FWD, 0.0, 0.25))
    waist_lift = np.array(
        [waist_yaw_grasp, float(np.clip(waist_pitch_grasp + WAIST_LIFT_PITCH - 0.025 * y_reach, -0.028, 0.04))],
        dtype=float,
    )
    waist_carry = np.array([0.0, WAIST_CARRY_PITCH], dtype=float)
    waist_handover = np.array([0.0, WAIST_HANDOVER_PITCH], dtype=float)
    lift_grasp = np.array([lift_grasp_val], dtype=float)
    lift_extract = np.array([lift_extract_val], dtype=float)
    lift_handover = np.array([lift_extract_val], dtype=float)

    stabilizer = TorsoStabilizer(env, body_rb, pick_arm.key)
    p_pref_q = cap_arm_pref_q(pick_out)
    b_pref_q = side_arm_pref_q(body_out)
    p_park_q = clear_park_q(pick_out)
    p_hover_seed_q = cap_hover_seed_q(pick_out)
    b_ready_q = body_ready_q(body_out)

    def bottle_pose(label: str = target_label):
        pos, quat = lm.get_instance_pose(0, label=label)
        return sd.as_np(pos), sd.from_wxyz(sd.as_np(quat))

    def stabilized_error(arm, pos, rot, *, stabilize: bool = True, comp_pitch: bool = False) -> np.ndarray:
        """Compute grasp-point error against torso-yaw-stabilized target so integral trims never excite 1.6 Hz yaw!"""
        p_ref = np.asarray(pos, dtype=float)
        if stabilize:
            p_ref, _ = stabilizer.compensate_target(p_ref, rot, limiter.waist, compensate_pitch=comp_pitch)
        return p_ref - arm.grasp_point()

    def ik_smooth(
        arm,
        pos,
        rot,
        *,
        q_pref=None,
        null_gain=0.0,
        stabilize=True,
        gain=IK_GAIN_MOVE,
        comp_pitch=False,
        rot_weight=0.42,
        null_mask=ARM_NULL_MASK,
    ):
        return damped_ik(
            arm,
            pos,
            rot,
            stabilizer=stabilizer if stabilize else None,
            waist_cmd=limiter.waist if stabilize else None,
            gain=gain,
            compensate_pitch=comp_pitch,
            q_pref=q_pref,
            null_gain=null_gain,
            rot_weight=rot_weight,
            null_mask=null_mask,
        )

    def emit(p_q, p_h, b_q, b_h, waist=None, lift=None, p_loaded=True, b_loaded=True):
        nonlocal step, cur_waist, cur_lift
        if waist is not None:
            cur_waist = np.asarray(waist, dtype=float).copy()
        if lift is not None:
            cur_lift = np.asarray(lift, dtype=float).reshape(1).copy()
        raw = {
            pick_arm.arm_key: p_q,
            pick_arm.grip_key: p_h,
            body_arm.arm_key: b_q,
            body_arm.grip_key: b_h,
            "waist_joint_state": cur_waist.tolist(),
            "lift_joint_state": cur_lift.tolist(),
        }
        for out_cmd in limiter.step(raw, loaded={pick_arm.arm_key: p_loaded, body_arm.arm_key: b_loaded}):
            if emit_base_velocity:
                out_cmd["base_velocity"] = [0.0, 0.0]
            if step % 30 == 0:
                tp, tr = bottle_pose()
                tilt_deg = float(np.degrees(np.arccos(np.clip(tr.as_matrix()[2, 2], -1.0, 1.0))))
                dz = float(tp[2] - pos0[2])
                bf = xas.read_fingertip_forces(env, robots[body_idx])
                bf_max = float(np.max(bf)) if bf is not None else 0.0
                cf = xas.read_fingertip_forces(env, robots[pick_idx])
                cf_max = float(np.max(cf)) if cf is not None else 0.0
                cf_str = f"[{cf[0]:.1f},{cf[1]:.1f},{cf[2]:.1f}]" if cf is not None and len(cf) >= 3 else "[0,0,0]"
                gp_z_mm = float((pick_arm.grasp_point()[2] - (tp[2] + bottom_local)) * 1000.0)
                bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
                wy_d = float(np.degrees(bst["waist_joint_state"][0]))
                wp_d = float(np.degrees(bst["waist_joint_state"][1]))
                lf_m = float(bst["lift_joint_state"][0])
                phase = state["phase"] if state is not None else ""
                print(
                    f"[pyramid_bottle] step {step:4d} [{phase:15s}] lift={lf_m:.3f} waist=({wy_d:+.2f}d,{wp_d:+.2f}d) "
                    f"tgt={tp.round(3)} dz={dz:+.3f}m tilt={tilt_deg:4.1f}d gpZ={gp_z_mm:5.1f}mm "
                    f"capF={cf_max:4.1f}N{cf_str} bodyF={bf_max:4.1f}N",
                    flush=True,
                )
            step += 1
            yield out_cmd

    cap_target0 = np.array([float(pos0[0]), float(pos0[1]), cap_grip_z0], dtype=float)
    cap_hover0 = cap_target0 + np.array([0.0, 0.0, CAP_HOVER_DZ], dtype=float)
    print(
        f"[pyramid_bottle] mode={expert_mode} mobile={emit_base_velocity} "
        f"pick={pick_arm.arm_key} body={body_arm.arm_key} "
        f"base_xy={base_xy_w.round(3)} yaw={math.degrees(base_yaw):+.1f}d "
        f"tgt_loc=({tgt_local_x:+.3f},{tgt_local_fwd:.3f}) "
        f"tblZ={bottom_z0:.3f} lift=({lift_grasp_val:.3f}->{lift_extract_val:.3f}) "
        f"cap_grip={cap_target0.round(3)}",
        flush=True,
    )

    # ── Phase 0: Calm table-clearing raise & high hover over target silver metallic cap ──
    # Keep the idle/body arm parked calmly at `b_q0` (`b_open`) until `carry_transfer`!
    mark_stage("pre_shape", True)
    p_q0 = limiter.q[pick_arm.arm_key].copy()
    b_q0 = limiter.q[body_arm.arm_key].copy()
    w_start = cur_waist.copy()
    lf_start = cur_lift.copy()
    # Size every joint-space S-curve segment below ARM_VMAX_EMPTY so limiter stays at n=1 (zero sawtooth jerks!)
    n_raise = max(
        48,
        int(np.ceil(float(np.abs(p_park_q - p_q0).max()) / (0.72 / pbs.FPS) / 0.75)),
        int(np.ceil(abs(float(lift_grasp[0] - lf_start[0])) / (0.060 / pbs.FPS) / 0.75)),
    )
    p_h_raise = pbs.interp_hand(p_open_flat, p_cap_open, n_raise)
    for k in range(n_raise):
        u = scurve((k + 1) / n_raise, ramp=0.25)
        lf = lf_start + u * (lift_grasp - lf_start)
        w = w_start + u * (waist_grasp - w_start)
        yield from emit(
            p_q0 + u * (p_park_q - p_q0),
            p_h_raise[k],
            b_q0,
            b_open,
            waist=w,
            lift=lf,
            p_loaded=False,
            b_loaded=False,
        )

    # Ultra-calm S-curve swing (ramp=0.35, early-lifting C2 overhead+abducted arc) from table-clearing pose
    # to overhead hover seed so arm/hand stay >= +75 mm kinematic (>= +50 mm under gravity sag) above all
    # 6 bottle caps even on laterally shifted mobile stops, while keeping joint velocity <= 0.72 rad/s (< 0.80).
    n_swing = 185
    for k in range(n_swing):
        u = scurve((k + 1) / n_swing, ramp=0.35)
        p_q_k = phase0b_swing_q(u, p_park_q, p_hover_seed_q, pick_out)
        yield from emit(
            p_q_k,
            p_cap_open,
            b_q0,
            b_open,
            waist=waist_grasp,
            lift=lift_grasp,
            p_loaded=False,
            b_loaded=False,
        )

    # Smooth Cartesian glide from hover seed directly onto exact target bottle's `cap_hover0`
    p_hov_start = pick_arm.grasp_point().copy()
    n_hover_align = max(16, int(np.ceil(float(np.linalg.norm(cap_hover0 - p_hov_start)) / 0.0045)))
    p_hover_path = list(
        sd.waypoints(p_hov_start, pick_arm.pose()[1], [(cap_hover0, cap_rot, 0.0, n_hover_align)], True)
    )
    for k in range(n_hover_align):
        pt, rt, _ = p_hover_path[k]
        yield from emit(
            ik_smooth(pick_arm, pt, rt, q_pref=p_pref_q, null_gain=0.05),
            p_cap_open,
            b_q0,
            b_open,
            waist=waist_grasp,
            lift=lift_grasp,
            p_loaded=False,
            b_loaded=False,
        )

    # Settle tightly directly above the cap before pure vertical descent (zero horizontal drift!)
    hover_trim = np.zeros(3, dtype=float)
    for _ in range(22):
        gp_err = cap_hover0 - pick_arm.grasp_point()
        err_xy = float(np.linalg.norm(gp_err[:2]))
        err_z = abs(float(gp_err[2]))
        if err_xy < 0.0025 and err_z < 0.003:
            break
        hover_trim = np.clip(hover_trim + 0.28 * stabilized_error(pick_arm, cap_hover0, cap_rot), -0.025, 0.035)
        yield from emit(
            ik_smooth(pick_arm, cap_hover0 + hover_trim, cap_rot, q_pref=p_pref_q, null_gain=0.03),
            p_cap_open,
            b_q0,
            b_open,
            p_loaded=False,
            b_loaded=False,
        )

    # ── Phase 1: Pure vertical descent straight down onto the under-cap neck collar ──
    mark_stage("approach", True)
    p_start_desc = pick_arm.grasp_point().copy()
    desc_trim = hover_trim.copy()
    n_desc = 32
    for k in range(n_desc):
        u = scurve((k + 1) / n_desc, ramp=0.25)
        # Lock XY strictly to target bottle cap center throughout descent, with integral gravity-sag trim!
        des_pt = np.array(
            [
                cap_target0[0],
                cap_target0[1],
                p_start_desc[2] + u * (cap_target0[2] - p_start_desc[2]),
            ],
            dtype=float,
        )
        desc_trim = np.clip(desc_trim + 0.15 * stabilized_error(pick_arm, des_pt, cap_rot), -0.025, 0.035)
        yield from emit(
            ik_smooth(pick_arm, des_pt + desc_trim, cap_rot, q_pref=p_pref_q, null_gain=0.02),
            p_cap_open,
            b_q0,
            b_open,
            p_loaded=True,
            b_loaded=False,
        )
    for _ in range(20):
        gp_err = cap_target0 - pick_arm.grasp_point()
        if float(np.linalg.norm(gp_err)) < 0.0020:
            break
        desc_trim = np.clip(desc_trim + 0.28 * stabilized_error(pick_arm, cap_target0, cap_rot), -0.025, 0.035)
        yield from emit(
            ik_smooth(pick_arm, cap_target0 + desc_trim, cap_rot, q_pref=p_pref_q, null_gain=0.01),
            p_cap_open,
            b_q0,
            b_open,
            p_loaded=True,
            b_loaded=False,
        )

    # ── Phase 2: Symmetric tripod pinch closure onto the under-cap neck groove ──
    mark_stage("cap_grasp", True)
    # Preserve last gravity-compensated arm command (not raw measured q) so the 1.34 kg hand does not sag!
    p_q_cap = limiter.q[pick_arm.arm_key].copy()
    p_close_seq = (
        pbs.interp_hand(p_cap_open, p_cap_mid, 16)
        + pbs.interp_hand(p_cap_mid, p_cap_closed, 16)
        + pbs.interp_hand(p_cap_closed, p_cap_hold, 16)
        + [p_cap_hold] * 8
    )
    for ph in p_close_seq:
        yield from emit(p_q_cap, ph, b_q0, b_open, p_loaded=True, b_loaded=False)

    # ── Phase 3: Pure vertical extraction straight UP out of the 1+2+3 pyramid (ZERO neighbor contact!) ──
    mark_stage("vertical_lift", True)
    p_lift0 = pick_arm.grasp_point().copy()
    r_lift0 = pick_arm.pose()[1]
    cap_leveler = ContinuousVesselLeveler(r_lift0, max_trim_deg=8.0, alpha=0.20, leak=0.996)
    lift_trim = desc_trim.copy()
    n_lift = max(72, int(np.ceil(abs(float(lift_extract[0] - lift_grasp[0])) / (0.060 / pbs.FPS) / 0.75)))
    for k in range(n_lift):
        u = scurve((k + 1) / n_lift, ramp=0.25)
        u_w = scurve(min(1.0, (k + 1) / (0.45 * n_lift)), ramp=0.30)
        lf = lift_grasp + u * (lift_extract - lift_grasp)
        w = waist_grasp + u_w * (waist_lift - waist_grasp)
        cur_lift = lf.copy()
        cur_waist = w.copy()
        des_pt = np.array([cap_target0[0], cap_target0[1], p_lift0[2] + u * VERTICAL_EXTRACT_DZ], dtype=float)
        _, tr_k = bottle_pose()
        r_des = cap_leveler.target_rotation(tr_k) if u > 0.10 else r_lift0
        lift_trim = np.clip(lift_trim + 0.16 * stabilized_error(pick_arm, des_pt, r_des), -0.025, 0.045)
        yield from emit(
            ik_smooth(
                pick_arm,
                des_pt + lift_trim,
                r_des,
                q_pref=p_pref_q,
                null_gain=0.02,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            p_cap_hold,
            b_q0,
            b_open,
            waist=w,
            lift=lf,
            p_loaded=True,
            b_loaded=False,
        )

    # Hold briefly at apex of vertical extraction & verify clean upright lift
    p_extracted = np.array([cap_target0[0], cap_target0[1], p_lift0[2] + VERTICAL_EXTRACT_DZ], dtype=float)
    for _ in range(10):
        _, tr_k = bottle_pose()
        r_des = cap_leveler.target_rotation(tr_k)
        lift_trim = np.clip(lift_trim + 0.18 * stabilized_error(pick_arm, p_extracted, r_des), -0.025, 0.045)
        yield from emit(
            ik_smooth(
                pick_arm,
                p_extracted + lift_trim,
                r_des,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            p_cap_hold,
            b_q0,
            b_open,
            p_loaded=True,
            b_loaded=False,
        )

    tp_lift, tr_lift = bottle_pose()
    dz_lift = float(tp_lift[2] - pos0[2])
    tilt_lift = float(np.degrees(np.arccos(np.clip(tr_lift.as_matrix()[2, 2], -1.0, 1.0))))
    print(f"[pyramid_bottle] post-vertical-lift dz={dz_lift:+.3f}m tilt={tilt_lift:.1f}deg", flush=True)
    if dz_lift < 0.12 or tilt_lift > 35.0:
        mark_stage("vertical_lift", False, f"dz={dz_lift:.3f},tilt={tilt_lift:.1f}")
        print("[pyramid_bottle] ABORT: bottle did not extract cleanly by cap", flush=True)
        return

    # ── Phase 4: Staggered mid-air chest transfer (live robot frame) -> calm body-arm unfold ──
    mark_stage("carry_transfer", True)
    p_cur_ext = pick_arm.grasp_point().copy()
    handover_cap_pt = compute_handover_cap_point(base_xy_w, base_yaw, pick_out, float(p_cur_ext[2]))
    live_cap_to_body_z = float(p_cur_ext[2] - (tp_lift[2] + bottom_local + grip_up))
    est_body_grip_z = float(handover_cap_pt[2] - live_cap_to_body_z)
    body_pre_pt = (
        np.array([handover_cap_pt[0], handover_cap_pt[1], est_body_grip_z], dtype=float)
        - BODY_SLIDE_CLEAR * body_palm_in
    )

    # Stage 4a: Carry bottle smoothly to handover_cap_pt while body_arm remains completely still at b_q0
    n_carry = _carry_steps(p_cur_ext, handover_cap_pt, min_steps=52)
    r_carry0 = pick_arm.pose()[1]
    carry_slerp = Rotation.concatenate([r_carry0, cap_rot])
    carry_cap_trim = lift_trim.copy()
    carry_lvl_rv = np.zeros(3, dtype=float)
    max_carry_lvl = float(np.deg2rad(8.0))
    carry_rot_fn = Slerp([0.0, 1.0], carry_slerp)
    for k in range(n_carry):
        u = scurve((k + 1) / n_carry, ramp=0.30)
        pp = p_cur_ext + u * (handover_cap_pt - p_cur_ext)
        pr = carry_rot_fn(u)
        w = waist_lift + u * (waist_carry - waist_lift)
        cur_waist = w.copy()
        _, tr_k = bottle_pose()
        rv_e = pbs.level_rotation(tr_k).as_rotvec()
        rv_e[2] = 0.0
        carry_lvl_rv = 0.996 * carry_lvl_rv + 0.18 * rv_e
        if float(np.linalg.norm(carry_lvl_rv)) > max_carry_lvl:
            carry_lvl_rv *= max_carry_lvl / float(np.linalg.norm(carry_lvl_rv))
        r_des = Rotation.from_rotvec(carry_lvl_rv) * pr
        carry_cap_trim = np.clip(carry_cap_trim + 0.14 * stabilized_error(pick_arm, pp, r_des), -0.025, 0.045)
        yield from emit(
            ik_smooth(
                pick_arm,
                pp + carry_cap_trim,
                r_des,
                q_pref=p_pref_q,
                null_gain=0.02,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            p_cap_hold,
            b_q0,
            b_open,
            waist=w,
            lift=lift_handover,
            p_loaded=True,
            b_loaded=False,
        )

    # Stage 4b: Hold bottle rock-steady while body_arm calmly unfolds b_q0 -> b_ready_q
    n_unfold = max(84, int(np.ceil(float(np.abs(b_ready_q - b_q0).max()) / (0.34 / pbs.FPS) / 0.70)))
    b_h_unfold = pbs.interp_hand(b_open, b_pre, n_unfold)
    for k in range(n_unfold):
        u = scurve((k + 1) / n_unfold, ramp=0.30)
        w = waist_carry + u * (waist_handover - waist_carry)
        cur_waist = w.copy()
        _, tr_k = bottle_pose()
        rv_e = pbs.level_rotation(tr_k).as_rotvec()
        rv_e[2] = 0.0
        carry_lvl_rv = 0.996 * carry_lvl_rv + 0.18 * rv_e
        if float(np.linalg.norm(carry_lvl_rv)) > max_carry_lvl:
            carry_lvl_rv *= max_carry_lvl / float(np.linalg.norm(carry_lvl_rv))
        r_des = Rotation.from_rotvec(carry_lvl_rv) * cap_rot
        carry_cap_trim = np.clip(
            carry_cap_trim + 0.16 * stabilized_error(pick_arm, handover_cap_pt, r_des), -0.025, 0.045
        )
        b_q_k = b_q0 + u * (b_ready_q - b_q0)
        yield from emit(
            ik_smooth(
                pick_arm,
                handover_cap_pt + carry_cap_trim,
                r_des,
                q_pref=p_pref_q,
                null_gain=0.02,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            p_cap_hold,
            b_q_k,
            b_h_unfold[k],
            waist=w,
            lift=lift_handover,
            p_loaded=True,
            b_loaded=False,
        )

    # Settle BOTH arms tightly (position + orientation + bottle uprightness) before body approach!
    body_trim = np.zeros(3, dtype=float)
    for _ in range(18):
        p_err_vec = handover_cap_pt - pick_arm.grasp_point()
        b_err_vec = body_pre_pt - body_arm.grasp_point()
        b_rot_err_deg = float(np.degrees(np.linalg.norm((body_rot * body_arm.pose()[1].inv()).as_rotvec())))
        _, tr_k = bottle_pose()
        t_tilt_k = float(np.degrees(np.arccos(np.clip(tr_k.as_matrix()[2, 2], -1.0, 1.0))))
        if (
            float(np.linalg.norm(p_err_vec)) < 0.004
            and float(np.linalg.norm(b_err_vec)) < 0.004
            and b_rot_err_deg < 2.0
            and t_tilt_k < 2.5
        ):
            break
        rv_e = pbs.level_rotation(tr_k).as_rotvec()
        rv_e[2] = 0.0
        carry_lvl_rv = 0.996 * carry_lvl_rv + 0.20 * rv_e
        if float(np.linalg.norm(carry_lvl_rv)) > max_carry_lvl:
            carry_lvl_rv *= max_carry_lvl / float(np.linalg.norm(carry_lvl_rv))
        r_des = Rotation.from_rotvec(carry_lvl_rv) * cap_rot
        carry_cap_trim = np.clip(
            carry_cap_trim + 0.18 * stabilized_error(pick_arm, handover_cap_pt, r_des), -0.025, 0.045
        )
        body_trim = np.clip(body_trim + 0.22 * stabilized_error(body_arm, body_pre_pt, body_rot), -0.025, 0.035)
        yield from emit(
            ik_smooth(
                pick_arm,
                handover_cap_pt + carry_cap_trim,
                r_des,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            p_cap_hold,
            ik_smooth(
                body_arm,
                body_pre_pt + body_trim,
                body_rot,
                q_pref=b_pref_q,
                null_gain=0.03,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            b_pre,
            p_loaded=True,
            b_loaded=False,
        )

    # ── Phase 5: Two-stage calm approach onto LIVE bottle body center + FK-balanced 5-digit wrap ──
    mark_stage("body_grasp", True)
    p_q_hold_cap = limiter.q[pick_arm.arm_key].copy()
    tp_ho, tr_ho = bottle_pose()
    local_grip = np.array([0.0, 0.0, bottom_local + grip_up], dtype=float)
    live_body_pt = tp_ho + tr_ho.apply(local_grip)
    b_start_pt = body_arm.grasp_point().copy()
    b_start_rot = body_arm.pose()[1]
    b_align_pt = live_body_pt - BODY_SLIDE_CLEAR * body_palm_in
    b_near_pt = live_body_pt - (BODY_APPROACH_NEAR + PALM_APPROACH_RELIEF) * body_palm_in
    b_align_slerp = Slerp([0.0, 1.0], Rotation.concatenate([b_start_rot, body_rot]))
    for k in range(14):
        u = scurve((k + 1) / 14, ramp=0.30)
        bp = b_start_pt + u * (b_align_pt - b_start_pt)
        br = b_align_slerp(u)
        body_trim = np.clip(body_trim + 0.16 * stabilized_error(body_arm, bp, br), -0.025, 0.035)
        yield from emit(
            p_q_hold_cap,
            p_cap_hold,
            ik_smooth(body_arm, bp + body_trim, br, q_pref=b_pref_q, null_gain=0.03, comp_pitch=False, rot_weight=0.45),
            b_pre,
            p_loaded=True,
            b_loaded=True,
        )
    for k in range(34):
        u = scurve((k + 1) / 34, ramp=0.30)
        bp = b_align_pt + u * (b_near_pt - b_align_pt)
        body_trim = np.clip(body_trim + 0.16 * stabilized_error(body_arm, bp, body_rot), -0.025, 0.035)
        yield from emit(
            p_q_hold_cap,
            p_cap_hold,
            ik_smooth(
                body_arm, bp + body_trim, body_rot, q_pref=b_pref_q, null_gain=0.03, comp_pitch=False, rot_weight=0.45
            ),
            b_pre,
            p_loaded=True,
            b_loaded=True,
        )

    # Stage 5b: Gentle final ~2.2 cm lateral glide onto exact live bottle axis
    n_final_glide = 24
    for k in range(n_final_glide):
        u = scurve((k + 1) / n_final_glide, ramp=0.25)
        tp_k, tr_k = bottle_pose()
        live_k = tp_k + tr_k.apply(local_grip) - PALM_APPROACH_RELIEF * body_palm_in
        des_b = live_k - (1.0 - u) * BODY_APPROACH_NEAR * body_palm_in
        body_trim = np.clip(body_trim + 0.18 * (des_b - body_arm.grasp_point()), -0.025, 0.035)
        yield from emit(
            p_q_hold_cap,
            p_cap_hold,
            ik_smooth(
                body_arm,
                des_b + body_trim,
                body_rot,
                q_pref=b_pref_q,
                null_gain=0.02,
                stabilize=False,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            b_pre,
            p_loaded=True,
            b_loaded=True,
        )
    for _ in range(16):
        tp_k, tr_k = bottle_pose()
        live_k = tp_k + tr_k.apply(local_grip) - PALM_APPROACH_RELIEF * body_palm_in
        b_err_vec = live_k - body_arm.grasp_point()
        b_rot_err_deg = float(np.degrees(np.linalg.norm((body_rot * body_arm.pose()[1].inv()).as_rotvec())))
        if float(np.linalg.norm(b_err_vec)) < 0.0025 and b_rot_err_deg < 1.5:
            break
        body_trim = np.clip(body_trim + 0.24 * b_err_vec, -0.025, 0.035)
        yield from emit(
            p_q_hold_cap,
            p_cap_hold,
            ik_smooth(body_arm, live_k + body_trim, body_rot, stabilize=False, comp_pitch=False, rot_weight=0.45),
            b_pre,
            p_loaded=True,
            b_loaded=True,
        )

    # Freeze COMMANDED body-arm joints before closing so gravity torque stays intact
    b_q_wrap = limiter.q[body_arm.arm_key].copy()
    for _ in range(3):
        yield from emit(p_q_hold_cap, p_cap_hold, b_q_wrap, b_pre, p_loaded=True, b_loaded=True)

    b_close_seq = (
        pbs.interp_hand(b_pre, b_mid, 18)
        + pbs.interp_hand(b_mid, b_closed, 20)
        + pbs.interp_hand(b_closed, b_hold, 18)
        + [b_hold] * 10
    )
    for bh in b_close_seq:
        yield from emit(p_q_hold_cap, p_cap_hold, b_q_wrap, bh, p_loaded=True, b_loaded=True)

    # ── Phase 6: Bimanual steady hold, C-shaped loosened cap release & strictly upright single-hand body hold ──
    mark_stage("bimanual_hold", True)
    for _ in range(16):
        yield from emit(p_q_hold_cap, p_cap_hold, b_q_wrap, b_hold, p_loaded=True, b_loaded=True)

    if release_cap_after_body_grasp:
        mark_stage("cap_release", True)
        b_anchor = body_arm.grasp_point().copy()
        b_load_ff = np.array([0.0, 0.0, 0.0020], dtype=float)
        body_leveler = ContinuousVesselLeveler(body_rot, max_trim_deg=14.0, alpha=0.26, leak=0.996)
        b_hold_trim = body_trim.copy()
        p_rel_seq = (
            pbs.interp_hand(p_cap_hold, p_cap_closed, 10)
            + pbs.interp_hand(p_cap_closed, p_cap_open, 14)
            + pbs.interp_hand(p_cap_open, p_cap_release, 8)
            + [p_cap_release] * 4
        )
        w_take = 0.0
        for k, ph in enumerate(p_rel_seq):
            cf_now = xas.read_fingertip_forces(env, robots[pick_idx])
            cf_max = float(np.max(cf_now)) if cf_now is not None else 0.0
            u_step = float(np.clip((k + 1) / 7.0, 0.0, 1.0))
            u_force = float(np.clip(1.0 - cf_max / 13.0, 0.0, 1.0))
            w_take = max(w_take, max(u_step, u_force))
            if w_take <= 0.01:
                b_q_cmd = b_q_wrap
            else:
                _, tr_k = bottle_pose()
                body_leveler.alpha = 0.22 + 0.14 * w_take
                b_target_k = b_anchor + w_take * b_load_ff
                b_rot_k = body_leveler.target_rotation(tr_k)
                b_hold_trim = np.clip(
                    b_hold_trim + (0.16 + 0.06 * w_take) * stabilized_error(body_arm, b_target_k, b_rot_k),
                    -0.025,
                    0.045,
                )
                b_q_ik = ik_smooth(
                    body_arm,
                    b_target_k + b_hold_trim,
                    b_rot_k,
                    comp_pitch=False,
                    rot_weight=0.45,
                )
                b_q_cmd = (1.0 - w_take) * b_q_wrap + w_take * b_q_ik
            yield from emit(p_q_hold_cap, ph, b_q_cmd, b_hold, p_loaded=False, b_loaded=True)

        # Stage 6b: Smoothly lift cleared cap hand upward & outward in LIVE robot frame!
        b_anchor_held = b_anchor + b_load_ff
        body_leveler.alpha = 0.28
        p_rel0 = pick_arm.grasp_point().copy()
        p_clear = p_rel0 + pick_out * 0.055 * right_w - 0.010 * fwd_w + np.array([0.0, 0.0, 0.075], dtype=float)
        n_clear = 36
        p_clear_slerp = Slerp([0.0, 1.0], Rotation.concatenate([pick_arm.pose()[1], cap_rot]))
        for k in range(n_clear):
            u = scurve((k + 1) / n_clear, ramp=0.30)
            pp = p_rel0 + u * (p_clear - p_rel0)
            pr = p_clear_slerp(u)
            _, tr_k = bottle_pose()
            b_rot_k = body_leveler.target_rotation(tr_k)
            b_hold_trim = np.clip(
                b_hold_trim + 0.18 * stabilized_error(body_arm, b_anchor_held, b_rot_k), -0.025, 0.045
            )
            yield from emit(
                ik_smooth(pick_arm, pp, pr, q_pref=p_pref_q, null_gain=0.03, comp_pitch=False, rot_weight=0.42),
                p_cap_release,
                ik_smooth(
                    body_arm,
                    b_anchor_held + b_hold_trim,
                    b_rot_k,
                    comp_pitch=False,
                    rot_weight=0.45,
                ),
                b_hold,
                p_loaded=False,
                b_loaded=True,
            )

        # Final steady single-hand body hold verification (30 steps = 1.0 s)
        mark_stage("body_hold_verify", True)
        p_q_final = limiter.q[pick_arm.arm_key].copy()
        for _ in range(30):
            _, tr_k = bottle_pose()
            b_rot_k = body_leveler.target_rotation(tr_k)
            b_hold_trim = np.clip(
                b_hold_trim + 0.18 * stabilized_error(body_arm, b_anchor_held, b_rot_k), -0.025, 0.045
            )
            yield from emit(
                p_q_final,
                p_cap_release,
                ik_smooth(
                    body_arm,
                    b_anchor_held + b_hold_trim,
                    b_rot_k,
                    comp_pitch=False,
                    rot_weight=0.45,
                ),
                b_hold,
                p_loaded=False,
                b_loaded=True,
            )

    mark_stage("done", True)
