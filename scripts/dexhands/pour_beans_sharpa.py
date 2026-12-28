"""Scripted bimanual pour-beans expert for G1-D with Sharpa Wave / W01 SE dexterous hands
(61D fixed-base wholebody OR 66D-state / 63D-action mobile wholebody).

Designed for `g1d_pour_beans_plus` (rigid beans, arbitrary cup shapes from `cups.json` with 3D `cavity`/`body`
profiles). Supports:
- Phase -1 closed-loop mobile-base approach (`drive_session_to_base_pose`) with 2-stage desk-safe staging,
  concurrent lift-column clearance & `waist_pitch=0`, stall backoff recovery, and continuous `base_velocity`
  emission (63D action contract on every frame when `mobile_base_states` is active).
- Live post-approach robot-frame alignment (`world_to_robot_desk_xy` / `robot_desk_to_world_xy` / `side_grasp_world`):
  same-side arm assignment, approach/retract palm normals, mid-air meet plane, pour standoff, and landing orientation
  all align to the actual post-approach `(base_xy, base_yaw)`.
- Sharpa Wave W01 SE proximal-weighted grasp preloads (`MCP_FE kp=4.76`, `thumb CMC_FE kp=6.95` compensating compliant
  distal `PIP/DIP kp=0.9`), `TorsoStabilizer` for G1-D SysID compliant waist, `ContinuousVesselLeveler` during lift /
  meet / pour / landing, laterally-clear pour-arc standoff (`pour_arc_lip_target`), curved C-shape release before
  outward slide, and mandatory arm-torso / desk / distractor safety guards.

Usage (5090 Slurm via ofw-sim, or direct GPU):
    PYTHONPATH=.:XPolicyLab python scripts/datagen/collect.py \
        --task g1d_pour_beans_plus --plugin g1d_pour_beans_plus_sharpa_wave \
        --env-cfg g1d_shenzhen_lab_sharpa_w01_se_beans_mobile_wb --seed <seed> \
        --layout-ids 0 --output output/datagen/sharpa-mobile-smoke --device cuda:0 --device_id 0
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.dexhands import wb_control  # noqa: E402
from scripts.dexhands.wb_control import (  # noqa: E402
    ContinuousVesselLeveler,  # noqa: F401
    level_rotation,  # noqa: F401
)
from scripts.g1d import scripted_demo as sd  # noqa: E402
from scripts.objects import cup_profile  # noqa: E402

# Sharpa Wave left_hand_flange frame (mirrors in y on right_hand_flange):
# fingers along +z (knuckles 0.13 m, tips 0.23 m), palm surface at x = 0.025 m, thumb toward -y.
FINGERS = np.array([0.0, 0.0, 1.0])
PALM = np.array([1.0, 0.0, 0.0])
THUMB = np.array([0.0, -1.0, 0.0])
PALM_POINT = np.array([0.025, 0.0, 0.13])
PALM_CLEAR = -0.002  # m 2 mm flush palm preload for reliable lift across empty/tapered cups
PALM_APPROACH_RELIEF = 0.002  # m zero-shove relief offsetting PALM_CLEAR during approach on light 20 g cups

# 22D Sharpa Wave joint order:
# [0..4]   thumb:  CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP
# [5..8]   index:  MCP_FE, MCP_AA, PIP, DIP
# [9..12]  middle: MCP_FE, MCP_AA, PIP, DIP
# [13..16] ring:   MCP_FE, MCP_AA, PIP, DIP
# [17..21] pinky:  CMC, MCP_FE, MCP_AA, PIP, DIP
HAND_DIM = 22
THUMB_COUNT = 5
OPEN_POSE = np.zeros(HAND_DIM, dtype=float)
# C-shaped pre-grasp cradle for R_REF=0.040 m: thumb already opposed (CMC_FE=1.12) and 4 fingers pre-curved
# into a natural C-arc with +16 mm (thumb) / +22 mm (fingers) swept corridor clearance when sliding onto the cup.
PRESHAPE_POSE = np.r_[
    [1.12, -0.34, -0.45, -0.26, 0.21],
    [0.28, 0.0, 0.45, 0.28] * 3,
    [0.0, 0.28, 0.0, 0.45, 0.28],
]
# FK-calibrated cylindrical power-wrap for R_REF=0.040 m: thumb CMC_FE opposes around the cup while MCP_FE/IP stay
# gently curved so the thumb's inner pad (elastomer medial face, dot=+0.80..0.88) presses flush against the cup wall
# instead of poking with the fingertip; 4 fingers wrap opposite with ~8 mm uniform preload.
CLOSED_BASE = np.r_[
    [1.48, -0.22, 0.10, 0.34, 0.48],
    [0.70, 0.0, 0.87, 0.57] * 3,
    [0.0, 0.70, 0.0, 0.87, 0.57],
]
R_REF = 0.040  # m reference cup radius for CLOSED_BASE

# Canonical robot root in desk-canonical coordinates (env_cfg/robot/g1d*_sharpa_wave*.yml default_root_pos[:2])
DEFAULT_ROOT_Y = -0.73

# Wholebody posture & motion parameters
WAIST_PITCH_GRASP = 0.25  # rad forward pitch so both hands reach desk cups cleanly
WAIST_PITCH_POUR = 0.16  # rad upright torso pitch during pour so both arms reach MEET_X cleanly
LIFT_TABLE_REF = 0.75  # m tabletop height corresponding to lift = 0.0 m
LIFT_UP = 0.12  # m column raise after grasping both cups (avoids arm-only lift slip)
SLIDE = 0.050  # m compact horizontal approach/retreat (avoids nearby distractors & reach edge)
APPROACH_NEAR = 0.020  # m final calm lateral glide onto cup axis before finger closure
RETRACT_SLIDE = 0.065  # m outward C-shape clearance after release before opening flat & lifting
HOVER = 0.14  # m vertical hover above approach point (clears distractors)

# Mid-air pour geometry (in robot-desk canonical frame; transformed live by (base_xy, base_yaw)!)
MEET_X = 0.015  # m target cup offset from robot centreline (keeps pouring arm well within wrist-roll range)
MEET_Y = -0.41  # m canonical meet plane (preserved for baseline / backward-compat tests)
MEET_Y_OPT = -0.35  # m forward meet plane giving 0.0 mm URDF IK error & >=16 deg wrist_roll margin through 115 deg
POUR_INWARD_YAW = np.deg2rad(30.0)  # yaw source hand inward at meet to align forearm with wrist-roll axis
POUR_INWARD_YAW_OPT = np.deg2rad(36.0)  # inward forearm alignment keeping |wrist_roll| <= 1.70 rad across full pour
TGT_INWARD_YAW = np.deg2rad(30.0)  # yaw target hand inward at meet so wrist stays off limits near MEET_X
TGT_INWARD_YAW_OPT = np.deg2rad(32.0)  # ergonomic target hand inward yaw matching MEET_Y_OPT
TGT_AIR_DROP_OPT = 0.030  # m gentle target cup lower at meet for generous overhead source-cup pour headroom
LIP_CLEAR = 0.042  # m source lip height above target rim during pour (low enough for tight bean stream, zero rim graze)
BODY_CLEAR = 0.042  # m minimum vertical clearance of ENTIRE source cup cylinder above target rim at EVERY tilt angle
LIP_NEAR_FRAC = 0.0  # canonical reference (active pour applies bounded pullback proportional to tgt r_mouth)
LATERAL_STANDOFF_XY = 0.030  # m gentle standoff along -pour_dir at theta=0 before tilting (glides to center by 35 deg)
LATERAL_BLEND_DEG = 35.0  # deg tilt angle by which source lip glides smoothly over target mouth (before beans exit)
RETURN_LIFT = 0.042  # m extra vertical lift while un-tilting source cup after pour (prevents return rim touch)
CARRY_SPEED = 0.005  # m per action (0.15 m/s at 30 Hz)
CARRY_SPEED_OPT = 0.007  # m per action (~0.21 m/s; trims idle 600 Hz PhysX frames while staying strictly < 0.78 rad/s)
HAND_VMAX_OPT = 3.60  # rad/s crisp finger open/close (0.12 rad/step < 0.1498 real limit)
DRY_RATE_OPT = 0.024  # rad/action crisp dry tilt before beans reach rim
RETURN_RATE_OPT = 0.030  # rad/action crisp upright return after pour
ARM_NULL_MASK = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)

# On-table and mid-air hold preloads: gentle on-table wrap avoids tipping/popping light 20 g cups on the desk,
# then mid-air hold locks both cups once clear of the table.
CLOSED_EXTRA = dict(extra_pip=0.08, extra_dip=0.10, extra_thumb=0.14, extra_mcp=0.02)
TGT_HOLD_EXTRA = dict(extra_pip=0.30, extra_dip=0.34, extra_thumb=0.22, extra_mcp=0.06)
SRC_HOLD_EXTRA = dict(extra_pip=0.38, extra_dip=0.42, extra_thumb=0.26, extra_mcp=0.08)

# Sharpa Wave W01 SE proximal-weighted preloads: distal PIP/DIP/thumb_IP are compliant (kp=0.9) while proximal
# MCP_FE (kp=4.76) and thumb CMC_FE (kp=6.95) / MCP_FE (kp=4.76) carry grip force during heavy-cup pour roll.
W01_SE_CLOSED_EXTRA = dict(extra_pip=0.06, extra_dip=0.08, extra_thumb=0.22, extra_mcp=0.04)
W01_SE_TGT_HOLD_EXTRA = dict(extra_pip=0.32, extra_dip=0.36, extra_thumb=0.30, extra_mcp=0.10)
W01_SE_SRC_HOLD_EXTRA = dict(extra_pip=0.40, extra_dip=0.44, extra_thumb=0.34, extra_mcp=0.14)

# Original v23 baseline extras (kept for OFW_EXPERT_MODE=baseline A/B comparison)
BASELINE_CLOSED_EXTRA = dict(extra_pip=0.12, extra_dip=0.14, extra_thumb=0.06, extra_mcp=0.0)
BASELINE_TGT_HOLD_EXTRA = dict(extra_pip=0.30, extra_dip=0.34, extra_thumb=0.16, extra_mcp=0.05)
BASELINE_SRC_HOLD_EXTRA = dict(extra_pip=0.34, extra_dip=0.38, extra_thumb=0.18, extra_mcp=0.06)

HOLD_RAMP_STEPS = 25
MEET_SETTLE_MAX = 30
GENTLE_SETTLE = 6
RELEASE_RADIUS_PAD = 0.008  # m wider curved C-shape radius on release so fingertips never clip cup wall

# Pour tilt control (pure wrist roll about forearm axis)
DRY_TILT = np.deg2rad(32.0)
DRY_RATE = 0.018  # rad/action before beans approach rim
POUR_RATE = 0.007  # rad/action during active pour (steady stream, fewer surge spills)
RETURN_RATE = 0.022  # rad/action returning upright
MAX_TILT = np.deg2rad(122.0)  # max commanded delta roll (empties tall cups completely)
MAX_CUP_TILT = np.deg2rad(125.0)  # stop increasing theta once actual cup tilt reaches this angle
POUR_DONE_SHARE = 0.985  # stop pouring once this share of beans has left source cup
STALL_MAX = 45  # actions without new beans leaving source at max tilt before returning
LIP_GAIN = 0.14  # closed-loop lateral lip steering gain (tracks in-hand slip over target mouth)
LIP_GAIN_Z = 0.16  # faster vertical sag recovery so heavy cup sag does not eat rim clearance
LIP_SLACK = 0.065  # m max closed-loop lateral lip correction
LIP_SLACK_Z = 0.050  # m max closed-loop upward lip correction
HANDOVER_STEPS = 20  # smooth blend from meet pose into pour_target(theta)

# Torso-stabilized critically damped IK gains
IK_GAIN_MOVE = 0.78
IK_GAIN_POUR = 0.84

# Real-speed safety limits (protects 5 N·m wrist torque limit with 1.33 kg Sharpa hand; zero motion violations)
FPS = 30.0
ARM_VMAX_LOADED = 0.78  # rad/s while holding cup (< 0.80 rad/s motion audit threshold)
ARM_VMAX_EMPTY = 0.78  # rad/s while empty-handed (< 0.80 rad/s motion audit threshold)
HAND_VMAX = 3.00  # rad/s finger curl/open
WAIST_VMAX = 0.35  # rad/s
LIFT_VMAX = 0.075  # m/s (< REAL_LIFT_VMAX = 0.0765 m/s per CONTRACT.md / motion.py)
WAIST_LIMITS = np.array([[-2.65, 2.65], [-0.043, 1.00]], dtype=float)
LIFT_LIMITS = np.array([[0.002, 0.418]], dtype=float)  # strictly inside real [0.0, 0.42] m lift limits
JOINT_MARGIN = 0.052  # rad margin from soft arm joint limits (> 0.05 rad motion audit threshold)


def cylinder_envelope(centre, radius, half_h, n_ring=16, n_z=2):
    """`n_z * n_ring` sample points around a cup's cylindrical wall from `-half_h` to `+half_h`."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    ring_xy = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    zs = np.linspace(-float(half_h), float(half_h), max(2, int(n_z)))
    return np.asarray(centre, dtype=float) + np.vstack(
        [np.column_stack([ring_xy, np.full(n_ring, float(z))]) for z in zs]
    )


def robot_desk_to_world_xy(
    local_xy,
    base_world_xy,
    base_yaw: float,
    *,
    ref_root_y: float = DEFAULT_ROOT_Y,
) -> np.ndarray:
    """Transform a robot-desk-canonical XY (robot at `[0, ref_root_y]` facing `+Y`) into live world XY."""
    lx, ly = float(local_xy[0]), float(local_xy[1]) - float(ref_root_y)
    bx_w, by_w = float(base_world_xy[0]), float(base_world_xy[1])
    c, s = math.cos(float(base_yaw)), math.sin(float(base_yaw))
    return np.array([bx_w + c * lx - s * ly, by_w + s * lx + c * ly], dtype=np.float64)


def read_base_world_pose(
    env,
    body_rb,
    art,
    origin: np.ndarray,
    *,
    ref_root_xy: tuple[float, float] = (0.0, DEFAULT_ROOT_Y),
) -> tuple[np.ndarray, float]:
    """Read live robot base `(world_xy, base_yaw_rad)` from `AGV_link` + `body_state['base_pose']`."""
    return wb_control.read_base_world_pose(env, body_rb, art, origin, ref_root_xy=ref_root_xy)


def side_grasp(out, radius):
    """Hand rotation (fingers +y, palm inward -out*x, thumb +z) and ee-frame cup-axis grasp point."""
    mirror = np.array([1.0, -1.0, 1.0]) if out > 0 else np.ones(3)
    fingers = FINGERS * mirror
    palm = PALM * mirror
    thumb = THUMB * mirror
    point = PALM_POINT * mirror
    world = np.array([[0.0, 1.0, 0.0], [-out, 0.0, 0.0], [0.0, 0.0, 1.0]]).T
    rot = Rotation.from_matrix(world @ np.c_[fingers, palm, thumb].T)
    reach = point + (float(radius) + PALM_CLEAR) * palm
    return rot, reach


def side_grasp_world(out: float, radius: float, base_yaw: float = 0.0) -> tuple[Rotation, np.ndarray, np.ndarray]:
    """Robot-yaw-aligned `(hand_rot_world, ee_reach, palm_in_world)` for arbitrary mobile base heading `base_yaw`."""
    rot_canon, reach = side_grasp(out, radius)
    r_base = Rotation.from_euler("z", float(base_yaw))
    palm_in = r_base.apply(np.array([-float(out), 0.0, 0.0], dtype=float))
    return r_base * rot_canon, reach, palm_in


def clear_park_q(out_sign: float) -> np.ndarray:
    """Table-clearing intermediate arm joint pose between relaxed side stand (`init_joint_pos`) and desk hover.

    `out_sign` is -1.0 for the left arm (`-X` outward) and +1.0 for the right arm (`+X` outward).
    """
    s = -float(np.sign(out_sign))  # +1 for left arm, -1 for right arm
    return np.array([0.55, s * 0.30, s * 0.90, -0.15, 0.0, 0.0, 0.0], dtype=float)


def elbow_out_pref_q(out_sign: float) -> np.ndarray:
    """Preferred nullspace posture gently abducting the elbow outward to eliminate `elbow_torso` proximity."""
    s = -float(np.sign(out_sign))  # +1 for left arm, -1 for right arm
    return np.array([0.05, s * 0.35, s * 0.20, -0.55, 0.0, 0.0, 0.0], dtype=float)


def is_w01_se_robot(robots) -> bool:
    """True when any target robot is configured with the Sharpa Wave W01 SE model."""
    for rb in robots or ():
        for attr in ("robot_name", "asset_name"):
            val = str(getattr(rb, attr, "") or "").lower()
            if "w01_se" in val:
                return True
    return False


def select_grasp_extras(
    *,
    is_w01_se: bool = False,
    expert_mode: str = "optimized",
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Return `(closed_extra, src_hold_extra, tgt_hold_extra)` tuned for hand stiffness & expert mode."""
    if str(expert_mode).lower() == "baseline":
        return dict(BASELINE_CLOSED_EXTRA), dict(BASELINE_SRC_HOLD_EXTRA), dict(BASELINE_TGT_HOLD_EXTRA)
    if is_w01_se:
        return dict(W01_SE_CLOSED_EXTRA), dict(W01_SE_SRC_HOLD_EXTRA), dict(W01_SE_TGT_HOLD_EXTRA)
    return dict(CLOSED_EXTRA), dict(SRC_HOLD_EXTRA), dict(TGT_HOLD_EXTRA)


def adapted_preshape_pose(radius, limits=None):
    """Radius-adapted C-shaped pre-grasp cradle formed before approaching the cup.
    Thumb is already opposed (CMC_FE ~ 1.05..1.27) and all 4 fingers are pre-curved into a matching C-arc
    with >= +11..22 mm swept corridor clearance along +PALM so the hand slides cleanly around the cup before closing."""
    if np.ndim(radius) == 0:
        r_t = r_i = r_m = r_r = r_p = float(radius)
    else:
        r_t, r_i, r_m, r_r, r_p = [float(x) for x in radius]

    def _f(r):
        dr = float(np.clip(r - R_REF, -0.018, 0.020))
        mcp = float(np.clip(0.28 - 8.0 * dr, 0.12, 0.45))
        pip = float(np.clip(0.45 - 6.0 * dr, 0.30, 0.60))
        return mcp, pip, 0.28

    dr_t = float(np.clip(r_t - R_REF, -0.018, 0.020))
    t_cmc_fe = float(np.clip(1.12 - 12.0 * dr_t, 0.72, 1.28))
    t_mcp_aa = float(np.clip(-0.26 - 18.0 * dr_t, -0.34, 0.12))
    t_ip = float(np.clip(0.21 - 2.0 * dr_t, 0.18, 0.24))
    i_m, i_p, i_d = _f(r_i)
    m_m, m_p, m_d = _f(r_m)
    r_m2, r_p2, r_d = _f(r_r)
    p_m, p_p, p_d = _f(r_p)
    pose = np.r_[
        [t_cmc_fe, -0.34, -0.45, t_mcp_aa, t_ip],
        [i_m, 0.0, i_p, i_d],
        [m_m, 0.0, m_p, m_d],
        [r_m2, 0.0, r_p2, r_d],
        [0.0, p_m, 0.0, p_p, p_d],
    ]
    if limits is not None:
        lo, hi = np.asarray(limits, dtype=float).T
        pose = np.clip(pose, lo + 1e-4, hi - 1e-4)
    return pose


def adapted_closed_pose(radius, limits=None, extra_pip=0.0, extra_dip=0.0, extra_thumb=0.0, extra_mcp=0.0):
    """FK-calibrated radius-adapted 22D Sharpa Wave wrap pose (~6-10 mm uniform preload across r=0.028..0.055 m).
    `radius` may be a scalar or a 5-tuple (thumb, index, middle, ring, pinky) so tapered cups get per-finger contact.
    Extra PIP/DIP curl hooks the middle & distal phalanges around the +x side opposite the palm so the cup is cradled
    securely underneath when rolled 90-125 deg during pouring."""
    if np.ndim(radius) == 0:
        r_t = r_i = r_m = r_r = r_p = float(radius)
    else:
        r_t, r_i, r_m, r_r, r_p = [float(x) for x in radius]

    def _f(r):
        dr = float(np.clip(r - R_REF, -0.018, 0.020))
        mcp = float(np.clip(0.70 - 13.0 * dr + extra_mcp, 0.50, 1.15))
        pip = float(np.clip(0.87 - 13.0 * dr + extra_pip, 0.66, 1.70))
        dip = float(np.clip(0.57 - 9.0 * dr + extra_dip, 0.40, 1.40))
        return mcp, pip, dip

    dr_t = float(np.clip(r_t - R_REF, -0.018, 0.020))
    t_cmc_fe = float(np.clip(1.48 - 4.0 * dr_t + 0.18 * extra_thumb, 1.32, 1.62))
    t_cmc_aa = float(np.clip(-0.22 - 14.0 * dr_t + 0.35 * extra_thumb, -0.34, 0.34))
    t_mcp_fe = float(np.clip(0.10 + 0.55 * extra_thumb, -0.20, 0.55))
    t_mcp_aa = 0.34
    t_ip = float(np.clip(0.48 - 14.0 * dr_t + 0.65 * extra_thumb, 0.15, 0.95))
    i_m, i_p, i_d = _f(r_i)
    m_m, m_p, m_d = _f(r_m)
    r_m2, r_p2, r_d = _f(r_r)
    p_m, p_p, p_d = _f(r_p)
    pose = np.r_[
        [t_cmc_fe, t_cmc_aa, t_mcp_fe, t_mcp_aa, t_ip],
        [i_m, 0.0, i_p, i_d],
        [m_m, 0.0, m_p, m_d],
        [r_m2, 0.0, r_p2, r_d],
        [0.0, p_m, 0.0, p_p, p_d],
    ]
    if limits is not None:
        lo, hi = np.asarray(limits, dtype=float).T
        pose = np.clip(pose, lo + 1e-4, hi - 1e-4)
    return pose


def clip_hand(pose, limits=None):
    from scripts.dexhands import human_limits as _hl

    if limits is None:
        arr = np.asarray(pose, dtype=float).reshape(HAND_DIM)
        return _hl.clip_hand_human(arr)
    lim = np.asarray(limits, dtype=float)
    arr = np.asarray(pose, dtype=float).reshape(lim.shape[0])
    eff = _hl.intersect_hand_limits(lim, margin=1e-4)
    return np.clip(arr, eff[:, 0], eff[:, 1])


def smoothstep(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def quintic(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def cup_grip_params(cavity, scale):
    """Compute (grip_up, r_grip, r_mouth, r_rim, height) in meters from a cup's 3D cavity/body profile."""
    bottom = float(cavity["bottom"]) * scale
    top = float(cavity["top"]) * scale
    height = top - bottom
    # Keep thumb below rim on 9-10 cm short cups while keeping pinky clear of the desk.
    hi_grip = max(0.044, min(0.078, height - 0.025))
    grip_up = float(np.clip(0.48 * height, 0.044, hi_grip))
    if height < 0.069:
        grip_up = max(0.038, height - 0.014)
    z_local = float(cavity["bottom"]) + grip_up / scale
    r_grip = float(np.interp(z_local, cavity["body"]["z"], cavity["body"]["r"]) * scale)
    r_mouth = float(cavity["r"][-1] * scale)
    r_rim = float(cavity["body"]["r"][-1] * scale)
    return grip_up, r_grip, r_mouth, r_rim, height


def finger_radii(cavity, scale, grip_up):
    """Per-finger cup body radii (thumb, index, middle, ring, pinky) in meters for tapered-cup wrapping."""
    height = (float(cavity["top"]) - float(cavity["bottom"])) * scale
    offsets = (0.024, 0.018, 0.0, -0.018, -0.030)
    radii = []
    for dz in offsets:
        h_f = float(np.clip(grip_up + dz, 0.005, max(0.006, height - 0.005)))
        z_local = float(cavity["bottom"]) + h_f / scale
        radii.append(float(np.interp(z_local, cavity["body"]["z"], cavity["body"]["r"]) * scale))
    return tuple(radii)


def compute_waist_grasp_pitch(table_z, far_y):
    """Adaptive torso forward pitch for grasping cups across low/far tables (un-pitched during Phase 2 lift)."""
    low_dz = max(0.0, LIFT_TABLE_REF - float(table_z))
    high_dz = max(0.0, float(table_z) - LIFT_TABLE_REF)
    pitch_extra = float(np.clip(2.8 * low_dz - 1.0 * high_dz + 1.4 * max(0.0, float(far_y)), -0.10, 0.55))
    return WAIST_PITCH_GRASP + pitch_extra


def pour_arc_lip_target(
    theta: float,
    mouth_xy: np.ndarray,
    mouth_z: float,
    side: float,
    pour_dir: np.ndarray,
    rot: Rotation,
    corners_c: np.ndarray,
    lip_c: np.ndarray,
    tgt_r_rim: float,
    src_r_max: float,
    tgt_r_mouth: float,
    *,
    extra_z: float = 0.0,
    base_yaw: float = 0.0,
    use_standoff: bool = True,
) -> np.ndarray:
    """Compute smooth, collision-free source lip target `(x, y, z)` along the pour tilt sweep `theta`.

    Uses the EXACT smooth global lowest point (`low_all = rot.apply(corners_c - lip_c)[:, 2].min()`) across the
    entire source cup cylinder so `req_z = max(LIP_CLEAR, BODY_CLEAR - low_all)` is C1-continuous with zero
    boolean jump discontinuities AND guarantees every point of the source cup stays strictly `>= BODY_CLEAR` above
    `mouth_z` at every tilt angle `0..125 deg`. When `use_standoff=True`, also adds a gentle `LATERAL_STANDOFF_XY`
    standoff along `-pour_dir` at `theta=0` that glides smoothly to centered bean-stream aim by `LATERAL_BLEND_DEG`.
    """
    del side, tgt_r_rim, src_r_max, base_yaw
    mouth_xy = np.asarray(mouth_xy, dtype=float)[:2]
    pour_dir_xy = np.asarray(pour_dir, dtype=float)[:2]
    pullback = min(0.008, 0.22 * float(tgt_r_mouth)) if use_standoff else (LIP_NEAR_FRAC * float(tgt_r_mouth))

    if use_standoff:
        u_lat = smoothstep(float(theta) / np.deg2rad(LATERAL_BLEND_DEG))
        lat_off = (1.0 - u_lat) * LATERAL_STANDOFF_XY + u_lat * pullback
        lip_xy = mouth_xy - lat_off * pour_dir_xy
    else:
        lip_xy = mouth_xy - pullback * pour_dir_xy

    low_all = float(rot.apply(corners_c - lip_c)[:, 2].min())
    req_z = max(LIP_CLEAR, BODY_CLEAR - low_all)
    return np.r_[lip_xy, float(mouth_z) + req_z + float(extra_z)]


class TorsoStabilizer(wb_control.TorsoStabilizer):
    """Sharpa pour-beans torso stabilizer (defaults to yaw-only compensation)."""

    def __init__(self, env, body_rb, arm_key_obj):
        super().__init__(env, body_rb, arm_key_obj, default_compensate_pitch=False)


def damped_ik(
    arm,
    point: np.ndarray,
    rot_t: Rotation,
    *,
    stabilizer: TorsoStabilizer | None = None,
    waist_cmd: np.ndarray | None = None,
    gain: float = IK_GAIN_MOVE,
    compensate_pitch: bool = False,
    q_pref: np.ndarray | None = None,
    null_gain: float = 0.0,
    null_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Torso-stabilized, critically damped IK step with optional fast nullspace posture guidance."""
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
        rot_weight=0.3,
        null_mask=null_mask,
        require_physx_view=True,
    )


class HandArm(sd.Arm):
    """sd.Arm with a custom ee-frame grasp point (cup axis offset along Sharpa palm normal)."""

    def __init__(self, env, robot, reach):
        super().__init__(env, robot)
        self.REACH = np.asarray(reach, dtype=float)
        self.hand_limits = robot.hand_limits() if hasattr(robot, "hand_limits") else None


class WholeBodyLimiter:
    """Synchronized real-speed rate limiter for 61D fixed-base or 63D-action mobile Sharpa Wave commands."""

    def __init__(self, arms, init_q, init_h, init_waist, init_lift, arm_limits, *, emit_base_velocity=False):
        self.arms = arms
        self.q = {k: np.asarray(v, dtype=float).copy() for k, v in init_q.items()}
        self.h = {k: np.asarray(v, dtype=float).copy() for k, v in init_h.items()}
        self.waist = np.clip(np.asarray(init_waist, dtype=float).copy(), WAIST_LIMITS[:, 0], WAIST_LIMITS[:, 1])
        self.lift = np.clip(np.asarray(init_lift, dtype=float).reshape(1).copy(), LIFT_LIMITS[:, 0], LIFT_LIMITS[:, 1])
        from scripts.dexhands import human_limits as _hl

        arm_by_key = {a.arm_key: a for a in arms}
        self.hw_arm_lim = {
            k: np.column_stack([lim[:, 0] + JOINT_MARGIN, lim[:, 1] - JOINT_MARGIN]) for k, lim in arm_limits.items()
        }
        self.arm_lim = {
            k: _hl.intersect_arm_limits(
                lim,
                joint_names=_hl.arm_joint_names_from_arm(arm_by_key.get(k)),
                arm_key=k,
                margin=JOINT_MARGIN,
            )
            for k, lim in arm_limits.items()
        }
        self.hand_lim = {
            a.grip_key: (_hl.intersect_hand_limits(a.hand_limits) if a.hand_limits is not None else None) for a in arms
        }
        self.emit_base_velocity = bool(emit_base_velocity)
        self.dq_loaded = ARM_VMAX_LOADED / FPS
        self.dq_empty = ARM_VMAX_EMPTY / FPS
        self.dh_max = HAND_VMAX / FPS
        self.dw_max = WAIST_VMAX / FPS
        self.dl_max = LIFT_VMAX / FPS

    def step(self, cmd, loaded=None, base_vel=None):
        """Yield n >= 1 rate-limited synchronized actions reaching `cmd`."""
        from scripts.dexhands import human_limits as _hl

        loaded = loaded or {}
        ratios = [1.0]
        q_tgt, h_tgt = {}, {}
        for a in self.arms:
            if a.arm_key in cmd:
                q = np.clip(np.asarray(cmd[a.arm_key], dtype=float), *self.arm_lim[a.arm_key].T)
                q = _hl.project_arm_clear_of_torso(q, arm_key=a.arm_key, lim=self.arm_lim[a.arm_key])
                q_tgt[a.arm_key] = q
                cap = self.dq_loaded if loaded.get(a.arm_key, True) else self.dq_empty
                ratios.append(float(np.abs(q - self.q[a.arm_key]).max()) / cap)
            if a.grip_key in cmd:
                h = clip_hand(cmd[a.grip_key], self.hand_lim[a.grip_key])
                h_tgt[a.grip_key] = h
                ratios.append(float(np.abs(h - self.h[a.grip_key]).max()) / self.dh_max)
        w_tgt = np.clip(
            np.asarray(cmd.get("waist_joint_state", self.waist), dtype=float),
            WAIST_LIMITS[:, 0],
            WAIST_LIMITS[:, 1],
        )
        l_tgt = np.clip(
            np.asarray(cmd.get("lift_joint_state", self.lift), dtype=float).reshape(1),
            LIFT_LIMITS[:, 0],
            LIFT_LIMITS[:, 1],
        )
        ratios.append(float(np.abs(w_tgt - self.waist).max()) / self.dw_max)
        ratios.append(float(np.abs(l_tgt - self.lift).max()) / self.dl_max)

        want_bv = self.emit_base_velocity or (base_vel is not None) or ("base_velocity" in cmd)
        bv = base_vel if base_vel is not None else cmd.get("base_velocity", (0.0, 0.0))
        bv_list = [float(bv[0]), float(bv[1])]

        n = max(1, int(math.ceil(max(ratios) - 1e-9)))
        q0 = {k: self.q[k].copy() for k in q_tgt}
        h0 = {k: self.h[k].copy() for k in h_tgt}
        w0, l0 = self.waist.copy(), self.lift.copy()
        for k in range(1, n + 1):
            frac = k / n
            out = {}
            for a in self.arms:
                if a.arm_key in q_tgt:
                    # Clamp intermediate substeps to hardware margin so an initial spawn outside
                    # human bounds glides smoothly into self.arm_lim (reached at frac == 1.0) without jumping.
                    sub_lim = self.arm_lim[a.arm_key] if k == n else self.hw_arm_lim[a.arm_key]
                    self.q[a.arm_key] = np.clip(
                        q0[a.arm_key] + (q_tgt[a.arm_key] - q0[a.arm_key]) * frac,
                        *sub_lim.T,
                    )
                out[a.arm_key] = self.q[a.arm_key].copy()
                if a.grip_key in h_tgt:
                    self.h[a.grip_key] = clip_hand(
                        h0[a.grip_key] + (h_tgt[a.grip_key] - h0[a.grip_key]) * frac,
                        self.hand_lim[a.grip_key],
                    )
                out[a.grip_key] = self.h[a.grip_key].tolist()
            self.waist = np.clip(w0 + (w_tgt - w0) * frac, WAIST_LIMITS[:, 0], WAIST_LIMITS[:, 1])
            self.lift = np.clip(l0 + (l_tgt - l0) * frac, LIFT_LIMITS[:, 0], LIFT_LIMITS[:, 1])
            out["waist_joint_state"] = self.waist.tolist()
            out["lift_joint_state"] = self.lift.tolist()
            if want_bv:
                out["base_velocity"] = list(bv_list)
            yield out


def interp_hand(h0, h1, n):
    h0 = np.asarray(h0, dtype=float)
    h1 = np.asarray(h1, dtype=float)
    return [h0 + (h1 - h0) * smoothstep(i / n) for i in range(1, n + 1)]


def carry_steps(a, b, min_steps=16, speed=CARRY_SPEED):
    return max(int(math.ceil(float(np.linalg.norm(np.asarray(b) - np.asarray(a))) / float(speed))), min_steps)


def _scene_obstacle_aabbs(lm, table_z: float, *, include_cups: bool = False) -> list[dict[str, Any]]:
    """Collect labeled AABBs of scene distractors (and optionally task cups) for clearance guards."""
    obs: list[dict[str, Any]] = []
    labels = list(lm.get_labels_by_prefix(0, "distractor_")) if hasattr(lm, "get_labels_by_prefix") else []
    if include_cups:
        labels = ["source_cup", "target_cup", *labels]
    for label in labels:
        try:
            obj = lm.get_scene_object(0, lm.get_instance_name(0, label))
            pos, _ = lm.get_instance_pose(0, label=label)
            p = sd.as_np(pos)
            icfg = getattr(obj, "instance_config", None) or {}
            scale = float(np.asarray(getattr(obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
            if "cavity" in icfg:
                cav = icfg["cavity"]
                r = float(max(cav["body"]["r"])) * scale
                z_lo = float(p[2]) + float(cav["bottom"]) * scale
                z_hi = float(p[2]) + float(cav["top"]) * scale
                obs.append({"label": label, "min": [p[0] - r, p[1] - r, z_lo], "max": [p[0] + r, p[1] + r, z_hi]})
            else:
                size = np.asarray((icfg.get("physics") or {}).get("size", [0.08, 0.08, 0.10]), dtype=float)
                half = 0.5 * size
                z_lo = max(float(table_z), float(p[2] - half[2]))
                obs.append(
                    {
                        "label": label,
                        "min": [float(p[0] - half[0]), float(p[1] - half[1]), z_lo],
                        "max": [float(p[0] + half[0]), float(p[1] + half[1]), float(p[2] + half[2])],
                    }
                )
        except Exception:
            continue
    return obs


def _desk_front_geometry(
    layout: dict | None,
    base_xy: np.ndarray,
    base_yaw: float,
    cup_world_xys: list[np.ndarray],
) -> tuple[float, float]:
    """Estimate `(desk_front_fwd_m, desk_yaw_rad)` in the robot's current AGV frame for desk-clearance clamping."""
    from scripts.dexhands import x_anything_sharpa as xas

    room = (layout or {}).get("Room") or {}
    room_ori = room.get("default_ori")
    desk_world_yaw = 0.0
    if isinstance(room_ori, list | tuple) and len(room_ori) == 4:
        r_room = sd.from_wxyz(np.asarray(room_ori, dtype=float))
        desk_world_yaw = float(r_room.as_euler("xyz")[2])
    desk_yaw_rad = float(xas._wrap_angle(desk_world_yaw - float(base_yaw)))
    # In canonical scene frame desk front edge sits near y=-0.60 (0.13 m ahead of DEFAULT_ROOT_Y=-0.73).
    # Infer forward distance conservatively from closest cup's robot-local y minus 0.16 m (bounded to [0.10, 0.35]).
    local_ys = [
        float(xas.world_to_robot_desk_xy(xy, base_xy, base_yaw, ref_root_y=DEFAULT_ROOT_Y)[1]) for xy in cup_world_xys
    ]
    min_fwd = (min(local_ys) - DEFAULT_ROOT_Y) if local_ys else 0.34
    desk_front_fwd_m = float(np.clip(min_fwd - 0.16, 0.10, 0.30))
    return desk_front_fwd_m, desk_yaw_rad


def clamp_pour_posture_for_desk_clearance(
    waist_grasp: np.ndarray,
    lift_grasp: np.ndarray,
    waist_pour: np.ndarray,
    lift_pour: np.ndarray,
    *,
    base_xy: np.ndarray,
    base_yaw: float,
    table_z: float,
    obstacles: list[dict[str, Any]] | None = None,
    desk_front_fwd_m: float = 0.15,
    desk_yaw_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Clamp `(waist_grasp, lift_grasp)` via `affordance_dexhand.clamp_posture_for_desk_clearance` (Rule 3)."""
    from scripts.g1d import affordance_dexhand as ad

    p0 = ad.WholeBodyPosture(
        waist_grasp=np.asarray(waist_grasp, dtype=np.float64),
        lift_grasp=np.asarray(lift_grasp, dtype=np.float64).reshape(1),
        waist_lift=np.asarray(waist_pour, dtype=np.float64),
        lift_up=np.asarray(lift_pour, dtype=np.float64).reshape(1),
        use_column_lift=True,
    )
    p1 = ad.clamp_posture_for_desk_clearance(
        p0,
        base_xy,
        float(base_yaw),
        float(table_z),
        obstacles or [],
        desk_front_fwd_m=float(desk_front_fwd_m),
        desk_yaw_rad=float(desk_yaw_rad),
    )
    clamped = not (
        np.allclose(p1.waist_grasp, p0.waist_grasp, atol=1e-4) and np.allclose(p1.lift_grasp, p0.lift_grasp, atol=1e-4)
    )
    lift_pour_hi = max(float(lift_pour[0]), float(p1.lift_grasp[0]) + LIFT_UP)
    new_lift_pour = np.array([float(np.clip(lift_pour_hi, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))])
    new_waist_pour = np.array([float(waist_pour[0]), min(float(waist_pour[1]), float(p1.waist_grasp[1]))], dtype=float)
    return (
        np.asarray(p1.waist_grasp, dtype=float),
        np.asarray(p1.lift_grasp, dtype=float).reshape(1),
        new_waist_pour,
        new_lift_pour,
        clamped,
    )


def _try_build_reach(arm):
    """Build `sd.Reach(arm)` for exact URDF FK self-collision & environment checks, or None in stub envs."""
    try:
        return sd.Reach(arm)
    except Exception:
        return None


def _check_arm_safety(
    reach,
    q: np.ndarray,
    hand_side: str,
    table_z: float,
    obstacles: list[dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    """Run Rule 2 (`check_arm_torso_self_collision`) + Rule 3 (`check_arm_environment_clearance`)."""
    if reach is None:
        return True, "reach_unavailable"
    from scripts.g1d import affordance_dexhand as ad

    ok_sc, _, reason_sc = ad.check_arm_torso_self_collision(reach, q, hand_side, cross_body_guard=True)
    if not ok_sc:
        return False, reason_sc
    ok_env, _, reason_env = ad.check_arm_environment_clearance(reach, q, table_z, obstacles or [])
    if not ok_env:
        return False, reason_env
    return True, "ok"


def sharpa_pour_actions(
    env,
    fluid_label: str = "beans",
    place: bool = True,
    *,
    state: dict[str, Any] | None = None,
    expert_mode: str | None = None,
):
    """Yield 61D fixed-base or 63D-action mobile wholebody actions for G1-D Sharpa Wave / W01 SE pouring all of
    `fluid_label` from `source_cup` into `target_cup`. `place=False` stops with both cups held up upright after the
    pour and returns the last command (`{"q", "h", "waist", "lift"}`) for the caller to set them down."""
    from scripts.datagen import dexhand_policy
    from scripts.dexhands import x_anything_sharpa as xas

    mode = str(expert_mode or dexhand_policy.resolve_expert_mode()).lower()
    use_opt = mode != "baseline"

    lm = env.scene_manager.layout_manager
    layout = (lm.saved_layouts[0] or {}) if getattr(lm, "saved_layouts", None) else {}
    gen = layout.get("Generalization") or {}
    mobile_cfg = gen.get("mobile_base") if isinstance(gen.get("mobile_base"), dict) else None

    fluid = lm.get_scene_object(0, lm.get_instance_name(0, fluid_label))
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    base_arms = [sd.Arm(env, r) for r in robots]
    body_rb = next(r for r in robots if hasattr(r, "body_dims"))
    emit_base_velocity = xas._mobile_base_recording_enabled(env, body_rb)
    w01_se = is_w01_se_robot(robots)
    closed_extra, src_hold_extra, tgt_hold_extra = select_grasp_extras(is_w01_se=w01_se, expert_mode=mode)

    step = 0
    if state is not None:
        state["expert_mode"] = mode
        state["hand_name"] = "sharpa_wave_w01_se" if w01_se else "sharpa_wave"
        state["phase"] = "init"
        state["stages"] = {}
        state["stage_outcomes"] = []
        state["safety_guards"] = {"desk_clamped": False, "meet_y_shifted": False, "warnings": []}

    def mark_stage(name: str, ok: bool = True, reason: str | None = None, code: str | None = None) -> None:
        if state is None:
            return
        state["phase"] = name
        state["stages"][name] = {"ok": bool(ok), "reason": reason, "step": int(step)}
        state["stage_outcomes"].append(
            {
                "stage": name,
                "ok": bool(ok),
                "code": code or ("E_OK" if ok else "E_SLIP_OR_DROP"),
                "detail": str(reason or ""),
                "steps_used": int(step),
            }
        )

    def _read_cups():
        profs, inf = {}, {}
        for label in ("source_cup", "target_cup"):
            obj = lm.get_scene_object(0, lm.get_instance_name(0, label))
            scale = float(np.asarray(getattr(obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
            cavity = obj.instance_config["cavity"]
            profs[label] = (cavity, scale)
            pos, quat = lm.get_instance_pose(0, label=label)
            pos = sd.as_np(pos)
            rot = sd.from_wxyz(sd.as_np(quat))
            grip_up, r_grip, r_mouth, r_rim, height = cup_grip_params(cavity, scale)
            axis_local = np.r_[np.asarray(cavity["axis"], float) * scale, 0.0]
            axis_world = pos + rot.apply(axis_local)
            bottom_z = pos[2] + float(cavity["bottom"]) * scale
            inf[label] = dict(
                pos0=pos,
                rot0=rot,
                scale=scale,
                cavity=cavity,
                grip_up=grip_up,
                r_grip=r_grip,
                r_mouth=r_mouth,
                r_rim=r_rim,
                height=height,
                axis_local=axis_local,
                axis_xy=axis_world[:2].copy(),
                bottom_z=bottom_z,
            )
        return profs, inf

    profiles, cup_info = _read_cups()
    table_z = float(
        (layout.get("Room") or {}).get(
            "table_height", min(cup_info["source_cup"]["bottom_z"], cup_info["target_cup"]["bottom_z"])
        )
    )
    body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    waist0 = np.asarray(body0["waist_joint_state"], dtype=float)
    lift0 = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1)

    # Pre-approach dummy hand arms & shared WholeBodyLimiter (so Phase -1 drive emits full 63D actions)
    pre_arms = [HandArm(env, r, np.zeros(3)) for r in robots]
    init_q = {a.arm_key: a.q().copy() for a in pre_arms}
    init_h = {a.grip_key: clip_hand(OPEN_POSE, a.hand_limits) for a in pre_arms}
    arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in pre_arms}
    limiter = WholeBodyLimiter(
        pre_arms, init_q, init_h, waist0, lift0, arm_limits, emit_base_velocity=emit_base_velocity
    )
    if use_opt:
        limiter.dh_max = HAND_VMAX_OPT / FPS
    stabilizer = TorsoStabilizer(env, body_rb, pre_arms[0].key) if use_opt else None

    cur_waist = waist0.copy()
    cur_lift = lift0.copy()

    def cup_pose(label):
        pos, quat = lm.get_instance_pose(0, label=label)
        return sd.as_np(pos), sd.from_wxyz(sd.as_np(quat))

    def bean_points():
        pts = np.asarray(fluid.get_particle_positions()[0], dtype=float).reshape(-1, 3)
        return pts @ cup_profile.rotation(fluid.init_ori).T + np.asarray(fluid.init_pos, float)

    def inside(label):
        pos, rot = cup_pose(label)
        return cup_profile.in_cavity(bean_points(), pos, np.roll(rot.as_quat(), 1), *profiles[label])

    def emit_raw(raw_map, loaded_map, waist=None, lift=None, base_vel=None):
        nonlocal step, cur_waist, cur_lift
        if waist is not None:
            cur_waist = np.asarray(waist, dtype=float).copy()
        if lift is not None:
            cur_lift = np.asarray(lift, dtype=float).reshape(1).copy()
        raw = {
            **raw_map,
            "waist_joint_state": cur_waist.tolist(),
            "lift_joint_state": cur_lift.tolist(),
        }
        for out_cmd in limiter.step(raw, loaded=loaded_map, base_vel=base_vel):
            if step % 30 == 0:
                sp, _ = cup_pose("source_cup")
                tp, _ = cup_pose("target_cup")
                in_s = inside("source_cup").mean()
                in_t = inside("target_cup").mean()
                print(
                    f"[sharpa_pour] step {step:4d} lift={cur_lift[0]:.3f} waist={cur_waist[1]:.2f}"
                    f" src={sp.round(3)} tgt={tp.round(3)} in_s={in_s:.0%} in_t={in_t:.0%}",
                    flush=True,
                )
            step += 1
            yield out_cmd

    # ── Phase -1: Mobile-base closed-loop approach to randomized desk-front stopping pose ──
    if mobile_cfg and isinstance(mobile_cfg.get("stop_base"), list | tuple) and len(mobile_cfg["stop_base"]) == 3:
        mark_stage("mobile_approach", True)
        sbx, sby, sbyaw = [float(v) for v in mobile_cfg["stop_base"]]
        scene_obs_pre = _scene_obstacle_aabbs(lm, table_z, include_cups=True)
        max_scene_z = max([table_z + 0.14] + [float(o["max"][2]) for o in scene_obs_pre])
        # Keep hanging fingertips >= max_scene_z + 0.08 m before entering clear_dist_m=0.52 m, waist_pitch=0 (Rule 3)
        drive_lift_val = float(
            np.clip(max(table_z - LIFT_TABLE_REF + 0.06, max_scene_z + 0.08 - 0.98), LIFT_LIMITS[0, 0], 0.38)
        )
        drive_waist_val = np.array([0.0, 0.0], dtype=float)
        static_raw = {
            **{a.arm_key: init_q[a.arm_key] for a in pre_arms},
            **{a.grip_key: init_h[a.grip_key] for a in pre_arms},
        }
        static_loaded = {a.arm_key: False for a in pre_arms}

        class _PourDriveAdapter:
            @property
            def cur_lift(self):
                return cur_lift

            @property
            def cur_waist(self):
                return cur_waist

            def read_base_pose(self):
                bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
                bp = bst.get("base_pose", (0.0, 0.0, 0.0))
                return float(bp[0]), float(bp[1]), float(bp[2])

            def read_base_velocity(self):
                bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
                bv = bst.get("base_velocity", (0.0, 0.0))
                return float(bv[0]), float(bv[1])

            def read_body_posture(self):
                bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
                w = np.asarray(bst.get("waist_joint_state", cur_waist), dtype=float).reshape(2)
                lv = np.asarray(bst.get("lift_joint_state", cur_lift), dtype=float).reshape(-1)
                return w, float(lv[0])

            def emit(self, base_vel=(0.0, 0.0), waist=None, lift=None):
                return emit_raw(static_raw, static_loaded, waist=waist, lift=lift, base_vel=base_vel)

        drive_adapter = _PourDriveAdapter()
        bx0, by0, byaw0 = drive_adapter.read_base_pose()
        stage_steps = 0
        stage_backoffs = 0
        stage_backoff = 0.24
        stage_bx = sbx - stage_backoff * math.cos(sbyaw)
        stage_by = sby - stage_backoff * math.sin(sbyaw)
        if float(math.hypot(stage_bx - bx0, stage_by - by0)) > 0.05:
            stage_info = yield from xas.drive_session_to_base_pose(
                drive_adapter,
                stage_bx,
                stage_by,
                sbyaw,
                pos_tol=0.030,
                yaw_tol_rad=float(np.deg2rad(3.0)),
                settle_steps=6,
                drive_lift=drive_lift_val,
                drive_waist=drive_waist_val,
                clear_dist_m=0.52,
            )
            stage_steps = int(stage_info["steps"])
            stage_backoffs = int(stage_info["stall_backoffs"])
        elif abs(xas._wrap_angle(sbyaw - byaw0)) > math.radians(3.0):
            stage_info = yield from xas.drive_session_to_base_pose(
                drive_adapter,
                bx0,
                by0,
                sbyaw,
                pos_tol=0.050,
                yaw_tol_rad=float(np.deg2rad(2.5)),
                settle_steps=6,
                drive_lift=drive_lift_val,
                drive_waist=drive_waist_val,
                clear_dist_m=0.52,
            )
            stage_steps = int(stage_info["steps"])
            stage_backoffs = int(stage_info["stall_backoffs"])

        drive_info = yield from xas.drive_session_to_base_pose(
            drive_adapter,
            sbx,
            sby,
            sbyaw,
            drive_lift=drive_lift_val,
            drive_waist=drive_waist_val,
            clear_dist_m=0.52,
        )
        drive_info["start_base_pose"] = [round(bx0, 5), round(by0, 5), round(byaw0, 5)]
        drive_info["steps"] = int(drive_info["steps"]) + stage_steps
        drive_info["stall_backoffs"] = int(drive_info["stall_backoffs"]) + stage_backoffs
        # 6-step settle so SysID chassis & body lag fully decays before live pose read & Reach build (Rule 4)
        for _ in range(6):
            yield from emit_raw(static_raw, static_loaded, base_vel=(0.0, 0.0))
        if state is not None:
            state["mobile_approach"] = drive_info
        print(
            f"[sharpa_pour] mobile_approach done: pos_err={drive_info['pos_err_m']:.4f}m"
            f" yaw_err={drive_info['yaw_err_deg']:.2f}deg steps={drive_info['steps']}"
            f" backoffs={drive_info['stall_backoffs']}",
            flush=True,
        )

    # Re-read live post-approach robot base pose, cups, and scene obstacles (Rules 1, 3, 4)
    base_xy, base_yaw = read_base_world_pose(env, body_rb, pre_arms[0].key, pre_arms[0].origin)
    profiles, cup_info = _read_cups()
    src_i = cup_info["source_cup"]
    tgt_i = cup_info["target_cup"]
    table_z = float(min(src_i["bottom_z"], tgt_i["bottom_z"]))
    distractor_obs = _scene_obstacle_aabbs(lm, table_z, include_cups=False)
    all_obs = _scene_obstacle_aabbs(lm, table_z, include_cups=True)

    # Rule 1: transform both cups into live robot-local desk XY and strictly assign same-side arms
    src_local = xas.world_to_robot_desk_xy(src_i["axis_xy"], base_xy, base_yaw, ref_root_y=DEFAULT_ROOT_Y)
    tgt_local = xas.world_to_robot_desk_xy(tgt_i["axis_xy"], base_xy, base_yaw, ref_root_y=DEFAULT_ROOT_Y)
    want_src_prefix = "left" if float(src_local[0]) <= float(tgt_local[0]) else "right"
    src_idx = next(
        (i for i, a in enumerate(base_arms) if a.arm_key.startswith(want_src_prefix)),
        min(range(len(base_arms)), key=lambda i: abs(base_arms[i].grasp_point()[0] - src_i["axis_xy"][0])),
    )
    tgt_idx = next(i for i in range(len(base_arms)) if i != src_idx)
    src_side_name = "left" if base_arms[src_idx].arm_key.startswith("left") else "right"
    tgt_side_name = "left" if base_arms[tgt_idx].arm_key.startswith("left") else "right"
    src_out = -1.0 if src_side_name == "left" else 1.0
    tgt_out = -1.0 if tgt_side_name == "left" else 1.0
    side = src_out  # -1 if source held by left arm, +1 if held by right arm

    s_hand_rot, s_reach, s_palm_in = side_grasp_world(src_out, src_i["r_grip"], base_yaw)
    t_hand_rot, t_reach, t_palm_in = side_grasp_world(tgt_out, tgt_i["r_grip"], base_yaw)
    src_arm = HandArm(env, robots[src_idx], s_reach)
    tgt_arm = HandArm(env, robots[tgt_idx], t_reach)
    if state is not None:
        state["source_arm_key"] = src_arm.arm_key
        state["target_arm_key"] = tgt_arm.arm_key
        state["base_world_xy"] = [round(float(base_xy[0]), 4), round(float(base_xy[1]), 4)]
        state["base_yaw_deg"] = round(float(np.degrees(base_yaw)), 2)

    # Hand poses (clipped to URDF limits; per-finger radii handle tapered cups cleanly)
    s_radii = finger_radii(src_i["cavity"], src_i["scale"], src_i["grip_up"])
    t_radii = finger_radii(tgt_i["cavity"], tgt_i["scale"], tgt_i["grip_up"])
    s_open = clip_hand(OPEN_POSE, src_arm.hand_limits)
    t_open = clip_hand(OPEN_POSE, tgt_arm.hand_limits)
    s_pre = adapted_preshape_pose(s_radii, src_arm.hand_limits)
    t_pre = adapted_preshape_pose(t_radii, tgt_arm.hand_limits)
    s_closed = adapted_closed_pose(s_radii, src_arm.hand_limits, **closed_extra)
    t_closed = adapted_closed_pose(t_radii, tgt_arm.hand_limits, **closed_extra)
    s_hold = adapted_closed_pose(s_radii, src_arm.hand_limits, **src_hold_extra)
    t_hold = adapted_closed_pose(t_radii, tgt_arm.hand_limits, **tgt_hold_extra)
    s_release = adapted_preshape_pose(tuple(r + RELEASE_RADIUS_PAD for r in s_radii), src_arm.hand_limits)
    t_release = adapted_preshape_pose(tuple(r + RELEASE_RADIUS_PAD for r in t_radii), tgt_arm.hand_limits)
    s_mid_sym = clip_hand(0.50 * s_pre + 0.50 * s_closed, src_arm.hand_limits)
    t_mid_sym = clip_hand(0.50 * t_pre + 0.50 * t_closed, tgt_arm.hand_limits)
    s_thumb = clip_hand(np.r_[s_closed[:THUMB_COUNT], s_pre[THUMB_COUNT:]], src_arm.hand_limits)
    t_thumb = clip_hand(np.r_[t_closed[:THUMB_COUNT], t_pre[THUMB_COUNT:]], tgt_arm.hand_limits)
    s_light = clip_hand(
        np.r_[s_closed[:THUMB_COUNT], s_pre[THUMB_COUNT:] + 0.55 * (s_closed[THUMB_COUNT:] - s_pre[THUMB_COUNT:])],
        src_arm.hand_limits,
    )
    t_light = clip_hand(
        np.r_[t_closed[:THUMB_COUNT], t_pre[THUMB_COUNT:] + 0.55 * (t_closed[THUMB_COUNT:] - t_pre[THUMB_COUNT:])],
        tgt_arm.hand_limits,
    )

    # Wholebody grasp/pour posture in live robot-local coordinates + Rule 3 desk-clearance clamp
    body_now = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    lift_cur0 = np.asarray(body_now["lift_joint_state"], dtype=float).reshape(1)
    lift_grasp = np.array([float(np.clip(table_z - LIFT_TABLE_REF, LIFT_LIMITS[0, 0], 0.25))])
    lift_pour = np.array([float(np.clip(lift_grasp[0] + LIFT_UP, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))])
    # Robot-local forward distance beyond nominal -0.36 m (higher local_y = farther from robot at -0.73)
    far_y = max(0.0, float(max(src_local[1], tgt_local[1])) - (-0.36))
    waist_grasp = np.array([0.0, compute_waist_grasp_pitch(table_z, far_y)], dtype=float)
    waist_pour = np.array([0.0, min(float(waist_grasp[1]), WAIST_PITCH_POUR)], dtype=float)
    desk_front_fwd_m, desk_yaw_rad = _desk_front_geometry(
        layout, base_xy, base_yaw, [src_i["axis_xy"], tgt_i["axis_xy"]]
    )
    if use_opt:
        waist_grasp, lift_grasp, waist_pour, lift_pour, was_clamped = clamp_pour_posture_for_desk_clearance(
            waist_grasp,
            lift_grasp,
            waist_pour,
            lift_pour,
            base_xy=base_xy,
            base_yaw=base_yaw,
            table_z=table_z,
            obstacles=all_obs,
            desk_front_fwd_m=desk_front_fwd_m,
            desk_yaw_rad=desk_yaw_rad,
        )
        if state is not None:
            state["safety_guards"]["desk_clamped"] = bool(was_clamped)

    last_q = {src_arm.arm_key: src_arm.q(), tgt_arm.arm_key: tgt_arm.q()}
    pref_by_arm = {
        src_arm.arm_key: elbow_out_pref_q(src_out),
        tgt_arm.arm_key: elbow_out_pref_q(tgt_out),
    }

    def ik_smooth(
        arm,
        pos,
        rot,
        *,
        stabilize: bool = True,
        gain: float = IK_GAIN_MOVE,
        compensate_pitch: bool = False,
        elbow_out: bool = False,
    ):
        if use_opt:
            q = damped_ik(
                arm,
                pos,
                rot,
                stabilizer=stabilizer if stabilize else None,
                waist_cmd=cur_waist if stabilize else None,
                gain=gain,
                compensate_pitch=compensate_pitch,
                q_pref=pref_by_arm[arm.arm_key] if elbow_out else None,
                null_gain=0.10 if elbow_out else 0.0,
                null_mask=ARM_NULL_MASK if elbow_out else None,
            )
        else:
            q = arm.ik(pos, rot, smooth=True)
        last_q[arm.arm_key] = q
        return q

    def emit(s_q, s_h, t_q, t_h, waist=None, lift=None, s_loaded=True, t_loaded=True):
        return emit_raw(
            {
                src_arm.arm_key: s_q,
                src_arm.grip_key: s_h,
                tgt_arm.arm_key: t_q,
                tgt_arm.grip_key: t_h,
            },
            {src_arm.arm_key: s_loaded, tgt_arm.arm_key: t_loaded},
            waist=waist,
            lift=lift,
            base_vel=(0.0, 0.0) if emit_base_velocity else None,
        )

    relief = PALM_APPROACH_RELIEF if use_opt else 0.0
    s_grip = np.r_[src_i["axis_xy"], src_i["bottom_z"] + src_i["grip_up"]] - relief * s_palm_in
    t_grip = np.r_[tgt_i["axis_xy"], tgt_i["bottom_z"] + tgt_i["grip_up"]] - relief * t_palm_in
    s_near = s_grip - APPROACH_NEAR * s_palm_in
    t_near = t_grip - APPROACH_NEAR * t_palm_in
    s_start = s_grip - SLIDE * s_palm_in
    t_start = t_grip - SLIDE * t_palm_in

    print(
        f"[sharpa_pour] mode={mode} w01_se={w01_se} table_z={table_z:.3f} base_yaw={np.degrees(base_yaw):+.1f}d"
        f" lift {lift_cur0[0]:.3f}->{lift_grasp[0]:.3f}->{lift_pour[0]:.3f}"
        f" | src({src_arm.arm_key}) r={src_i['r_grip']:.3f} grip={s_grip.round(3)}"
        f" | tgt({tgt_arm.arm_key}) r={tgt_i['r_grip']:.3f} grip={t_grip.round(3)}",
        flush=True,
    )

    # ── Phase 0: Pre-lift cleared arms (if lowered) + Whole-body adapt while hovering above cups & distractors ──
    mark_stage("pre_shape", True)
    s_q_init = src_arm.q().copy()
    t_q_init = tgt_arm.q().copy()
    if use_opt and (float(s_q_init[0]) > 0.45 or float(t_q_init[0]) > 0.45):
        s_q_clear = clear_park_q(src_out)
        t_q_clear = clear_park_q(tgt_out)
        n_raise = 24
        s_h_raise = interp_hand(s_open, s_pre, n_raise)
        t_h_raise = interp_hand(t_open, t_pre, n_raise)
        for k in range(n_raise):
            u = quintic((k + 1) / n_raise)
            yield from emit(
                s_q_init + u * (s_q_clear - s_q_init),
                s_h_raise[k],
                t_q_init + u * (t_q_clear - t_q_init),
                t_h_raise[k],
                s_loaded=False,
                t_loaded=False,
            )
        s_h_start_adapt, t_h_start_adapt = s_pre, t_pre
    else:
        s_h_start_adapt, t_h_start_adapt = s_open, t_open

    max_dist_z = max([table_z] + [float(o["max"][2]) for o in distractor_obs])
    hover_extra_z = max(HOVER, (max_dist_z + 0.08) - float(min(s_start[2], t_start[2])))
    hover_extra_z = float(np.clip(hover_extra_z, HOVER, 0.24))
    s_hover = s_start + np.array([0.0, 0.0, hover_extra_z])
    t_hover = t_start + np.array([0.0, 0.0, hover_extra_z])
    n_adapt = 30 if use_opt else 45
    s_w_path = list(sd.waypoints(src_arm.grasp_point(), src_arm.pose()[1], [(s_hover, s_hand_rot, 0.0, n_adapt)], True))
    t_w_path = list(sd.waypoints(tgt_arm.grasp_point(), tgt_arm.pose()[1], [(t_hover, t_hand_rot, 0.0, n_adapt)], True))
    s_h_adapt = interp_hand(s_h_start_adapt, s_pre, n_adapt)
    t_h_adapt = interp_hand(t_h_start_adapt, t_pre, n_adapt)
    w_adapt0 = cur_waist.copy()
    l_adapt0 = cur_lift.copy()
    for k in range(n_adapt):
        u = quintic((k + 1) / n_adapt)
        w = w_adapt0 + u * (waist_grasp - w_adapt0)
        lf = l_adapt0 + u * (lift_grasp - l_adapt0)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        yield from emit(
            ik_smooth(src_arm, s_w_path[k][0], s_w_path[k][1], elbow_out=True),
            s_h_adapt[k],
            ik_smooth(tgt_arm, t_w_path[k][0], t_w_path[k][1], elbow_out=True),
            t_h_adapt[k],
            waist=w,
            lift=lf,
            s_loaded=False,
            t_loaded=False,
        )
    if use_opt:
        # 6-step settle after torso motion so SysID waist/lift lag settles before Reach build (Rule 4)
        s_q_hov = limiter.q[src_arm.arm_key].copy()
        t_q_hov = limiter.q[tgt_arm.arm_key].copy()
        for _ in range(6):
            yield from emit(s_q_hov, s_pre, t_q_hov, t_pre, s_loaded=False, t_loaded=False)

    s_reach_solver = _try_build_reach(src_arm) if use_opt else None
    t_reach_solver = _try_build_reach(tgt_arm) if use_opt else None

    # ── Phase 1: Descend to approach, calm slide in, and wrap both cups ──
    mark_stage("approach", True)

    def run_dual_segment(
        s_keys, t_keys, s_h_seq, t_h_seq, s_loaded=False, t_loaded=False, *, gain=IK_GAIN_MOVE, elbow_out=False
    ):
        sp = list(sd.waypoints(src_arm.grasp_point(), src_arm.pose()[1], s_keys, True))
        tp = list(sd.waypoints(tgt_arm.grasp_point(), tgt_arm.pose()[1], t_keys, True))
        for k in range(max(len(sp), len(tp))):
            s_pt, s_r, _ = sp[min(k, len(sp) - 1)]
            t_pt, t_r, _ = tp[min(k, len(tp) - 1)]
            sh = s_h_seq[min(k, len(s_h_seq) - 1)]
            th = t_h_seq[min(k, len(t_h_seq) - 1)]
            yield from emit(
                ik_smooth(src_arm, s_pt, s_r, gain=gain, elbow_out=elbow_out),
                sh,
                ik_smooth(tgt_arm, t_pt, t_r, gain=gain, elbow_out=elbow_out),
                th,
                s_loaded=s_loaded,
                t_loaded=t_loaded,
            )

    if use_opt:
        yield from run_dual_segment(
            [(s_start, s_hand_rot, 0.0, 18), (s_near, s_hand_rot, 0.0, 12), (s_grip, s_hand_rot, 0.0, 18)],
            [(t_start, t_hand_rot, 0.0, 18), (t_near, t_hand_rot, 0.0, 12), (t_grip, t_hand_rot, 0.0, 18)],
            [s_pre] * 48,
            [t_pre] * 48,
            s_loaded=False,
            t_loaded=False,
            elbow_out=True,
        )
    else:
        yield from run_dual_segment(
            [(s_start, s_hand_rot, 0.0, 25), (s_grip, s_hand_rot, 0.0, 35)],
            [(t_start, t_hand_rot, 0.0, 25), (t_grip, t_hand_rot, 0.0, 35)],
            [s_pre] * 60,
            [t_pre] * 60,
            s_loaded=False,
            t_loaded=False,
        )

    # Settle palms flush against both cups before closing
    for _ in range(15):
        s_err = float(np.linalg.norm(src_arm.grasp_point() - s_grip))
        t_err = float(np.linalg.norm(tgt_arm.grasp_point() - t_grip))
        if max(s_err, t_err) < (0.005 if use_opt else 0.008):
            break
        yield from emit(
            ik_smooth(src_arm, s_grip, s_hand_rot, elbow_out=True),
            s_pre,
            ik_smooth(tgt_arm, t_grip, t_hand_rot, elbow_out=True),
            t_pre,
            s_loaded=False,
            t_loaded=False,
        )

    # If lift bottomed out on a low/far table and either arm still cannot reach, pitch waist gently (desk-guarded)
    if (
        max(
            float(np.linalg.norm(src_arm.grasp_point() - s_grip)),
            float(np.linalg.norm(tgt_arm.grasp_point() - t_grip)),
        )
        > 0.012
        and cur_lift[0] <= 0.004
        and cur_waist[1] < 0.85
    ):
        from scripts.g1d import affordance_dexhand as ad

        for _ in range(24):
            s_err = float(np.linalg.norm(src_arm.grasp_point() - s_grip))
            t_err = float(np.linalg.norm(tgt_arm.grasp_point() - t_grip))
            if max(s_err, t_err) < 0.008 or cur_waist[1] >= 0.85:
                break
            w_next = np.array([cur_waist[0], min(cur_waist[1] + 0.015, 0.85)])
            if use_opt:
                ok_d, _, _ = ad.check_wholebody_desk_clearance(
                    base_xy,
                    base_yaw,
                    float(cur_lift[0]),
                    w_next,
                    table_z,
                    all_obs,
                    desk_front_fwd_m=desk_front_fwd_m,
                    desk_yaw_rad=desk_yaw_rad,
                )
                if not ok_d:
                    break
            yield from emit(
                ik_smooth(src_arm, s_grip, s_hand_rot),
                s_pre,
                ik_smooth(tgt_arm, t_grip, t_hand_rot),
                t_pre,
                waist=w_next,
                s_loaded=False,
                t_loaded=False,
            )
        waist_grasp = cur_waist.copy()

    # Check arm-torso & arm-environment safety on grasp pose (Rules 2 & 3)
    if use_opt and state is not None:
        for lbl, r_slv, q_chk, side_n in (
            ("src_grasp", s_reach_solver, limiter.q[src_arm.arm_key], src_side_name),
            ("tgt_grasp", t_reach_solver, limiter.q[tgt_arm.arm_key], tgt_side_name),
        ):
            ok_s, rsn = _check_arm_safety(r_slv, q_chk, side_n, table_z, distractor_obs)
            if not ok_s:
                state["safety_guards"]["warnings"].append(f"{lbl}:{rsn}")

    print(
        f"[sharpa_pour] pre-close err src={np.linalg.norm(src_arm.grasp_point() - s_grip):.3f}m"
        f" tgt={np.linalg.norm(tgt_arm.grasp_point() - t_grip):.3f}m waist={cur_waist[1]:.2f}",
        flush=True,
    )

    mark_stage("grasp", True)
    # Capture COMMANDED joint targets (limiter.q) in optimized mode so gravity-holding PD torque never drops!
    s_q_grasp = limiter.q[src_arm.arm_key].copy() if use_opt else src_arm.q()
    t_q_grasp = limiter.q[tgt_arm.arm_key].copy() if use_opt else tgt_arm.q()
    if use_opt:
        # Symmetric simultaneous wrap: thumb & 4 opposing fingers close together so light 20 g cups never shove/tip
        s_close_seq = interp_hand(s_pre, s_mid_sym, 16) + interp_hand(s_mid_sym, s_closed, 20) + [s_closed] * 8
        t_close_seq = interp_hand(t_pre, t_mid_sym, 16) + interp_hand(t_mid_sym, t_closed, 20) + [t_closed] * 8
    else:
        s_close_seq = (
            interp_hand(s_pre, s_thumb, 14)
            + interp_hand(s_thumb, s_light, 16)
            + interp_hand(s_light, s_closed, 24)
            + [s_closed] * 10
        )
        t_close_seq = (
            interp_hand(t_pre, t_thumb, 14)
            + interp_hand(t_thumb, t_light, 16)
            + interp_hand(t_light, t_closed, 24)
            + [t_closed] * 10
        )
    for sh, th in zip(s_close_seq, t_close_seq):
        yield from emit(s_q_grasp, sh, t_q_grasp, th, s_loaded=True, t_loaded=True)

    # ── Phase 2: Lift both cups via lift column + smooth waist ease to WAIST_PITCH_POUR ──
    mark_stage("lift", True)
    if use_opt:
        # Stage 2a: pure vertical lift with continuous live upright leveling + smooth hold ramp once off desk
        s_gp_lift0 = src_arm.grasp_point().copy()
        t_gp_lift0 = tgt_arm.grasp_point().copy()
        lift_dz = float(lift_pour[0] - lift_grasp[0])
        s_lift_lvl = ContinuousVesselLeveler(src_arm.pose()[1], max_trim_deg=16.0, alpha=0.28, leak=0.996)
        t_lift_lvl = ContinuousVesselLeveler(tgt_arm.pose()[1], max_trim_deg=16.0, alpha=0.28, leak=0.996)
        n_lift = 28
        s_lift_h = [s_closed] * 8 + interp_hand(s_closed, s_hold, n_lift - 8)
        t_lift_h = [t_closed] * 8 + interp_hand(t_closed, t_hold, n_lift - 8)
        for k in range(n_lift):
            u = quintic((k + 1) / n_lift)
            lf = lift_grasp + u * (lift_pour - lift_grasp)
            cur_lift = lf.copy()
            _, sr_k = cup_pose("source_cup")
            _, tr_k = cup_pose("target_cup")
            s_des = s_gp_lift0 + np.array([0.0, 0.0, u * lift_dz])
            t_des = t_gp_lift0 + np.array([0.0, 0.0, u * lift_dz])
            s_r = s_lift_lvl.target_rotation(sr_k) if u > 0.05 else src_arm.pose()[1]
            t_r = t_lift_lvl.target_rotation(tr_k) if u > 0.05 else tgt_arm.pose()[1]
            yield from emit(
                ik_smooth(src_arm, s_des, s_r, compensate_pitch=False),
                s_lift_h[k],
                ik_smooth(tgt_arm, t_des, t_r, compensate_pitch=False),
                t_lift_h[k],
                waist=waist_grasp,
                lift=lf,
                s_loaded=True,
                t_loaded=True,
            )
        # Stage 2b: ease waist smoothly from waist_grasp -> waist_pour while active IK keeps both cups level
        s_gp_hold_anchor = src_arm.grasp_point().copy()
        t_gp_hold_anchor = tgt_arm.grasp_point().copy()
        n_ease = 16
        for k in range(n_ease):
            u = quintic((k + 1) / n_ease)
            w = waist_grasp + u * (waist_pour - waist_grasp)
            cur_waist = w.copy()
            _, sr_k = cup_pose("source_cup")
            _, tr_k = cup_pose("target_cup")
            yield from emit(
                ik_smooth(src_arm, s_gp_hold_anchor, s_lift_lvl.target_rotation(sr_k), compensate_pitch=False),
                s_hold,
                ik_smooth(tgt_arm, t_gp_hold_anchor, t_lift_lvl.target_rotation(tr_k), compensate_pitch=False),
                t_hold,
                waist=w,
                lift=lift_pour,
                s_loaded=True,
                t_loaded=True,
            )
    else:
        n_lift = 35
        for k in range(n_lift):
            u = quintic((k + 1) / n_lift)
            lf = lift_grasp + u * (lift_pour - lift_grasp)
            w = waist_grasp + u * (waist_pour - waist_grasp)
            yield from emit(s_q_grasp, s_closed, t_q_grasp, t_closed, waist=w, lift=lf, s_loaded=True, t_loaded=True)
        for _ in range(8):
            yield from emit(s_q_grasp, s_closed, t_q_grasp, t_closed, s_loaded=True, t_loaded=True)

    # Verify both cups lifted cleanly; abort early if a cup slipped or tipped during grasp
    s_pos_lifted, s_rot_lifted = cup_pose("source_cup")
    t_pos_lifted, t_rot_lifted = cup_pose("target_cup")
    s_dz_lift = float(s_pos_lifted[2] - src_i["pos0"][2])
    t_dz_lift = float(t_pos_lifted[2] - tgt_i["pos0"][2])
    s_tilt_lift = float(np.degrees(np.arccos(np.clip(s_rot_lifted.as_matrix()[2, 2], -1.0, 1.0))))
    t_tilt_lift = float(np.degrees(np.arccos(np.clip(t_rot_lifted.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[sharpa_pour] post-lift src dz={s_dz_lift:+.3f}m tilt={s_tilt_lift:.1f}deg"
        f" | tgt dz={t_dz_lift:+.3f}m tilt={t_tilt_lift:.1f}deg",
        flush=True,
    )
    if s_dz_lift < 0.04 or t_dz_lift < 0.04 or s_tilt_lift > 42.0 or t_tilt_lift > 42.0:
        mark_stage("lift", False, f"src_dz={s_dz_lift:.3f},tgt_dz={t_dz_lift:.3f}", code="E_SLIP_OR_DROP")
        print("[sharpa_pour] ABORT: cup failed to lift cleanly after grasp", flush=True)
        return

    if not use_opt:
        for sh, th in zip(
            interp_hand(s_closed, s_hold, HOLD_RAMP_STEPS) + [s_hold] * 5,
            interp_hand(t_closed, t_hold, HOLD_RAMP_STEPS) + [t_hold] * 5,
        ):
            yield from emit(s_q_grasp, sh, t_q_grasp, th, s_loaded=True, t_loaded=True)
        s_pos_lifted, s_rot_lifted = cup_pose("source_cup")
        t_pos_lifted, t_rot_lifted = cup_pose("target_cup")
        s_dz_hold = float(s_pos_lifted[2] - src_i["pos0"][2])
        t_dz_hold = float(t_pos_lifted[2] - tgt_i["pos0"][2])
        s_tilt_hold = float(np.degrees(np.arccos(np.clip(s_rot_lifted.as_matrix()[2, 2], -1.0, 1.0))))
        t_tilt_hold = float(np.degrees(np.arccos(np.clip(t_rot_lifted.as_matrix()[2, 2], -1.0, 1.0))))
        if s_dz_hold < 0.04 or t_dz_hold < 0.04 or s_tilt_hold > 45.0 or t_tilt_hold > 45.0:
            mark_stage("lift", False, f"hold_lost:src={s_dz_hold:.3f},tgt={t_dz_hold:.3f}", code="E_SLIP_OR_DROP")
            print("[sharpa_pour] ABORT: cup lost during mid-air squeeze", flush=True)
            return

    # ── Phase 3: Move both cups to robot-frame mid-air meet pose ──
    mark_stage("meet", True)
    s_grasp_c = s_rot_lifted.inv().apply(src_arm.grasp_point() - s_pos_lifted)
    t_grasp_c = t_rot_lifted.inv().apply(tgt_arm.grasp_point() - t_pos_lifted)
    s_hand_lifted = src_arm.pose()[1]
    t_hand_lifted = tgt_arm.pose()[1]

    t_level = level_rotation(t_rot_lifted)
    t_yaw_ang = TGT_INWARD_YAW_OPT if use_opt else TGT_INWARD_YAW
    t_yaw = Rotation.from_euler("z", tgt_out * t_yaw_ang)
    t_hand_level = t_yaw * t_level * t_hand_lifted
    t_rot_level = t_yaw * t_level * t_rot_lifted
    t_air_z = float(tgt_arm.grasp_point()[2]) - (TGT_AIR_DROP_OPT if use_opt else 0.0)
    t_mouth_local = np.r_[
        np.asarray(tgt_i["cavity"]["axis"], float) * tgt_i["scale"],
        float(tgt_i["cavity"]["top"]) * tgt_i["scale"],
    ]

    s_level0 = level_rotation(s_rot_lifted)
    s_yaw_ang = POUR_INWARD_YAW_OPT if use_opt else POUR_INWARD_YAW
    s_yaw = Rotation.from_euler("z", src_out * s_yaw_ang)
    s_hand_pour = s_yaw * s_level0 * s_hand_lifted
    s_rot_pour = s_yaw * s_level0 * s_rot_lifted
    roll_axis = s_hand_pour.apply(FINGERS)
    roll_axis /= max(float(np.linalg.norm(roll_axis)), 1e-6)
    pour_dir = -side * np.cross(roll_axis, np.array([0.0, 0.0, 1.0]))
    pour_dir /= max(float(np.linalg.norm(pour_dir)), 1e-6)
    s_cav = src_i["cavity"]
    s_sc = src_i["scale"]
    s_centre = np.r_[
        np.asarray(s_cav["axis"], float) * s_sc,
        0.5 * (float(s_cav["bottom"]) + float(s_cav["top"])) * s_sc,
    ]
    b_r = float(max(s_cav["body"]["r"])) * s_sc
    half_h = 0.5 * src_i["height"]
    corners_c = cylinder_envelope(s_centre, b_r, half_h, n_z=5 if use_opt else 2)
    toward_local = s_rot_pour.inv().apply(pour_dir)[:2]
    toward_local /= max(float(np.linalg.norm(toward_local)), 1e-6)
    lip_c = np.r_[
        np.asarray(s_cav["axis"], float) * s_sc + src_i["r_rim"] * toward_local,
        float(s_cav["top"]) * s_sc,
    ]

    def pour_target(theta, mouth_xy, mouth_z, extra_z=0.0):
        """(grasp_point, hand_rot, lip_target) rolling source cup about its pour lip over target mouth."""
        tilt = Rotation.from_rotvec(-side * theta * roll_axis)
        rot = tilt * s_rot_pour
        lip = pour_arc_lip_target(
            theta,
            mouth_xy,
            mouth_z,
            side,
            pour_dir,
            rot,
            corners_c,
            lip_c,
            tgt_i["r_rim"],
            b_r,
            tgt_i["r_mouth"],
            extra_z=extra_z,
            base_yaw=base_yaw,
            use_standoff=use_opt,
        )
        return lip + rot.apply(s_grasp_c - lip_c), tilt * s_hand_pour, lip

    # Transform MEET plane into live post-approach world XY; shift slightly forward if chest-collision guard triggers
    meet_y0 = MEET_Y_OPT if use_opt else MEET_Y
    meet_y = meet_y0
    t_air_axis_xy = robot_desk_to_world_xy([-side * MEET_X, meet_y], base_xy, base_yaw, ref_root_y=DEFAULT_ROOT_Y)
    t_air = np.r_[t_air_axis_xy + (t_rot_level.apply(t_grasp_c - tgt_i["axis_local"]))[:2], t_air_z]
    est_t_mouth_z = t_air_z + float(t_rot_level.apply(t_mouth_local - t_grasp_c)[2])
    s_air_pos, s_air_rot, _ = pour_target(0.0, t_air_axis_xy, est_t_mouth_z)

    if use_opt and (s_reach_solver is not None or t_reach_solver is not None):
        from scripts.g1d import affordance_dexhand as ad

        for cand_my in (meet_y0, meet_y0 + 0.03, meet_y0 + 0.06):
            cand_xy = robot_desk_to_world_xy([-side * MEET_X, cand_my], base_xy, base_yaw, ref_root_y=DEFAULT_ROOT_Y)
            cand_t = np.r_[cand_xy + (t_rot_level.apply(t_grasp_c - tgt_i["axis_local"]))[:2], t_air_z]
            cand_s, cand_sr, _ = pour_target(0.0, cand_xy, est_t_mouth_z)
            ok_pair = True
            if t_reach_solver is not None:
                try:
                    q_t_cand, _, _ = t_reach_solver.solve(cand_t, t_hand_level, tgt_arm.q(), iters=40)
                    ok_sc, _, _ = ad.check_arm_torso_self_collision(
                        t_reach_solver, q_t_cand, tgt_side_name, cross_body_guard=True
                    )
                    ok_pair &= ok_sc
                except Exception:
                    pass
            if s_reach_solver is not None and ok_pair:
                try:
                    q_s_cand, _, _ = s_reach_solver.solve(cand_s, cand_sr, src_arm.q(), iters=40)
                    ok_sc, _, _ = ad.check_arm_torso_self_collision(
                        s_reach_solver, q_s_cand, src_side_name, cross_body_guard=True
                    )
                    ok_pair &= ok_sc
                except Exception:
                    pass
            if ok_pair:
                meet_y = cand_my
                t_air_axis_xy, t_air, s_air_pos, s_air_rot = cand_xy, cand_t, cand_s, cand_sr
                if cand_my != meet_y0 and state is not None:
                    state["safety_guards"]["meet_y_shifted"] = True
                break

    c_speed = CARRY_SPEED_OPT if use_opt else CARRY_SPEED
    s_cur = src_arm.grasp_point()
    s_high = np.r_[s_cur[:2], max(s_cur[2], s_air_pos[2] + (0.04 if use_opt else 0.06))]
    t_cur = tgt_arm.grasp_point()
    n_s1 = carry_steps(s_cur, s_high, speed=c_speed)
    n_s2 = carry_steps(s_high, s_air_pos, speed=c_speed)
    n_t = max(carry_steps(t_cur, t_air, speed=c_speed), n_s1)

    if use_opt:
        s_meet_keys = [(s_high, s_hand_lifted, 0.0, n_s1), (s_air_pos, s_air_rot, 0.0, n_s2)]
        s_meet_path = list(sd.waypoints(s_cur, src_arm.pose()[1], s_meet_keys, True))
        t_meet_path = list(sd.waypoints(t_cur, tgt_arm.pose()[1], [(t_air, t_hand_level, 0.0, n_t)], True))
        s_meet_trim = np.zeros(3, dtype=float)
        t_meet_trim = np.zeros(3, dtype=float)
        max_trim_rad = float(np.deg2rad(16.0))
        for k in range(max(len(s_meet_path), len(t_meet_path))):
            s_pt, s_r_nom, _ = s_meet_path[min(k, len(s_meet_path) - 1)]
            t_pt, t_r_nom, _ = t_meet_path[min(k, len(t_meet_path) - 1)]
            _, sr_k = cup_pose("source_cup")
            _, tr_k = cup_pose("target_cup")
            s_rv = level_rotation(sr_k).as_rotvec()
            s_rv[2] = 0.0
            s_meet_trim = 0.995 * s_meet_trim + 0.24 * s_rv
            if np.linalg.norm(s_meet_trim) > max_trim_rad:
                s_meet_trim *= max_trim_rad / float(np.linalg.norm(s_meet_trim))
            t_rv = level_rotation(tr_k).as_rotvec()
            t_rv[2] = 0.0
            t_meet_trim = 0.995 * t_meet_trim + 0.24 * t_rv
            if np.linalg.norm(t_meet_trim) > max_trim_rad:
                t_meet_trim *= max_trim_rad / float(np.linalg.norm(t_meet_trim))
            yield from emit(
                ik_smooth(src_arm, s_pt, Rotation.from_rotvec(s_meet_trim) * s_r_nom, compensate_pitch=False),
                s_hold,
                ik_smooth(tgt_arm, t_pt, Rotation.from_rotvec(t_meet_trim) * t_r_nom, compensate_pitch=False),
                t_hold,
                s_loaded=True,
                t_loaded=True,
            )
    else:
        yield from run_dual_segment(
            [(s_high, s_hand_lifted, 0.0, n_s1), (s_air_pos, s_air_rot, 0.0, n_s2)],
            [(t_air, t_hand_level, 0.0, n_t)],
            [s_hold] * (n_s1 + n_s2),
            [t_hold] * n_t,
            s_loaded=True,
            t_loaded=True,
        )

    # Closed-loop meet convergence
    for _ in range(MEET_SETTLE_MAX):
        s_err = float(np.linalg.norm(src_arm.grasp_point() - s_air_pos))
        t_err = float(np.linalg.norm(tgt_arm.grasp_point() - t_air))
        if max(s_err, t_err) < 0.018:
            break
        yield from emit(
            ik_smooth(src_arm, s_air_pos, s_air_rot),
            s_hold,
            ik_smooth(tgt_arm, t_air, t_hand_level),
            t_hold,
            s_loaded=True,
            t_loaded=True,
        )

    tp_m, tr_m = cup_pose("target_cup")
    sp_m, _ = cup_pose("source_cup")
    t_meet_xy_err = float(np.linalg.norm((tp_m + tr_m.apply(tgt_i["axis_local"]))[:2] - t_air_axis_xy))
    print(
        f"[sharpa_pour] meet err src={np.linalg.norm(src_arm.grasp_point() - s_air_pos):.3f}m"
        f" tgt={np.linalg.norm(tgt_arm.grasp_point() - t_air):.3f}m tgt_axis_xy_err={t_meet_xy_err:.3f}m",
        flush=True,
    )
    if sp_m[2] < table_z + 0.05 or tp_m[2] < table_z + 0.05 or t_meet_xy_err > 0.08:
        mark_stage("meet", False, f"tgt_xy_err={t_meet_xy_err:.3f}", code="E_SLIP_OR_DROP")
        print("[sharpa_pour] ABORT: cup dropped or target stalled short of meet", flush=True)
        return

    # Brief settle at meet (capture COMMANDED joint targets so PD torque stays intact)
    s_q_meet = limiter.q[src_arm.arm_key].copy() if use_opt else src_arm.q()
    t_q_meet = limiter.q[tgt_arm.arm_key].copy() if use_opt else tgt_arm.q()
    t_pour_lvl = (
        ContinuousVesselLeveler(tgt_arm.pose()[1], max_trim_deg=14.0, alpha=0.22, leak=0.995) if use_opt else None
    )
    t_pour_anchor = tgt_arm.grasp_point().copy()
    for _ in range(8 if use_opt else 10):
        yield from emit(s_q_meet, s_hold, t_q_meet, t_hold, s_loaded=True, t_loaded=True)

    # Re-measure in-hand source cup pose right before tilting
    s_pos_lifted, s_rot_pour = cup_pose("source_cup")
    s_grasp_c = s_rot_pour.inv().apply(src_arm.grasp_point() - s_pos_lifted)
    s_hand_pour = src_arm.pose()[1]
    roll_axis = s_hand_pour.apply(FINGERS)
    roll_axis /= max(float(np.linalg.norm(roll_axis)), 1e-6)
    pour_dir = -side * np.cross(roll_axis, np.array([0.0, 0.0, 1.0]))
    pour_dir /= max(float(np.linalg.norm(pour_dir)), 1e-6)
    toward_local = s_rot_pour.inv().apply(pour_dir)[:2]
    toward_local /= max(float(np.linalg.norm(toward_local)), 1e-6)
    lip_c = np.r_[
        np.asarray(s_cav["axis"], float) * s_sc + src_i["r_rim"] * toward_local,
        float(s_cav["top"]) * s_sc,
    ]

    def t_rim_top_z(mouth, tr):
        """Highest world z of target cup rim, accounting for any residual cup tilt."""
        sin_tilt = float(np.sqrt(max(0.0, 1.0 - float(tr.as_matrix()[2, 2]) ** 2)))
        return float(mouth[2]) + tgt_i["r_rim"] * sin_tilt

    tp0, tr0 = cup_pose("target_cup")
    mouth0 = tp0 + tr0.apply(t_mouth_local)
    zero_pos, _, _ = pour_target(0.0, mouth0[:2], t_rim_top_z(mouth0, tr0))
    handover_off = src_arm.grasp_point() - zero_pos
    handover_idx = 0
    fix = np.zeros(3)

    def steer(theta, extra_z=0.0):
        nonlocal fix, handover_idx
        tp, tr = cup_pose("target_cup")
        mouth = tp + tr.apply(t_mouth_local)
        h_pos, h_rot, lip_tgt = pour_target(theta, mouth[:2], t_rim_top_z(mouth, tr), extra_z=extra_z)
        u = min(handover_idx / HANDOVER_STEPS, 1.0)
        ease = 1.0 - smoothstep(u)
        handover_idx = min(handover_idx + 1, HANDOVER_STEPS)
        if ease < 0.5:
            sp, sr = cup_pose("source_cup")
            lip_now = sp + sr.apply(lip_c)
            lip_err = (lip_tgt + ease * handover_off) - lip_now
            fix[:2] = np.clip(fix[:2] + LIP_GAIN * lip_err[:2], -LIP_SLACK, LIP_SLACK)
            fix_z_lo = -0.025 if use_opt else 0.0
            fix[2] = float(np.clip(fix[2] + LIP_GAIN_Z * lip_err[2], fix_z_lo, LIP_SLACK_Z))
        # Relative source->target steering uses stabilize=False since target cup already rides on torso_link
        q_s = ik_smooth(src_arm, h_pos + fix + ease * handover_off, h_rot, stabilize=False, gain=IK_GAIN_POUR)
        if t_pour_lvl is not None:
            q_t = ik_smooth(
                tgt_arm,
                t_pour_anchor,
                t_pour_lvl.target_rotation(tr),
                stabilize=False,
                gain=0.65,
                compensate_pitch=False,
            )
        else:
            q_t = t_q_meet
        return emit(q_s, s_hold, q_t, t_hold, s_loaded=True, t_loaded=True)

    # ── Phase 4: Closed-loop pour ──
    mark_stage("pour", True)
    theta = 0.0
    dry_rate = DRY_RATE_OPT if use_opt else DRY_RATE
    ret_rate = RETURN_RATE_OPT if use_opt else RETURN_RATE
    total_beans = max(len(inside("source_cup")), 1)
    while theta < DRY_TILT:
        theta = min(theta + dry_rate, DRY_TILT)
        yield from steer(theta)
        sp, sr = cup_pose("source_cup")
        if sp[2] < table_z + 0.06:
            mark_stage("pour", False, "source_dropped_dry_tilt", code="E_SLIP_OR_DROP")
            print("[sharpa_pour] ABORT: source cup dropped during dry tilt", flush=True)
            return
        lip_z = float((sp + sr.apply(lip_c))[2])
        if float(bean_points()[:, 2].max()) > lip_z - 0.015:
            break

    prev_out = 1.0 - float(inside("source_cup").mean())
    stall = 0
    while True:
        sp, sr = cup_pose("source_cup")
        tp, _ = cup_pose("target_cup")
        if sp[2] < table_z + 0.06:
            mark_stage("pour", False, "source_dropped_during_pour", code="E_SLIP_OR_DROP")
            print("[sharpa_pour] ABORT: source cup dropped during pour", flush=True)
            return
        if tp[2] < tgt_i["pos0"][2] + 0.03:
            mark_stage("pour", False, "target_dropped_during_pour", code="E_SLIP_OR_DROP")
            print("[sharpa_pour] ABORT: target cup dropped during pour", flush=True)
            return
        cup_tilt = float(np.arccos(np.clip(sr.as_matrix()[2, 2], -1.0, 1.0)))
        now_out = 1.0 - float(inside("source_cup").mean())
        flow = now_out - prev_out
        prev_out = now_out
        if now_out >= POUR_DONE_SHARE:
            break
        if theta >= MAX_TILT or cup_tilt >= MAX_CUP_TILT:
            stall = stall + 1 if flow < 0.002 else 0
            if stall >= STALL_MAX:
                break
        else:
            if flow < 0.003:
                theta = min(theta + POUR_RATE, MAX_TILT)
        yield from steer(theta)

    # Brief dwell at peak tilt for final beans to drop
    for _ in range(15):
        yield from steer(theta)

    # Lift source cup clear of target rim while smoothly returning upright & gliding back to standoff
    mark_stage("return", True)
    ret_idx = 0
    while theta > 0.0:
        theta = max(theta - ret_rate, 0.0)
        ret_idx += 1
        extra_z = RETURN_LIFT * smoothstep(min(ret_idx / 12.0, 1.0))
        yield from steer(theta, extra_z=extra_z)

    if not place:
        mark_stage("done", True)
        return {"q": limiter.q, "h": limiter.h, "waist": limiter.waist, "lift": limiter.lift}

    # ── Phase 5: Carry both cups back above start spots, lower onto desk, release & retract ──
    mark_stage("place", True)
    s_pos_now, s_rot_now = cup_pose("source_cup")
    t_pos_now, t_rot_now = cup_pose("target_cup")

    s_level = level_rotation(s_rot_now)
    s_unyaw = s_yaw.inv() * s_level
    s_hand_land = s_unyaw * src_arm.pose()[1]
    t_level_now = level_rotation(t_rot_now)
    t_unyaw = t_yaw.inv() * t_level_now
    t_hand_land = t_unyaw * tgt_arm.pose()[1]
    s_off_xy = s_unyaw.apply(src_arm.grasp_point() - (s_pos_now + s_rot_now.apply(src_i["axis_local"])))[:2]
    t_off_xy = t_unyaw.apply(tgt_arm.grasp_point() - (t_pos_now + t_rot_now.apply(tgt_i["axis_local"])))[:2]
    s_over_z = float(src_arm.grasp_point()[2]) - (float(s_pos_now[2]) - (src_i["pos0"][2] + LIFT_UP))
    t_over_z = float(tgt_arm.grasp_point()[2]) - (float(t_pos_now[2]) - (tgt_i["pos0"][2] + LIFT_UP))
    s_over = np.r_[src_i["axis_xy"] + s_off_xy, s_over_z]
    t_over = np.r_[tgt_i["axis_xy"] + t_off_xy, t_over_z]
    n_back = max(
        carry_steps(src_arm.grasp_point(), s_over, speed=c_speed),
        carry_steps(tgt_arm.grasp_point(), t_over, speed=c_speed),
    )
    yield from run_dual_segment(
        [(s_over, s_hand_land, 0.0, n_back)],
        [(t_over, t_hand_land, 0.0, n_back)],
        [s_hold] * n_back,
        [t_hold] * n_back,
        s_loaded=True,
        t_loaded=True,
    )

    # Re-level both cups in place over their landing spots
    _, s_rot_ov = cup_pose("source_cup")
    _, t_rot_ov = cup_pose("target_cup")
    s_hand_land = level_rotation(s_rot_ov) * src_arm.pose()[1]
    t_hand_land = level_rotation(t_rot_ov) * tgt_arm.pose()[1]
    yield from run_dual_segment(
        [(src_arm.grasp_point(), s_hand_land, 0.0, 12)],
        [(tgt_arm.grasp_point(), t_hand_land, 0.0, 12)],
        [s_hold] * 12,
        [t_hold] * 12,
        s_loaded=True,
        t_loaded=True,
    )

    # Lower both cups smoothly onto the desk with continuous active leveling
    s_pos_ov, s_rot_ov2 = cup_pose("source_cup")
    t_pos_ov, t_rot_ov2 = cup_pose("target_cup")
    s_land_lvl = (
        ContinuousVesselLeveler(level_rotation(s_rot_ov2) * src_arm.pose()[1], max_trim_deg=16.0, alpha=0.28)
        if use_opt
        else None
    )
    t_land_lvl = (
        ContinuousVesselLeveler(level_rotation(t_rot_ov2) * tgt_arm.pose()[1], max_trim_deg=16.0, alpha=0.28)
        if use_opt
        else None
    )
    min_above = min(float(s_pos_ov[2] - src_i["pos0"][2]), float(t_pos_ov[2] - tgt_i["pos0"][2]))
    lift_start = cur_lift.copy()
    waist_start = cur_waist.copy()
    lift_land = np.array([float(np.clip(cur_lift[0] - max(0.0, min_above - 0.008), LIFT_LIMITS[0, 0], cur_lift[0]))])
    s_pt0 = src_arm.grasp_point().copy()
    t_pt0 = tgt_arm.grasp_point().copy()
    s_dz_down = max(0.0, float(s_pos_ov[2] - src_i["pos0"][2]) - 0.006)
    t_dz_down = max(0.0, float(t_pos_ov[2] - tgt_i["pos0"][2]) - 0.006)
    s_q_dn, t_q_dn = src_arm.q(), tgt_arm.q()
    s_landed = False
    t_landed = False
    s_hold_pt = s_pt0.copy()
    t_hold_pt = t_pt0.copy()
    n_down = 34 if use_opt else 42
    for k in range(n_down):
        s_pos_c, s_rot_c = cup_pose("source_cup")
        t_pos_c, t_rot_c = cup_pose("target_cup")
        s_ez = float(s_pos_c[2] - src_i["pos0"][2])
        t_ez = float(t_pos_c[2] - tgt_i["pos0"][2])
        if not s_landed and s_ez <= 0.006:
            s_landed = True
            s_hold_pt = src_arm.grasp_point().copy()
        if not t_landed and t_ez <= 0.006:
            t_landed = True
            t_hold_pt = tgt_arm.grasp_point().copy()
        if s_landed and t_landed:
            break
        u = quintic((k + 1) / n_down)
        lf = lift_start + u * (lift_land - lift_start)
        w = waist_start + u * (waist_grasp - waist_start)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        s_des = s_hold_pt if s_landed else s_pt0 - np.array([0.0, 0.0, u * s_dz_down])
        t_des = t_hold_pt if t_landed else t_pt0 - np.array([0.0, 0.0, u * t_dz_down])
        s_rot_des = s_land_lvl.target_rotation(s_rot_c) if s_land_lvl is not None else s_hand_land
        t_rot_des = t_land_lvl.target_rotation(t_rot_c) if t_land_lvl is not None else t_hand_land
        s_q_dn = ik_smooth(src_arm, s_des, s_rot_des, compensate_pitch=False)
        t_q_dn = ik_smooth(tgt_arm, t_des, t_rot_des, compensate_pitch=False)
        yield from emit(s_q_dn, s_hold, t_q_dn, t_hold, waist=w, lift=lf, s_loaded=True, t_loaded=True)

    # Fine vertical touch-down: bring both cups to rest (< 2.5 mm height error & <= 3 deg tilt)
    s_land_pt = src_arm.grasp_point().copy()
    t_land_pt = tgt_arm.grasp_point().copy()
    s_q_dn, t_q_dn = limiter.q[src_arm.arm_key].copy(), limiter.q[tgt_arm.arm_key].copy()
    _, s_rot_dn = cup_pose("source_cup")
    _, t_rot_dn = cup_pose("target_cup")
    s_hand_land = level_rotation(s_rot_dn) * src_arm.pose()[1]
    t_hand_land = level_rotation(t_rot_dn) * tgt_arm.pose()[1]
    z_thresh = 0.0025 if use_opt else 0.004
    for _ in range(85):
        s_pos_d, s_rot_d = cup_pose("source_cup")
        t_pos_d, t_rot_d = cup_pose("target_cup")
        s_err_z = float(s_pos_d[2] - src_i["pos0"][2])
        t_err_z = float(t_pos_d[2] - tgt_i["pos0"][2])
        s_tilt_d = float(np.degrees(np.arccos(np.clip(s_rot_d.as_matrix()[2, 2], -1.0, 1.0))))
        t_tilt_d = float(np.degrees(np.arccos(np.clip(t_rot_d.as_matrix()[2, 2], -1.0, 1.0))))
        s_move = s_err_z > z_thresh or (use_opt and s_tilt_d > 3.5)
        t_move = t_err_z > z_thresh or (use_opt and t_tilt_d > 3.5)
        if not s_move and not t_move:
            break
        if s_land_lvl is not None:
            s_hand_land = s_land_lvl.target_rotation(s_rot_d)
        elif s_move and s_tilt_d > 6.0:
            s_hand_land = level_rotation(s_rot_d) * src_arm.pose()[1]
        if t_land_lvl is not None:
            t_hand_land = t_land_lvl.target_rotation(t_rot_d)
        elif t_move and t_tilt_d > 6.0:
            t_hand_land = level_rotation(t_rot_d) * tgt_arm.pose()[1]
        w_cmd = None
        if cur_lift[0] <= 0.004 and cur_waist[1] < 0.85:
            s_stalled = s_err_z > z_thresh and (float(src_arm.grasp_point()[2]) > s_land_pt[2] + 0.005)
            t_stalled = t_err_z > z_thresh and (float(tgt_arm.grasp_point()[2]) > t_land_pt[2] + 0.005)
            if s_stalled or t_stalled:
                w_cmd = np.array([cur_waist[0], min(cur_waist[1] + 0.008, 0.85)])
        if s_err_z > z_thresh:
            s_land_pt[2] -= min(0.0018, max(0.0005, 0.55 * (s_err_z - 0.001)))
        if t_err_z > z_thresh:
            t_land_pt[2] -= min(0.0018, max(0.0005, 0.55 * (t_err_z - 0.001)))
        if s_move or w_cmd is not None:
            s_q_dn = ik_smooth(src_arm, s_land_pt, s_hand_land, compensate_pitch=False)
        if t_move or w_cmd is not None:
            t_q_dn = ik_smooth(tgt_arm, t_land_pt, t_hand_land, compensate_pitch=False)
        yield from emit(s_q_dn, s_hold, t_q_dn, t_hold, waist=w_cmd, s_loaded=True, t_loaded=True)

    # Gentle active-leveled settle before release
    mark_stage("release", True)
    if use_opt and s_land_lvl is not None and t_land_lvl is not None:
        for _ in range(GENTLE_SETTLE):
            _, s_rot_s = cup_pose("source_cup")
            _, t_rot_s = cup_pose("target_cup")
            s_q_s = ik_smooth(src_arm, s_land_pt, s_land_lvl.target_rotation(s_rot_s), compensate_pitch=False)
            t_q_s = ik_smooth(tgt_arm, t_land_pt, t_land_lvl.target_rotation(t_rot_s), compensate_pitch=False)
            yield from emit(s_q_s, s_hold, t_q_s, t_hold, s_loaded=True, t_loaded=True)

    # Freeze COMMANDED targets (limiter.q) so arms never sag into cups while fingers loosen!
    s_q_rel = limiter.q[src_arm.arm_key].copy() if use_opt else src_arm.q()
    t_q_rel = limiter.q[tgt_arm.arm_key].copy() if use_opt else tgt_arm.q()

    if use_opt:
        # Loosen symmetrically to wider curved C-shape (r + 8 mm), slide pure outward while holding C-shape,
        # and open flat to OPEN_POSE ONLY during vertical hover-up so fingertips never clip empty/full cups!
        s_rel_seq = interp_hand(s_hold, s_release, 20) + [s_release] * 4
        t_rel_seq = interp_hand(t_hold, t_release, 20) + [t_release] * 4
        for sh, th in zip(s_rel_seq, t_rel_seq):
            yield from emit(s_q_rel, sh, t_q_rel, th, s_loaded=False, t_loaded=False)

        s_hand_ret = src_arm.pose()[1]
        t_hand_ret = tgt_arm.pose()[1]
        s_ret = src_arm.grasp_point() - RETRACT_SLIDE * s_palm_in
        t_ret = tgt_arm.grasp_point() - RETRACT_SLIDE * t_palm_in
        s_up = s_ret + np.array([0.0, 0.0, hover_extra_z])
        t_up = t_ret + np.array([0.0, 0.0, hover_extra_z])
        n_ret, n_up = 20, 16
        s_h_ret = [s_release] * n_ret + interp_hand(s_release, s_open, n_up)
        t_h_ret = [t_release] * n_ret + interp_hand(t_release, t_open, n_up)
        yield from run_dual_segment(
            [(s_ret, s_hand_ret, 0.0, n_ret), (s_up, s_hand_ret, 0.0, n_up)],
            [(t_ret, t_hand_ret, 0.0, n_ret), (t_up, t_hand_ret, 0.0, n_up)],
            s_h_ret,
            t_h_ret,
            s_loaded=False,
            t_loaded=False,
        )
    else:
        s_rel_seq = interp_hand(s_hold, s_thumb, 22) + interp_hand(s_thumb, s_pre, 16) + [s_pre] * 5
        t_rel_seq = interp_hand(t_hold, t_thumb, 22) + interp_hand(t_thumb, t_pre, 16) + [t_pre] * 5
        for sh, th in zip(s_rel_seq, t_rel_seq):
            yield from emit(s_q_rel, sh, t_q_rel, th, s_loaded=False, t_loaded=False)

        s_ret = src_arm.grasp_point() - SLIDE * s_palm_in
        t_ret = tgt_arm.grasp_point() - SLIDE * t_palm_in
        s_up = s_ret + np.array([0.0, 0.0, HOVER])
        t_up = t_ret + np.array([0.0, 0.0, HOVER])
        n_ret, n_up = 30, 20
        s_h_ret = interp_hand(s_pre, s_open, n_ret) + [s_open] * n_up
        t_h_ret = interp_hand(t_pre, t_open, n_ret) + [t_open] * n_up
        yield from run_dual_segment(
            [(s_ret, s_hand_land, 0.0, n_ret), (s_up, s_hand_land, 0.0, n_up)],
            [(t_ret, t_hand_land, 0.0, n_ret), (t_up, t_hand_land, 0.0, n_up)],
            s_h_ret,
            t_h_ret,
            s_loaded=False,
            t_loaded=False,
        )

    mark_stage("done", True)
    print(
        f"[sharpa_pour] done at step {step}: in_src={inside('source_cup').sum()}/{total_beans}"
        f" in_tgt={inside('target_cup').sum()}/{total_beans}",
        flush=True,
    )
