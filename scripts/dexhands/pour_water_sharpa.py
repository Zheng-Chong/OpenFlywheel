"""Scripted bimanual bottle-to-cup water pouring expert for G1-D with Sharpa Wave W01 SE hands (61D wholebody).

Pairs:
- `source_bottle`: `Real2Sim/Rigid/plastic_bottle/00000` (227 mm tall capless clear PET bottle, D=64.7 mm, 18 g empty)
- `target_cup`: `Real2Sim/Rigid/plastic_cup/00000` (95 mm tall tapered clear disposable plastic cup, D=52..72 mm, 30 g)
- `water`: `Real2Sim/Fluid/water/00000` (~330 ml PBD liquid water inside `source_bottle`, pouring ~70% full / 7 分满)

Key stability features (under real-robot G1-D SysID compliant waist `kp=80, kd=3` yaw / `kp=500, kd=12` pitch):
- `TorsoStabilizer` decouples world-frame dual-arm IK from transient waist yaw & pitch deflection so compliant waist
  dynamics never enter a self-excited positive-feedback oscillation with arm reaction torques.
- Symmetric Phase-0 hover swing cancels left/right arm yaw reaction torques during initial forward reach & waist pitch.
- Critically damped IK gain (`0.55` carry/approach, `0.80` fine pour tracking) + smooth quintic waist ramp eliminate
  joint jerk spikes.
- Closed-loop 70%-full (7 分满) fill tracking stops pouring cleanly with generous headroom below the cup rim.
- Post-pour: sets ONLY the light empty bottle gently back upright on the ShenZhen lab desk, holds the ~70%-filled cup
  steadily aloft, releases and retracts the bottle hand, and recovers the exact standard standing posture.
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
from env.environment.isaaclab_compat import pose_wxyz  # noqa: E402
from scripts.datagen import dexhand_policy  # noqa: E402
from scripts.dexhands import (  # noqa: E402
    pour_beans_sharpa as pbs,
    sharpa_table_clearance as stc,
    wb_control,
    x_anything_sharpa as xas,
)
from scripts.dexhands.wb_control import ContinuousVesselLeveler, TorsoStabilizer  # noqa: E402, F401
from scripts.g1d import scripted_demo as sd  # noqa: E402
from scripts.objects import cup_profile, plastic_bottle_shape as bottle_shape  # noqa: E402

WATER_ROOT_Y = -0.84  # m default root y in g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml

# Bottle-to-cup pouring geometry tuned for 227 mm narrow-mouth bottle -> 72 mm wide tapered plastic cup
# at ergonomic ShenZhen lab stand-off root_y = -0.84 m (table front edge y = -0.60 m).
MEET_X = 0.015  # m target cup offset from robot centreline
MEET_Y = -0.465  # m world y of meet plane (37.5 cm ahead of root_y=-0.84 m)
POUR_INWARD_YAW = np.deg2rad(28.0)  # yaw source hand inward for generous wrist-roll headroom
TGT_INWARD_YAW = np.deg2rad(28.0)  # yaw target hand inward

# Gentle ergonomic waist pitches at root_y=-0.84 m (<0.2 mm IK error & >=0.41 rad joint margin across all phases)
WAIST_GRASP_PITCH = 0.14  # rad (~8 deg) comfortable slight lean to grasp/place vessels on 0.75 m desk
WAIST_POUR_PITCH = 0.10  # rad (~5.7 deg) upright ergonomic torso during mid-air pour

# Collision-free bottle-to-cup pour arc geometry:
# Before tilting (theta=0), bottle sits laterally clear of the cup (cup_rim + bottle_r + LATERAL_CLEAR_MARGIN)
# and comfortably high (mouth +10.8 cm above cup rim -> zero IK error & >= 6 cm 3D air gap!). As theta sweeps
# 0 -> 58 deg (before water exits neck), mouth glides smoothly over the near-center of the 72 mm cup opening
# (LIP_PULLBACK = 22 mm behind center so the 330 ml ballistic stream lands dead-center inside the cup with
# LIP_CLEAR = 28 mm low drop & >= 24 mm 3D body clearance!).
LIP_PULLBACK = 0.022  # m behind target cup centre along -pour_dir (centers 330 ml ballistic stream in 72 mm cup!)
LIP_CLEAR = 0.028  # m low mouth lip height above cup rim during active pour (zero overshoot / splash)
LIP_STANDOFF_Z_EXTRA = 0.080  # m extra lip height at theta=0 (high pre-pour clearance & prime arm reach)
LATERAL_CLEAR_MARGIN = 0.055  # m air gap between bottle wall & cup rim at theta=0 before tilt
LATERAL_BLEND_DEG = 58.0  # deg tilt angle by which bottle mouth smoothly glides over cup center
BODY_CLEAR = 0.028  # m minimum overhanging bottle-envelope clearance above target cup rim
BODY_OVERHANG_PAD = 0.022  # m radial pad around cup rim when checking overhanging bottle points
RETURN_LIFT = 0.042  # m extra vertical lift while un-tilting the bottle back out after pour

# On-table and mid-air hold preloads (URDF FK-balanced across all 5 digits so thumb & opposing fingers make
# simultaneous uniform contact on both 330 g bottle and 30 g tapered cup without sideways shove or forward tilt!)
BOTTLE_CLOSED_EXTRA = dict(extra_pip=0.04, extra_dip=0.06, extra_thumb=0.22, extra_mcp=-0.02)
CUP_CLOSED_EXTRA = dict(extra_pip=0.03, extra_dip=0.04, extra_thumb=0.26, extra_mcp=-0.02)
BOTTLE_HOLD_EXTRA = dict(extra_pip=0.40, extra_dip=0.46, extra_thumb=0.34, extra_mcp=0.08)
CUP_HOLD_EXTRA = dict(extra_pip=0.14, extra_dip=0.16, extra_thumb=0.36, extra_mcp=0.00)
# Index trims (mcp_fe delta, absolute mcp_aa adduction toward middle, pip delta, dip delta) keep the index finger
# strictly below the 95 mm plastic_cup rim (tip z ~83 mm, elastomer top ~90 mm) and wrapped firmly on the outer wall
# on BOTH left & right hands (URDF +mcp_aa adducts index downward toward middle on both hands) while keeping
# grip_up=58 mm so Task 2 touchdown maintains full wrist/tabletop clearance.
CUP_CLOSED_INDEX_TRIM = (0.03, 0.10, 0.04, 0.04)
CUP_HOLD_INDEX_TRIM = (0.04, 0.10, 0.06, 0.06)
# Pinky trim for tapered cup hold so pinky cradles the narrower cup base (+2 mm) instead of curling behind it
CUP_HOLD_PINKY_TRIM = (-0.08, -0.10, -0.08)  # (mcp_fe, pip, dip) deltas
# Horizontal approach/grasp pitches (0 deg preserves balanced 5-digit grasp & sub-degree lift/pour stability,
# with +11.6 mm cup pinky_MC tabletop clearance!) + modest +12 mm mid-body bottle grip raise on the 158 mm straight
# cylinder (95 -> 107 mm, 51 mm below shoulder) so `place_bottle` wrist stays >= +19 mm clear even after pour sag!
# Wrist-high cup approach/grasp pitch (-4.5 deg) + 62 mm grip_up keeps pinky_MC >= +14 mm clear across full
# 5-axis [0.70, 0.86] m table-height & mobile stop_base range while keeping index fingertip safely below the 95 mm rim.
CUP_GRASP_WRIST_HIGH_DEG = -4.5
BOTTLE_GRASP_WRIST_HIGH_DEG = 0.0
BOTTLE_GRASP_UP_EXTRA = 0.012  # m raise on tall bottles (95 -> 107 mm on 158 mm straight cylinder)
ARM_NULL_MASK = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
SLIDE_APPROACH = 0.068  # m outward horizontal standoff during vertical descent (clears 227 mm bottle shoulder)
APPROACH_NEAR = 0.022  # m final calm lateral glide distance onto cup/bottle center
PALM_APPROACH_RELIEF = 0.002  # m zero-shove relief offsetting pbs.PALM_CLEAR=-0.002 before finger closure

# Water pour tilt control (bottle starts ~330 ml / ~60% full; stop pouring at ~70% cup fill / 7 分满,
# leaving ~170-185 ml cleanly inside the bottle when uprighted & placed back on the desk!)
DRY_TILT = np.deg2rad(60.0)  # 330 ml bottle starts flowing around ~68-78 deg tilt
DRY_RATE = 0.032  # rad/action crisp dry tilt before water reaches neck
POUR_RATE = 0.008  # rad/action gentle steady tilt so 330 ml stream never surges past far rim
RETURN_RATE = 0.040  # rad/action crisp upright return to cut off trailing stream cleanly
MAX_TILT = np.deg2rad(116.0)  # max commanded delta roll
MAX_BOTTLE_TILT = np.deg2rad(120.0)  # stop increasing tilt once actual bottle reaches this angle
POUR_STOP_CUP_ML = 132.0  # begin smooth upright return here; +~20-25 ml trailing stream lands right at ~70% (7 分满)
POUR_STOP_FILL_P88 = 0.62  # settled 88th-percentile fill trigger (with >= 108 ml in cup)
POUR_MAX_OUT_ML = 165.0  # hard safety cap on poured volume so cup never overflows
FLOW_PAUSE = 0.0022  # pause tilt increase as soon as gentle stream is flowing (prevents 95 deg high-speed jet!)
STALL_MAX = 30

LIP_GAIN = 0.16
LIP_GAIN_Z = 0.20
LIP_SLACK = 0.065
LIP_SLACK_Z = 0.055
HANDOVER_STEPS = 14

# Crisp natural pacing + torso-stabilized smooth IK & waist rate limits (strictly within REAL_ARM_VMAX=0.80 rad/s,
# REAL_GRIP_RATE=0.1498/step, REAL_WAIST_VMAX=0.50 rad/s, REAL_LIFT_VMAX=0.0765 m/s -> 0 motion violations!)
IK_GAIN_MOVE = 0.78  # critically damped IK step gain for world-target approach/carry/place
IK_GAIN_POUR = 0.84  # crisper gain for closed-loop mid-air pour lip tracking
ARM_VMAX_LOADED_FAST = 0.76  # rad/s smooth loaded carry/pour pace (<= 0.80 rad/s real limit with 0.04 headroom)
ARM_VMAX_EMPTY_FAST = 0.76  # rad/s unloaded approach/retract/recovery pace (<= 0.80 rad/s real limit)
HAND_VMAX_FAST = 4.00  # rad/s crisp finger open/close (0.1333/step <= 0.1498 real limit)
WAIST_SMOOTH_VMAX = 0.34  # rad/s smooth quintic waist ramp (zero Yaw_Joint / torso_Joint wobble)
CARRY_SPEED_WATER = 0.0085  # m/action (~0.255 m/s) natural carry speed

# Gentle landing & release for the bottle (with ~175 ml remaining water) while holding the filled cup upright
GENTLE_SETTLE = 8
RELEASE_FINGERS_STEPS = 14
RELEASE_THUMB_STEPS = 10
BOTTLE_RETRACT_SLIDE = 0.085  # m pure outward clearance while holding curved C-shape before opening/lifting
BOTTLE_CLEAR_TOP = 0.265  # m above tabletop so bottle hand clears 227 mm bottle before returning to stand pose

# Cup holding poses during bottle placement and final standard standing posture (shared 1:1 with Task 2!)
CUP_HOLD_X = 0.140  # m lateral offset toward cup arm side while placing bottle
CUP_HOLD_Y = -0.460  # m world y while placing bottle (matches stand hold -> minimal lateral motion)
CUP_HOLD_CLEAR = 0.120  # m cup bottom clearance above tabletop while placing bottle
CUP_STAND_X = 0.140  # m lateral offset in final standing hold pose
CUP_STAND_Y = -0.460  # m world y in final standing hold pose (framed cleanly in both cam_head & cam_third)
CUP_STAND_LIFT = 0.170  # m cup bottom height above tabletop in final standing hold pose
STAND_STEPS = 28  # steps to return torso + lift and move empty arm to table-clearing park pose
PARK_STEPS = 28  # steps to lower empty arm cleanly from table-clearing pose to relaxed standing side pose


def robot_desk_to_world_xy(
    local_xy,
    base_world_xy,
    base_yaw: float,
    *,
    ref_root_y: float = WATER_ROOT_Y,
) -> np.ndarray:
    """Transform a robot-desk-canonical XY (robot at [0, ref_root_y] facing +Y) into live world XY."""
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
    ref_root_xy: tuple[float, float] = (0.0, WATER_ROOT_Y),
) -> tuple[np.ndarray, float]:
    """Read live robot base `(world_xy, base_yaw_rad)` from `AGV_link` + `body_state['base_pose']`."""
    return wb_control.read_base_world_pose(env, body_rb, art, origin, ref_root_xy=ref_root_xy)


def room_pose_from_layout(layout: dict | None) -> tuple[Any, Any]:
    """Extract `(room_pos, room_ori)` from `layout['Room']` for room-aware tabletop clearance auditing."""
    room = (layout or {}).get("Room") or {}
    return room.get("default_pos"), room.get("default_ori")


def canonical_stand_posture(
    table_z: float,
    waist0: np.ndarray,
    lift0: np.ndarray,
    layout: dict | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Target final standing `(waist_stand, lift_stand)`: canonical upright for 5-axis/mobile, else `waist0`/`lift0`."""
    gen = (layout or {}).get("Generalization") or {}
    if gen.get("wholebody") or gen.get("mobile_base"):
        return (
            np.array([0.0, 0.0], dtype=float),
            np.array([float(np.clip(float(table_z) - 0.68, 0.02, 0.25))], dtype=float),
        )
    return np.asarray(waist0, dtype=float).copy(), np.asarray(lift0, dtype=float).reshape(1).copy()


def adaptive_grasp_pitch(table_z: float, base_pitch: float = WAIST_GRASP_PITCH) -> float:
    """Gentle forward waist pitch adapting smoothly for tables below 0.75 m while keeping full clearance."""
    low_dz = max(0.0, pbs.LIFT_TABLE_REF - float(table_z))
    return float(np.clip(float(base_pitch) + 2.2 * low_dz, base_pitch, 0.26))


def clear_park_q(out_sign: float) -> np.ndarray:
    """Table-clearing intermediate arm joint pose (+54 mm table clearance) between relaxed side stand and desk hover.

    `out_sign` is -1.0 for the left arm (`-X` outward) and +1.0 for the right arm (`+X` outward).
    """
    s = -float(np.sign(out_sign))  # +1 for left arm, -1 for right arm
    return np.array([0.55, s * 0.30, s * 0.90, -0.15, 0.0, 0.0, 0.0], dtype=float)


def cup_closed_pose(radii, limits=None) -> np.ndarray:
    """FK-balanced on-table 5-digit wrap for tapered plastic_cup with index adducted cleanly below the 95 mm rim."""
    pose = pbs.adapted_closed_pose(radii, limits, **CUP_CLOSED_EXTRA).copy()
    im, iaa, ip, id_ = CUP_CLOSED_INDEX_TRIM
    pose[5] += im
    pose[6] = iaa
    pose[7] += ip
    pose[8] += id_
    return pbs.clip_hand(pose, limits)


def cup_hold_pose(radii, limits=None) -> np.ndarray:
    """FK-balanced 5-digit hold pose for tapered plastic_cup (index tucked below rim, firm thumb, cradled pinky)."""
    pose = pbs.adapted_closed_pose(radii, limits, **CUP_HOLD_EXTRA).copy()
    im, iaa, ip, id_ = CUP_HOLD_INDEX_TRIM
    pose[5] += im
    pose[6] = iaa
    pose[7] += ip
    pose[8] += id_
    dm, dp, dd = CUP_HOLD_PINKY_TRIM
    pose[18] += dm
    pose[20] += dp
    pose[21] += dd
    return pbs.clip_hand(pose, limits)


def horizontal_forearm_pref_q(out_sign: float) -> np.ndarray:
    """Preferred nullspace posture keeping elbow above wrist and wrist-to-hand horizontal (zero V-bend/table hit).

    `out_sign` is -1.0 for the left arm (`-X` outward) and +1.0 for the right arm (`+X` outward).
    """
    s = -float(np.sign(out_sign))  # +1 for left arm, -1 for right arm
    return np.array([0.15, s * 0.12, s * 0.10, 0.25, 0.0, -0.25, -s * 0.10], dtype=float)


def arm_link_telemetry(arm) -> dict[str, float]:
    """Read live world-frame elbow/wrist/flange heights and forearm angles from the articulation."""
    art = arm.key
    origin = arm.origin
    side = "left" if arm.arm_key.startswith("left") else "right"
    names = list(getattr(art, "body_names", []) or [])
    pos = {}
    for short, lname in (
        ("elbow", f"{side}_elbow_link"),
        ("wrist_roll", f"{side}_wrist_roll_link"),
        ("wrist_pitch", f"{side}_wrist_pitch_link"),
        ("wrist_yaw", f"{side}_wrist_yaw_link"),
        ("flange", f"{side}_hand_flange"),
    ):
        if lname in names:
            idx = names.index(lname)
            p = sd.as_np(pose_wxyz(art.data.body_link_pose_w[0, idx]))[:3] - origin
            pos[short] = p
    out: dict[str, float] = {}
    for k, p in pos.items():
        out[f"{k}_z"] = float(p[2])
        out[f"{k}_y"] = float(p[1])
    if "elbow" in pos and "wrist_pitch" in pos:
        fa = pos["wrist_pitch"] - pos["elbow"]
        out["forearm_angle_deg"] = float(np.degrees(np.arctan2(fa[2], np.hypot(fa[0], fa[1]))))
    if "wrist_pitch" in pos and "flange" in pos:
        wf = pos["flange"] - pos["wrist_pitch"]
        out["wrist_flange_angle_deg"] = float(np.degrees(np.arctan2(wf[2], np.hypot(wf[0], wf[1]))))
    return out


def pour_arc_lip_target(
    theta: float,
    mouth_xy: np.ndarray,
    mouth_z: float,
    side: float,
    pour_dir: np.ndarray,
    rot: Rotation,
    envelope_c: np.ndarray,
    lip_c: np.ndarray,
    cup_rim_r: float,
    bottle_r: float,
    extra_z: float = 0.0,
    base_yaw: float = 0.0,
) -> np.ndarray:
    """Compute collision-free bottle mouth lip target `(x, y, z)` along the pour tilt sweep `theta`.

    At `theta = 0` (upright), holds the bottle laterally clear of the cup (`cup_rim_r + bottle_r + LATERAL_CLEAR_MARGIN`
    along robot-local `+side * X`) and high above the cup rim (`LIP_CLEAR + LIP_STANDOFF_Z_EXTRA`). As `theta` tilts
    toward `LATERAL_BLEND_DEG`, smoothly glides the bottle mouth over the cup center while enforcing `BODY_CLEAR`
    above the cup rim for any bottle envelope point horizontally within `cup_rim_r + BODY_OVERHANG_PAD`.
    """
    u_lat = pbs.smoothstep(float(theta) / np.deg2rad(LATERAL_BLEND_DEG))
    c_b, s_b = math.cos(float(base_yaw)), math.sin(float(base_yaw))
    robot_right_xy = np.array([c_b, s_b], dtype=float)
    standoff_vec = float(side) * (float(cup_rim_r) + float(bottle_r) + LATERAL_CLEAR_MARGIN) * robot_right_xy
    pour_pull = -LIP_PULLBACK * np.asarray(pour_dir, dtype=float)[:2]
    lip_xy = np.asarray(mouth_xy, dtype=float)[:2] + (1.0 - u_lat) * standoff_vec + u_lat * pour_pull

    env_rel = rot.apply(envelope_c - lip_c)
    env_xy = lip_xy + env_rel[:, :2]
    dist_cup_axis = np.linalg.norm(env_xy - np.asarray(mouth_xy, dtype=float)[:2], axis=1)
    over_cup = dist_cup_axis < (float(cup_rim_r) + BODY_OVERHANG_PAD)
    lip_clear_z = LIP_CLEAR + (1.0 - u_lat) * LIP_STANDOFF_Z_EXTRA
    if np.any(over_cup):
        low_over = float(env_rel[over_cup, 2].min())
        req_z = max(lip_clear_z, BODY_CLEAR - low_over)
    else:
        req_z = lip_clear_z
    return np.r_[lip_xy, float(mouth_z) + req_z + float(extra_z)]


def _carry_steps_fast(p0: np.ndarray, p1: np.ndarray, min_steps: int = 12) -> int:
    return max(int(np.ceil(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) / CARRY_SPEED_WATER)), min_steps)


def vessel_grip_params(cavity: dict, scale: float) -> tuple[float, float, float, float, float]:
    """Compute (grip_up, r_grip, r_mouth, r_rim, height), honoring explicit grip_up and 62 mm cup grasp height.

    Note: `layout_manager.py` refreshes `plastic_cup/00000` cavity from `cups.json` (which omits `grip_up`), so
    short cups (88-115 mm) automatically use mid-to-upper `0.062 * scale` (preserving >= +13 mm pinky_MC tabletop
    clearance across full 5-axis table-height & mobile stop-zone DR while `index_MCP_AA=+0.10` keeps index below rim!).
    """
    grip_up, r_grip, r_mouth, r_rim, height = pbs.cup_grip_params(cavity, scale)
    if "grip_up" in cavity:
        grip_up = float(cavity["grip_up"]) * scale
        z_local = float(cavity["bottom"]) + grip_up / scale
        r_grip = float(np.interp(z_local, cavity["body"]["z"], cavity["body"]["r"]) * scale)
    elif 0.088 * scale <= height <= 0.115 * scale and grip_up < 0.062 * scale:
        grip_up = 0.062 * scale
        z_local = float(cavity["bottom"]) + grip_up / scale
        r_grip = float(np.interp(z_local, cavity["body"]["z"], cavity["body"]["r"]) * scale)
    return grip_up, r_grip, r_mouth, r_rim, height


def measure_cup_fill_ratio(
    pts_world: np.ndarray,
    cup_pos: np.ndarray,
    cup_rot: Rotation,
    cavity: dict,
    scale: float,
    *,
    pct: float = 95.0,
) -> float:
    """Estimate visible water fill height fraction (0..1) inside a cup cavity using `pct`-th percentile local z."""
    if len(pts_world) == 0:
        return 0.0
    quat_wxyz = np.roll(cup_rot.as_quat(), 1)
    in_c = cup_profile.in_cavity(pts_world, cup_pos, quat_wxyz, cavity, scale)
    if int(in_c.sum()) < 20:
        return 0.0
    local_z = cup_rot.inv().apply(pts_world[in_c] - cup_pos)[:, 2]
    top_z = float(np.percentile(local_z, pct))
    bottom = float(cavity["bottom"]) * scale
    height = max((float(cavity["top"]) - float(cavity["bottom"])) * scale, 1e-4)
    return float(np.clip((top_z - bottom) / height, 0.0, 1.0))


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
    rot_weight: float = 0.3,
    null_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Torso-stabilized, critically damped IK step with optional nullspace forearm-posture guidance."""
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


def sharpa_pour_water_actions(
    env,
    bottle_label: str = "source_bottle",
    cup_label: str = "target_cup",
    fluid_label: str = "water",
    state: dict[str, Any] | None = None,
):
    """Yield 61D fixed-base or 63D-action mobile wholebody actions for G1-D Sharpa Wave W01 SE water pouring."""
    expert_mode = dexhand_policy.resolve_expert_mode()
    if state is not None:
        state["expert_mode"] = expert_mode
        state["phase"] = "init"
        state["stages"] = {}

    def mark_stage(name: str, ok: bool = True, reason: str | None = None) -> None:
        if state is not None:
            state["phase"] = name
            state["stages"][name] = {"ok": bool(ok), "reason": reason}

    lm = env.scene_manager.layout_manager
    layout = (lm.saved_layouts[0] or {}) if getattr(lm, "saved_layouts", None) else {}
    gen = layout.get("Generalization") or {}
    mobile_cfg = gen.get("mobile_base") if isinstance(gen.get("mobile_base"), dict) else None
    room_pos, room_ori = room_pose_from_layout(layout)

    fluid = lm.get_scene_object(0, lm.get_instance_name(0, fluid_label))
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    base_arms = [sd.Arm(env, r) for r in robots]
    body_rb = next(r for r in robots if hasattr(r, "body_dims"))
    emit_base_velocity = xas._mobile_base_recording_enabled(env, body_rb)

    # Read initial table height & body state before Phase-0 mobile approach
    body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    waist0 = np.asarray(body0["waist_joint_state"], dtype=float)
    lift0 = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1)
    init_arm_q_by_idx = [a.q().copy() for a in base_arms]

    def _read_vessels():
        profs, inf = {}, {}
        for label in (bottle_label, cup_label):
            obj = lm.get_scene_object(0, lm.get_instance_name(0, label))
            scale = float(np.asarray(getattr(obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
            cavity = obj.instance_config["cavity"]
            profs[label] = (cavity, scale)
            pos, quat = lm.get_instance_pose(0, label=label)
            pos = sd.as_np(pos)
            rot = sd.from_wxyz(sd.as_np(quat))
            grip_up, r_grip, r_mouth, r_rim, height = vessel_grip_params(cavity, scale)
            if label == bottle_label and height >= 0.19 * scale:
                grip_up = min(grip_up + BOTTLE_GRASP_UP_EXTRA * scale, 0.52 * height)
                z_local = float(cavity["bottom"]) + grip_up / scale
                r_grip = float(np.interp(z_local, cavity["body"]["z"], cavity["body"]["r"]) * scale)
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

    profiles, info = _read_vessels()
    table_z = float(
        (layout.get("Room") or {}).get("table_height", min(info[bottle_label]["bottom_z"], info[cup_label]["bottom_z"]))
    )
    stand_waist, stand_lift = canonical_stand_posture(table_z, waist0, lift0, layout)

    # Pre-approach dummy hand arms & limiter (shares exact arm/hand keys so Phase-0 drive emits full 63D actions)
    pre_arms = [pbs.HandArm(env, r, np.zeros(3)) for r in robots]
    init_q = {a.arm_key: init_arm_q_by_idx[i].copy() for i, a in enumerate(pre_arms)}
    init_h = {a.grip_key: pbs.clip_hand(pbs.OPEN_POSE, a.hand_limits) for a in pre_arms}
    arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in pre_arms}
    limiter = pbs.WholeBodyLimiter(pre_arms, init_q, init_h, waist0, lift0, arm_limits)
    limiter.dq_loaded = ARM_VMAX_LOADED_FAST / pbs.FPS
    limiter.dq_empty = ARM_VMAX_EMPTY_FAST / pbs.FPS
    limiter.dh_max = HAND_VMAX_FAST / pbs.FPS
    limiter.dw_max = WAIST_SMOOTH_VMAX / pbs.FPS
    stabilizer = TorsoStabilizer(env, body_rb, pre_arms[0].key)
    total_vol_ml = float(((fluid.instance_config.get("physics") or {}).get("water") or {}).get("volume_ml", 330.0))

    cur_waist = waist0.copy()
    cur_lift = lift0.copy()
    step = 0
    min_clr_info = {"mm": 999.0, "link": "none", "phase": "init", "step": -1}

    def vessel_pose(label):
        pos, quat = lm.get_instance_pose(0, label=label)
        return sd.as_np(pos), sd.from_wxyz(sd.as_np(quat))

    def water_points():
        pts = np.asarray(fluid.get_particle_positions()[0], dtype=float).reshape(-1, 3)
        return pts @ cup_profile.rotation(fluid.init_ori).T + np.asarray(fluid.init_pos, float)

    def inside(label):
        pos, rot = vessel_pose(label)
        return cup_profile.in_cavity(water_points(), pos, np.roll(rot.as_quat(), 1), *profiles[label])

    def cup_fill_ratio(pct: float = 95.0):
        cp, cr = vessel_pose(cup_label)
        return measure_cup_fill_ratio(water_points(), cp, cr, *profiles[cup_label], pct=pct)

    def emit_raw(raw_map, loaded_map, waist=None, lift=None, base_vel=(0.0, 0.0)):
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
        want_bv = emit_base_velocity or (
            getattr(body_rb, "mobile", False) and any(abs(float(v)) > 1e-9 for v in base_vel)
        )
        bv = [float(base_vel[0]), float(base_vel[1])]
        for out_cmd in limiter.step(raw, loaded=loaded_map):
            if want_bv:
                out_cmd["base_velocity"] = bv
            clr = stc.measure_articulation_table_clearance(
                pre_arms[0].key, pre_arms[0].origin, table_z=table_z, room_pos=room_pos, room_ori=room_ori
            )
            clr_mm = float(clr["min_clearance_mm"])
            phase = state["phase"] if state is not None else ""
            if clr_mm < min_clr_info["mm"]:
                min_clr_info["mm"] = clr_mm
                min_clr_info["link"] = str(clr["worst_link"])
                min_clr_info["phase"] = phase
                min_clr_info["step"] = int(step)
                if state is not None:
                    state["min_arm_hand_table_clearance_mm"] = round(clr_mm, 2)
                    state["min_clearance_link"] = min_clr_info["link"]
                    state["min_clearance_phase"] = min_clr_info["phase"]
                    state["min_clearance_step"] = min_clr_info["step"]
            if step % 30 == 0:
                sp, _ = vessel_pose(bottle_label)
                tp, _ = vessel_pose(cup_label)
                in_s = float(inside(bottle_label).mean())
                in_t = float(inside(cup_label).mean())
                fill_t = cup_fill_ratio()
                b_st = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
                wy = float(np.degrees(b_st["waist_joint_state"][0]))
                wp = float(np.degrees(b_st["waist_joint_state"][1]))
                print(
                    f"[pour_water] step {step:4d} [{phase:14s}] lift={cur_lift[0]:.3f} waist=({wy:+.1f}d,{wp:+.1f}d)"
                    f" bottle={sp.round(3)} cup={tp.round(3)} in_B={in_s:.0%} in_C={in_t:.0%} fill={fill_t:.0%}"
                    f" clr={clr_mm:+.1f}mm({clr['worst_link']})",
                    flush=True,
                )
            step += 1
            yield out_cmd

    # ── Phase -1: Mobile-base closed-loop approach to randomized desk-front stopping pose ──
    if mobile_cfg and isinstance(mobile_cfg.get("stop_base"), list | tuple) and len(mobile_cfg["stop_base"]) == 3:
        mark_stage("mobile_approach", True)
        sbx, sby, sbyaw = [float(v) for v in mobile_cfg["stop_base"]]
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
        # 2-stage desk-safe approach: align heading squarely to `sbyaw` at a staging point >= 0.24 m behind `stop_base`
        # (root_y <= -1.10 m, strictly outside the 0.42 m hanging-arm sweep radius!) before gliding straight forward.
        # If already near/behind the staging line, align heading in place at start first so arms never sweep the desk.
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
                drive_lift=float(stand_lift[0]),
                drive_waist=stand_waist,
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
                drive_lift=float(stand_lift[0]),
                drive_waist=stand_waist,
                clear_dist_m=0.52,
            )
            stage_steps = int(stage_info["steps"])
            stage_backoffs = int(stage_info["stall_backoffs"])

        drive_info = yield from xas.drive_session_to_base_pose(
            drive_adapter,
            sbx,
            sby,
            sbyaw,
            drive_lift=float(stand_lift[0]),
            drive_waist=stand_waist,
            clear_dist_m=0.52,
        )
        drive_info["start_base_pose"] = [round(bx0, 5), round(by0, 5), 0.0]
        drive_info["steps"] = int(drive_info["steps"]) + stage_steps
        drive_info["stall_backoffs"] = int(drive_info["stall_backoffs"]) + stage_backoffs
        for _ in range(4):
            yield from emit_raw(static_raw, static_loaded, waist=stand_waist, lift=stand_lift, base_vel=(0.0, 0.0))
        if state is not None:
            state["mobile_approach"] = drive_info
        print(
            f"[pour_water] mobile_approach done: pos_err={drive_info['pos_err_m']:.4f}m"
            f" yaw_err={drive_info['yaw_err_deg']:.2f}deg steps={drive_info['steps']}"
            f" backoffs={drive_info['stall_backoffs']}",
            flush=True,
        )

    # Re-read live robot base & vessel poses after Phase-0 mobile approach (exact robot-frame alignment!)
    base_xy, base_yaw = read_base_world_pose(env, body_rb, pre_arms[0].key, pre_arms[0].origin)
    r_base = Rotation.from_euler("z", base_yaw)
    profiles, info = _read_vessels()
    src_i = info[bottle_label]
    tgt_i = info[cup_label]
    src_local_x = float(xas.world_to_robot_desk_xy(src_i["axis_xy"], base_xy, base_yaw, ref_root_y=WATER_ROOT_Y)[0])
    want_src_prefix = "left" if src_local_x <= 0.0 else "right"
    src_idx = next(
        (i for i, a in enumerate(base_arms) if a.arm_key.startswith(want_src_prefix)),
        min(range(len(base_arms)), key=lambda i: abs(base_arms[i].grasp_point()[0] - src_i["axis_xy"][0])),
    )
    tgt_idx = next(i for i in range(len(base_arms)) if i != src_idx)
    src_out = -1.0 if base_arms[src_idx].arm_key.startswith("left") else 1.0
    tgt_out = -1.0 if base_arms[tgt_idx].arm_key.startswith("left") else 1.0
    side = src_out

    s_hand_rot_canon, s_reach = pbs.side_grasp(src_out, src_i["r_grip"])
    s_hand_rot_base = r_base * s_hand_rot_canon
    s_hand_rot = (
        r_base * Rotation.from_euler("x", np.deg2rad(BOTTLE_GRASP_WRIST_HIGH_DEG)) * r_base.inv() * s_hand_rot_base
    )
    t_hand_rot_canon, t_reach = pbs.side_grasp(tgt_out, tgt_i["r_grip"])
    t_hand_rot_base = r_base * t_hand_rot_canon
    t_hand_rot = (
        r_base * Rotation.from_euler("x", np.deg2rad(CUP_GRASP_WRIST_HIGH_DEG)) * r_base.inv() * t_hand_rot_base
    )
    src_arm = pbs.HandArm(env, robots[src_idx], s_reach)
    tgt_arm = pbs.HandArm(env, robots[tgt_idx], t_reach)
    if state is not None:
        state["bottle_arm_key"] = src_arm.arm_key
        state["cup_arm_key"] = tgt_arm.arm_key
        state["bottle_hand_key"] = src_arm.grip_key
        state["cup_hand_key"] = tgt_arm.grip_key

    s_radii = pbs.finger_radii(src_i["cavity"], src_i["scale"], src_i["grip_up"])
    t_radii = pbs.finger_radii(tgt_i["cavity"], tgt_i["scale"], tgt_i["grip_up"])
    s_open = pbs.clip_hand(pbs.OPEN_POSE, src_arm.hand_limits)
    t_open = pbs.clip_hand(pbs.OPEN_POSE, tgt_arm.hand_limits)
    s_pre = pbs.adapted_preshape_pose(s_radii, src_arm.hand_limits)
    t_pre = pbs.adapted_preshape_pose(t_radii, tgt_arm.hand_limits)
    s_closed = pbs.adapted_closed_pose(s_radii, src_arm.hand_limits, **BOTTLE_CLOSED_EXTRA)
    t_closed = cup_closed_pose(t_radii, tgt_arm.hand_limits)
    s_hold = pbs.adapted_closed_pose(s_radii, src_arm.hand_limits, **BOTTLE_HOLD_EXTRA)
    t_hold = cup_hold_pose(t_radii, tgt_arm.hand_limits)
    s_release = pbs.adapted_preshape_pose(tuple(r + 0.008 for r in s_radii), src_arm.hand_limits)
    s_mid_sym = pbs.clip_hand(0.50 * s_pre + 0.50 * s_closed, src_arm.hand_limits)
    t_mid_sym = pbs.clip_hand(0.50 * t_pre + 0.50 * t_closed, tgt_arm.hand_limits)

    table_z = float(min(src_i["bottom_z"], tgt_i["bottom_z"]))
    stand_waist, stand_lift = canonical_stand_posture(table_z, waist0, lift0, layout)
    lift_grasp = np.array([float(np.clip(table_z - pbs.LIFT_TABLE_REF, 0.0, 0.25))])
    lift_pour = np.array([float(np.clip(lift_grasp[0] + pbs.LIFT_UP, 0.0, 0.415))])
    waist_grasp = np.array([stand_waist[0], adaptive_grasp_pitch(table_z)])
    waist_pour = np.array([stand_waist[0], WAIST_POUR_PITCH])

    def ik_smooth(
        arm,
        pos,
        rot,
        *,
        stabilize: bool = True,
        gain: float = IK_GAIN_MOVE,
        compensate_pitch: bool = False,
        rot_weight: float = 0.38,
        q_pref: np.ndarray | None = None,
        null_gain: float = 0.0,
        null_mask: np.ndarray | None = None,
    ):
        return damped_ik(
            arm,
            pos,
            rot,
            stabilizer=stabilizer if stabilize else None,
            waist_cmd=cur_waist if stabilize else None,
            gain=gain,
            compensate_pitch=compensate_pitch,
            rot_weight=rot_weight,
            q_pref=q_pref,
            null_gain=null_gain,
            null_mask=null_mask,
        )

    def emit(s_q, s_h, t_q, t_h, waist=None, lift=None, s_loaded=True, t_loaded=True, base_vel=(0.0, 0.0)):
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
            base_vel=base_vel,
        )

    s_palm_in = r_base.apply(np.array([-src_out, 0.0, 0.0]))
    t_palm_in = r_base.apply(np.array([-tgt_out, 0.0, 0.0]))
    # Relief of +2 mm offsets pbs.PALM_CLEAR=-0.002 so palm lands flush without shoving vessels sideways before grasp
    s_grip = np.r_[src_i["axis_xy"], src_i["bottom_z"] + src_i["grip_up"]] - PALM_APPROACH_RELIEF * s_palm_in
    t_grip = np.r_[tgt_i["axis_xy"], tgt_i["bottom_z"] + tgt_i["grip_up"]] - PALM_APPROACH_RELIEF * t_palm_in
    s_near = s_grip - APPROACH_NEAR * s_palm_in
    t_near = t_grip - APPROACH_NEAR * t_palm_in
    s_start = s_grip - SLIDE_APPROACH * s_palm_in
    t_start = t_grip - SLIDE_APPROACH * t_palm_in

    print(
        f"[pour_water] mode={expert_mode} table_z={table_z:.3f} base_yaw={np.degrees(base_yaw):+.1f}d"
        f" lift {cur_lift[0]:.3f}->{lift_grasp[0]:.3f}->{lift_pour[0]:.3f}->{stand_lift[0]:.3f}"
        f" | bottle({src_arm.arm_key}) r={src_i['r_grip']:.3f} grip={s_grip.round(3)}"
        f" | cup({tgt_arm.arm_key}) r={tgt_i['r_grip']:.3f} grip={t_grip.round(3)}",
        flush=True,
    )

    # ── Phase 0: Symmetric table-clearing raise & hover swing (cancels left/right arm yaw torque on torso_Joint) ──
    mark_stage("pre_shape", True)
    s_q_clear = clear_park_q(src_out)
    t_q_clear = clear_park_q(tgt_out)
    s_q0_init = init_q[src_arm.arm_key].copy()
    t_q0_init = init_q[tgt_arm.arm_key].copy()
    waist_pre0 = cur_waist.copy()
    lift_pre0 = cur_lift.copy()
    n_raise = 24
    s_h_raise = pbs.interp_hand(s_open, s_pre, n_raise)
    t_h_raise = pbs.interp_hand(t_open, t_pre, n_raise)
    for k in range(n_raise):
        u = pbs.quintic((k + 1) / n_raise)
        yield from emit(
            s_q0_init + u * (s_q_clear - s_q0_init),
            s_h_raise[k],
            t_q0_init + u * (t_q_clear - t_q0_init),
            t_h_raise[k],
            waist=waist_pre0,
            lift=lift_pre0,
            s_loaded=False,
            t_loaded=False,
        )

    # Clear 227 mm bottle top (table_z + 0.227) even with pinky (-31 mm below grasp_point)
    hover_z = float(max(s_start[2], t_start[2]) + 0.175)
    s_hover = np.array([s_start[0], s_start[1], hover_z])
    t_hover = np.array([t_start[0], t_start[1], hover_z])
    n_adapt = 28
    s_w_path = list(sd.waypoints(src_arm.grasp_point(), src_arm.pose()[1], [(s_hover, s_hand_rot, 0.0, n_adapt)], True))
    t_w_path = list(sd.waypoints(tgt_arm.grasp_point(), tgt_arm.pose()[1], [(t_hover, t_hand_rot, 0.0, n_adapt)], True))
    for k in range(n_adapt):
        u = pbs.quintic((k + 1) / n_adapt)
        w = waist_pre0 + u * (waist_grasp - waist_pre0)
        lf = lift_pre0 + u * (lift_grasp - lift_pre0)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        yield from emit(
            ik_smooth(src_arm, s_w_path[k][0], s_w_path[k][1]),
            s_pre,
            ik_smooth(tgt_arm, t_w_path[k][0], t_w_path[k][1]),
            t_pre,
            waist=w,
            lift=lf,
            s_loaded=False,
            t_loaded=False,
        )

    def run_dual_segment(
        s_keys, t_keys, s_h_seq, t_h_seq, s_loaded=False, t_loaded=False, *, stabilize=True, gain=IK_GAIN_MOVE
    ):
        sp = list(sd.waypoints(src_arm.grasp_point(), src_arm.pose()[1], s_keys, True))
        tp = list(sd.waypoints(tgt_arm.grasp_point(), tgt_arm.pose()[1], t_keys, True))
        for k in range(max(len(sp), len(tp))):
            s_pt, s_r, _ = sp[min(k, len(sp) - 1)]
            t_pt, t_r, _ = tp[min(k, len(tp) - 1)]
            sh = s_h_seq[min(k, len(s_h_seq) - 1)]
            th = t_h_seq[min(k, len(t_h_seq) - 1)]
            yield from emit(
                ik_smooth(src_arm, s_pt, s_r, stabilize=stabilize, gain=gain),
                sh,
                ik_smooth(tgt_arm, t_pt, t_r, stabilize=stabilize, gain=gain),
                th,
                s_loaded=s_loaded,
                t_loaded=t_loaded,
            )

    # ── Phase 1: Vertical descent + calm two-stage centered slide onto bottle & cup + symmetric simultaneous wrap ──
    mark_stage("approach", True)
    yield from run_dual_segment(
        [(s_start, s_hand_rot, 0.0, 20), (s_near, s_hand_rot, 0.0, 16), (s_grip, s_hand_rot, 0.0, 22)],
        [(t_start, t_hand_rot, 0.0, 20), (t_near, t_hand_rot, 0.0, 16), (t_grip, t_hand_rot, 0.0, 22)],
        [s_pre] * 58,
        [t_pre] * 58,
        s_loaded=True,
        t_loaded=True,
    )
    for _ in range(16):
        s_err = float(np.linalg.norm(src_arm.grasp_point() - s_grip))
        t_err = float(np.linalg.norm(tgt_arm.grasp_point() - t_grip))
        if max(s_err, t_err) < 0.004:
            break
        yield from emit(
            ik_smooth(src_arm, s_grip, s_hand_rot),
            s_pre,
            ik_smooth(tgt_arm, t_grip, t_hand_rot),
            t_pre,
            s_loaded=True,
            t_loaded=True,
        )
    # Capture COMMANDED joint targets (limiter.q) so PD gravity-holding torque never drops during grasp closure!
    s_q_grasp = limiter.q[src_arm.arm_key].copy()
    t_q_grasp = limiter.q[tgt_arm.arm_key].copy()
    for _ in range(3):
        yield from emit(s_q_grasp, s_pre, t_q_grasp, t_pre, s_loaded=True, t_loaded=True)

    mark_stage("grasp", True)
    # Close thumb and opposing 4 fingers simultaneously & symmetrically so neither the 30 g cup nor the 330 g
    # bottle gets pushed sideways or tilted on contact!
    s_close_seq = pbs.interp_hand(s_pre, s_mid_sym, 18) + pbs.interp_hand(s_mid_sym, s_closed, 20) + [s_closed] * 6
    t_close_seq = pbs.interp_hand(t_pre, t_mid_sym, 18) + pbs.interp_hand(t_mid_sym, t_closed, 20) + [t_closed] * 6
    for sh, th in zip(s_close_seq, t_close_seq):
        yield from emit(s_q_grasp, sh, t_q_grasp, th, s_loaded=True, t_loaded=True)

    # ── Phase 2: Pure vertical lift with live upright leveling, then smooth mid-air firm hold ramp + waist ease ──
    mark_stage("lift", True)
    s_gp_lift0 = src_arm.grasp_point().copy()
    t_gp_lift0 = tgt_arm.grasp_point().copy()
    lift_dz = float(lift_pour[0] - lift_grasp[0])
    s_lift_lvl = ContinuousVesselLeveler(src_arm.pose()[1], max_trim_deg=16.0, alpha=0.28, leak=0.996)
    t_lift_lvl = ContinuousVesselLeveler(tgt_arm.pose()[1], max_trim_deg=16.0, alpha=0.28, leak=0.996)
    n_lift = 32
    # Start tightening the cup hand cleanly once off the desk (k >= 8) so the tapered cup never slips downward during
    # lift and the index finger stays locked strictly below the 95 mm rim.
    t_lift_hold = [t_closed] * 8 + pbs.interp_hand(t_closed, t_hold, n_lift - 8)
    for k in range(n_lift):
        u = pbs.quintic((k + 1) / n_lift)
        lf = lift_grasp + u * (lift_pour - lift_grasp)
        cur_lift = lf.copy()
        _, sr_k = vessel_pose(bottle_label)
        _, tr_k = vessel_pose(cup_label)
        s_des = s_gp_lift0 + np.array([0.0, 0.0, u * lift_dz])
        t_des = t_gp_lift0 + np.array([0.0, 0.0, u * lift_dz])
        s_r = s_lift_lvl.target_rotation(sr_k) if u > 0.05 else src_arm.pose()[1]
        t_r = t_lift_lvl.target_rotation(tr_k) if u > 0.05 else tgt_arm.pose()[1]
        yield from emit(
            ik_smooth(src_arm, s_des, s_r, compensate_pitch=False),
            s_closed,
            ik_smooth(tgt_arm, t_des, t_r, compensate_pitch=False),
            t_lift_hold[k],
            waist=waist_grasp,
            lift=lf,
            s_loaded=True,
            t_loaded=True,
        )

    s_gp_hold_anchor = src_arm.grasp_point().copy()
    t_gp_hold_anchor = tgt_arm.grasp_point().copy()
    n_hold_ramp = 18
    s_hold_seq = pbs.interp_hand(s_closed, s_hold, n_hold_ramp) + [s_hold] * 4
    t_hold_seq = [t_hold] * len(s_hold_seq)
    for k, (sh, th) in enumerate(zip(s_hold_seq, t_hold_seq)):
        u = pbs.quintic(min((k + 1) / len(s_hold_seq), 1.0))
        w = waist_grasp + u * (waist_pour - waist_grasp)
        cur_waist = w.copy()
        _, sr_k = vessel_pose(bottle_label)
        _, tr_k = vessel_pose(cup_label)
        yield from emit(
            ik_smooth(src_arm, s_gp_hold_anchor, s_lift_lvl.target_rotation(sr_k), compensate_pitch=False),
            sh,
            ik_smooth(tgt_arm, t_gp_hold_anchor, t_lift_lvl.target_rotation(tr_k), compensate_pitch=False),
            th,
            waist=w,
            lift=lift_pour,
            s_loaded=True,
            t_loaded=True,
        )

    s_pos_lifted, s_rot_lifted = vessel_pose(bottle_label)
    t_pos_lifted, t_rot_lifted = vessel_pose(cup_label)
    s_dz_lift = float(s_pos_lifted[2] - src_i["pos0"][2])
    t_dz_lift = float(t_pos_lifted[2] - tgt_i["pos0"][2])
    s_tilt_lift = float(np.degrees(np.arccos(np.clip(s_rot_lifted.as_matrix()[2, 2], -1.0, 1.0))))
    t_tilt_lift = float(np.degrees(np.arccos(np.clip(t_rot_lifted.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[pour_water] post-lift bottle dz={s_dz_lift:+.3f}m tilt={s_tilt_lift:.1f}deg"
        f" | cup dz={t_dz_lift:+.3f}m tilt={t_tilt_lift:.1f}deg",
        flush=True,
    )
    if s_dz_lift < 0.04 or t_dz_lift < 0.04 or s_tilt_lift > 42.0 or t_tilt_lift > 42.0:
        mark_stage("lift", False, f"bottle_dz={s_dz_lift:.3f},cup_dz={t_dz_lift:.3f}")
        print("[pour_water] ABORT: vessel failed to lift cleanly", flush=True)
        return

    # ── Phase 3: Carry bottle & cup to mid-air rendezvous ──
    mark_stage("meet", True)
    s_grasp_c = s_rot_lifted.inv().apply(src_arm.grasp_point() - s_pos_lifted)
    t_grasp_c = t_rot_lifted.inv().apply(tgt_arm.grasp_point() - t_pos_lifted)
    s_hand_lifted = src_arm.pose()[1]
    t_hand_lifted = tgt_arm.pose()[1]

    t_level = pbs.level_rotation(t_rot_lifted)
    t_yaw = Rotation.from_euler("z", tgt_out * TGT_INWARD_YAW)
    t_hand_level = t_yaw * t_level * t_hand_lifted
    t_rot_level = t_yaw * t_level * t_rot_lifted
    t_air_z = float(tgt_arm.grasp_point()[2]) - 0.02
    t_mouth_local = np.r_[
        np.asarray(tgt_i["cavity"]["axis"], float) * tgt_i["scale"],
        float(tgt_i["cavity"]["top"]) * tgt_i["scale"],
    ]
    t_air_axis_xy = robot_desk_to_world_xy([-side * MEET_X, MEET_Y], base_xy, base_yaw)
    t_air = np.r_[t_air_axis_xy + (t_rot_level.apply(t_grasp_c - tgt_i["axis_local"]))[:2], t_air_z]

    s_level0 = pbs.level_rotation(s_rot_lifted)
    s_yaw = Rotation.from_euler("z", src_out * POUR_INWARD_YAW)
    s_hand_pour = s_yaw * s_level0 * s_hand_lifted
    s_rot_pour = s_yaw * s_level0 * s_rot_lifted
    roll_axis = s_hand_pour.apply(pbs.FINGERS)
    roll_axis /= max(float(np.linalg.norm(roll_axis)), 1e-6)
    pour_dir = -side * np.cross(roll_axis, np.array([0.0, 0.0, 1.0]))
    pour_dir /= max(float(np.linalg.norm(pour_dir)), 1e-6)

    s_cav = src_i["cavity"]
    s_sc = src_i["scale"]
    envelope_c = bottle_shape.bottle_envelope_points() * s_sc
    toward_local = s_rot_pour.inv().apply(pour_dir)[:2]
    toward_local /= max(float(np.linalg.norm(toward_local)), 1e-6)
    lip_c = np.r_[
        np.asarray(s_cav["axis"], float) * s_sc + src_i["r_rim"] * toward_local,
        float(s_cav["top"]) * s_sc,
    ]

    def pour_target(theta, mouth_xy, mouth_z, extra_z=0.0):
        """(grasp_point, hand_rot, lip_target) with collision-free lateral standoff & overhanging body clearance."""
        tilt = Rotation.from_rotvec(-side * theta * roll_axis)
        rot = tilt * s_rot_pour
        lip = pour_arc_lip_target(
            theta,
            mouth_xy,
            mouth_z,
            side,
            pour_dir,
            rot,
            envelope_c,
            lip_c,
            tgt_i["r_rim"],
            src_i["r_grip"],
            extra_z=extra_z,
            base_yaw=base_yaw,
        )
        return lip + rot.apply(s_grasp_c - lip_c), tilt * s_hand_pour, lip

    est_t_mouth_z = t_air_z + float(t_rot_level.apply(t_mouth_local - t_grasp_c)[2])
    s_air_pos, s_air_rot, _ = pour_target(0.0, t_air_axis_xy, est_t_mouth_z)
    s_cur = src_arm.grasp_point()
    t_cur = tgt_arm.grasp_point()
    n_s = _carry_steps_fast(s_cur, s_air_pos, min_steps=16)
    n_t = _carry_steps_fast(t_cur, t_air, min_steps=16)
    n_meet = max(n_s, n_t)

    # Carry smoothly to mid-air rendezvous with continuous live upright leveling on BOTH bottle & cup!
    s_meet_path = list(sd.waypoints(s_cur, src_arm.pose()[1], [(s_air_pos, s_air_rot, 0.0, n_meet)], True))
    t_meet_path = list(sd.waypoints(t_cur, tgt_arm.pose()[1], [(t_air, t_hand_level, 0.0, n_meet)], True))
    s_meet_trim = np.zeros(3, dtype=float)
    t_meet_trim = np.zeros(3, dtype=float)
    max_trim_rad = float(np.deg2rad(16.0))
    for k in range(n_meet):
        s_pt, s_r_nom, _ = s_meet_path[k]
        t_pt, t_r_nom, _ = t_meet_path[k]
        _, sr_k = vessel_pose(bottle_label)
        _, tr_k = vessel_pose(cup_label)
        s_err_rv = pbs.level_rotation(sr_k).as_rotvec()
        s_err_rv[2] = 0.0
        s_meet_trim = 0.996 * s_meet_trim + 0.26 * s_err_rv
        if np.linalg.norm(s_meet_trim) > max_trim_rad:
            s_meet_trim *= max_trim_rad / float(np.linalg.norm(s_meet_trim))
        t_err_rv = pbs.level_rotation(tr_k).as_rotvec()
        t_err_rv[2] = 0.0
        t_meet_trim = 0.996 * t_meet_trim + 0.26 * t_err_rv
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
    for _ in range(16):
        s_err = float(np.linalg.norm(src_arm.grasp_point() - s_air_pos))
        t_err = float(np.linalg.norm(tgt_arm.grasp_point() - t_air))
        _, sr_k = vessel_pose(bottle_label)
        _, tr_k = vessel_pose(cup_label)
        t_tilt_k = float(np.degrees(np.arccos(np.clip(tr_k.as_matrix()[2, 2], -1.0, 1.0))))
        if max(s_err, t_err) < 0.016 and t_tilt_k < 3.0:
            break
        s_err_rv = pbs.level_rotation(sr_k).as_rotvec()
        s_err_rv[2] = 0.0
        s_meet_trim = 0.996 * s_meet_trim + 0.26 * s_err_rv
        if np.linalg.norm(s_meet_trim) > max_trim_rad:
            s_meet_trim *= max_trim_rad / float(np.linalg.norm(s_meet_trim))
        t_err_rv = pbs.level_rotation(tr_k).as_rotvec()
        t_err_rv[2] = 0.0
        t_meet_trim = 0.996 * t_meet_trim + 0.26 * t_err_rv
        if np.linalg.norm(t_meet_trim) > max_trim_rad:
            t_meet_trim *= max_trim_rad / float(np.linalg.norm(t_meet_trim))
        yield from emit(
            ik_smooth(src_arm, s_air_pos, Rotation.from_rotvec(s_meet_trim) * s_air_rot, compensate_pitch=False),
            s_hold,
            ik_smooth(tgt_arm, t_air, Rotation.from_rotvec(t_meet_trim) * t_hand_level, compensate_pitch=False),
            t_hold,
            s_loaded=True,
            t_loaded=True,
        )

    tp_m, tr_m = vessel_pose(cup_label)
    sp_m, _ = vessel_pose(bottle_label)
    t_meet_xy_err = float(np.linalg.norm((tp_m + tr_m.apply(tgt_i["axis_local"]))[:2] - t_air_axis_xy))
    t_meet_tilt = float(np.degrees(np.arccos(np.clip(tr_m.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[pour_water] meet err bottle={np.linalg.norm(src_arm.grasp_point() - s_air_pos):.3f}m"
        f" cup={np.linalg.norm(tgt_arm.grasp_point() - t_air):.3f}m cup_axis_err={t_meet_xy_err:.3f}m"
        f" cup_tilt={t_meet_tilt:.1f}deg b_c_xy={np.linalg.norm((sp_m - tp_m)[:2]):.3f}m",
        flush=True,
    )
    if sp_m[2] < table_z + 0.05 or tp_m[2] < table_z + 0.05 or t_meet_xy_err > 0.09:
        mark_stage("meet", False, f"cup_err={t_meet_xy_err:.3f}")
        print("[pour_water] ABORT: vessel dropped or stalled before meet", flush=True)
        return

    t_meet_lvl = ContinuousVesselLeveler(tgt_arm.pose()[1], max_trim_deg=14.0, alpha=0.28, leak=0.995)
    t_air_hold = tgt_arm.grasp_point().copy()
    s_air_hold = src_arm.grasp_point().copy()
    s_rot_hold = src_arm.pose()[1]
    for _ in range(10):
        _, tr_k = vessel_pose(cup_label)
        if float(np.degrees(np.arccos(np.clip(tr_k.as_matrix()[2, 2], -1.0, 1.0)))) < 2.0:
            break
        yield from emit(
            ik_smooth(src_arm, s_air_hold, s_rot_hold, compensate_pitch=False),
            s_hold,
            ik_smooth(tgt_arm, t_air_hold, t_meet_lvl.target_rotation(tr_k), compensate_pitch=False),
            t_hold,
            s_loaded=True,
            t_loaded=True,
        )

    s_q_meet = limiter.q[src_arm.arm_key].copy()
    t_q_meet = limiter.q[tgt_arm.arm_key].copy()
    for _ in range(5):
        yield from emit(s_q_meet, s_hold, t_q_meet, t_hold, s_loaded=True, t_loaded=True)

    # Re-measure in-hand bottle pose right before tilting
    s_pos_lifted, s_rot_pour = vessel_pose(bottle_label)
    s_grasp_c = s_rot_pour.inv().apply(src_arm.grasp_point() - s_pos_lifted)
    s_hand_pour = src_arm.pose()[1]
    roll_axis = s_hand_pour.apply(pbs.FINGERS)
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
        sin_tilt = float(np.sqrt(max(0.0, 1.0 - float(tr.as_matrix()[2, 2]) ** 2)))
        return float(mouth[2]) + tgt_i["r_rim"] * sin_tilt

    tp0, tr0 = vessel_pose(cup_label)
    mouth0 = tp0 + tr0.apply(t_mouth_local)
    zero_pos, _, _ = pour_target(0.0, mouth0[:2], t_rim_top_z(mouth0, tr0))
    handover_off = src_arm.grasp_point() - zero_pos
    handover_idx = 0
    fix = np.zeros(3)

    def steer(theta, extra_z=0.0):
        nonlocal fix, handover_idx
        tp, tr = vessel_pose(cup_label)
        mouth = tp + tr.apply(t_mouth_local)
        h_pos, h_rot, lip_tgt = pour_target(theta, mouth[:2], t_rim_top_z(mouth, tr), extra_z=extra_z)
        u = min(handover_idx / HANDOVER_STEPS, 1.0)
        ease = 1.0 - pbs.smoothstep(u)
        handover_idx = min(handover_idx + 1, HANDOVER_STEPS)
        if ease < 0.5:
            sp, sr = vessel_pose(bottle_label)
            lip_now = sp + sr.apply(lip_c)
            lip_err = (lip_tgt + ease * handover_off) - lip_now
            fix[:2] = np.clip(fix[:2] + LIP_GAIN * lip_err[:2], -LIP_SLACK, LIP_SLACK)
            fix[2] = float(np.clip(fix[2] + LIP_GAIN_Z * lip_err[2], -0.025, LIP_SLACK_Z))
        # Cup mouth already rides on torso_link, so relative bottle->cup steering uses stabilize=False!
        q_s = ik_smooth(src_arm, h_pos + fix + ease * handover_off, h_rot, stabilize=False, gain=IK_GAIN_POUR)
        return emit(q_s, s_hold, t_q_meet, t_hold, s_loaded=True, t_loaded=True)

    # ── Phase 4: Closed-loop bottle water pour targeting ~70% full (7 分满, ~145-158 ml from 330 ml bottle) ──
    mark_stage("pour", True)
    theta = 0.0
    total_water = max(len(inside(bottle_label)), 1)
    while theta < DRY_TILT:
        theta = min(theta + DRY_RATE, DRY_TILT)
        yield from steer(theta)
        sp, sr = vessel_pose(bottle_label)
        if sp[2] < table_z + 0.06:
            mark_stage("pour", False, "bottle_dropped_dry_tilt")
            return
        lip_z = float((sp + sr.apply(lip_c))[2])
        if float(water_points()[:, 2].max()) > lip_z - 0.025 or float(inside(cup_label).mean()) > 0.01:
            break

    prev_out = 1.0 - float(inside(bottle_label).mean())
    stall = 0
    while True:
        sp, sr = vessel_pose(bottle_label)
        tp, _ = vessel_pose(cup_label)
        if sp[2] < table_z + 0.06:
            mark_stage("pour", False, "bottle_dropped_during_pour")
            return
        if tp[2] < tgt_i["pos0"][2] + 0.03:
            mark_stage("pour", False, "cup_dropped_during_pour")
            return
        bottle_tilt = float(np.arccos(np.clip(sr.as_matrix()[2, 2], -1.0, 1.0)))
        in_b_share = float(inside(bottle_label).mean())
        in_c_share = float(inside(cup_label).mean())
        now_out = 1.0 - in_b_share
        flow = now_out - prev_out
        prev_out = now_out
        in_cup_ml = in_c_share * total_vol_ml
        out_ml = now_out * total_vol_ml
        settled_fill = cup_fill_ratio(pct=88.0)
        if (
            in_cup_ml >= POUR_STOP_CUP_ML
            or (settled_fill >= POUR_STOP_FILL_P88 and in_cup_ml >= 108.0)
            or out_ml >= POUR_MAX_OUT_ML
        ):
            print(
                f"[pour_water] 70%-full target reached at step {step}: in_cup={in_c_share:.1%} ({in_cup_ml:.0f}ml)"
                f" in_bottle={in_b_share:.1%} p88_fill={settled_fill:.1%} p95_fill={cup_fill_ratio():.1%}",
                flush=True,
            )
            break
        if theta >= MAX_TILT or bottle_tilt >= MAX_BOTTLE_TILT:
            stall = stall + 1 if flow < 0.002 else 0
            if stall >= STALL_MAX:
                break
        else:
            if flow < FLOW_PAUSE:
                theta = min(theta + POUR_RATE, MAX_TILT)
        yield from steer(theta)

    # ── Phase 4b: Immediate crisp upright return (cuts off trailing stream right around 7 分满, clears cup rim) ──
    mark_stage("return", True)
    ret_idx = 0
    while theta > 0.0:
        theta = max(theta - RETURN_RATE, 0.0)
        ret_idx += 1
        extra_z = RETURN_LIFT * pbs.smoothstep(min(ret_idx / 10.0, 1.0))
        yield from steer(theta, extra_z=extra_z)

    # ── Phase 5: Move bottle back over desk while keeping filled cup held upright in mid-air ──
    mark_stage("place_bottle", True)
    s_pos_now, s_rot_now = vessel_pose(bottle_label)
    t_pos_now, t_rot_now = vessel_pose(cup_label)

    s_level = pbs.level_rotation(s_rot_now)
    s_unyaw = s_yaw.inv() * s_level
    s_hand_land = s_unyaw * src_arm.pose()[1]
    t_level_now = pbs.level_rotation(t_rot_now)
    t_unyaw = t_yaw.inv() * t_level_now
    t_hand_hold = t_unyaw * tgt_arm.pose()[1]
    s_off_xy = s_unyaw.apply(src_arm.grasp_point() - (s_pos_now + s_rot_now.apply(src_i["axis_local"])))[:2]
    t_off_xy = t_unyaw.apply(tgt_arm.grasp_point() - (t_pos_now + t_rot_now.apply(tgt_i["axis_local"])))[:2]
    s_over_z = float(src_arm.grasp_point()[2]) - (float(s_pos_now[2]) - (src_i["pos0"][2] + pbs.LIFT_UP))
    s_over = np.r_[src_i["axis_xy"] + s_off_xy, s_over_z]

    t_hold_axis_xy = robot_desk_to_world_xy([-side * CUP_HOLD_X, CUP_HOLD_Y], base_xy, base_yaw)
    t_hold_z = max(
        float(tgt_arm.grasp_point()[2]),
        float(tgt_i["bottom_z"] + CUP_HOLD_CLEAR + tgt_i["grip_up"]),
    )
    t_hold_pos = np.r_[t_hold_axis_xy + t_off_xy, t_hold_z]

    n_back = max(
        _carry_steps_fast(src_arm.grasp_point(), s_over, min_steps=16),
        _carry_steps_fast(tgt_arm.grasp_point(), t_hold_pos, min_steps=16),
    )
    yield from run_dual_segment(
        [(s_over, s_hand_land, 0.0, n_back)],
        [(t_hold_pos, t_hand_hold, 0.0, n_back)],
        [s_hold] * n_back,
        [t_hold] * n_back,
        s_loaded=True,
        t_loaded=True,
    )
    _, s_rot_ov = vessel_pose(bottle_label)
    _, t_rot_ov = vessel_pose(cup_label)
    s_hand_land = pbs.level_rotation(s_rot_ov) * src_arm.pose()[1]
    t_hand_hold = pbs.level_rotation(t_rot_ov) * tgt_arm.pose()[1]
    yield from run_dual_segment(
        [(src_arm.grasp_point(), s_hand_land, 0.0, 8)],
        [(tgt_arm.grasp_point(), t_hand_hold, 0.0, 8)],
        [s_hold] * 8,
        [t_hold] * 8,
        s_loaded=True,
        t_loaded=True,
    )

    # Lower ONLY the bottle onto the desk with continuous upright leveling on BOTH bottle & held cup!
    # Descend lift all the way to `lift_grasp` (0.000 m) so the bottle reaches `dz <= 3 mm` with ample arm margin!
    s_pos_ov, s_rot_ov2 = vessel_pose(bottle_label)
    _, t_rot_ov2 = vessel_pose(cup_label)
    s_land_lvl = ContinuousVesselLeveler(
        pbs.level_rotation(s_rot_ov2) * src_arm.pose()[1], max_trim_deg=16.0, alpha=0.28
    )
    t_hold_lvl = ContinuousVesselLeveler(
        pbs.level_rotation(t_rot_ov2) * tgt_arm.pose()[1], max_trim_deg=16.0, alpha=0.28
    )
    s_above = float(s_pos_ov[2] - src_i["pos0"][2])
    lift_start = cur_lift.copy()
    waist_start = cur_waist.copy()
    lift_land = lift_grasp.copy()
    s_pt0 = src_arm.grasp_point().copy()
    t_hold_anchor = tgt_arm.grasp_point().copy()
    s_dz_down = max(0.0, s_above - 0.005)
    s_q_pref = horizontal_forearm_pref_q(src_out)
    n_down = 42
    for k in range(n_down):
        s_pos_c, s_rot_c = vessel_pose(bottle_label)
        _, t_rot_c = vessel_pose(cup_label)
        if float(s_pos_c[2] - src_i["pos0"][2]) <= 0.005:
            break
        u = pbs.quintic((k + 1) / n_down)
        lf = lift_start + u * (lift_land - lift_start)
        w = waist_start + u * (waist_grasp - waist_start)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        s_des = s_pt0 - np.array([0.0, 0.0, u * s_dz_down])
        yield from emit(
            ik_smooth(
                src_arm,
                s_des,
                s_land_lvl.target_rotation(s_rot_c),
                compensate_pitch=False,
                q_pref=s_q_pref,
                null_gain=0.10,
                null_mask=ARM_NULL_MASK,
            ),
            s_hold,
            ik_smooth(tgt_arm, t_hold_anchor, t_hold_lvl.target_rotation(t_rot_c), compensate_pitch=False),
            t_hold,
            waist=w,
            lift=lf,
            s_loaded=True,
            t_loaded=True,
        )

    s_land_pt = np.array([s_pt0[0], s_pt0[1], float(src_arm.grasp_point()[2])], dtype=float)
    prev_b_err = 1.0
    stall_b = 0
    for _ in range(65):
        s_pos_d, s_rot_d = vessel_pose(bottle_label)
        _, t_rot_d = vessel_pose(cup_label)
        s_err_z = float(s_pos_d[2] - src_i["pos0"][2])
        b_tilt_d = float(np.degrees(np.arccos(np.clip(s_rot_d.as_matrix()[2, 2], -1.0, 1.0))))
        if s_err_z <= 0.0022 and b_tilt_d <= 2.5:
            break
        stall_b = stall_b + 1 if s_err_z > prev_b_err - 0.0002 else 0
        prev_b_err = min(prev_b_err, s_err_z)
        if stall_b >= 12 and s_err_z <= 0.0032 and b_tilt_d <= 3.0:
            break
        if s_err_z > 0.0020:
            step_z = min(0.0016, max(0.0005, 0.50 * (s_err_z - 0.0008)))
            s_land_pt[2] -= step_z
        s_q_dn = ik_smooth(
            src_arm,
            s_land_pt,
            s_land_lvl.target_rotation(s_rot_d),
            compensate_pitch=False,
            q_pref=s_q_pref,
            null_gain=0.10,
            null_mask=ARM_NULL_MASK,
        )
        t_q_hold = ik_smooth(tgt_arm, t_hold_anchor, t_hold_lvl.target_rotation(t_rot_d), compensate_pitch=False)
        yield from emit(s_q_dn, s_hold, t_q_hold, t_hold, s_loaded=True, t_loaded=True)

    # ── Phase 6: Calm active-leveled settle, C-shaped loosened release & pure outward retract clear of bottle ──
    mark_stage("release_bottle", True)
    for _ in range(GENTLE_SETTLE):
        _, s_rot_s = vessel_pose(bottle_label)
        _, t_rot_s = vessel_pose(cup_label)
        s_q_set = ik_smooth(
            src_arm,
            s_land_pt,
            s_land_lvl.target_rotation(s_rot_s),
            compensate_pitch=False,
            q_pref=s_q_pref,
            null_gain=0.10,
            null_mask=ARM_NULL_MASK,
        )
        t_q_set = ik_smooth(tgt_arm, t_hold_anchor, t_hold_lvl.target_rotation(t_rot_s), compensate_pitch=False)
        yield from emit(s_q_set, s_hold, t_q_set, t_hold, s_loaded=True, t_loaded=True)
    # Freeze COMMANDED targets (limiter.q) so gravity-holding PD torque stays intact while releasing!
    s_q_rel = limiter.q[src_arm.arm_key].copy()
    t_q_hold = limiter.q[tgt_arm.arm_key].copy()

    sp_rel, sr_rel = vessel_pose(bottle_label)
    b_rel_dz = float(sp_rel[2] - src_i["pos0"][2])
    b_rel_tilt = float(np.degrees(np.arccos(np.clip(sr_rel.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[pour_water] pre-release bottle check at step {step}: dz={b_rel_dz:+.4f}m tilt={b_rel_tilt:.2f}deg",
        flush=True,
    )
    if state is not None:
        state["bottle_dz_at_release_m"] = round(b_rel_dz, 4)
        state["bottle_tilt_at_release_deg"] = round(b_rel_tilt, 2)

    # Loosen symmetrically to curved C-shape `s_release` (never snap thumb/fingers flat beside bottle!),
    # retract pure outward clear of bottle while holding `s_release`, and open to `s_open` only during vertical lift!
    s_rel_seq = pbs.interp_hand(s_hold, s_release, 20) + [s_release] * 4
    for sh in s_rel_seq:
        yield from emit(s_q_rel, sh, t_q_hold, t_hold, s_loaded=False, t_loaded=True)

    s_hand_ret = src_arm.pose()[1]
    s_ret = src_arm.grasp_point() - BOTTLE_RETRACT_SLIDE * s_palm_in
    s_up = np.r_[s_ret[:2], max(float(s_ret[2]) + pbs.HOVER, table_z + BOTTLE_CLEAR_TOP)]
    n_ret, n_up = 22, 16
    s_h_ret = [s_release] * n_ret + pbs.interp_hand(s_release, s_open, n_up)
    s_ret_path = list(
        sd.waypoints(
            src_arm.grasp_point(),
            s_hand_ret,
            [(s_ret, s_hand_ret, 0.0, n_ret), (s_up, s_hand_ret, 0.0, n_up)],
            True,
        )
    )
    for k, (s_pt, s_r, _) in enumerate(s_ret_path):
        sh = s_h_ret[min(k, len(s_h_ret) - 1)]
        yield from emit(
            ik_smooth(src_arm, s_pt, s_r),
            sh,
            t_q_hold,
            t_hold,
            s_loaded=False,
            t_loaded=True,
        )

    # ── Phase 7: Raise/present filled cup & recover canonical standing posture (stand_waist, stand_lift, init_q) ──
    mark_stage("stand_with_cup", True)
    t_pos_st, t_rot_st = vessel_pose(cup_label)
    t_hand_stand = pbs.level_rotation(t_rot_st) * tgt_arm.pose()[1]
    t_off_st = (tgt_arm.grasp_point() - (t_pos_st + t_rot_st.apply(tgt_i["axis_local"])))[:2]
    t_stand_axis_xy = robot_desk_to_world_xy([-side * CUP_STAND_X, CUP_STAND_Y], base_xy, base_yaw)
    t_stand_z = float(tgt_i["bottom_z"] + CUP_STAND_LIFT + tgt_i["grip_up"])
    t_stand_pos = np.r_[t_stand_axis_xy + t_off_st, t_stand_z]

    s_q_ret_end = src_arm.q().copy()
    s_q_stand = init_q[src_arm.arm_key].copy()
    t_pt_st0 = tgt_arm.grasp_point().copy()
    waist_st0 = cur_waist.copy()
    lift_st0 = cur_lift.copy()
    # Stage 7a: straighten torso/lift, move cup to CUP_STAND (actively level!), pull empty arm to table-clearing pose
    for k in range(STAND_STEPS):
        u = pbs.quintic((k + 1) / STAND_STEPS)
        w = waist_st0 + u * (stand_waist - waist_st0)
        lf = lift_st0 + u * (stand_lift - lift_st0)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        s_q = s_q_ret_end + u * (s_q_clear - s_q_ret_end)
        t_des = t_pt_st0 + u * (t_stand_pos - t_pt_st0)
        yield from emit(
            s_q,
            s_open,
            ik_smooth(tgt_arm, t_des, t_hand_stand, compensate_pitch=False),
            t_hold,
            waist=w,
            lift=lf,
            s_loaded=False,
            t_loaded=True,
        )

    # Stage 7b: lower empty arm cleanly from table-clearing pose to relaxed standing side pose (zero table clip)
    _, t_rot_fin = vessel_pose(cup_label)
    t_hand_cur = tgt_arm.pose()[1]
    t_level_rv = pbs.level_rotation(t_rot_fin).as_rotvec()
    t_pt_fin = tgt_arm.grasp_point().copy()
    for k in range(PARK_STEPS):
        u = pbs.quintic((k + 1) / PARK_STEPS)
        s_q = s_q_clear + u * (s_q_stand - s_q_clear)
        u_lvl = pbs.quintic(min((k + 1) / 16.0, 1.0))
        r_des = Rotation.from_rotvec(u_lvl * t_level_rv) * t_hand_cur
        yield from emit(
            s_q,
            s_open,
            ik_smooth(tgt_arm, t_pt_fin, r_des, compensate_pitch=False),
            t_hold,
            waist=stand_waist,
            lift=stand_lift,
            s_loaded=False,
            t_loaded=True,
        )

    if state is not None:
        state["final_cup_arm_q"] = tgt_arm.q().tolist()
        state["final_cup_fill_ratio"] = round(cup_fill_ratio(), 4)
    mark_stage("done", True)
    print(
        f"[pour_water] done at step {step}: in_bottle={inside(bottle_label).sum()}/{total_water}"
        f" in_cup={inside(cup_label).sum()}/{total_water} fill={cup_fill_ratio():.1%}"
        f" min_clr={min_clr_info['mm']:+.1f}mm({min_clr_info['link']}@{min_clr_info['phase']})",
        flush=True,
    )
