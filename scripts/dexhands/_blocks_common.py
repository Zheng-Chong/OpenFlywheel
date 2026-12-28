"""Shared pure geometry, posture, and push-planning helpers for OpenFlywheel-Blocks dexterous-hand experts.

Used by `scripts.dexhands.blocks_sharpa` and `scripts.dexhands.blocks_wuji` so common pure logic
and shared constants stay in one place without duplicating code or introducing circular imports.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1d import scripted_demo as sd
from scripts.objects import block_patterns

NOMINAL_XY = (0.16, -0.40)  # m (|x|, y) in robot canonical desk frame
NOMINAL_Z_ABOVE_TABLE = 0.155  # m above tabletop
DEFAULT_TABLE_Z = 0.75
HAND_RATE_MAX = float(sd.REAL_GRIP_RATE)
FPS = 30.0

LIFT_CONFIRM_DZ = 0.02  # m minimum block lift required before executing place()
REACH_CLEAN_TOL = 0.35  # reach_error threshold (< 1.05 mm & < 1.05 deg)
SHOULDER_ROLL_OUTWARD_MIN = 0.14  # rad outward shoulder_roll clearance from torso
FALLBACK_PITCHES_DEG = (50.0, 44.0, 72.0, 75.0, 78.0)
THIN_BLOCK_HEIGHT = 0.024  # m threshold blocking shallower fallback pitches (< 60 deg)
ULTRA_THIN_BLOCK_HEIGHT = 0.018  # m threshold for 15 mm tiles / half-cylinders
FALLBACK_PITCH_THIN_DZ = 0.002  # m extra clearance on ultra-thin blocks at steep pitch (> 60 deg)
FALLBACK_YAW_OFFSETS_DEG = (15.0, -15.0, 22.0, -22.0)
FALLBACK_YAW_STRICT_CLEAN_DEG = 15.0
FALLBACK_YAW_OPEN_PAD_MAX = 0.015

TRAY_PLACE_XY_TOL = 0.025
TRAY_FALLBACK_YAW_OFFSETS_DEG = (15.0, -15.0, 30.0, -30.0, 45.0, -45.0)

PUSH_HOVER = 0.08  # m above tabletop during approach/reposition/retract
PUSH_BACKOFF = 0.030  # m behind block back face along -push_dir before descending
PUSH_STEP_M = 0.035  # m max advance per closed-loop push segment
PUSH_MAX_SEGMENTS = 12
PUSH_STOP_DIST = 0.017  # m from zone center: stop pushing (8 mm margin inside 25 mm strict radius)
PUSH_FOLLOW_THROUGH = 0.004  # m compliance compensation under high friction
PUSH_LATERAL_REALIGN = 0.014  # m lateral drift triggering lift-and-realign
PUSH_STALL_PROGRESS = 0.004  # m minimum distance reduction per segment before lift-and-realign recovery
PUSH_TABLE_CLEAR = 0.003  # m minimum lowest-tip clearance above tabletop during planar push
PUSH_CLOSE_CMD = 0.0
PUSH_FALLBACK_PITCHES_DEG = (72.0, 75.0, 78.0)
PUSH_YAW_OFFSETS_DEG = (0.0, 10.0, -10.0, 15.0, -15.0, 20.0, 30.0, 40.0, 45.0, 50.0)
PUSH_TORSO_ROLL_MIN = 0.20  # rad minimum outward shoulder_roll for torso-clear cross-midline push
PUSH_TORSO_YAW_MAX = 0.52  # rad maximum inward shoulder_yaw for torso-clear cross-midline push
ROW_STEP = 0.048  # m center-to-center row spacing (centered in strict ROW_GAP = (0.035, 0.065))
ARCH_LINTEL_HOVER = max(float(sd.HOVER), 0.055)  # m hover above pillar tops when placing lintel

_RIGHT_ARM_MIRROR_SIGN = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
IDLE_ARM_PARK_STEPS = 28

NATURAL_POSTURE_Q_LEFT = np.array([0.25, 0.35, -0.15, 0.05, 0.45, 0.0, 0.0], dtype=np.float64)
POSTURE_REG_WEIGHTS = np.array([0.0004, 0.0008, 0.0020, 0.0020, 0.0012, 0.0012, 0.0012], dtype=np.float64)
_POSTURE_QUAD_WEIGHTS = np.array([0.25, 0.40, 1.50, 1.50, 0.80, 0.80, 0.80], dtype=np.float64)
_MULTISTART_OFFSETS_LEFT = (
    np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    np.array([-0.15, 0.15, -0.15, 0.25, -0.20, -0.25, 0.0], dtype=np.float64),
    np.array([0.15, -0.15, 0.15, -0.20, 0.25, 0.25, 0.0], dtype=np.float64),
    np.array([0.20, 0.20, 0.20, 0.40, 0.0, -0.35, -0.20], dtype=np.float64),
)
POSTURE_TWIST_TRIGGER = 1.5
POSTURE_CONTINUITY_WEIGHT = 0.60


def _mirror_for_side(q_left: np.ndarray, side: str) -> np.ndarray:
    """Mirror a 7-DOF left-arm joint vector to the right arm when `side == 'right'`."""
    q = np.asarray(q_left, dtype=np.float64)
    return q * _RIGHT_ARM_MIRROR_SIGN if side == "right" else q.copy()


def _smoothstep(u: float) -> float:
    """Cubic Hermite smoothstep clamped to `[0, 1]`."""
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def arm_posture_cost(q: np.ndarray, side: str = "left") -> float:
    """Ergonomic naturalness penalty for a 7-DOF G1-D arm joint vector (lower is more natural)."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if q_arr.size < 7:
        return 0.0
    ql = q_arr[:7] * _RIGHT_ARM_MIRROR_SIGN if side == "right" else q_arr[:7]
    diff = ql - NATURAL_POSTURE_Q_LEFT
    cost = 0.5 * float(np.sum(_POSTURE_QUAD_WEIGHTS * diff * diff))
    sh_yaw_out = max(0.0, float(ql[2]) - 0.50)
    elbow_hi = max(0.0, float(ql[3]) - 0.78)
    elbow_lo = max(0.0, -0.55 - float(ql[3]))
    wr_roll_hi = max(0.0, abs(float(ql[4])) - 1.25)
    wr_pitch_hi = max(0.0, abs(float(ql[5])) - 1.05)
    wr_yaw_hi = max(0.0, abs(float(ql[6])) - 0.85)
    sh_roll_in = max(0.0, 0.08 - float(ql[1]))
    cost += (
        18.0 * sh_yaw_out * sh_yaw_out
        + 20.0 * elbow_hi * elbow_hi
        + 12.0 * elbow_lo * elbow_lo
        + 14.0 * wr_roll_hi * wr_roll_hi
        + 10.0 * wr_pitch_hi * wr_pitch_hi
        + 10.0 * wr_yaw_hi * wr_yaw_hi
        + 6.0 * sh_roll_in * sh_roll_in
    )
    return float(cost)


def idle_arm_park_q(
    side: str,
    arm_limits: np.ndarray | None = None,
    *,
    park_q_left: np.ndarray,
) -> np.ndarray:
    """Return a joint-limit-safe arm target that parks an unused hand outside stereo cam_head FOV."""
    q = _mirror_for_side(park_q_left, side)
    if arm_limits is not None:
        lim = np.asarray(arm_limits, dtype=np.float64).reshape(-1, 2)
        lo = lim[: q.size, 0] + float(sd.REAL_JOINT_MARGIN)
        hi = lim[: q.size, 1] - float(sd.REAL_JOINT_MARGIN)
        valid = lo <= hi
        q[: lo.size] = np.where(valid, np.clip(q[: lo.size], lo, hi), q[: lo.size])
    return q


def detect_env_hand_name(env: Any, default: str, *, check_robot_name: bool = False) -> str:
    """Return the target robot's `asset_name` (and optionally `robot_name`) from `env.robot_manager`."""
    rm = getattr(env, "robot_manager", None)
    for robot in getattr(rm, "robot_list", ()) or ():
        if getattr(robot, "type", None) == "target":
            name = getattr(robot, "asset_name", None)
            if not name and check_robot_name:
                name = getattr(robot, "robot_name", None)
            if name:
                return str(name)
    return default


def _top_rot_pitch(pitch_deg: float) -> Rotation:
    """Top-down grasp rotation with fingers tilted `pitch_deg` down (matches `sd.TOP_ROT` at 60 deg)."""
    return Rotation.from_euler("xyz", [0.0, float(pitch_deg), 90.0], degrees=True)


def _rotated_open_width(
    ext: np.ndarray,
    across: int,
    yaw_off_rad: float,
    *,
    open_pad_max: float = FALLBACK_YAW_OPEN_PAD_MAX,
) -> float:
    """Projected block span across the closing axis at `yaw_off_rad`, capped by `open_pad_max`."""
    along = 1 - across if across in (0, 1) else across
    a = abs(float(yaw_off_rad))
    proj_w = float(ext[across]) * float(np.cos(a)) + float(ext[along]) * float(np.sin(a))
    return min(proj_w, float(ext[across]) + float(open_pad_max))


def infer_table_z(
    env: Any,
    env_idx: int = 0,
    *,
    default: float = DEFAULT_TABLE_Z,
    check_room: bool = False,
) -> float:
    """Return tabletop height (m) from `env.table_z()`, layout wood blocks, or optional Room config."""
    if hasattr(env, "table_z"):
        return float(env.table_z(env_idx))
    sm = getattr(env, "scene_manager", None)
    cfg = getattr(sm, "config", None) if sm is not None else None
    env_cfg = (cfg or {}).get(f"env{env_idx}", {})
    rigid = env_cfg.get("Rigid", {})
    for entries in rigid.values():
        for entry in entries:
            cat = entry.get("category", "")
            if cat.startswith("wood_block_") and cat in block_patterns.SIZES:
                base_z = float(block_patterns.SIZES[cat][2])
                scale = entry.get("scale")
                scale_z = float(scale[2]) if scale is not None else 1.0
                return float(entry["default_pos"][2]) - base_z * scale_z / 2.0 - 1e-3
    if check_room:
        room = env_cfg.get("Room") or {}
        if "table_height" in room:
            return float(room["table_height"])
    return float(default)


def _half_extent_along(rot: Rotation, ext: np.ndarray, u: np.ndarray) -> float:
    """Half-extent of an oriented box with extents `ext` projected onto planar unit vector `u`."""
    r2 = rot.as_matrix()[:2, :2]
    return 0.5 * (abs(float(u @ r2[:, 0])) * float(ext[0]) + abs(float(u @ r2[:, 1])) * float(ext[1]))


def _park_unused_arms(robot: Any, used_arm_keys: set[str]) -> Iterator[dict[str, Any]]:
    """Park every arm on `robot` not listed in `used_arm_keys`, if `robot.park_arm` is available."""
    if not hasattr(robot, "park_arm"):
        return
    for arm in getattr(robot, "arms", ()):
        if arm.arm_key not in used_arm_keys:
            yield from robot.park_arm(arm)


def compute_push_z(
    table: float,
    block_h: float,
    low: float,
    *,
    table_clear: float = PUSH_TABLE_CLEAR,
) -> float:
    """Pinch-center Z for closed-blade planar push: clears tabletop while staying below COM."""
    h = max(0.010, float(block_h))
    return float(table) + float(low) + max(float(table_clear), min(0.25 * h, 0.006))


def push_q_torso_ok(
    q: Any,
    arm_key: str,
    *,
    roll_min: float = PUSH_TORSO_ROLL_MIN,
    yaw_max: float = PUSH_TORSO_YAW_MAX,
) -> tuple[bool, bool]:
    """Return `(strict_ok, relaxed_ok)` torso-clearance flags for a 7-DOF arm IK solution during planar push."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if q_arr.size < 7 or float(np.linalg.norm(q_arr[:7])) <= 1e-6:
        return True, True
    is_left = "left" in str(arm_key)
    roll_out = float(q_arr[1]) if is_left else -float(q_arr[1])
    yaw_in = -float(q_arr[2]) if is_left else float(q_arr[2])
    strict_ok = (roll_out >= float(roll_min)) and (yaw_in <= float(yaw_max))
    relaxed_ok = (roll_out >= float(roll_min) - 0.02) and (yaw_in <= float(yaw_max) + 0.05)
    return strict_ok, relaxed_ok


def select_push_hand_rot(
    arm: Any,
    behind_pt: np.ndarray,
    push_pt: np.ndarray,
    push_dir: np.ndarray,
    *,
    prefer: float,
    hover_z: float | None = None,
    yaw_offsets_deg: Sequence[float] = PUSH_YAW_OFFSETS_DEG,
    fallback_pitches_deg: Sequence[float] = PUSH_FALLBACK_PITCHES_DEG,
    reach_clean_tol: float = REACH_CLEAN_TOL,
    torso_roll_min: float = PUSH_TORSO_ROLL_MIN,
    torso_yaw_max: float = PUSH_TORSO_YAW_MAX,
) -> Rotation:
    """Choose a reachable, torso-clear closed-blade push orientation along `(behind_pt -> push_pt)`."""
    base = float(np.arctan2(float(push_dir[1]), float(push_dir[0]))) + np.pi / 2.0
    half_turns = sorted((sd.wrap(base), sd.wrap(base + np.pi)), key=lambda a: abs(sd.wrap(a - prefer)))
    if not hasattr(arm, "evaluate_pose"):
        return Rotation.from_euler("z", half_turns[0]) * sd.TOP_ROT

    eval_pts = [np.asarray(behind_pt, dtype=float), np.asarray(push_pt, dtype=float)]
    if hover_z is not None:
        hz = float(hover_z)
        eval_pts.append(np.array([eval_pts[0][0], eval_pts[0][1], hz], dtype=float))
        eval_pts.append(np.array([eval_pts[1][0], eval_pts[1][1], hz], dtype=float))

    outward_sign = -1.0 if "left" in str(arm.arm_key) else 1.0

    def _eval(rot_t: Rotation) -> tuple[float, float, bool, bool]:
        max_miss = 0.0
        max_pcost = 0.0
        strict_ok = True
        relaxed_ok = True
        for pt in eval_pts:
            m, pc, q_sol = arm.evaluate_pose(pt, rot_t)
            max_miss = max(max_miss, float(m))
            max_pcost = max(max_pcost, float(pc))
            s_ok, r_ok = push_q_torso_ok(
                q_sol,
                arm.arm_key,
                roll_min=torso_roll_min,
                yaw_max=torso_yaw_max,
            )
            strict_ok = strict_ok and s_ok
            relaxed_ok = relaxed_ok and r_ok
        return max_miss, max_pcost, strict_ok, relaxed_ok

    def _rank_pitch(top_p: Rotation) -> tuple[tuple[int, float, float, float], float, Rotation]:
        best_item: tuple[tuple[int, float, float, float], float, Rotation] | None = None
        for y0 in half_turns:
            for off_deg in yaw_offsets_deg:
                y = sd.wrap(y0 + outward_sign * float(np.radians(off_deg)))
                rot_t = Rotation.from_euler("z", y) * top_p
                miss, pcost, strict_ok, relaxed_ok = _eval(rot_t)
                if miss <= reach_clean_tol and strict_ok:
                    tier = 0
                elif miss <= reach_clean_tol and relaxed_ok:
                    tier = 1
                elif miss <= 1.0:
                    tier = 2
                else:
                    tier = 3
                key = (
                    tier,
                    abs(float(off_deg)) if tier < 3 else 999.0,
                    pcost + 0.35 * abs(sd.wrap(y - prefer)) if tier < 3 else miss,
                    miss,
                )
                if best_item is None or key < best_item[0]:
                    best_item = (key, miss, rot_t)
                if tier == 0 and y0 == half_turns[0]:
                    return best_item
        assert best_item is not None
        return best_item

    best = _rank_pitch(sd.TOP_ROT)
    if best[0][0] > 0:
        for pitch_deg in fallback_pitches_deg:
            cand = _rank_pitch(_top_rot_pitch(pitch_deg))
            if cand[0] < best[0]:
                best = cand
            if best[0][0] == 0:
                break
    return best[2]
