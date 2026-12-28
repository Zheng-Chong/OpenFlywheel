"""Scripted 66D-state / 63D-action mobile wholebody Sharpa Wave W01 SE experts for OpenFlywheel-Blocks (10 core tasks).

Adapts `block_pattern_demo.py`'s `PinchArm` / `PinchRobot` and M1-M3 closed-loop primitives to the 22D
Sharpa Wave W01 SE dexterous hand on G1-D with full mobile wholebody coordination and all 5 mandatory
safety guards (`.agents/skills/ofw-datagen/references/dexhand-expert.md` Section 5):
  1. Phase-0 closed-loop differential-drive approach (`x_anything_sharpa.drive_session_to_base_pose`)
     from randomized distant start pose to randomized stop zone with concurrent lift clearance gate,
     waist-pitch uprighting, stall-recovery backoff, and 6-step post-posture SysID settle.
  2. Live post-approach frame handling: `SharpaPinchArm` builds its URDF FK chain strictly from
     `torso_link -> {side}_hand_flange` (zero prismatic-joint distortion), solves `nominal` in live
     post-approach `(base_xy, base_yaw)` frame, selects arms strictly by same-side sign in local frame
     (`world_to_robot_desk_xy`), transforms canonical desk sites (`TOWER_XY`, `BUILD_XY`, `row_slots`,
     `PATTERN_ASIDE`) into live world coordinates, and emits all 63D action keys (`waist_joint_state`,
     `lift_joint_state`, `base_velocity`) on EVERY frame.
  3. Safety guards: `check_arm_torso_self_collision(cross_body_guard=True)`, `clamp_posture_for_desk_clearance`,
     `check_arm_environment_clearance`, thin-block shallow-pitch guard (`h <= 24 mm`), and 22D per-joint
     `MobileWholeBodyHandLimiter` (`<= REAL_GRIP_RATE`, 0 motion violations).
  4. Compliant Sharpa W01 SE distal pinch preload: proximal-weighted preload along `sign(q_closed - q_open)`
     for stiff `index/middle MCP_FE` (`kp=4.76`) and `thumb CMC_FE/CMC_AA/MCP_AA` (`kp=6.95/13.2/6.62`)
     compensating for soft distal `PIP/DIP` (`kp=0.9`), plus bilateral tactile contact verification.
  5. Full-open `release()` to 0 rad (`hand_openness == 1.0 >= 0.8`) in `finish()` for all 9 placement tasks
     (skipped for `g1d_pick_named_block`, which holds the block lifted) and FOV-clear idle-arm parking.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.environment.isaaclab_compat import pose_wxyz  # noqa: E402
from scripts.dexhands import (  # noqa: E402
    _blocks_common as _bc,
    block_pattern_demo as bpd,
    closed_loop_primitives as clp,
    cpu_geometry as cg,
    kinematics_preview as kp,
    pour_beans_sharpa as pbs,
    spatial_constraints as sc,
    x_anything_sharpa as xas,
)
from scripts.dexhands._blocks_common import (  # noqa: E402, F401
    _MULTISTART_OFFSETS_LEFT,
    _POSTURE_QUAD_WEIGHTS,
    _RIGHT_ARM_MIRROR_SIGN,
    ARCH_LINTEL_HOVER,
    DEFAULT_TABLE_Z,
    FALLBACK_PITCH_THIN_DZ,
    FALLBACK_PITCHES_DEG,
    FALLBACK_YAW_OFFSETS_DEG,
    FALLBACK_YAW_OPEN_PAD_MAX,
    FALLBACK_YAW_STRICT_CLEAN_DEG,
    FPS,
    HAND_RATE_MAX,
    IDLE_ARM_PARK_STEPS,
    LIFT_CONFIRM_DZ,
    NATURAL_POSTURE_Q_LEFT,
    NOMINAL_XY,
    NOMINAL_Z_ABOVE_TABLE,
    POSTURE_CONTINUITY_WEIGHT,
    POSTURE_REG_WEIGHTS,
    POSTURE_TWIST_TRIGGER,
    REACH_CLEAN_TOL,
    SHOULDER_ROLL_OUTWARD_MIN,
    THIN_BLOCK_HEIGHT,
    TRAY_FALLBACK_YAW_OFFSETS_DEG,
    TRAY_PLACE_XY_TOL,
    ULTRA_THIN_BLOCK_HEIGHT,
    _half_extent_along,
    _mirror_for_side,
    _park_unused_arms,
    _smoothstep,
    _top_rot_pitch,
    arm_posture_cost,
)
from scripts.dexhands.hand_registry import SHARPA_WAVE_SPEC  # noqa: E402
from scripts.dexhands.kinematics import origin_transform, rotation, vector  # noqa: E402
from scripts.g1d import affordance_dexhand as ad, scripted_demo as sd  # noqa: E402
from scripts.objects import block_atomic, block_intermediate as bi, block_patterns  # noqa: E402

HAND_DIM = 22
CANON_ROOM_XY = np.array([0.0, -0.30], dtype=np.float64)
CANON_ROBOT_ROOT_XY = np.array([0.0, -0.73], dtype=np.float64)
# blocks_studio tabletop front edge sits at y=-0.60 m vs ROBOT_ROOT y=-0.73 m -> 0.13 m forward at stop_y=0.
BLOCKS_DESK_FRONT_OFFSET_M = 0.13
LIFT_VMAX_SAFE = 0.072  # m/s (< motion.REAL_LIFT_VMAX=0.0765 m/s -> <= 0.0024 m/step at 30 Hz)
POST_BODY_SETTLE_STEPS = 6  # settle SysID lift/waist lag before building arm IK / Reach

# Calibrated curled precision-tip symmetric bilateral Sharpa Wave W01 SE tripod pinch (solved on
# real g1d_sharpa_wave_w01_se URDF + 27 collision STLs at standard TOP_ROT = 60 deg):
# - 86.21 mm open elastomer pad gap (>= 75 mm), -4.05 mm closed, |mcp_aa| <= 0.0293 <= 0.04 rad;
# - Closing midpoint drift <= 0.8 mm across the full 90 mm stroke (g in [0, 1]);
# - Curled distal tips (thumb_IP=0.90, index PIP/DIP=0.42/0.26, middle PIP/DIP=0.70/0.50) keep ALL THREE
#   elastomer contact patches level within ~1.7 mm right at the bottom of the fingers (contact sits ~5-11 mm
#   above table on a 15 mm thin tile while EVERY one of the 27 collision STLs clears table_z by >= +1.3 mm!).
_SHARPA_TUCK_RING_PINKY = (1.35, 0.0, 1.5, 1.15, 0.0, 1.35, 0.0, 1.5, 1.15)
_SHARPA_BLOCKS_CLOSED = (
    1.3981,
    0.0702,
    -0.2017,
    -0.0912,
    0.9000,
    1.1010,
    0.0250,
    0.4162,
    0.2581,
    0.9910,
    -0.0250,
    0.7000,
    0.5000,
) + _SHARPA_TUCK_RING_PINKY
_SHARPA_BLOCKS_OPEN = (
    1.2400,
    -0.2009,
    -0.4202,
    -0.1857,
    0.8500,
    0.6192,
    0.0250,
    0.3400,
    0.1756,
    0.4073,
    -0.0293,
    0.6500,
    0.4500,
) + _SHARPA_TUCK_RING_PINKY
SHARPA_BLOCKS = bpd._OPTIMIZED_SHARPA_PINCH._replace(
    closed=_SHARPA_BLOCKS_CLOSED,
    open=_SHARPA_BLOCKS_OPEN,
    low=0.0155,
    pad=0.004,
    shoulder_yaw_in=0.75,
)

# URDF-Jacobian-verified symmetric bilateral preload increments for Sharpa Wave W01 SE:
# Thumb inward closing is driven by CMC_AA (1, kp=13.2) + MCP_FE (2, kp=4.76) + MCP_AA (3, kp=6.62);
# do NOT push thumb_CMC_FE (0, drives downward into table) and NEVER invert thumb_IP (4).
SHARPA_PRELOAD_THUMB_CMC_AA = 0.045  # rad on j=1 (kp=13.2)
SHARPA_PRELOAD_THUMB_MCP_FE = 0.055  # rad on j=2 (kp=4.76)
SHARPA_PRELOAD_THUMB_MCP_AA = 0.030  # rad on j=3 (kp=6.62)
SHARPA_PRELOAD_MCP_FE = 0.065  # rad on stiff index/middle MCP_FE (indices 5, 9; kp=4.76)
SHARPA_PRELOAD_DISTAL = 0.060  # rad on soft distal PIP/DIP (indices 7, 8, 11, 12; kp=0.9)
SHARPA_TACTILE_FORCE_N = 1.2  # N per opposing fingertip elastomer for firm wood-block grasp
SHARPA_TACTILE_MIN_TOTAL_N = 8.0  # N minimum combined thumb+index+middle normal force before lift
SHARPA_TACTILE_CAP_N = 14.0  # N peak per-finger ceiling to stop increasing preload (never marks held dropped)
SHARPA_PRELOAD_INIT_SCALE = 0.70  # baseline preload scale during initial on-table close
SHARPA_PRELOAD_CINCH_STEP = 0.25  # adaptive preload scale increment per on-table cinch round
SHARPA_PRELOAD_MAX_SCALE = 1.80  # upper bound on compliant preload scale during adaptive cinch
SHARPA_CINCH_MAX_ROUNDS = 4  # max on-table closed-loop cinch increments before micro-lift
SHARPA_CINCH_HOLD_STEPS = 8  # sim steps per adaptive cinch increment
SHARPA_THUMB_LAG_MIN_RAD = 0.055  # min opposing finger joint lag when total normal force < 10.0 N

# With curled precision-tip SHARPA_BLOCKS, inner rubber contact pads sit ~5-11 mm below geo.point while
# worst-case fingertip STL bottom sits -15.2 mm below geo.point -> +16.5 mm keeps all 27 links >= +1.3 mm
# above table_z AND places all three opposing elastomer pads solidly on the [0..15 mm] vertical sidewalls!
THIN_GRIP_MIN_Z = 0.0165

# Extra clearance above the 2.5 cm tray rim (6 cm inner cavity) so Sharpa tucked ring/pinky clear tray walls.
TRAY_DROP_CLEAR = 0.014
TRAY_HOVER = 0.050
# Phase 2 (`g1d_push_block_to_zone`, `g1d_assemble_block_arch`, `g1d_copy_block_row_by_card`) Sharpa W01 SE constants:
# Closed 3-finger tripod pinch (`SHARPA_PUSH_CLOSE_CMD = 0.0`) acts as a compact, snag-free pusher blade with curled
# ring/pinky tucked high into the palm; fallback pitches are strictly steeper (>= 72 deg) to avoid scraping tabletop.
SHARPA_PUSH_HOVER = _bc.PUSH_HOVER
SHARPA_PUSH_BACKOFF = _bc.PUSH_BACKOFF
SHARPA_PUSH_BLADE_HALF = 0.015  # m half-thickness of closed Sharpa W01 SE fingertips along push_dir
SHARPA_PUSH_STEP_M = _bc.PUSH_STEP_M
SHARPA_PUSH_MAX_SEGMENTS = _bc.PUSH_MAX_SEGMENTS
SHARPA_PUSH_STOP_DIST = _bc.PUSH_STOP_DIST
SHARPA_PUSH_FOLLOW_THROUGH = _bc.PUSH_FOLLOW_THROUGH
SHARPA_PUSH_LATERAL_REALIGN = _bc.PUSH_LATERAL_REALIGN
SHARPA_PUSH_STALL_PROGRESS = _bc.PUSH_STALL_PROGRESS
SHARPA_PUSH_TABLE_CLEAR = _bc.PUSH_TABLE_CLEAR
SHARPA_PUSH_CLOSE_CMD = _bc.PUSH_CLOSE_CMD
SHARPA_PUSH_FALLBACK_PITCHES_DEG = _bc.PUSH_FALLBACK_PITCHES_DEG
SHARPA_PUSH_YAW_OFFSETS_DEG = _bc.PUSH_YAW_OFFSETS_DEG
SHARPA_PUSH_TORSO_ROLL_MIN = _bc.PUSH_TORSO_ROLL_MIN
SHARPA_PUSH_TORSO_YAW_MAX = _bc.PUSH_TORSO_YAW_MAX
SHARPA_ROW_STEP = _bc.ROW_STEP

# Unobstructed FOV-clear park posture matching g1d_blocks_studio_sharpa_wave_w01_se.yml init_joint_pos.
IDLE_ARM_PARK_Q_LEFT = np.array([0.80, 0.65, 0.70, -0.30, 0.0, 0.0, 0.0], dtype=np.float64)


def idle_arm_park_q(side: str, arm_limits: np.ndarray | None = None) -> np.ndarray:
    """Return a joint-limit-safe arm target that parks an unused hand outside stereo cam_head FOV."""
    return _bc.idle_arm_park_q(side, arm_limits=arm_limits, park_q_left=IDLE_ARM_PARK_Q_LEFT)


def detect_env_hand_name(env: Any, default: str = "g1d_sharpa_wave_w01_se") -> str:
    """Return the target robot's `asset_name` from `env.robot_manager`, or `default`."""
    return _bc.detect_env_hand_name(env, default=default, check_robot_name=True)


def _rotated_open_width(ext: np.ndarray, across: int, yaw_off_rad: float) -> float:
    return _bc._rotated_open_width(ext, across, yaw_off_rad, open_pad_max=FALLBACK_YAW_OPEN_PAD_MAX)


def local_to_world_xy(
    local_xy: Sequence[float],
    base_world_xy: Sequence[float],
    base_yaw: float,
    *,
    ref_root_y: float = -0.73,
) -> np.ndarray:
    """Exact inverse of `x_anything_sharpa.world_to_robot_desk_xy`: robot canonical desk XY -> world XY."""
    lx, ly = float(local_xy[0]), float(local_xy[1])
    bx, by = float(base_world_xy[0]), float(base_world_xy[1])
    dx_l = lx
    dy_l = ly - float(ref_root_y)
    c, s = math.cos(float(base_yaw)), math.sin(float(base_yaw))
    return np.array([bx + c * dx_l - s * dy_l, by + s * dx_l + c * dy_l], dtype=np.float64)


def apply_sharpa_pinch_preload(
    q_cmd: np.ndarray,
    q_closed: np.ndarray,
    q_open: np.ndarray,
    hand_limits: np.ndarray | None = None,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Add URDF-Jacobian-verified symmetric proximal-weighted compliant preload for Sharpa W01 SE.

    Biases thumb closing onto stiff `thumb_CMC_AA` (1, kp=13.2), `thumb_MCP_FE` (2, kp=4.76), and
    `thumb_MCP_AA` (3, kp=6.62) — balancing `index/middle MCP_FE` (5, 9, kp=4.76) and `PIP/DIP` (7, 8, 11, 12)
    without pushing `thumb_CMC_FE` (0, drives thumb down into tabletop) or flipping `thumb_IP` (4), while keeping
    `|mcp_aa| <= SHARPA_WAVE_SPEC.mcp_aa_safe_limit` (0.04 rad).
    """
    q_out = np.asarray(q_cmd, dtype=np.float64).reshape(HAND_DIM).copy()
    q_cl = np.asarray(q_closed, dtype=np.float64).reshape(HAND_DIM)
    q_op = np.asarray(q_open, dtype=np.float64).reshape(HAND_DIM)
    s = float(np.clip(scale, 0.0, SHARPA_PRELOAD_MAX_SCALE))
    if s <= 0.0:
        return q_out
    diff = q_cl - q_op
    thumb_gains = (
        (1, SHARPA_PRELOAD_THUMB_CMC_AA),
        (2, SHARPA_PRELOAD_THUMB_MCP_FE),
        (3, SHARPA_PRELOAD_THUMB_MCP_AA),
    )
    for j, gain in thumb_gains:
        if abs(float(diff[j])) > 1e-4:
            q_out[j] += s * gain * float(np.sign(diff[j]))
    for j in (5, 9):  # index & middle MCP_FE (kp=4.76)
        if abs(float(diff[j])) > 1e-4:
            q_out[j] += s * SHARPA_PRELOAD_MCP_FE * float(np.sign(diff[j]))
    for j in (7, 8, 11, 12):  # index & middle PIP/DIP (kp=0.9)
        if abs(float(diff[j])) > 1e-4:
            q_out[j] += s * SHARPA_PRELOAD_DISTAL * float(np.sign(diff[j]))
    # Enforce safe MCP_AA band so adjacent fingers never scissor/jam
    aa_lim = float(SHARPA_WAVE_SPEC.mcp_aa_safe_limit)
    for j_aa in SHARPA_WAVE_SPEC.mcp_aa_indices:
        q_out[j_aa] = float(np.clip(q_out[j_aa], -aa_lim, aa_lim))
    if hand_limits is not None:
        lim = np.asarray(hand_limits, dtype=np.float64).reshape(HAND_DIM, 2)
        q_out = np.clip(q_out, lim[:, 0], lim[:, 1])
    return q_out


def infer_table_z(env: Any, env_idx: int = 0) -> float:
    """Return tabletop height (m) from `env.table_z()` or layout wood blocks / Room table_height."""
    return _bc.infer_table_z(env, env_idx, default=DEFAULT_TABLE_Z, check_room=True)


def _read_saved_layout(env: Any, env_idx: int = 0) -> dict[str, Any]:
    sm = getattr(env, "scene_manager", None)
    lm = getattr(sm, "layout_manager", None) if sm is not None else None
    saved = getattr(lm, "saved_layouts", None) or []
    if env_idx < len(saved) and isinstance(saved[env_idx], Mapping):
        return dict(saved[env_idx])
    cfg = getattr(sm, "config", None) if sm is not None else None
    if isinstance(cfg, Mapping) and isinstance(cfg.get(f"env{env_idx}"), Mapping):
        return dict(cfg[f"env{env_idx}"])
    return {}


def infer_desk_transform(env: Any, env_idx: int = 0) -> tuple[np.ndarray, float]:
    """Return `(room_xy, desk_yaw_rad)` from layout `Room` (defaults to canonical `[0, -0.30], 0.0`)."""
    lay = _read_saved_layout(env, env_idx)
    room = lay.get("Room")
    if isinstance(room, Mapping) and room.get("default_pos") is not None:
        rpos = np.asarray(room["default_pos"], dtype=np.float64)[:2]
        rori = room.get("default_ori", (1.0, 0.0, 0.0, 0.0))
        ryaw = float(sd.yaw_of(sd.from_wxyz(np.asarray(rori, dtype=np.float64)).as_matrix()))
        return rpos, ryaw
    return CANON_ROOM_XY.copy(), 0.0


def desk_to_world_xy(desk_xy: Sequence[float], room_xy: Sequence[float], desk_yaw: float) -> np.ndarray:
    """Map a canonical desk-frame point (e.g. `TOWER_XY`, `BUILD_XY`) into the transformed world tabletop frame."""
    d = np.asarray(desk_xy, dtype=np.float64)[:2] - CANON_ROOM_XY
    c, s = math.cos(float(desk_yaw)), math.sin(float(desk_yaw))
    return np.array(
        [float(room_xy[0]) + c * d[0] - s * d[1], float(room_xy[1]) + s * d[0] + c * d[1]],
        dtype=np.float64,
    )


def _collect_block_obstacles(env: Any, exclude_labels: set[str] | None = None) -> list[dict[str, Any]]:
    """Build labeled world AABB obstacle dicts for scene blocks/trays (for wholebody & arm clearance guards)."""
    excl = set(exclude_labels or ())
    sm = getattr(env, "scene_manager", None)
    lm = getattr(sm, "layout_manager", None) if sm is not None else None
    if lm is None or not hasattr(lm, "get_instance_pose"):
        return []
    lay = _read_saved_layout(env, 0)
    out: list[dict[str, Any]] = []
    for entries in (lay.get("Rigid") or {}).values():
        for entry in entries:
            lbl = str(entry.get("label", ""))
            cat = str(entry.get("category", ""))
            if not lbl or lbl in excl or cat.endswith("_card") or cat == "block_mark":
                continue
            try:
                pos, quat = lm.get_instance_pose(0, label=lbl)
                p = sd.as_np(pos)
                rot = sd.from_wxyz(sd.as_np(quat))
                if hasattr(lm, "get_instance_bbox_vertices") and hasattr(lm, "get_instance_name"):
                    verts = lm.get_instance_bbox_vertices(lm.get_instance_name(0, lbl), 0)
                    wverts = p + rot.apply(verts)
                    bmin, bmax = wverts.min(axis=0), wverts.max(axis=0)
                else:
                    sz = np.asarray(
                        (entry.get("physics") or {}).get("size") or block_patterns.SIZES.get(cat, (0.03, 0.03, 0.03)),
                        dtype=np.float64,
                    )
                    bmin, bmax = p - 0.5 * sz, p + 0.5 * sz
                out.append({"label": lbl, "min": bmin.tolist(), "max": bmax.tolist()})
            except Exception:
                continue
    return out


class MobileWholeBodyHandLimiter:
    """Rate limiter for 63D-action mobile wholebody Sharpa W01 SE commands (0 motion violations).

    Enforces:
      - arm joint targets >= `REAL_JOINT_MARGIN` inside soft limits, delta <= `REAL_ARM_VMAX / fps`;
      - 22D Sharpa hand joint targets within `hand_limits`, per-joint delta <= `hand_rate` (`REAL_GRIP_RATE`);
      - waist joint targets within `WAIST_LIMITS`, delta <= `WAIST_VMAX / fps`;
      - lift joint target within `LIFT_LIMITS`, delta <= `LIFT_VMAX / fps`;
      - base velocity `[vx, vyaw]` clipped within `[-1.5, 1.5]` m/s & `[-0.6, 0.6]` rad/s;
      - ALWAYS emits `waist_joint_state`, `lift_joint_state`, and (when mobile enabled) `base_velocity`.
    """

    def __init__(
        self,
        arms: list[Any],
        init_q: dict[str, np.ndarray],
        arm_limits: dict[str, np.ndarray],
        hand_limits: dict[str, np.ndarray],
        init_hand: dict[str, np.ndarray] | None = None,
        *,
        init_waist: Sequence[float] = (0.0, 0.0),
        init_lift: float = 0.07,
        emit_body: bool = True,
        emit_base_velocity: bool = True,
        arm_vmax: float = sd.REAL_ARM_VMAX,
        joint_margin: float = sd.REAL_JOINT_MARGIN,
        hand_rate: float = HAND_RATE_MAX,
        waist_vmax: float = pbs.WAIST_VMAX,
        lift_vmax: float = LIFT_VMAX_SAFE,
        fps: float = FPS,
    ) -> None:
        self.arms = list(arms)
        self.q = {k: np.asarray(v, dtype=np.float64).copy() for k, v in init_q.items()}
        self.arm_lim = {
            k: np.asarray(lim, dtype=np.float64).reshape(-1, 2) + np.array([joint_margin, -joint_margin], dtype=float)
            for k, lim in arm_limits.items()
        }
        self.hand_lim = {k: np.asarray(lim, dtype=np.float64).reshape(-1, 2) for k, lim in hand_limits.items()}
        self.hand: dict[str, np.ndarray] = {}
        for a in self.arms:
            lim = self.hand_lim[a.grip_key]
            if init_hand is not None and a.grip_key in init_hand:
                h0 = np.asarray(init_hand[a.grip_key], dtype=np.float64).reshape(-1)
            else:
                h0 = np.zeros(lim.shape[0], dtype=np.float64)
            self.hand[a.grip_key] = np.clip(h0, lim[:, 0], lim[:, 1])
        # Initialize from exact live state[0] without pre-clipping away from state[0] (pre-clipping
        # init_lift=0.0 -> 0.002 caused frame-0 command step 0.0044 m = 0.132 m/s > 0.0765 m/s!).
        self.waist = np.asarray(init_waist, dtype=np.float64).reshape(2).copy()
        self.lift = np.asarray([float(init_lift)], dtype=np.float64)
        self.emit_body = bool(emit_body)
        self.emit_base_velocity = bool(emit_base_velocity)
        self.dq_max = float(arm_vmax) / float(fps)
        self.dh_max = float(hand_rate)
        self.dw_max = float(waist_vmax) / float(fps)
        self.dl_max = float(min(lift_vmax, LIFT_VMAX_SAFE)) / float(fps)
        self.asked_arm = 0.0
        self.asked_hand = 0.0

    @classmethod
    def from_env(
        cls,
        env: Any,
        arms: list[Any] | None = None,
        *,
        arm_vmax: float = sd.REAL_ARM_VMAX,
        joint_margin: float = sd.REAL_JOINT_MARGIN,
        hand_rate: float = HAND_RATE_MAX,
        fps: float = FPS,
    ) -> MobileWholeBodyHandLimiter:
        arm_list = (
            list(arms)
            if arms is not None
            else [sd.Arm(env, r) for r in env.robot_manager.robot_list if r.type == "target"]
        )
        init_q = {a.arm_key: a.q() for a in arm_list}
        arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in arm_list}
        hand_limits = {a.grip_key: np.asarray(a.robot.hand_limits(), dtype=np.float64) for a in arm_list}
        init_hand: dict[str, np.ndarray] = {}
        for a in arm_list:
            lim = hand_limits[a.grip_key]
            indices = getattr(a.robot, "gripper_joint_indices", None)
            if indices is not None and len(indices) == lim.shape[0]:
                h0 = sd.as_np(a.key.data.joint_pos[0, list(indices)]).reshape(-1)
            else:
                h0 = np.zeros(lim.shape[0], dtype=np.float64)
            init_hand[a.grip_key] = np.clip(h0, lim[:, 0], lim[:, 1])

        body_rb = next((a.robot for a in arm_list if hasattr(a.robot, "body_dims")), None)
        om = getattr(env, "obs_manager", None)
        rcfg = getattr(om, "robot_cfg", None) or {}
        emit_body = bool(rcfg.get("body_states", False) and body_rb is not None)
        emit_bv = bool(body_rb is not None and xas._mobile_base_recording_enabled(env, body_rb))
        init_waist = (0.0, 0.0)
        init_lift = 0.07
        if body_rb is not None and hasattr(env.robot_manager, "get_body_state"):
            bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
            init_waist = tuple(float(v) for v in bst.get("waist_joint_state", (0.0, 0.0)))
            lv = bst.get("lift_joint_state", (0.07,))
            init_lift = float(lv[0]) if isinstance(lv, Sequence | np.ndarray) else float(lv)

        return cls(
            arm_list,
            init_q,
            arm_limits,
            hand_limits,
            init_hand=init_hand,
            init_waist=init_waist,
            init_lift=init_lift,
            emit_body=emit_body,
            emit_base_velocity=emit_bv,
            arm_vmax=arm_vmax,
            joint_margin=joint_margin,
            hand_rate=hand_rate,
            fps=fps,
        )

    def __call__(self, action: dict[str, Any]) -> dict[str, Any]:
        out = dict(action)
        for a in self.arms:
            if a.arm_key in out:
                q = np.clip(np.asarray(out[a.arm_key], dtype=np.float64), *self.arm_lim[a.arm_key].T)
                step = q - self.q[a.arm_key]
                self.asked_arm = max(self.asked_arm, float(np.abs(step).max()))
                self.q[a.arm_key] = self.q[a.arm_key] + np.clip(step, -self.dq_max, self.dq_max)
                out[a.arm_key] = self.q[a.arm_key].copy()
            else:
                out[a.arm_key] = self.q[a.arm_key].copy()
            if a.grip_key in out:
                lim = self.hand_lim[a.grip_key]
                h = np.clip(np.asarray(out[a.grip_key], dtype=np.float64).reshape(-1), lim[:, 0], lim[:, 1])
                step = h - self.hand[a.grip_key]
                max_abs = float(np.abs(step).max()) if step.size else 0.0
                self.asked_hand = max(self.asked_hand, max_abs)
                scale = min(1.0, self.dh_max / max_abs) if max_abs > 0.0 else 1.0
                self.hand[a.grip_key] = np.clip(self.hand[a.grip_key] + step * scale, lim[:, 0], lim[:, 1])
                out[a.grip_key] = self.hand[a.grip_key].tolist()
            else:
                out[a.grip_key] = self.hand[a.grip_key].tolist()

        if self.emit_body or "waist_joint_state" in out:
            if "waist_joint_state" in out:
                w_tgt = np.clip(
                    np.asarray(out["waist_joint_state"], dtype=np.float64).reshape(2),
                    pbs.WAIST_LIMITS[:, 0],
                    pbs.WAIST_LIMITS[:, 1],
                )
                self.waist = self.waist + np.clip(w_tgt - self.waist, -self.dw_max, self.dw_max)
            out["waist_joint_state"] = self.waist.tolist()

        if self.emit_body or "lift_joint_state" in out:
            if "lift_joint_state" in out:
                l_tgt = np.clip(
                    np.asarray(out["lift_joint_state"], dtype=np.float64).reshape(1),
                    pbs.LIFT_LIMITS[:, 0],
                    pbs.LIFT_LIMITS[:, 1],
                )
                self.lift = np.clip(self.lift + np.clip(l_tgt - self.lift, -self.dl_max, self.dl_max), 0.0, 0.42)
            out["lift_joint_state"] = self.lift.tolist()

        if self.emit_base_velocity or "base_velocity" in out:
            bv_raw = out.get("base_velocity", (0.0, 0.0))
            vx = float(np.clip(float(bv_raw[0]), -1.5, 1.5))
            vyaw = float(np.clip(float(bv_raw[1]), -0.6, 0.6))
            out["base_velocity"] = [vx, vyaw]
        return out

    def remaining_error(self, target: dict[str, Any]) -> float:
        err = 0.0
        for a in self.arms:
            if a.arm_key in target:
                q = np.clip(np.asarray(target[a.arm_key], dtype=np.float64), *self.arm_lim[a.arm_key].T)
                err = max(err, float(np.abs(q - self.q[a.arm_key]).max()))
            if a.grip_key in target:
                lim = self.hand_lim[a.grip_key]
                h = np.clip(np.asarray(target[a.grip_key], dtype=np.float64).reshape(-1), lim[:, 0], lim[:, 1])
                err = max(err, float(np.abs(h - self.hand[a.grip_key]).max()))
        if "waist_joint_state" in target:
            w_tgt = np.clip(
                np.asarray(target["waist_joint_state"], dtype=np.float64).reshape(2),
                pbs.WAIST_LIMITS[:, 0],
                pbs.WAIST_LIMITS[:, 1],
            )
            err = max(err, float(np.abs(w_tgt - self.waist).max()))
        if "lift_joint_state" in target:
            l_tgt = np.clip(
                np.asarray(target["lift_joint_state"], dtype=np.float64).reshape(1),
                pbs.LIFT_LIMITS[:, 0],
                pbs.LIFT_LIMITS[:, 1],
            )
            err = max(err, float(np.abs(l_tgt - self.lift).max()))
        return err

    def flush(self, target: dict[str, Any], max_steps: int = 60, tol: float = 1e-4) -> Iterator[dict[str, Any]]:
        tgt = dict(target)
        if self.emit_base_velocity:
            tgt["base_velocity"] = [0.0, 0.0]
        for _ in range(max_steps):
            if self.remaining_error(tgt) <= tol:
                break
            yield self(tgt)


class _Phase0MobileSession:
    """Lightweight session adapter for `x_anything_sharpa.drive_session_to_base_pose` & wholebody posture ramp."""

    def __init__(self, env: Any, limiter: MobileWholeBodyHandLimiter) -> None:
        self.env = env
        self.limiter = limiter
        self.arms = list(limiter.arms)
        self.body_rb = next((a.robot for a in self.arms if hasattr(a.robot, "body_dims")), None)
        self.cur_waist = limiter.waist.copy()
        self.cur_lift = limiter.lift.copy()
        art_names = list(getattr(self.arms[0].key, "body_names", ()) or ()) if self.arms else []
        self._agv_idx = art_names.index("AGV_link") if "AGV_link" in art_names else None
        sm = getattr(env, "scene_manager", None)
        origins = getattr(sm, "env_origins", None) if sm is not None else None
        self._env_origin = sd.as_np(origins[0]) if origins is not None else np.zeros(3, dtype=np.float64)
        root_pos = getattr(self.body_rb, "default_root_pos", None) if self.body_rb is not None else None
        self._root0_xy = (
            np.array([float(root_pos[0]), float(root_pos[1])], dtype=np.float64)
            if root_pos is not None and len(root_pos) >= 2
            else CANON_ROBOT_ROOT_XY.copy()
        )

    def read_base_pose(self) -> tuple[float, float, float]:
        if self.body_rb is None or not hasattr(self.env.robot_manager, "get_body_state"):
            return 0.0, 0.0, 0.0
        bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        bp = bst.get("base_pose", (0.0, 0.0, 0.0))
        return float(bp[0]), float(bp[1]), float(bp[2])

    def read_base_velocity(self) -> tuple[float, float]:
        if self.body_rb is None or not hasattr(self.env.robot_manager, "get_body_state"):
            return 0.0, 0.0
        bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        bv = bst.get("base_velocity", (0.0, 0.0))
        return float(bv[0]), float(bv[1])

    def read_body_posture(self) -> tuple[np.ndarray, float]:
        if self.body_rb is None or not hasattr(self.env.robot_manager, "get_body_state"):
            return self.cur_waist.copy(), float(self.cur_lift[0])
        bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        w = np.asarray(bst.get("waist_joint_state", self.cur_waist), dtype=np.float64).reshape(2)
        lv = np.asarray(bst.get("lift_joint_state", self.cur_lift), dtype=np.float64).reshape(-1)
        return w, float(lv[0])

    def base_world_pose(self) -> tuple[np.ndarray, float]:
        bx, by, byaw = self.read_base_pose()
        if self._agv_idx is not None and self.arms:
            try:
                agv_pose = sd.as_np(pose_wxyz(self.arms[0].key.data.body_link_pose_w[0, self._agv_idx]))
                agv = agv_pose[:2] - self._env_origin[:2]
                return np.array([float(agv[0]), float(agv[1])], dtype=np.float64), byaw
            except Exception:
                pass
        return np.array([float(self._root0_xy[0] - by), float(self._root0_xy[1] + bx)], dtype=np.float64), byaw

    def emit(self, base_vel=(0.0, 0.0), lift=None, waist=None) -> Iterator[dict[str, Any]]:
        if waist is not None:
            self.cur_waist = np.clip(
                np.asarray(waist, dtype=np.float64).reshape(2),
                pbs.WAIST_LIMITS[:, 0],
                pbs.WAIST_LIMITS[:, 1],
            )
        if lift is not None:
            self.cur_lift = np.clip(
                np.asarray(lift, dtype=np.float64).reshape(1),
                pbs.LIFT_LIMITS[:, 0],
                pbs.LIFT_LIMITS[:, 1],
            )
        raw = {
            **{a.arm_key: self.limiter.q[a.arm_key].copy() for a in self.arms},
            **{a.grip_key: self.limiter.hand[a.grip_key].tolist() for a in self.arms},
            "waist_joint_state": self.cur_waist.tolist(),
            "lift_joint_state": self.cur_lift.tolist(),
            "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        }
        yield self.limiter(raw)

    def ramp_body_to(self, target_waist: np.ndarray, target_lift: float, *, settle: int = POST_BODY_SETTLE_STEPS):
        w0 = self.limiter.waist.copy()
        l0 = float(self.limiter.lift[0])
        w1 = np.clip(
            np.asarray(target_waist, dtype=np.float64).reshape(2), pbs.WAIST_LIMITS[:, 0], pbs.WAIST_LIMITS[:, 1]
        )
        l1 = float(np.clip(target_lift, pbs.LIFT_LIMITS[0, 0], pbs.LIFT_LIMITS[0, 1]))
        n_w = int(math.ceil(float(np.max(np.abs(w1 - w0))) / max(self.limiter.dw_max, 1e-6)))
        n_l = int(math.ceil(abs(l1 - l0) / max(self.limiter.dl_max, 1e-6)))
        n = max(1, n_w, n_l)
        for i in range(1, n + 1):
            u = _smoothstep(i / n)
            yield from self.emit(base_vel=(0.0, 0.0), waist=w0 + (w1 - w0) * u, lift=[l0 + (l1 - l0) * u])
        for _ in range(max(1, int(settle))):
            yield from self.emit(base_vel=(0.0, 0.0), waist=w1, lift=[l1])


def _run_phase0_mobile_and_posture(
    env: Any,
    limiter: MobileWholeBodyHandLimiter,
    *,
    info_out: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Drive Phase-0 mobile approach (if layout defines `mobile_base`) and settle safe wholebody posture."""
    sess = _Phase0MobileSession(env, limiter)
    lay = _read_saved_layout(env, 0)
    gen = lay.get("Generalization") if isinstance(lay, Mapping) else None
    mobile_meta = gen.get("mobile_base") if isinstance(gen, Mapping) else None
    table_z = infer_table_z(env)
    obstacles = _collect_block_obstacles(env)

    if (
        isinstance(mobile_meta, Mapping)
        and mobile_meta.get("stop_base") is not None
        and getattr(sess.body_rb, "mobile", False)
    ):
        sbx, sby, sbyaw = [float(v) for v in mobile_meta["stop_base"]]
        max_scene_z = float(table_z) + 0.14
        for obs in obstacles:
            if "max" in obs:
                max_scene_z = max(max_scene_z, float(obs["max"][2]))
        drive_lift = max(
            float(sess.cur_lift[0]),
            float(np.clip(max_scene_z + 0.08 - 0.96, pbs.LIFT_LIMITS[0, 0], 0.415)),
        )
        drive_waist = np.array([0.0, 0.0], dtype=np.float64)
        approach_diag = yield from xas.drive_session_to_base_pose(
            sess,
            sbx,
            sby,
            sbyaw,
            drive_lift=drive_lift,
            drive_waist=drive_waist,
        )
        approach_diag["start_desk"] = list(mobile_meta.get("start_desk") or [])
        approach_diag["stop_desk"] = list(mobile_meta.get("stop_desk") or [])
        if isinstance(info_out, dict):
            info_out["mobile_approach"] = approach_diag
        print(
            f"[blocks_sharpa] mobile_approach target={approach_diag['target_base_pose']} "
            f"final={approach_diag['final_base_pose']} pos_err={approach_diag['pos_err_m']:.3f}m "
            f"yaw_err={approach_diag['yaw_err_deg']:.1f}deg steps={approach_diag['steps']}",
            flush=True,
        )

    # Compute live post-approach desk edge distance & heading, then clamp working (waist, lift) for desk clearance.
    base_xy_live, base_yaw_live = sess.base_world_pose()
    live_stop_y_desk = 0.0
    desk_yaw_rad = float(base_yaw_live)
    if (
        isinstance(mobile_meta, Mapping)
        and isinstance(mobile_meta.get("start_desk"), list | tuple)
        and len(mobile_meta["start_desk"]) >= 3
    ):
        sy_d = float(mobile_meta["start_desk"][1])
        syaw_d = math.radians(float(mobile_meta["start_desk"][2]))
        lbx, lby, lbyaw = sess.read_base_pose()
        live_stop_y_desk = sy_d - math.sin(syaw_d) * lby + math.cos(syaw_d) * lbx
        desk_yaw_rad = syaw_d + lbyaw
    elif isinstance(mobile_meta, Mapping) and isinstance(mobile_meta.get("stop_desk"), list | tuple):
        live_stop_y_desk = float(mobile_meta["stop_desk"][1]) if len(mobile_meta["stop_desk"]) >= 2 else 0.0
        desk_yaw_rad = (
            math.radians(float(mobile_meta["stop_desk"][2]))
            if len(mobile_meta["stop_desk"]) >= 3
            else float(base_yaw_live)
        )
    desk_front_fwd_m = BLOCKS_DESK_FRONT_OFFSET_M - live_stop_y_desk

    if limiter.emit_body:
        lift_work = float(np.clip(table_z - 0.75 + 0.07, 0.02, 0.25))
        waist_pitch_work = 0.20 if live_stop_y_desk <= -0.055 else 0.14
        raw_posture = ad.WholeBodyPosture(
            waist_grasp=np.array([0.0, waist_pitch_work], dtype=np.float64),
            lift_grasp=np.array([lift_work], dtype=np.float64),
            waist_lift=np.array([0.0, min(0.14, waist_pitch_work)], dtype=np.float64),
            lift_up=np.array([float(np.clip(lift_work + 0.08, 0.02, 0.40))], dtype=np.float64),
            use_column_lift=False,
        )
        safe_posture = ad.clamp_posture_for_desk_clearance(
            raw_posture,
            base_xy_live,
            base_yaw_live,
            table_z,
            _collect_block_obstacles(env),
            desk_front_fwd_m=desk_front_fwd_m,
            desk_yaw_rad=desk_yaw_rad,
        )
        yield from sess.ramp_body_to(safe_posture.waist_grasp, float(safe_posture.lift_grasp[0]))
    return sess.base_world_pose()


class SharpaPinchArm(bpd.PinchArm):
    """`PinchArm` built strictly from `torso_link -> {side}_hand_flange` (zero prismatic-joint distortion),
    with live post-approach `(base_xy, base_yaw)` nominal IK seed, `check_arm_torso_self_collision`, and
    `check_arm_environment_clearance` guards."""

    def __init__(
        self,
        env: Any,
        robot: Any,
        geo: bpd.Geometry,
        table_z: float | None = None,
        *,
        pinch: bpd.Pinch | None = None,
        base_world_xy: Sequence[float] | None = None,
        base_yaw: float = 0.0,
        obstacles: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        sd.Arm.__init__(self, env, robot)
        self.geo = geo
        self.pinch = pinch or SHARPA_BLOCKS
        self.REACH = geo.frame.inv().apply(geo.point)
        self._side = "left" if robot.config_key == "left" else "right"
        self.table_z = infer_table_z(env) if table_z is None else float(table_z)
        self.base_world_xy = (
            CANON_ROBOT_ROOT_XY.copy() if base_world_xy is None else np.asarray(base_world_xy, dtype=np.float64)[:2]
        )
        self.base_yaw = float(base_yaw)
        self.obstacles: list[Mapping[str, Any]] = list(obstacles or ())

        # Build chain strictly from torso_link -> ee_link_name (7 revolute arm joints + fixed flange mount).
        # Avoids prismatic base/lift joints in fk() and matches check_arm_torso_self_collision's torso_link frame!
        root = ET.parse(Path(robot.robot_file) / "robot.urdf").getroot()
        parent = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain_j: list[ET.Element] = []
        link = robot.ee_link_name
        while link in parent and link != "torso_link":
            chain_j.insert(0, parent[link])
            link = parent[link].find("parent").get("link")
        names = list(self.key.joint_names)
        arm_names = [names[c] for c in self.cols]
        q_all = sd.as_np(self.key.data.joint_pos[0])
        self.chain = [
            (
                origin_transform(j.find("origin")),
                None if j.get("type") == "fixed" else vector(j.find("axis").get("xyz"), (1, 0, 0)),
                ("arm", arm_names.index(j.get("name")))
                if j.get("name") in arm_names
                else ("fixed", float(q_all[names.index(j.get("name"))]))
                if j.get("name") in names
                else ("fixed", 0.0),
            )
            for j in chain_j
        ]

        soft = sd.as_np(self.key.data.soft_joint_pos_limits[0, self.cols]).reshape(-1, 2)
        self.lim = soft + np.array([sd.REAL_JOINT_MARGIN, -sd.REAL_JOINT_MARGIN], dtype=np.float64)
        inward = -1 if self._side == "left" else 1
        roll = arm_names.index(next(n for n in arm_names if "shoulder_roll" in n))
        self.lim[roll, (1 + inward) // 2] = -inward * SHOULDER_ROLL_OUTWARD_MIN
        yaw_in = self.pinch.shoulder_yaw_in
        if yaw_in is not None:
            self.lim[arm_names.index(next(n for n in arm_names if "shoulder_yaw" in n)), (1 + inward) // 2] = (
                inward * yaw_in
            )

        self.last = None
        self.base = np.eye(4, dtype=np.float64)
        self.natural_q = np.clip(_mirror_for_side(NATURAL_POSTURE_Q_LEFT, self._side), *self.lim.T)
        self.refresh_nominal(base_world_xy=self.base_world_xy, base_yaw=self.base_yaw, table_z=self.table_z)

    def fk(self, q, axes=None):
        """When `axes is None`: `(pos, Rotation)` of ee_link in `torso_link` frame.
        When `axes` is a list: populates 7 `(joint_origin, joint_axis)` pairs in `torso_link` frame and
        returns the 4x4 homogeneous transform (matching `affordance_dexhand.check_arm_torso_self_collision`)."""
        t = np.eye(4, dtype=np.float64)
        for origin, axis, (kind, v) in self.chain:
            t = t @ origin
            if axis is not None:
                if axes is not None and kind == "arm":
                    axes.append((t[:3, 3].copy(), t[:3, :3] @ axis))
                m = np.eye(4, dtype=np.float64)
                m[:3, :3] = rotation(axis, float(q[v]) if kind == "arm" else float(v))
                t = t @ m
        if axes is not None:
            return t
        return t[:3, 3], Rotation.from_matrix(t[:3, :3])

    def _live_torso_base(self) -> np.ndarray:
        pos, rot = self.fk(self.q())
        now = np.eye(4, dtype=np.float64)
        now[:3, :3], now[:3, 3] = rot.as_matrix(), pos
        self.base = self.sim_pose() @ np.linalg.inv(now)
        return self.base

    def refresh_nominal(
        self,
        *,
        base_world_xy: Sequence[float],
        base_yaw: float,
        table_z: float,
    ) -> None:
        self.base_world_xy = np.asarray(base_world_xy, dtype=np.float64)[:2]
        self.base_yaw = float(base_yaw)
        self.table_z = float(table_z)
        self._live_torso_base()
        side = -1 if self._side == "left" else 1
        xy_w = local_to_world_xy((side * NOMINAL_XY[0], NOMINAL_XY[1]), self.base_world_xy, self.base_yaw)
        target = np.array([xy_w[0], xy_w[1], self.table_z + NOMINAL_Z_ABOVE_TABLE], dtype=np.float64)
        rot_nom = Rotation.from_euler("z", sd.PATTERN_PLACE_YAW[self.arm_key] + self.base_yaw) * sd.TOP_ROT
        err_reg = self.error(target, rot_nom, reg_weights=POSTURE_REG_WEIGHTS)
        seeds = self._structured_seeds(self.q())
        fits = [self.solve(err_reg, s) for s in seeds]
        reached = (
            [f.x for f in fits if self._pose_miss(f.fun) <= 1.0 and self._is_self_collision_free(f.x)]
            or [f.x for f in fits if self._pose_miss(f.fun) <= 1.0]
            or [f.x for f in fits if np.linalg.norm(f.fun[:3]) < bpd.IK_TOL]
            or [min(fits, key=lambda f: f.cost).x]
        )
        self.nominal = min(reached, key=lambda q: arm_posture_cost(q, self._side))

    def _side_name(self) -> str:
        return self._side

    def _natural_target(self) -> np.ndarray:
        return np.asarray(self.natural_q, dtype=np.float64)

    def _structured_seeds(self, primary: np.ndarray | None = None) -> list[np.ndarray]:
        seeds: list[np.ndarray] = []
        if primary is not None:
            seeds.append(np.asarray(primary, dtype=np.float64))
        nom = getattr(self, "nominal", None)
        if nom is not None:
            seeds.append(np.asarray(nom, dtype=np.float64))
        for off in _MULTISTART_OFFSETS_LEFT:
            s = np.clip(self.natural_q + _mirror_for_side(off, self._side), *self.lim.T)
            seeds.append(s)
        return seeds

    @staticmethod
    def _pose_miss(fun: np.ndarray) -> float:
        pos_ratio = float(np.linalg.norm(fun[:3])) / float(bpd.IK_TOL)
        if fun.size >= 6:
            rot_ratio = float(np.degrees(np.linalg.norm(fun[3:6]) / 0.1)) / 3.0
            return max(pos_ratio, rot_ratio)
        return pos_ratio

    def _is_self_collision_free(self, q: np.ndarray) -> bool:
        ok, _, _ = ad.check_arm_torso_self_collision(self, q, self._side, cross_body_guard=True)
        return bool(ok)

    def _is_env_clear(self, q: np.ndarray, obstacles: Sequence[Mapping[str, Any]] | None = None) -> bool:
        ok, _, _ = ad.check_arm_environment_clearance(
            self,
            q,
            table_z=self.table_z,
            obstacles=self.obstacles if obstacles is None else obstacles,
        )
        return bool(ok)

    def error(self, point, rot_t, pull=0.0, reg_weights=None):
        base = self._live_torso_base()
        R_b = Rotation.from_matrix(base[:3, :3])
        t_b = base[:3, 3]
        w = None if reg_weights is None else np.asarray(reg_weights, dtype=np.float64)
        q_nat = self._natural_target()

        def err(q):
            pos, rot = self.fk(q)
            p_w = base[:3, :3] @ pos + t_b
            r_w = R_b * rot * self.geo.frame
            out = np.r_[p_w + r_w.apply(self.REACH) - point, 0.1 * (rot_t * r_w.inv()).as_rotvec()]
            if pull:
                out = np.r_[out, pull * (q - self.nominal)]
            if w is not None:
                out = np.r_[out, w * (q - q_nat)]
            return out

        return err

    def evaluate_pose(
        self,
        point,
        rot_t,
        *,
        obstacles: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[float, float, np.ndarray]:
        """Evaluate `(miss, posture_cost, q_sol)` with arm-torso self-collision & tabletop clearance guards."""
        seed0 = self.q() if self.last is None else self.last
        err_reg = self.error(point, rot_t, reg_weights=POSTURE_REG_WEIGHTS)
        seeds = [seed0]
        if getattr(self, "nominal", None) is not None:
            seeds.append(np.asarray(self.nominal, dtype=np.float64))
        seeds.append(self.natural_q)
        cands = []
        for s in seeds:
            f = self.solve(err_reg, s)
            cands.append(f)
            if (
                self._pose_miss(f.fun) <= REACH_CLEAN_TOL
                and arm_posture_cost(f.x, self._side) <= POSTURE_TWIST_TRIGGER
                and self._is_self_collision_free(f.x)
                and self._is_env_clear(f.x, obstacles=obstacles)
            ):
                break
        best_reg = min(cands, key=lambda f: self._pose_miss(f.fun))
        if self._pose_miss(best_reg.fun) > 1.0:
            err_plain = self.error(point, rot_t)
            cands.append(self.solve(err_plain, best_reg.x))
        scored = []
        for f in cands:
            miss = self._pose_miss(f.fun)
            pcost = arm_posture_cost(f.x, self._side)
            sc_ok = self._is_self_collision_free(f.x)
            env_ok = self._is_env_clear(f.x, obstacles=obstacles)
            guard_pen = (0 if sc_ok else 2) + (0 if env_ok else 1)
            tier = 0 if miss <= 1.0 else 1
            scored.append((tier, guard_pen, pcost if tier == 0 else miss, miss, pcost, f.x))
        _, guard_pen, _, miss, pcost, q_sol = min(scored, key=lambda item: item[:4])
        # Penalize self-colliding pose so outer yaw/pitch search prefers collision-free alternatives
        eff_miss = float(miss) + (5.0 if guard_pen >= 2 else 0.0)
        return eff_miss, float(pcost), np.asarray(q_sol, dtype=np.float64)

    def reach_error(self, point, rot_t) -> float:
        return self.evaluate_pose(point, rot_t)[0]

    def ik(self, point, rot_t):
        seed = self.q() if self.last is None else self.last
        err_reg = self.error(point, rot_t, reg_weights=POSTURE_REG_WEIGHTS)
        best = self.solve(err_reg, seed)
        best_pos_err = float(np.linalg.norm(best.fun[:3]))
        best_pcost = arm_posture_cost(best.x, self._side)
        best_sc = self._is_self_collision_free(best.x)

        if best_pos_err > bpd.IK_TOL or best_pcost > POSTURE_TWIST_TRIGGER * 2.5 or not best_sc:
            cands = [best]
            if best_pos_err > bpd.IK_TOL:
                cands.append(self.solve(self.error(point, rot_t), best.x))
            fb_seeds: list[np.ndarray] = []
            if getattr(self, "nominal", None) is not None:
                fb_seeds.append(np.asarray(self.nominal, dtype=np.float64))
            if not fb_seeds or float(np.linalg.norm(self.natural_q - fb_seeds[0])) > 0.05:
                fb_seeds.append(self.natural_q)
            for s in fb_seeds:
                f = self.solve(err_reg, s)
                cands.append(f)
                if (
                    float(np.linalg.norm(f.fun[:3])) <= bpd.IK_TOL
                    and arm_posture_cost(f.x, self._side) <= POSTURE_TWIST_TRIGGER
                    and self._is_self_collision_free(f.x)
                ):
                    break
            if min(float(np.linalg.norm(f.fun[:3])) for f in cands) > bpd.IK_TOL:
                near = self.solve(self.error(point, rot_t, pull=bpd.IK_PULL), seed).x
                cands.append(self.solve(self.error(point, rot_t), near))
            reached_safe = [
                f for f in cands if float(np.linalg.norm(f.fun[:3])) <= bpd.IK_TOL and self._is_self_collision_free(f.x)
            ]
            reached = reached_safe or [f for f in cands if float(np.linalg.norm(f.fun[:3])) <= bpd.IK_TOL]
            if reached:
                best = min(
                    reached,
                    key=lambda f: (
                        arm_posture_cost(f.x, self._side)
                        + POSTURE_CONTINUITY_WEIGHT * float(np.linalg.norm(f.x - seed))
                    ),
                )
            else:
                best = min(
                    cands,
                    key=lambda f: (
                        0 if self._is_self_collision_free(f.x) else 1,
                        float(np.linalg.norm(f.fun[:3])),
                        arm_posture_cost(f.x, self._side),
                    ),
                )
        self.last = best.x
        return self.last


class SharpaPinchRobot(bpd.PinchRobot):
    """Mobile wholebody Sharpa Wave W01 SE `PinchRobot` across all 10 core OpenFlywheel-Blocks tasks."""

    pinch = SHARPA_BLOCKS

    def __init__(
        self,
        env: Any,
        *,
        expert_mode: str | None = None,
        base_world_xy: Sequence[float] | None = None,
        base_yaw: float = 0.0,
    ) -> None:
        self.table_z = infer_table_z(env)
        self.base_world_xy = (
            CANON_ROBOT_ROOT_XY.copy() if base_world_xy is None else np.asarray(base_world_xy, dtype=np.float64)[:2]
        )
        self.base_yaw = float(base_yaw)
        self.room_xy, self.desk_yaw = infer_desk_transform(env)
        self._pick_start_z: dict[str, float] = {}
        self._stage_outcomes: list[clp.PrimitiveOutcome] = []
        self._preload_scale: dict[str, float] = {}
        self._hand_override: dict[str, np.ndarray | None] = {}
        super().__init__(env, expert_mode=expert_mode)
        self.by_side = {("left" if a.arm_key.startswith("left") else "right"): a for a in self.arms}

    def _mode(self) -> str:
        return getattr(self, "expert_mode", "optimized")

    def _pinch_for(self, robot: Any) -> bpd.Pinch:
        if self._mode() == "baseline":
            return bpd._LEGACY_SHARPA_PINCH
        return self.pinch

    def make_arm(self, env: Any, robot: Any) -> SharpaPinchArm:
        pinch = self._pinch_for(robot)
        geo = bpd.geometry(robot, pinch)
        return SharpaPinchArm(
            env,
            robot,
            geo,
            table_z=self.table_z,
            pinch=pinch,
            base_world_xy=self.base_world_xy,
            base_yaw=self.base_yaw,
        )

    def world_to_local_xy(self, world_xy: Sequence[float]) -> np.ndarray:
        return xas.world_to_robot_desk_xy(world_xy, self.base_world_xy, self.base_yaw, ref_root_y=-0.73)

    def local_to_world_xy(self, local_xy: Sequence[float]) -> np.ndarray:
        return local_to_world_xy(local_xy, self.base_world_xy, self.base_yaw, ref_root_y=-0.73)

    def desk_to_world_xy(self, desk_xy: Sequence[float]) -> np.ndarray:
        return desk_to_world_xy(desk_xy, self.room_xy, self.desk_yaw)

    def place_yaw_for(self, arm_key: str) -> float:
        """Ergonomic `PATTERN_PLACE_YAW` rotated into the robot's live post-approach world heading."""
        return float(sd.wrap(sd.PATTERN_PLACE_YAW[arm_key] + self.base_yaw))

    def aside_point(self, arm: Any, table_z: float) -> np.ndarray:
        """Live world-frame aside hover spot on `arm`'s own side of the robot."""
        x, y, up = sd.PATTERN_ASIDE
        side = -1.0 if arm.arm_key.startswith("left") else 1.0
        xy_w = self.local_to_world_xy((side * x, y))
        return np.array([xy_w[0], xy_w[1], float(table_z) + up], dtype=np.float64)

    def arm_for_xy(self, world_xy: Sequence[float]) -> Any:
        """Rule 1: strictly select same-side arm (`x_local <= 0 -> left`, `x_local > 0 -> right`)."""
        local_xy = self.world_to_local_xy(world_xy)
        side = "left" if float(local_xy[0]) <= 0.0 else "right"
        if side in self.by_side:
            return self.by_side[side]
        return self.arms[0]

    def arm_for(self, x):
        """Compatible override accepting either a 2D/3D world point or scalar world X."""
        if isinstance(x, Sequence | np.ndarray):
            return self.arm_for_xy(x)
        # Fallback if a legacy caller passes scalar X: compare in live robot local frame at nominal table Y
        return self.arm_for_xy((float(x), float(self.local_to_world_xy((0.0, NOMINAL_XY[1]))[1])))

    def opening(self, width):
        geo = self._geo()
        pad = self._pinch_for(self.arms[0].robot).pad
        return float(np.interp(width + pad + sd.GRASP_CLEAR, geo.aperture, geo.g))

    def grip_z(self, bottom, top):
        low = self._pinch_for(self.arms[0].robot).low
        bh = float(top - bottom)
        if bh < THIN_BLOCK_HEIGHT:
            return float(bottom) + THIN_GRIP_MIN_Z + 0.45 * max(0.0, bh - 0.016)
        return max(min(float(bottom) + low + bpd.CLEAR, float(top) - bpd.TIP_IN), 0.5 * (float(bottom) + float(top)))

    def _target_hand_joints(self, arm: Any, g_val: float, *, preload_scale: float | None = None) -> np.ndarray:
        """Compute exact 22D Sharpa W01 SE joint target (including compliant proximal preload when active)."""
        lim = arm.robot.hand_limits()
        closed, opened = bpd.pinch_joints(arm.robot, self._pinch_for(arm.robot))
        rest = np.clip(0.0, lim[:, 0], lim[:, 1])
        g = float(np.clip(g_val, 0.0, 2.0))
        q = closed + g * (opened - closed) if g <= 1.0 else opened + (g - 1.0) * (rest - opened)
        scale = float(self._preload_scale.get(arm.grip_key, 0.0)) if preload_scale is None else float(preload_scale)
        if self._mode() == "optimized" and g <= 0.45 and scale > 0.0:
            return apply_sharpa_pinch_preload(q, closed, opened, lim, scale=scale)
        return np.clip(q, lim[:, 0], lim[:, 1])

    def hand_joints(self, action):
        """Expand scalar gripper command into 22D Sharpa Wave W01 SE targets with proximal-weighted preload."""
        out = dict(action)
        for arm in self.arms:
            if arm.grip_key not in out:
                continue
            override = getattr(self, "_hand_override", {}).get(arm.grip_key)
            if override is not None:
                lim = arm.robot.hand_limits()
                q_ov = np.clip(np.asarray(override, dtype=np.float64).reshape(HAND_DIM), lim[:, 0], lim[:, 1])
                out[arm.grip_key] = q_ov.tolist()
                continue
            out[arm.grip_key] = self._target_hand_joints(arm, float(out[arm.grip_key][0])).tolist()
        return out

    def _read_live_hand_q(self, arm: Any) -> np.ndarray | None:
        """Read actual 22D measured hand joint angles from `env.robot_manager`, or None if unavailable."""
        rm = getattr(self.env, "robot_manager", None)
        if rm is None or not hasattr(rm, "get_end_effector_real_val"):
            return None
        try:
            ee_res = rm.get_end_effector_real_val(robot=arm.robot, env_idx_list=[0])
            if isinstance(ee_res, Mapping) and 0 in ee_res and ee_res[0] is not None:
                arr = np.asarray(ee_res[0], dtype=np.float64).ravel()
                if arr.size == HAND_DIM and np.all(np.isfinite(arr)):
                    return arr
        except Exception:
            return None
        return None

    def _emit_stage_update(self, outcome: clp.PrimitiveOutcome | None = None) -> None:
        if outcome is not None:
            self._stage_outcomes.append(outcome)
        env = getattr(self, "env", None)
        if env is None:
            return
        outcomes = list(self._stage_outcomes)
        first_fail = next((o for o in outcomes if not o.ok), None)
        retries = sum(len(p.repair_log) for p in getattr(self, "repair_policies", {}).values())
        steps_used = int(getattr(self, "step", 0))
        step_budget = int(getattr(env, "step_lim", 0) or max(steps_used, 300))
        last_by_stage = {o.stage: o for o in outcomes}
        summary = SimpleNamespace(
            ok=(first_fail is None and bool(outcomes)),
            stages_ordered=list(bpd.PINCH_STAGES),
            passes_used=1,
            retries=retries,
            steps_used=steps_used,
            step_budget=step_budget,
            first_failed_stage=first_fail.stage if first_fail is not None else None,
            terminal_code=first_fail.code if first_fail is not None else "E_OK",
            history=outcomes,
            last_outcomes=last_by_stage,
        )
        env._dexhand_stage_summary = summary
        env._dexhand_stage_outcomes = outcomes
        cb = getattr(env, "_dexhand_stage_callback", None)
        if callable(cb):
            cb(summary, outcomes)

    def _record_stage(self, arm_key: str, outcome: clp.PrimitiveOutcome) -> None:
        ctx = getattr(self, "closed_loop_contexts", {}).get(arm_key)
        if ctx is not None:
            ctx.record(outcome)
        mon = getattr(self, "stage_monitors", {}).get(arm_key)
        if mon is not None:
            mon(outcome)
        self._emit_stage_update(outcome)

    def _needs_cinch(
        self,
        arm: Any,
        g_cmd: float,
    ) -> tuple[bool, bool, dict[str, float]]:
        """Check whether on-table bilateral contact is strong enough for lift.

        Returns `(need_cinch, at_force_cap, diag)`. Never falsely marks a high-force grasp as dropped;
        `at_force_cap=True` simply stops further preload increments so 35 g blocks are not popped out.
        """
        forces = xas.read_fingertip_forces(self.env, arm.robot)
        ctx = getattr(self, "closed_loop_contexts", {}).get(arm.arm_key)
        snap = None
        if ctx is not None:
            q_cmd = self._target_hand_joints(arm, g_cmd)
            snap, _ = self._live_snapshot(arm, ctx, q_cmd)
        thumb_lag = float(snap.joint_lag_by_finger.get("thumb", 0.0)) if snap is not None else 0.0
        opp_lag = (
            float(max(snap.joint_lag_by_finger.get("index", 0.0), snap.joint_lag_by_finger.get("middle", 0.0)))
            if snap is not None
            else 0.0
        )
        if forces is not None:
            f_arr = np.asarray(forces, dtype=np.float64).reshape(-1)
            thumb_f = float(f_arr[0]) if f_arr.size > 0 else 0.0
            opp_f = float(max(f_arr[1], f_arr[2])) if f_arr.size >= 3 else 0.0
            total_f = float(np.sum(f_arr[:3])) if f_arr.size >= 3 else float(np.sum(f_arr))
            peak_f = float(np.max(f_arr[:3])) if f_arr.size >= 3 else float(np.max(f_arr))
            diag = {
                "thumb_f": thumb_f,
                "opp_f": opp_f,
                "total_f": total_f,
                "peak_f": peak_f,
                "thumb_lag": thumb_lag,
                "opp_lag": opp_lag,
            }
            if peak_f >= SHARPA_TACTILE_CAP_N:
                return False, True, diag
            bilateral_ok = thumb_f >= SHARPA_TACTILE_FORCE_N and opp_f >= SHARPA_TACTILE_FORCE_N
            force_ok = total_f >= SHARPA_TACTILE_MIN_TOTAL_N
            lag_ok = True if snap is None else (min(thumb_lag, opp_lag) >= SHARPA_THUMB_LAG_MIN_RAD or total_f >= 10.0)
            return not (bilateral_ok and force_ok and lag_ok), False, diag
        if snap is not None:
            total_f = float(snap.total_normal_force_N or 0.0)
            diag = {"total_f": total_f, "thumb_lag": thumb_lag, "opp_lag": opp_lag}
            if total_f >= SHARPA_TACTILE_CAP_N:
                return False, True, diag
            weak = total_f < SHARPA_TACTILE_MIN_TOTAL_N and (
                thumb_lag < SHARPA_THUMB_LAG_MIN_RAD or opp_lag < SHARPA_THUMB_LAG_MIN_RAD
            )
            return weak, False, diag
        return False, False, {}

    def holding(self, arm, width, *, g_cmd: float | None = None):
        g_use = float(self.closing(width)) if g_cmd is None else float(g_cmd)
        cur_scale = float(self._preload_scale.get(arm.grip_key, 0.0))
        self._preload_scale[arm.grip_key] = max(cur_scale, SHARPA_PRELOAD_INIT_SCALE)
        if self._mode() == "baseline":
            return g_use
        ctx = getattr(self, "closed_loop_contexts", {}).get(arm.arm_key)
        mon = getattr(self, "stage_monitors", {}).get(arm.arm_key)
        forces = xas.read_fingertip_forces(self.env, arm.robot)
        if ctx is not None:
            q_cmd = self._target_hand_joints(arm, g_use)
            q_empty = self._scalar_to_joints(arm, 0.0)
            snap, q_meas = self._live_snapshot(arm, ctx, q_cmd)
            if snap is None:
                outcome = clp.PrimitiveOutcome(
                    ok=True,
                    stage="close_contact",
                    code="E_OK",
                    detail="no tactile/lag sensor; geometric hold assumed",
                    steps_used=1,
                )
                ctx.held = True
            else:
                outcome = clp.evaluate_holding(
                    ctx,
                    snapshot=snap,
                    q_cmd=q_cmd,
                    q_meas=q_meas,
                    q_empty_closed=q_empty,
                    require_thumb=True,
                    min_active_fingers=2,
                    stage="close_contact",
                )
            ctx.record(outcome)
            if mon is not None:
                mon(outcome)
            self._emit_stage_update(outcome)
            if not outcome.ok and outcome.code in ("E_NO_CONTACT", "E_LOW_OPPOSITION", "E_SLIP_OR_DROP"):
                at_cap = (
                    forces is not None and float(np.max(np.asarray(forces, dtype=float)[:3])) >= SHARPA_TACTILE_CAP_N
                )
                if not at_cap:
                    self._preload_scale[arm.grip_key] = min(
                        SHARPA_PRELOAD_MAX_SCALE, self._preload_scale[arm.grip_key] + SHARPA_PRELOAD_CINCH_STEP
                    )
                    return float(np.clip(g_use - 0.06, 0.0, 1.0))
        if forces is not None:
            f_arr = np.asarray(forces, dtype=np.float64).reshape(-1)
            peak = float(np.max(f_arr[:3])) if f_arr.size >= 3 else float(np.max(f_arr))
            thumb_ok = (float(f_arr[0]) if f_arr.size > 0 else 0.0) >= SHARPA_TACTILE_FORCE_N
            opp_ok = (float(max(f_arr[1], f_arr[2])) if f_arr.size >= 3 else 0.0) >= SHARPA_TACTILE_FORCE_N
            total_f = float(np.sum(f_arr[:3])) if f_arr.size >= 3 else float(np.sum(f_arr))
            if peak >= SHARPA_TACTILE_CAP_N:
                return g_use
            if not (thumb_ok and opp_ok) or total_f < SHARPA_TACTILE_MIN_TOTAL_N:
                self._preload_scale[arm.grip_key] = min(
                    SHARPA_PRELOAD_MAX_SCALE, self._preload_scale[arm.grip_key] + SHARPA_PRELOAD_CINCH_STEP
                )
                return float(np.clip(g_use - 0.06, 0.0, 1.0))
        return g_use

    def park_arm(self, arm: Any, *, steps: int = IDLE_ARM_PARK_STEPS) -> Iterator[dict[str, Any]]:
        """Smoothly move an unused arm in joint space to its stereo-FOV-clear park posture."""
        side = "left" if "left" in arm.arm_key else "right"
        q0 = np.asarray(self.hold[arm.arm_key], dtype=np.float64).copy()
        lim = getattr(arm, "lim", None)
        q1 = idle_arm_park_q(side, arm_limits=None)
        if lim is not None:
            lim_arr = np.asarray(lim, dtype=np.float64).reshape(-1, 2)
            q1 = np.clip(q1, lim_arr[:, 0], lim_arr[:, 1])
        dq = float(np.max(np.abs(q1 - q0)))
        if dq <= 0.04:
            self.grip[arm.grip_key] = [2.0]
            return
        n = max(int(steps), int(np.ceil(dq / 0.045)), 12)
        g0 = float(self.grip[arm.grip_key][0])
        g1 = 2.0
        for i in range(1, n + 1):
            u = _smoothstep(i / n)
            self.hold[arm.arm_key] = q0 + (q1 - q0) * u
            self.grip[arm.grip_key] = [g0 + (g1 - g0) * u]
            self.step += 1
            yield dict(self.hold) | self.grip

    def _execute_pick_sequence(
        self,
        arm: Any,
        label: str,
        hand: Rotation,
        grip: np.ndarray,
        ext: np.ndarray,
        narrow: int,
        bottom: float,
        lift: float,
        close: bool,
        *,
        open_width: float | None = None,
        fallback: bool = False,
    ):
        """Unified symmetric bilateral pick: smooth close ramp + closed-loop on-table cinch + gentle micro-lift."""
        width_open = float(ext[narrow]) if open_width is None else float(open_width)
        open_cmd = self.opening(width_open)
        self._preload_scale[arm.grip_key] = 0.0
        tag = "fallback pick" if fallback else "pick"
        print(
            f"[blocks_sharpa] {tag} {label} at {grip.round(3)} size {ext.round(3)}"
            f" width {ext[narrow]:.3f} open {open_cmd:.2f} with {arm.arm_key}",
            flush=True,
        )
        yield from self.move(
            arm,
            [
                (grip + [0.0, 0.0, lift], hand, open_cmd, 54),
                (grip, hand, open_cmd, self.DESCEND),
            ],
        )

        # Smooth 10-step bilateral close ramp (thumb + index/middle contact wood faces synchronously) + 8-step dwell
        g_cmd = float(self.closing(ext[narrow]))
        ramp_steps = 10
        for i in range(1, ramp_steps + 1):
            u = i / ramp_steps
            g_i = open_cmd + (g_cmd - open_cmd) * u
            self._preload_scale[arm.grip_key] = SHARPA_PRELOAD_INIT_SCALE * u if self._mode() == "optimized" else 0.0
            yield self._command(arm, grip, hand, g_i)
        self._preload_scale[arm.grip_key] = SHARPA_PRELOAD_INIT_SCALE if self._mode() == "optimized" else 0.0
        for _ in range(8):
            yield self._command(arm, grip, hand, g_cmd)

        # Closed-loop adaptive on-table cinch before micro-lift when bilateral force/lag is weak
        if self._mode() == "optimized" and not close:
            for rnd in range(SHARPA_CINCH_MAX_ROUNDS):
                need_cinch, at_cap, diag = self._needs_cinch(arm, g_cmd)
                if at_cap or not need_cinch:
                    break
                g_cmd = float(np.clip(g_cmd - 0.05, 0.0, 1.0))
                prev_scale = self._preload_scale.get(arm.grip_key, SHARPA_PRELOAD_INIT_SCALE)
                self._preload_scale[arm.grip_key] = float(
                    min(SHARPA_PRELOAD_MAX_SCALE, prev_scale + SHARPA_PRELOAD_CINCH_STEP)
                )
                print(
                    f"[blocks_sharpa] cinch {label} r={rnd + 1} g={g_cmd:.2f} "
                    f"scale={self._preload_scale[arm.grip_key]:.2f} diag={diag}",
                    flush=True,
                )
                for _ in range(SHARPA_CINCH_HOLD_STEPS):
                    yield self._command(arm, grip, hand, g_cmd)

        close_cmd = g_cmd if close else self.holding(arm, ext[narrow], g_cmd=g_cmd)
        # Gentle 8-step micro-lift (+25 mm) to break static table friction cleanly, then lift to carry height
        micro_dz = min(0.025, float(lift))
        lift_keys = [(grip + [0.0, 0.0, micro_dz], hand, close_cmd, 8)]
        if float(lift) > micro_dz + 1e-4:
            lift_keys.append((grip + [0.0, 0.0, float(lift)], hand, close_cmd, 26))
        yield from self.move(arm, lift_keys)
        centre, _, _, _, _ = self.object(label)
        return arm, hand, arm.pose()[1].inv().apply(centre - arm.grasp_point()), grip[2] - bottom, open_cmd, close_cmd

    def _record_post_pick_stages(self, label: str, picked_arm: Any, close_cmd: float, z_pick0: float | None) -> None:
        if self._mode() != "optimized":
            return
        pos_post, rot_post, *_ = self.object(label)
        if rot_post is not None and hasattr(picked_arm, "pose"):
            self._picked_in_hand_yaw[label] = (
                sd.yaw_of(rot_post.as_matrix()) - (picked_arm.pose()[1] * sd.TOP_ROT.inv()).as_euler("zyx")[0]
            )
        ctx = getattr(self, "closed_loop_contexts", {}).get(picked_arm.arm_key)
        if ctx is None:
            return
        dz_live = float(pos_post[2]) - float(z_pick0 if z_pick0 is not None else pos_post[2])
        q_close_cmd = self._target_hand_joints(picked_arm, close_cmd)
        q_empty_cmd = self._scalar_to_joints(picked_arm, 0.0)
        snap_post, q_meas_post = self._live_snapshot(picked_arm, ctx, q_close_cmd)
        vh_out = clp.verify_hold(
            ctx,
            snapshot=snap_post,
            q_cmd=q_close_cmd if snap_post is not None else None,
            q_meas=q_meas_post if snap_post is not None else None,
            q_empty_closed=q_empty_cmd if snap_post is not None else None,
            com=pos_post,
            obj_dropped=(dz_live < 0.015),
            steps=1,
        )
        self._record_stage(picked_arm.arm_key, vh_out)
        lift_out = clp.lift(
            ctx,
            lift_dz_m=dz_live,
            target_lift_m=LIFT_CONFIRM_DZ,
            obj_dropped=(dz_live < LIFT_CONFIRM_DZ),
            snapshot=snap_post,
            q_cmd=q_close_cmd if snap_post is not None else None,
            q_meas=q_meas_post if snap_post is not None else None,
            com=pos_post,
            steps=1,
        )
        self._record_stage(picked_arm.arm_key, lift_out)

    def pick(self, label, lift=sd.LIFT, close=False, across=None, prefer=None, period=np.pi, arm=None):
        self._block_period[label] = float(period)
        pos_init, rot_init, ext_init, bottom_init, top_init = self.object(label)
        z_pick0 = float(pos_init[2])
        self._pick_start_z[label] = z_pick0
        pattern_attr = getattr(self.env, "pattern", None)
        if pattern_attr and pattern_attr[0] is not None:
            pattern = pattern_attr[0]
            layer = dict(zip(block_patterns.labels(pattern), (z for _, _, z in pattern["pieces"]))).get(label, 0.0)
            lift += layer

        arm = arm or self.arm_for_xy(pos_init[:2])
        self._preload_scale[arm.grip_key] = 0.0
        use_fallback_hand: tuple[Any, Rotation, np.ndarray, np.ndarray, int, float, float | None] | None = None

        if prefer is not None and across is not None:
            centre, rot, ext, bottom, top = pos_init, rot_init, ext_init, bottom_init, top_init
            want = self.place_yaw_for(arm.arm_key)
            axes = rot.as_matrix()
            yaw = np.arctan2(axes[1, across], axes[0, across])
            if period:
                cands = [sd.wrap(yaw + period * k) for k in range(int(round(2 * np.pi / period)))]
            else:
                cands = [sd.wrap(want + np.radians(d)) for d in range(-90, 91, 15)]
            grip = np.r_[centre[:2], self.grip_z(bottom, top)]
            block_geom = None
            ctx_cand = getattr(self, "closed_loop_contexts", {}).get(arm.arm_key)
            q_pre = None
            if self._mode() == "optimized" and ctx_cand is not None and hasattr(arm, "geo"):
                T_blk = np.eye(4, dtype=np.float64)
                T_blk[:3, :3] = rot.as_matrix()
                T_blk[:3, 3] = centre
                block_geom = (cg.BoxGeom(half_extents=(0.5 * ext[0], 0.5 * ext[1], 0.5 * ext[2])), T_blk)
                q_pre = self._scalar_to_joints(arm, self.opening(ext[across]))

            def _eval_cand(pt_grip: np.ndarray, rot_t: Rotation) -> tuple[float, float]:
                pts = (pt_grip, pt_grip + [0, 0, lift])
                if hasattr(arm, "evaluate_pose"):
                    res_list = [arm.evaluate_pose(p, rot_t) for p in pts]
                    return max(r[0] for r in res_list), max(r[1] for r in res_list)
                return max(arm.reach_error(p, rot_t) for p in pts), 0.0

            scored = []
            for c in cands:
                rot_t = Rotation.from_euler("z", c) * sd.TOP_ROT
                miss, pcost = _eval_cand(grip, rot_t)
                preview_pen = 0.0
                if block_geom is not None and q_pre is not None and ctx_cand is not None:
                    R_ee = rot_t.as_matrix() @ arm.geo.frame.inv().as_matrix()
                    T_hover = np.eye(4, dtype=np.float64)
                    T_hover[:3, :3] = R_ee
                    T_hover[:3, 3] = (grip + [0, 0, lift]) - R_ee @ arm.geo.point
                    prev = kp.preview_grasp_kinematics(
                        ctx_cand.rig,
                        T_hover,
                        q_pre,
                        block_geom,
                        floor_z=bottom,
                        geometry_mode="capsule",
                    )
                    if not prev.clear:
                        preview_pen = 1.0
                tier = 0 if miss <= REACH_CLEAN_TOL else (1 if miss <= 1.0 else 2)
                key = (pcost + 0.35 * abs(sd.wrap(c - want))) if tier < 2 else miss
                scored.append((tier, preview_pen, key, miss, pcost, c))
            best_tier, _, _, best_miss, best_pcost, best = min(scored)

            if best_tier == 2 or best_pcost > POSTURE_TWIST_TRIGGER * 2.0:
                block_h = float(top - bottom)
                is_thin = block_h <= THIN_BLOCK_HEIGHT
                is_ultra_thin = block_h <= ULTRA_THIN_BLOCK_HEIGHT
                allowed_pitches = [p for p in FALLBACK_PITCHES_DEG if not (is_thin and p < 60.0)]
                base_score = (
                    best_tier,
                    best_pcost + 0.35 * abs(sd.wrap(best - want)) if best_tier < 2 else best_miss,
                    best_miss,
                )
                best_fb = (base_score, best_miss, best_pcost, 60.0, best, sd.TOP_ROT, grip, 0.0)
                for pitch_deg in allowed_pitches:
                    top_p = _top_rot_pitch(pitch_deg)
                    dz = FALLBACK_PITCH_THIN_DZ if (is_ultra_thin and pitch_deg > 60.0) else 0.0
                    grip_p = grip + np.array([0.0, 0.0, dz], dtype=float)
                    for c in cands:
                        rot_t = Rotation.from_euler("z", c) * top_p
                        miss, pcost = _eval_cand(grip_p, rot_t)
                        t_fb = 0 if miss <= REACH_CLEAN_TOL else (1 if miss <= 1.0 else 2)
                        if t_fb == 0 and pcost > 15.0:
                            t_fb = 1
                        sc_fb = (t_fb, pcost + 0.35 * abs(sd.wrap(c - want)) if t_fb < 2 else miss, miss)
                        if sc_fb < best_fb[0]:
                            best_fb = (sc_fb, miss, pcost, pitch_deg, c, top_p, grip_p, 0.0)
                    if best_fb[1] <= 1.0 and best_fb[2] <= POSTURE_TWIST_TRIGGER:
                        break
                if best_fb[1] > 1.0 and FALLBACK_YAW_OFFSETS_DEG:
                    yaw_pitches = (60.0, *allowed_pitches)
                    best_yfb: tuple[Any, ...] | None = None
                    for off_deg in FALLBACK_YAW_OFFSETS_DEG:
                        off_rad = float(np.radians(off_deg))
                        strict_clean = abs(float(off_deg)) > FALLBACK_YAW_STRICT_CLEAN_DEG
                        for pitch_deg in yaw_pitches:
                            top_p = sd.TOP_ROT if pitch_deg == 60.0 else _top_rot_pitch(pitch_deg)
                            dz = FALLBACK_PITCH_THIN_DZ if (is_ultra_thin and pitch_deg > 60.0) else 0.0
                            grip_p = grip + np.array([0.0, 0.0, dz], dtype=float)
                            for c in cands:
                                c_off = sd.wrap(c + off_rad)
                                rot_t = Rotation.from_euler("z", c_off) * top_p
                                miss, pcost = _eval_cand(grip_p, rot_t)
                                if strict_clean and miss > REACH_CLEAN_TOL:
                                    continue
                                t_fb = 0 if miss <= REACH_CLEAN_TOL else (1 if miss <= 1.0 else 2)
                                if t_fb == 0 and pcost > 15.0:
                                    t_fb = 1
                                sc_y = (
                                    t_fb,
                                    abs(off_deg) if t_fb < 2 else 999.0,
                                    pcost + 0.35 * abs(sd.wrap(c_off - want)) if t_fb < 2 else miss,
                                    miss,
                                )
                                if best_yfb is None or sc_y < best_yfb[0]:
                                    best_yfb = (sc_y, miss, pcost, pitch_deg, c_off, top_p, grip_p, off_rad)
                        if best_yfb is not None and best_yfb[1] <= REACH_CLEAN_TOL:
                            break
                    if best_yfb is not None and best_yfb[1] <= 1.0 and best_yfb[1] < best_fb[1]:
                        _, y_miss, y_pcost, y_pitch, y_yaw, y_top, y_grip, y_off_rad = best_yfb
                        t_y = 0 if y_miss <= REACH_CLEAN_TOL else (1 if y_miss <= 1.0 else 2)
                        sc_y_norm = (t_y, y_pcost + 0.35 * abs(sd.wrap(y_yaw - want)) if t_y < 2 else y_miss, y_miss)
                        if sc_y_norm < best_fb[0]:
                            best_fb = (sc_y_norm, y_miss, y_pcost, y_pitch, y_yaw, y_top, y_grip, y_off_rad)
                if (best_fb[3] != 60.0 or best_fb[7] != 0.0) and best_fb[0] < base_score:
                    _, fb_miss, fb_pcost, fb_pitch, fb_yaw, fb_top, fb_grip, fb_yaw_off = best_fb
                    hand = Rotation.from_euler("z", fb_yaw) * fb_top
                    open_w = _rotated_open_width(ext, across, fb_yaw_off) if fb_yaw_off != 0.0 else None
                    use_fallback_hand = (arm, hand, fb_grip, ext, across, bottom, open_w)
            if use_fallback_hand is None:
                prefer = {arm.arm_key: best}

        if self._mode() == "optimized":
            self._active_block_height = float(top_init - bottom_init)
            ctx_pick = getattr(self, "closed_loop_contexts", {}).get(arm.arm_key)
            if ctx_pick is not None:
                ctx_pick.last_outcomes.clear()
                ctx_pick.held = False
                self._record_stage(arm.arm_key, clp.pre_shape(ctx_pick, self._scalar_to_joints(arm, 1.0), steps=1))
                self._record_stage(arm.arm_key, clp.approach(ctx_pick, ik_pos_err_m=0.0, ik_rot_err_deg=0.0, steps=1))
                self._record_stage(arm.arm_key, clp.descend(ctx_pick, obj_tilt_deg=0.0, steps=1))
            col_mgr = getattr(self, "collision_managers", {}).get(arm.arm_key)
            if col_mgr is not None:
                col_mgr.enter_stage("descend", (label,))

        try:
            if use_fallback_hand is not None:
                fb_arm, fb_hand, fb_grip, fb_ext, fb_across, fb_bottom, fb_open_w = use_fallback_hand
                res = yield from self._execute_pick_sequence(
                    fb_arm,
                    label,
                    fb_hand,
                    fb_grip,
                    fb_ext,
                    fb_across,
                    fb_bottom,
                    lift,
                    close,
                    open_width=fb_open_w,
                    fallback=True,
                )
            else:
                centre, rot, ext, bottom, top = pos_init, rot_init, ext_init, bottom_init, top_init
                axes = rot.as_matrix()
                up = int(np.argmax(np.abs(axes[2])))
                narrow = across if across is not None else min((a for a in range(3) if a != up), key=lambda a: ext[a])
                yaw = float(np.arctan2(axes[1, narrow], axes[0, narrow]))
                yaw = (yaw + np.pi / 2.0) % np.pi - np.pi / 2.0
                if prefer is None:
                    if abs(yaw) > np.deg2rad(60):
                        if (arm.arm_key.startswith("right") and yaw > 0) or (
                            arm.arm_key.startswith("left") and yaw < 0
                        ):
                            yaw += -np.pi if yaw > 0 else np.pi
                else:
                    want = prefer[arm.arm_key]
                    yaw = want if not period else yaw + period * round((want - yaw) / period)
                hand = Rotation.from_euler("z", yaw) * sd.TOP_ROT
                grip = np.r_[centre[:2], self.grip_z(bottom, top)]
                res = yield from self._execute_pick_sequence(
                    arm,
                    label,
                    hand,
                    grip,
                    ext,
                    narrow,
                    bottom,
                    lift,
                    close,
                    open_width=None,
                    fallback=False,
                )
        finally:
            self._active_block_height = None

        if isinstance(res, tuple) and len(res) == 6:
            picked_arm, _picked_hand, _offset_local, _grip_height, _open_cmd, close_cmd = res
            self._record_post_pick_stages(label, picked_arm, close_cmd, z_pick0)
        return res

    def place(
        self,
        arm,
        hand,
        offset_local,
        grip_height,
        open_cmd,
        close_cmd,
        xy,
        surface,
        carry=48,
        label=None,
        hover=sd.HOVER,
        *,
        check_yaw: bool = True,
        target_yaw_rad: float = 0.0,
        xy_tol_m: float = 0.015,
    ):
        if label is not None:
            start_z = self._pick_start_z.get(label)
            if start_z is not None:
                dz = float(self.object(label)[0][2]) - start_z
                if dz < LIFT_CONFIRM_DZ:
                    print(
                        f"[blocks_sharpa] skip place({label}): "
                        f"lift {dz * 1000:.1f} mm < {LIFT_CONFIRM_DZ * 1000:.0f} mm",
                        flush=True,
                    )
                    if self._mode() == "optimized" and arm is not None:
                        self._record_stage(
                            arm.arm_key,
                            clp.PrimitiveOutcome(
                                ok=False,
                                stage="place_release",
                                code="E_SLIP_OR_DROP",
                                detail=f"skip place({label}): lift {dz * 1000:.1f} mm",
                                steps_used=0,
                            ),
                        )
                    return

        ctx = getattr(self, "closed_loop_contexts", {}).get(arm.arm_key) if arm is not None else None
        if self._mode() == "optimized" and label is not None and ctx is not None:
            period = self._block_period.get(label, np.pi / 2.0)
            xy_arr = np.asarray(xy, dtype=float)
            point = np.r_[xy_arr - hand.apply(offset_local)[:2], surface + grip_height + sd.PLACE_GAP]
            hover_pose = point + [0, 0, hover]
            yield from self.move(arm, [(hover_pose, hand, close_cmd, carry)])
            if check_yaw:
                # Let wrist PD finish catching up to `hand` before measuring live block yaw; otherwise
                # transient tracking lag gets mistaken for in-hand slip and double-counted as an overshoot.
                yield from self.move(arm, [(hover_pose, hand, close_cmd, 8)])

            cur_pos, cur_rot, *_ = self.object(label)
            cur_yaw = sd.yaw_of(cur_rot.as_matrix())
            yaw_err = ((target_yaw_rad - cur_yaw + period / 2.0) % period - period / 2.0) if period > 0 else 0.0
            upright_z = float(cur_rot.apply([0.0, 0.0, 1.0])[2])
            use_hand = hand
            extra_hover = 0.0
            policy = getattr(self, "repair_policies", {}).get(arm.arm_key)
            mon = getattr(self, "stage_monitors", {}).get(arm.arm_key)

            if check_yaw and abs(yaw_err) > np.radians(bpd.YAW_COMP_TRIGGER_DEG) and upright_z > 0.7:
                if policy is not None and abs(yaw_err) > np.radians(10.0):
                    act = policy.propose_repair(
                        "E_PLACE_TILT", stage="place_release", context_params={"measured_yaw_off": yaw_err}
                    )
                    if not act.terminal_abort:
                        repaired = sc.apply_repair_params({"place_hover_m": hover, "release_steps": 5}, act)
                        extra_hover = max(0.0, float(repaired.get("place_hover_m", hover)) - hover)
                # Apply yaw correction relative to actual live wrist yaw (not commanded `hand`) so any
                # residual PD lag is never double-counted into an overshoot on rotate_block_parallel/tower/pattern.
                actual_hand = hand
                if hasattr(arm, "pose"):
                    try:
                        live_rot = arm.pose()[1]
                        live_yaw = float((live_rot * sd.TOP_ROT.inv()).as_euler("zyx")[0])
                        actual_hand = Rotation.from_euler("z", live_yaw) * sd.TOP_ROT
                    except Exception:
                        actual_hand = hand
                cand_hand = Rotation.from_euler("z", yaw_err) * actual_hand
                gp_xy0 = np.asarray(arm.grasp_point(), dtype=float)[:2] if hasattr(arm, "grasp_point") else point[:2]
                hover_pt = np.r_[gp_xy0 + (xy_arr - cur_pos[:2]), point[2] + hover + extra_hover]
                if arm.reach_error(hover_pt, cand_hand) <= 1.25:
                    turn_steps = max(8, int(np.ceil(abs(yaw_err) / sd.PATTERN_TURN_RATE)))
                    yield from self.move(arm, [(hover_pt, cand_hand, close_cmd, turn_steps)])
                    yield from self.move(arm, [(hover_pt, cand_hand, close_cmd, 6)])
                    use_hand = cand_hand

            # Two-stage live XY + center-derived flat bottom-Z descent right onto `surface` so static
            # friction locks the block's yaw before finger release (eliminates ±10° mid-air release twist
            # on long planks in rotate_block_parallel and build_block_pattern), while clamping desc_anchor[2]
            # >= surface + THIN_GRIP_MIN_Z so all 27 Sharpa collision STLs stay >= 1.3 mm clear of the table.
            target_bottom_z = float(surface)
            h_lo = max(0.005, float(grip_height) - 0.015)
            h_hi = float(grip_height) + 0.015
            min_desc_z = float(surface) + THIN_GRIP_MIN_Z
            live_pos1, _, live_ext1, live_bot1, _ = self.object(label)
            bh_est = float(live_ext1[2]) if len(live_ext1) >= 3 else 0.0
            gp1 = np.asarray(arm.grasp_point(), dtype=float) if hasattr(arm, "grasp_point") else point.copy()
            flat_bot1 = float(live_pos1[2]) - 0.5 * bh_est if bh_est > 0.0 else float(live_bot1)
            live_h1 = float(np.clip(gp1[2] - flat_bot1, h_lo, h_hi))
            if float(hover) > 0.024:
                pre_land = np.r_[
                    gp1[:2] + (xy_arr - live_pos1[:2]),
                    max(min_desc_z + 0.018, target_bottom_z + 0.020 + live_h1),
                ]
                yield from self.move(arm, [(pre_land, use_hand, close_cmd, 20)])

            live_pos2, _, live_ext2, live_bot2, _ = self.object(label)
            bh_est2 = float(live_ext2[2]) if len(live_ext2) >= 3 else bh_est
            gp2 = np.asarray(arm.grasp_point(), dtype=float) if hasattr(arm, "grasp_point") else point.copy()
            flat_bot2 = float(live_pos2[2]) - 0.5 * bh_est2 if bh_est2 > 0.0 else float(live_bot2)
            live_h2 = float(np.clip(gp2[2] - flat_bot2, h_lo, h_hi))
            desc_anchor = np.r_[
                gp2[:2] + (xy_arr - live_pos2[:2]),
                max(min_desc_z, target_bottom_z + live_h2),
            ]
            yield from self.move(arm, [(desc_anchor, use_hand, close_cmd, 16)])
            # Brief 2-step touchdown settle so the block rests squarely on `surface` before opening.
            for _ in range(2):
                yield self._command(arm, desc_anchor, use_hand, close_cmd)

            # Synchronous zero-force impedance unload + symmetric clearance open:
            # During pinch hold, index MCP_FE elastic lag (~0.27 rad) is ~2x thumb/middle (~0.14 rad).
            # Linearly interpolating scalar `g` releases thumb/middle 2-3 frames before index, creating
            # an unbalanced off-center force couple that twists blocks +6 deg (L) / -6 deg (R).
            # Phase A ramps all 22 joints proportionally from `q_start` -> clamped `q_meas` so all three
            # fingers hit 0 rad penetration (0 N normal force) on the exact same simulation frame;
            # Phase B then opens cleanly from `q_unload` -> `q_open` in free air at bounded <= HAND_RATE_MAX.
            rel_open = float(np.clip(open_cmd, 0.0, 1.0))
            q_start = self._target_hand_joints(arm, close_cmd)
            q_open = self._target_hand_joints(arm, rel_open, preload_scale=0.0)
            q_meas = self._read_live_hand_q(arm)
            hand_ov = getattr(self, "_hand_override", None)
            if hand_ov is None:
                hand_ov = {}
                self._hand_override = hand_ov
            try:
                if q_meas is not None:
                    q_lo = np.minimum(q_start, q_open)
                    q_hi = np.maximum(q_start, q_open)
                    q_unload = np.clip(q_meas, q_lo, q_hi)
                    max_unload = float(np.max(np.abs(q_unload - q_start)))
                    if max_unload > 1e-3:
                        n_unload = max(2, int(math.ceil(max_unload / max(HAND_RATE_MAX, 1e-6))))
                        for i in range(1, n_unload + 1):
                            hand_ov[arm.grip_key] = q_start + (q_unload - q_start) * (i / n_unload)
                            yield self._command(arm, desc_anchor, use_hand, close_cmd)
                    self._preload_scale[arm.grip_key] = 0.0
                    max_open = float(np.max(np.abs(q_open - q_unload)))
                    n_open = max(4, int(math.ceil(max_open / max(HAND_RATE_MAX, 1e-6))))
                    for i in range(1, n_open + 1):
                        hand_ov[arm.grip_key] = q_unload + (q_open - q_unload) * (i / n_open)
                        yield self._command(arm, desc_anchor, use_hand, rel_open)
                else:
                    self._preload_scale[arm.grip_key] = 0.0
                    n_open = 6
                    for i in range(1, n_open + 1):
                        g_i = float(close_cmd) + (rel_open - float(close_cmd)) * (i / n_open)
                        yield self._command(arm, desc_anchor, use_hand, g_i)
            finally:
                hand_ov[arm.grip_key] = None
            for _ in range(4):
                yield self._command(arm, desc_anchor, use_hand, rel_open)
            yield from self.move(
                arm,
                [(desc_anchor + [0.0, 0.0, hover], use_hand, rel_open, 24)],
            )

            end_pos, end_rot, *_ = self.object(label)
            final_xy_err = float(np.linalg.norm(end_pos[:2] - xy_arr))
            final_yaw = sd.yaw_of(end_rot.as_matrix())
            final_yaw_err_deg = (
                abs(float(np.degrees((target_yaw_rad - final_yaw + period / 2.0) % period - period / 2.0)))
                if period > 0
                else 0.0
            )
            place_out = clp.place_release(
                ctx,
                xy_err_m=final_xy_err,
                z_err_m=0.0,
                tilt_deg=final_yaw_err_deg if check_yaw else 0.0,
                xy_tol_m=xy_tol_m,
                tilt_tol_deg=bpd.YAW_SLIP_TOL_DEG,
                steps=1,
            )
            ctx.record(place_out)
            if mon is not None:
                mon(place_out)
            self._emit_stage_update(place_out)
        else:
            self._preload_scale[arm.grip_key] = 0.0
            yield from sd.Robot.place(
                self,
                arm,
                hand,
                offset_local,
                grip_height,
                open_cmd,
                close_cmd,
                xy,
                surface,
                carry=carry,
                label=label,
                hover=hover,
            )

    def finish(self):
        """Finish background arm motions, then open both hands fully to 0 rad (`hand_openness == 1.0 >= 0.8`)."""
        for arm in self.arms:
            self._preload_scale[arm.grip_key] = 0.0
        yield from super().finish()
        yield from self.release()


def _atomic_pick_mobile(robot: SharpaPinchRobot, label: str, lift: float = sd.HOVER, arm: Any = None):
    """Top grasp of `label` across its local Y by its live same-side arm in robot local frame."""
    cat = sd.layout_entry(robot.env, label)["category"]
    centre = robot.object(label)[0]
    pick_arm = arm or robot.arm_for_xy(centre[:2])
    local_xy = robot.world_to_local_xy(centre[:2])
    period = np.radians(min(block_patterns.YAW_PERIOD[cat], 180))
    prefer_local = np.radians(block_patterns.grip_yaw(float(local_xy[0]), float(local_xy[1])))
    prefer_world = sd.wrap(prefer_local + robot.base_yaw)
    return (
        yield from robot.pick(
            label,
            lift=lift,
            across=1,
            prefer=dict.fromkeys(robot.home, prefer_world),
            period=period,
            arm=pick_arm,
        )
    )


def _place_turned_mobile(
    robot: SharpaPinchRobot,
    grasp: tuple[Any, ...],
    target: Sequence[float],
    surface: float,
    label: str,
    *,
    target_yaw_rad: float = 0.0,
    check_yaw: bool = True,
) -> Iterator[dict[str, Any]]:
    """Set held block down at `target` on `surface` with block yaw aligned to `target_yaw_rad` (mod symmetry)
    and wrist yaw near live `robot.place_yaw_for(arm.arm_key)`."""
    arm, hand, offset, grip_height, _open_cmd, close_cmd = grasp
    yaw = (hand * sd.TOP_ROT.inv()).as_euler("zyx")[0]
    period = np.radians(min(block_patterns.YAW_PERIOD[sd.layout_entry(robot.env, label)["category"]], 180))
    in_hand = sd.yaw_of(robot.object(label)[1].as_matrix()) - (arm.pose()[1] * sd.TOP_ROT.inv()).as_euler("zyx")[0]
    final = robot.place_yaw_for(arm.arm_key)
    if period:
        off = (final + in_hand - target_yaw_rad + period / 2.0) % period - period / 2.0
        final -= off
    turn = sd.wrap(final - yaw)
    held = Rotation.from_euler("z", final) * sd.TOP_ROT
    carry = max(48, int(np.ceil(abs(turn) / sd.PATTERN_TURN_RATE)))
    yield from robot.place(
        arm,
        held,
        offset,
        grip_height,
        sd.TURNED_RELEASE,
        close_cmd,
        target,
        surface,
        carry=carry,
        label=label,
        check_yaw=check_yaw,
        target_yaw_rad=target_yaw_rad,
    )


def _atomic_done_mobile(robot: SharpaPinchRobot, arm: Any, table_z: float) -> Iterator[dict[str, Any]]:
    robot.send_aside(arm, robot.aside_point(arm, table_z), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def _select_tray_slot_local(free_slots: list[int], arm_side: str, tray_local_x: float) -> int:
    """Same-side tray prefers near slot 1; cross-midline tray prefers far slot 0 (computed in live local frame)."""
    if not free_slots:
        return 0
    if len(free_slots) > 1:
        same_side = (arm_side == "left" and tray_local_x <= 0.0) or (arm_side == "right" and tray_local_x > 0.0)
        preferred = 1 if same_side else 0
        if preferred in free_slots:
            free_slots.remove(preferred)
            return preferred
    return free_slots.pop(0)


def _place_in_tray_mobile(
    robot: SharpaPinchRobot,
    grasp: tuple[Any, ...],
    target_xy: np.ndarray,
    rim: float,
    label: str,
) -> Iterator[dict[str, Any]]:
    arm, hand, offset, grip_height, _open_cmd, close_cmd = grasp
    yaw = (hand * sd.TOP_ROT.inv()).as_euler("zyx")[0]
    period = np.radians(min(block_patterns.YAW_PERIOD[sd.layout_entry(robot.env, label)["category"]], 180))
    in_hand = sd.yaw_of(robot.object(label)[1].as_matrix()) - (arm.pose()[1] * sd.TOP_ROT.inv()).as_euler("zyx")[0]
    final = robot.place_yaw_for(arm.arm_key)
    if period:
        off = (final + in_hand - robot.desk_yaw + period / 2.0) % period - period / 2.0
        final -= off
    turn = sd.wrap(final - yaw)
    held = Rotation.from_euler("z", final) * sd.TOP_ROT
    xy_arr = np.asarray(target_xy, dtype=float)
    surface = float(rim) + TRAY_DROP_CLEAR
    if hasattr(arm, "evaluate_pose"):

        def _tray_miss(rot_cand: Rotation) -> float:
            pt = np.r_[xy_arr - rot_cand.apply(offset)[:2], surface + grip_height + sd.PLACE_GAP]
            return max(arm.evaluate_pose(pt, rot_cand)[0], arm.evaluate_pose(pt + [0, 0, TRAY_HOVER], rot_cand)[0])

        base_miss = _tray_miss(held)
        if base_miss > 1.0:
            best_cand = (base_miss, held, turn)
            for off_deg in TRAY_FALLBACK_YAW_OFFSETS_DEG:
                cand_yaw = sd.wrap(final + np.radians(off_deg))
                cand_turn = sd.wrap(cand_yaw - yaw)
                for top_p in (sd.TOP_ROT, _top_rot_pitch(72.0)):
                    cand_rot = Rotation.from_euler("z", cand_yaw) * top_p
                    m = _tray_miss(cand_rot)
                    if m < best_cand[0]:
                        best_cand = (m, cand_rot, cand_turn)
                if best_cand[0] <= REACH_CLEAN_TOL:
                    break
            if best_cand[0] < base_miss:
                held, turn = best_cand[1], best_cand[2]
    carry = max(48, int(np.ceil(abs(turn) / sd.PATTERN_TURN_RATE)))
    yield from robot.place(
        arm,
        held,
        offset,
        grip_height,
        sd.TURNED_RELEASE,
        close_cmd,
        xy_arr,
        surface,
        carry=carry,
        label=label,
        hover=TRAY_HOVER,
        check_yaw=False,
        xy_tol_m=TRAY_PLACE_XY_TOL,
    )


# ---------------------------------------------------------------------------
# 10 Core Task Raw Generators (invoked after Phase-0 mobile approach + settle)
# ---------------------------------------------------------------------------


def _pick_named_block_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_pick_named_block: pick target_block up PICK_LIFT and hold suspended (must NOT call finish/release)."""
    robot.settle = sd.PATTERN_SETTLE
    blk = robot.object("target_block")
    active_arm = robot.arm_for_xy(blk[0][:2])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    arm, hand, _, _, _, close_cmd = yield from _atomic_pick_mobile(robot, "target_block", lift=sd.PICK_LIFT)
    yield from robot.move(arm, [(arm.grasp_point(), hand, close_cmd, sd.PICK_HOLD)])


def _place_block_on_mark_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    robot.settle = sd.PATTERN_SETTLE
    blk = robot.object("block")
    table = float(blk[3])
    active_arm = robot.arm_for_xy(blk[0][:2])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    grasp = yield from _atomic_pick_mobile(robot, "block")
    mark = robot.object("mark")
    yield from _place_turned_mobile(robot, grasp, mark[0][:2], float(mark[4]), "block", target_yaw_rad=robot.desk_yaw)
    yield from _atomic_done_mobile(robot, grasp[0], table)


def _put_block_in_tray_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    robot.settle = sd.PATTERN_SETTLE
    blk = robot.object("target_block")
    table = float(blk[3])
    active_arm = robot.arm_for_xy(blk[0][:2])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    tray = robot.object("tray")
    lift = sd.HOVER + max(0.0, float(tray[4]) - table)
    grasp = yield from _atomic_pick_mobile(robot, "target_block", lift=lift)
    tray = robot.object("tray")
    yield from _place_in_tray_mobile(robot, grasp, tray[0][:2], float(tray[4]), "target_block")
    yield from _atomic_done_mobile(robot, grasp[0], table)


def _rotate_block_parallel_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_rotate_block_parallel: align block long axis along world +X (yaw=0.0, matching base acceptance)."""
    robot.settle = sd.PATTERN_SETTLE
    start, _, _, bottom, _ = robot.object("block")
    table = float(bottom)
    active_arm = robot.arm_for_xy(start[:2])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    grasp = yield from _atomic_pick_mobile(robot, "block")
    yield from _place_turned_mobile(robot, grasp, start[:2], table, "block", target_yaw_rad=0.0)
    yield from _atomic_done_mobile(robot, grasp[0], table)


def _stack_block_on_block_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    robot.settle = sd.PATTERN_SETTLE
    top_obj = robot.object("top_block")
    base = robot.object("base_block")
    table = min(float(top_obj[3]), float(base[3]))
    active_arm = robot.arm_for_xy(top_obj[0][:2])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    lift = sd.HOVER + max(0.0, float(base[4]) - table)
    grasp = yield from _atomic_pick_mobile(robot, "top_block", lift=lift)
    base = robot.object("base_block")
    yield from _place_turned_mobile(
        robot, grasp, base[0][:2], float(base[4]), "top_block", target_yaw_rad=robot.desk_yaw
    )
    yield from _atomic_done_mobile(robot, grasp[0], table)


def _line_up_blocks_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_line_up_blocks: line up block_0..2 left-to-right along world +X centered on live tabletop."""
    robot.settle = sd.PATTERN_SETTLE
    labels = ["block_0", "block_1", "block_2"]
    table = min(float(robot.object(label)[3]) for label in labels)
    used_keys = {robot.arm_for_xy(robot.object(label)[0][:2]).arm_key for label in labels}
    yield from _park_unused_arms(robot, used_keys)

    def _side_rank(lbl: str) -> int:
        return 0 if robot.arm_for_xy(robot.object(lbl)[0][:2]).arm_key.startswith("left") else 1

    plan = sorted(enumerate(labels), key=lambda p: _side_rank(p[1]))
    # Compute 3 row slots centered on the transformed tabletop, spaced along WORLD +X so block_checks.in_row passes.
    canon_slots = [np.asarray(s, dtype=np.float64) for s in block_atomic.row_slots()]
    canon_mid = np.mean(canon_slots, axis=0)
    world_mid = robot.desk_to_world_xy(canon_mid)
    slots = [world_mid + np.array([float(s[0] - canon_mid[0]), 0.0], dtype=np.float64) for s in canon_slots]

    for n, (i, label) in enumerate(plan):
        grasp = yield from _atomic_pick_mobile(robot, label)
        yield from _place_turned_mobile(robot, grasp, slots[i], table, label, target_yaw_rad=0.0, check_yaw=False)
        following = plan[n + 1][1] if n + 1 < len(plan) else None
        if following is None or robot.arm_for_xy(robot.object(following)[0][:2]) is not grasp[0]:
            robot.send_aside(grasp[0], robot.aside_point(grasp[0], table), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def _sort_blocks_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    robot.settle = sd.PATTERN_SETTLE
    groups = env.groups[0]
    plan = [(robot.arm_for_xy(robot.object(b)[0][:2]), box, b) for box in env.BOXES for b in groups[box]]
    if not plan:
        return
    plan.sort(key=lambda p: 0 if p[0].arm_key.startswith("left") else 1)
    used_keys = {arm.arm_key for arm, _, _ in plan}
    yield from _park_unused_arms(robot, used_keys)
    free = {box: [0, 1] for box in env.BOXES}
    table = min(float(robot.object(label)[3]) for *_, label in plan)
    for n, (arm, box, label) in enumerate(plan):
        tray_pos, tray_rot, _, _, rim = robot.object(box)
        lift = sd.HOVER + max(0.0, float(rim) - table)
        grasp = yield from _atomic_pick_mobile(robot, label, lift=lift, arm=arm)
        tray_pos, tray_rot, _, _, rim = robot.object(box)
        tray_local_x = float(robot.world_to_local_xy(tray_pos[:2])[0])
        arm_side = "left" if arm.arm_key.startswith("left") else "right"
        slot = _select_tray_slot_local(free[box], arm_side, tray_local_x)
        target = sd._tray_slot_xy(tray_pos, tray_rot, slot)
        yield from _place_in_tray_mobile(robot, grasp, target, float(rim), label)
        if n + 1 == len(plan) or plan[n + 1][0] is not arm:
            robot.send_aside(arm, robot.aside_point(arm, table), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def _build_block_tower_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    robot.settle = sd.PATTERN_SETTLE
    labels = env.tower_labels(0)
    table = min(float(robot.object(label)[3]) for label in labels)
    site = robot.desk_to_world_xy(bi.TOWER_XY)
    used_keys = {robot.arm_for_xy(robot.object(label)[0][:2]).arm_key for label in labels}
    yield from _park_unused_arms(robot, used_keys)

    for i, label in enumerate(labels):
        surface_est = table if i == 0 else float(robot.object(labels[i - 1])[4])
        lift = sd.HOVER + max(0.0, surface_est - table)
        grasp = yield from _atomic_pick_mobile(robot, label, lift=lift)
        if i == 0:
            target_xy = site
            surface = table
        else:
            below = robot.object(labels[i - 1])
            target_xy = below[0][:2]
            surface = float(below[4])
        yield from _place_turned_mobile(robot, grasp, target_xy, surface, label, target_yaw_rad=robot.desk_yaw)
        following = labels[i + 1] if i + 1 < len(labels) else None
        if following is None or robot.arm_for_xy(robot.object(following)[0][:2]) is not grasp[0]:
            robot.send_aside(grasp[0], robot.aside_point(grasp[0], table), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def _build_block_pattern_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_build_block_pattern: build card pattern at live transformed `BUILD_XY` aligned to `robot.desk_yaw`."""
    robot.settle = sd.PATTERN_SETTLE
    pattern = env.pattern[0]
    labels = block_patterns.labels(pattern)
    table = min(float(robot.object(label)[3]) for label in labels)
    used_keys = {robot.arm_for_xy(robot.object(label)[0][:2]).arm_key for label in labels}
    yield from _park_unused_arms(robot, used_keys)

    site = robot.desk_to_world_xy(block_patterns.BUILD_XY)
    c_d, s_d = math.cos(robot.desk_yaw), math.sin(robot.desk_yaw)
    axis_x = np.array([c_d, s_d], dtype=np.float64)
    planned: dict[str, np.ndarray] = {}
    landed: dict[str, np.ndarray] = {}

    for i, (cat, x, z) in enumerate(pattern["pieces"]):
        label = labels[i]
        grasp = yield from _atomic_pick_mobile(robot, label, lift=sd.HOVER)
        width = block_patterns.SIZES[cat][0]
        under = [
            labels[j]
            for j, (c, xb, zb) in enumerate(pattern["pieces"][:i])
            if abs(zb + block_patterns.SIZES[c][2] - z) < 0.0015
            and min(x + width / 2, xb + block_patterns.SIZES[c][0] / 2)
            > max(x - width / 2, xb - block_patterns.SIZES[c][0] / 2)
        ]
        surface = max((float(robot.object(b)[4]) for b in under), default=table + z)
        good = [landed[b] - planned[b] for b in landed if np.linalg.norm(landed[b] - planned[b]) < sd.LANDED_TOL]
        shift = np.mean(good, axis=0) if good else np.zeros(2, dtype=np.float64)
        planned[label] = site + float(x) * axis_x
        target = planned[label] + shift
        yield from _place_turned_mobile(robot, grasp, target, surface, label, target_yaw_rad=robot.desk_yaw)
        landed[label] = robot.object(label)[0][:2]
        following = labels[i + 1] if i + 1 < len(labels) else None
        if following is None or robot.arm_for_xy(robot.object(following)[0][:2]) is not grasp[0]:
            robot.send_aside(grasp[0], robot.aside_point(grasp[0], table), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def _sharpa_push_z(table: float, block_h: float, low: float) -> float:
    """Pinch-center Z for Sharpa closed-blade planar push: clears tabletop by >= `SHARPA_PUSH_TABLE_CLEAR`
    while striking strictly below COM to prevent tipping."""
    return _bc.compute_push_z(table, block_h, low, table_clear=SHARPA_PUSH_TABLE_CLEAR)


def _push_q_torso_ok(q: Any, arm_key: str) -> tuple[bool, bool]:
    """Return `(strict_ok, relaxed_ok)` torso-clearance flags for a 7-DOF arm IK solution during planar push."""
    return _bc.push_q_torso_ok(
        q,
        arm_key,
        roll_min=SHARPA_PUSH_TORSO_ROLL_MIN,
        yaw_max=SHARPA_PUSH_TORSO_YAW_MAX,
    )


def _select_push_hand_rot(
    robot: SharpaPinchRobot,
    arm: Any,
    behind_pt: np.ndarray,
    push_pt: np.ndarray,
    push_dir: np.ndarray,
    *,
    hover_z: float | None = None,
) -> Rotation:
    """Choose a reachable, torso-clear closed-blade push orientation along `(behind_pt -> push_pt)`."""
    return _bc.select_push_hand_rot(
        arm,
        behind_pt,
        push_pt,
        push_dir,
        prefer=float(robot.place_yaw_for(arm.arm_key)),
        hover_z=hover_z,
        yaw_offsets_deg=SHARPA_PUSH_YAW_OFFSETS_DEG,
        fallback_pitches_deg=SHARPA_PUSH_FALLBACK_PITCHES_DEG,
        reach_clean_tol=REACH_CLEAN_TOL,
        torso_roll_min=SHARPA_PUSH_TORSO_ROLL_MIN,
        torso_yaw_max=SHARPA_PUSH_TORSO_YAW_MAX,
    )


def _push_block_to_zone_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_push_block_to_zone: closed-loop segmented planar push using closed 3-finger Sharpa tripod blade."""
    robot.settle = sd.PATTERN_SETTLE
    zone_xy = sd.as_np(robot.lm.get_instance_pose(0, label="zone")[0])[:2]
    b_pos, _, _, b_bot, b_top = robot.object("target_block")
    table = float(b_bot)
    b_h = max(0.010, float(b_top - b_bot))
    arm = robot.arm_for_xy(b_pos[:2])
    yield from _park_unused_arms(robot, {arm.arm_key})

    pinch = robot._pinch_for(arm.robot) if hasattr(robot, "_pinch_for") else SHARPA_BLOCKS
    push_z = _sharpa_push_z(table, b_h, pinch.low)
    hover_z = table + SHARPA_PUSH_HOVER

    if robot._mode() == "optimized" and hasattr(robot, "_record_stage"):
        ctx = getattr(robot, "closed_loop_contexts", {}).get(arm.arm_key)
        if ctx is not None:
            ctx.last_outcomes.clear()
            ctx.held = False
            robot._record_stage(
                arm.arm_key,
                clp.pre_shape(ctx, robot._target_hand_joints(arm, SHARPA_PUSH_CLOSE_CMD, preload_scale=0.0), steps=1),
            )
            robot._record_stage(arm.arm_key, clp.approach(ctx, ik_pos_err_m=0.0, ik_rot_err_deg=0.0, steps=1))
            robot._record_stage(arm.arm_key, clp.descend(ctx, obj_tilt_deg=0.0, steps=1))

    engaged = False
    last_dir: np.ndarray | None = None
    active_hand: Rotation | None = None
    prev_dist: float | None = None
    for seg in range(SHARPA_PUSH_MAX_SEGMENTS):
        cur_full, cur_rot, cur_ext, _, _ = robot.object("target_block")
        cur_pos = cur_full[:2]
        delta = zone_xy - cur_pos
        dist = float(np.linalg.norm(delta))
        if dist <= SHARPA_PUSH_STOP_DIST:
            break
        u = delta / dist
        half_along = _half_extent_along(cur_rot, cur_ext, u)
        behind_xy = cur_pos - u * (half_along + SHARPA_PUSH_BLADE_HALF + SHARPA_PUSH_BACKOFF)
        end_xy = zone_xy - u * (half_along + SHARPA_PUSH_BLADE_HALF)
        step = min(SHARPA_PUSH_STEP_M, dist)
        advance = step + min(SHARPA_PUSH_FOLLOW_THROUGH, max(0.0, dist - step + SHARPA_PUSH_FOLLOW_THROUGH))
        push_xy = cur_pos + u * (advance - half_along - SHARPA_PUSH_BLADE_HALF)

        need_realign = not engaged
        if engaged and last_dir is not None:
            cos_sim = float(np.clip(np.dot(u, last_dir), -1.0, 1.0))
            if cos_sim < 0.94 or dist * float(np.sqrt(max(0.0, 1.0 - cos_sim * cos_sim))) > SHARPA_PUSH_LATERAL_REALIGN:
                need_realign = True
        if engaged and prev_dist is not None and (prev_dist - dist) < SHARPA_PUSH_STALL_PROGRESS:
            need_realign = True

        if need_realign or active_hand is None:
            active_hand = _select_push_hand_rot(
                robot,
                arm,
                np.r_[behind_xy, push_z],
                np.r_[end_xy, push_z],
                u,
                hover_z=hover_z,
            )
            if engaged:
                cur_pt, cur_hand_rot = arm.grasp_point(), arm.pose()[1]
                yield from robot.move(arm, [(np.r_[cur_pt[:2], hover_z], cur_hand_rot, SHARPA_PUSH_CLOSE_CMD, 20)])
            yield from robot.move(
                arm,
                [
                    (np.r_[behind_xy, hover_z], active_hand, SHARPA_PUSH_CLOSE_CMD, 36),
                    (np.r_[behind_xy, push_z], active_hand, SHARPA_PUSH_CLOSE_CMD, 24),
                ],
            )
            engaged = True

        n_steps = max(20, int(np.ceil(advance / 0.0010)))
        yield from robot.move(arm, [(np.r_[push_xy, push_z], active_hand, SHARPA_PUSH_CLOSE_CMD, n_steps)])
        last_dir = u
        prev_dist = dist

    cur_pt, cur_rot = arm.grasp_point(), arm.pose()[1]
    yield from robot.move(arm, [(np.r_[cur_pt[:2], hover_z], cur_rot, SHARPA_PUSH_CLOSE_CMD, 24)])

    if robot._mode() == "optimized" and hasattr(robot, "_record_stage"):
        end_pos = robot.object("target_block")[0][:2]
        final_dist = float(np.linalg.norm(zone_xy - end_pos))
        ok_push = final_dist <= bi.PUSH_STRICT_RADIUS
        robot._record_stage(
            arm.arm_key,
            clp.PrimitiveOutcome(
                ok=ok_push,
                stage="place_release",
                code="E_OK" if ok_push else "E_SLIP_OR_DROP",
                detail=f"push final dist {final_dist * 1000:.1f} mm (tol {bi.PUSH_STRICT_RADIUS * 1000:.0f} mm)",
                steps_used=1,
            ),
        )
    yield from _atomic_done_mobile(robot, arm, table)


def _assemble_block_arch_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_assemble_block_arch: place two pillars spaced by `arch_span`, then span `lintel` across live tops."""
    robot.settle = sd.PATTERN_SETTLE
    l_entry = sd.layout_entry(env, "lintel")
    l_cat = l_entry["category"]
    l_scale = l_entry.get("scale")
    l_scale_x = float(l_scale[0]) if l_scale is not None else 1.0
    span = bi.arch_span(l_cat, scale=l_scale_x)
    site = robot.desk_to_world_xy(bi.ARCH_XY)
    c_d, s_d = math.cos(robot.desk_yaw), math.sin(robot.desk_yaw)
    axis_x = np.array([c_d, s_d], dtype=np.float64)
    required = ("pillar_left", "pillar_right", "lintel")
    table = min(float(robot.object(k)[3]) for k in required)
    used_keys = {robot.arm_for_xy(robot.object(k)[0][:2]).arm_key for k in required}
    yield from _park_unused_arms(robot, used_keys)

    pillar_plan = [
        ("pillar_left", site - (span / 2.0) * axis_x),
        ("pillar_right", site + (span / 2.0) * axis_x),
    ]
    for idx, (label, target_xy) in enumerate(pillar_plan):
        grasp = yield from _atomic_pick_mobile(robot, label)
        yield from _place_turned_mobile(robot, grasp, target_xy, table, label, target_yaw_rad=robot.desk_yaw)
        nxt = pillar_plan[idx + 1][0] if idx + 1 < len(pillar_plan) else "lintel"
        if robot.arm_for_xy(robot.object(nxt)[0][:2]) is not grasp[0]:
            robot.send_aside(grasp[0], robot.aside_point(grasp[0], table), sd.PATTERN_ASIDE_ACTIONS)

    lp_obj = robot.object("pillar_left")
    rp_obj = robot.object("pillar_right")
    mid_xy = 0.5 * (lp_obj[0][:2] + rp_obj[0][:2])
    top_z = max(float(lp_obj[4]), float(rp_obj[4]))
    axis_rad = float(np.arctan2(rp_obj[0][1] - lp_obj[0][1], rp_obj[0][0] - lp_obj[0][0]))

    lintel_lift = sd.HOVER + max(0.0, top_z - table)
    grasp = yield from _atomic_pick_mobile(robot, "lintel", lift=lintel_lift)
    arm, hand, offset, grip_height, _open_cmd, close_cmd = grasp
    yaw = (hand * sd.TOP_ROT.inv()).as_euler("zyx")[0]
    period = np.radians(min(block_patterns.YAW_PERIOD[l_cat], 180))
    in_hand = sd.yaw_of(robot.object("lintel")[1].as_matrix()) - (arm.pose()[1] * sd.TOP_ROT.inv()).as_euler("zyx")[0]
    final = robot.place_yaw_for(arm.arm_key) + (axis_rad - robot.desk_yaw)
    if period:
        off = (final + in_hand - axis_rad + period / 2.0) % period - period / 2.0
        final -= off
    turn = sd.wrap(final - yaw)
    carry = max(48, int(np.ceil(abs(turn) / sd.PATTERN_TURN_RATE)))
    held = Rotation.from_euler("z", final) * sd.TOP_ROT
    yield from robot.place(
        arm,
        held,
        offset,
        grip_height,
        sd.TURNED_RELEASE,
        close_cmd,
        mid_xy,
        top_z,
        carry=carry,
        label="lintel",
        hover=ARCH_LINTEL_HOVER,
        target_yaw_rad=axis_rad,
    )
    yield from _atomic_done_mobile(robot, arm, table)


def _copy_block_row_by_card_raw(env: Any, robot: SharpaPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_copy_block_row_by_card: line up `block_0..block_{n-1}` into card-ordered left-to-right slots."""
    robot.settle = sd.PATTERN_SETTLE
    pat = env.pattern_of(0)
    labels = bi.row_labels(pat)
    table = min(float(robot.object(label)[3]) for label in labels)
    canon_slots = [np.asarray(s, dtype=np.float64) for s in bi.row_slots(len(labels), step=SHARPA_ROW_STEP)]
    canon_mid = np.mean(canon_slots, axis=0)
    world_mid = robot.desk_to_world_xy(canon_mid)
    slots = [world_mid + np.array([float(s[0] - canon_mid[0]), 0.0], dtype=np.float64) for s in canon_slots]
    used_keys = {robot.arm_for_xy(robot.object(label)[0][:2]).arm_key for label in labels}
    yield from _park_unused_arms(robot, used_keys)

    def _side_rank(lbl: str) -> int:
        return 0 if robot.arm_for_xy(robot.object(lbl)[0][:2]).arm_key.startswith("left") else 1

    plan = sorted(enumerate(labels), key=lambda p: (_side_rank(p[1]), abs(float(canon_slots[p[0]][0]))))
    for n, (i, label) in enumerate(plan):
        grasp = yield from _atomic_pick_mobile(robot, label)
        yield from _place_turned_mobile(robot, grasp, slots[i], table, label, target_yaw_rad=0.0, check_yaw=False)
        following = plan[n + 1][1] if n + 1 < len(plan) else None
        if following is None or robot.arm_for_xy(robot.object(following)[0][:2]) is not grasp[0]:
            robot.send_aside(grasp[0], robot.aside_point(grasp[0], table), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


# ---------------------------------------------------------------------------
# Unified Mobile Wholebody Pipeline Entrypoints
# ---------------------------------------------------------------------------


def _run_mobile_blocks_task(
    env: Any,
    raw_fn,
    *,
    expert_mode: str | None = None,
    info_out: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Run Phase-0 mobile approach + wholebody desk-clear posture settle, then build `SharpaPinchRobot` in the
    live post-approach frame and stream 63D rate-limited actions (0 motion violations)."""
    limiter = MobileWholeBodyHandLimiter.from_env(env)
    base_xy, base_yaw = yield from _run_phase0_mobile_and_posture(env, limiter, info_out=info_out)

    robot = SharpaPinchRobot(env, expert_mode=expert_mode, base_world_xy=base_xy, base_yaw=base_yaw)
    # Sync limiter arms to SharpaPinchArm instances (same arm_key/grip_key, preserving current filtered state)
    limiter.arms = list(robot.arms)

    last_expanded: dict[str, Any] | None = None
    for raw in raw_fn(env, robot):
        expanded = robot.hand_joints(raw)
        if limiter.emit_body:
            expanded.setdefault("waist_joint_state", limiter.waist.tolist())
            expanded.setdefault("lift_joint_state", limiter.lift.tolist())
        if limiter.emit_base_velocity:
            expanded.setdefault("base_velocity", [0.0, 0.0])
        last_expanded = expanded
        yield limiter(expanded)
    if last_expanded is not None:
        yield from limiter.flush(last_expanded)


def pick_named_block_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _pick_named_block_raw, expert_mode=expert_mode, info_out=info_out)


def place_block_on_mark_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _place_block_on_mark_raw, expert_mode=expert_mode, info_out=info_out)


def put_block_in_tray_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _put_block_in_tray_raw, expert_mode=expert_mode, info_out=info_out)


def rotate_block_parallel_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _rotate_block_parallel_raw, expert_mode=expert_mode, info_out=info_out)


def stack_block_on_block_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _stack_block_on_block_raw, expert_mode=expert_mode, info_out=info_out)


def line_up_blocks_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _line_up_blocks_raw, expert_mode=expert_mode, info_out=info_out)


def sort_blocks_by_color_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _sort_blocks_raw, expert_mode=expert_mode, info_out=info_out)


def sort_blocks_by_shape_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _sort_blocks_raw, expert_mode=expert_mode, info_out=info_out)


def build_block_tower_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _build_block_tower_raw, expert_mode=expert_mode, info_out=info_out)


def build_block_pattern_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _build_block_pattern_raw, expert_mode=expert_mode, info_out=info_out)


def push_block_to_zone_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _push_block_to_zone_raw, expert_mode=expert_mode, info_out=info_out)


def assemble_block_arch_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _assemble_block_arch_raw, expert_mode=expert_mode, info_out=info_out)


def copy_block_row_by_card_actions(
    env: Any, *, expert_mode: str | None = None, info_out: dict[str, Any] | None = None
) -> Iterator[dict[str, Any]]:
    yield from _run_mobile_blocks_task(env, _copy_block_row_by_card_raw, expert_mode=expert_mode, info_out=info_out)


DEMOS = {
    "g1d_pick_named_block": pick_named_block_actions,
    "g1d_place_block_on_mark": place_block_on_mark_actions,
    "g1d_put_block_in_tray": put_block_in_tray_actions,
    "g1d_rotate_block_parallel": rotate_block_parallel_actions,
    "g1d_stack_block_on_block": stack_block_on_block_actions,
    "g1d_line_up_blocks": line_up_blocks_actions,
    "g1d_sort_blocks_by_color": sort_blocks_by_color_actions,
    "g1d_sort_blocks_by_shape": sort_blocks_by_shape_actions,
    "g1d_build_block_tower": build_block_tower_actions,
    "g1d_build_block_pattern": build_block_pattern_actions,
    "g1d_push_block_to_zone": push_block_to_zone_actions,
    "g1d_assemble_block_arch": assemble_block_arch_actions,
    "g1d_copy_block_row_by_card": copy_block_row_by_card_actions,
}
