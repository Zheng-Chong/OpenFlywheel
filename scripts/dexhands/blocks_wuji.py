"""Scripted 54D fixed-base Wuji Hand 2.1 (with glove / bare) experts for G1-D Blocks tasks.

Reuses the tip-pinch geometry (`PinchArm` / `PinchRobot`) and M1-M3 closed-loop primitives from
`scripts/dexhands/block_pattern_demo.py` without modifying `scripts/g1d/scripted_demo.py`
(keeping registered `experts.json` hashes drift-free), and adds:
  1. 20D per-joint hand rate limiting (`HandLimiter`, <= REAL_GRIP_RATE = 0.1498 rad/action) applied
     AFTER `hand_joints()` expansion so `motion.py` reports 0 violations.
  2. Automatic full-open `release()` (to 0 rad, `hand_openness >= 0.8`) at the end of `finish()`,
     since `hand_openness(WUJI.open) ~= 0.7008 < 0.8`.
  3. Table-height-adaptive `NOMINAL` IK seed (`table_z + 0.155 m` instead of hardcoded 0.68 m table)
     to support studio G0 (0.75 m) through L3 (0.81 m) tables.
  4. Dynamic tower pick lift (`lift = HOVER + (surface - table)`) in `build_block_tower` so curled
     ring/pinky fingers clear lower stacked layers.
  5. `expert_mode` (`optimized` / `baseline`) forwarding, generalized M1-M3 closed-loop `pick`/`place`
     for both pattern and non-pattern tasks with `env._dexhand_stage_callback` / `stage_attribution`
     telemetry, and smooth FOV-clear idle-arm parking for single-arm episodes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dexhands import (  # noqa: E402
    block_pattern_demo as bpd,
    closed_loop_primitives as clp,
    cpu_geometry as cg,
    kinematics_preview as kp,
    spatial_constraints as sc,
    tactile_bridge_unified as tbu,
)
from scripts.g1d import scripted_demo as sd  # noqa: E402
from scripts.objects import block_atomic, block_intermediate as bi, block_patterns  # noqa: E402

NOMINAL_XY = (0.16, -0.40)  # m (|x|, y) in env frame, matching block_pattern_demo.NOMINAL
NOMINAL_Z_ABOVE_TABLE = 0.155  # m above tabletop (0.68 + 0.155 = 0.835 on office, 0.81 + 0.155 = 0.965 on L3)
DEFAULT_TABLE_Z = 0.75
HAND_RATE_MAX = float(sd.REAL_GRIP_RATE)
FPS = 30.0
# Collision-pad-aligned inward-cupped (~28 deg) 3-finger tip-pinch for Wuji Hand 2.1 G1-D Blocks:
# Anchored within 24 mm of `bpd.WUJI` pinch center (preserving arm reachability), natural positive PIP/DIP
# flexion (zero hyperextension), flat vertical opposing inner pads across z=[-2, +7.5] mm (within 0.3 mm),
# identical contact on 15 mm tiles & half-cylinders, and max|open - closed| = 0.402 rad (<= 3 HandLimiter steps).
WUJI_BLOCKS = bpd.WUJI._replace(
    closed=(
        0.5160,
        -0.4847,
        0.6385,
        0.3008,
        0.3525,
        -0.5862,
        1.1990,
        0.1516,
        0.5404,
        -0.6380,
        1.1413,
        0.1106,
        *bpd.WUJI.closed[12:],
    ),
    open=(
        0.4059,
        -0.8871,
        0.7540,
        0.4343,
        0.0900,
        -0.3940,
        1.0756,
        0.2781,
        0.1963,
        -0.5931,
        1.0867,
        0.2293,
        *bpd.WUJI.open[12:],
    ),
    low=0.004,
    pad=0.011,
    # With shoulder_roll bounded outward (>= SHOULDER_ROLL_OUTWARD_MIN = +0.14 rad / +8.0 deg) to prevent
    # torso self-collision even at tower layer 3-4 heights (z=0.88..0.95 m), allowing inward shoulder_yaw
    # up to 0.75 rad (~43.0 deg) reaches x=0.0, y=-0.42 across z=0.76..0.95 m with 0.0 mm IK error.
    shoulder_yaw_in=0.75,
)
# Residual distal collision pad offset in TOP_ROT (m) for WUJI_BLOCKS:
# dx = -1.2 mm (left) / +1.2 mm (right) centers thumb vs index/middle pads to 0.0 mm;
# dy = 0.0 mm (thumb already centered between index +9.5 mm and middle -8.2 mm);
# dz = +1.2 mm lowers hand 1.2 mm while keeping lowest distal vertex at z=-5.5 mm (+2.0 mm above table on 15 mm blocks).
TOP_ROT_POINT_OFFSET_DX = 0.0012
TOP_ROT_POINT_OFFSET_DY = 0.0
TOP_ROT_POINT_OFFSET_DZ = 0.0012
LIFT_CONFIRM_DZ = 0.02  # m minimum block lift required before executing place()
REACH_CLEAN_TOL = 0.35  # reach_error threshold (< 1.05 mm & < 1.05 deg) indicating zero joint-limit pinning
# Minimum outward shoulder_roll clearance (rad, ~8.0 deg) from straight down: on g1d_wuji_hand2_1_with_glove,
# torso self-collision physically blocks shoulder_roll at ~+2.2 deg at table height and ~+5-6 deg at tower
# hover heights (z=0.88-0.94 m); holding roll >= +0.14 rad (+8.0 deg) keeps zero torso contact at all layers.
SHOULDER_ROLL_OUTWARD_MIN = 0.14
# Fallback top-grasp pitches used when TOP_ROT (60 deg) misses > 1.0 or twists the arm:
# shallower pitches (50, 44 deg) rescue close/mid-table blocks with lower posture cost; steeper (72, 78 deg)
# rescue far/high-angle blocks.
FALLBACK_PITCHES_DEG = (50.0, 44.0, 72.0, 75.0, 78.0)
# Blocks <= 24 mm (15 mm tiles/half-cylinders AND 20-23 mm wood_block_small_prism) cannot use shallower
# pitches (< 60 deg: 44/50 deg) because curled ring/pinky fingers brush the tabletop before pinch height.
THIN_BLOCK_HEIGHT = 0.024  # m threshold blocking all shallower fallback pitches (< 60 deg)
ULTRA_THIN_BLOCK_HEIGHT = 0.018  # m threshold for 15 mm tiles/half-cylinders needing +2 mm dz at steep pitch
FALLBACK_PITCH_THIN_DZ = 0.002  # m extra tabletop clearance on ultra-thin blocks when using steeper pitch (> 60 deg)
# Small yaw-tolerance offsets (deg) tried ONLY when every exact-yaw candidate across all valid pitches
# is still unreachable (miss > 1.0, e.g. YAW_PERIOD=180 blocks near yaw 0/180 deg at y=-0.46..-0.51).
# Offsets > FALLBACK_YAW_STRICT_CLEAN_DEG (±22 deg) must be cleanly reachable (miss <= REACH_CLEAN_TOL)
# so we never combine a large yaw offset with a sloppy IK miss (which regressed half_cylinder sshp L4).
FALLBACK_YAW_OFFSETS_DEG = (15.0, -15.0, 22.0, -22.0)
FALLBACK_YAW_STRICT_CLEAN_DEG = 15.0
FALLBACK_YAW_OPEN_PAD_MAX = 0.015  # m cap on rotated-bbox aperture widening during offset fallback picks
# Extra vertical clearance above the 2.5 cm tray rim (6 cm inner cavity) so Wuji 2.1's curled
# ring/pinky fingers stay above the rim during descent, release (TURNED_RELEASE=1.0), and retraction,
# preventing tray wall drag/tilt and keeping the hand clear of flat cards behind the trays.
TRAY_DROP_CLEAR = 0.012  # m above tray rim for block-bottom release
TRAY_HOVER = 0.045  # m hover above release point over the tray
TRAY_PLACE_XY_TOL = 0.025  # m cavity half-width margin (60 mm inner cavity) for tray-drop place_release attribution
TRAY_FALLBACK_YAW_OFFSETS_DEG = (15.0, -15.0, 30.0, -30.0, 45.0, -45.0)

# Unobstructed FOV-clear park posture for an idle arm (left arm joint order:
# [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw]).
# Places the wrist ~13 cm behind the torso and ~50 cm to the side, clear of stereo cam_head FOV.
IDLE_ARM_PARK_Q_LEFT = np.array([0.75, 0.40, 0.80, 0.65, 0.0, 0.0, 0.0], dtype=np.float64)
_RIGHT_ARM_MIRROR_SIGN = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
IDLE_ARM_PARK_STEPS = 28

# Natural drooped-elbow ergonomic working posture (left arm; right arm mirrors via _RIGHT_ARM_MIRROR_SIGN).
# Keeps the elbow relaxed/abducted, shoulder yaw neutral, and wrist free of extreme roll/pitch/yaw twist.
NATURAL_POSTURE_Q_LEFT = np.array([0.25, 0.35, -0.15, 0.05, 0.45, 0.0, 0.0], dtype=np.float64)
# Tiny nullspace regularization weights during IK (m-equivalent per rad): steers the 1-DOF elbow swivel
# toward natural human-like posture while keeping position shift < 0.3 mm (zero grasp-accuracy regression).
POSTURE_REG_WEIGHTS = np.array([0.0004, 0.0008, 0.0020, 0.0020, 0.0012, 0.0012, 0.0012], dtype=np.float64)
# Quadratic comfort weights around NATURAL_POSTURE_Q_LEFT used by `arm_posture_cost`.
_POSTURE_QUAD_WEIGHTS = np.array([0.25, 0.40, 1.50, 1.50, 0.80, 0.80, 0.80], dtype=np.float64)
# Deterministic structured multi-start offsets around `natural_q` (left arm canonical frame).
_MULTISTART_OFFSETS_LEFT = (
    np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    np.array([-0.15, 0.15, -0.15, 0.25, -0.20, -0.25, 0.0], dtype=np.float64),
    np.array([0.15, -0.15, 0.15, -0.20, 0.25, 0.25, 0.0], dtype=np.float64),
    np.array([0.20, 0.20, 0.20, 0.40, 0.0, -0.35, -0.20], dtype=np.float64),
)
POSTURE_TWIST_TRIGGER = 1.5  # posture_cost threshold triggering multi-start branch check in ik()
POSTURE_CONTINUITY_WEIGHT = 0.60  # rad-norm weight balancing continuity vs posture_cost in ik()


def _mirror_for_side(q_left: np.ndarray, side: str) -> np.ndarray:
    q = np.asarray(q_left, dtype=np.float64)
    return q * _RIGHT_ARM_MIRROR_SIGN if side == "right" else q.copy()


def arm_posture_cost(q: np.ndarray, side: str = "left") -> float:
    """Ergonomic naturalness penalty for a 7-DOF G1-D arm joint vector (lower is more natural).

    Penalizes outward shoulder yaw twist, flipped/over-bent elbows, chest-hugging inward shoulder roll,
    and extreme wrist roll/pitch/yaw angles while staying smooth around `NATURAL_POSTURE_Q_LEFT`.
    """
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if q_arr.size < 7:
        return 0.0
    ql = q_arr[:7] * _RIGHT_ARM_MIRROR_SIGN if side == "right" else q_arr[:7]
    diff = ql - NATURAL_POSTURE_Q_LEFT
    cost = 0.5 * float(np.sum(_POSTURE_QUAD_WEIGHTS * diff * diff))
    # Soft-hinge penalties against visually twisted joint regimes:
    # 1. Outward shoulder yaw (> 0.50 rad ~ 29 deg) -> elbow wings out / flips
    sh_yaw_out = max(0.0, float(ql[2]) - 0.50)
    # 2. Flipped/over-bent elbow (> 0.78 rad ~ 45 deg) or raised-up elbow (< -0.55 rad ~ -32 deg)
    elbow_hi = max(0.0, float(ql[3]) - 0.78)
    elbow_lo = max(0.0, -0.55 - float(ql[3]))
    # 3. Extreme wrist roll (> 1.25 rad ~ 72 deg), pitch (> 1.05 rad ~ 60 deg), yaw (> 0.85 rad ~ 49 deg)
    wr_roll_hi = max(0.0, abs(float(ql[4])) - 1.25)
    wr_pitch_hi = max(0.0, abs(float(ql[5])) - 1.05)
    wr_yaw_hi = max(0.0, abs(float(ql[6])) - 0.85)
    # 4. Chest-hugging inward shoulder roll (< 0.08 rad) -> elbow sticks up in front of camera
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


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def idle_arm_park_q(side: str, arm_limits: np.ndarray | None = None) -> np.ndarray:
    """Return a joint-limit-safe arm joint target that parks an unused hand outside stereo cam_head FOV."""
    q = IDLE_ARM_PARK_Q_LEFT.copy()
    if side == "right":
        q = q * _RIGHT_ARM_MIRROR_SIGN
    if arm_limits is not None:
        lim = np.asarray(arm_limits, dtype=np.float64).reshape(-1, 2)
        lo = lim[: q.size, 0] + float(sd.REAL_JOINT_MARGIN)
        hi = lim[: q.size, 1] - float(sd.REAL_JOINT_MARGIN)
        valid = lo <= hi
        q[: lo.size] = np.where(valid, np.clip(q[: lo.size], lo, hi), q[: lo.size])
    return q


def detect_env_hand_name(env: Any, default: str = "g1d_wuji_hand2_1_with_glove") -> str:
    """Return the target robot's `asset_name` from `env.robot_manager`, or `default`."""
    rm = getattr(env, "robot_manager", None)
    for robot in getattr(rm, "robot_list", ()) or ():
        if getattr(robot, "type", None) == "target":
            name = getattr(robot, "asset_name", None)
            if name:
                return str(name)
    return default


def _top_rot_pitch(pitch_deg: float) -> Rotation:
    """Top-down grasp rotation with fingers tilted `pitch_deg` down (matches `sd.TOP_ROT` at 60 deg)."""
    return Rotation.from_euler("xyz", [0.0, float(pitch_deg), 90.0], degrees=True)


def _rotated_open_width(ext: np.ndarray, across: int, yaw_off_rad: float) -> float:
    """Projected block span across the closing axis at `yaw_off_rad`, capped by `FALLBACK_YAW_OPEN_PAD_MAX`."""
    along = 1 - across if across in (0, 1) else across
    a = abs(float(yaw_off_rad))
    proj_w = float(ext[across]) * float(np.cos(a)) + float(ext[along]) * float(np.sin(a))
    return min(proj_w, float(ext[across]) + FALLBACK_YAW_OPEN_PAD_MAX)


def wuji_geometry(robot: Any, pinch: bpd.Pinch | None = None) -> bpd.Geometry:
    """`bpd.geometry` with `geo.point` offset in `TOP_ROT` to center Wuji distal collision pads."""
    geo = bpd.geometry(robot, WUJI_BLOCKS if pinch is None else pinch)
    side = -1.0 if robot.config_key == "left" else 1.0
    offset_top = np.array(
        [side * TOP_ROT_POINT_OFFSET_DX, TOP_ROT_POINT_OFFSET_DY, TOP_ROT_POINT_OFFSET_DZ],
        dtype=float,
    )
    ee_rot = sd.TOP_ROT * geo.frame.inv()
    point = geo.point + ee_rot.inv().apply(offset_top)
    return bpd.Geometry(geo.frame, point, geo.g, geo.aperture)


def infer_table_z(env: Any, env_idx: int = 0) -> float:
    """Return tabletop height (m) from `env.table_z()` or the layout's wood blocks."""
    if hasattr(env, "table_z"):
        return float(env.table_z(env_idx))
    sm = getattr(env, "scene_manager", None)
    cfg = getattr(sm, "config", None) if sm is not None else None
    rigid = (cfg or {}).get(f"env{env_idx}", {}).get("Rigid", {})
    for entries in rigid.values():
        for entry in entries:
            cat = entry.get("category", "")
            if cat.startswith("wood_block_") and cat in block_patterns.SIZES:
                base_z = float(block_patterns.SIZES[cat][2])
                scale = entry.get("scale")
                scale_z = float(scale[2]) if scale is not None else 1.0
                return float(entry["default_pos"][2]) - base_z * scale_z / 2.0 - 1e-3
    return DEFAULT_TABLE_Z


def nominal_point(side: int, table_z: float) -> np.ndarray:
    """Adaptive nominal pinch-frame target `(side * |x|, y, table_z + 0.155)` in env frame."""
    return np.array([side * NOMINAL_XY[0], NOMINAL_XY[1], float(table_z) + NOMINAL_Z_ABOVE_TABLE], dtype=float)


class WujiPinchArm(bpd.PinchArm):
    """`PinchArm` with `REAL_JOINT_MARGIN`-consistent IK bounds, adaptive `table_z` nominal seed,
    nullspace natural-posture regularization, and structured multi-start IK that avoids twisted elbow branches."""

    def __init__(
        self,
        env: Any,
        robot: Any,
        geo: bpd.Geometry,
        table_z: float | None = None,
        *,
        pinch: bpd.Pinch | None = None,
    ) -> None:
        super().__init__(env, robot, geo, pinch=pinch)
        # Match HandLimiter's REAL_JOINT_MARGIN (0.05 rad) so IK never solves into the [0.025, 0.05] clipped band.
        soft = sd.as_np(self.key.data.soft_joint_pos_limits[0, self.cols]).reshape(-1, 2)
        self.lim = soft + np.array([sd.REAL_JOINT_MARGIN, -sd.REAL_JOINT_MARGIN], dtype=float)
        names = list(self.key.joint_names)
        arm = [names[c] for c in self.cols]
        self._side = "left" if robot.config_key == "left" else "right"
        inward = -1 if self._side == "left" else 1
        roll = arm.index(next(n for n in arm if "shoulder_roll" in n))
        # Enforce outward shoulder_roll >= SHOULDER_ROLL_OUTWARD_MIN to avoid torso self-collision
        # (left: lower bound +0.14 rad; right: upper bound -0.14 rad).
        self.lim[roll, (1 + inward) // 2] = -inward * SHOULDER_ROLL_OUTWARD_MIN
        yaw_in = self.pinch.shoulder_yaw_in
        if yaw_in is not None:
            self.lim[arm.index(next(n for n in arm if "shoulder_yaw" in n)), (1 + inward) // 2] = inward * yaw_in

        self.natural_q = np.clip(_mirror_for_side(NATURAL_POSTURE_Q_LEFT, self._side), *self.lim.T)
        self.table_z = infer_table_z(env) if table_z is None else float(table_z)
        side = -1 if self._side == "left" else 1
        target = nominal_point(side, self.table_z)
        rot_nom = Rotation.from_euler("z", sd.PATTERN_PLACE_YAW[self.arm_key]) * sd.TOP_ROT
        err_reg = self.error(target, rot_nom, reg_weights=POSTURE_REG_WEIGHTS)
        seeds = self._structured_seeds(self.q())
        fits = [self.solve(err_reg, s) for s in seeds]
        reached = (
            [f.x for f in fits if self._pose_miss(f.fun) <= 1.0]
            or [f.x for f in fits if np.linalg.norm(f.fun[:3]) < bpd.IK_TOL]
            or [min(fits, key=lambda f: f.cost).x]
        )
        self.nominal = min(reached, key=lambda q: arm_posture_cost(q, self._side))

    def _side_name(self) -> str:
        side = getattr(self, "_side", None)
        if side in ("left", "right"):
            return side
        return "right" if "right" in str(getattr(self, "arm_key", "")) else "left"

    def _natural_target(self) -> np.ndarray:
        nat = getattr(self, "natural_q", None)
        if nat is not None:
            return np.asarray(nat, dtype=np.float64)
        q = _mirror_for_side(NATURAL_POSTURE_Q_LEFT, self._side_name())
        lim = getattr(self, "lim", None)
        return np.clip(q, *lim.T) if lim is not None else q

    def _structured_seeds(self, primary: np.ndarray | None = None) -> list[np.ndarray]:
        side = self._side_name()
        nat = self._natural_target()
        lim = getattr(self, "lim", None)
        seeds: list[np.ndarray] = []
        if primary is not None:
            seeds.append(np.asarray(primary, dtype=np.float64))
        nom = getattr(self, "nominal", None)
        if nom is not None:
            seeds.append(np.asarray(nom, dtype=np.float64))
        for off in _MULTISTART_OFFSETS_LEFT:
            s = nat + _mirror_for_side(off, side)
            if lim is not None:
                s = np.clip(s, *lim.T)
            seeds.append(s)
        return seeds

    @staticmethod
    def _pose_miss(fun: np.ndarray) -> float:
        pos_ratio = float(np.linalg.norm(fun[:3])) / float(bpd.IK_TOL)
        if fun.size >= 6:
            rot_ratio = float(np.degrees(np.linalg.norm(fun[3:6]) / 0.1)) / 3.0
            return max(pos_ratio, rot_ratio)
        return pos_ratio

    def error(self, point, rot_t, pull=0.0, reg_weights=None):
        base_err = super().error(point, rot_t, pull=pull)
        if reg_weights is None:
            return base_err
        w = np.asarray(reg_weights, dtype=np.float64)
        q_nat = self._natural_target()

        def err(q):
            return np.r_[base_err(q), w * (q - q_nat)]

        return err

    def _make_error(self, point, rot_t, *, pull: float = 0.0, reg: bool = False):
        if reg and hasattr(self, "natural_q"):
            try:
                return self.error(point, rot_t, pull=pull, reg_weights=POSTURE_REG_WEIGHTS)
            except TypeError:
                pass
        return self.error(point, rot_t, pull=pull)

    def evaluate_pose(self, point, rot_t) -> tuple[float, float, np.ndarray]:
        """Evaluate `(miss, posture_cost, q_sol)` using natural regularized multi-start IK without mutating `last`."""
        side = self._side_name()
        seed0 = self.q() if self.last is None else self.last
        err_reg = self._make_error(point, rot_t, reg=True)
        seeds = [seed0]
        nom = getattr(self, "nominal", None)
        if nom is not None:
            seeds.append(np.asarray(nom, dtype=np.float64))
        seeds.append(self._natural_target())
        cands = []
        for s in seeds:
            f = self.solve(err_reg, s)
            cands.append(f)
            if self._pose_miss(f.fun) <= REACH_CLEAN_TOL and arm_posture_cost(f.x, side) <= POSTURE_TWIST_TRIGGER:
                break
        best_reg = min(cands, key=lambda f: self._pose_miss(f.fun))
        if self._pose_miss(best_reg.fun) > 1.0:
            err_plain = self._make_error(point, rot_t, reg=False)
            cands.append(self.solve(err_plain, best_reg.x))
        scored = [
            (
                0 if self._pose_miss(f.fun) <= 1.0 else 1,
                arm_posture_cost(f.x, side) if self._pose_miss(f.fun) <= 1.0 else self._pose_miss(f.fun),
                self._pose_miss(f.fun),
                arm_posture_cost(f.x, side),
                f.x,
            )
            for f in cands
        ]
        _, _, miss, pcost, q_sol = min(scored, key=lambda item: item[:3])
        return float(miss), float(pcost), np.asarray(q_sol, dtype=np.float64)

    def reach_error(self, point, rot_t) -> float:
        return self.evaluate_pose(point, rot_t)[0]

    def ik(self, point, rot_t):
        side = self._side_name()
        seed = self.q() if self.last is None else self.last
        err_reg = self._make_error(point, rot_t, reg=True)
        best = self.solve(err_reg, seed)
        best_pos_err = float(np.linalg.norm(best.fun[:3]))
        best_pcost = arm_posture_cost(best.x, side)

        if best_pos_err > bpd.IK_TOL or best_pcost > POSTURE_TWIST_TRIGGER * 2.5:
            cands = [best]
            if best_pos_err > bpd.IK_TOL:
                err_plain = self._make_error(point, rot_t, reg=False)
                cands.append(self.solve(err_plain, best.x))
            fb_seeds: list[np.ndarray] = []
            nom = getattr(self, "nominal", None)
            if nom is not None:
                fb_seeds.append(np.asarray(nom, dtype=np.float64))
            nat = self._natural_target()
            if not fb_seeds or float(np.linalg.norm(nat - fb_seeds[0])) > 0.05:
                fb_seeds.append(nat)
            for s in fb_seeds:
                f = self.solve(err_reg, s)
                cands.append(f)
                if (
                    float(np.linalg.norm(f.fun[:3])) <= bpd.IK_TOL
                    and arm_posture_cost(f.x, side) <= POSTURE_TWIST_TRIGGER
                ):
                    break
            if min(float(np.linalg.norm(f.fun[:3])) for f in cands) > bpd.IK_TOL:
                err_plain = self._make_error(point, rot_t, reg=False)
                near = self.solve(self._make_error(point, rot_t, pull=bpd.IK_PULL, reg=False), seed).x
                cands.append(self.solve(err_plain, near))
            reached = [f for f in cands if float(np.linalg.norm(f.fun[:3])) <= bpd.IK_TOL]
            if reached:
                best = min(
                    reached,
                    key=lambda f: (
                        arm_posture_cost(f.x, side) + POSTURE_CONTINUITY_WEIGHT * float(np.linalg.norm(f.x - seed))
                    ),
                )
            else:
                best = min(cands, key=lambda f: (float(np.linalg.norm(f.fun[:3])), arm_posture_cost(f.x, side)))
        self.last = best.x
        return self.last


class WujiPinchRobot(bpd.PinchRobot):
    """`PinchRobot` generalized across all G1-D Blocks tasks:
    - collision-pad-aligned `WUJI_BLOCKS` vertical tip-pinch (`optimized`) or `bpd.WUJI` (`baseline`),
    - adaptive `table_z` nominal IK seed & `REAL_JOINT_MARGIN`-consistent IK bounds,
    - generalized M1-M3 closed-loop `pick()`/`place()` working with or without `env.pattern`,
    - `PrimitiveOutcome` telemetry bridged to `env._dexhand_stage_callback` / `stage_attribution`,
    - FOV-clear `park_arm()` for idle arms in single-arm episodes,
    - automatic full-open `release()` (0 rad, openness >= 0.8) in `finish()`.
    """

    pinch = WUJI_BLOCKS

    def __init__(self, env: Any, *, expert_mode: str | None = None) -> None:
        self.table_z = infer_table_z(env)
        self._pick_start_z: dict[str, float] = {}
        self._stage_outcomes: list[clp.PrimitiveOutcome] = []
        super().__init__(env, expert_mode=expert_mode)

    def _mode(self) -> str:
        return getattr(self, "expert_mode", "optimized")

    def _pinch_for(self, robot: Any) -> bpd.Pinch:
        if self._mode() == "baseline":
            return bpd.WUJI
        return self.pinch

    def make_arm(self, env: Any, robot: Any) -> WujiPinchArm:
        pinch = self._pinch_for(robot)
        geo = wuji_geometry(robot, pinch) if self._mode() == "optimized" else bpd.geometry(robot, pinch)
        return WujiPinchArm(env, robot, geo, table_z=self.table_z, pinch=pinch)

    def opening(self, width):
        geo = self._geo()
        pad = self._pinch_for(self.arms[0].robot).pad
        return float(np.interp(width + pad + sd.GRASP_CLEAR, geo.aperture, geo.g))

    def grip_z(self, bottom, top):
        low = self._pinch_for(self.arms[0].robot).low
        return max(min(bottom + low + bpd.CLEAR, top - bpd.TIP_IN), (bottom + top) / 2)

    def hand_joints(self, action):
        """`action` with each scalar gripper command expanded using `self._pinch_for(arm.robot)`."""
        out = dict(action)
        for arm in self.arms:
            if arm.grip_key not in out:
                continue
            lim = arm.robot.hand_limits()
            closed, opened = bpd.pinch_joints(arm.robot, self._pinch_for(arm.robot))
            rest = np.clip(0.0, lim[:, 0], lim[:, 1])
            g = float(np.clip(out[arm.grip_key][0], 0.0, 2.0))
            q = closed + g * (opened - closed) if g <= 1.0 else opened + (g - 1.0) * (rest - opened)
            out[arm.grip_key] = list(np.clip(q, lim[:, 0], lim[:, 1]))
        return out

    def _emit_stage_update(self, outcome: clp.PrimitiveOutcome | None = None) -> None:
        if not hasattr(self, "_stage_outcomes"):
            self._stage_outcomes = []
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

    def holding(self, arm, width):
        if self._mode() == "baseline":
            return self.closing(width)
        ctx = getattr(self, "closed_loop_contexts", {}).get(arm.arm_key)
        prev = ctx.last_outcomes.get("close_contact") if ctx is not None else None
        g_hold = super().holding(arm, width)
        if ctx is not None:
            cur = ctx.last_outcomes.get("close_contact")
            if cur is not None and cur is not prev:
                self._emit_stage_update(cur)
        return g_hold

    def park_arm(self, arm: Any, *, steps: int = IDLE_ARM_PARK_STEPS) -> Iterator[dict[str, Any]]:
        """Smoothly move an unused arm in joint space to its stereo-FOV-clear park posture."""
        side = "left" if "left" in arm.arm_key else "right"
        q0 = np.asarray(self.hold[arm.arm_key], dtype=np.float64).copy()
        lim = getattr(arm, "lim", None)
        if lim is not None:
            # arm.lim already includes REAL_JOINT_MARGIN; clip directly to it.
            q1 = idle_arm_park_q(side, arm_limits=None)
            lim_arr = np.asarray(lim, dtype=np.float64).reshape(-1, 2)
            q1 = np.clip(q1, lim_arr[:, 0], lim_arr[:, 1])
        else:
            q1 = idle_arm_park_q(side, arm_limits=None)
        dq = float(np.max(np.abs(q1 - q0)))
        if dq <= 0.04:
            return
        n = max(int(steps), int(np.ceil(dq / 0.045)), 12)
        g0 = float(self.grip[arm.grip_key][0])
        g1 = 2.0  # rest / open hand while parked
        for i in range(1, n + 1):
            u = _smoothstep(i / n)
            self.hold[arm.arm_key] = q0 + (q1 - q0) * u
            self.grip[arm.grip_key] = [g0 + (g1 - g0) * u]
            self.step += 1
            yield dict(self.hold) | self.grip

    def _pick_with_hand(self, arm, label, hand, grip, ext, narrow, bottom, lift, close, *, open_width=None):
        """Execute a top-grasp pick at an explicit `hand` orientation (fallback when `sd.TOP_ROT` is unreachable)."""
        width_open = float(ext[narrow]) if open_width is None else float(open_width)
        open_cmd = self.opening(width_open)
        print(
            f"[blocks_wuji] fallback pick {label} at {grip.round(3)} size {ext.round(3)}"
            f" width {ext[narrow]:.3f} open {open_cmd:.2f} with {arm.arm_key}",
            flush=True,
        )
        yield from self.move(
            arm,
            [
                (grip + [0, 0, lift], hand, open_cmd, 54),
                (grip, hand, open_cmd, self.DESCEND),
                (grip, hand, self.closing(ext[narrow]), 18),
            ],
        )
        tilt_err = np.degrees((hand * arm.pose()[1].inv()).magnitude())
        close_cmd = self.closing(ext[narrow]) if close else self.holding(arm, ext[narrow])
        yield from self.move(arm, [(grip + [0, 0, lift], hand, close_cmd, 30)])
        centre, _, _, _, _ = self.object(label)
        fingers = sd.as_np(arm.key.data.joint_pos[0, list(arm.robot.gripper_joint_indices)])
        print(
            f"[scripted_demo] lifted {label} to {centre.round(3)} (grip {grip.round(3)}), fingers {fingers.round(4)},"
            f" hand {tilt_err:.1f} deg off at the grasp",
            flush=True,
        )
        return arm, hand, arm.pose()[1].inv().apply(centre - arm.grasp_point()), grip[2] - bottom, open_cmd, close_cmd

    def _record_post_pick_stages(
        self,
        label: str,
        picked_arm: Any,
        close_cmd: float,
        z_pick0: float | None,
    ) -> None:
        if self._mode() != "optimized":
            return
        pos_post, rot_post, *_ = self.object(label)
        if not hasattr(self, "_picked_in_hand_yaw"):
            self._picked_in_hand_yaw = {}
        if rot_post is not None and hasattr(picked_arm, "pose"):
            self._picked_in_hand_yaw[label] = (
                sd.yaw_of(rot_post.as_matrix()) - (picked_arm.pose()[1] * sd.TOP_ROT.inv()).as_euler("zyx")[0]
            )
        ctx = getattr(self, "closed_loop_contexts", {}).get(picked_arm.arm_key)
        if ctx is None:
            return
        dz_live = float(pos_post[2]) - float(z_pick0 if z_pick0 is not None else pos_post[2])
        q_close_cmd = self._scalar_to_joints(picked_arm, close_cmd)
        q_empty_cmd = self._scalar_to_joints(picked_arm, 0.0)
        snap_post: tbu.UnifiedTactileSnapshot | None = None
        q_meas_post: np.ndarray | None = None
        close_out = ctx.last_outcomes.get("close_contact")
        if close_out is not None and not close_out.ok:
            snap_post, q_meas_post = self._live_snapshot(picked_arm, ctx, q_close_cmd)
            if snap_post is not None:
                post_close = clp.evaluate_holding(
                    ctx,
                    snapshot=snap_post,
                    q_cmd=q_close_cmd,
                    q_meas=q_meas_post,
                    q_empty_closed=q_empty_cmd,
                    require_thumb=True,
                    min_active_fingers=2,
                    stage="close_contact",
                )
                if post_close.ok:
                    # Replace the transient close_contact failure from this pick so recovered
                    # contacts do not poison summary.ok / first_failed_stage.
                    for idx in range(len(self._stage_outcomes) - 1, -1, -1):
                        prev_o = self._stage_outcomes[idx]
                        if prev_o.stage == "close_contact" and not prev_o.ok:
                            self._stage_outcomes[idx] = post_close
                            ctx.record(post_close)
                            mon = getattr(self, "stage_monitors", {}).get(picked_arm.arm_key)
                            if mon is not None:
                                mon(post_close)
                            self._emit_stage_update(None)
                            break
                    else:
                        self._record_stage(picked_arm.arm_key, post_close)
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
        if not hasattr(self, "_pick_start_z"):
            self._pick_start_z = {}
        if not hasattr(self, "_block_period"):
            self._block_period = {}
        self._block_period[label] = float(period)
        pos_init, rot_init, ext_init, bottom_init, top_init = self.object(label)
        z_pick0 = float(pos_init[2])
        self._pick_start_z[label] = z_pick0
        pattern_attr = getattr(self.env, "pattern", None)
        if pattern_attr and pattern_attr[0] is not None:
            pattern = pattern_attr[0]
            layer = dict(zip(block_patterns.labels(pattern), (z for _, _, z in pattern["pieces"]))).get(label, 0.0)
            lift += layer

        use_fallback_hand: tuple[Any, Rotation, np.ndarray, np.ndarray, int, float, float | None] | None = None
        if prefer is not None and across is not None:
            centre, rot, ext, bottom, top = pos_init, rot_init, ext_init, bottom_init, top_init
            arm = arm or self.arm_for(centre[0])
            # Prefer PATTERN_PLACE_YAW (+-90 deg) for Wuji: keeps upper arm clear of torso at y < -0.46
            # and minimizes wrist turn during place_turned() / block_pattern_actions().
            want = sd.PATTERN_PLACE_YAW.get(arm.arm_key, prefer[arm.arm_key])
            axes = rot.as_matrix()
            yaw = np.arctan2(axes[1, across], axes[0, across])
            if period:
                cands = [sd.wrap(yaw + period * k) for k in range(int(round(2 * np.pi / period)))]
            else:
                cands = [want + np.radians(d) for d in range(-90, 91, 15)]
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
                # Tier 0: cleanly reachable (miss <= REACH_CLEAN_TOL, zero joint-limit pinning);
                # Tier 1: reachable within IK_TOL (miss <= 1.0); Tier 2: unreachable (> 1.0).
                tier = 0 if miss <= REACH_CLEAN_TOL else (1 if miss <= 1.0 else 2)
                key = (pcost + 0.35 * abs(sd.wrap(c - want))) if tier < 2 else miss
                scored.append((tier, preview_pen, key, miss, pcost, c))
            best_tier, _, _, best_miss, best_pcost, best = min(scored)
            if best_tier == 2 or best_pcost > POSTURE_TWIST_TRIGGER * 2.0:
                # Either all candidates at TOP_ROT (60 deg) miss > 1.0, or the only reachable one
                # requires a severely twisted arm: search fallback approach pitches (shallower & steeper)
                # keeping the closing axis horizontal and pick the most natural reachable pose.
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
                # Tier-2 rescue: if every exact-yaw candidate across all valid pitches is still unreachable
                # (miss > 1.0, e.g. YAW_PERIOD=180 prism/half-cylinder near yaw 0/180 deg at y=-0.46..-0.51),
                # search small yaw offsets (±15 deg, then ±22 deg) preferring smallest |offset| & valid pitch.
                # Offsets > FALLBACK_YAW_STRICT_CLEAN_DEG (±22 deg) require miss <= REACH_CLEAN_TOL so we never
                # accept a sloppy large-offset grasp when exact yaw is close enough to lift.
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
                        sc_y_norm = (
                            t_y,
                            y_pcost + 0.35 * abs(sd.wrap(y_yaw - want)) if t_y < 2 else y_miss,
                            y_miss,
                        )
                        if sc_y_norm < best_fb[0]:
                            best_fb = (sc_y_norm, y_miss, y_pcost, y_pitch, y_yaw, y_top, y_grip, y_off_rad)
                if (best_fb[3] != 60.0 or best_fb[7] != 0.0) and best_fb[0] < base_score:
                    _, fb_miss, fb_pcost, fb_pitch, fb_yaw, fb_top, fb_grip, fb_yaw_off = best_fb
                    off_note = f", yaw_off {np.degrees(fb_yaw_off):+.0f}" if fb_yaw_off != 0.0 else ""
                    print(
                        f"[blocks_wuji] {label} fallback pitch {fb_pitch:.0f} deg,"
                        f" yaw {np.degrees(fb_yaw):.0f}{off_note}"
                        f" (miss {best_miss:.2f} -> {fb_miss:.2f}, posture {best_pcost:.2f} -> {fb_pcost:.2f})",
                        flush=True,
                    )
                    hand = Rotation.from_euler("z", fb_yaw) * fb_top
                    open_w = _rotated_open_width(ext, across, fb_yaw_off) if fb_yaw_off != 0.0 else None
                    use_fallback_hand = (arm, hand, fb_grip, ext, across, bottom, open_w)
            if use_fallback_hand is None:
                print(
                    f"[blocks_wuji] {label} grip yaw {np.degrees(best):.0f}"
                    f" (place_pref {np.degrees(want):.0f}, miss {best_miss:.2f}, posture {best_pcost:.2f})",
                    flush=True,
                )
                prefer = {arm.arm_key: best}

        if self._mode() == "optimized":
            self._active_block_height = float(top_init - bottom_init)
            pick_arm = arm or self.arm_for(pos_init[0])
            ctx_pick = getattr(self, "closed_loop_contexts", {}).get(pick_arm.arm_key)
            if ctx_pick is not None:
                ctx_pick.last_outcomes.clear()
                ctx_pick.held = False
                self._record_stage(
                    pick_arm.arm_key,
                    clp.pre_shape(ctx_pick, self._scalar_to_joints(pick_arm, 1.0), steps=1),
                )
                self._record_stage(
                    pick_arm.arm_key, clp.approach(ctx_pick, ik_pos_err_m=0.0, ik_rot_err_deg=0.0, steps=1)
                )
                self._record_stage(pick_arm.arm_key, clp.descend(ctx_pick, obj_tilt_deg=0.0, steps=1))
            col_mgr = getattr(self, "collision_managers", {}).get(pick_arm.arm_key)
            if col_mgr is not None:
                col_mgr.enter_stage("descend", (label,))

        try:
            if use_fallback_hand is not None:
                fb_arm, fb_hand, fb_grip, fb_ext, fb_across, fb_bottom, fb_open_w = use_fallback_hand
                if fb_open_w is not None:
                    res = yield from self._pick_with_hand(
                        fb_arm, label, fb_hand, fb_grip, fb_ext, fb_across, fb_bottom, lift, close, open_width=fb_open_w
                    )
                else:
                    res = yield from self._pick_with_hand(
                        fb_arm, label, fb_hand, fb_grip, fb_ext, fb_across, fb_bottom, lift, close
                    )
            else:
                res = yield from sd.Robot.pick(self, label, lift, close, across, prefer, period, arm)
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
        xy_tol_m: float = 0.015,
    ):
        if label is not None:
            start_z = getattr(self, "_pick_start_z", {}).get(label)
            if start_z is not None:
                dz = float(self.object(label)[0][2]) - start_z
                if dz < LIFT_CONFIRM_DZ:
                    print(
                        f"[blocks_wuji] skip place({label}): lift {dz * 1000:.1f} mm < {LIFT_CONFIRM_DZ * 1000:.0f} mm",
                        flush=True,
                    )
                    if self._mode() == "optimized" and arm is not None:
                        self._record_stage(
                            arm.arm_key,
                            clp.PrimitiveOutcome(
                                ok=False,
                                stage="place_release",
                                code="E_SLIP_OR_DROP",
                                detail=(
                                    f"skip place({label}): lift {dz * 1000:.1f} mm < {LIFT_CONFIRM_DZ * 1000:.0f} mm"
                                ),
                                steps_used=0,
                            ),
                        )
                    return

        ctx = getattr(self, "closed_loop_contexts", {}).get(arm.arm_key) if arm is not None else None
        if self._mode() == "optimized" and label is not None and ctx is not None:
            period = getattr(self, "_block_period", {}).get(label, np.pi / 2.0)
            xy_arr = np.asarray(xy, dtype=float)
            point = np.r_[xy_arr - hand.apply(offset_local)[:2], surface + grip_height + sd.PLACE_GAP]
            print(f"[scripted_demo] place at {point.round(3)} on surface {surface:.3f}", flush=True)
            # 1. Move to hover over target spot
            yield from self.move(arm, [(point + [0, 0, hover], hand, close_cmd, carry)])

            # 2. Measure live XY + yaw slip at hover
            cur_pos, cur_rot, *_ = self.object(label)
            cur_yaw = sd.yaw_of(cur_rot.as_matrix())
            yaw_err = ((0.0 - cur_yaw + period / 2.0) % period - period / 2.0) if period > 0 else 0.0
            upright_z = float(cur_rot.apply([0.0, 0.0, 1.0])[2])
            use_hand = hand
            extra_hover = 0.0
            release_steps = 12
            policy = getattr(self, "repair_policies", {}).get(arm.arm_key)
            mon = getattr(self, "stage_monitors", {}).get(arm.arm_key)

            if check_yaw and abs(yaw_err) > np.radians(bpd.YAW_COMP_TRIGGER_DEG) and upright_z > 0.7:
                print(
                    f"[block_pattern:optimized] {label} hover yaw slip {np.degrees(yaw_err):.1f} deg -> compensating",
                    flush=True,
                )
                if policy is not None and abs(yaw_err) > np.radians(10.0):
                    act = policy.propose_repair(
                        "E_PLACE_TILT",
                        stage="place_release",
                        context_params={"measured_yaw_off": yaw_err},
                    )
                    if not act.terminal_abort:
                        repaired = sc.apply_repair_params(
                            {"place_hover_m": hover, "release_steps": 12},
                            act,
                        )
                        extra_hover = max(0.0, float(repaired.get("place_hover_m", hover)) - hover)
                        release_steps = int(round(float(repaired.get("release_steps", 12))))
                cand_hand = Rotation.from_euler("z", yaw_err) * hand
                gp_xy0 = np.asarray(arm.grasp_point(), dtype=float)[:2] if hasattr(arm, "grasp_point") else point[:2]
                hover_xy = gp_xy0 + (xy_arr - cur_pos[:2])
                hover_pt = np.r_[hover_xy, point[2] + hover + extra_hover]
                if arm.reach_error(hover_pt, cand_hand) <= 1.25:
                    turn_steps = max(8, int(np.ceil(abs(yaw_err) / sd.PATTERN_TURN_RATE)))
                    yield from self.move(arm, [(hover_pt, cand_hand, close_cmd, turn_steps)])
                    use_hand = cand_hand

            # 3. Reference live XY correction to actual `arm.grasp_point()[:2]` (not planned `point[:2]`):
            #    when hover stalls at an inward shoulder limit, `xy - block_xy` includes hover IK error,
            #    so adding it onto `point[:2]` double-counts the offset and overshoots by 15-30 mm on descent.
            #    Using `gp_xy + (xy - block_xy) == xy - (block_xy - gp_xy)` cancels ONLY true in-hand slip.
            live_pos = self.object(label)[0]
            fix = xy_arr - live_pos[:2]
            gp_xy = np.asarray(arm.grasp_point(), dtype=float)[:2] if hasattr(arm, "grasp_point") else point[:2]
            desc_anchor = np.r_[gp_xy + fix, point[2]]
            print(
                f"[scripted_demo] {label} {np.linalg.norm(fix) * 1000:.0f} mm off over the spot, corrected"
                f" (gp_err {np.linalg.norm(gp_xy - point[:2]) * 1000:.0f} mm)",
                flush=True,
            )
            desc_keys = [
                (desc_anchor, use_hand, close_cmd, 30),
                (desc_anchor, use_hand, open_cmd, release_steps),
                (desc_anchor + [0.0, 0.0, hover], use_hand, open_cmd, 24),
            ]
            yield from self.move(arm, desc_keys)

            end_pos, end_rot, *_ = self.object(label)
            final_xy_err = float(np.linalg.norm(end_pos[:2] - xy_arr))
            final_yaw = sd.yaw_of(end_rot.as_matrix())
            final_yaw_err_deg = (
                abs(float(np.degrees((0.0 - final_yaw + period / 2.0) % period - period / 2.0))) if period > 0 else 0.0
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
            if hasattr(self, "stage_attribution_records"):
                self.stage_attribution_records.append(
                    {
                        "episode_id": f"block_{label}",
                        "task": getattr(self.env, "task_name", "g1d_build_block_pattern"),
                        "hand_name": getattr(getattr(arm, "robot", None), "asset_name", "g1d_wuji_hand2_1_with_glove"),
                        "accepted": place_out.ok,
                        "stages_ordered": list(bpd.PINCH_STAGES),
                        "last_outcomes": {k: v.to_dict() for k, v in ctx.last_outcomes.items()},
                        "steps_used": int(getattr(self, "step", 0)),
                        "step_budget": max(int(getattr(self, "step", 0)), 300),
                        "retries": len(policy.repair_log) if policy else 0,
                        "yaw_slip_deg": round(final_yaw_err_deg, 3),
                    }
                )
            self._pending_attribution = None
            self._emit_stage_update(place_out)
        else:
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
        """Finish background arm motions, then open both hands to 0 rad (`openness >= 0.8`)."""
        yield from super().finish()
        yield from self.release()


class HandLimiter:
    """Rate limiter for 54D (2x7D arm + 2x20D Wuji hand) commands AFTER `hand_joints()` expansion.

    Enforces:
      - arm joint targets >= `REAL_JOINT_MARGIN` inside soft limits, delta <= `REAL_ARM_VMAX / fps`;
      - 20D hand joint targets within `hand_limits`, per-joint delta <= `hand_rate` (`REAL_GRIP_RATE`).
    """

    def __init__(
        self,
        arms: list[Any],
        init_q: dict[str, np.ndarray],
        arm_limits: dict[str, np.ndarray],
        hand_limits: dict[str, np.ndarray],
        init_hand: dict[str, np.ndarray] | None = None,
        *,
        arm_vmax: float = sd.REAL_ARM_VMAX,
        joint_margin: float = sd.REAL_JOINT_MARGIN,
        hand_rate: float = HAND_RATE_MAX,
        fps: float = FPS,
    ) -> None:
        self.arms = list(arms)
        self.q = {k: np.asarray(v, dtype=float).copy() for k, v in init_q.items()}
        self.arm_lim = {
            k: np.asarray(lim, dtype=float).reshape(-1, 2) + np.array([joint_margin, -joint_margin], dtype=float)
            for k, lim in arm_limits.items()
        }
        self.hand_lim = {k: np.asarray(lim, dtype=float).reshape(-1, 2) for k, lim in hand_limits.items()}
        self.hand: dict[str, np.ndarray] = {}
        for a in self.arms:
            lim = self.hand_lim[a.grip_key]
            if init_hand is not None and a.grip_key in init_hand:
                h0 = np.asarray(init_hand[a.grip_key], dtype=float).reshape(-1)
            else:
                h0 = np.zeros(lim.shape[0], dtype=float)
            self.hand[a.grip_key] = np.clip(h0, lim[:, 0], lim[:, 1])
        self.dq_max = float(arm_vmax) / float(fps)
        self.dh_max = float(hand_rate)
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
    ) -> HandLimiter:
        arm_list = (
            list(arms)
            if arms is not None
            else [sd.Arm(env, r) for r in env.robot_manager.robot_list if r.type == "target"]
        )
        init_q = {a.arm_key: a.q() for a in arm_list}
        arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in arm_list}
        hand_limits = {a.grip_key: np.asarray(a.robot.hand_limits(), dtype=float) for a in arm_list}
        init_hand: dict[str, np.ndarray] = {}
        for a in arm_list:
            lim = hand_limits[a.grip_key]
            indices = getattr(a.robot, "gripper_joint_indices", None)
            if indices is not None and len(indices) == lim.shape[0]:
                h0 = sd.as_np(a.key.data.joint_pos[0, list(indices)]).reshape(-1)
            else:
                h0 = np.zeros(lim.shape[0], dtype=float)
            init_hand[a.grip_key] = np.clip(h0, lim[:, 0], lim[:, 1])
        return cls(
            arm_list,
            init_q,
            arm_limits,
            hand_limits,
            init_hand=init_hand,
            arm_vmax=arm_vmax,
            joint_margin=joint_margin,
            hand_rate=hand_rate,
            fps=fps,
        )

    def __call__(self, action: dict[str, Any]) -> dict[str, Any]:
        out = dict(action)
        for a in self.arms:
            if a.arm_key in out:
                q = np.clip(np.asarray(out[a.arm_key], dtype=float), *self.arm_lim[a.arm_key].T)
                step = q - self.q[a.arm_key]
                self.asked_arm = max(self.asked_arm, float(np.abs(step).max()))
                self.q[a.arm_key] = self.q[a.arm_key] + np.clip(step, -self.dq_max, self.dq_max)
                out[a.arm_key] = self.q[a.arm_key].copy()
            if a.grip_key in out:
                lim = self.hand_lim[a.grip_key]
                h = np.clip(np.asarray(out[a.grip_key], dtype=float).reshape(-1), lim[:, 0], lim[:, 1])
                step = h - self.hand[a.grip_key]
                max_abs = float(np.abs(step).max()) if step.size else 0.0
                self.asked_hand = max(self.asked_hand, max_abs)
                scale = min(1.0, self.dh_max / max_abs) if max_abs > 0.0 else 1.0
                self.hand[a.grip_key] = np.clip(
                    self.hand[a.grip_key] + step * scale,
                    lim[:, 0],
                    lim[:, 1],
                )
                out[a.grip_key] = self.hand[a.grip_key].tolist()
        return out

    def remaining_error(self, target: dict[str, Any]) -> float:
        """Largest remaining error (rad) between limiter state and `target` across all arms and hands."""
        err = 0.0
        for a in self.arms:
            if a.arm_key in target:
                q = np.clip(np.asarray(target[a.arm_key], dtype=float), *self.arm_lim[a.arm_key].T)
                err = max(err, float(np.abs(q - self.q[a.arm_key]).max()))
            if a.grip_key in target:
                lim = self.hand_lim[a.grip_key]
                h = np.clip(np.asarray(target[a.grip_key], dtype=float).reshape(-1), lim[:, 0], lim[:, 1])
                err = max(err, float(np.abs(h - self.hand[a.grip_key]).max()))
        return err

    def flush(self, target: dict[str, Any], max_steps: int = 60, tol: float = 1e-4) -> Iterator[dict[str, Any]]:
        """Yield extra rate-limited steps if any joint lags behind the final `target`."""
        for _ in range(max_steps):
            if self.remaining_error(target) <= tol:
                break
            yield self(target)


def stream_limited(
    env: Any,
    robot: WujiPinchRobot,
    raw_actions: Iterable[dict[str, Any]],
) -> Iterator[dict[str, Any]]:
    """Expand scalar pinch commands via `robot.hand_joints()` and enforce 54D `HandLimiter` limits."""
    limiter = HandLimiter.from_env(env, robot.arms)
    last_expanded: dict[str, Any] | None = None
    for raw in raw_actions:
        expanded = robot.hand_joints(raw)
        last_expanded = expanded
        yield limiter(expanded)
    if last_expanded is not None:
        yield from limiter.flush(last_expanded)


def _park_unused_arms(robot: WujiPinchRobot, used_arm_keys: set[str]) -> Iterator[dict[str, Any]]:
    if not hasattr(robot, "park_arm"):
        return
    for arm in getattr(robot, "arms", ()):
        if arm.arm_key not in used_arm_keys:
            yield from robot.park_arm(arm)


def _place_block_on_mark_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    robot.settle = sd.PATTERN_SETTLE
    blk = robot.object("block")
    table = float(blk[3])
    active_arm = robot.arm_for(blk[0][0])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    grasp = yield from sd.atomic_pick(robot, "block")
    mark = robot.object("mark")
    # Turn hand to PATTERN_PLACE_YAW (+-90 deg) when carrying to the central mark so arm IK
    # does not stall at shoulder limits (48-62 mm err when carrying at pick yaw +-45 deg).
    yield from sd.place_turned(robot, grasp, mark[0][:2], mark[4], "block")
    yield from sd.atomic_done(robot, grasp[0], table)


def _build_block_tower_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    robot.settle = sd.PATTERN_SETTLE
    labels = env.tower_labels(0)
    table = min(float(robot.object(label)[3]) for label in labels)
    site = np.asarray(bi.TOWER_XY, dtype=float)
    used_keys = {robot.arm_for(robot.object(label)[0][0]).arm_key for label in labels}
    yield from _park_unused_arms(robot, used_keys)

    for i, label in enumerate(labels):
        if i == 0:
            surface_est = table
        else:
            surface_est = float(robot.object(labels[i - 1])[4])
        # Dynamic pick lift clears lower tower layers so curled ring/pinky fingers do not topple them.
        lift = sd.HOVER + max(0.0, surface_est - table)
        grasp = yield from sd.atomic_pick(robot, label, lift=lift)
        if i == 0:
            target_xy = site
            surface = table
        else:
            below = robot.object(labels[i - 1])
            target_xy = below[0][:2]
            surface = float(below[4])
        print(
            f"[blocks_wuji] tower layer {i} ({label}) lift={lift:.3f} -> {target_xy.round(3)} on z={surface:.3f}",
            flush=True,
        )
        yield from sd.place_turned(robot, grasp, target_xy, surface, label)
        following = labels[i + 1] if i + 1 < len(labels) else None
        if following is None or robot.arm_for(robot.object(following)[0][0]) is not grasp[0]:
            x, y, up = sd.PATTERN_ASIDE
            side = np.sign(robot.home[grasp[0].arm_key][0][0])
            robot.send_aside(grasp[0], np.array([side * x, y, table + up]), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def _line_up_blocks_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    robot.settle = sd.PATTERN_SETTLE
    labels = ["block_0", "block_1", "block_2"]
    table = min(float(robot.object(label)[3]) for label in labels)
    used_keys = {robot.arm_for(robot.object(label)[0][0]).arm_key for label in labels}
    yield from _park_unused_arms(robot, used_keys)
    order = sorted(robot.arms, key=lambda a: robot.home[a.arm_key][0][0])
    plan = sorted(enumerate(labels), key=lambda p: order.index(robot.arm_for(robot.object(p[1])[0][0])))
    slots = block_atomic.row_slots()
    for n, (i, label) in enumerate(plan):
        grasp = yield from sd.atomic_pick(robot, label)
        yield from sd.place_turned(robot, grasp, np.asarray(slots[i], dtype=float), table, label)
        following = plan[n + 1][1] if n + 1 < len(plan) else None
        if following is None or robot.arm_for(robot.object(following)[0][0]) is not grasp[0]:
            x, y, up = sd.PATTERN_ASIDE
            side = np.sign(robot.home[grasp[0].arm_key][0][0])
            robot.send_aside(grasp[0], np.array([side * x, y, table + up]), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def _build_block_pattern_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    pattern_attr = getattr(env, "pattern", None)
    if pattern_attr and pattern_attr[0] is not None:
        labels = block_patterns.labels(pattern_attr[0])
        used_keys = {robot.arm_for(robot.object(label)[0][0]).arm_key for label in labels}
        yield from _park_unused_arms(robot, used_keys)
    yield from sd.block_pattern_actions(env, robot=robot)


def _select_tray_slot(free_slots: list[int], arm_x: float, tray_x: float) -> int:
    """Pick the best free tray slot for `arm_x -> tray_x`:
    - Same-side arm (`arm_x * tray_x > 0`) prefers near slot `1` (y=-0.45, 0 mm gp_err),
      saving far slot `0` (y=-0.39) for cross-midline drops.
    - Cross-midline arm (`arm_x * tray_x <= 0`) prefers far slot `0` (y=-0.39, 2-4 mm gp_err
      vs 44-72 mm shoulder-limit stall at near slot `1`).
    """
    if not free_slots:
        return 0
    if len(free_slots) > 1:
        preferred = 1 if (float(arm_x) * float(tray_x) > 0.0) else 0
        if preferred in free_slots:
            free_slots.remove(preferred)
            return preferred
    return free_slots.pop(0)


def _place_in_tray(
    robot: WujiPinchRobot,
    grasp: tuple[Any, ...],
    target_xy: np.ndarray,
    rim: float,
    label: str,
) -> Iterator[dict[str, Any]]:
    """Turn held block to `PATTERN_PLACE_YAW` and drop into tray from `rim + TRAY_DROP_CLEAR` with `TRAY_HOVER`.

    Keeping the wrist at `PATTERN_PLACE_YAW` (+-90 deg) avoids inward shoulder stalls near the midline and keeps
    the forearm/wrist on the near (-Y) side away from `card_0`/`card_1` behind the trays, while `TRAY_DROP_CLEAR`
    keeps curled ring/pinky fingers above the 2.5 cm tray walls during release and retraction.
    """
    arm, hand, offset, grip_height, _open_cmd, close_cmd = grasp
    yaw = (hand * sd.TOP_ROT.inv()).as_euler("zyx")[0]
    period = np.radians(min(block_patterns.YAW_PERIOD[sd.layout_entry(robot.env, label)["category"]], 180))
    in_hand = sd.yaw_of(robot.object(label)[1].as_matrix()) - (arm.pose()[1] * sd.TOP_ROT.inv()).as_euler("zyx")[0]
    final = sd.PATTERN_PLACE_YAW[arm.arm_key]
    if period:
        off = (final + in_hand + period / 2.0) % period - period / 2.0
        final -= off
    turn = sd.wrap(final - yaw)
    # Normalize placement pitch back to standard sd.TOP_ROT (60 deg) rather than inheriting an extreme
    # fallback pick pitch (e.g. 78 deg), which otherwise stalls ~45 mm short on near tray slots.
    held = Rotation.from_euler("z", final) * sd.TOP_ROT
    # If the cross-midline tray target is unreachable at `held` (miss > 1.0), search small wrist yaw /
    # pitch adjustments (tray drops do not check final block yaw) to avoid 40-70 mm shoulder-limit stalls.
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
                print(
                    f"[blocks_wuji] tray place fallback {label}: miss {base_miss:.2f} -> {best_cand[0]:.2f}",
                    flush=True,
                )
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


def _pick_named_block_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_pick_named_block: pick target_block up `PICK_LIFT` and hold hovering (must NOT call finish/release)."""
    robot.settle = sd.PATTERN_SETTLE
    blk = robot.object("target_block")
    active_arm = robot.arm_for(blk[0][0])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    arm, hand, _, _, _, close_cmd = yield from sd.atomic_pick(robot, "target_block", lift=sd.PICK_LIFT)
    yield from robot.move(arm, [(arm.grasp_point(), hand, close_cmd, sd.PICK_HOLD)])


def _stack_block_on_block_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_stack_block_on_block: stack top_block onto base_block with dynamic base-height clearance."""
    robot.settle = sd.PATTERN_SETTLE
    top_obj = robot.object("top_block")
    base = robot.object("base_block")
    table = min(float(top_obj[3]), float(base[3]))
    active_arm = robot.arm_for(top_obj[0][0])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    lift = sd.HOVER + max(0.0, float(base[4]) - table)
    grasp = yield from sd.atomic_pick(robot, "top_block", lift=lift)
    base = robot.object("base_block")
    yield from sd.place_turned(robot, grasp, base[0][:2], float(base[4]), "top_block")
    yield from sd.atomic_done(robot, grasp[0], table)


def _rotate_block_parallel_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_rotate_block_parallel: pick block, align long side along world X at start XY, release."""
    robot.settle = sd.PATTERN_SETTLE
    start, _, _, bottom, _ = robot.object("block")
    table = float(bottom)
    active_arm = robot.arm_for(start[0])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    grasp = yield from sd.atomic_pick(robot, "block")
    yield from sd.place_turned(robot, grasp, start[:2], table, "block")
    yield from sd.atomic_done(robot, grasp[0], table)


def _put_block_in_tray_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_put_block_in_tray: drop target_block into the 6 cm tray from above its walls with finger clearance."""
    robot.settle = sd.PATTERN_SETTLE
    blk = robot.object("target_block")
    table = float(blk[3])
    active_arm = robot.arm_for(blk[0][0])
    yield from _park_unused_arms(robot, {active_arm.arm_key})
    tray = robot.object("tray")
    rim = float(tray[4])
    lift = sd.HOVER + max(0.0, rim - table)
    grasp = yield from sd.atomic_pick(robot, "target_block", lift=lift)
    tray = robot.object("tray")
    yield from _place_in_tray(robot, grasp, tray[0][:2], float(tray[4]), "target_block")
    yield from sd.atomic_done(robot, grasp[0], table)


def _sort_blocks_raw(env: Any, robot: WujiPinchRobot) -> Iterator[dict[str, Any]]:
    """g1d_sort_blocks_by_{color,shape}: sort blocks into matching trays with rim clearance & card protection."""
    robot.settle = sd.PATTERN_SETTLE
    groups = env.groups[0]
    order = sorted(robot.arms, key=lambda a: robot.home[a.arm_key][0][0])  # left hand first
    plan = [(robot.arm_for(robot.object(b)[0][0]), box, b) for box in env.BOXES for b in groups[box]]
    if not plan:
        return
    plan.sort(key=lambda p: order.index(p[0]))
    used_keys = {arm.arm_key for arm, _, _ in plan}
    yield from _park_unused_arms(robot, used_keys)
    free = {box: [0, 1] for box in env.BOXES}
    table = min(float(robot.object(label)[3]) for *_, label in plan)
    for n, (arm, box, label) in enumerate(plan):
        tray_pos, tray_rot, _, _, rim = robot.object(box)
        lift = sd.HOVER + max(0.0, float(rim) - table)
        cat = sd.layout_entry(env, label)["category"]
        centre = robot.object(label)[0]
        period = np.radians(min(block_patterns.YAW_PERIOD[cat], 180))
        prefer = np.radians(block_patterns.grip_yaw(centre[0], centre[1]))
        grasp = yield from robot.pick(
            label,
            lift=lift,
            across=1,
            prefer=dict.fromkeys(robot.home, prefer),
            period=period,
            arm=arm,
        )
        tray_pos, tray_rot, _, _, rim = robot.object(box)
        slot = _select_tray_slot(free[box], float(robot.home[arm.arm_key][0][0]), float(tray_pos[0]))
        target = sd._tray_slot_xy(tray_pos, tray_rot, slot)
        print(f"[blocks_wuji] sort {label} ({cat}) -> {box} slot {slot} at {target.round(3)}", flush=True)
        yield from _place_in_tray(robot, grasp, target, float(rim), label)
        if n + 1 == len(plan) or plan[n + 1][0] is not arm:
            x, y, up = sd.PATTERN_ASIDE
            out = np.sign(robot.home[arm.arm_key][0][0])
            robot.send_aside(arm, np.array([out * x, y, table + up]), sd.PATTERN_ASIDE_ACTIONS)
    yield from robot.finish()


def place_block_on_mark_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _place_block_on_mark_raw(env, robot))


def build_block_tower_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _build_block_tower_raw(env, robot))


def line_up_blocks_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _line_up_blocks_raw(env, robot))


def build_block_pattern_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _build_block_pattern_raw(env, robot))


def pick_named_block_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _pick_named_block_raw(env, robot))


def stack_block_on_block_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _stack_block_on_block_raw(env, robot))


def rotate_block_parallel_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _rotate_block_parallel_raw(env, robot))


def put_block_in_tray_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _put_block_in_tray_raw(env, robot))


def sort_blocks_by_color_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _sort_blocks_raw(env, robot))


def sort_blocks_by_shape_actions(env: Any, *, expert_mode: str | None = None) -> Iterator[dict[str, Any]]:
    robot = WujiPinchRobot(env, expert_mode=expert_mode)
    yield from stream_limited(env, robot, _sort_blocks_raw(env, robot))


DEMOS = {
    "g1d_place_block_on_mark": place_block_on_mark_actions,
    "g1d_build_block_tower": build_block_tower_actions,
    "g1d_line_up_blocks": line_up_blocks_actions,
    "g1d_build_block_pattern": build_block_pattern_actions,
    "g1d_pick_named_block": pick_named_block_actions,
    "g1d_stack_block_on_block": stack_block_on_block_actions,
    "g1d_rotate_block_parallel": rotate_block_parallel_actions,
    "g1d_put_block_in_tray": put_block_in_tray_actions,
    "g1d_sort_blocks_by_color": sort_blocks_by_color_actions,
    "g1d_sort_blocks_by_shape": sort_blocks_by_shape_actions,
}
