"""Scripted wholebody expert for G1-D + Sharpa Wave W01 SE selecting and extracting a commanded beverage
from three densely packed retail-shelf columns (silver-capped full mineral water bottle 550 g, full 350 ml Pepsi
aluminum can 365 g, and full 350 ml green Chinese-logo Sprite slim tall can 365 g) on the ShenZhen lab tabletop
without touching any of the other 11-14 closely packed drinks, then transferring mid-air to the second hand for
a rock-steady upright standard standing hold.

Unified Two-Hand Top-Pick -> Body-Grasp Paradigm for ALL THREE beverages:
  Phase 00 (base_align):    Live closed-loop mobile-base positioning (`base_velocity = [vx, vyaw]`) from `y = -0.90 m`:
                            - Sprite (col 2) & Water bottle (col 0): roll cleanly forward to `y = -0.825 m`.
                            - Sandwiched Pepsi (col 1): turn left, roll forward-left to `(-0.11 m, -0.82 m)`, and angle
                              `-10 deg` toward the center column so the right picking arm aligns straight down the empty
                              front corridor (`0.69-0.83 rad` joint margin, ZERO crossing over Sprite!).
  Phase 0 (pre_shape):      Constant-lift calm S-curve overhead raise (`body_arm` parked still at relaxed `init_q`!)
                            and tight hover settle strictly above all 15 drinks directly over `(tx, ty)`.
  Phase 1 (approach):       Pure vertical descent (`dx=0, dy=0`, constant `LIFT_GRASP`, torso-stabilized integral trim)
                            straight down the narrow overhead corridor onto the target grip height.
  Phase 2 (grasp):          Freeze gravity-compensated arm command (`limiter.q`) and execute symmetric zero-drift radial
                            top clamp (`open -> mid -> closed -> hold`):
                            - Water bottle (550 g): 3-finger under-cap tripod form-closure (`34.2 N` radial clamp).
                            - Pepsi & Sprite cans (365 g): 4-finger overhead cylinder-top claw (`32.3 N` radial clamp).
  Phase 3 (lift):           Single monotonic S-curve vertical extraction (`dx=0, dy=0`, `LIFT_GRASP -> LIFT_HANDOVER`,
                            `< 0.060 m/s` -> zero sawtooth!) lifting cleanly clear of all dense neighbors.
  Phase 4 (carry_transfer): Staggered chest-front transfer in the robot's live base frame:
                            Stage 4a carries drink upright to chest-front handover zone while `body_arm` stays still;
                            Stage 4b holds drink steady while `body_arm` unfolds & pre-shapes a wide C-cradle.
  Phase 5 (body_grasp):     Freeze commanded top-arm joints; `body_arm` executes 2-stage calm lateral glide onto live
                            drink body center (`body_grip_up = 65/69/95 mm`) + thumb-synchronized 5-digit power wrap.
  Phase 6 (top_release -> stand_hold):
                            Bimanual hold -> C-shaped loosened top release with Task-3 bumpless load-transfer leveling
                            -> clean high retract of `pick_arm` to relaxed side `init_q` -> smooth transition to the
                            EXACT standard standing posture (`lift = 0.080 m`, `waist = [0, 0]`, `body_arm` holding the
                            drink dead upright at chest-front) paired 1:1 with Task 5 (`g1d_place_beverage`).

Also provides `ArmTableClearanceMonitor` (real URDF collision-STL clearance checker across ALL left & right arm,
forearm, wrist, palm, and finger links vs the ShenZhen lab tabletop) shared by both Task 4 and Task 5.
"""

from __future__ import annotations

from pathlib import Path
import struct
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from env.environment.isaaclab_compat import pose_wxyz  # noqa: E402
from scripts.datagen import dexhand_policy  # noqa: E402
from scripts.dexhands import (  # noqa: E402
    beverage_row_layouts as brl,
    pour_beans_sharpa as pbs,
    wb_control,
    x_anything_sharpa as xas,
)
from scripts.dexhands.wb_control import TorsoStabilizer  # noqa: E402, F401
from scripts.g1d import scripted_demo as sd  # noqa: E402
from scripts.objects import plastic_bottle_shape as bottle_shape  # noqa: E402

# ── 1. Silver-Capped Water Bottle: Palm-Down Overhead Under-Cap Tripod Grasp (from Task 3) ──
_TUCK_RING = (1.45, 0.0, 1.60, 1.25)
_TUCK_PINKY = (0.15, 1.45, 0.0, 1.60, 1.25)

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
CAP_CLOSED_POSE = np.array(
    [
        1.6077,
        -0.2285,
        0.3303,
        0.2868,
        0.0986,  # thumb [0..4] (-115 deg, r=13.0mm neck contact)
        0.8426,
        0.0532,
        0.5295,
        0.1879,  # index [5..8] (+35 deg, r=13.0mm neck contact)
        0.8840,
        -0.0016,
        0.5594,
        0.1468,  # middle [9..12] (+110 deg, r=13.0mm neck contact)
        *_TUCK_RING,
        *_TUCK_PINKY,
    ],
    dtype=float,
)
CAP_HOLD_POSE = np.array(
    [
        1.6058,
        -0.1050,
        0.4520,
        0.3392,
        0.2687,  # thumb [0..4] (14.5N radial, 0.0N tangential shear)
        1.0087,
        0.1274,
        0.9648,
        0.3200,  # index [5..8] (10.6N radial, 0.0N tangential shear)
        0.9885,
        -0.0641,
        0.8395,
        0.2341,  # middle [9..12] (7.5N radial, 0.0N tangential shear)
        *_TUCK_RING,
        *_TUCK_PINKY,
    ],
    dtype=float,
)
CAP_RELEASE_POSE = CAP_OPEN_POSE + 0.18 * (CAP_OPEN_POSE - CAP_CLOSED_POSE)

CAP_PINCH_REACH_RIGHT = np.array([0.08858, 0.01883, 0.14615], dtype=float)
CAP_INWARD_YAW_DEG = 22.0
CAP_PITCH_DOWN_DEG = 24.0
CAP_GRIP_Z_ABOVE_BOTTOM = 0.2055  # m under-cap neck collar below z=210..230 mm silver cap lip

# ── 2. Aluminum Soda Cans (Pepsi 58.0 mm OD & Sprite 55.4 mm OD): 4-Finger Overhead Cylinder-Top Claw ──
_TUCK_PINKY_CAN = (0.15, 1.50, 0.0, 1.65, 1.30)

CAN_PEPSI_REACH_RIGHT = np.array([0.09036, 0.00220, 0.14363], dtype=float)
CAN_PEPSI_OPEN_POSE = np.array(
    [
        1.5548,
        -0.3291,
        0.2253,
        -0.3291,
        0.6363,
        0.6550,
        0.0706,
        0.5149,
        0.1668,
        0.6277,
        -0.0145,
        0.5074,
        0.1686,
        0.6269,
        -0.0798,
        0.3974,
        0.0771,
        *_TUCK_PINKY_CAN,
    ],
    dtype=float,
)
CAN_PEPSI_CLOSED_POSE = np.array(
    [
        1.6217,
        -0.3129,
        0.2774,
        -0.1133,
        0.4524,
        0.7680,
        0.1321,
        0.4758,
        0.1157,
        0.7392,
        0.0111,
        0.4978,
        0.1385,
        0.7215,
        -0.0954,
        0.4156,
        0.0706,
        *_TUCK_PINKY_CAN,
    ],
    dtype=float,
)
CAN_PEPSI_HOLD_POSE = np.array(
    [
        1.5985,
        -0.1830,
        0.3861,
        -0.0222,
        0.5833,
        0.8535,
        0.1748,
        0.7002,
        0.1880,
        0.8398,
        0.0279,
        0.7774,
        0.2311,
        0.8248,
        -0.1075,
        0.7074,
        0.1728,
        *_TUCK_PINKY_CAN,
    ],
    dtype=float,
)
CAN_PEPSI_RELEASE_POSE = CAN_PEPSI_OPEN_POSE + 0.18 * (CAN_PEPSI_OPEN_POSE - CAN_PEPSI_CLOSED_POSE)

CAN_SPRITE_REACH_RIGHT = np.array([0.08987, 0.00461, 0.14490], dtype=float)
CAN_SPRITE_OPEN_POSE = np.array(
    [
        1.4858,
        -0.3291,
        0.2895,
        -0.3097,
        0.6416,
        0.6442,
        0.0792,
        0.4978,
        0.1564,
        0.6237,
        -0.0047,
        0.5010,
        0.1657,
        0.6291,
        -0.0743,
        0.3998,
        0.0877,
        *_TUCK_PINKY_CAN,
    ],
    dtype=float,
)
CAN_SPRITE_CLOSED_POSE = np.array(
    [
        1.5939,
        -0.3142,
        0.2979,
        -0.0513,
        0.4659,
        0.7604,
        0.1334,
        0.4617,
        0.1075,
        0.7318,
        0.0122,
        0.4976,
        0.1414,
        0.7266,
        -0.0985,
        0.4106,
        0.0758,
        *_TUCK_PINKY_CAN,
    ],
    dtype=float,
)
CAN_SPRITE_HOLD_POSE = np.array(
    [
        1.5838,
        -0.1839,
        0.4111,
        0.0310,
        0.5800,
        0.8503,
        0.1719,
        0.7016,
        0.1862,
        0.8340,
        0.0235,
        0.7823,
        0.2359,
        0.8285,
        -0.1167,
        0.6968,
        0.1756,
        *_TUCK_PINKY_CAN,
    ],
    dtype=float,
)
CAN_SPRITE_RELEASE_POSE = CAN_SPRITE_OPEN_POSE + 0.18 * (CAN_SPRITE_OPEN_POSE - CAN_SPRITE_CLOSED_POSE)

CAN_INWARD_YAW_DEG = 32.0  # +7.2 mm dense-grid STL neighbor clearance across ALL 3 columns
CAN_PITCH_DOWN_DEG = 22.0  # aligns all 4 pads to identical Z (dz < 0.2 mm) while palm/pinky stay > 22 mm above lid
CAN_GRIP_DEPTH_M = 0.015  # m below can top lid -> strictly on straight upper wall & >= +28 mm above body hand!
SPRITE_HANDOVER_BODY_GRIP_UP_M = 0.045  # m lower-mid body grip for 141.3 mm Sprite -> >= +18 mm live PhysX hhClr!
PEPSI_HANDOVER_BODY_GRIP_UP_M = 0.054  # m lower-mid body grip for 155.6 mm Pepsi -> >= +24 mm live PhysX hhClr!

# ── 3. Constant-Lift Overhead Hover/Descent, Monotonic Extraction, Handover & Standard Standing Hold ──
CAP_HOVER_DZ = 0.110  # m hover above cap grip_z (z ~ 1.066 m, +86 mm above 230 mm bottle caps)
CAN_HOVER_DZ = 0.135  # m hover above can grip_z (z ~ 1.001..1.016 m, strictly > 0.980 m tall water bottles!)
VERTICAL_LIFT_DZ_BOTTLE = 0.245  # m pure vertical extraction (bottle bottom clears 0.980 m neighbor caps!)
VERTICAL_LIFT_DZ_CAN = 0.258  # m pure vertical extraction (can bottom reaches z ~ 1.008 m, +90 mm clear of water caps!)

# Single constant lift during hover + descent (zero lift-vs-IK fight during narrow-corridor descent!)
LIFT_GRASP_BOTTLE = 0.140
LIFT_HANDOVER_BOTTLE = 0.275
WAIST_GRASP_PITCH_BOTTLE = 0.04
WAIST_HANDOVER_PITCH_BOTTLE = -0.015

LIFT_GRASP_CAN = 0.120
LIFT_HANDOVER_CAN = 0.240
WAIST_GRASP_PITCH_CAN = 0.14
WAIST_HANDOVER_PITCH_CAN = -0.010

# Canonical final standard standing posture (shared 1:1 with Task 5 `g1d_place_beverage`!)
STAND_LIFT = 0.080
STAND_WAIST_PITCH = 0.000
STAND_HOLD_X = 0.165  # m lateral offset toward body-holding arm (clears front water bottle col by +36 mm!)
STAND_HOLD_FWD = 0.340  # m forward from robot base center (in front of dense drink rows!)
STAND_HOLD_LIFT = brl.PLACE_STAND_LIFT  # 0.165 m drink bottom above tabletop
# Chair-flanked round-table standing hold (shared 1:1 with Task 5 `place_beverage_sharpa.py`!):
# Nudged 30 mm inward & +30 mm higher so wrist_pitch clears flanking shell chairs by >= +32..66 mm across ALL
# chair-safe base jitter (`bx in [0.020, 0.060]`, `yaw in [-3, +3] deg`) on BOTH left & right hands while keeping
# >= +18 mm clearance from front-row 230 mm water bottles!
FLANKED_STAND_HOLD_X = 0.135
FLANKED_STAND_HOLD_LIFT = 0.195
STAND_BODY_INWARD_YAW_DEG = 15.0

# Compatibility constants referenced by unit tests / introspection
LIFT_HOVER_BOTTLE = LIFT_GRASP_BOTTLE
LIFT_LIFTED_BOTTLE = LIFT_HANDOVER_BOTTLE
LIFT_HOVER_CAN = LIFT_GRASP_CAN
LIFT_LIFTED_CAN = LIFT_HANDOVER_CAN
LIFT_HOVER = LIFT_GRASP_CAN
LIFT_GRASP = LIFT_GRASP_CAN
WAIST_HOVER_PITCH = WAIST_GRASP_PITCH_CAN
WAIST_GRASP_PITCH = WAIST_GRASP_PITCH_CAN

# Mid-air bimanual handover & second-hand body wrap geometry (verified 0.0 mm IK & +13..63 mm real-STL H2H clearance)
HANDOVER_X_OFFSET = 0.015  # m slight shift toward picking arm in robot base frame
HANDOVER_FWD_CAN = 0.345  # m forward of robot base center (in front of dense drink rows & +90 mm above caps!)
HANDOVER_FWD_BOTTLE = 0.380  # m forward of robot base center in robot frame
BODY_INWARD_YAW_DEG = 20.0
BODY_SLIDE_CLEAR = 0.120  # m wide horizontal standoff during carry_transfer (zero mid-air brush!)
BODY_APPROACH_NEAR = 0.022  # m calm final lateral glide distance onto live drink axis
BODY_REACH_Z_OFFSET = -0.008  # m seat drink 8 mm closer to palm saddle
PALM_APPROACH_RELIEF = 0.001  # m gentle relief offsetting pbs.PALM_CLEAR=-0.002
BODY_CLOSED_EXTRA = dict(extra_pip=0.04, extra_dip=0.06, extra_thumb=0.22, extra_mcp=-0.02)
BODY_HOLD_EXTRA = dict(extra_pip=0.26, extra_dip=0.28, extra_thumb=0.40, extra_mcp=0.03)

# Nullspace posture bias acts on shoulder + elbow ONLY so nullspace never fights wrist orientation / leveler!
ARM_NULL_MASK = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)

# Motion smoothing & pacing (C2 S-curve ramps strictly within real-hardware limits -> waist_yaw <= 1.5 deg!)
IK_GAIN_MOVE = 0.66
ARM_VMAX_LOADED = 0.72  # rad/s (< 0.80 rad/s real-speed motion audit; crisp loaded transit)
ARM_VMAX_EMPTY = 0.76  # rad/s (< 0.80 rad/s real-speed motion audit; brisk unloaded transit)
HAND_VMAX = 4.20  # rad/s (0.140/step < 0.1498 REAL_GRIP_RATE; crisp finger open/close)
WAIST_SMOOTH_VMAX = 0.28  # rad/s (< 0.50 rad/s real-hardware waist limit; anti-wobble ramp)
LIFT_SMOOTH_VMAX = 0.072  # m/s (< 0.0765 m/s hardware clamp -> zero saturation shocks)
CARRY_SPEED = 0.0085  # m/action (~0.255 m/s) brisk mid-air carry

# ShenZhen lab tabletop slab bounds (real_scene5_shenzhen_lab, 1.20 m x 0.60 m desk at z=0.750 m)
TABLE_X_MIN = -0.60
TABLE_X_MAX = 0.60
TABLE_Y_MIN = -0.60
TABLE_Y_MAX = 0.00
TABLE_THICKNESS_M = 0.05

# Cached 70-link URDF collision hulls + AGV hull + fixed-joint parent chains for exact monitors
_COLLISION_HULL_CACHE: dict[str, dict[str, Any]] | None = None
_AGV_HULL_CACHE: dict[str, Any] | None = None


# Mid-air drop early-abort thresholds (strictly looser than acceptance MIN_LIFT_Z=0.14m & MAX_TARGET_TILT_DEG=3.0deg
# so no recoverable episode can ever false-abort, while dropped bottles abort within <= 8 steps instead of step 2400).
MIDAIR_DROP_HARD_DZ_M = 0.04  # m immediate abort when bottle has already fallen near/below tabletop
MIDAIR_DROP_HARD_TILT_DEG = 45.0  # deg immediate abort when bottle has severely toppled mid-air
MIDAIR_DROP_SOFT_DZ_M = 0.08  # m sustained loss of altitude threshold
MIDAIR_DROP_SOFT_TILT_DEG = 30.0  # deg sustained severe tilt threshold
MIDAIR_DROP_PERSIST_STEPS = 8  # consecutive soft-violation steps before aborting


def detect_midair_drop(
    dz_m: float,
    tilt_deg: float,
    consec_bad: int = 0,
    *,
    hard_dz_m: float = MIDAIR_DROP_HARD_DZ_M,
    hard_tilt_deg: float = MIDAIR_DROP_HARD_TILT_DEG,
    soft_dz_m: float = MIDAIR_DROP_SOFT_DZ_M,
    soft_tilt_deg: float = MIDAIR_DROP_SOFT_TILT_DEG,
    persist_steps: int = MIDAIR_DROP_PERSIST_STEPS,
) -> tuple[bool, int]:
    """Check whether a lifted beverage has suffered an unrecoverable mid-air drop.

    Returns ``(should_abort, next_consec_bad)``.
    """
    dz = float(dz_m)
    tilt = float(tilt_deg)
    if dz < float(hard_dz_m) or tilt > float(hard_tilt_deg):
        return True, int(consec_bad) + 1
    if dz < float(soft_dz_m) or tilt > float(soft_tilt_deg):
        nxt = int(consec_bad) + 1
        return nxt >= max(1, int(persist_steps)), nxt
    return False, 0


def scurve(u: float, ramp: float = 0.25) -> float:
    """C2-smooth trapezoidal S-curve (quintic accel/decel ramps + constant cruise)."""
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


def clamp_hand_rotation(
    nominal_rot: Rotation,
    desired_rot: Rotation,
    max_dev_deg: float = 6.0,
    max_roll_deg: float = 20.0,
    max_pitch_down_deg: float = 18.0,
    frame_rot: Rotation | None = None,
) -> Rotation:
    """Clamp downward-wrist pitch (`+rx <= max_dev_deg`) while allowing upward-wrist pitch & forward-axis roll.

    When `frame_rot` (station-to-world Z rotation) is given, clamping is performed in the station frame so
    pitch/roll limits remain invariant across arbitrary station yaw angles.
    """
    delta = (desired_rot * nominal_rot.inv()).as_rotvec()
    if frame_rot is not None:
        delta = frame_rot.inv().apply(delta)
    max_up = float(np.deg2rad(max_dev_deg))
    max_dn = float(np.deg2rad(max_pitch_down_deg))
    max_y = float(np.deg2rad(max_roll_deg))
    clamped = np.array(
        [
            float(np.clip(delta[0], -max_dn, max_up)),
            float(np.clip(delta[1], -max_y, max_y)),
            float(np.clip(delta[2], -max_up, max_up)),
        ],
        dtype=float,
    )
    if frame_rot is not None:
        clamped = frame_rot.apply(clamped)
    return Rotation.from_rotvec(clamped) * nominal_rot


def _read_stl_triangles_exact(path: Path) -> np.ndarray | None:
    """Read binary or ASCII STL triangles as `(N, 3, 3)` float64; return None if missing or git-lfs pointer."""
    if not path.exists():
        return None
    data = path.read_bytes()
    if len(data) <= 256 or (data[:5] == b"solid" and len(data) < 2000 and b"git-lfs" in data):
        return None
    if len(data) >= 84:
        ntri = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + ntri * 50:
            arr = np.frombuffer(
                data,
                dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                offset=84,
                count=ntri,
            )
            return arr["v"].astype(np.float64) if ntri else None
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            verts.append([float(x) for x in s.split()[1:4]])
    n_tri = len(verts) // 3
    if n_tri <= 0:
        return None
    return np.asarray(verts[: n_tri * 3], dtype=np.float64).reshape(n_tri, 3, 3)


def _read_stl_vertices_exact(path: Path) -> np.ndarray | None:
    """Read binary or ASCII STL vertices; return None if missing or a git-lfs pointer."""
    tris = _read_stl_triangles_exact(path)
    if tris is None or len(tris) == 0:
        return None
    pts = tris.reshape(-1, 3)
    return np.unique(pts, axis=0) if len(pts) else None


def _fib_sphere(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def _compact_support_hull(pts: np.ndarray, *, max_err_m: float = 0.0003, max_k: int = 80) -> tuple[np.ndarray, float]:
    """Build a compact convex-hull support subset with conservative radial pad (`pad_m`) for fast exact clearance."""
    from scipy.spatial import ConvexHull

    if len(pts) <= 4:
        return pts.copy(), 0.0001
    try:
        hull_v = pts[ConvexHull(pts).vertices]
    except Exception:
        hull_v = pts
    if len(hull_v) <= max_k:
        return hull_v.copy(), 0.00005
    dirs = np.vstack([_fib_sphere(240), np.eye(3), -np.eye(3)])
    proj = hull_v @ dirs.T
    target = proj.max(axis=0)
    chosen = list(np.unique(np.concatenate([np.argmax(hull_v, axis=0), np.argmin(hull_v, axis=0)])))
    cur = proj[chosen].max(axis=0)
    while len(chosen) < min(max_k, len(hull_v)):
        diff = target - cur
        worst_d = int(np.argmax(diff))
        if diff[worst_d] <= max_err_m:
            break
        best_v = int(np.argmax(proj[:, worst_d]))
        if best_v in chosen:
            break
        chosen.append(best_v)
        cur = np.maximum(cur, proj[best_v])
    subset = hull_v[chosen]
    test_dirs = np.vstack([_fib_sphere(480), np.eye(3), -np.eye(3)])
    err_m = float(max(0.0, ((hull_v @ test_dirs.T).max(axis=0) - (subset @ test_dirs.T).max(axis=0)).max()))
    return subset, float(err_m + 5e-5)


def _tf_mat(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    m[:3, 3] = xyz
    return m


def _load_monitored_arm_hand_hulls() -> dict[str, dict[str, Any]]:
    """Load exact local-frame collision hulls & fixed-joint parent chains for ALL 70 left/right arm & hand links."""
    global _COLLISION_HULL_CACHE
    if _COLLISION_HULL_CACHE is not None:
        return _COLLISION_HULL_CACHE

    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    urdf_path = robot_dir / "robot.urdf"
    out: dict[str, dict[str, Any]] = {}
    if not urdf_path.exists():
        _COLLISION_HULL_CACHE = out
        return out

    urdf_root = ET.parse(urdf_path).getroot()
    parent_map: dict[str, tuple[str, bool, np.ndarray]] = {}
    for joint in urdf_root.findall("joint"):
        pa = joint.find("parent").attrib["link"]
        ch = joint.find("child").attrib["link"]
        orig = joint.find("origin")
        xyz = np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()]) if orig is not None else np.zeros(3)
        rpy = np.array([float(x) for x in orig.attrib.get("rpy", "0 0 0").split()]) if orig is not None else np.zeros(3)
        parent_map[ch] = (pa, joint.attrib.get("type") == "fixed", _tf_mat(xyz, rpy))

    def resolve_movable_parent(link_name: str) -> tuple[str, np.ndarray | None]:
        cur = link_name
        tf = np.eye(4, dtype=np.float64)
        moved = False
        while cur in parent_map and parent_map[cur][1]:
            pa, _, t_step = parent_map[cur]
            tf = t_step @ tf
            cur = pa
            moved = True
        return cur, (tf if moved else None)

    mesh_cache: dict[str, tuple[np.ndarray, float]] = {}
    for link in urdf_root.findall("link"):
        name = link.attrib["name"]
        if not name.startswith(("left_", "right_")):
            continue
        cols = link.findall("collision")
        if not cols:
            continue
        pts_list: list[np.ndarray] = []
        pad_max = 0.0
        for col in cols:
            geom = col.find("geometry")
            if geom is None:
                continue
            mesh_el = geom.find("mesh")
            cyl_el = geom.find("cylinder")
            v: np.ndarray | None = None
            pad = 0.0
            if mesh_el is not None:
                fname = mesh_el.attrib["filename"]
                if fname not in mesh_cache:
                    raw_v = _read_stl_vertices_exact(robot_dir / fname)
                    if raw_v is not None:
                        mesh_cache[fname] = _compact_support_hull(raw_v)
                if fname in mesh_cache:
                    v, pad = mesh_cache[fname]
            elif cyl_el is not None:
                r = float(cyl_el.attrib["radius"])
                length = float(cyl_el.attrib["length"])
                ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
                v = np.vstack(
                    [
                        np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, -0.5 * length)]),
                        np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, +0.5 * length)]),
                    ]
                )
                pad = float(r * (1.0 - np.cos(np.pi / 24.0)) + 5e-5)
            if v is None:
                continue
            orig = col.find("origin")
            if orig is not None:
                xyz = np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()])
                rpy = np.array([float(x) for x in orig.attrib.get("rpy", "0 0 0").split()])
                v = (Rotation.from_euler("xyz", rpy).as_matrix() @ v.T).T + xyz
            pts_list.append(v)
            pad_max = max(pad_max, pad)
        if pts_list:
            parent_mov, parent_tf = resolve_movable_parent(name)
            out[name] = {
                "verts": np.vstack(pts_list),
                "pad_m": float(pad_max),
                "parent_movable": parent_mov,
                "parent_tf": parent_tf,
            }
    _COLLISION_HULL_CACHE = out
    return out


def _sample_outer_surface_cloud(tris: np.ndarray, *, edge_step_m: float = 0.006) -> tuple[np.ndarray, float]:
    """Build a dense outer-perimeter surface cloud from STL triangles for accurate point-to-OBB distance.

    Subdivides long flat-wall triangle edges (e.g. `AGV_link` has 523 mm side edges!) so sharp OBB corners
    approaching mid-edge cannot be missed by sparse corner support vertices.
    """
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    pts: list[np.ndarray] = [tris.reshape(-1, 3)]
    for a, b in ((v0, v1), (v1, v2), (v2, v0)):
        elen = np.linalg.norm(b - a, axis=1)
        for idx in np.flatnonzero(elen > edge_step_m):
            n = int(np.ceil(elen[idx] / edge_step_m))
            t = np.linspace(0.0, 1.0, n + 1)[:, None]
            pts.append(a[idx] * (1.0 - t) + b[idx] * t)
    all_pts = np.vstack(pts)
    ang = np.floor((np.arctan2(all_pts[:, 1], all_pts[:, 0]) + np.pi) / np.deg2rad(1.0)).astype(np.int64)
    zbin = np.floor((all_pts[:, 2] - all_pts[:, 2].min()) / 0.04).astype(np.int64)
    r2 = all_pts[:, 0] ** 2 + all_pts[:, 1] ** 2
    keys = ang * 100 + zbin
    order = np.argsort(-r2)
    _, first = np.unique(keys[order], return_index=True)
    shell = all_pts[order[first]]
    sup, _ = _compact_support_hull(all_pts)
    combined = np.vstack([shell, sup])
    q = np.round(combined / 0.004).astype(np.int64)
    _, uidx = np.unique(q, axis=0, return_index=True)
    # Half-voxel conservative margin (`<= 0.5 mm` at >= 20 mm; covers discretization along outer perimeter)
    return combined[uidx], 0.0005


def _load_agv_collision_hull() -> dict[str, Any]:
    """Load exact local-frame outer-surface collision cloud for `AGV_link` (mobile base chassis) from the G1-D URDF."""
    global _AGV_HULL_CACHE
    if _AGV_HULL_CACHE is not None:
        return _AGV_HULL_CACHE
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    urdf_path = robot_dir / "robot.urdf"
    out: dict[str, Any] = {}
    if not urdf_path.exists():
        _AGV_HULL_CACHE = out
        return out
    urdf_root = ET.parse(urdf_path).getroot()
    pts_list: list[np.ndarray] = []
    pad_max = 0.0
    for link in urdf_root.findall("link"):
        if link.attrib.get("name") != "AGV_link":
            continue
        for col in link.findall("collision"):
            mesh_el = col.find(".//mesh")
            if mesh_el is None:
                continue
            tris = _read_stl_triangles_exact(robot_dir / mesh_el.attrib["filename"])
            if tris is None:
                continue
            v, pad = _sample_outer_surface_cloud(tris, edge_step_m=0.006)
            orig = col.find("origin")
            if orig is not None:
                xyz = np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()])
                rpy = np.array([float(x) for x in orig.attrib.get("rpy", "0 0 0").split()])
                v = (Rotation.from_euler("xyz", rpy).as_matrix() @ v.T).T + xyz
            pts_list.append(v)
            pad_max = max(pad_max, pad)
    if pts_list:
        out = {"verts": np.vstack(pts_list), "pad_m": float(pad_max)}
    _AGV_HULL_CACHE = out
    return out


def _point_cloud_obb_distance(
    pts: np.ndarray,
    center_xy: np.ndarray,
    rmat_inv: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> float:
    """Exact conservative signed distance from world-frame point cloud `pts` to a Z-rotated OBB."""
    rel = pts.copy()
    rel[:, 0] -= center_xy[0]
    rel[:, 1] -= center_xy[1]
    loc = (rmat_inv @ rel.T).T
    d = np.maximum(0.0, np.maximum(lo - loc, loc - hi))
    dist = np.linalg.norm(d, axis=1)
    ins = np.all((loc >= lo) & (loc <= hi), axis=1)
    if np.any(ins):
        dist[ins] = -np.minimum(loc[ins] - lo, hi - loc[ins]).min(axis=1)
    return float(dist.min())


class ChairClearanceMonitor:
    """Exact 3D OBB clearance monitor across ALL 70 left/right arm & hand links PLUS `AGV_link` vs flanking chairs."""

    def __init__(self, env, art, *, obstacles: list[dict[str, Any]] | None = None) -> None:
        self.art = art
        self.origin = sd.as_np(env.scene_manager.env_origins[0])
        self.obstacles: list[tuple[str, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], float]] = []
        for obs in obstacles or []:
            cxy = np.asarray(obs["center_xy"], dtype=np.float64)
            yaw_rad = float(np.deg2rad(float(obs.get("yaw_deg", 0.0))))
            rmat_inv = Rotation.from_euler("z", -yaw_rad).as_matrix()
            boxes = [
                (np.asarray(b[0], dtype=np.float64), np.asarray(b[1], dtype=np.float64)) for b in obs.get("boxes", [])
            ]
            if boxes:
                obs_r = max(
                    float(np.hypot(x, y))
                    for lo, hi in boxes
                    for x in (float(lo[0]), float(hi[0]))
                    for y in (float(lo[1]), float(hi[1]))
                )
                self.obstacles.append((str(obs.get("name", "chair")), cxy, rmat_inv, boxes, obs_r))

        self.entries: list[tuple[str, int, np.ndarray | None, float, float]] = []
        if self.obstacles:

            def _entry_radius(verts: np.ndarray | None, pad: float) -> float:
                if verts is None or len(verts) == 0:
                    return float(pad)
                return float(np.linalg.norm(verts, axis=1).max()) + float(pad)

            hulls = _load_monitored_arm_hand_hulls()
            names = list(getattr(art, "body_names", []) or [])
            name_to_idx = {n: i for i, n in enumerate(names)}
            seen: set[str] = set()
            for lname, meta in hulls.items():
                if lname in name_to_idx:
                    v = meta["verts"]
                    pad = float(meta["pad_m"])
                    self.entries.append((lname, name_to_idx[lname], v, pad, _entry_radius(v, pad)))
                    seen.add(lname)
                elif meta["parent_tf"] is not None and meta["parent_movable"] in name_to_idx:
                    t_rel = meta["parent_tf"]
                    v_parent = (t_rel[:3, :3] @ meta["verts"].T).T + t_rel[:3, 3]
                    pad = float(meta["pad_m"])
                    self.entries.append(
                        (lname, name_to_idx[meta["parent_movable"]], v_parent, pad, _entry_radius(v_parent, pad))
                    )
                    seen.add(lname)
            if "AGV_link" in name_to_idx:
                agv_meta = _load_agv_collision_hull()
                if agv_meta:
                    v_agv = agv_meta["verts"]
                    pad_agv = float(agv_meta["pad_m"])
                    self.entries.append(
                        ("AGV_link", name_to_idx["AGV_link"], v_agv, pad_agv, _entry_radius(v_agv, pad_agv))
                    )
                else:
                    self.entries.append(("AGV_link", name_to_idx["AGV_link"], None, 0.27, 0.27))
                seen.add("AGV_link")
            monitored_tokens = (
                "_shoulder_",
                "_elbow_",
                "_wrist_",
                "_hand_",
                "_thumb_",
                "_index_",
                "_middle_",
                "_ring_",
                "_pinky_",
            )
            for idx, lname in enumerate(names):
                if lname in seen or not lname.startswith(("left_", "right_")):
                    continue
                if not any(tok in lname for tok in monitored_tokens):
                    continue
                if lname.endswith(("_tip", "_fingertip", "_imu_frame", "_VL")):
                    continue
                r_fb = _fallback_link_radius(lname)
                self.entries.append((lname, idx, None, r_fb, r_fb))

        self.active: bool = bool(self.obstacles)
        self.min_clearance_m: float = 1.0
        self.worst_link: str = ""
        self.worst_chair: str = ""
        self.worst_step: int = -1
        self.worst_phase: str = ""
        self.last_clearance_m: float = 1.0

    @classmethod
    def from_layout(cls, env, art, layout: dict[str, Any] | None) -> ChairClearanceMonitor:
        """Build chair monitor automatically from layout metadata (`Generalization.chair_obstacles`)."""
        layout = layout or {}
        gen = layout.get("Generalization") or {}
        obstacles = list(gen.get("chair_obstacles") or [])
        if not obstacles and str(gen.get("scene_profile", "")).lower().startswith("round_lounge_"):
            t_idx = int(gen.get("table_idx", 0))
            cxy = gen.get("table_center_xy")
            t_cxy = (float(cxy[0]), float(cxy[1])) if cxy is not None and len(cxy) >= 2 else None
            obstacles = brl.lounge_chair_obstacles(table_idx=t_idx, table_center_xy=t_cxy)
        return cls(env, art, obstacles=obstacles)

    def sample(self, step_idx: int, phase: str, *, record: bool = True) -> float:
        """Compute exact conservative clearance (m) across ALL 70 arm/hand links + `AGV_link` vs all chairs."""
        if not self.obstacles or not self.entries:
            self.last_clearance_m = 1.0
            return 1.0
        poses = sd.as_np(pose_wxyz(self.art.data.body_link_pose_w[0])).reshape(-1, 7)
        step_min = 1.0
        step_link = ""
        step_chair = ""

        for lname, idx, verts, pad, link_r in self.entries:
            p = poses[idx, :3] - self.origin
            if verts is not None:
                rmat = sd.from_wxyz(poses[idx, 3:]).as_matrix()
                pw = (rmat @ verts.T).T + p
            else:
                pw = p.reshape(1, 3)

            for cname, cxy, rmat_inv, boxes, obs_r in self.obstacles:
                # Exact radial lower-bound reject using precomputed link & obstacle outer radii
                if float(np.hypot(p[0] - cxy[0], p[1] - cxy[1])) - link_r - obs_r > step_min:
                    continue
                for lo, hi in boxes:
                    d = _point_cloud_obb_distance(pw, cxy, rmat_inv, lo, hi) - pad
                    if d < step_min:
                        step_min = d
                        step_link = lname
                        step_chair = cname

        self.last_clearance_m = step_min
        if record and step_min < self.min_clearance_m:
            self.min_clearance_m = step_min
            self.worst_link = step_link
            self.worst_chair = step_chair
            self.worst_step = int(step_idx)
            self.worst_phase = str(phase)
        return step_min


def _edge_plane_min_z(
    pw: np.ndarray,
    axis: int,
    plane_val: float,
    other_axis: int,
    other_min: float,
    other_max: float,
) -> float:
    """Minimum z along convex-hull segments crossing `pw[:, axis] == plane_val` within other-axis bounds."""
    neg = pw[:, axis] < plane_val
    pos = pw[:, axis] > plane_val
    if not (np.any(neg) and np.any(pos)):
        return float("inf")
    pn = pw[neg]
    pp = pw[pos]
    da = pp[None, :, axis] - pn[:, None, axis]
    t = (plane_val - pn[:, None, axis]) / np.maximum(da, 1e-12)
    other = pn[:, None, other_axis] + t * (pp[None, :, other_axis] - pn[:, None, other_axis])
    valid = (other >= other_min) & (other <= other_max)
    if not np.any(valid):
        return float("inf")
    z_int = pn[:, None, 2] + t * (pp[None, :, 2] - pn[:, None, 2])
    return float(np.where(valid, z_int, np.inf).min())


def _circle_chord_min_z(pw: np.ndarray, cx: float, cy: float, r_eff: float) -> float:
    """Exact minimum z along convex-hull chords of `pw` crossing the disk `(x-cx)^2+(y-cy)^2 <= r_eff^2`."""
    n = len(pw)
    if n < 2:
        return float("inf")
    rel = pw[:, :2] - np.array([cx, cy], dtype=np.float64)
    a_xy = rel[:, None, :]  # (n, 1, 2)
    d_xy = rel[None, :, :] - a_xy  # (n, n, 2)
    qa = np.einsum("ijk,ijk->ij", d_xy, d_xy)
    valid_seg = qa > 1e-12
    qb = 2.0 * np.einsum("ijk,ijk->ij", a_xy, d_xy)
    qc = np.einsum("ijk,ijk->ij", a_xy, a_xy) - float(r_eff) ** 2
    disc = qb * qb - 4.0 * qa * qc
    hit = valid_seg & (disc >= 0.0)
    if not np.any(hit):
        return float("inf")
    sqrt_d = np.sqrt(np.where(hit, disc, 0.0))
    denom = np.where(hit, 2.0 * qa, 1.0)
    t1 = (-qb - sqrt_d) / denom
    t2 = (-qb + sqrt_d) / denom
    t_lo = np.maximum(0.0, t1)
    t_hi = np.minimum(1.0, t2)
    in_seg = hit & (t_lo <= t_hi)
    if not np.any(in_seg):
        return float("inf")
    za = pw[:, None, 2]
    dz = pw[None, :, 2] - za
    z_lo = za + t_lo * dz
    z_hi = za + t_hi * dz
    z_min = np.minimum(z_lo, z_hi)
    return float(np.where(in_seg, z_min, np.inf).min())


def _fallback_link_radius(link_name: str) -> float:
    if any(k in link_name for k in ("shoulder", "elbow", "wrist_roll", "wrist_pitch")):
        return 0.042
    if any(k in link_name for k in ("wrist_yaw", "hand_flange", "hand_wrist", "hand_C_MC")):
        return 0.032
    return 0.012


class ArmTableClearanceMonitor:
    """Exact 70-link URDF convex-hull + edge/chord-clipping tabletop clearance monitor across ALL left & right
    shoulder, upper-arm, elbow, forearm, wrist, palm, and finger collision links (including fixed-joint
    children automatically resolved through their movable parent if Isaac Sim merges fixed joints).

    Supports both rectangular desks (`table_shape="rect"`, including arbitrary world SE(2) poses produced by
    `pour_beans_plus_layouts.transform`) and circular lounge tables (`table_shape="circle"`).
    """

    def __init__(
        self,
        env,
        art,
        *,
        table_z: float = brl.TABLE_HEIGHT,
        x_bounds: tuple[float, float] = (TABLE_X_MIN, TABLE_X_MAX),
        y_bounds: tuple[float, float] = (TABLE_Y_MIN, TABLE_Y_MAX),
        table_shape: str = "rect",
        table_center_xy: tuple[float, float] = (0.0, 0.0),
        table_radius: float = 0.38,
        desk_center_world_xy: tuple[float, float] | None = None,
        desk_yaw_deg: float = 0.0,
    ) -> None:
        self.art = art
        self.origin = sd.as_np(env.scene_manager.env_origins[0])
        self.table_z = float(table_z)
        self.table_shape = str(table_shape).lower()
        assert self.table_shape in ("rect", "circle"), f"Unsupported table_shape: {table_shape!r}"
        self.x_min, self.x_max = float(x_bounds[0]), float(x_bounds[1])
        self.y_min, self.y_max = float(y_bounds[0]), float(y_bounds[1])
        self.cx, self.cy = float(table_center_xy[0]), float(table_center_xy[1])
        self.table_radius = float(table_radius)
        self._canon_desk_center = np.array(
            [0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max)], dtype=float
        )
        if desk_center_world_xy is not None:
            self._world_desk_center = np.array(
                [float(desk_center_world_xy[0]), float(desk_center_world_xy[1])], dtype=float
            )
        else:
            self._world_desk_center = self._canon_desk_center.copy()
        self._desk_yaw_rad = float(np.deg2rad(float(desk_yaw_deg)))
        c_d, s_d = float(np.cos(-self._desk_yaw_rad)), float(np.sin(-self._desk_yaw_rad))
        self._desk_rot_inv_2d = np.array([[c_d, -s_d], [s_d, c_d]], dtype=float)
        self._has_desk_xform = bool(
            self.table_shape == "rect"
            and (
                abs(self._desk_yaw_rad) > 1e-6
                or float(np.linalg.norm(self._world_desk_center - self._canon_desk_center)) > 1e-5
            )
        )
        if self.table_shape == "circle":
            self.x_min, self.x_max = self.cx - self.table_radius, self.cx + self.table_radius
            self.y_min, self.y_max = self.cy - self.table_radius, self.cy + self.table_radius

        hulls = _load_monitored_arm_hand_hulls()
        names = list(getattr(art, "body_names", []) or [])
        name_to_idx = {n: i for i, n in enumerate(names)}
        monitored_tokens = (
            "_shoulder_",
            "_elbow_",
            "_wrist_",
            "_hand_",
            "_thumb_",
            "_index_",
            "_middle_",
            "_ring_",
            "_pinky_",
        )
        # Each entry: (link_name, pose_body_idx, local_verts_in_pose_body_frame_or_None, pad_or_radius_m)
        self.entries: list[tuple[str, int, np.ndarray | None, float]] = []
        seen: set[str] = set()

        for lname, meta in hulls.items():
            if lname in name_to_idx:
                self.entries.append((lname, name_to_idx[lname], meta["verts"], float(meta["pad_m"])))
                seen.add(lname)
            elif meta["parent_tf"] is not None and meta["parent_movable"] in name_to_idx:
                t_rel = meta["parent_tf"]
                v_parent = (t_rel[:3, :3] @ meta["verts"].T).T + t_rel[:3, 3]
                self.entries.append((lname, name_to_idx[meta["parent_movable"]], v_parent, float(meta["pad_m"])))
                seen.add(lname)

        # Fallback for any articulation arm/hand link not present in URDF hull map (e.g. LFS-less CI checkouts)
        for idx, lname in enumerate(names):
            if lname in seen or not lname.startswith(("left_", "right_")):
                continue
            if not any(tok in lname for tok in monitored_tokens):
                continue
            if lname.endswith(("_tip", "_fingertip", "_imu_frame", "_VL")):
                continue
            self.entries.append((lname, idx, None, _fallback_link_radius(lname)))

        self.min_clearance_m: float = 1.0
        self.worst_link: str = ""
        self.worst_step: int = -1
        self.worst_phase: str = ""
        self.last_clearance_m: float = 1.0

    @classmethod
    def from_layout(cls, env, art, layout: dict[str, Any] | None) -> ArmTableClearanceMonitor:
        """Build monitor automatically configured for rectangular or circular tabletop from layout metadata."""
        layout = layout or {}
        gen = layout.get("Generalization") or {}
        room = layout.get("Room") or {}
        table_z = float(room.get("table_height", gen.get("table_height_m", brl.TABLE_HEIGHT)))
        shape = str(gen.get("table_shape", "rect")).lower()
        if shape == "circle":
            cxy = gen.get("table_center_xy") or [0.0, 0.0]
            rad = float(gen.get("table_radius_m", brl.LOUNGE_TABLE_RADIUS))
            return cls(
                env,
                art,
                table_z=table_z,
                table_shape="circle",
                table_center_xy=(float(cxy[0]), float(cxy[1])),
                table_radius=rad,
            )
        xb = gen.get("table_x_bounds") or (TABLE_X_MIN, TABLE_X_MAX)
        yb = gen.get("table_y_bounds") or (TABLE_Y_MIN, TABLE_Y_MAX)
        desk_pose = gen.get("desk_pose_world")
        desk_center_world_xy: tuple[float, float] | None = None
        desk_yaw_deg = 0.0
        if isinstance(desk_pose, dict) and desk_pose.get("center_xy"):
            cxy = desk_pose["center_xy"]
            desk_center_world_xy = (float(cxy[0]), float(cxy[1]))
            desk_yaw_deg = float(desk_pose.get("yaw_deg", 0.0))
        elif room.get("default_pos") is not None and room.get("default_ori") is not None:
            rpos = room["default_pos"]
            rori = room["default_ori"]
            r_yaw = float(np.degrees(sd.from_wxyz(np.asarray(rori, dtype=float)).as_euler("xyz")[2]))
            canon_cx = 0.5 * (float(xb[0]) + float(xb[1]))
            canon_cy = 0.5 * (float(yb[0]) + float(yb[1]))
            if abs(r_yaw) > 1e-4 or abs(float(rpos[0]) - canon_cx) > 1e-4 or abs(float(rpos[1]) - canon_cy) > 1e-4:
                desk_center_world_xy = (float(rpos[0]), float(rpos[1]))
                desk_yaw_deg = r_yaw
        return cls(
            env,
            art,
            table_z=table_z,
            x_bounds=(float(xb[0]), float(xb[1])),
            y_bounds=(float(yb[0]), float(yb[1])),
            table_shape="rect",
            desk_center_world_xy=desk_center_world_xy,
            desk_yaw_deg=desk_yaw_deg,
        )

    def sample(self, step_idx: int, phase: str, *, record: bool = True) -> float:
        """Compute exact conservative clearance (m) across ALL left/right arm & hand collision hulls vs tabletop."""
        if not self.entries:
            self.last_clearance_m = 1.0
            return 1.0
        poses = sd.as_np(pose_wxyz(self.art.data.body_link_pose_w[0])).reshape(-1, 7)
        step_min = 1.0
        step_link = ""
        z_bot = self.table_z - TABLE_THICKNESS_M

        for lname, idx, verts, pad in self.entries:
            p = poses[idx, :3] - self.origin
            if verts is not None:
                rmat = sd.from_wxyz(poses[idx, 3:]).as_matrix()
                pw = (rmat @ verts.T).T + p
            else:
                pw = p.reshape(1, 3)

            if self._has_desk_xform:
                pw = pw.copy()
                rel_xy = pw[:, :2] - self._world_desk_center
                pw[:, :2] = (self._desk_rot_inv_2d @ rel_xy.T).T + self._canon_desk_center

            xmin = float(pw[:, 0].min())
            xmax = float(pw[:, 0].max())
            ymin = float(pw[:, 1].min())
            ymax = float(pw[:, 1].max())

            if self.table_shape == "circle":
                r_eff = self.table_radius + pad
                # Quick AABB reject outside disk + rim band (0.25 m radial margin)
                margin = max(step_min, 0.15) + r_eff
                if (
                    xmax < self.cx - margin
                    or xmin > self.cx + margin
                    or ymax < self.cy - margin
                    or ymin > self.cy + margin
                ):
                    continue
                rho = np.hypot(pw[:, 0] - self.cx, pw[:, 1] - self.cy)
                over = rho <= r_eff
                best_z = float(pw[over, 2].min()) if np.any(over) else float("inf")
                if len(pw) >= 2 and (
                    xmax >= self.cx - r_eff
                    and xmin <= self.cx + r_eff
                    and ymax >= self.cy - r_eff
                    and ymin <= self.cy + r_eff
                ):
                    z_c = _circle_chord_min_z(pw, self.cx, self.cy, r_eff)
                    if z_c < best_z:
                        best_z = z_c
                if np.isfinite(best_z):
                    c_over = float(best_z - pad - self.table_z)
                    if c_over < step_min:
                        step_min = c_over
                        step_link = lname
                # 360-deg circular rim clearance for vertices outside `r_eff` in the tabletop height band
                rim_mask = (~over) & (pw[:, 2] >= z_bot - pad) & (pw[:, 2] <= self.table_z + 0.08)
                if np.any(rim_mask):
                    dr = rho[rim_mask] - self.table_radius
                    dz = np.maximum(0.0, pw[rim_mask, 2] - self.table_z)
                    c_rim = float((np.hypot(dr, dz) - pad).min())
                    if c_rim < step_min:
                        step_min = c_rim
                        step_link = lname
                continue

            x_lo, x_hi = self.x_min - pad, self.x_max + pad
            y_lo, y_hi = self.y_min - pad, self.y_max + pad
            if xmax < x_lo or xmin > x_hi:
                continue

            # 1. Directly over/inside tabletop footprint (vertices + exact 4-plane convex-hull edge-clipping!)
            if ymax >= y_lo and ymin <= y_hi:
                over = (pw[:, 0] >= x_lo) & (pw[:, 0] <= x_hi) & (pw[:, 1] >= y_lo) & (pw[:, 1] <= y_hi)
                best_z = float(pw[over, 2].min()) if np.any(over) else float("inf")
                if len(pw) >= 2:
                    for axis, plane_val, o_axis, o_min, o_max in (
                        (1, y_lo, 0, x_lo, x_hi),
                        (1, y_hi, 0, x_lo, x_hi),
                        (0, x_lo, 1, y_lo, y_hi),
                        (0, x_hi, 1, y_lo, y_hi),
                    ):
                        z_e = _edge_plane_min_z(pw, axis, plane_val, o_axis, o_min, o_max)
                        if z_e < best_z:
                            best_z = z_e
                if np.isfinite(best_z):
                    c_over = float(best_z - pad - self.table_z)
                    if c_over < step_min:
                        step_min = c_over
                        step_link = lname

            # 2. Near tabletop front edge (y < y_min, z within slab band): 2D distance to front edge
            in_x = (pw[:, 0] >= x_lo) & (pw[:, 0] <= x_hi)
            front = in_x & (pw[:, 1] < y_lo) & (pw[:, 2] >= z_bot - pad) & (pw[:, 2] <= self.table_z + 0.04)
            if np.any(front):
                dy = self.y_min - pw[front, 1]
                dz = np.maximum(0.0, pw[front, 2] - self.table_z)
                c_edge = float((np.hypot(dy, dz) - pad).min())
                if c_edge < step_min:
                    step_min = c_edge
                    step_link = lname

        self.last_clearance_m = step_min
        if record and step_min < self.min_clearance_m:
            self.min_clearance_m = step_min
            self.worst_link = step_link
            self.worst_step = int(step_idx)
            self.worst_phase = str(phase)
        return step_min


class InterHandClearanceMonitor:
    """Exact 3D surface clearance monitor between ALL left hand+wrist collision hulls and ALL right hand+wrist
    collision hulls (including fixed-joint palm/wrist/elastomer links resolved through their movable parent)."""

    def __init__(self, env, art) -> None:
        self.art = art
        self.origin = sd.as_np(env.scene_manager.env_origins[0])

        hulls = _load_monitored_arm_hand_hulls()
        names = list(getattr(art, "body_names", []) or [])
        name_to_idx = {n: i for i, n in enumerate(names)}
        hand_wrist_tokens = (
            "_wrist_",
            "_hand_",
            "_thumb_",
            "_index_",
            "_middle_",
            "_ring_",
            "_pinky_",
        )
        self.left_entries: list[tuple[str, int, np.ndarray | None, float]] = []
        self.right_entries: list[tuple[str, int, np.ndarray | None, float]] = []
        seen: set[str] = set()

        for lname, meta in hulls.items():
            if not any(tok in lname for tok in hand_wrist_tokens):
                continue
            target_list = self.left_entries if lname.startswith("left_") else self.right_entries
            if lname in name_to_idx:
                target_list.append((lname, name_to_idx[lname], meta["verts"], float(meta["pad_m"])))
                seen.add(lname)
            elif meta["parent_tf"] is not None and meta["parent_movable"] in name_to_idx:
                t_rel = meta["parent_tf"]
                v_parent = (t_rel[:3, :3] @ meta["verts"].T).T + t_rel[:3, 3]
                target_list.append((lname, name_to_idx[meta["parent_movable"]], v_parent, float(meta["pad_m"])))
                seen.add(lname)

        for idx, lname in enumerate(names):
            if lname in seen or not lname.startswith(("left_", "right_")):
                continue
            if not any(tok in lname for tok in hand_wrist_tokens):
                continue
            if lname.endswith(("_tip", "_fingertip", "_imu_frame", "_VL")):
                continue
            target_list = self.left_entries if lname.startswith("left_") else self.right_entries
            target_list.append((lname, idx, None, _fallback_link_radius(lname)))

        self.min_clearance_m: float = 1.0
        self.worst_left_link: str = ""
        self.worst_right_link: str = ""
        self.worst_step: int = -1
        self.worst_phase: str = ""
        self.last_clearance_m: float = 1.0

    def sample(self, step_idx: int, phase: str, *, record: bool = True) -> float:
        """Compute exact conservative minimum 3D distance (m) between left and right hand+wrist hulls."""
        if not self.left_entries or not self.right_entries:
            self.last_clearance_m = 1.0
            return 1.0
        poses = sd.as_np(pose_wxyz(self.art.data.body_link_pose_w[0])).reshape(-1, 7)

        def _world_hulls(entries):
            out = []
            for lname, idx, verts, pad in entries:
                p = poses[idx, :3] - self.origin
                if verts is not None:
                    rmat = sd.from_wxyz(poses[idx, 3:]).as_matrix()
                    pw = (rmat @ verts.T).T + p
                else:
                    pw = p.reshape(1, 3)
                out.append((lname, pw, pw.min(axis=0), pw.max(axis=0), pad))
            return out

        l_hulls = _world_hulls(self.left_entries)
        r_hulls = _world_hulls(self.right_entries)
        step_min = 1.0
        worst_l = ""
        worst_r = ""

        for l_name, l_pts, l_lo, l_hi, l_pad in l_hulls:
            for r_name, r_pts, r_lo, r_hi, r_pad in r_hulls:
                # Exact 3D AABB lower bound skip (fast!)
                d_box = np.maximum(0.0, np.maximum(l_lo - r_hi, r_lo - l_hi))
                lb = float(np.linalg.norm(d_box)) - l_pad - r_pad
                if lb >= step_min:
                    continue
                diff = l_pts[:, None, :] - r_pts[None, :, :]
                d_surf = float(np.sqrt(np.min(np.einsum("ijk,ijk->ij", diff, diff)))) - l_pad - r_pad
                if d_surf < step_min:
                    step_min = d_surf
                    worst_l = l_name
                    worst_r = r_name

        self.last_clearance_m = step_min
        if record and step_min < self.min_clearance_m:
            self.min_clearance_m = step_min
            self.worst_left_link = worst_l
            self.worst_right_link = worst_r
            self.worst_step = int(step_idx)
            self.worst_phase = str(phase)
        return step_min


def clear_park_q(out_sign: float) -> np.ndarray:
    """Natural side-resting standby (`out_sign`: -1 left, +1 right), behind table edge & outside cam_head FOV."""
    s = -float(np.sign(out_sign))  # +1 left, -1 right
    return np.array([0.65, s * 0.28, 0.0, 0.95, 0.0, 0.0, 0.0], dtype=float)


def table_clear_park_q(out_sign: float) -> np.ndarray:
    """Table-clearing intermediate arm pose (+54 mm tabletop clearance; `out_sign`: -1 left, +1 right)."""
    s = -float(np.sign(out_sign))
    return np.array([0.55, s * 0.30, s * 0.90, -0.15, 0.0, 0.0, 0.0], dtype=float)


def pick_abduct_q(out_sign: float) -> np.ndarray:
    """Table-clearing lateral raise (+103..115 mm tabletop clearance & +45..68 mm drink clearance)."""
    s = -float(np.sign(out_sign))
    return np.array([0.55, s * 0.35, s * 1.15, 0.35, 0.0, 0.0, 0.0], dtype=float)


def flanked_raise_q(out_sign: float) -> np.ndarray:
    """Inboard curl-up raise for chair-flanked tables (`>= +53 mm` chair, `>= +56 mm` table, `>= +44 mm` drinks)."""
    s = -float(np.sign(out_sign))
    return np.array([0.95, s * 0.14, -s * 0.18, -0.85, 0.0, 0.0, 0.0], dtype=float)


def flanked_retract_high_q(out_sign: float) -> np.ndarray:
    """High-elbow retract waypoint for chair-flanked tables (`>= +100 mm` drink, `>= +55 mm` chairs, `+120 mm` tbl)."""
    s = -float(np.sign(out_sign))
    return np.array([-0.35, s * 0.26, s * 0.10, -0.85, 0.0, 0.0, 0.0], dtype=float)


def flanked_high_transit_q(out_sign: float) -> np.ndarray:
    """High-lift (`lift >= 0.11 m`) compact transit waypoint for chair-flanked body-arm raise & pick-arm retract.

    URDF 70-link STL verified on round lounge table: `>= +45 mm` chair, `>= +141 mm` table, `>= +61 mm` 15-drink
    clearance while cutting `2.60 rad` (`~130 frames`) of redundant elbow travel vs `flanked_raise_q`."""
    s = -float(np.sign(out_sign))
    return np.array([0.55, s * 0.16, -s * 0.12, 0.05, 0.0, 0.0, 0.0], dtype=float)


def overhead_ready_q(out_sign: float, *, is_center: bool = False) -> np.ndarray:
    """High pronated overhead-branch posture (`out_sign`: -1 left, +1 right), strictly above all 230 mm bottle caps."""
    s = -float(np.sign(out_sign))
    if is_center:
        return np.array([-0.72, s * 0.13, -s * 0.44, -0.25, s * 1.47, -0.06, -s * 0.72], dtype=float)
    return np.array([-0.72, s * 0.26, -s * 0.02, -0.22, s * 1.05, -0.12, -s * 1.10], dtype=float)


def overhead_arm_pref_q(out_sign: float, *, is_center: bool = False) -> np.ndarray:
    """CPU-verified natural pronated overhead arm posture maximizing joint-limit margins."""
    s = -float(np.sign(out_sign))
    if is_center:
        return np.array([-0.08, s * 0.12, -s * 0.43, -0.52, s * 1.46, -0.05, -s * 0.78], dtype=float)
    return np.array([-0.10, s * 0.22, s * 0.04, -0.32, s * 1.20, -0.38, -s * 0.65], dtype=float)


def base_tuck_q(out_sign: float) -> np.ndarray:
    """Compact hip-tucked posture during mobile-base turns (`+158 mm` table clearance even at +55 deg yaw!)."""
    s = -float(np.sign(out_sign))
    return np.array([0.75, s * 0.22, 0.0, 1.50, 0.0, 0.0, 0.0], dtype=float)


def body_high_ready_q(out_sign: float) -> np.ndarray:
    """High lateral clear waypoint (`+106..181 mm` drink & table clearance) before entering chest handover."""
    s = -float(np.sign(out_sign))
    return np.array([-0.38, s * 0.35, s * 0.35, 0.35, -s * 0.15, -0.35, -s * 0.30], dtype=float)


def body_ready_q(out_sign: float) -> np.ndarray:
    """CPU-URDF-verified wide side-wrap standoff pose (`+155 mm` inter-hand, `+152 mm` drink, `+266 mm` table clr!)."""
    s = -float(np.sign(out_sign))
    return np.array([-0.08, s * 0.36, s * 0.30, 0.65, -s * 0.14, -0.35, -s * 0.25], dtype=float)


def side_arm_pref_q(out_sign: float) -> np.ndarray:
    """Ergonomic horizontal forearm posture for side-wrapping the beverage body."""
    s = -float(np.sign(out_sign))
    return np.array([0.10, s * 0.15, s * 0.12, 0.25, 0.0, -0.20, -s * 0.10], dtype=float)


def horizontal_forearm_pref_q(out_sign: float) -> np.ndarray:
    """Preferred nullspace posture keeping elbow above wrist and wrist-to-hand horizontal (zero desk scrape)."""
    s = -float(np.sign(out_sign))
    return np.array([0.15, s * 0.12, s * 0.10, 0.25, 0.0, -0.25, -s * 0.10], dtype=float)


def relaxed_idle_hand_pose(limits: np.ndarray | None = None) -> np.ndarray:
    """Gentle natural relaxed finger curl for the resting idle hand."""
    q = np.r_[
        [0.45, -0.15, 0.05, 0.05, 0.12],
        [0.25, 0.0, 0.30, 0.18] * 3,
        [0.0, 0.25, 0.0, 0.30, 0.18],
    ]
    return pbs.clip_hand(q, limits)


def _palm_down_rotation(out_sign: float, inward_yaw_deg: float, pitch_down_deg: float) -> Rotation:
    """Palm-down overhead flange rotation (`+X_flange -> down`, `+Z_flange -> forward`, `+Y_flange -> left`)."""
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
    return rz * rx * Rotation.from_matrix(r0)


def top_cap_grasp(
    out_sign: float,
    inward_yaw_deg: float = CAP_INWARD_YAW_DEG,
    pitch_down_deg: float = CAP_PITCH_DOWN_DEG,
) -> tuple[Rotation, np.ndarray]:
    """Return `(hand_rot, reach_flange)` for palm-down overhead silver-cap tripod grasp."""
    out = float(np.sign(out_sign))
    rot = _palm_down_rotation(out, inward_yaw_deg, pitch_down_deg)
    reach = CAP_PINCH_REACH_RIGHT.copy()
    reach[1] *= out
    return rot, reach


def _can_interp_weight(radius: float, bev_type: str = "") -> float:
    if bev_type == "sprite":
        return 0.0
    if bev_type == "pepsi":
        return 1.0
    r_s = brl.BEVERAGE_SPECS["sprite"].radius_m
    r_p = brl.BEVERAGE_SPECS["pepsi"].radius_m
    return float(np.clip((float(radius) - r_s) / max(r_p - r_s, 1e-6), 0.0, 1.0))


def can_top_grasp(
    out_sign: float,
    radius: float,
    *,
    bev_type: str = "",
    inward_yaw_deg: float = CAN_INWARD_YAW_DEG,
    pitch_down_deg: float = CAN_PITCH_DOWN_DEG,
) -> tuple[Rotation, np.ndarray]:
    """Return `(hand_rot, reach_flange)` for palm-down 4-finger overhead precision can claw grasp."""
    out = float(np.sign(out_sign))
    t = _can_interp_weight(radius, bev_type)
    rot = _palm_down_rotation(out, inward_yaw_deg, pitch_down_deg)
    reach = (1.0 - t) * CAN_SPRITE_REACH_RIGHT + t * CAN_PEPSI_REACH_RIGHT
    reach = reach.copy()
    reach[1] *= out
    return rot, reach


def can_claw_poses(
    radius: float,
    *,
    bev_type: str = "",
    limits: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(q_open, q_closed, q_hold)` 22D Sharpa poses for overhead 4-finger cylinder-top can extraction."""
    t = _can_interp_weight(radius, bev_type)
    q_open = (1.0 - t) * CAN_SPRITE_OPEN_POSE + t * CAN_PEPSI_OPEN_POSE
    q_cls = (1.0 - t) * CAN_SPRITE_CLOSED_POSE + t * CAN_PEPSI_CLOSED_POSE
    q_hold = (1.0 - t) * CAN_SPRITE_HOLD_POSE + t * CAN_PEPSI_HOLD_POSE
    return (
        pbs.clip_hand(q_open, limits),
        pbs.clip_hand(q_cls, limits),
        pbs.clip_hand(q_hold, limits),
    )


def can_claw_release_pose(
    radius: float,
    *,
    bev_type: str = "",
    limits: np.ndarray | None = None,
) -> np.ndarray:
    """Return wide C-shaped loosened 22D release pose (+6..8 mm radial air gap) for top can hand."""
    t = _can_interp_weight(radius, bev_type)
    q_rel = (1.0 - t) * CAN_SPRITE_RELEASE_POSE + t * CAN_PEPSI_RELEASE_POSE
    return pbs.clip_hand(q_rel, limits)


def body_side_grasp(
    out_sign: float,
    radius: float,
    *,
    inward_yaw_deg: float = BODY_INWARD_YAW_DEG,
    base_yaw_rad: float = 0.0,
) -> tuple[Rotation, np.ndarray, np.ndarray]:
    """Return `(hand_rot_world, reach_flange, palm_in_dir_world)` for side-wrapping a drink body."""
    out = float(np.sign(out_sign))
    base_rot, reach = pbs.side_grasp(out, float(radius))
    reach = reach.copy()
    reach[2] += BODY_REACH_Z_OFFSET
    rz_in = Rotation.from_euler("z", out * np.deg2rad(float(inward_yaw_deg)))
    rz_base = Rotation.from_euler("z", float(base_yaw_rad))
    rot = rz_base * rz_in * base_rot
    palm_in = (rz_base * rz_in).apply(np.array([-out, 0.0, 0.0]))
    palm_in /= max(float(np.linalg.norm(palm_in)), 1e-6)
    return rot, reach, palm_in


def body_hand_poses(
    radius: float,
    limits: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return `(open, pre, mid, closed, hold, release)` 22D Sharpa poses for 5-digit cylindrical body wrap."""
    r = float(radius)
    b_open = pbs.clip_hand(pbs.OPEN_POSE, limits)
    b_pre = pbs.adapted_preshape_pose(r + 0.003, limits)
    b_rel = pbs.adapted_preshape_pose(r + 0.009, limits)
    b_closed = pbs.adapted_closed_pose(r, limits, **BODY_CLOSED_EXTRA)
    b_hold = pbs.adapted_closed_pose(r, limits, **BODY_HOLD_EXTRA)
    # Lower-profile thumb preshape for bimanual handover: keeps thumb -22 mm LOWER (strictly below top-pick hand!)
    # while opening radially wider (+60 mm clearance around can wall) during lateral body approach!
    b_pre_low = b_pre.copy()
    b_pre_low[0] = 0.35 * b_pre[0] + 0.65 * b_closed[0]
    b_pre_low[1] = b_pre[1] - 0.22
    b_pre_low = pbs.clip_hand(b_pre_low, limits)
    # Thumb-synchronized midpoint: thumb leads to 65% while 4 fingers move 45% -> simultaneous contact, zero shove!
    b_mid_raw = 0.55 * b_pre_low + 0.45 * b_closed
    b_mid_raw[: pbs.THUMB_COUNT] = 0.35 * b_pre_low[: pbs.THUMB_COUNT] + 0.65 * b_closed[: pbs.THUMB_COUNT]
    b_mid = pbs.clip_hand(b_mid_raw, limits)
    return dict(open=b_open, pre=b_pre, pre_low=b_pre_low, mid=b_mid, closed=b_closed, hold=b_hold, release=b_rel)


class ActiveWaistYawDamper:
    """Smooth bounded PI+D active trim on `waist_joint_state[0]` keeping physical `torso_Joint` dead straight (~0 deg).

    Cancels static gravity-induced yaw deflection when `Yaw_Joint` pitches forward and actively damps the compliant
    `torso_Joint` (~1.6 Hz, kp=80, kd=3) oscillation without ever introducing step impulses.
    """

    def __init__(
        self,
        *,
        ki: float = 0.110,
        kd: float = 0.105,
        leak: float = 0.992,
        max_i_rad: float = 0.055,
        max_d_rad: float = 0.042,
        max_cmd_rad: float = 0.080,
        slew_rad_per_step: float = 0.0070,
    ) -> None:
        self.ki = float(ki)
        self.kd = float(kd)
        self.leak = float(leak)
        self.max_i_rad = float(max_i_rad)
        self.max_d_rad = float(max_d_rad)
        self.max_cmd_rad = float(max_cmd_rad)
        self.slew = float(slew_rad_per_step)
        self.i_term = 0.0
        self.wy_prev: float | None = None
        self.wy_dot_lpf = 0.0
        self.cmd = 0.0

    def step(self, waist_yaw_meas_rad: float, *, enabled: bool = True) -> float:
        wy = float(waist_yaw_meas_rad)
        if self.wy_prev is None:
            wy_dot = 0.0
        else:
            wy_dot = (wy - self.wy_prev) * float(pbs.FPS)
        self.wy_prev = wy
        self.wy_dot_lpf = 0.55 * self.wy_dot_lpf + 0.45 * wy_dot
        if enabled:
            self.i_term = float(np.clip(self.leak * self.i_term - self.ki * wy, -self.max_i_rad, self.max_i_rad))
            d_term = float(np.clip(-self.kd * self.wy_dot_lpf, -self.max_d_rad, self.max_d_rad))
            target = float(np.clip(self.i_term + d_term, -self.max_cmd_rad, self.max_cmd_rad))
        else:
            self.i_term *= 0.90
            target = 0.0
        self.cmd += float(np.clip(target - self.cmd, -self.slew, self.slew))
        return self.cmd


class ContinuousVesselLeveler(wb_control.ContinuousVesselLeveler):
    """Smooth bounded horizontal-axis orientation leveler keeping the held beverage dead upright."""

    def __init__(self, hand_rot_ref: Rotation, *, max_trim_deg: float = 14.0, alpha: float = 0.24, leak: float = 0.996):
        super().__init__(hand_rot_ref, max_trim_deg=max_trim_deg, alpha=alpha, leak=leak)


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
    rot_weight: float = 0.44,
    null_mask: np.ndarray | None = ARM_NULL_MASK,
) -> np.ndarray:
    """Critically damped IK step with optional torso stabilization and wrist-safe nullspace posture regularization."""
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


def _carry_steps(p0: np.ndarray, p1: np.ndarray, min_steps: int = 20) -> int:
    return max(int(np.ceil(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) / CARRY_SPEED)), min_steps)


def arm_link_telemetry(arm) -> dict[str, float]:
    """Read live world-frame elbow/wrist/flange heights and forearm angle from the articulation."""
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
    return out


def _infer_drink_geometry(tgt_obj) -> tuple[str, float, float, float, float]:
    """Return `(beverage_type, radius_m, height_m, bottom_local_m, grip_up_m)` from instance config."""
    cfg = dict(getattr(tgt_obj, "instance_config", {}) or {})
    scale = float(np.asarray(getattr(tgt_obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
    bev_type = str(cfg.get("beverage_type", ""))
    if not bev_type:
        cat = str(cfg.get("category", ""))
        for k, spec in brl.BEVERAGE_SPECS.items():
            if spec.category == cat:
                bev_type = k
                break
    spec = brl.BEVERAGE_SPECS.get(bev_type)
    phys = cfg.get("physics") or {}
    size = phys.get("size")
    if "beverage_radius_m" in cfg:
        r = float(cfg["beverage_radius_m"]) * scale
    elif spec is not None:
        r = float(spec.radius_m) * scale
    elif size is not None and len(size) >= 2:
        r = 0.25 * (float(size[0]) + float(size[1])) * scale
    else:
        r = 0.030 * scale

    if "beverage_height_m" in cfg:
        h = float(cfg["beverage_height_m"]) * scale
    elif spec is not None:
        h = float(spec.height_m) * scale
    elif size is not None and len(size) >= 3:
        h = float(size[2]) * scale
    else:
        h = 0.155 * scale

    if "beverage_bottom_local_m" in cfg:
        bottom_local = float(cfg["beverage_bottom_local_m"]) * scale
    elif cfg.get("cavity") and "bottom" in cfg["cavity"]:
        bottom_local = float(cfg["cavity"]["bottom"]) * scale
    else:
        bottom_local = -0.5 * h

    if "beverage_grip_up_m" in cfg:
        grip_up = float(cfg["beverage_grip_up_m"]) * scale
    elif spec is not None:
        grip_up = float(spec.grip_up_m) * scale
    else:
        grip_up = float(np.clip(0.45 * h, 0.062, 0.105))

    return bev_type or "unknown", r, h, bottom_local, grip_up


def sharpa_beverage_row_actions(
    env,
    target_label: str = "target_drink",
    *,
    state: dict[str, Any] | None = None,
):
    """Yield wholebody actions for G1-D Sharpa Wave W01 SE:
    1. Live mobile-base alignment (`base_velocity`) to align cleanly with the commanded column;
    2. Narrow-corridor overhead top extraction straight UP clear of all 14 densely packed neighbors;
    3. Mid-air transfer to chest-front & second-hand 5-digit cylindrical body grasp;
    4. Bumpless C-shaped top release, clean top-hand retract, and steady standard standing hold."""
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
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    base_arms = [sd.Arm(env, r) for r in robots]

    tgt_obj = lm.get_scene_object(0, lm.get_instance_name(0, target_label))
    bev_type, radius, height, bottom_local, body_grip_up = _infer_drink_geometry(tgt_obj)
    scale = float(np.asarray(getattr(tgt_obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
    if bev_type == "sprite":
        body_grip_up = min(body_grip_up, SPRITE_HANDOVER_BODY_GRIP_UP_M * scale)
    elif bev_type == "pepsi":
        body_grip_up = min(body_grip_up, PEPSI_HANDOVER_BODY_GRIP_UP_M * scale)
    layout = (lm.saved_layouts[0] or {}) if getattr(lm, "saved_layouts", None) else {}
    gen = layout.get("Generalization") or {}
    pos0, _ = lm.get_instance_pose(0, label=target_label)
    pos0 = sd.as_np(pos0)
    bottom_z0 = float(pos0[2] + bottom_local)
    table_z = float((layout.get("Room") or {}).get("table_height", brl.TABLE_HEIGHT))
    station_origin_xy = np.asarray(gen.get("station_origin_xy") or [0.0, 0.0], dtype=float)
    station_yaw_rad = float(np.deg2rad(float(gen.get("station_yaw_deg", 0.0))))
    r_station = Rotation.from_euler("z", station_yaw_rad)
    robot_align_bx = float(gen.get("robot_align_bx_m", 0.075))
    base_align_center_lateral = bool(gen.get("base_align_center_lateral", True))
    fixed_base_align = bool(gen.get("fixed_base_align", False))

    pos0_sta = r_station.inv().apply(
        np.array([float(pos0[0] - station_origin_xy[0]), float(pos0[1] - station_origin_xy[1]), 0.0], dtype=float)
    )

    # Left arm picks left column (`col 0`); right arm picks center (`col 1`) & right (`col 2`) columns.
    # Prefer layout `Generalization` (`pick_side` / `target_col_idx`) so spatial OOD shifts (`+-25 mm`) never
    # misclassify a center-column drink as left-column; fall back to station-frame midpoint `-0.043 m`.
    right_idx = next(i for i, a in enumerate(base_arms) if a.arm_key.startswith("right"))
    left_idx = next(i for i, a in enumerate(base_arms) if a.arm_key.startswith("left"))
    gen_pick_side = str(gen.get("pick_side", "")).lower()
    if gen_pick_side in ("left", "right"):
        pick_idx = left_idx if gen_pick_side == "left" else right_idx
    elif "target_col_idx" in gen:
        pick_idx = left_idx if int(gen["target_col_idx"]) == 0 else right_idx
    else:
        pick_idx = left_idx if float(pos0_sta[0]) < -0.043 else right_idx
    body_idx = right_idx if pick_idx == left_idx else left_idx

    pick_out = -1.0 if base_arms[pick_idx].arm_key.startswith("left") else 1.0
    body_out = -pick_out
    if "target_col_idx" in gen:
        is_center = int(gen["target_col_idx"]) == 1
    else:
        is_center = abs(float(pos0_sta[0])) < 0.043
    mobile_base_cfg = gen.get("mobile_base") if isinstance(gen.get("mobile_base"), dict) else None
    has_mobile_stop = bool(mobile_base_cfg and mobile_base_cfg.get("stop_base"))
    is_center_branch = is_center and (not has_mobile_stop) and (fixed_base_align or not base_align_center_lateral)
    is_water_bottle = bev_type == "water_bottle"
    dz_table = float(table_z - brl.TABLE_HEIGHT)

    if is_water_bottle:
        cavity = (getattr(tgt_obj, "instance_config", {}) or {}).get("cavity") or bottle_shape.bottle_cavity_profile(
            with_cap=True
        )
        cap_meta = cavity.get("cap") or {}
        cap_z_above = float(cap_meta.get("z_center_above_bottom", CAP_GRIP_Z_ABOVE_BOTTOM)) * scale
        grip_z0 = bottom_z0 + min(cap_z_above, CAP_GRIP_Z_ABOVE_BOTTOM * scale)
        grasp_rot_local, grasp_reach = top_cap_grasp(pick_out)
        inward_yaw_deg = CAP_INWARD_YAW_DEG
        grasp_strategy = "overhead_cap_tripod_bimanual"
        hover_dz = CAP_HOVER_DZ
        extract_dz = VERTICAL_LIFT_DZ_BOTTLE
        lf_grasp_val = LIFT_GRASP_BOTTLE + dz_table
        lf_handover_val = LIFT_HANDOVER_BOTTLE + dz_table
        # On lower lounge tables (`dz_table < -0.05`, e.g. top_z=0.62 m), lift_grasp drops cleanly to ~0.01 m
        # so wp_grasp=0.00 achieves 0.1 mm IK error & 0.70 rad joint margin with ZERO static gravity-yaw torque!
        wp_grasp_val = 0.00 if dz_table < -0.05 else WAIST_GRASP_PITCH_BOTTLE
        wp_handover_val = WAIST_HANDOVER_PITCH_BOTTLE
        ho_fwd = HANDOVER_FWD_BOTTLE
    else:
        grip_z0 = bottom_z0 + height - CAN_GRIP_DEPTH_M * scale
        grasp_rot_local, grasp_reach = can_top_grasp(pick_out, radius, bev_type=bev_type)
        inward_yaw_deg = CAN_INWARD_YAW_DEG
        grasp_strategy = "overhead_can_4f_claw_bimanual"
        hover_dz = CAN_HOVER_DZ
        extract_dz = VERTICAL_LIFT_DZ_CAN
        lf_grasp_val = LIFT_GRASP_CAN + dz_table
        lf_handover_val = LIFT_HANDOVER_CAN + dz_table
        wp_grasp_val = 0.00 if dz_table < -0.05 else WAIST_GRASP_PITCH_CAN
        wp_handover_val = WAIST_HANDOVER_PITCH_CAN
        ho_fwd = HANDOVER_FWD_CAN
    grasp_rot = r_station * grasp_rot_local

    _, body_reach_init, _ = body_side_grasp(body_out, radius, base_yaw_rad=station_yaw_rad)
    pick_arm = pbs.HandArm(env, robots[pick_idx], grasp_reach)
    body_arm = pbs.HandArm(env, robots[body_idx], body_reach_init)
    arms = [pick_arm, body_arm]

    if state is not None:
        state["beverage_type"] = bev_type
        state["grasp_strategy"] = grasp_strategy
        state["pick_arm_key"] = pick_arm.arm_key
        state["body_arm_key"] = body_arm.arm_key
        state["idle_arm_key"] = body_arm.arm_key
        state["pick_hand_key"] = pick_arm.grip_key
        state["body_hand_key"] = body_arm.grip_key
        state["pick_side"] = "left" if pick_out < 0 else "right"
        state["body_side"] = "left" if body_out < 0 else "right"
        state["fixed_base_align"] = fixed_base_align
        state["front_yaw_deg"] = float(inward_yaw_deg)
        state["inward_yaw_deg"] = float(inward_yaw_deg)
        state["target_radius_m"] = round(float(radius), 5)
        state["target_height_m"] = round(float(height), 5)
        state["body_grip_up_m"] = round(float(body_grip_up), 5)

    # Top-picking hand poses
    p_open_flat = pbs.clip_hand(pbs.OPEN_POSE, pick_arm.hand_limits)
    if is_water_bottle:
        p_pre = pbs.clip_hand(CAP_OPEN_POSE, pick_arm.hand_limits)
        p_closed = pbs.clip_hand(CAP_CLOSED_POSE, pick_arm.hand_limits)
        p_hold = pbs.clip_hand(CAP_HOLD_POSE, pick_arm.hand_limits)
        p_release = pbs.clip_hand(CAP_RELEASE_POSE, pick_arm.hand_limits)
    else:
        p_pre, p_closed, p_hold = can_claw_poses(radius, bev_type=bev_type, limits=pick_arm.hand_limits)
        p_release = can_claw_release_pose(radius, bev_type=bev_type, limits=pick_arm.hand_limits)
    p_mid = pbs.clip_hand(0.50 * p_pre + 0.50 * p_closed, pick_arm.hand_limits)

    # Second-hand cylindrical body-wrap poses (use `pre_low` so thumb never sticks up into top-pick hand!)
    b_poses = body_hand_poses(radius, body_arm.hand_limits)
    b_open = b_poses["open"]
    b_pre = b_poses["pre_low"]
    b_mid = b_poses["mid"]
    b_closed = b_poses["closed"]
    b_hold = b_poses["hold"]

    body_rb = next(r for r in robots if hasattr(r, "body_dims"))
    body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    waist_init_meas = np.asarray(body0["waist_joint_state"], dtype=float).copy()
    waist0 = waist_init_meas.copy()
    waist0[0] = 0.0
    lift0 = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1).copy()
    stand_lift_val = float(np.clip(STAND_LIFT + dz_table, 0.015, 0.350))
    lift_hold0 = (
        lift0.copy()
        if has_mobile_stop
        else np.array([float(np.clip(max(float(lift0[0]) + 0.005, stand_lift_val), 0.005, 0.35))], dtype=float)
    )
    waist_grasp = np.array([0.0, wp_grasp_val], dtype=float)
    waist_handover = np.array([0.0, wp_handover_val], dtype=float)
    waist_stand = np.array([0.0, STAND_WAIST_PITCH], dtype=float)
    lift_grasp = np.array([float(np.clip(lf_grasp_val, 0.005, 0.350))], dtype=float)
    lift_handover = np.array([float(np.clip(lf_handover_val, 0.005, 0.415))], dtype=float)
    lift_stand = np.array([float(np.clip(stand_lift_val, 0.005, 0.350))], dtype=float)

    init_q = {a.arm_key: a.q() for a in arms}
    init_h = {pick_arm.grip_key: p_open_flat.copy(), body_arm.grip_key: b_open.copy()}
    arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in arms}
    # Initialize limiter from actual measured frame-0 waist & lift so action[0] never jumps past REAL_LIFT_VMAX!
    limiter = pbs.WholeBodyLimiter(arms, init_q, init_h, waist_init_meas, lift0, arm_limits)
    limiter.dq_loaded = ARM_VMAX_LOADED / pbs.FPS
    limiter.dq_empty = ARM_VMAX_EMPTY / pbs.FPS
    limiter.dh_max = HAND_VMAX / pbs.FPS
    limiter.dw_max = WAIST_SMOOTH_VMAX / pbs.FPS
    limiter.dl_max = LIFT_SMOOTH_VMAX / pbs.FPS
    stabilizer = TorsoStabilizer(env, body_rb, pick_arm.key)
    yaw_damper = ActiveWaistYawDamper()

    cur_waist = waist0.copy()
    cur_lift = lift_hold0.copy()
    is_flanked_table = str(gen.get("table_shape", "rect")).lower() == "circle"
    p_pref_q = overhead_arm_pref_q(pick_out, is_center=is_center_branch)
    b_pref_q = side_arm_pref_q(body_out)
    p_abd_q = flanked_raise_q(pick_out) if is_flanked_table else pick_abduct_q(pick_out)
    p_ret_high_q = flanked_retract_high_q(pick_out) if is_flanked_table else pick_abduct_q(pick_out)
    p_transit_q = flanked_high_transit_q(pick_out) if is_flanked_table else pick_abduct_q(pick_out)
    b_abd_q = flanked_high_transit_q(body_out) if is_flanked_table else pick_abduct_q(body_out)
    p_ready_outer_q = overhead_ready_q(pick_out, is_center=False)
    p_ready_q = overhead_ready_q(pick_out, is_center=is_center_branch)
    b_high_q = body_high_ready_q(body_out)
    b_ready_q = body_ready_q(body_out)
    p_tuck_q = base_tuck_q(pick_out)
    b_tuck_q = base_tuck_q(body_out)
    p_q0 = init_q[pick_arm.arm_key].copy()
    b_q0 = init_q[body_arm.arm_key].copy()

    art_names = list(getattr(pick_arm.key, "body_names", []) or [])
    agv_idx = art_names.index("AGV_link") if "AGV_link" in art_names else None
    env_origin = sd.as_np(env.scene_manager.env_origins[0])

    def read_base_pose() -> tuple[float, float, float]:
        bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
        bp = bst.get("base_pose", [0.0, 0.0, 0.0])
        return float(bp[0]), float(bp[1]), float(bp[2])

    def read_base_velocity() -> tuple[float, float]:
        bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
        bv = bst.get("base_velocity", [0.0, 0.0])
        return float(bv[0]), float(bv[1])

    def read_body_posture() -> tuple[np.ndarray, float]:
        bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
        w = np.asarray(bst.get("waist_joint_state", cur_waist), dtype=float).reshape(2)
        lv = np.asarray(bst.get("lift_joint_state", cur_lift), dtype=float).reshape(-1)
        return w, float(lv[0])

    def read_base_world() -> tuple[np.ndarray, float]:
        bx, by, byaw = read_base_pose()
        if agv_idx is not None:
            agv_pose = sd.as_np(pose_wxyz(pick_arm.key.data.body_link_pose_w[0, agv_idx]))
            agv = agv_pose[:3] - env_origin
            agv_yaw = float(sd.from_wxyz(agv_pose[3:]).as_euler("xyz")[2])
            robot_world_yaw = xas._wrap_angle(agv_yaw - 0.5 * float(np.pi))
            return np.array([float(agv[0]), float(agv[1]), 0.0], dtype=float), robot_world_yaw
        root_y = -0.73 if has_mobile_stop else -0.90
        fallback_yaw = byaw if has_mobile_stop else (station_yaw_rad + byaw)
        return np.array([-by, root_y + bx, 0.0], dtype=float), float(fallback_yaw)

    def drink_pose(label: str = target_label):
        pos, quat = lm.get_instance_pose(0, label=label)
        return sd.as_np(pos), sd.from_wxyz(sd.as_np(quat))

    def desired_waist_for_stabilizer() -> np.ndarray:
        return np.array([0.0, float(limiter.waist[1])], dtype=float)

    def stabilized_error(arm, pos, rot, *, stabilize: bool = True, comp_pitch: bool = False) -> np.ndarray:
        p_ref = np.asarray(pos, dtype=float)
        if stabilize:
            p_ref, _ = stabilizer.compensate_target(
                p_ref, rot, desired_waist_for_stabilizer(), compensate_pitch=comp_pitch
            )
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
        rot_weight=0.44,
    ):
        return damped_ik(
            arm,
            pos,
            rot,
            stabilizer=stabilizer if stabilize else None,
            waist_cmd=desired_waist_for_stabilizer() if stabilize else None,
            gain=gain,
            compensate_pitch=comp_pitch,
            q_pref=q_pref,
            null_gain=null_gain,
            rot_weight=rot_weight,
        )

    step = 0

    def emit(p_q, p_h, b_q, b_h, waist=None, lift=None, p_loaded=True, b_loaded=True, base_vel=(0.0, 0.0)):
        nonlocal step, cur_waist, cur_lift
        if waist is not None:
            cur_waist = np.asarray(waist, dtype=float).copy()
            cur_waist[0] = 0.0
        if lift is not None:
            cur_lift = np.asarray(lift, dtype=float).reshape(1).copy()
        bst_now = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
        wy_meas_now = float(bst_now["waist_joint_state"][0])
        w_cmd = cur_waist.copy()
        w_cmd[0] = yaw_damper.step(wy_meas_now, enabled=True)
        raw = {
            pick_arm.arm_key: p_q,
            pick_arm.grip_key: p_h,
            body_arm.arm_key: b_q,
            body_arm.grip_key: b_h,
            "waist_joint_state": w_cmd.tolist(),
            "lift_joint_state": cur_lift.tolist(),
        }
        bv = [float(base_vel[0]), float(base_vel[1])]
        for out_cmd in limiter.step(raw, loaded={pick_arm.arm_key: p_loaded, body_arm.arm_key: b_loaded}):
            if getattr(body_rb, "mobile", False):
                out_cmd["base_velocity"] = bv
            if step % 30 == 0:
                tp, tr = drink_pose()
                tilt_deg = float(np.degrees(np.arccos(np.clip(tr.as_matrix()[2, 2], -1.0, 1.0))))
                dz = float(tp[2] - pos0[2])
                pf = xas.read_fingertip_forces(env, robots[pick_idx])
                bf = xas.read_fingertip_forces(env, robots[body_idx])
                pf_max = float(np.max(pf)) if pf is not None else 0.0
                bf_max = float(np.max(bf)) if bf is not None else 0.0
                bx_s, by_s, byaw_s = read_base_pose()
                phase = state["phase"] if state is not None else ""
                print(
                    f"[beverage_row] step {step:4d} [{phase:14s}] bev={bev_type:12s} "
                    f"base=({bx_s:+.3f},{by_s:+.3f},{np.degrees(byaw_s):+.1f}d) lift={cur_lift[0]:.3f} "
                    f"wy={np.degrees(wy_meas_now):+.2f}d tgt={tp.round(3)} dz={dz:+.3f}m "
                    f"tilt={tilt_deg:4.1f}d topF={pf_max:4.1f}N bodyF={bf_max:4.1f}N",
                    flush=True,
                )
            step += 1
            yield out_cmd

    grip_pt0 = np.array([float(pos0[0]), float(pos0[1]), grip_z0], dtype=float)
    # Keep hover strictly above the tallest possible neighboring drink (`230 mm` water bottle + ~95 mm hanging claw)
    # across all 6 column-order permutations so center-column can approaches never clip a neighboring bottle cap!
    hover_z0 = max(float(grip_z0 + hover_dz), float(table_z + 0.325))
    hover_pt0 = np.array([float(pos0[0]), float(pos0[1]), hover_z0], dtype=float)
    print(
        f"[beverage_row] mode={expert_mode} strategy={grasp_strategy} bev={bev_type} "
        f"pick={pick_arm.arm_key} body={body_arm.arm_key} pos0={pos0.round(3)} "
        f"grip={grip_pt0.round(3)} hover={hover_pt0.round(3)} body_grip_up={body_grip_up * 1000:.0f}mm",
        flush=True,
    )

    # ── Phase 00: Live closed-loop mobile-base positioning (`base_velocity = [vx, vyaw]`) ──
    # When `fixed_base_align=True` (61D EWAM contract / chair-safe spawned base jitter), skip AGV driving
    # completely so the robot remains at its exact spawned `(base_x_joint, base_y_joint, base_yaw_joint)`.
    mark_stage("base_align", True)
    if getattr(body_rb, "mobile", False) and not fixed_base_align:
        if has_mobile_stop:
            stop_bx, stop_by, stop_byaw = [float(v) for v in mobile_base_cfg["stop_base"]]
            # +85 mm transit lift headroom keeps hanging fingers well clear of high desk edges during oblique approach
            drive_lift_tgt = float(np.clip(max(float(stand_lift_val), float(lift_grasp[0])) + 0.085, 0.015, 0.350))

            class _PickDriveAdapter:
                @property
                def cur_lift(self):
                    return cur_lift

                @property
                def cur_waist(self):
                    return cur_waist

                def read_base_pose(self):
                    return read_base_pose()

                def read_base_velocity(self):
                    return read_base_velocity()

                def read_body_posture(self):
                    return read_body_posture()

                def emit(self, base_vel=(0.0, 0.0), lift=None, waist=None):
                    yield from emit(
                        p_q0,
                        p_open_flat,
                        b_q0,
                        b_open,
                        waist=waist,
                        lift=lift,
                        p_loaded=False,
                        b_loaded=False,
                        base_vel=base_vel,
                    )

            mob_info = yield from xas.drive_session_to_base_pose(
                _PickDriveAdapter(),
                stop_bx,
                stop_by,
                stop_byaw,
                drive_lift=drive_lift_tgt,
                drive_waist=np.array([0.0, 0.0], dtype=float),
                clear_dist_m=0.68,
            )
            waist0 = np.array([0.0, float(cur_waist[1])], dtype=float)
            lift_hold0 = cur_lift.copy()
            if state is not None:
                state["mobile_approach"] = mob_info
        else:
            vx_cmd, vw_cmd = 0.0, 0.0

            def slew_vel(vx_des: float, vw_des: float) -> tuple[float, float]:
                nonlocal vx_cmd, vw_cmd
                vx_cmd += float(np.clip(vx_des - vx_cmd, -0.015, 0.015))
                vw_cmd += float(np.clip(vw_des - vw_cmd, -0.030, 0.030))
                return vx_cmd, vw_cmd

            if is_center and base_align_center_lateral:
                # Tuck arms compactly at hips first (`>= +158 mm` table edge clearance during +54 deg turn)
                n_tuck = 24
                for k in range(n_tuck):
                    u = scurve((k + 1) / n_tuck, ramp=0.25)
                    yield from emit(
                        p_q0 + u * (p_tuck_q - p_q0),
                        p_open_flat,
                        b_q0 + u * (b_tuck_q - b_q0),
                        b_open,
                        p_loaded=False,
                        b_loaded=False,
                    )
                # Sandwiched center column (Pepsi at x=0.00): shift base left (-X -> +base_y) and forward (+base_x),
                # then angle -10 deg right so the right picking arm approaches straight down the empty front corridor!
                tgt_bx, tgt_by, tgt_yaw = 0.068, 0.110, float(np.deg2rad(-10.0))
                theta_go = float(np.arctan2(tgt_by, tgt_bx))  # ~+58 deg

                def emit_tucked(vx: float = 0.0, vw: float = 0.0):
                    svx, svw = slew_vel(vx, vw)
                    yield from emit(
                        p_tuck_q, p_open_flat, b_tuck_q, b_open, p_loaded=False, b_loaded=False, base_vel=(svx, svw)
                    )

                # Substage 00a: turn left smoothly toward waypoint (slew-limited -> zero waist-yaw whip!)
                for _ in range(72):
                    _, _, byaw = read_base_pose()
                    err_y = theta_go - byaw
                    if abs(err_y) < np.deg2rad(5.0):
                        break
                    vw = float(np.clip(2.0 * err_y, -0.42, 0.42))
                    yield from emit_tucked(0.0, vw)
                for _ in range(10):
                    yield from emit_tucked(0.0, 0.0)
                # Substage 00b: roll smoothly forward-left to (tgt_bx, tgt_by)
                for _ in range(75):
                    bx, by, byaw = read_base_pose()
                    dx_rem = tgt_bx - bx
                    dy_rem = tgt_by - by
                    dist = float(np.hypot(dx_rem, dy_rem))
                    if dist < 0.014 or by >= tgt_by - 0.006 or bx >= 0.085:
                        break
                    hdg = float(np.arctan2(dy_rem, dx_rem))
                    vw = float(np.clip(1.4 * (hdg - byaw), -0.35, 0.35))
                    vx = float(np.clip(1.5 * dist, 0.06, 0.20))
                    yield from emit_tucked(vx, vw)
                for _ in range(12):
                    yield from emit_tucked(0.0, 0.0)
                # Substage 00c: turn right smoothly to final heading (-10 deg facing center column dead-on)
                for _ in range(90):
                    _, _, byaw = read_base_pose()
                    err_y = tgt_yaw - byaw
                    if abs(err_y) < np.deg2rad(2.5):
                        break
                    vw = float(np.clip(2.0 * err_y, -0.42, 0.42))
                    yield from emit_tucked(0.0, vw)
                for _ in range(12):
                    yield from emit_tucked(0.0, 0.0)
                # Brake & untuck arms smoothly back to relaxed `p_q0, b_q0`
                for k in range(20):
                    u = scurve((k + 1) / 20, ramp=0.25)
                    yield from emit(
                        p_tuck_q + u * (p_q0 - p_tuck_q),
                        p_open_flat,
                        b_tuck_q + u * (b_q0 - b_tuck_q),
                        b_open,
                        p_loaded=False,
                        b_loaded=False,
                        base_vel=(0.0, 0.0),
                    )
            else:
                # Straight-forward alignment along station centerline (zero chair collision on flanked tables)
                tgt_bx = robot_align_bx
                for _ in range(70):
                    bx, _, byaw = read_base_pose()
                    rem = tgt_bx - bx
                    if rem <= 0.005:
                        break
                    vx = float(np.clip(1.4 * rem, 0.035, 0.14))
                    vw = float(np.clip(-1.5 * byaw, -0.20, 0.20))
                    svx, svw = slew_vel(vx, vw)
                    yield from emit(
                        p_q0, p_open_flat, b_q0, b_open, p_loaded=False, b_loaded=False, base_vel=(svx, svw)
                    )
                # Brake & let real-SysID chassis response settle cleanly to rest
                for _ in range(18):
                    bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
                    bv_meas = bst.get("base_velocity", [0.0, 0.0])
                    svx, svw = slew_vel(0.0, 0.0)
                    yield from emit(
                        p_q0, p_open_flat, b_q0, b_open, p_loaded=False, b_loaded=False, base_vel=(svx, svw)
                    )
                    if max(abs(float(bv_meas[0])), abs(float(bv_meas[1]))) < 0.004 and abs(svx) < 1e-4:
                        break

    base_world_xy, robot_world_yaw = read_base_world()
    r_base_z = Rotation.from_euler("z", robot_world_yaw)
    # Orient body_arm side-grasp & standing hold in robot's live world base frame!
    body_rot, body_reach, body_palm_in = body_side_grasp(
        body_out, radius, inward_yaw_deg=BODY_INWARD_YAW_DEG, base_yaw_rad=robot_world_yaw
    )
    body_rot_stand, _, _ = body_side_grasp(
        body_out, radius, inward_yaw_deg=STAND_BODY_INWARD_YAW_DEG, base_yaw_rad=robot_world_yaw
    )
    body_arm.REACH = body_reach.copy()
    if state is not None:
        bx_f, by_f, byaw_f = read_base_pose()
        state["base_pose_aligned"] = [round(bx_f, 4), round(by_f, 4), round(float(np.degrees(byaw_f)), 2)]
        print(
            f"[beverage_row] base_align done: base=({bx_f:+.3f},{by_f:+.3f},{np.degrees(byaw_f):+.1f}d) "
            f"world_agv=({base_world_xy[0]:+.3f},{base_world_xy[1]:+.3f})",
            flush=True,
        )

    # ── Phase 0: Constant-lift brisk C2 S-curve overhead raise (`body_arm` completely still at `b_q0`!) ──
    mark_stage("pre_shape", True)
    p_tuck_mid = p_open_flat.copy()
    if is_water_bottle:
        p_tuck_mid[13:] = p_pre[13:]  # tuck ring + pinky first
    else:
        p_tuck_mid[17:] = p_pre[17:]  # tuck pinky first before curling ring
    n_abd = max(28, int(np.ceil(float(np.abs(p_abd_q - p_q0).max()) / (0.58 / pbs.FPS) / 0.80)))
    n_tuck_h = min(10, max(4, n_abd // 4))
    p_h_raise = pbs.interp_hand(p_open_flat, p_tuck_mid, n_tuck_h) + pbs.interp_hand(
        p_tuck_mid, p_pre, n_abd - n_tuck_h
    )
    for k in range(n_abd):
        u = scurve((k + 1) / n_abd, ramp=0.20)
        lf = lift_hold0 if is_flanked_table else lift_hold0 + u * (lift_grasp - lift_hold0)
        yield from emit(
            p_q0 + u * (p_abd_q - p_q0),
            p_h_raise[k],
            b_q0,
            b_open,
            waist=waist0,
            lift=lf,
            p_loaded=False,
            b_loaded=False,
        )

    # Brisk C2 S-curve swing high above all 230 mm bottle caps into pronated overhead ready posture
    dq_ready_eff = max(
        float(np.abs(p_ready_outer_q - p_abd_q).max()),
        abs(float(p_ready_outer_q[0] - p_abd_q[0])) + 0.10 * float(np.pi),
    )
    n_ready = max(48, int(np.ceil(dq_ready_eff / (0.58 / pbs.FPS) / 0.80)))
    for k in range(n_ready):
        u = scurve((k + 1) / n_ready, ramp=0.20)
        w = waist0 + u * (waist_grasp - waist0)
        lf = lift_hold0 + u * (lift_grasp - lift_hold0) if is_flanked_table else lift_grasp
        p_q_k = p_abd_q + u * (p_ready_outer_q - p_abd_q)
        p_q_k[0] -= 0.10 * float(np.sin(np.pi * u) ** 2)
        yield from emit(
            p_q_k,
            p_pre,
            b_q0,
            b_open,
            waist=w,
            lift=lf,
            p_loaded=False,
            b_loaded=False,
        )

    if is_center_branch:
        n_ctr = max(18, int(np.ceil(float(np.abs(p_ready_q - p_ready_outer_q).max()) / (0.74 / pbs.FPS) / 0.80)))
        for k in range(n_ctr):
            u = scurve((k + 1) / n_ctr, ramp=0.20)
            p_q_k = p_ready_outer_q + u * (p_ready_q - p_ready_outer_q)
            yield from emit(
                p_q_k,
                p_pre,
                b_q0,
                b_open,
                waist=waist_grasp,
                lift=lift_grasp,
                p_loaded=False,
                b_loaded=False,
            )

    # Smooth C2 S-curve Cartesian glide at high hover strictly above all 15 drinks directly over `(tx, ty)`
    p_hov_start = pick_arm.grasp_point().copy()
    p_hov_rot0 = pick_arm.pose()[1]
    p_hov_slerp = Slerp([0.0, 1.0], Rotation.concatenate([p_hov_rot0, grasp_rot]))
    n_hover = max(18, int(np.ceil(float(np.linalg.norm(hover_pt0 - p_hov_start)) / 0.0078)))
    for k in range(n_hover):
        u = scurve((k + 1) / n_hover, ramp=0.28)
        pt = p_hov_start + u * (hover_pt0 - p_hov_start)
        # Never dip below `hover_pt0[2]` while traversing laterally above neighboring tall bottles
        pt[2] = max(float(pt[2]), float(p_hov_start[2] + min(1.0, 2.2 * u) * max(0.0, hover_pt0[2] - p_hov_start[2])))
        rt = p_hov_slerp(u)
        yield from emit(
            ik_smooth(pick_arm, pt, rt, q_pref=p_pref_q, null_gain=0.05),
            p_pre,
            b_q0,
            b_open,
            waist=waist_grasp,
            lift=lift_grasp,
            p_loaded=False,
            b_loaded=False,
        )

    # Tight XY/Z settle directly above target before beginning narrow-corridor vertical descent!
    hover_trim = np.zeros(3, dtype=float)
    for _ in range(14):
        gp_err = hover_pt0 - pick_arm.grasp_point()
        err_xy = float(np.linalg.norm(gp_err[:2]))
        err_z = abs(float(gp_err[2]))
        rot_err_deg = float(np.degrees(np.linalg.norm((grasp_rot * pick_arm.pose()[1].inv()).as_rotvec())))
        if err_xy < 0.0020 and err_z < 0.0025 and rot_err_deg < 1.5:
            break
        hover_trim = np.clip(hover_trim + 0.28 * stabilized_error(pick_arm, hover_pt0, grasp_rot), -0.025, 0.035)
        yield from emit(
            ik_smooth(pick_arm, hover_pt0 + hover_trim, grasp_rot, q_pref=p_pref_q, null_gain=0.03),
            p_pre,
            b_q0,
            b_open,
            p_loaded=False,
            b_loaded=False,
        )

    # ── Phase 1: Pure vertical descent (`dx=0, dy=0`, CONSTANT `lift_grasp` -> zero lift-vs-IK fight!) ──
    mark_stage("approach", True)
    p_start_desc = pick_arm.grasp_point().copy()
    desc_trim = hover_trim.copy()
    n_desc = 28
    for k in range(n_desc):
        u = scurve((k + 1) / n_desc, ramp=0.22)
        des_pt = np.array(
            [grip_pt0[0], grip_pt0[1], p_start_desc[2] + u * (grip_pt0[2] - p_start_desc[2])],
            dtype=float,
        )
        desc_trim = np.clip(desc_trim + 0.16 * stabilized_error(pick_arm, des_pt, grasp_rot), -0.025, 0.035)
        yield from emit(
            ik_smooth(pick_arm, des_pt + desc_trim, grasp_rot, q_pref=p_pref_q, null_gain=0.02),
            p_pre,
            b_q0,
            b_open,
            waist=waist_grasp,
            lift=lift_grasp,
            p_loaded=True,
            b_loaded=False,
        )
    for _ in range(14):
        gp_err = grip_pt0 - pick_arm.grasp_point()
        if float(np.linalg.norm(gp_err)) < 0.0018:
            break
        desc_trim = np.clip(desc_trim + 0.28 * stabilized_error(pick_arm, grip_pt0, grasp_rot), -0.025, 0.035)
        yield from emit(
            ik_smooth(pick_arm, grip_pt0 + desc_trim, grasp_rot, q_pref=p_pref_q, null_gain=0.01),
            p_pre,
            b_q0,
            b_open,
            p_loaded=True,
            b_loaded=False,
        )

    # ── Phase 2: Symmetric zero-drift radial top clamp (`open -> mid -> closed -> hold`) ──
    mark_stage("grasp", True)
    p_q_grasp = limiter.q[pick_arm.arm_key].copy()
    p_close_seq = (
        pbs.interp_hand(p_pre, p_mid, 11)
        + pbs.interp_hand(p_mid, p_closed, 11)
        + pbs.interp_hand(p_closed, p_hold, 11)
        + [p_hold] * 5
    )
    for ph in p_close_seq:
        yield from emit(p_q_grasp, ph, b_q0, b_open, p_loaded=True, b_loaded=False)

    # ── Phase 3: Pure vertical extraction (`dx=0, dy=0`, single monotonic S-curve `lift_grasp -> lift_handover`) ──
    mark_stage("lift", True)
    p_lift0 = pick_arm.grasp_point().copy()
    r_lift0 = pick_arm.pose()[1]
    top_leveler = ContinuousVesselLeveler(r_lift0, max_trim_deg=8.0, alpha=0.20, leak=0.996)
    lift_trim = desc_trim.copy()
    n_lift = max(40, int(np.ceil(abs(float(lift_handover[0] - lift_grasp[0])) / (0.070 / pbs.FPS) / 0.80)))
    for k in range(n_lift):
        u = scurve((k + 1) / n_lift, ramp=0.20)
        u_w = scurve(min(1.0, (k + 1) / (0.65 * n_lift)), ramp=0.25)
        lf = lift_grasp + u * (lift_handover - lift_grasp)
        w = waist_grasp + u_w * (waist_handover - waist_grasp)
        cur_lift = lf.copy()
        cur_waist = w.copy()
        des_pt = np.array([grip_pt0[0], grip_pt0[1], p_lift0[2] + u * extract_dz], dtype=float)
        _, tr_k = drink_pose()
        r_des = top_leveler.target_rotation(tr_k) if u > 0.12 else r_lift0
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
            p_hold,
            b_q0,
            b_open,
            waist=w,
            lift=lf,
            p_loaded=True,
            b_loaded=False,
        )

    p_extracted = np.array([grip_pt0[0], grip_pt0[1], p_lift0[2] + extract_dz], dtype=float)
    for _ in range(4):
        _, tr_k = drink_pose()
        r_des = top_leveler.target_rotation(tr_k)
        lift_trim = np.clip(lift_trim + 0.18 * stabilized_error(pick_arm, p_extracted, r_des), -0.025, 0.045)
        yield from emit(
            ik_smooth(pick_arm, p_extracted + lift_trim, r_des, comp_pitch=False, rot_weight=0.45),
            p_hold,
            b_q0,
            b_open,
            p_loaded=True,
            b_loaded=False,
        )

    tp_lift, tr_lift = drink_pose()
    dz_lift = float(tp_lift[2] - pos0[2])
    tilt_lift = float(np.degrees(np.arccos(np.clip(tr_lift.as_matrix()[2, 2], -1.0, 1.0))))
    print(f"[beverage_row] post-vertical-lift bev={bev_type} dz={dz_lift:+.3f}m tilt={tilt_lift:.1f}deg", flush=True)
    if dz_lift < 0.12 or tilt_lift > 30.0:
        mark_stage("lift", False, f"dz={dz_lift:.3f},tilt={tilt_lift:.1f}")
        if state is not None:
            state["aborted_reason"] = "lift_failed"
        print("[beverage_row] ABORT: commanded beverage did not extract cleanly", flush=True)
        return

    drop_consec_bad = 0

    def midair_dropped(phase_name: str) -> bool:
        nonlocal drop_consec_bad
        tp_chk, tr_chk = drink_pose()
        dz_chk = float(tp_chk[2] - pos0[2])
        tilt_chk = float(np.degrees(np.arccos(np.clip(tr_chk.as_matrix()[2, 2], -1.0, 1.0))))
        aborted, drop_consec_bad = detect_midair_drop(dz_chk, tilt_chk, drop_consec_bad)
        if aborted:
            reason = f"midair_drop:dz={dz_chk:.3f},tilt={tilt_chk:.1f}"
            mark_stage(phase_name, False, reason)
            if state is not None:
                state["aborted_reason"] = f"midair_drop:{phase_name}"
            print(
                f"[beverage_row] ABORT: mid-air drop in {phase_name} "
                f"(bev={bev_type} dz={dz_chk:+.3f}m tilt={tilt_chk:.1f}deg)",
                flush=True,
            )
        return aborted

    # ── Phase 4: Staggered mid-air chest transfer (Stage 4a carry -> Stage 4b body-arm unfold) ──
    mark_stage("carry_transfer", True)
    p_cur_ext = pick_arm.grasp_point().copy()
    ho_rel_world = r_base_z.apply(np.array([pick_out * HANDOVER_X_OFFSET, ho_fwd, 0.0], dtype=float))
    handover_top_pt = np.array(
        [float(base_world_xy[0] + ho_rel_world[0]), float(base_world_xy[1] + ho_rel_world[1]), float(p_cur_ext[2])],
        dtype=float,
    )
    grasp_rot_ho = r_base_z * grasp_rot_local
    live_top_to_body_z = float(p_cur_ext[2] - (tp_lift[2] + bottom_local + body_grip_up))
    est_body_grip_z = float(handover_top_pt[2] - live_top_to_body_z)
    body_pre_pt = (
        np.array([handover_top_pt[0], handover_top_pt[1], est_body_grip_z], dtype=float)
        - BODY_SLIDE_CLEAR * body_palm_in
    )

    # Stage 4a + Stage 4b-seg0 OVERLAPPED: carry drink smoothly to chest-front handover zone while `body_arm`
    # simultaneously begins side raise `b_q0 -> b_abd_q` (`>= +128 mm` 3D inter-hand & `>= +54 mm` chair clr!).
    n_carry = _carry_steps(p_cur_ext, handover_top_pt, min_steps=26)
    n_b0 = max(24, int(np.ceil(float(np.abs(b_abd_q - b_q0).max()) / (0.58 / pbs.FPS) / 0.80)))
    n_s4a = max(n_carry, n_b0)
    carry_rot_fn = Slerp([0.0, 1.0], Rotation.concatenate([r_lift0, grasp_rot_ho]))
    carry_top_trim = lift_trim.copy()
    carry_lvl_rv = top_leveler.rv_trim.copy()
    max_carry_lvl = float(np.deg2rad(8.0))
    for k in range(n_s4a):
        if midair_dropped("carry_transfer"):
            return
        u_c = scurve(min(1.0, (k + 1) / n_carry), ramp=0.25)
        u_b = scurve(min(1.0, (k + 1) / n_b0), ramp=0.20)
        pp = p_cur_ext + u_c * (handover_top_pt - p_cur_ext)
        pr = carry_rot_fn(u_c)
        _, tr_k = drink_pose()
        rv_e = pbs.level_rotation(tr_k).as_rotvec()
        rv_e[2] = 0.0
        carry_lvl_rv = 0.996 * carry_lvl_rv + 0.18 * rv_e
        if float(np.linalg.norm(carry_lvl_rv)) > max_carry_lvl:
            carry_lvl_rv *= max_carry_lvl / float(np.linalg.norm(carry_lvl_rv))
        r_des = Rotation.from_rotvec(carry_lvl_rv) * pr
        carry_top_trim = np.clip(carry_top_trim + 0.15 * stabilized_error(pick_arm, pp, r_des), -0.025, 0.045)
        b_q_k = b_q0 + u_b * (b_abd_q - b_q0)
        yield from emit(
            ik_smooth(
                pick_arm,
                pp + carry_top_trim,
                r_des,
                q_pref=p_pref_q,
                null_gain=0.02,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            p_hold,
            b_q_k,
            b_open,
            waist=waist_handover,
            lift=lift_handover,
            p_loaded=True,
            b_loaded=False,
        )

    # Stage 4b (remaining): hold drink steady while `body_arm` routes `b_abd_q -> b_high_q -> b_ready_q`
    # (`>= +105 mm` table clearance & `>= +106 mm` clearance above ALL 230 mm water bottles & dense drinks!).
    body_unfold_segs = [
        (b_abd_q, b_high_q, b_open, b_pre, 0.54),
        (b_high_q, b_ready_q, b_pre, b_pre, 0.48),
    ]
    for q_s, q_e, h_s, h_e, vmax_s in body_unfold_segs:
        n_seg = max(16, int(np.ceil(float(np.abs(q_e - q_s).max()) / (vmax_s / pbs.FPS) / 0.80)))
        h_seq = pbs.interp_hand(h_s, h_e, n_seg)
        for k in range(n_seg):
            if midair_dropped("carry_transfer"):
                return
            u = scurve((k + 1) / n_seg, ramp=0.20)
            _, tr_k = drink_pose()
            rv_e = pbs.level_rotation(tr_k).as_rotvec()
            rv_e[2] = 0.0
            carry_lvl_rv = 0.996 * carry_lvl_rv + 0.18 * rv_e
            if float(np.linalg.norm(carry_lvl_rv)) > max_carry_lvl:
                carry_lvl_rv *= max_carry_lvl / float(np.linalg.norm(carry_lvl_rv))
            r_des = Rotation.from_rotvec(carry_lvl_rv) * grasp_rot_ho
            carry_top_trim = np.clip(
                carry_top_trim + 0.16 * stabilized_error(pick_arm, handover_top_pt, r_des), -0.025, 0.045
            )
            b_q_k = q_s + u * (q_e - q_s)
            yield from emit(
                ik_smooth(
                    pick_arm,
                    handover_top_pt + carry_top_trim,
                    r_des,
                    q_pref=p_pref_q,
                    null_gain=0.02,
                    comp_pitch=False,
                    rot_weight=0.45,
                ),
                p_hold,
                b_q_k,
                h_seq[k],
                waist=waist_handover,
                lift=lift_handover,
                p_loaded=True,
                b_loaded=False,
            )

    # Calm 42-step C2 S-curve Cartesian/Slerp glide from `b_ready_q` to wide standoff `(body_pre_pt, body_rot)`
    # (prevents lateral shoulder-yaw impulse spiking torso_Joint yaw above ~1.1-1.2 deg!)
    b_unfold_pt0 = body_arm.grasp_point().copy()
    b_unfold_rot0 = body_arm.pose()[1]
    b_pre_slerp = Slerp([0.0, 1.0], Rotation.concatenate([b_unfold_rot0, body_rot]))
    body_trim = np.zeros(3, dtype=float)
    n_pre_glide = 42
    for k in range(n_pre_glide):
        if midair_dropped("carry_transfer"):
            return
        u = scurve((k + 1) / n_pre_glide, ramp=0.34)
        bp_k = b_unfold_pt0 + u * (body_pre_pt - b_unfold_pt0)
        br_k = b_pre_slerp(u)
        _, tr_k = drink_pose()
        rv_e = pbs.level_rotation(tr_k).as_rotvec()
        rv_e[2] = 0.0
        carry_lvl_rv = 0.996 * carry_lvl_rv + 0.18 * rv_e
        if float(np.linalg.norm(carry_lvl_rv)) > max_carry_lvl:
            carry_lvl_rv *= max_carry_lvl / float(np.linalg.norm(carry_lvl_rv))
        r_des = Rotation.from_rotvec(carry_lvl_rv) * grasp_rot_ho
        carry_top_trim = np.clip(
            carry_top_trim + 0.16 * stabilized_error(pick_arm, handover_top_pt, r_des), -0.025, 0.045
        )
        body_trim = np.clip(body_trim + 0.16 * stabilized_error(body_arm, bp_k, br_k), -0.025, 0.035)
        yield from emit(
            ik_smooth(pick_arm, handover_top_pt + carry_top_trim, r_des, comp_pitch=False, rot_weight=0.45),
            p_hold,
            ik_smooth(
                body_arm,
                bp_k + body_trim,
                br_k,
                q_pref=b_pref_q,
                null_gain=0.03,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            b_pre,
            p_loaded=True,
            b_loaded=False,
        )

    # Settle BOTH arms tightly before body approach!
    for _ in range(12):
        if midair_dropped("carry_transfer"):
            return
        p_err_vec = handover_top_pt - pick_arm.grasp_point()
        b_err_vec = body_pre_pt - body_arm.grasp_point()
        b_rot_err_deg = float(np.degrees(np.linalg.norm((body_rot * body_arm.pose()[1].inv()).as_rotvec())))
        _, tr_k = drink_pose()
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
        r_des = Rotation.from_rotvec(carry_lvl_rv) * grasp_rot_ho
        carry_top_trim = np.clip(
            carry_top_trim + 0.18 * stabilized_error(pick_arm, handover_top_pt, r_des), -0.025, 0.045
        )
        body_trim = np.clip(body_trim + 0.22 * stabilized_error(body_arm, body_pre_pt, body_rot), -0.025, 0.035)
        yield from emit(
            ik_smooth(pick_arm, handover_top_pt + carry_top_trim, r_des, comp_pitch=False, rot_weight=0.45),
            p_hold,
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

    # ── Phase 5: Two-stage calm body approach onto LIVE drink axis + 5-digit cylindrical wrap ──
    # Keep `pick_arm` actively holding & leveling during `body_arm`'s non-contact standoff transit
    # (`b_start -> b_align_pt -> b_near_pt`) so torso pitch/yaw recoil never whips a prematurely frozen top hand,
    # then settle waist/arms briefly at `b_near_pt` and freeze `p_q_hold_top` right before the final 2.2 cm glide.
    mark_stage("body_grasp", True)
    tp_ho, tr_ho = drink_pose()
    local_grip = np.array([0.0, 0.0, bottom_local + body_grip_up], dtype=float)
    live_body_pt = tp_ho + tr_ho.apply(local_grip)

    b_start_pt = body_arm.grasp_point().copy()
    b_start_rot = body_arm.pose()[1]
    b_align_pt = live_body_pt - BODY_SLIDE_CLEAR * body_palm_in
    b_near_pt = live_body_pt - (BODY_APPROACH_NEAR + PALM_APPROACH_RELIEF) * body_palm_in
    b_align_slerp = Slerp([0.0, 1.0], Rotation.concatenate([b_start_rot, body_rot]))

    def active_top_hold_q(lvl_gain: float = 0.18, trim_gain: float = 0.16) -> np.ndarray:
        nonlocal carry_lvl_rv, carry_top_trim
        _, tr_t = drink_pose()
        rv_t = pbs.level_rotation(tr_t).as_rotvec()
        rv_t[2] = 0.0
        carry_lvl_rv = 0.996 * carry_lvl_rv + lvl_gain * rv_t
        if float(np.linalg.norm(carry_lvl_rv)) > max_carry_lvl:
            carry_lvl_rv *= max_carry_lvl / float(np.linalg.norm(carry_lvl_rv))
        r_des_t = Rotation.from_rotvec(carry_lvl_rv) * grasp_rot_ho
        carry_top_trim = np.clip(
            carry_top_trim + trim_gain * stabilized_error(pick_arm, handover_top_pt, r_des_t), -0.025, 0.045
        )
        return ik_smooth(pick_arm, handover_top_pt + carry_top_trim, r_des_t, comp_pitch=False, rot_weight=0.45)

    for k in range(12):
        if midair_dropped("body_grasp"):
            return
        u = scurve((k + 1) / 12, ramp=0.25)
        bp = b_start_pt + u * (b_align_pt - b_start_pt)
        br = b_align_slerp(u)
        body_trim = np.clip(body_trim + 0.16 * stabilized_error(body_arm, bp, br), -0.025, 0.035)
        yield from emit(
            active_top_hold_q(),
            p_hold,
            ik_smooth(body_arm, bp + body_trim, br, q_pref=b_pref_q, null_gain=0.03, comp_pitch=False, rot_weight=0.45),
            b_pre,
            p_loaded=True,
            b_loaded=True,
        )
    for k in range(22):
        if midair_dropped("body_grasp"):
            return
        u = scurve((k + 1) / 22, ramp=0.25)
        bp = b_align_pt + u * (b_near_pt - b_align_pt)
        body_trim = np.clip(body_trim + 0.16 * stabilized_error(body_arm, bp, body_rot), -0.025, 0.035)
        yield from emit(
            active_top_hold_q(),
            p_hold,
            ik_smooth(
                body_arm, bp + body_trim, body_rot, q_pref=b_pref_q, null_gain=0.03, comp_pitch=False, rot_weight=0.45
            ),
            b_pre,
            p_loaded=True,
            b_loaded=True,
        )
    # Brief calm settle at `b_near_pt` until waist yaw and both arms are quiet before freezing top arm!
    for _ in range(8):
        if midair_dropped("body_grasp"):
            return
        p_err_vec = handover_top_pt - pick_arm.grasp_point()
        b_err_vec = b_near_pt - body_arm.grasp_point()
        bst_s = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
        wy_s_deg = abs(float(np.degrees(bst_s["waist_joint_state"][0])))
        _, tr_s = drink_pose()
        t_tilt_s = float(np.degrees(np.arccos(np.clip(tr_s.as_matrix()[2, 2], -1.0, 1.0))))
        if (
            float(np.linalg.norm(p_err_vec)) < 0.003
            and float(np.linalg.norm(b_err_vec)) < 0.003
            and wy_s_deg < 0.25
            and t_tilt_s < 2.5
        ):
            break
        body_trim = np.clip(body_trim + 0.20 * stabilized_error(body_arm, b_near_pt, body_rot), -0.025, 0.035)
        yield from emit(
            active_top_hold_q(lvl_gain=0.20, trim_gain=0.18),
            p_hold,
            ik_smooth(
                body_arm,
                b_near_pt + body_trim,
                body_rot,
                q_pref=b_pref_q,
                null_gain=0.03,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            b_pre,
            p_loaded=True,
            b_loaded=True,
        )

    p_q_hold_top = limiter.q[pick_arm.arm_key].copy()
    # Final ~2.2 cm lateral glide onto exact live drink body axis (`stabilize=False` since drink rides on torso!)
    n_final_glide = 14
    for k in range(n_final_glide):
        if midair_dropped("body_grasp"):
            return
        u = scurve((k + 1) / n_final_glide, ramp=0.25)
        tp_k, tr_k = drink_pose()
        live_k = tp_k + tr_k.apply(local_grip) - PALM_APPROACH_RELIEF * body_palm_in
        des_b = live_k - (1.0 - u) * BODY_APPROACH_NEAR * body_palm_in
        body_trim = np.clip(body_trim + 0.18 * (des_b - body_arm.grasp_point()), -0.025, 0.035)
        yield from emit(
            p_q_hold_top,
            p_hold,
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
    for _ in range(8):
        if midair_dropped("body_grasp"):
            return
        tp_k, tr_k = drink_pose()
        live_k = tp_k + tr_k.apply(local_grip) - PALM_APPROACH_RELIEF * body_palm_in
        b_err_vec = live_k - body_arm.grasp_point()
        b_rot_err_deg = float(np.degrees(np.linalg.norm((body_rot * body_arm.pose()[1].inv()).as_rotvec())))
        if float(np.linalg.norm(b_err_vec)) < 0.0025 and b_rot_err_deg < 1.5:
            break
        body_trim = np.clip(body_trim + 0.24 * b_err_vec, -0.025, 0.035)
        yield from emit(
            p_q_hold_top,
            p_hold,
            ik_smooth(body_arm, live_k + body_trim, body_rot, stabilize=False, comp_pitch=False, rot_weight=0.45),
            b_pre,
            p_loaded=True,
            b_loaded=True,
        )

    b_q_wrap = limiter.q[body_arm.arm_key].copy()
    for _ in range(2):
        if midair_dropped("body_grasp"):
            return
        yield from emit(p_q_hold_top, p_hold, b_q_wrap, b_pre, p_loaded=True, b_loaded=True)

    # Synchronized 5-digit cylindrical power wrap around beverage body
    b_close_seq = (
        pbs.interp_hand(b_pre, b_mid, 13)
        + pbs.interp_hand(b_mid, b_closed, 15)
        + pbs.interp_hand(b_closed, b_hold, 13)
        + [b_hold] * 6
    )
    for bh in b_close_seq:
        if midair_dropped("body_grasp"):
            return
        yield from emit(p_q_hold_top, p_hold, b_q_wrap, bh, p_loaded=True, b_loaded=True)

    # ── Phase 6: Bimanual hold -> bumpless C-shaped top release -> clean retract -> standard standing hold ──
    mark_stage("bimanual_hold", True)
    for _ in range(11):
        if midair_dropped("bimanual_hold"):
            return
        yield from emit(p_q_hold_top, p_hold, b_q_wrap, b_hold, p_loaded=True, b_loaded=True)

    mark_stage("top_release", True)
    b_anchor = body_arm.grasp_point().copy()
    b_load_ff = np.array([0.0, 0.0, 0.0056], dtype=float)
    body_leveler = ContinuousVesselLeveler(body_rot, max_trim_deg=14.0, alpha=0.26, leak=0.996)
    b_hold_trim = body_trim.copy()
    p_rel_start_pt = pick_arm.grasp_point().copy()
    p_rel_start_rot = pick_arm.pose()[1]
    p_rel_trim = carry_top_trim.copy()
    p_rel_seq = (
        pbs.interp_hand(p_hold, p_closed, 10)
        + pbs.interp_hand(p_closed, p_pre, 12)
        + pbs.interp_hand(p_pre, p_release, 6)
        + [p_release] * 3
    )
    n_rel_total = len(p_rel_seq)
    w_take = 0.0
    for k, ph in enumerate(p_rel_seq):
        if midair_dropped("top_release"):
            return
        tf_now = xas.read_fingertip_forces(env, robots[pick_idx])
        tf_max = float(np.max(tf_now)) if tf_now is not None else 0.0
        u_step = float(np.clip((k + 1) / 6.0, 0.0, 1.0))
        u_force = float(np.clip(1.0 - tf_max / 13.0, 0.0, 1.0))
        w_take = max(w_take, max(u_step, u_force))
        if w_take <= 0.01:
            b_q_cmd = b_q_wrap
        else:
            _, tr_k = drink_pose()
            body_leveler.alpha = 0.22 + 0.14 * w_take
            b_target_k = b_anchor + w_take * b_load_ff
            b_rot_k = body_leveler.target_rotation(tr_k)
            b_hold_trim = np.clip(
                b_hold_trim + (0.18 + 0.06 * w_take) * stabilized_error(body_arm, b_target_k, b_rot_k),
                -0.025,
                0.045,
            )
            b_q_ik = ik_smooth(body_arm, b_target_k + b_hold_trim, b_rot_k, comp_pitch=False, rot_weight=0.45)
            b_q_cmd = (1.0 - w_take) * b_q_wrap + w_take * b_q_ik

        # Immediate smooth upward peel (+Z up to +34 mm from k=0!) so uncurling top fingertips NEVER dip toward body!
        u_peel = scurve((k + 1) / max(n_rel_total, 1), ramp=0.20)
        p_peel_pt = p_rel_start_pt + np.array([0.0, 0.0, 0.034 * u_peel], dtype=float)
        p_rel_trim = np.clip(p_rel_trim + 0.16 * stabilized_error(pick_arm, p_peel_pt, p_rel_start_rot), -0.025, 0.045)
        p_q_cmd = ik_smooth(
            pick_arm, p_peel_pt + p_rel_trim, p_rel_start_rot, q_pref=p_pref_q, null_gain=0.02, comp_pitch=False
        )
        yield from emit(p_q_cmd, ph, b_q_cmd, b_hold, p_loaded=False, b_loaded=True)

    # Stage 6b: Lift released top hand STRAIGHT VERTICALLY UP (+90 mm pure +Z!) first, then clear laterally!
    b_anchor_held = b_anchor + b_load_ff
    body_leveler.alpha = 0.28
    p_rel0 = pick_arm.grasp_point().copy()
    p_up_clear = p_rel0 + np.array([0.0, 0.0, 0.090], dtype=float)
    p_side_clear = p_up_clear + r_base_z.apply(np.array([pick_out * 0.070, -0.020, 0.0], dtype=float))
    p_clear_slerp = Slerp([0.0, 1.0], Rotation.concatenate([pick_arm.pose()[1], grasp_rot_ho]))
    n_up_clear = 14
    for k in range(n_up_clear):
        if midair_dropped("top_release"):
            return
        u = scurve((k + 1) / n_up_clear, ramp=0.25)
        pp = p_rel0 + u * (p_up_clear - p_rel0)
        pr = p_clear_slerp(u)
        _, tr_k = drink_pose()
        b_rot_k = body_leveler.target_rotation(tr_k)
        b_hold_trim = np.clip(b_hold_trim + 0.18 * stabilized_error(body_arm, b_anchor_held, b_rot_k), -0.025, 0.045)
        yield from emit(
            ik_smooth(pick_arm, pp, pr, q_pref=p_pref_q, null_gain=0.03, comp_pitch=False, rot_weight=0.42),
            p_release,
            ik_smooth(body_arm, b_anchor_held + b_hold_trim, b_rot_k, comp_pitch=False, rot_weight=0.45),
            b_hold,
            p_loaded=False,
            b_loaded=True,
        )
    n_side_clear = 11
    for k in range(n_side_clear):
        if midair_dropped("top_release"):
            return
        u = scurve((k + 1) / n_side_clear, ramp=0.25)
        pp = p_up_clear + u * (p_side_clear - p_up_clear)
        _, tr_k = drink_pose()
        b_rot_k = body_leveler.target_rotation(tr_k)
        b_hold_trim = np.clip(b_hold_trim + 0.18 * stabilized_error(body_arm, b_anchor_held, b_rot_k), -0.025, 0.045)
        yield from emit(
            ik_smooth(pick_arm, pp, grasp_rot_ho, q_pref=p_pref_q, null_gain=0.03, comp_pitch=False, rot_weight=0.42),
            p_release,
            ik_smooth(body_arm, b_anchor_held + b_hold_trim, b_rot_k, comp_pitch=False, rot_weight=0.45),
            b_hold,
            p_loaded=False,
            b_loaded=True,
        )

    # Fold released top arm cleanly high & laterally to `p_transit_q` (`p_transit_q -> p_q0` overlaps Stage 6c
    # `stand_hold` with >= +300 mm 3D inter-hand & >= +45 mm chair clearance!)
    p_q_after_clear = limiter.q[pick_arm.arm_key].copy()
    fold_segs = (
        [
            (p_q_after_clear, p_ret_high_q, p_release, p_open_flat, 0.52),
            (p_ret_high_q, p_transit_q, p_open_flat, p_open_flat, 0.52),
        ]
        if is_flanked_table
        else [
            (p_q_after_clear, p_transit_q, p_release, p_open_flat, 0.48),
        ]
    )
    for q_s, q_e, h_s, h_e, vmax_f in fold_segs:
        n_f = max(18, int(np.ceil(float(np.abs(q_e - q_s).max()) / (vmax_f / pbs.FPS) / 0.80)))
        h_seq = pbs.interp_hand(h_s, h_e, n_f)
        for k in range(n_f):
            if midair_dropped("top_release"):
                return
            u = scurve((k + 1) / n_f, ramp=0.20)
            _, tr_k = drink_pose()
            b_rot_k = body_leveler.target_rotation(tr_k)
            b_hold_trim = np.clip(
                b_hold_trim + 0.18 * stabilized_error(body_arm, b_anchor_held, b_rot_k), -0.025, 0.045
            )
            yield from emit(
                q_s + u * (q_e - q_s),
                h_seq[k],
                ik_smooth(body_arm, b_anchor_held + b_hold_trim, b_rot_k, comp_pitch=False, rot_weight=0.45),
                b_hold,
                p_loaded=False,
                b_loaded=True,
            )

    # ── Stage 6c (`stand_hold`): Transition cleanly to exact standard standing posture while parking `pick_arm` ──
    mark_stage("stand_hold", True)
    stand_hold_x = FLANKED_STAND_HOLD_X if is_flanked_table else STAND_HOLD_X
    stand_hold_lift = FLANKED_STAND_HOLD_LIFT if is_flanked_table else STAND_HOLD_LIFT
    st_rel = r_base_z.apply(np.array([body_out * stand_hold_x, STAND_HOLD_FWD, 0.0], dtype=float))
    b_stand_pt = np.array(
        [
            float(base_world_xy[0] + st_rel[0]),
            float(base_world_xy[1] + st_rel[1]),
            float(table_z + stand_hold_lift + body_grip_up),
        ],
        dtype=float,
    )
    b_stand_start = body_arm.grasp_point().copy()
    stand_rot_slerp = Slerp([0.0, 1.0], Rotation.concatenate([body_rot, body_rot_stand]))
    n_stand = max(42, int(np.ceil(abs(float(lift_stand[0] - lift_handover[0])) / (0.070 / pbs.FPS) / (0.75 * 0.80))))
    n_park = max(24, int(np.ceil(float(np.abs(p_q0 - p_transit_q).max()) / (0.56 / pbs.FPS) / 0.80)))
    n_s6c = max(n_stand, n_park)
    for k in range(n_s6c):
        if midair_dropped("stand_hold"):
            return
        u_p = scurve(min(1.0, (k + 1) / n_park), ramp=0.20)
        p_q_k = p_transit_q + u_p * (p_q0 - p_transit_q)
        frac_b = min(1.0, (k + 1) / n_stand)
        u = scurve(frac_b, ramp=0.20)
        # Slide laterally clear of the 230 mm water-bottle column first (`u_xy` leads), then lower Z (`u_z` lags)!
        u_xy = scurve(min(1.0, frac_b / 0.68), ramp=0.20)
        u_z = scurve(max(0.0, (frac_b - 0.25) / 0.75), ramp=0.20)
        lf = lift_handover + u_z * (lift_stand - lift_handover)
        w = waist_handover + u * (waist_stand - waist_handover)
        cur_lift = lf.copy()
        cur_waist = w.copy()
        bp = np.array(
            [
                b_stand_start[0] + u_xy * (b_stand_pt[0] - b_stand_start[0]),
                b_stand_start[1] + u_xy * (b_stand_pt[1] - b_stand_start[1]),
                b_stand_start[2] + u_z * (b_stand_pt[2] - b_stand_start[2]),
            ],
            dtype=float,
        )
        body_leveler.hand_rot_ref = stand_rot_slerp(u)
        _, tr_k = drink_pose()
        b_rot_k = body_leveler.target_rotation(tr_k)
        b_hold_trim = np.clip(0.94 * b_hold_trim + 0.12 * stabilized_error(body_arm, bp, b_rot_k), -0.020, 0.030)
        yield from emit(
            p_q_k,
            p_open_flat,
            ik_smooth(
                body_arm,
                bp + b_hold_trim,
                b_rot_k,
                q_pref=horizontal_forearm_pref_q(body_out),
                null_gain=0.05,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            b_hold,
            waist=w,
            lift=lf,
            p_loaded=False,
            b_loaded=True,
        )

    # Rock-steady 50-step (+15 tail = 65 flat frames >= 15 settle + 35 slip window + 15 HOLD) standing hold
    body_leveler.hand_rot_ref = body_rot_stand
    for _ in range(50):
        if midair_dropped("stand_hold"):
            return
        _, tr_k = drink_pose()
        b_rot_k = body_leveler.target_rotation(tr_k)
        b_hold_trim = np.clip(
            0.94 * b_hold_trim + 0.12 * stabilized_error(body_arm, b_stand_pt, b_rot_k), -0.020, 0.030
        )
        yield from emit(
            p_q0,
            p_open_flat,
            ik_smooth(
                body_arm,
                b_stand_pt + b_hold_trim,
                b_rot_k,
                q_pref=horizontal_forearm_pref_q(body_out),
                null_gain=0.05,
                comp_pitch=False,
                rot_weight=0.45,
            ),
            b_hold,
            waist=waist_stand,
            lift=lift_stand,
            p_loaded=False,
            b_loaded=True,
        )

    mark_stage("done", True)
