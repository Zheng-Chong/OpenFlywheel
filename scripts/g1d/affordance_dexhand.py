"""Online Sharpa Wave dexterous-hand affordance planner & dual-mode pick execution.

Consumes Stage 1+2 `affordance.json["grasps"]["sharpa_wave"]` sidecars (canonical
`left_hand_flange`, `scale_ref = 1.0`) and provides:

  1. Pure-CPU `DexHandAffordancePlanner` (NumPy/SciPy only, zero Isaac dependency):
     - Z-axis rotational symmetry expansion (`continuous` / `discrete` around `axis_xy`)
     - Deterministic left -> right hand mirroring via `mirror_grasp_left_to_right` (< 1 mm FK error)
     - DR scale adaptation of grasp/wrist pose, width bounds, and 22-DoF closure targets
     - Semantic `part_tag` filtering (`part_tags`, `exclude_tags`, `prefer_tags`) & `grasp_types`
     - Tabletop clearance & distractor obstacle collision filtering (hand + approach corridor)
     - Optional whole-body `(lift, waist_pitch, arm_q7)` coordinated IK callback
  2. Dual-mode online execution (`pick_anything_sharpa_affordance_actions`) using
     `env_cfg/g1d_office_sharpa_wave.yml`:
     - `tripod_pinch`: virtual pinch-center bridge (`PinchBridgeSpec`)
     - `power_cylindrical` / `power_spherical` / `handle_hook`: staged 22-DoF closure
       (`open -> preshape -> slide_in -> thumb_first -> finger_wrap -> column_lift`)
     - Automatic fallback to `x_anything_sharpa` heuristic when no affordance applies
     - Per-episode logging of `grasp_type`, `grasp_source`, `grasp_id`, `hand_side`, and
       failure attribution.

`scripts/g1d/scripted_demo.py` and all existing 16-DoF Dex1-1 experts remain untouched.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.objects import affordance_dexhand as dex_aff

SHARPA_GRIPPER_KEY = "sharpa_wave"
SHARPA_DOF = dex_aff.SHARPA_DOF
MCP_AA_INDICES = dex_aff.MCP_AA_INDICES
MCP_AA_SAFE_LIMIT = dex_aff.MCP_AA_SAFE_LIMIT

# Valid scaled width bounds per grasp_type (m)
GRASP_TYPE_WIDTH_BOUNDS: dict[str, tuple[float, float]] = {
    "power_cylindrical": (0.040, 0.120),
    "power_spherical": (0.040, 0.110),
    "tripod_pinch": (0.006, 0.075),
    "handle_hook": (0.010, 0.050),
}

# Whole-body reference parameters (matching cup_grasp_demo.py & pour_beans_sharpa.py)
LIFT_TABLE_REF = 0.75  # m desk height corresponding to lift = 0.0 m
WAIST_PITCH_POWER = 0.25  # rad forward waist pitch for low/side power grasps
WAIST_PITCH_PINCH = 0.23  # rad forward waist pitch so low 2-4 cm desk items stay in reach
WAIST_PITCH_LIFT = 0.16  # rad upright target pitch during lift
LIFT_COLUMN_RAISE = 0.13  # m vertical lift-column raise for power_* / handle_hook
PINCH_ARM_LIFT = 0.14  # m vertical lift target for tripod_pinch
WAIST_YAW_START_X = 0.18  # m lateral threshold for gentle waist yaw toward target
WAIST_YAW_GAIN = 0.40  # rad/m
WAIST_YAW_MAX = 0.20  # rad
WAIST_LIMITS = np.array([[-2.65, 2.65], [-0.04, 1.00]], dtype=np.float64)
LIFT_LIMITS = np.array([[0.002, 0.418]], dtype=np.float64)

# Execution mode routing
PINCH_BRIDGE_TYPES = frozenset({"tripod_pinch"})
POWER_STAGED_TYPES = frozenset({"power_cylindrical", "power_spherical", "handle_hook"})

# IK filter callback: (wrist_pos_w, wrist_rot_w, grasp_type, width_m) -> (ok, penalty)
DexIKFilterFn = Callable[[np.ndarray, Rotation, str, float], tuple[bool, float]]


@dataclass(frozen=True)
class PlannedDexGrasp:
    """A single world-frame Sharpa Wave grasp candidate emitted by DexHandAffordancePlanner."""

    grasp_id: str
    hand_side: str  # "left" | "right"
    ee_frame: str  # "left_hand_flange" | "right_hand_flange"
    grasp_type: str  # power_cylindrical | power_spherical | tripod_pinch | handle_hook
    position: np.ndarray  # (3,) world grasp center
    rotation: Rotation  # world semantic frame [approach, closing, thumb]
    wrist_position: np.ndarray  # (3,) world {side}_hand_flange position
    wrist_rotation: Rotation  # world {side}_hand_flange rotation
    approach_dir: np.ndarray  # (3,) unit vector in world
    closing_axis: np.ndarray  # (3,) unit vector in world
    thumb_dir: np.ndarray  # (3,) unit vector in world
    width: float  # DR-scaled grasp width (m)
    preshape_qpos: np.ndarray  # (22,) rad, DR-adapted & contract-clipped
    target_qpos: np.ndarray  # (22,) rad, DR-adapted & contract-clipped
    thumb_first_joints: int
    thumb_lead_ratio: float
    part_tag: str
    score: float
    base_score: float
    verified: bool
    source: str  # "affordance_verified" | "affordance_geom"
    execution_mode: str  # "pinch_bridge" | "dex22_staged"
    name: str


@dataclass(frozen=True)
class PinchBridgeSpec:
    """Virtual parallel-gripper abstraction for `tripod_pinch` (mirrors PinchArm in block_pattern_demo.py)."""

    side: str
    pinch_center_hand: np.ndarray  # (3,) pinch center in {side}_hand_flange frame
    open_qpos: np.ndarray  # (22,)
    preshape_qpos: np.ndarray  # (22,)
    target_qpos: np.ndarray  # (22,)

    def openness_to_qpos(self, openness: float) -> np.ndarray:
        """Map scalar openness in [0 (closed/target), 1 (preshape/open)] to 22-DoF joint targets."""
        a = float(np.clip(openness, 0.0, 1.0))
        return (1.0 - a) * self.target_qpos + a * self.preshape_qpos


@dataclass(frozen=True)
class WholeBodyPosture:
    """Coordinated (waist [yaw, pitch], lift [m]) posture for grasping and lifting."""

    waist_grasp: np.ndarray  # (2,) [yaw, pitch] rad
    lift_grasp: np.ndarray  # (1,) m
    waist_lift: np.ndarray  # (2,) [yaw, pitch] rad
    lift_up: np.ndarray  # (1,) m
    use_column_lift: bool


def from_wxyz(quat_wxyz: Sequence[float]) -> Rotation:
    """Convert [w, x, y, z] quaternion to scipy Rotation."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def load_affordance(source: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load an affordance dictionary from a dict or JSON file path."""
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def _normalize_scale(scale: float | Sequence[float], scale_ref: float) -> np.ndarray:
    arr = np.asarray(scale, dtype=np.float64)
    if arr.ndim == 0:
        vec = np.full(3, float(arr), dtype=np.float64)
    else:
        vec = arr.reshape(3).astype(np.float64)
    if np.any(vec <= 0.0):
        raise ValueError(f"Scale must be positive, got {scale!r}")
    return vec / max(float(scale_ref), 1e-9)


def _symmetry_angles(symmetry: dict[str, Any] | None, continuous_samples: int) -> list[float]:
    if not symmetry:
        return [0.0]
    mode = symmetry.get("z_axis", "none")
    if mode == "continuous":
        n = max(1, int(continuous_samples))
        return [2.0 * math.pi * k / n for k in range(n)]
    if mode == "discrete":
        fold = max(1, int(symmetry.get("fold", 1)))
        return [2.0 * math.pi * k / fold for k in range(fold)]
    return [0.0]


def adapt_qpos_for_scale(
    preshape_qpos: np.ndarray | Sequence[float],
    target_qpos: np.ndarray | Sequence[float],
    width_raw: float,
    width_scaled: float,
    *,
    side: str = "left",
    kin: dex_aff.SharpaWaveKinematics | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Adapt 22-DoF `(preshape_qpos, target_qpos)` for DR object scaling within contract limits.

    When `width_scaled > width_raw` (larger object), relaxes closure slightly toward `preshape_qpos`.
    When `width_scaled < width_raw` (smaller object), tightens closure moderately past `target_qpos`.
    Always clips both vectors to `model_contract.json` joint limits and `|MCP_AA| <= 0.04 rad`.
    """
    kin = kin or dex_aff.get_sharpa_kinematics()
    q_pre = np.asarray(preshape_qpos, dtype=np.float64).reshape(SHARPA_DOF).copy()
    q_tgt = np.asarray(target_qpos, dtype=np.float64).reshape(SHARPA_DOF).copy()

    ratio = float(width_scaled) / max(float(width_raw), 1e-6)
    if abs(ratio - 1.0) > 1e-4:
        if ratio > 1.0:
            # Larger object: reduce closure depth monotonically toward preshape and gently widen preshape
            # along -(q_tgt - q_pre) so DR-upscaled objects still clear the open hand during descent.
            alpha = float(np.clip(1.0 - 0.55 * (ratio - 1.0), 0.55, 1.0))
            beta = float(np.clip(0.35 * (ratio - 1.0), 0.0, 0.22))
            q_delta = q_tgt - q_pre
            q_tgt = q_pre + alpha * q_delta
            q_pre = q_pre - beta * q_delta
        else:
            # Smaller object: gently tighten closure
            alpha = float(np.clip(1.0 + 0.45 * (1.0 - ratio), 1.0, 1.25))
            q_tgt = q_pre + alpha * (q_tgt - q_pre)

    return (
        kin.clip_qpos(q_pre, side=side, enforce_mcp_aa=True),
        kin.clip_qpos(q_tgt, side=side, enforce_mcp_aa=True),
    )


def _tighten_power_qpos(
    q_pre: np.ndarray,
    q_cur: np.ndarray,
    q_tgt: np.ndarray,
    step_frac: float,
    side: str,
    kin: dex_aff.SharpaWaveKinematics,
) -> np.ndarray:
    """Tighten a 22-DoF power/hook grasp strictly along each joint's true closing direction `q_tgt - q_pre`.

    Respects that `power_cylindrical` and `handle_hook` close thumb joints `idx 2` and `idx 4` negatively
    (pulling the thumb radially inward onto the object rather than pushing it outward).
    """
    delta = np.asarray(q_tgt, dtype=np.float64) - np.asarray(q_pre, dtype=np.float64)
    q_next = np.asarray(q_cur, dtype=np.float64).copy()
    q_next += float(step_frac) * delta
    return kin.clip_qpos(q_next, side=side, enforce_mcp_aa=True)


def scale_dex_grasp_local(
    grasp: Mapping[str, Any],
    scale_vec: np.ndarray,
    *,
    sym_theta: float = 0.0,
    sym_axis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Apply symmetry rotation (unscaled frame) then DR scaling to a local Sharpa Wave grasp.

    Returns `(pos_sc, rot_sem_sc, wrist_pos_sc, wrist_rot_sc, width_sc)` in object local frame,
    preserving rigid hand dimensions while adjusting palm standoff by `0.5 * (width_sc - width_raw)`
    for power/hook grasps and preserving exact pinch-center offset for `tripod_pinch`.
    """
    p_loc = np.asarray(grasp["position"], dtype=np.float64).reshape(3)
    r_sem_loc = from_wxyz(grasp["quaternion_wxyz"]).as_matrix()
    p_w_loc = np.asarray(grasp["wrist_position"], dtype=np.float64).reshape(3)
    r_w_loc = from_wxyz(grasp["wrist_quaternion_wxyz"]).as_matrix()
    w_raw = float(grasp["width"])
    gtype = str(grasp.get("grasp_type", ""))

    # 1. Optional symmetry rotation in unscaled local frame about sym_axis
    if abs(sym_theta) > 1e-9:
        axis_pt = np.zeros(3, dtype=np.float64) if sym_axis is None else np.asarray(sym_axis, dtype=np.float64)
        c, s = math.cos(sym_theta), math.sin(sym_theta)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p_loc = axis_pt + rz @ (p_loc - axis_pt)
        r_sem_loc = rz @ r_sem_loc
        p_w_loc = axis_pt + rz @ (p_w_loc - axis_pt)
        r_w_loc = rz @ r_w_loc

    # Fixed local relationship between semantic frame and wrist frame (rigid hand property)
    r_sem_to_wrist = r_sem_loc.T @ r_w_loc
    wrist_offset_in_wrist = r_w_loc.T @ (p_w_loc - p_loc)

    # 2. Scale anchor position and semantic frame axes
    p_sc = p_loc * scale_vec
    app_raw = r_sem_loc[:, 0] * scale_vec
    cls_raw = r_sem_loc[:, 1] * scale_vec

    # Width scaling: along closing_axis for pinch/hook; mean cross-sectional scale for power_*
    if gtype in ("power_cylindrical", "power_spherical"):
        # Cross-section perpendicular to thumb_dir (or approach & closing axes)
        a_scale = float(np.linalg.norm(app_raw))
        c_scale = float(np.linalg.norm(cls_raw))
        width_sc = w_raw * 0.5 * (a_scale + c_scale)
    else:
        width_sc = w_raw * float(np.linalg.norm(cls_raw))

    if width_sc < 1e-6:
        return None

    c_norm = float(np.linalg.norm(cls_raw))
    if c_norm < 1e-6:
        return None
    cls_u = cls_raw / c_norm

    app_orth = app_raw - float(np.dot(app_raw, cls_u)) * cls_u
    a_norm = float(np.linalg.norm(app_orth))
    if a_norm < 1e-6:
        return None
    app_u = app_orth / a_norm

    thm_u = np.cross(app_u, cls_u)
    t_norm = float(np.linalg.norm(thm_u))
    if t_norm < 1e-6:
        return None
    thm_u /= t_norm

    r_sem_sc = np.column_stack([app_u, cls_u, thm_u])
    r_w_sc = r_sem_sc @ r_sem_to_wrist

    # 3. Reconstruct rigid-hand wrist position on the scaled object
    p_w_sc = p_sc + r_w_sc @ wrist_offset_in_wrist
    if gtype in POWER_STAGED_TYPES:
        # Palm sits at surface distance 0.5 * width from anchor along -approach_dir
        p_w_sc = p_w_sc - 0.5 * (width_sc - w_raw) * app_u

    return p_sc, r_sem_sc, p_w_sc, r_w_sc, float(width_sc)


def build_pinch_bridge_spec(
    grasp: PlannedDexGrasp,
    *,
    kin: dex_aff.SharpaWaveKinematics | None = None,
) -> PinchBridgeSpec:
    """Create a `PinchBridgeSpec` mapping `tripod_pinch` to a virtual gripper frame."""
    kin = kin or dex_aff.get_sharpa_kinematics()
    geom = kin.tripod_pinch_geometry()
    center = geom.pinch_center.copy()
    if grasp.hand_side == "right":
        center = dex_aff.HAND_MIRROR_Y @ center
    open_q = kin.clip_qpos(np.zeros(SHARPA_DOF, dtype=np.float64), side=grasp.hand_side, enforce_mcp_aa=True)
    return PinchBridgeSpec(
        side=grasp.hand_side,
        pinch_center_hand=center,
        open_qpos=open_q,
        preshape_qpos=grasp.preshape_qpos.copy(),
        target_qpos=grasp.target_qpos.copy(),
    )


def compute_wholebody_posture(
    grasp_type: str,
    target_xy: Sequence[float],
    table_z: float,
    waist0: Sequence[float],
    lift0: float = 0.0,
    *,
    wrist_z: float | None = None,
) -> WholeBodyPosture:
    """Compute coordinated `(waist_grasp, lift_grasp, waist_lift, lift_up, use_column_lift)`.

    - `power_cylindrical` / `power_spherical` / `handle_hook`: lowers lift column to
      `clip(table_z - 0.75, 0.0, 0.25)` and pitches waist forward (`~0.25 rad` + reach adjustment)
      so low/side grasps stay well inside arm workspace; sets `use_column_lift=True` so lifting
      raises the lift column while holding arm joints steady (preventing wrist-singularity slip).
    - `tripod_pinch`: adapts `lift_grasp` from `wrist_z` (when provided) so top-down pinches on
      tall bottles/tumblers raise the torso cleanly while short desk items stay low.
    """
    tx, ty = float(target_xy[0]), float(target_xy[1])
    w0 = np.asarray(waist0, dtype=np.float64).reshape(2)
    t_z = float(table_z)

    is_power = grasp_type in POWER_STAGED_TYPES
    if is_power or wrist_z is None:
        lift_grasp_val = float(np.clip(t_z - LIFT_TABLE_REF, LIFT_LIMITS[0, 0], 0.25))
    else:
        # Top-down tripod_pinch: keep lift low for short desk items, cap at 0.28 m so >= 0.138 m column stroke
        # remains below real 0.42 m upper limit for a full vertical lift.
        lift_grasp_val = float(np.clip(float(wrist_z) - 0.94, LIFT_LIMITS[0, 0], 0.28))

    far_y = max(0.0, ty + 0.40)
    low_dz = max(0.0, LIFT_TABLE_REF - t_z)
    high_dz = max(0.0, t_z - LIFT_TABLE_REF)
    pitch_extra = float(np.clip(2.4 * low_dz - 1.0 * high_dz + 1.2 * far_y, -0.10, 0.38))

    base_pitch = WAIST_PITCH_POWER if is_power else WAIST_PITCH_PINCH
    pitch = float(np.clip(base_pitch + pitch_extra, WAIST_LIMITS[1, 0], WAIST_LIMITS[1, 1]))

    excess_x = max(0.0, abs(tx) - WAIST_YAW_START_X)
    yaw_delta = float(np.clip(-np.sign(tx) * WAIST_YAW_GAIN * excess_x, -WAIST_YAW_MAX, WAIST_YAW_MAX))
    yaw = float(np.clip(float(w0[0]) + yaw_delta, WAIST_LIMITS[0, 0], WAIST_LIMITS[0, 1]))

    waist_grasp = np.array([yaw, pitch], dtype=np.float64)
    lift_grasp = np.array([lift_grasp_val], dtype=np.float64)

    lift_raise = LIFT_COLUMN_RAISE if is_power else 0.13
    lift_up = np.array([float(np.clip(lift_grasp_val + lift_raise, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))])
    # Hold torso pitch constant during lift so lift_joint_state translates the hand purely vertically
    # (un-pitching the waist while holding arm joints fixed tilts the wrist ~10 deg and pries objects loose).
    waist_lift = waist_grasp.copy()

    return WholeBodyPosture(
        waist_grasp=waist_grasp,
        lift_grasp=lift_grasp,
        waist_lift=waist_lift,
        lift_up=lift_up,
        use_column_lift=is_power,
    )


def predict_shoulder_base_transform(
    base_now: np.ndarray,
    lift_now: float,
    waist_now: Sequence[float],
    lift_target: float,
    waist_target: Sequence[float],
    *,
    waist_pivot_z_offset: float = 0.28,
) -> np.ndarray:
    """Predict 4x4 world shoulder base transform after moving `(lift_now, waist_now) -> (lift_target, waist_target)`.

    Used by whole-body coordinated IK filtering so arm reachability is evaluated at the planned
    grasp torso posture before moving the robot.
    """
    base = np.asarray(base_now, dtype=np.float64).copy()
    w0 = np.asarray(waist_now, dtype=np.float64).reshape(2)
    w1 = np.asarray(waist_target, dtype=np.float64).reshape(2)

    dz_lift = float(lift_target) - float(lift_now)
    dyaw = float(w1[0] - w0[0])
    dpitch = float(w1[1] - w0[1])

    # Approximate waist pivot directly below shoulder centreline
    pivot = base[:3, 3].copy()
    pivot[0] = 0.0
    pivot[2] = float(base[2, 3]) - float(waist_pivot_z_offset)

    # Robot faces +Y: +yaw rotates about +Z, +pitch leans torso forward toward +Y (rotation about -X)
    r_delta = Rotation.from_euler("z", dyaw).as_matrix() @ Rotation.from_euler("x", -dpitch).as_matrix()
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_delta @ base[:3, :3]
    out[:3, 3] = pivot + r_delta @ (base[:3, 3] - pivot) + np.array([0.0, 0.0, dz_lift], dtype=np.float64)
    return out


def compute_dex_pre_grasp_waypoints(
    grasp: PlannedDexGrasp,
    *,
    table_z: float | None = None,
    slide_dist: float = 0.060,
    hover_dist: float = 0.120,
    lift_dist: float = 0.140,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(hover_wrist, pre_grasp_wrist, grip_wrist, lift_wrist)` in world coordinates."""
    grip_w = grasp.wrist_position.copy()
    app = grasp.approach_dir / max(float(np.linalg.norm(grasp.approach_dir)), 1e-12)
    lift_w = grip_w + np.array([0.0, 0.0, float(lift_dist)], dtype=np.float64)

    if float(app[2]) <= -0.80:
        # Top-down approach (e.g. tripod_pinch / top power_spherical): descend along -approach_dir
        pre_w = grip_w - float(slide_dist) * app
        hover_w = grip_w + np.array([0.0, 0.0, max(float(hover_dist), float(slide_dist) + 0.04)], dtype=np.float64)
        return hover_w, pre_w, grip_w, lift_w

    pre_w = grip_w - float(slide_dist) * app
    if table_z is not None:
        pre_w[2] = max(float(pre_w[2]), float(table_z) + 0.025)
    hover_w = np.array(
        [pre_w[0], pre_w[1], max(float(pre_w[2]) + float(hover_dist), float(lift_w[2]))],
        dtype=np.float64,
    )
    return hover_w, pre_w, grip_w, lift_w


def _collides_obstacles(
    test_pts: Sequence[np.ndarray],
    obstacles: Sequence[Mapping[str, Any]],
    margin: float = 0.015,
) -> bool:
    """Check whether any hand or corridor point collides with obstacle spheres or AABBs."""
    for obs in obstacles:
        if "position" in obs and "radius" in obs:
            center = np.asarray(obs["position"], dtype=np.float64).reshape(3)
            rad = float(obs["radius"]) + margin
            rad_sq = rad * rad
            for pt in test_pts:
                diff = pt - center
                if float(np.dot(diff, diff)) < rad_sq:
                    return True
        elif "min" in obs and "max" in obs:
            lo = np.asarray(obs["min"], dtype=np.float64).reshape(3) - margin
            hi = np.asarray(obs["max"], dtype=np.float64).reshape(3) + margin
            for pt in test_pts:
                if bool(np.all((pt >= lo) & (pt <= hi))):
                    return True
    return False


class DexHandAffordancePlanner:
    """Pure-CPU Sharpa Wave grasp planner consuming `affordance.json['grasps']['sharpa_wave']`."""

    def __init__(
        self,
        *,
        continuous_sym_samples: int = 8,
        table_clear: float = 0.004,
        max_approach_z: float = 0.20,
        obstacle_margin: float = 0.015,
        slide_dist: float = 0.060,
        kin: dex_aff.SharpaWaveKinematics | None = None,
    ) -> None:
        self.continuous_sym_samples = int(continuous_sym_samples)
        self.table_clear = float(table_clear)
        self.max_approach_z = float(max_approach_z)
        self.obstacle_margin = float(obstacle_margin)
        self.slide_dist = float(slide_dist)
        self.kin = kin or dex_aff.get_sharpa_kinematics()

    def plan_grasps(
        self,
        affordance: dict[str, Any] | str | Path,
        obj_pos: Sequence[float],
        obj_quat_wxyz: Sequence[float],
        *,
        hand_side: str = "left",
        scale: float | Sequence[float] = 1.0,
        table_z: float | None = None,
        part_tags: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        prefer_tags: Sequence[str] | Mapping[str, float] | None = None,
        grasp_types: Sequence[str] | None = None,
        verified_only: bool = False,
        skip_sim_failed: bool = True,
        obstacles: Sequence[Mapping[str, Any]] | None = None,
        ik_filter: DexIKFilterFn | None = None,
        top_k: int = 16,
        sample_temperature: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> list[PlannedDexGrasp]:
        """Transform, mirror, DR-adapt, filter, and rank Sharpa Wave grasp candidates."""
        if hand_side not in ("left", "right"):
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side!r}")

        data = load_affordance(affordance)
        raw_grasps = (data.get("grasps") or {}).get(SHARPA_GRIPPER_KEY) or []
        if not raw_grasps:
            return []

        scale_ref = float(data.get("scale_ref", 1.0))
        scale_vec = _normalize_scale(scale, scale_ref)
        sym_meta = data.get("symmetry") or {}
        sym_angles = _symmetry_angles(sym_meta, self.continuous_sym_samples)
        raw_axis = sym_meta.get("axis_xy")
        sym_axis = (
            np.array([float(raw_axis[0]), float(raw_axis[1]), 0.0], dtype=np.float64)
            if (raw_axis is not None and len(raw_axis) >= 2)
            else np.zeros(3, dtype=np.float64)
        )

        p_obj = np.asarray(obj_pos, dtype=np.float64).reshape(3)
        r_obj = from_wxyz(obj_quat_wxyz).as_matrix()

        allow_tags = set(part_tags) if part_tags is not None else None
        deny_tags = set(exclude_tags) if exclude_tags is not None else set()
        allow_types = set(grasp_types) if grasp_types is not None else None
        obs_list = list(obstacles) if obstacles else []

        prefer_bonuses: dict[str, float] = {}
        if isinstance(prefer_tags, Mapping):
            prefer_bonuses = {str(k): float(v) for k, v in prefer_tags.items()}
        elif prefer_tags is not None:
            pref_list = [str(t) for t in prefer_tags]
            n_pref = len(pref_list)
            for rank, t_name in enumerate(pref_list):
                if t_name not in prefer_bonuses:
                    prefer_bonuses[t_name] = 0.35 if n_pref <= 1 else (0.35 - 0.30 * (rank / (n_pref - 1)))

        # Expected ergonomic horizontal approach direction: left arm approaches from -X (+X into obj),
        # right arm approaches from +X (-X into obj), and both prefer approaching from robot side (+Y).
        side_in_x = 1.0 if hand_side == "left" else -1.0
        candidates: list[PlannedDexGrasp] = []
        cap_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for g_raw in raw_grasps:
            gtype = str(g_raw.get("grasp_type", ""))
            if gtype not in GRASP_TYPE_WIDTH_BOUNDS:
                continue
            if allow_types is not None and gtype not in allow_types:
                continue
            tag = str(g_raw.get("part_tag", "unknown"))
            if allow_tags is not None and tag not in allow_tags:
                continue
            if tag in deny_tags:
                continue

            is_verified = bool(g_raw.get("verified", False))
            if verified_only and not is_verified:
                continue
            sim_score = g_raw.get("sim_score")
            sim_tested = sim_score is not None or g_raw.get("sim_metrics") is not None
            if skip_sim_failed and sim_tested and not is_verified:
                continue

            # Deterministic left -> right hand mirroring before symmetry/scale expansion
            g = (
                dex_aff.mirror_grasp_left_to_right(g_raw)
                if (hand_side == "right" and g_raw.get("hand_side", "left") == "left")
                else g_raw
            )
            w_raw = float(g["width"])
            w_lo, w_hi = GRASP_TYPE_WIDTH_BOUNDS[gtype]
            base_score = float(sim_score) if sim_score is not None else float(g.get("score", 0.5))
            gid = str(g.get("id", "sw"))
            sched = g.get("close_schedule") or {}
            thumb_first = int(sched.get("thumb_first_joints", 5 if gtype in POWER_STAGED_TYPES else 0))
            thumb_lead = float(sched.get("thumb_lead_ratio", 0.35 if thumb_first > 0 else 0.0))
            exec_mode = "pinch_bridge" if gtype in PINCH_BRIDGE_TYPES else "dex22_staged"
            source_tag = "affordance_verified" if is_verified else "affordance_geom"

            for sym_idx, theta in enumerate(sym_angles):
                scaled = scale_dex_grasp_local(g, scale_vec, sym_theta=theta, sym_axis=sym_axis)
                if scaled is None:
                    continue
                p_sc_base, r_sem_sc_base, p_w_sc_base, r_w_sc_base, width_sc = scaled
                if width_sc < w_lo or width_sc > w_hi:
                    continue

                # Tripod pinch is 180-deg antipodally symmetric around approach_dir at the pinch center,
                # giving the arm both wrist-yaw orientations even for discrete-symmetry off-center end grasps.
                sym_mode = str(sym_meta.get("z_axis", "none")) if isinstance(sym_meta, Mapping) else "none"
                flip_modes = (False, True) if (gtype == "tripod_pinch" and sym_mode != "continuous") else (False,)
                for flipped in flip_modes:
                    if not flipped:
                        p_sc, r_sem_sc, p_w_sc, r_w_sc = p_sc_base, r_sem_sc_base, p_w_sc_base, r_w_sc_base
                    else:
                        # Rotate 180 deg about local approach_dir at p_sc_base: R_flip = 2 * a a^T - I
                        a_loc = r_sem_sc_base[:, 0]
                        r_flip = 2.0 * np.outer(a_loc, a_loc) - np.eye(3, dtype=np.float64)
                        p_sc = p_sc_base
                        r_sem_sc = r_flip @ r_sem_sc_base
                        p_w_sc = p_sc_base + r_flip @ (p_w_sc_base - p_sc_base)
                        r_w_sc = r_flip @ r_w_sc_base

                    p_world = p_obj + r_obj @ p_sc
                    r_sem_w = r_obj @ r_sem_sc
                    wrist_p_w = p_obj + r_obj @ p_w_sc
                    wrist_r_w = r_obj @ r_w_sc

                    app_w = r_sem_w[:, 0]
                    cls_w = r_sem_w[:, 1]
                    thm_w = r_sem_w[:, 2]

                    # Reject upward approaches (coming from below tabletop)
                    if float(app_w[2]) > self.max_approach_z:
                        continue

                    q_pre, q_tgt = adapt_qpos_for_scale(
                        g["preshape_qpos"],
                        g["target_qpos"],
                        w_raw,
                        width_sc,
                        side=hand_side,
                        kin=self.kin,
                    )

                    # Tabletop clearance check using exact URDF FK hand capsules at preshape_qpos
                    if table_z is not None:
                        cache_key = (gid, f"{hand_side}_{round(width_sc, 4)}")
                        if cache_key not in cap_cache:
                            cap_cache[cache_key] = self.kin.link_capsules(q_pre, side=hand_side)
                        cap_p0, cap_p1, cap_r = cap_cache[cache_key]
                        a_z = (cap_p0 @ wrist_r_w[2, :]) + float(wrist_p_w[2]) - cap_r
                        b_z = (cap_p1 @ wrist_r_w[2, :]) + float(wrist_p_w[2]) - cap_r
                        min_hand_z = float(min(np.min(a_z), np.min(b_z)))
                        if min_hand_z < float(table_z) - self.table_clear:
                            continue

                    # Distractor obstacle collision check (hand anchor + wrist + approach corridor)
                    if obs_list:
                        palm_w = wrist_p_w + wrist_r_w @ (
                            dex_aff.PALM_SURFACE_POINT
                            * (np.array([1.0, -1.0, 1.0]) if hand_side == "right" else np.ones(3))
                        )
                        pre_w = wrist_p_w - self.slide_dist * app_w
                        pre_p = p_world - self.slide_dist * app_w
                        test_pts = (p_world, wrist_p_w, palm_w, pre_w, pre_p)
                        if _collides_obstacles(test_pts, obs_list, margin=self.obstacle_margin):
                            continue

                    wrist_rot = Rotation.from_matrix(wrist_r_w)
                    ik_penalty = 0.0
                    if ik_filter is not None:
                        ok, pen = ik_filter(wrist_p_w, wrist_rot, gtype, width_sc)
                        if not ok:
                            continue
                        ik_penalty = float(pen)

                    # Composite score: verified bonus + arm-side ergonomic alignment + tag preference - ik_penalty
                    score = base_score + (0.15 if is_verified else 0.0)
                    # Prefer approaches coming from the active arm's side and from the robot (+Y)
                    score += 0.08 * float(app_w[0] * side_in_x)
                    score += 0.06 * float(np.clip(app_w[1], -0.5, 1.0))
                    # Prefer thumb pointing upward for power/hook grasps (avoids inverted wrist)
                    if gtype in POWER_STAGED_TYPES:
                        score += 0.08 * float(np.clip(thm_w[2], -1.0, 1.0))
                        # Empirically power_spherical has much lower real-sim lift rate (~10%) than
                        # tripod_pinch/power_cylindrical (~60%); keep it as fallback only when sole option.
                        if gtype == "power_spherical":
                            score -= 0.25
                    else:
                        # For tripod_pinch, strongly reward vertical top-down approach and wrist clearance above desk
                        # so 45-deg tilted low-wrist grasps don't jam knuckles/forearm into the tabletop.
                        score += 0.28 * float(np.clip(-app_w[2], 0.0, 1.0))
                        if table_z is not None:
                            wrist_clear = float(wrist_p_w[2]) - float(table_z)
                            if wrist_clear < 0.125:
                                score -= 1.5 * (0.125 - wrist_clear)
                    if prefer_bonuses:
                        score += prefer_bonuses.get(tag, 0.0)
                    score -= ik_penalty

                    suffix = f"_s{sym_idx}" if sym_idx else ""
                    if flipped:
                        suffix += "_f"
                    candidates.append(
                        PlannedDexGrasp(
                            grasp_id=f"{gid}{suffix}",
                            hand_side=hand_side,
                            ee_frame=f"{hand_side}_hand_flange",
                            grasp_type=gtype,
                            position=p_world.copy(),
                            rotation=Rotation.from_matrix(r_sem_w),
                            wrist_position=wrist_p_w.copy(),
                            wrist_rotation=wrist_rot,
                            approach_dir=app_w.copy(),
                            closing_axis=cls_w.copy(),
                            thumb_dir=thm_w.copy(),
                            width=width_sc,
                            preshape_qpos=q_pre,
                            target_qpos=q_tgt,
                            thumb_first_joints=thumb_first,
                            thumb_lead_ratio=thumb_lead,
                            part_tag=tag,
                            score=round(float(score), 5),
                            base_score=round(float(base_score), 5),
                            verified=is_verified,
                            source=source_tag,
                            execution_mode=exec_mode,
                            name=f"sw:{gtype}:{tag}:{gid}{suffix}",
                        )
                    )

        if not candidates:
            return []

        # Deduplicate near-identical world wrist poses
        candidates.sort(key=lambda c: c.score, reverse=True)
        deduped: list[PlannedDexGrasp] = []
        cos_ang = math.cos(math.radians(15.0))
        for cand in candidates:
            if len(deduped) >= max(top_k * 2, 32):
                break
            dup = False
            for kept in deduped:
                if (
                    cand.grasp_type == kept.grasp_type
                    and np.linalg.norm(cand.wrist_position - kept.wrist_position) < 0.015
                ):
                    if float(np.dot(cand.approach_dir, kept.approach_dir)) >= cos_ang:
                        dup = True
                        break
            if not dup:
                deduped.append(cand)

        top = deduped[:top_k]
        if sample_temperature > 0.0 and len(top) > 1:
            gen = rng if rng is not None else np.random.default_rng()
            scores = np.array([c.score for c in top], dtype=np.float64)
            logits = (scores - scores.max()) / float(sample_temperature)
            probs = np.exp(logits)
            probs /= probs.sum()
            order = gen.choice(len(top), size=len(top), replace=False, p=probs)
            top = [top[int(i)] for i in order]
        return top


def classify_pick_failure(
    poses: np.ndarray,
    labels: Sequence[str],
    start: np.ndarray,
    *,
    lift_thresh: float = 0.08,
    stay_xy: float = 0.03,
    stay_z: float = 0.02,
    hold_frames: int = 30,
) -> str:
    """Attribute episode outcome to a deterministic failure category for smoke-test diagnostics."""
    poses_arr = np.asarray(poses, dtype=np.float64)
    start_arr = np.asarray(start, dtype=np.float64)
    if poses_arr.ndim != 3 or len(poses_arr) == 0:
        return "empty_trajectory"

    t_idx = list(labels).index("target")
    target_dz = poses_arr[:, t_idx, 2] - start_arr[t_idx, 2]
    max_dz = float(np.max(target_dz))
    tail_n = min(int(hold_frames), len(poses_arr))
    tail_min_dz = float(np.min(target_dz[-tail_n:]))

    # Check distractors in tail
    distractor_bad = False
    for i, lbl in enumerate(labels):
        if lbl == "target":
            continue
        move = poses_arr[-tail_n:, i, :3] - start_arr[i][None, :]
        if (
            float(np.max(np.linalg.norm(move[:, :2], axis=-1))) >= stay_xy
            or float(np.max(np.abs(move[:, 2]))) >= stay_z
        ):
            distractor_bad = True
            break

    if tail_min_dz >= lift_thresh and not distractor_bad:
        return "ok"
    if tail_min_dz >= lift_thresh and distractor_bad:
        return "distractor_moved"
    if max_dz >= lift_thresh and tail_min_dz < lift_thresh:
        return "dropped_during_lift"
    if max_dz >= 0.02:
        return "insufficient_lift"
    if distractor_bad:
        return "distractor_and_no_lift"
    return "no_lift"


# ---------------------------------------------------------------------------
# Online env sidecar resolution & dual-mode Sharpa Wave pick execution
# ---------------------------------------------------------------------------


def resolve_affordance_for_env(
    env: Any,
    label: str = "target",
    *,
    affordance_map: Mapping[str, dict[str, Any] | str | Path] | None = None,
    affordance_dir: str | Path | None = None,
    assets_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Locate `affordance.json` sidecar for `label` in `env` (supports `BZF_AFFORDANCE_DIR`)."""
    if affordance_map and label in affordance_map:
        return load_affordance(affordance_map[label])

    env_aff_dir = os.environ.get("BZF_AFFORDANCE_DIR", "").strip()
    aff_dir = Path(affordance_dir) if affordance_dir is not None else (Path(env_aff_dir) if env_aff_dir else None)

    entry: Mapping[str, Any] | None = None
    if hasattr(env, "entries"):
        try:
            entry = (env.entries(0) or {}).get(label)
        except Exception:
            entry = None
    if not isinstance(entry, Mapping):
        return None

    if isinstance(entry.get("affordance"), Mapping):
        return dict(entry["affordance"])
    if entry.get("affordance_path") and Path(entry["affordance_path"]).is_file():
        return load_affordance(entry["affordance_path"])

    cat = entry.get("category")
    idx = entry.get("category_idx")
    if cat is not None and idx is not None and aff_dir is not None:
        override = aff_dir / str(cat) / f"{int(idx):05d}" / "affordance.json"
        if override.is_file():
            return load_affordance(override)

    usd_path = entry.get("usd_path") or entry.get("path")
    if usd_path:
        sidecar = Path(usd_path).parent / "affordance.json"
        if sidecar.is_file():
            return load_affordance(sidecar)
        if assets_root is not None:
            sidecar2 = Path(assets_root) / Path(usd_path).parent / "affordance.json"
            if sidecar2.is_file():
                return load_affordance(sidecar2)

    if cat is not None and idx is not None:
        try:
            from env.global_configs import ASSETS_PATH, object_dir

            assets = str(assets_root) if assets_root is not None else ASSETS_PATH
            obj_dir = Path(object_dir(f"Rigid/{cat}/{int(idx):05d}", assets=assets))
            sidecar = obj_dir / "affordance.json"
            if sidecar.is_file():
                return load_affordance(sidecar)
        except Exception:
            pass
    return None


def _collect_scene_obstacles(env: Any, exclude_label: str = "target") -> list[dict[str, Any]]:
    """Build world AABB obstacles for all non-target objects in the layout.

    Using exact rotated AABBs (instead of spheres of radius 0.5*norm(ext[:2])) prevents flat
    receptacles like books/cutting boards from projecting 14 cm into the air and falsely
    blocking valid overhead grasps on nearby targets.
    """
    from scripts.g1d import scripted_demo as sd

    lm = env.scene_manager.layout_manager
    entries = env.entries(0) if hasattr(env, "entries") else {}
    obstacles: list[dict[str, Any]] = []
    dummy = type("_R", (), {"lm": lm})()
    for lbl in entries:
        if lbl == exclude_label:
            continue
        try:
            pos, rot, ext, _, _ = sd.Robot.object(dummy, lbl)
            p = np.asarray(pos, dtype=np.float64).reshape(3)
            e = np.asarray(ext, dtype=np.float64).reshape(3)
            rmat = np.abs(rot.as_matrix())
            half_w = 0.5 * (rmat @ e)
            # Pad horizontal XY by +10 mm for conservative distractor clearance while keeping Z exact
            # (so flat books/cutting boards stay 2 cm tall and never falsely block overhead target grasps).
            half_w = np.maximum(
                half_w + np.array([0.010, 0.010, 0.0], dtype=np.float64),
                np.array([0.018, 0.018, 0.008], dtype=np.float64),
            )
            obstacles.append({"min": p - half_w, "max": p + half_w})
        except Exception:
            continue
    return obstacles


def _make_wholebody_ik_filter(
    arm: Any,
    posture_fn: Callable[[str, float], WholeBodyPosture],
    lift0: float,
    waist0: np.ndarray,
    table_z: float,
    *,
    pos_tol_m: float = 0.012,
    rot_tol_deg: float = 12.0,
    live_base: bool = False,
) -> DexIKFilterFn:
    """Build a coordinated whole-body `(lift, waist_pitch, arm_q7)` IK filter for `arm`.

    When `live_base=True` (torso already positioned at grasp posture), evaluates exact incremental
    step-IK rollout (`_rollout_step_ik`) on the live shoulder base so selected candidates are
    guaranteed to converge cleanly under `Arm.ik`.
    """
    from scripts.dexhands import pour_beans_sharpa as pbs
    from scripts.g1d import affordance_grasp as aff_g, scripted_demo as sd

    q0 = arm.q()
    orig_reach = arm.REACH
    arm.REACH = np.zeros(3, dtype=np.float64)
    try:
        reach_solver = sd.Reach(arm)
        # Match WholeBodyLimiter's exact JOINT_MARGIN (0.052 rad) so IK-approved poses never clamp short in sim.
        raw_lim = sd.as_np(arm.key.data.soft_joint_pos_limits[0, arm.cols]).reshape(-1, 2)
        reach_solver.lim = raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
    except Exception as exc:
        print(f"[sharpa_aff] warning: sd.Reach(arm) failed ({exc}); IK filter disabled", flush=True)
        return lambda _p, _r, _gt, _w: (True, 0.0)
    finally:
        arm.REACH = orig_reach

    base_orig = reach_solver.base.copy()

    def _filter(wrist_p: np.ndarray, wrist_r: Rotation, grasp_type: str, _width: float) -> tuple[bool, float]:
        if live_base:
            reach_solver.base = base_orig
        else:
            posture = posture_fn(grasp_type, float(wrist_p[2]))
            reach_solver.base = predict_shoulder_base_transform(
                base_orig,
                lift0,
                waist0,
                float(posture.lift_grasp[0]),
                posture.waist_grasp,
            )
        # 1. Fast global IK check at target grip pose
        q_grip, perr, rerr = reach_solver.solve(wrist_p, wrist_r, q0)
        if perr > pos_tol_m or rerr > rot_tol_deg:
            return False, 1.0
        # 2. Verify incremental step-IK path from q0 -> hover -> grip converges without stalling
        p_hover = wrist_p + np.array([0.0, 0.0, 0.07], dtype=np.float64)
        roll_pos, roll_deg = aff_g._rollout_step_ik(
            reach_solver,
            q0,
            [(p_hover, wrist_r, 45, False), (wrist_p, wrist_r, 30, True)],
            sd.waypoints,
            settle_steps=25,
            dq_max=0.026,
        )
        if roll_pos > pos_tol_m or roll_deg > rot_tol_deg:
            return False, 1.0
        dq = float(np.linalg.norm(q_grip - q0))
        penalty = 0.10 * (roll_pos / max(pos_tol_m, 1e-6)) + 0.05 * (roll_deg / max(rot_tol_deg, 1e-6)) + 0.03 * dq
        return True, penalty

    return _filter


@dataclass
class GraspExecContext:
    """Live post-lift execution state returned by `_grasp_and_lift_sharpa_affordance`."""

    sess: Any
    idx: int
    arm: Any
    robot: Any
    hand_side: str
    chosen: PlannedDexGrasp | None
    posture: WholeBodyPosture
    grip_rot: Rotation
    open_q: np.ndarray
    preshape_q: np.ndarray
    is_top_down: bool
    palm_in: np.ndarray
    wrist_from_obj: np.ndarray  # (3,) live world (hand_flange - target_center) after lift
    obj_half_h: float  # live half-height of target center above its bottom face
    table_z: float
    ext: np.ndarray
    mass: float | None
    start_obj_rot: Rotation | None = None


def _record_selected_grasp(
    info: dict[str, Any],
    grasp_world: np.ndarray,
    obj_pos: np.ndarray,
    obj_quat_wxyz: np.ndarray,
) -> None:
    """Store selected 3D grasp in world and object-local coordinates for 2D affordance projection."""
    from scripts.g1d import scripted_demo as sd

    gw = np.asarray(grasp_world, dtype=np.float64).reshape(3)
    op = np.asarray(obj_pos, dtype=np.float64).reshape(3)
    if not (np.isfinite(gw).all() and np.isfinite(op).all()):
        return
    r_obj = sd.from_wxyz(np.asarray(obj_quat_wxyz, dtype=np.float64)).as_matrix()
    gl = r_obj.T @ (gw - op)
    info["selected_grasp_world"] = [float(v) for v in gw]
    info["selected_grasp_local"] = [float(v) for v in gl]


def resolve_live_selected_grasp_world(
    env: Any, grasp_info: Mapping[str, Any], label: str = "target"
) -> np.ndarray | None:
    """Transform `grasp_info['selected_grasp_local']` by the live target pose, falling back to static world."""
    local = grasp_info.get("selected_grasp_local")
    if local is not None:
        try:
            from scripts.g1d import scripted_demo as sd

            lm = env.scene_manager.layout_manager
            pos_raw, quat_raw = lm.get_instance_pose(0, label=label)
            p_obj = sd.as_np(pos_raw).reshape(3)
            r_obj = sd.from_wxyz(sd.as_np(quat_raw)).as_matrix()
            pt = r_obj @ np.asarray(local, dtype=np.float64).reshape(3) + p_obj
            if np.isfinite(pt).all():
                return pt
        except Exception:
            pass
    world = grasp_info.get("selected_grasp_world")
    if world is not None:
        arr = np.asarray(world, dtype=np.float64).reshape(3)
        if np.isfinite(arr).all():
            return arr
    return None


def _live_object_half_height(env: Any, ext: np.ndarray, label: str = "target") -> tuple[np.ndarray, Rotation, float]:
    """Read live object center, rotation, and vertical half-extent above its lowest point."""
    from scripts.g1d import scripted_demo as sd

    lm = env.scene_manager.layout_manager
    pos_raw, quat_raw = lm.get_instance_pose(0, label=label)
    pos = sd.as_np(pos_raw).reshape(3)
    rot = sd.from_wxyz(sd.as_np(quat_raw))
    rmat = rot.as_matrix()
    half_h = 0.5 * (
        abs(float(rmat[2, 0])) * float(ext[0])
        + abs(float(rmat[2, 1])) * float(ext[1])
        + abs(float(rmat[2, 2])) * float(ext[2])
    )
    return pos, rot, max(0.005, float(half_h))


def _settle_arm_closed_loop(
    sess: Any,
    arm: Any,
    target_pos: np.ndarray,
    target_rot: Rotation,
    hand_q: np.ndarray,
    *,
    max_steps: int = 35,
    loaded: bool = False,
    smooth: bool = True,
):
    """Closed-loop DLS IK settle until position < 4 mm and orientation < 3.5 deg."""
    for _ in range(max_steps):
        perr = float(np.linalg.norm(arm.grasp_point() - target_pos))
        rerr = float(np.degrees((target_rot * arm.pose()[1].inv()).magnitude()))
        if perr < 0.004 and rerr < 3.5:
            break
        q_ik = arm.ik(target_pos, target_rot, smooth=smooth)
        yield from sess.emit(q_map={arm.arm_key: q_ik}, h_map={arm.grip_key: hand_q}, loaded={arm.arm_key: loaded})


def _grasp_and_lift_sharpa_affordance(
    env: Any,
    *,
    affordance_map: Mapping[str, dict[str, Any] | str | Path] | None = None,
    affordance_dir: str | Path | None = None,
    verified_only: bool = False,
    part_tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
    prefer_tags: Sequence[str] | Mapping[str, float] | None = None,
    grasp_types: Sequence[str] | None = None,
    use_tactile_gate: bool = False,
    allowed_sides: Sequence[str] | None = None,
    handover_giver_side: str | None = None,
    lift_raise: float = LIFT_COLUMN_RAISE,
    hold_after_lift: int = 0,
    info_out: dict[str, Any] | None = None,
):
    """Execute Route A Sharpa Wave affordance grasp + vertical column lift and return `GraspExecContext`."""
    from scripts.dexhands import pour_beans_sharpa as pbs, x_anything_sharpa as xas
    from scripts.g1d import scripted_demo as sd

    info = info_out if info_out is not None else {}
    lm = env.scene_manager.layout_manager
    obj_pos_raw, obj_quat_raw = lm.get_instance_pose(0, label="target")
    obj_pos = sd.as_np(obj_pos_raw)
    obj_quat = sd.as_np(obj_quat_raw)
    start_obj_rot = sd.from_wxyz(obj_quat)
    centre, _, ext, bottom, mass = xas._target_geometry(env)
    entries = env.entries(0) if hasattr(env, "entries") else {}
    target_entry = entries.get("target") or {}
    scale_val = target_entry.get("scale", 1.0)
    table_z = float(bottom)

    aff_data = resolve_affordance_for_env(
        env,
        "target",
        affordance_map=affordance_map,
        affordance_dir=affordance_dir,
    )
    raw_sw = ((aff_data or {}).get("grasps") or {}).get(SHARPA_GRIPPER_KEY) or []
    info["candidates_raw"] = len(raw_sw)

    # Set up whole-body session with zero reach (direct {side}_hand_flange control)
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    sess = xas._WholeBodySession(env, [np.zeros(3, dtype=np.float64) for _ in robots])
    primary_side = "left" if float(centre[0]) <= 0.0 else "right"
    other_side = "right" if primary_side == "left" else "left"
    candidate_sides = (
        tuple(s for s in allowed_sides if s in sess.by_side)
        if allowed_sides is not None
        else tuple(s for s in (primary_side, other_side) if s in sess.by_side)
    )
    if not candidate_sides:
        candidate_sides = tuple(sess.by_side.keys())

    est_wrist_z = float(bottom + ext[2]) + 0.16
    init_posture = compute_wholebody_posture(
        "tripod_pinch", centre[:2], table_z, sess.waist0, float(sess.lift0[0]), wrist_z=est_wrist_z
    )
    obstacles = _collect_scene_obstacles(env, exclude_label="target")

    # Pre-seed selected_grasp_world before torso settle (t=0..23) so frame-0 VLM annotations are finite.
    if raw_sw:
        pre_planner = DexHandAffordancePlanner(table_clear=0.012)
        for side in candidate_sides:
            pre_cands = pre_planner.plan_grasps(
                aff_data,
                obj_pos,
                obj_quat,
                hand_side=side,
                scale=scale_val,
                table_z=table_z,
                part_tags=part_tags,
                exclude_tags=exclude_tags,
                prefer_tags=prefer_tags,
                grasp_types=grasp_types,
                verified_only=verified_only,
                obstacles=obstacles,
                ik_filter=None,
                top_k=1,
            )
            if pre_cands:
                _record_selected_grasp(info, pre_cands[0].position, obj_pos, obj_quat)
                break
    if "selected_grasp_world" not in info:
        _record_selected_grasp(
            info,
            np.array([float(centre[0]), float(centre[1]), bottom + 0.65 * float(ext[2])], dtype=np.float64),
            obj_pos,
            obj_quat,
        )

    # 0. Pre-position torso (waist + lift) FIRST so sd.Reach(arm) & _rollout_step_ik run on the
    #    exact live shoulder base transform (zero approximation error!).
    yield from sess.hold_steps(24, waist=init_posture.waist_grasp, lift=init_posture.lift_grasp)

    chosen: PlannedDexGrasp | None = None
    if raw_sw:
        # Try strict 6 mm tabletop capsule slack first; relax once to 12 mm only if needed for flat 2 cm objects.
        for t_clear in (0.006, 0.012):
            planner = DexHandAffordancePlanner(table_clear=t_clear)
            for side in candidate_sides:
                arm = sess.arms[sess.by_side[side]]

                def _posture_for(gt: str, wz: float) -> WholeBodyPosture:
                    return init_posture

                ik_fn = _make_wholebody_ik_filter(
                    arm,
                    _posture_for,
                    float(sess.cur_lift[0]),
                    sess.cur_waist,
                    table_z,
                    live_base=True,
                )
                cands = planner.plan_grasps(
                    aff_data,
                    obj_pos,
                    obj_quat,
                    hand_side=side,
                    scale=scale_val,
                    table_z=table_z,
                    part_tags=part_tags,
                    exclude_tags=exclude_tags,
                    prefer_tags=prefer_tags,
                    grasp_types=grasp_types,
                    verified_only=verified_only,
                    obstacles=obstacles,
                    ik_filter=ik_fn,
                    top_k=12 if handover_giver_side is not None else 8,
                )
                info["candidates_after_filter"] = len(cands)
                if cands:
                    if handover_giver_side is not None and len(cands) > 1:
                        g_out = -1.0 if handover_giver_side == "left" else 1.0
                        chosen = max(
                            cands,
                            key=lambda c: (
                                c.score
                                + 0.14 * float(np.clip((c.position[0] - obj_pos[0]) * g_out / 0.04, -1.0, 1.0))
                                + (
                                    0.05
                                    if c.part_tag == "end_grip" and (c.position[0] - obj_pos[0]) * g_out > 0.01
                                    else 0.0
                                )
                            ),
                        )
                    else:
                        chosen = cands[0]
                    break
            if chosen is not None:
                break

    if chosen is None:
        # Automatic fallback: try refitted top-down tripod_pinch across narrow side for compact/unverified objects.
        # Preserve working `power_wrap` fallback on tall objects (ext[2] > 0.14) in Pick/Place/Put-In, while
        # intercepting 0%-success `lateral` primitives and tall Handover objects (up to 78 mm wide / 19 cm tall).
        kin = dex_aff.get_sharpa_kinematics()
        narrow_w = float(min(ext[0], ext[1]))
        prim_heur = xas.resolve_primitive(ext, mass=mass)
        allow_fb_pinch = (
            (narrow_w <= 0.075 and float(ext[2]) <= 0.145)
            or (prim_heur == "lateral" and narrow_w <= 0.078)
            or (handover_giver_side is not None and narrow_w <= 0.078 and float(ext[2]) <= 0.19)
        )
        if allow_fb_pinch:
            geom = kin.tripod_pinch_geometry()
            H_pinch = np.column_stack([geom.approach_dir, geom.closing_axis, geom.thumb_dir])
            _, obj_rot, _, _, _ = xas._target_geometry(env)
            r_mat = obj_rot.as_matrix()
            long_is_x = float(ext[0]) >= float(ext[1])
            cls_axis = r_mat[:, 1] if long_is_x else r_mat[:, 0]
            cls_axis = np.array([float(cls_axis[0]), float(cls_axis[1]), 0.0], dtype=np.float64)
            cn = float(np.linalg.norm(cls_axis))
            cls_axis = cls_axis / cn if cn > 1e-6 else np.array([1.0, 0.0, 0.0])
            long_axis = r_mat[:, 0] if long_is_x else r_mat[:, 1]
            long_axis = np.array([float(long_axis[0]), float(long_axis[1]), 0.0], dtype=np.float64)
            ln = float(np.linalg.norm(long_axis))
            long_axis = long_axis / ln if ln > 1e-6 else np.array([0.0, 1.0, 0.0])
            long_len = float(max(ext[0], ext[1]))
            app_u = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            if float(ext[2]) > 0.08:
                pinch_z = bottom + float(ext[2]) - 0.024
            else:
                pinch_z = bottom + min(0.65 * float(ext[2]), max(0.004, float(ext[2]) - 0.008))
            shift_offsets = [0.0]
            if handover_giver_side is not None and long_len >= 0.095:
                g_out = -1.0 if handover_giver_side == "left" else 1.0
                if float(long_axis[0] * g_out) < 0.0:
                    long_axis = -long_axis
                g_shift = float(min(0.040, max(0.024, 0.28 * long_len)))
                shift_offsets = [g_shift, 0.5 * g_shift, 0.0]
            w_use = float(np.clip(narrow_w, 0.010, 0.075))
            # Wide clear_m=0.028 ensures strictly positive thumb clearance (+1.8..+3.3 mm) at geom.pinch_center
            # without shifting closed target_q off-center.
            q_pre_l, q_tgt_l = dex_aff.tripod_pinch_qpos(w_use, kin, clear_m=0.028)
            best_fb = None
            ik_tols_fb = (
                ((0.012, 12.0), (0.018, 16.0))
                if (handover_giver_side is not None or prim_heur == "lateral")
                else ((0.012, 12.0),)
            )
            for fb_pos_tol, fb_rot_tol in ik_tols_fb:
                for fb_side in candidate_sides:
                    f_arm_live = sess.arms[sess.by_side[fb_side]]
                    f_ik = _make_wholebody_ik_filter(
                        f_arm_live,
                        lambda *_: init_posture,
                        float(sess.cur_lift[0]),
                        sess.cur_waist,
                        table_z,
                        pos_tol_m=fb_pos_tol,
                        rot_tol_deg=fb_rot_tol,
                        live_base=True,
                    )
                    side_pen = 0.0 if fb_side == candidate_sides[0] else 0.10
                    c_h = (
                        (dex_aff.HAND_MIRROR_Y @ geom.pinch_center) if fb_side == "right" else geom.pinch_center.copy()
                    )
                    for s_idx, s_off in enumerate(shift_offsets):
                        pinch_pt = np.array(
                            [
                                float(centre[0]) + s_off * float(long_axis[0]),
                                float(centre[1]) + s_off * float(long_axis[1]),
                                pinch_z,
                            ],
                            dtype=np.float64,
                        )
                        shift_pen = 0.03 * s_idx
                        for yaw_deg in (0.0, 180.0, 20.0, -20.0, 160.0, -160.0):
                            r_yaw = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
                            c_vec = r_yaw @ cls_axis
                            t_vec = np.cross(app_u, c_vec)
                            t_vec /= max(float(np.linalg.norm(t_vec)), 1e-12)
                            w_rot_l = np.column_stack([app_u, c_vec, t_vec]) @ H_pinch.T
                            if fb_side == "right":
                                w_rot_u = Rotation.from_matrix(
                                    (np.eye(3) - 2.0 * np.outer(c_vec, c_vec)) @ w_rot_l @ dex_aff.HAND_MIRROR_Y
                                )
                            else:
                                w_rot_u = Rotation.from_matrix(w_rot_l)
                            w_p_u = pinch_pt - w_rot_u.apply(c_h)
                            ok_fb, pen_fb = f_ik(w_p_u, w_rot_u, "tripod_pinch", w_use)
                            if not ok_fb:
                                continue
                            yaw_pen = 0.0 if abs(yaw_deg % 180.0) < 1e-3 else 0.05
                            cand_fb = (
                                side_pen + shift_pen + yaw_pen + pen_fb,
                                fb_side,
                                c_vec,
                                t_vec,
                                pinch_pt,
                                w_p_u,
                                w_rot_u,
                            )
                            if best_fb is None or cand_fb[0] < best_fb[0]:
                                best_fb = cand_fb
                    if best_fb is not None:
                        break
                if best_fb is not None:
                    break
            if best_fb is not None:
                _, fb_side, cls_axis, thm_u, pinch_pt, wrist_p_use, wrist_rot_use = best_fb
                q_pre_fb = dex_aff.RIGHT_JOINT_SIGNS * q_pre_l if fb_side == "right" else q_pre_l
                q_tgt_fb = dex_aff.RIGHT_JOINT_SIGNS * q_tgt_l if fb_side == "right" else q_tgt_l
                chosen = PlannedDexGrasp(
                    grasp_id="fallback_pinch",
                    hand_side=fb_side,
                    ee_frame=f"{fb_side}_hand_flange",
                    grasp_type="tripod_pinch",
                    position=pinch_pt,
                    rotation=Rotation.from_matrix(np.column_stack([app_u, cls_axis, thm_u])),
                    wrist_position=wrist_p_use,
                    wrist_rotation=wrist_rot_use,
                    approach_dir=app_u,
                    closing_axis=cls_axis,
                    thumb_dir=thm_u,
                    width=w_use,
                    preshape_qpos=kin.clip_qpos(q_pre_fb, side=fb_side, enforce_mcp_aa=True),
                    target_qpos=kin.clip_qpos(q_tgt_fb, side=fb_side, enforce_mcp_aa=True),
                    thumb_first_joints=0,
                    thumb_lead_ratio=0.0,
                    part_tag="body_top",
                    score=0.5,
                    base_score=0.5,
                    verified=False,
                    source="fallback_heuristic",
                    execution_mode="pinch_bridge",
                    name="fallback:tripod_pinch",
                )
                print(f"[sharpa_aff] fallback -> refitted tripod_pinch ({fb_side}) w={w_use:.3f}", flush=True)
        if chosen is None:
            fb_side_force = candidate_sides[0] if allowed_sides is not None else None
            # Empirically `lateral` fallback is 0/182 (0.0%) across Pick/Place/Put-In; remap to `power_wrap`.
            fb_prim_override = "power_wrap" if prim_heur == "lateral" else None
            plan = xas._grasp_plan(env, side=fb_side_force, primitive=fb_prim_override)
            prim = plan["primitive"]
            _record_selected_grasp(info, plan["grip"], obj_pos, obj_quat)
            info.update(
                {
                    "grasp_source": "fallback_heuristic",
                    "grasp_type": prim,
                    "grasp_id": "fallback",
                    "execution_mode": "fallback_x_anything_sharpa",
                    "hand_side": plan["side"],
                    "part_tag": "unknown",
                    "verified": False,
                }
            )
            print(
                f"[sharpa_aff] fallback -> {prim} ({plan['side']}) raw={info.get('candidates_raw', 0)}",
                flush=True,
            )
            f_idx = sess.by_side[plan["side"]]
            f_arm = sess.arms[f_idx]
            f_arm.REACH = np.asarray(plan["reach"], dtype=float)
            open_q, pre_q, thumb_q, closed_q = xas.primitive_hand_poses(prim, plan["half_width"], f_arm.hand_limits)
            w_grasp, l_grasp = xas.compute_wholebody_grasp_pose(plan["bottom"], plan["centre"][:2], sess.waist0)
            l_up = np.array(
                [float(np.clip(l_grasp[0] + lift_raise, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=float
            )
            start = plan["grip"] - xas.SLIDE * plan["palm_in"]
            yield from sess.move_arm(
                f_idx,
                start + np.array([0.0, 0.0, xas.HOVER]),
                plan["hand_rot"],
                hand_q=pre_q,
                waist=w_grasp,
                lift=l_grasp,
                steps=55,
            )
            yield from sess.move_arm(f_idx, start, plan["hand_rot"], hand_q=pre_q, steps=24)
            yield from sess.move_arm(f_idx, plan["grip"], plan["hand_rot"], hand_q=pre_q, steps=26)
            yield from sess.close_with_tactile_gate(f_idx, prim, pre_q, thumb_q, closed_q)
            yield from sess.hold_steps(8, loaded={f_arm.arm_key: True})
            fb_col_dz = float(l_up[0] - l_grasp[0])
            yield from sess.hold_steps(
                max(36, int(math.ceil(max(fb_col_dz, 0.01) / 0.0024))),
                waist=w_grasp,
                lift=l_up,
                loaded={f_arm.arm_key: True},
            )
            fb_rem_lift = float(lift_raise) - fb_col_dz
            f_arm.REACH = np.zeros(3, dtype=np.float64)
            if fb_rem_lift > 0.015:
                w_p_fb, w_r_fb = f_arm.pose()
                yield from sess.move_arm(
                    f_idx,
                    w_p_fb + np.array([0.0, 0.0, fb_rem_lift], dtype=np.float64),
                    w_r_fb,
                    steps=max(16, int(math.ceil(fb_rem_lift / 0.0025))),
                    loaded=True,
                )
            if hold_after_lift > 0:
                yield from sess.hold_steps(hold_after_lift, loaded={f_arm.arm_key: True})
            cur_obj_pos, _, obj_half_h = _live_object_half_height(env, ext)
            wrist_pos_now, wrist_rot_now = f_arm.pose()
            return GraspExecContext(
                sess=sess,
                idx=f_idx,
                arm=f_arm,
                robot=sess.robots[f_idx],
                hand_side=plan["side"],
                chosen=None,
                posture=WholeBodyPosture(
                    waist_grasp=w_grasp, lift_grasp=l_grasp, waist_lift=w_grasp, lift_up=l_up, use_column_lift=True
                ),
                grip_rot=wrist_rot_now,
                open_q=open_q,
                preshape_q=pre_q,
                is_top_down=False,
                palm_in=np.asarray(plan["palm_in"], dtype=np.float64),
                wrist_from_obj=wrist_pos_now - cur_obj_pos,
                obj_half_h=obj_half_h,
                table_z=table_z,
                ext=np.asarray(ext, dtype=np.float64),
                mass=mass,
                start_obj_rot=start_obj_rot,
            )

    _record_selected_grasp(info, chosen.position, obj_pos, obj_quat)
    info.update(
        {
            "grasp_source": chosen.source,
            "grasp_type": chosen.grasp_type,
            "grasp_id": chosen.grasp_id,
            "execution_mode": chosen.execution_mode,
            "hand_side": chosen.hand_side,
            "part_tag": chosen.part_tag,
            "verified": bool(chosen.verified),
            "score": float(chosen.score),
        }
    )
    print(
        f"[sharpa_aff] selected {chosen.name} side={chosen.hand_side} mode={chosen.execution_mode} "
        f"verified={chosen.verified} score={chosen.score:.3f}",
        flush=True,
    )

    idx = sess.by_side[chosen.hand_side]
    arm = sess.arms[idx]
    robot = sess.robots[idx]
    posture = WholeBodyPosture(
        waist_grasp=init_posture.waist_grasp.copy(),
        lift_grasp=init_posture.lift_grasp.copy(),
        waist_lift=init_posture.waist_grasp.copy(),
        lift_up=np.array(
            [float(np.clip(init_posture.lift_grasp[0] + lift_raise, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))],
            dtype=np.float64,
        ),
        use_column_lift=True,
    )
    open_q = np.zeros(SHARPA_DOF, dtype=np.float64)

    def _track_peak(peak_now: float) -> float:
        f = xas.read_fingertip_forces(env, robot)
        return max(peak_now, float(np.max(f))) if f is not None else peak_now

    if chosen.execution_mode == "pinch_bridge":
        bridge = build_pinch_bridge_spec(chosen)
        arm.REACH = bridge.pinch_center_hand
        hover_w, pre_w, grip_w, _ = compute_dex_pre_grasp_waypoints(
            chosen, table_z=table_z, slide_dist=0.045, hover_dist=0.075, lift_dist=PINCH_ARM_LIFT
        )
        off_w = chosen.wrist_rotation.apply(bridge.pinch_center_hand)
        hover_p, pre_p, grip_p = hover_w + off_w, pre_w + off_w, grip_w + off_w

        # 1. Hover above pinch point while adapting waist/lift and opening to preshape
        yield from sess.move_arm(
            idx,
            hover_p,
            chosen.wrist_rotation,
            hand_q=bridge.preshape_qpos,
            waist=posture.waist_grasp,
            lift=posture.lift_grasp,
            steps=55,
        )
        # 2. Descend to pre-grasp and pinch point, then settle closed-loop IK directly on wrist pose
        yield from sess.move_arm(idx, pre_p, chosen.wrist_rotation, hand_q=bridge.preshape_qpos, steps=22)
        yield from sess.move_arm(idx, grip_p, chosen.wrist_rotation, hand_q=bridge.preshape_qpos, steps=26)
        arm.REACH = np.zeros(3, dtype=np.float64)
        yield from _settle_arm_closed_loop(sess, arm, grip_w, chosen.wrist_rotation, bridge.preshape_qpos, max_steps=35)
        grip_err = float(np.linalg.norm(arm.grasp_point() - grip_w))
        info["grip_err_m"] = round(grip_err, 4)
        print(f"[sharpa_aff] pinch grip_err={grip_err:.4f} m lift={posture.lift_grasp[0]:.3f}", flush=True)

        # 3. Close pinch starting from the verified/DR-adapted `bridge.target_qpos`, tightened strictly along the
        #    [target_qpos -> closed_qpos] FK manifold segment (preserves DR scale, zero thumb_IP sign inversion,
        #    never scissor-crosses past closed_qpos) + up to 2 gentle live tactile boost steps if contact is light.
        if use_tactile_gate:
            gate = yield from sess.close_with_tactile_gate(
                idx,
                "tripod_pinch",
                bridge.preshape_qpos,
                bridge.preshape_qpos,
                bridge.target_qpos,
                thumb_steps=1,
                finger_steps=28,
            )
            info["tactile_trigger"] = gate.trigger_reason
            info["peak_force_n"] = round(float(gate.peak_force_n), 3)
        else:
            kin = dex_aff.get_sharpa_kinematics()
            geom_p = kin.tripod_pinch_geometry()
            q_closed_side = kin.clip_qpos(
                dex_aff.RIGHT_JOINT_SIGNS * geom_p.closed_qpos if chosen.hand_side == "right" else geom_p.closed_qpos,
                side=chosen.hand_side,
                enforce_mcp_aa=True,
            )

            def _blend_toward_closed(q_base: np.ndarray, frac: float, curl: float) -> np.ndarray:
                f = float(np.clip(frac, 0.0, 0.85))
                q_out = q_base.copy()
                q_out[:13] = (1.0 - f) * q_base[:13] + f * q_closed_side[:13]
                for j_idx in (7, 8, 11, 12):
                    q_out[j_idx] += curl
                return kin.clip_qpos(q_out, side=chosen.hand_side, enforce_mcp_aa=True)

            if handover_giver_side is not None:
                init_frac = 0.28 if chosen.width >= 0.035 else 0.22
            else:
                init_frac = 0.22 if chosen.width >= 0.035 else 0.16
            q_firm = _blend_toward_closed(bridge.target_qpos, init_frac, 0.035)
            peak_f = 0.0
            for h_t in pbs.interp_hand(bridge.preshape_qpos, q_firm, 30):
                yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                peak_f = _track_peak(peak_f)
            # Live tactile boost: gentle manifold tightening when initial contact is light.
            # Handover Giver carries off-center cantilever torque, so require bilateral (thumb + finger) contact!
            cur_frac = init_frac
            cur_curl = 0.035
            for _boost_k in range(2):
                f_now = xas.read_fingertip_forces(env, robot)
                if f_now is None:
                    break
                f_th = float(f_now[0])
                f_opp = float(np.max(f_now[1:3]))
                peak_f = max(peak_f, float(np.max(f_now)))
                if handover_giver_side is not None:
                    if f_th >= 3.5 and f_opp >= 3.5:
                        break
                elif max(f_th, f_opp) >= 5.5 or (f_th >= 2.2 and f_opp >= 2.2):
                    break
                cur_frac = min(0.78, cur_frac + 0.22)
                cur_curl += 0.025
                q_boost = _blend_toward_closed(bridge.target_qpos, cur_frac, cur_curl)
                for h_t in pbs.interp_hand(sess.h[arm.grip_key], q_boost, 10):
                    yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                    peak_f = _track_peak(peak_f)
            info["tactile_trigger"] = "manifold_tactile_preload"
            info["peak_force_n"] = round(peak_f, 3)

        # 4. Settle and lift vertically via lift column (zero arm-IK wrist slip); top up with vertical arm lift
        #    if column hit real 0.418 m upper limit before achieving full lift_raise.
        yield from sess.hold_steps(8, loaded={arm.arm_key: True})
        col_dz = float(posture.lift_up[0] - posture.lift_grasp[0])
        yield from sess.hold_steps(
            max(36, int(math.ceil(max(col_dz, 0.01) / 0.0024))),
            waist=posture.waist_lift,
            lift=posture.lift_up,
            loaded={arm.arm_key: True},
        )
        rem_lift = float(lift_raise) - col_dz
        if rem_lift > 0.015:
            w_p_now, w_r_now = arm.pose()
            yield from sess.move_arm(
                idx,
                w_p_now + np.array([0.0, 0.0, rem_lift], dtype=np.float64),
                w_r_now,
                steps=max(16, int(math.ceil(rem_lift / 0.0025))),
                loaded=True,
            )
        if hold_after_lift > 0:
            yield from sess.hold_steps(hold_after_lift, loaded={arm.arm_key: True})
        cur_obj_pos, _, obj_half_h = _live_object_half_height(env, ext)
        wrist_pos_now, wrist_rot_now = arm.pose()
        out_sign = -1.0 if chosen.hand_side == "left" else 1.0
        return GraspExecContext(
            sess=sess,
            idx=idx,
            arm=arm,
            robot=robot,
            hand_side=chosen.hand_side,
            chosen=chosen,
            posture=posture,
            grip_rot=wrist_rot_now,
            open_q=open_q,
            preshape_q=bridge.preshape_qpos.copy(),
            is_top_down=(float(chosen.approach_dir[2]) < -0.5),
            palm_in=np.array([-out_sign, 0.0, 0.0], dtype=np.float64),
            wrist_from_obj=wrist_pos_now - cur_obj_pos,
            obj_half_h=obj_half_h,
            table_z=table_z,
            ext=np.asarray(ext, dtype=np.float64),
            mass=mass,
            start_obj_rot=start_obj_rot,
        )

    # Mode B: power_cylindrical / power_spherical / handle_hook staged 22-DoF trajectory
    hover_w, pre_w, grip_w, _ = compute_dex_pre_grasp_waypoints(
        chosen, table_z=table_z, slide_dist=0.055, hover_dist=0.11, lift_dist=lift_raise
    )
    q_pre = chosen.preshape_qpos
    q_tgt = chosen.target_qpos
    k_thumb = int(chosen.thumb_first_joints)
    q_thumb = q_pre.copy()
    if k_thumb > 0:
        q_thumb[:k_thumb] = q_tgt[:k_thumb]

    yield from sess.move_arm(
        idx,
        hover_w,
        chosen.wrist_rotation,
        hand_q=q_pre,
        waist=posture.waist_grasp,
        lift=posture.lift_grasp,
        steps=55,
    )
    yield from sess.move_arm(idx, pre_w, chosen.wrist_rotation, hand_q=q_pre, steps=24)
    yield from sess.move_arm(idx, grip_w, chosen.wrist_rotation, hand_q=q_pre, steps=26)
    yield from _settle_arm_closed_loop(sess, arm, grip_w, chosen.wrist_rotation, q_pre, max_steps=30)
    grip_err = float(np.linalg.norm(arm.grasp_point() - grip_w))
    info["grip_err_m"] = round(grip_err, 4)
    print(f"[sharpa_aff] power grip_err={grip_err:.4f} m lift={posture.lift_grasp[0]:.3f}", flush=True)

    gate_prim = "power_wrap"
    if use_tactile_gate:
        thumb_steps = 14 if k_thumb > 0 else 1
        gate = yield from sess.close_with_tactile_gate(
            idx,
            gate_prim,
            q_pre,
            q_thumb,
            q_tgt,
            thumb_steps=thumb_steps,
            finger_steps=28,
        )
        info["tactile_trigger"] = gate.trigger_reason
        info["peak_force_n"] = round(float(gate.peak_force_n), 3)
    else:
        kin = dex_aff.get_sharpa_kinematics()
        q_firm = _tighten_power_qpos(q_pre, q_tgt, q_tgt, 0.08, chosen.hand_side, kin)
        q_thumb_firm = q_pre.copy()
        if k_thumb > 0:
            q_thumb_firm[:k_thumb] = q_firm[:k_thumb]
        peak_f = 0.0
        if k_thumb > 0:
            for h_t in pbs.interp_hand(q_pre, q_thumb_firm, 14):
                yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                peak_f = _track_peak(peak_f)
        for h_t in pbs.interp_hand(q_thumb_firm, q_firm, 28):
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
            peak_f = _track_peak(peak_f)
        for _boost_k in range(2):
            f_now = xas.read_fingertip_forces(env, robot)
            if f_now is None:
                break
            f_th = float(f_now[0])
            f_opp = float(np.max(f_now[1:]))
            peak_f = max(peak_f, float(np.max(f_now)))
            if f_th >= 2.0 and f_opp >= 2.0:
                break
            q_next = _tighten_power_qpos(q_pre, sess.h[arm.grip_key], q_tgt, 0.08, chosen.hand_side, kin)
            for h_t in pbs.interp_hand(sess.h[arm.grip_key], q_next, 10):
                yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                peak_f = _track_peak(peak_f)
        info["tactile_trigger"] = "directional_power_preload"
        info["peak_force_n"] = round(peak_f, 3)

    yield from sess.hold_steps(8, loaded={arm.arm_key: True})
    col_dz = float(posture.lift_up[0] - posture.lift_grasp[0])
    yield from sess.hold_steps(
        max(36, int(math.ceil(max(col_dz, 0.01) / 0.0024))),
        waist=posture.waist_lift,
        lift=posture.lift_up,
        loaded={arm.arm_key: True},
    )
    rem_lift = float(lift_raise) - col_dz
    if rem_lift > 0.015:
        w_p_now, w_r_now = arm.pose()
        yield from sess.move_arm(
            idx,
            w_p_now + np.array([0.0, 0.0, rem_lift], dtype=np.float64),
            w_r_now,
            steps=max(16, int(math.ceil(rem_lift / 0.0025))),
            loaded=True,
        )
    if hold_after_lift > 0:
        yield from sess.hold_steps(hold_after_lift, loaded={arm.arm_key: True})
    cur_obj_pos, _, obj_half_h = _live_object_half_height(env, ext)
    wrist_pos_now, wrist_rot_now = arm.pose()
    app_xy = np.array([float(chosen.approach_dir[0]), float(chosen.approach_dir[1]), 0.0], dtype=np.float64)
    app_n = float(np.linalg.norm(app_xy))
    out_sign = -1.0 if chosen.hand_side == "left" else 1.0
    palm_in = (app_xy / app_n) if app_n > 1e-3 else np.array([-out_sign, 0.0, 0.0], dtype=np.float64)
    return GraspExecContext(
        sess=sess,
        idx=idx,
        arm=arm,
        robot=robot,
        hand_side=chosen.hand_side,
        chosen=chosen,
        posture=posture,
        grip_rot=wrist_rot_now,
        open_q=open_q,
        preshape_q=q_pre.copy(),
        is_top_down=(float(chosen.approach_dir[2]) < -0.5),
        palm_in=palm_in,
        wrist_from_obj=wrist_pos_now - cur_obj_pos,
        obj_half_h=obj_half_h,
        table_z=table_z,
        ext=np.asarray(ext, dtype=np.float64),
        mass=mass,
        start_obj_rot=start_obj_rot,
    )


def pick_anything_sharpa_affordance_actions(
    env: Any,
    *,
    affordance_map: Mapping[str, dict[str, Any] | str | Path] | None = None,
    affordance_dir: str | Path | None = None,
    verified_only: bool = False,
    part_tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
    prefer_tags: Sequence[str] | Mapping[str, float] | None = None,
    grasp_types: Sequence[str] | None = None,
    use_tactile_gate: bool = False,
    info_out: dict[str, Any] | None = None,
):
    """Yield 61D wholebody Sharpa Wave actions for `g1d_pick_anything` using `affordance.json`."""
    yield from _grasp_and_lift_sharpa_affordance(
        env,
        affordance_map=affordance_map,
        affordance_dir=affordance_dir,
        verified_only=verified_only,
        part_tags=part_tags,
        exclude_tags=exclude_tags,
        prefer_tags=prefer_tags,
        grasp_types=grasp_types,
        use_tactile_gate=use_tactile_gate,
        hold_after_lift=35,
        info_out=info_out,
    )


def _yaw_of_rot(rot: Rotation) -> float:
    """World Z yaw angle (rad) of `rot`'s local +X axis projected onto XY."""
    m = rot.as_matrix()
    return float(math.atan2(m[1, 0], m[0, 0]))


def compute_carry_waist_yaw(
    hand_side: str,
    target_x: float,
    cur_waist_yaw: float,
    *,
    rec_geom: Mapping[str, Any] | None = None,
    obj_size: Sequence[float] | None = None,
    rel_yaw_now: float = 0.0,
    max_yaw: float = 0.55,
) -> float:
    """Compute torso waist yaw turning `hand_side`'s shoulder comfortably over `target_x`.

    Robot faces +Y: +yaw rotates torso left (-X), -yaw rotates right (+X). When `rec_geom` and
    `obj_size` are given, picks the largest fraction of the ideal turn that keeps the rotated
    object footprint valid inside the receptacle (`place_anything.spots`).
    """
    from scripts.objects import place_anything as pa

    shoulder_x = -0.14 if hand_side == "left" else 0.14
    ideal = float(np.clip(-(float(target_x) - shoulder_x) / 0.42, -max_yaw, max_yaw))
    if rec_geom is None or obj_size is None:
        return ideal
    for frac in (1.0, 0.75, 0.50, 0.25, 0.0):
        cand = float(cur_waist_yaw) + frac * (ideal - float(cur_waist_yaw))
        dyaw = cand - float(cur_waist_yaw)
        if pa.spots(rec_geom, obj_size, rel_yaw_now + dyaw) is not None:
            return cand
    return ideal


def _center_biased_spot(
    rec_geom: Mapping[str, Any],
    obj_size: Sequence[float],
    rel_yaw: float,
    toward: Sequence[float],
    kind: str,
    *,
    edge_pull: float | None = None,
) -> list[float]:
    """Return an allowed receptacle-local XY spot biased toward center to avoid edge roll-offs & rim hits."""
    from scripts.objects import place_anything as pa

    edge_spot = pa.spot_toward(rec_geom, obj_size, rel_yaw, toward)
    center = [float(rec_geom["region"]["center"][0]), float(rec_geom["region"]["center"][1])]
    # Container drops need strong centering over the opening; supports benefit from interior anti-roll-off margin.
    pull = (0.20 if kind == "container" else 0.35) if edge_pull is None else float(np.clip(edge_pull, 0.0, 1.0))
    return [center[0] + pull * (float(edge_spot[0]) - center[0]), center[1] + pull * (float(edge_spot[1]) - center[1])]


def _receptacle_placement_target(
    env: Any,
    kind: str,
    obj_half_h: float,
    *,
    obj_size: Sequence[float] | None = None,
    from_pos: Sequence[float] | None = None,
    obj_rot: Rotation | None = None,
    extra_yaw: float = 0.0,
) -> tuple[np.ndarray, float, float, Mapping[str, Any], np.ndarray, Rotation]:
    """Compute desired world object-center placement pose `(x, y, z)`, hover_z, base_z, and receptacle pose."""
    from scripts.g1d import scripted_demo as sd
    from scripts.objects import place_anything as pa

    lm = env.scene_manager.layout_manager
    entries = env.entries(0)
    rec_geom = entries[pa.LABEL]["receptacle"]
    pos_raw, quat_raw = lm.get_instance_pose(0, label=pa.LABEL)
    pos = sd.as_np(pos_raw).reshape(3)
    rot = sd.from_wxyz(sd.as_np(quat_raw))
    if obj_size is not None and from_pos is not None and obj_rot is not None:
        rel_yaw = _yaw_of_rot(obj_rot) - _yaw_of_rot(rot) + float(extra_yaw)
        toward = rot.inv().apply(np.asarray(from_pos, dtype=np.float64).reshape(3) - pos)[:2]
        spot = _center_biased_spot(rec_geom, obj_size, rel_yaw, toward, kind)
        center_local = np.array([float(spot[0]), float(spot[1]), 0.0], dtype=np.float64)
    else:
        center_local = np.array([float(rec_geom["region"]["center"][0]), float(rec_geom["region"]["center"][1]), 0.0])
    xy = (pos + rot.apply(center_local))[:2]
    floor_z = float(pos[2] + rec_geom["floor"])
    rim_z = float(pos[2] + rec_geom["rim"])
    top_z = float(pos[2] + rec_geom["top"])
    base_z = float(pos[2] + rec_geom.get("bottom", 0.0))
    if kind == "container":
        # Position object bottom cleanly above rim (6 mm clearance) centered over opening so release drops inside.
        target_obj_z = rim_z + obj_half_h + 0.006
        hover_obj_z = max(top_z + obj_half_h + 0.09, target_obj_z + 0.08)
    else:
        # Set object bottom gently 4 mm above support face to avoid bounce or tipping on release.
        target_obj_z = floor_z + obj_half_h + 0.004
        hover_obj_z = max(top_z + obj_half_h + 0.09, target_obj_z + 0.08)
    return (
        np.array([float(xy[0]), float(xy[1]), float(target_obj_z)], dtype=np.float64),
        float(hover_obj_z),
        base_z,
        rec_geom,
        pos,
        rot,
    )


def _choose_reachable_carry_pose(
    arm: Any,
    cur_lift: float,
    cur_rot: Rotation,
    wrist_from_obj: np.ndarray,
    cur_obj_pos: np.ndarray,
    cur_obj_rot: Rotation,
    obj_size: Sequence[float],
    rec_geom: Mapping[str, Any],
    rec_pos: np.ndarray,
    rec_rot: Rotation,
    target_obj_z: float,
    hover_wrist_z: float,
    *,
    kind: str = "support",
    center_bias: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Rotation, float]:
    """Search pure-Z carry yaw offsets (0 deg tilt!) for an IK-verified `(target_xy, wrist_hover, wrist_place, rot)`.

    When `center_bias=True` (Place / Put-In), tries center-biased interior spots first (preventing roll-offs and
    container rim bounces), falling back to near-edge `spot_toward` only if the interior spot is IK-unreachable.
    When `center_bias=False` (Handover end-held carry), preserves nearest `spot_toward` to minimize cantilever reach.
    """
    from scripts.g1d import scripted_demo as sd
    from scripts.objects import place_anything as pa

    rel_yaw0 = _yaw_of_rot(cur_obj_rot) - _yaw_of_rot(rec_rot)
    toward = rec_rot.inv().apply(cur_obj_pos - rec_pos)[:2]

    orig_reach = arm.REACH
    arm.REACH = np.zeros(3, dtype=np.float64)
    try:
        reach = sd.Reach(arm)
    except Exception:
        spot0 = (
            _center_biased_spot(rec_geom, obj_size, rel_yaw0, toward, kind)
            if center_bias
            else pa.spot_toward(rec_geom, obj_size, rel_yaw0, toward)
        )
        xy0 = (rec_pos + rec_rot.apply([spot0[0], spot0[1], 0.0]))[:2]
        wp0 = np.array([xy0[0] + wrist_from_obj[0], xy0[1] + wrist_from_obj[1], target_obj_z + wrist_from_obj[2]])
        wh0 = np.array([wp0[0], wp0[1], hover_wrist_z])
        return xy0, wh0, wp0, cur_rot, 0.0
    finally:
        arm.REACH = orig_reach

    q_now = arm.q()
    base_hover = reach.base.copy()
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray, Rotation, float] | None = None
    if not center_bias:
        pull_schedule: tuple[float, ...] = (1.0,)
    else:
        pull_schedule = (0.15, 0.55, 1.0) if kind == "container" else (0.30, 0.65, 1.0)

    for edge_pull in pull_schedule:
        for dy_deg in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 90.0, -90.0):
            dy_rad = math.radians(dy_deg)
            fits_rec = pa.spots(rec_geom, obj_size, rel_yaw0 + dy_rad) is not None
            spot = _center_biased_spot(rec_geom, obj_size, rel_yaw0 + dy_rad, toward, kind, edge_pull=edge_pull)
            xy = (rec_pos + rec_rot.apply([spot[0], spot[1], 0.0]))[:2]
            rz = Rotation.from_euler("z", dy_rad)
            cand_rot = rz * cur_rot
            wfo = rz.apply(wrist_from_obj)
            wh = np.array([float(xy[0] + wfo[0]), float(xy[1] + wfo[1]), float(hover_wrist_z)], dtype=np.float64)
            wp = np.array(
                [float(xy[0] + wfo[0]), float(xy[1] + wfo[1]), float(target_obj_z + wfo[2])], dtype=np.float64
            )

            reach.base = base_hover
            q_h, pe_h, re_h = reach.solve(wh, cand_rot, q_now, iters=120)

            col_drop = min(max(0.0, float(hover_wrist_z - wp[2])), max(0.0, float(cur_lift) - float(LIFT_LIMITS[0, 0])))
            base_place = base_hover.copy()
            base_place[2, 3] -= col_drop
            reach.base = base_place
            _, pe_p, re_p = reach.solve(wp, cand_rot, q_h, iters=120)

            ok = pe_h <= 0.014 and re_h <= 14.0 and pe_p <= 0.014 and re_p <= 14.0
            if ok and fits_rec:
                return xy, wh, wp, cand_rot, dy_deg
            cost = (
                (0.0 if fits_rec else 0.5)
                + 0.02 * edge_pull
                + pe_h
                + pe_p
                + 0.002 * (re_h + re_p)
                + 0.0005 * abs(dy_deg)
            )
            if best is None or cost < best[0]:
                best = (cost, xy, wh, wp, cand_rot, dy_deg)

    assert best is not None
    _, xy, wh, wp, cand_rot, dy_deg = best
    return xy, wh, wp, cand_rot, dy_deg


def _level_held_long_axis(
    env: Any,
    sess: Any,
    idx: int,
    arm: Any,
    ext: np.ndarray,
    side: str,
    carry_rot: Rotation,
    *,
    max_passes: int = 3,
):
    """Smoothly level an off-center-held elongated bar/plate toward horizontal with IK-checked wrist shifts."""
    from scripts.g1d import scripted_demo as sd

    long_idx = int(np.argmax(ext))
    side_sign = -1.0 if side == "left" else 1.0
    try:
        lvl_reach = sd.Reach(arm)
    except Exception:
        lvl_reach = None
    shifts = (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.03]),
        np.array([0.0, 0.0, -0.02]),
        np.array([-0.03 * side_sign, 0.03, 0.02]),
        np.array([0.0, 0.04, 0.03]),
    )
    max_sag_deg = 60.0 if float(np.min(ext)) < 0.025 else 82.0
    for _lvl_pass in range(max_passes):
        _, now_obj_rot, _ = _live_object_half_height(env, ext)
        rm = now_obj_rot.as_matrix()
        u_long = rm[:, long_idx]
        off_rad = math.asin(float(np.clip(u_long[2], -1.0, 1.0)))
        if not (math.radians(3.0) < abs(off_rad) <= math.radians(max_sag_deg)):
            break
        horiz_dir = np.array([float(u_long[0]), float(u_long[1]), 0.0], dtype=np.float64)
        hn = float(np.linalg.norm(horiz_dir))
        if hn <= 1e-4:
            break
        level_axis = np.cross(horiz_dir / hn, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        level_axis /= max(float(np.linalg.norm(level_axis)), 1e-9)
        base_ang = min(abs(off_rad), math.radians(38.0))
        cur_w_p, cur_w_r = arm.pose()
        chosen: tuple[np.ndarray, Rotation] | None = None
        for frac in (1.0, 0.75, 0.5, 0.3):
            turn_ang = base_ang * frac
            r_plus = Rotation.from_rotvec(level_axis * turn_ang)
            r_minus = Rotation.from_rotvec(-level_axis * turn_ang)
            r_level = r_plus if abs(float(r_plus.apply(u_long)[2])) < abs(float(r_minus.apply(u_long)[2])) else r_minus
            cand_rot = r_level * cur_w_r
            if lvl_reach is None:
                chosen = (cur_w_p, cand_rot)
                break
            for sh in shifts:
                cand_p = cur_w_p + sh
                _, pe_l, re_l = lvl_reach.solve(cand_p, cand_rot, arm.q(), iters=90)
                if pe_l <= 0.024 and re_l <= 22.0:
                    chosen = (cand_p, cand_rot)
                    break
            if chosen is not None:
                break
        if chosen is None:
            break
        tgt_p, carry_rot = chosen
        yield from sess.move_arm(idx, tgt_p, carry_rot, steps=16, loaded=True)
    return carry_rot


def _level_held_to_start_up(
    env: Any,
    sess: Any,
    idx: int,
    arm: Any,
    ext: np.ndarray,
    side: str,
    start_obj_rot: Rotation,
    carry_rot: Rotation,
    *,
    max_passes: int = 2,
):
    """Smoothly re-align a tilted held object's +Z axis toward its initial upright +Z axis before support placement."""
    from scripts.g1d import scripted_demo as sd

    ref_up = start_obj_rot.apply(np.array([0.0, 0.0, 1.0], dtype=np.float64))
    ref_up /= max(float(np.linalg.norm(ref_up)), 1e-9)
    side_sign = -1.0 if side == "left" else 1.0
    try:
        lvl_reach = sd.Reach(arm)
    except Exception:
        lvl_reach = None
    shifts = (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.025]),
        np.array([0.0, 0.0, -0.015]),
        np.array([-0.025 * side_sign, 0.025, 0.015]),
    )
    for _lvl_pass in range(max_passes):
        _, now_obj_rot, _ = _live_object_half_height(env, ext)
        cur_up = now_obj_rot.apply(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        cur_up /= max(float(np.linalg.norm(cur_up)), 1e-9)
        dot_u = float(np.clip(np.dot(cur_up, ref_up), -1.0, 1.0))
        tilt_rad = math.acos(dot_u)
        if not (math.radians(5.0) < tilt_rad <= math.radians(75.0)):
            break
        axis = np.cross(cur_up, ref_up)
        an = float(np.linalg.norm(axis))
        if an <= 1e-4:
            break
        axis /= an
        base_ang = min(tilt_rad, math.radians(38.0))
        cur_w_p, cur_w_r = arm.pose()
        chosen: tuple[np.ndarray, Rotation] | None = None
        for frac in (1.0, 0.75, 0.5, 0.3):
            r_level = Rotation.from_rotvec(axis * (base_ang * frac))
            cand_rot = r_level * cur_w_r
            if lvl_reach is None:
                chosen = (cur_w_p, cand_rot)
                break
            for sh in shifts:
                cand_p = cur_w_p + sh
                _, pe_l, re_l = lvl_reach.solve(cand_p, cand_rot, arm.q(), iters=90)
                if pe_l <= 0.022 and re_l <= 20.0:
                    chosen = (cand_p, cand_rot)
                    break
            if chosen is not None:
                break
        if chosen is None:
            break
        tgt_p, carry_rot = chosen
        yield from sess.move_arm(idx, tgt_p, carry_rot, steps=16, loaded=True)
    return carry_rot


def _carry_place_and_release(
    env: Any,
    sess: Any,
    idx: int,
    arm: Any,
    grip_rot: Rotation,
    wrist_from_obj: np.ndarray,
    obj_half_h: float,
    kind: str,
    preshape_q: np.ndarray,
    open_q: np.ndarray,
    is_top_down: bool,
    palm_in: np.ndarray,
    *,
    hand_side: str | None = None,
    obj_ext: Sequence[float] | None = None,
    table_z: float | None = None,
    check_lifted: bool = True,
    level_long_axis: bool = False,
    start_obj_rot: Rotation | None = None,
):
    """Carry held object via ergonomic waist-yaw + IK-verified wrist pose, column-descend, release, and retreat."""
    from scripts.dexhands import pour_beans_sharpa as pbs

    arm.REACH = np.zeros(3, dtype=np.float64)
    side = hand_side or ("left" if arm.arm_key.startswith("left") else "right")
    ext = (
        np.asarray(obj_ext, dtype=np.float64).reshape(3)
        if obj_ext is not None
        else np.array([0.05, 0.05, max(0.02, 2.0 * obj_half_h)], dtype=np.float64)
    )
    min_half_h = 0.5 * float(np.min(ext))

    # 0. Read live object pose and initial receptacle spot_toward target
    cur_obj_pos, cur_obj_rot, live_half_h = _live_object_half_height(env, ext)
    if check_lifted and table_z is not None and float(cur_obj_pos[2]) < float(table_z) + min_half_h + 0.015:
        print("[sharpa_aff] object not lifted before carry; aborting carry cleanly", flush=True)
        return
    target_obj_pos, hover_obj_z, _, rec_geom, rec_pos, rec_rot = _receptacle_placement_target(
        env, kind, live_half_h, obj_size=ext, from_pos=cur_obj_pos, obj_rot=cur_obj_rot
    )

    # 1. Turn waist_yaw TOWARD the receptacle with FROZEN arm joints (brings shoulder over cross-midline receptacles!)
    rel_yaw_now = _yaw_of_rot(cur_obj_rot) - _yaw_of_rot(rec_rot)
    carry_yaw = compute_carry_waist_yaw(
        side,
        float(target_obj_pos[0]),
        float(sess.cur_waist[0]),
        rec_geom=rec_geom,
        obj_size=ext,
        rel_yaw_now=rel_yaw_now,
    )
    dyaw = abs(carry_yaw - float(sess.cur_waist[0]))
    if dyaw > 0.015:
        carry_waist = np.array([carry_yaw, float(sess.cur_waist[1])], dtype=np.float64)
        waist_steps = max(18, int(math.ceil(dyaw / 0.014)))
        yield from sess.hold_steps(waist_steps, waist=carry_waist, loaded={arm.arm_key: True})

    # 2. Re-read LIVE wrist/object pose AFTER waist rotation (exact post-turn world offset & orientation!)
    cur_wrist, cur_rot = arm.pose()
    cur_obj_pos, cur_obj_rot, live_half_h = _live_object_half_height(env, ext)
    live_wfo = cur_wrist - cur_obj_pos
    target_obj_pos, hover_obj_z, _, rec_geom, rec_pos, rec_rot = _receptacle_placement_target(
        env, kind, live_half_h, obj_size=ext, from_pos=cur_obj_pos, obj_rot=cur_obj_rot
    )

    # 3. Raise lift column if needed so object clears hover_obj_z before horizontal motion
    carry_z = max(float(cur_wrist[2]), float(target_obj_pos[2] + live_wfo[2]) + 0.09, hover_obj_z + float(live_wfo[2]))
    dz_up = carry_z - float(cur_wrist[2])
    if dz_up > 0.01:
        lift_high = np.array(
            [float(np.clip(sess.cur_lift[0] + dz_up, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=np.float64
        )
        yield from sess.hold_steps(max(20, int(math.ceil(dz_up / 0.003))), lift=lift_high, loaded={arm.arm_key: True})
        cur_wrist, cur_rot = arm.pose()
        cur_obj_pos, cur_obj_rot, live_half_h = _live_object_half_height(env, ext)
        live_wfo = cur_wrist - cur_obj_pos

    # 4. Choose IK-verified carry yaw around world +Z (0 deg tilt change!) & center-biased target
    hover_now_z = max(float(cur_wrist[2]), float(target_obj_pos[2] + live_wfo[2]) + 0.08)
    target_xy, wrist_hover, wrist_place, carry_rot, chosen_dy = _choose_reachable_carry_pose(
        arm,
        float(sess.cur_lift[0]),
        cur_rot,
        live_wfo,
        cur_obj_pos,
        cur_obj_rot,
        ext,
        rec_geom,
        rec_pos,
        rec_rot,
        float(target_obj_pos[2]),
        hover_now_z,
        kind=kind,
        center_bias=(not level_long_axis),
    )
    print(
        f"[sharpa_aff] carry side={side} waist_yaw={carry_yaw:.2f} dy_rot={chosen_dy:.0f}deg "
        f"tgt_xy=[{target_xy[0]:.3f},{target_xy[1]:.3f}]",
        flush=True,
    )

    # 5. Gentle horizontal carry at constant wrist Z with FROZEN waist/lift + smooth closed-loop settle
    carry_dist = float(np.linalg.norm(wrist_hover - cur_wrist))
    carry_n = max(50, int(math.ceil(carry_dist / 0.0038)))
    yield from sess.move_arm(idx, wrist_hover, carry_rot, steps=carry_n, loaded=True)
    yield from _settle_arm_closed_loop(
        sess, arm, wrist_hover, carry_rot, sess.h[arm.grip_key].copy(), max_steps=18, loaded=True, smooth=True
    )
    yield from sess.hold_steps(6, loaded={arm.arm_key: True})

    # 6. Live XY precision correction right above the receptacle (eliminates any lift/carry in-hand shift!)
    now_obj_pos, now_obj_rot, live_half_h = _live_object_half_height(env, ext)
    if check_lifted and table_z is not None and float(now_obj_pos[2]) < float(table_z) + min_half_h + 0.015:
        print("[sharpa_aff] object slipped before descent; skipping release", flush=True)
        return
    if level_long_axis:
        carry_rot = yield from _level_held_long_axis(env, sess, idx, arm, ext, side, carry_rot, max_passes=3)
        now_obj_pos, _, live_half_h = _live_object_half_height(env, ext)
    elif kind == "support" and start_obj_rot is not None:
        carry_rot = yield from _level_held_to_start_up(
            env, sess, idx, arm, ext, side, start_obj_rot, carry_rot, max_passes=2
        )
        now_obj_pos, _, live_half_h = _live_object_half_height(env, ext)
    xy_err = target_xy - now_obj_pos[:2]
    xy_norm = float(np.linalg.norm(xy_err))
    if 0.005 < xy_norm <= 0.140:
        fix_w = arm.pose()[0] + np.array([float(xy_err[0]), float(xy_err[1]), 0.0], dtype=np.float64)
        yield from sess.move_arm(idx, fix_w, carry_rot, steps=max(16, int(math.ceil(xy_norm / 0.0025))), loaded=True)
        yield from _settle_arm_closed_loop(
            sess, arm, fix_w, carry_rot, sess.h[arm.grip_key].copy(), max_steps=12, loaded=True, smooth=True
        )

    # Re-read exact live height right above receptacle before descending
    now_wrist, now_rot = arm.pose()
    now_obj_pos, _, live_half_h = _live_object_half_height(env, ext)
    live_z_off = float(now_wrist[2] - now_obj_pos[2])
    floor_z = float(rec_pos[2] + rec_geom["floor"])
    rim_z = float(rec_pos[2] + rec_geom["rim"])
    final_obj_z = (rim_z + live_half_h + 0.006) if kind == "container" else (floor_z + live_half_h + 0.004)
    wrist_place_live = np.array([float(now_wrist[0]), float(now_wrist[1]), final_obj_z + live_z_off], dtype=np.float64)

    # 7. Pure-vertical lift-column descent first (exact mirror of column lift: zero arm-IK tilt/jitter!)
    dz_down = float(now_wrist[2]) - float(wrist_place_live[2])
    if dz_down > 0.005:
        cur_l = float(sess.cur_lift[0])
        col_drop = min(dz_down, max(0.0, cur_l - float(LIFT_LIMITS[0, 0])))
        if col_drop > 0.005:
            lift_down = np.array([cur_l - col_drop], dtype=np.float64)
            col_steps = max(24, int(math.ceil(col_drop / 0.0025)))
            yield from sess.hold_steps(col_steps, lift=lift_down, loaded={arm.arm_key: True})
        rem_dz = float(arm.pose()[0][2]) - float(wrist_place_live[2])
        if rem_dz > 0.006:
            # Small residual arm-only vertical descent with frozen torso
            cur_xy = arm.pose()[0][:2]
            arm_target = np.array([float(cur_xy[0]), float(cur_xy[1]), float(wrist_place_live[2])], dtype=np.float64)
            yield from sess.move_arm(
                idx, arm_target, now_rot, steps=max(24, int(math.ceil(rem_dz / 0.0028))), loaded=True
            )
            yield from _settle_arm_closed_loop(
                sess, arm, arm_target, now_rot, sess.h[arm.grip_key].copy(), max_steps=14, loaded=True, smooth=True
            )
    # 7.5. Touchdown verification: if wrist/arm hit joint limits leaving object > 1.2 cm above surface,
    #      lower smoothly via remaining lift column or forward waist_pitch before opening fingers!
    for _td_try in range(2):
        td_obj_pos, _, td_half_h = _live_object_half_height(env, ext)
        td_target_z = (rim_z + td_half_h + 0.006) if kind == "container" else (floor_z + td_half_h + 0.004)
        still_high = float(td_obj_pos[2]) - td_target_z
        if still_high <= 0.012:
            break
        cur_l = float(sess.cur_lift[0])
        extra_col = min(still_high, max(0.0, cur_l - float(LIFT_LIMITS[0, 0])))
        if extra_col > 0.005:
            lift_down = np.array([cur_l - extra_col], dtype=np.float64)
            yield from sess.hold_steps(
                max(16, int(math.ceil(extra_col / 0.0025))), lift=lift_down, loaded={arm.arm_key: True}
            )
            continue
        cur_wp = float(sess.cur_waist[1])
        wp_room = float(WAIST_LIMITS[1, 1]) - cur_wp
        if wp_room > 0.02:
            d_pitch = min(still_high / 0.30, 0.28, wp_room)
            new_waist = np.array([float(sess.cur_waist[0]), cur_wp + d_pitch], dtype=np.float64)
            yield from sess.hold_steps(
                max(18, int(math.ceil(d_pitch / 0.012))), waist=new_waist, loaded={arm.arm_key: True}
            )
            # Re-center XY over target_xy after torso lean
            td_obj2, _, td_half_h2 = _live_object_half_height(env, ext)
            xy_fix = target_xy - td_obj2[:2]
            if float(np.linalg.norm(xy_fix)) > 0.008:
                w_p2, w_r2 = arm.pose()
                td_target_z2 = (rim_z + td_half_h2 + 0.006) if kind == "container" else (floor_z + td_half_h2 + 0.004)
                dz_fix = max(-0.04, min(0.02, td_target_z2 - float(td_obj2[2])))
                w_tgt2 = w_p2 + np.array([float(xy_fix[0]), float(xy_fix[1]), dz_fix], dtype=np.float64)
                yield from sess.move_arm(idx, w_tgt2, w_r2, steps=18, loaded=True)
            continue
        break
    yield from sess.hold_steps(8, loaded={arm.arm_key: True})

    # 8. Slow symmetric finger release: for top-down grasps (pinch / overhead wrap), open ONLY to preshape_q
    #    while down at the object, retreat vertically clear FIRST (prevents straightening fingers from sweeping
    #    round bottles/corn off the support!), THEN open fully to open_q (openness == 1.0 >= 0.6) once clear.
    cur_h = sess.h[arm.grip_key].copy()
    for h_t in pbs.interp_hand(cur_h, preshape_q, 20):
        yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False})

    # 9. Clean retreat: pure vertical column lift for top-down grasps (zero sideways sweep), topping up with a
    #    vertical arm retreat if the column is near its 0.418 m upper limit before straightening fingers to open_q.
    if is_top_down:
        cur_l_ret = float(sess.cur_lift[0])
        lift_clear = np.array(
            [float(np.clip(cur_l_ret + 0.12, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=np.float64
        )
        col_clear = float(lift_clear[0]) - cur_l_ret
        if col_clear > 0.005:
            yield from sess.hold_steps(
                max(24, int(math.ceil(col_clear / 0.0024))), lift=lift_clear, loaded={arm.arm_key: False}
            )
        rem_clear = 0.11 - col_clear
        if rem_clear > 0.015:
            w_p_ret, w_r_ret = arm.pose()
            yield from sess.move_arm(
                idx,
                w_p_ret + np.array([0.0, 0.0, rem_clear], dtype=np.float64),
                w_r_ret,
                hand_q=preshape_q,
                steps=max(16, int(math.ceil(rem_clear / 0.003))),
                loaded=False,
            )
        for h_t in pbs.interp_hand(preshape_q, open_q, 14):
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False})
    else:
        for h_t in pbs.interp_hand(preshape_q, open_q, 16):
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False})
        retreat_back = arm.pose()[0] - 0.065 * palm_in
        yield from sess.move_arm(idx, retreat_back, now_rot, hand_q=open_q, steps=22, loaded=False)
        lift_clear = np.array(
            [float(np.clip(sess.cur_lift[0] + 0.12, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=np.float64
        )
        yield from sess.hold_steps(24, lift=lift_clear, loaded={arm.arm_key: False})
    # 10. Hold clear for the full HOLD=30 frame acceptance window; if target is still gently rolling/settling,
    #     extend smoothly up to +60 frames until settled so `moving` never rejects an otherwise placed object.
    yield from sess.hold_steps(36, loaded={arm.arm_key: False})
    prev_settle_p, _, _ = _live_object_half_height(env, ext)
    stable_chunks = 0
    for _settle_chunk in range(10):
        yield from sess.hold_steps(6, loaded={arm.arm_key: False})
        cur_settle_p, _, _ = _live_object_half_height(env, ext)
        chunk_speed = float(np.linalg.norm(cur_settle_p - prev_settle_p)) * (30.0 / 6.0)
        prev_settle_p = cur_settle_p
        if chunk_speed < 0.015:
            stable_chunks += 1
            if stable_chunks >= 2:
                break
        else:
            stable_chunks = 0


def place_anything_sharpa_affordance_actions(
    env: Any,
    *,
    kind: str = "support",
    affordance_map: Mapping[str, dict[str, Any] | str | Path] | None = None,
    affordance_dir: str | Path | None = None,
    verified_only: bool = False,
    part_tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
    prefer_tags: Sequence[str] | Mapping[str, float] | None = None,
    grasp_types: Sequence[str] | None = None,
    use_tactile_gate: bool = False,
    info_out: dict[str, Any] | None = None,
):
    """Yield 61D wholebody Sharpa Wave actions for `g1d_place_anything` or `g1d_put_anything_in`."""
    ctx = yield from _grasp_and_lift_sharpa_affordance(
        env,
        affordance_map=affordance_map,
        affordance_dir=affordance_dir,
        verified_only=verified_only,
        part_tags=part_tags,
        exclude_tags=exclude_tags,
        prefer_tags=prefer_tags,
        grasp_types=grasp_types,
        use_tactile_gate=use_tactile_gate,
        hold_after_lift=0,
        info_out=info_out,
    )
    yield from _carry_place_and_release(
        env,
        ctx.sess,
        ctx.idx,
        ctx.arm,
        ctx.grip_rot,
        ctx.wrist_from_obj,
        ctx.obj_half_h,
        kind,
        ctx.preshape_q,
        ctx.open_q,
        ctx.is_top_down,
        ctx.palm_in,
        hand_side=ctx.hand_side,
        obj_ext=ctx.ext,
        table_z=ctx.table_z,
        start_obj_rot=ctx.start_obj_rot,
    )


def put_anything_in_sharpa_affordance_actions(
    env: Any,
    *,
    affordance_map: Mapping[str, dict[str, Any] | str | Path] | None = None,
    affordance_dir: str | Path | None = None,
    verified_only: bool = False,
    part_tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
    prefer_tags: Sequence[str] | Mapping[str, float] | None = None,
    grasp_types: Sequence[str] | None = None,
    use_tactile_gate: bool = False,
    info_out: dict[str, Any] | None = None,
):
    """Yield 61D wholebody Sharpa Wave actions for `g1d_put_anything_in` (container) via Route A affordance grasp."""
    yield from place_anything_sharpa_affordance_actions(
        env,
        kind="container",
        affordance_map=affordance_map,
        affordance_dir=affordance_dir,
        verified_only=verified_only,
        part_tags=part_tags,
        exclude_tags=exclude_tags,
        prefer_tags=prefer_tags,
        grasp_types=grasp_types,
        use_tactile_gate=use_tactile_gate,
        info_out=info_out,
    )


@dataclass(frozen=True)
class HandoverTakerPlan:
    """Collision-checked Sharpa Wave grasp planned for the handover taker arm."""

    wrist_pos: np.ndarray
    wrist_rot: Rotation
    approach_dir: np.ndarray
    preshape_q: np.ndarray
    target_q: np.ndarray
    width: float
    min_gap: float
    is_top_down: bool
    mode: str
    grasp_type: str = "tripod_pinch"
    thumb_first_joints: int = 0


def _taker_pinch_qpos(
    width_m: float,
    taker_side: str,
    kin: dex_aff.SharpaWaveKinematics,
    *,
    quad: bool = False,
    clear_m: float = 0.018,
    squeeze_m: float = 0.006,
    distal_curl: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute side-adapted `(preshape_q, target_q)` on the exact URDF FK pinch manifold.

    When `quad=True`, recruits the ring finger parallel to index/middle (40 mm axial span across
    wide cylindrical bottles) instead of tucking it. Closing strictly follows `tripod_pinch_qpos`
    so `thumb_ip` (which closes negatively) moves monotonically toward pad opposition.
    """
    q_pre_l, q_tgt_l = dex_aff.tripod_pinch_qpos(width_m, kin, clear_m=clear_m, squeeze_m=squeeze_m)
    if quad:
        q_pre_l = q_pre_l.copy()
        q_tgt_l = q_tgt_l.copy()
        q_pre_l[13:17] = q_pre_l[9:13]
        q_pre_l[14] = 0.02
        q_tgt_l[13:17] = q_tgt_l[9:13]
        q_tgt_l[14] = 0.02
    if distal_curl > 0.0:
        q_tgt_l = q_tgt_l.copy()
        curl_idxs = (7, 8, 11, 12, 15, 16) if quad else (7, 8, 11, 12)
        for j_idx in curl_idxs:
            q_tgt_l[j_idx] += distal_curl
    q_pre = kin.clip_qpos(
        dex_aff.RIGHT_JOINT_SIGNS * q_pre_l if taker_side == "right" else q_pre_l,
        side=taker_side,
        enforce_mcp_aa=True,
    )
    q_tgt = kin.clip_qpos(
        dex_aff.RIGHT_JOINT_SIGNS * q_tgt_l if taker_side == "right" else q_tgt_l,
        side=taker_side,
        enforce_mcp_aa=True,
    )
    return q_pre, q_tgt


def _giver_hand_link_points(arm: Any, side: str) -> np.ndarray:
    """Live env-frame 3D positions of all Sharpa Wave hand/wrist/elbow links on `side`."""
    from scripts.datagen.plugins.g1d_handover_anything_sharpa import SHARPA_HAND_LINKS
    from scripts.g1d import scripted_demo as sd

    names = arm.key.body_names
    ids = [names.index(f"{side}_{n}") for n in SHARPA_HAND_LINKS if f"{side}_{n}" in names]
    if not ids:
        pos, _ = arm.pose()
        return pos.reshape(1, 3)
    pts = sd.as_np(arm.key.data.body_link_pose_w[0, ids, :3]).reshape(-1, 3)
    return pts - arm.origin[None, :]


def plan_handover_taker_pinch(
    obj_pos: Sequence[float],
    obj_rot: Rotation,
    ext: Sequence[float],
    taker_side: str,
    *,
    giver_link_pts: np.ndarray | None = None,
    giver_is_top_down: bool = True,
    ik_fn: Callable[[np.ndarray, Rotation], tuple[bool, float]] | None = None,
    min_clash_gap: float = 0.044,
    kin: dex_aff.SharpaWaveKinematics | None = None,
) -> HandoverTakerPlan | None:
    """Plan a collision-free Sharpa Wave grasp on the live free end of a held handover object.

    For wide cylindrical/thick objects (`w_narrow >= 44 mm` and `H_up >= 44 mm`), prioritizes an
    overhead 5-finger `power_cylindrical` wrap (whose closed and preshape capsules clear the
    object's bottom plane for desk-safe placement) and 4-finger equator/sub-equator `quad_pinch`
    candidates to prevent downward squeezing and cantilever slip during load transfer and carry.
    Checks exact URDF hand capsule clearance against `giver_link_pts` (`>= min_clash_gap > CLASH`)
    at both grasp and approach poses plus optional arm IK feasibility.
    """
    kin = kin or dex_aff.get_sharpa_kinematics()
    geom = kin.tripod_pinch_geometry()
    H_pinch = np.column_stack([geom.approach_dir, geom.closing_axis, geom.thumb_dir])

    pos = np.asarray(obj_pos, dtype=np.float64).reshape(3)
    size = np.asarray(ext, dtype=np.float64).reshape(3)
    axes = obj_rot.as_matrix()
    up_ax = int(np.argmax(np.abs(axes[2])))
    horiz = [a for a in range(3) if a != up_ax]
    long_ax = max(horiz, key=lambda a: float(size[a]))
    narrow_ax = min(horiz, key=lambda a: float(size[a]))

    t_out = -1.0 if taker_side == "left" else 1.0
    u_long = axes[:, long_ax].copy()
    if float(u_long[0] * t_out) < 0.0:
        u_long = -u_long
    u_narrow = axes[:, narrow_ax].copy()
    L_long = float(size[long_ax])
    w_narrow = float(size[narrow_ax])
    H_up = float(size[up_ax])
    is_wide_bottle = w_narrow >= 0.044 and H_up >= 0.044

    giver_pts = (
        np.asarray(giver_link_pts, dtype=np.float64).reshape(-1, 3)
        if giver_link_pts is not None and len(giver_link_pts) > 0
        else None
    )

    def _taker_gap(w_pos: np.ndarray, w_rot: Rotation, q_hand: np.ndarray) -> float:
        if giver_pts is None:
            return 1.0
        cap_p0, cap_p1, _ = kin.link_capsules(q_hand, side=taker_side)
        rm = w_rot.as_matrix()
        pts_w = np.vstack([w_pos.reshape(1, 3), cap_p0 @ rm.T + w_pos[None, :], cap_p1 @ rm.T + w_pos[None, :]])
        dmat = np.linalg.norm(pts_w[:, None, :] - giver_pts[None, :, :], axis=-1)
        return float(np.min(dmat))

    best: tuple[float, HandoverTakerPlan] | None = None

    # Mode 0: 5-finger overhead power_cylindrical wrap around the horizontal free-end barrel for wide bottles/cylinders.
    # All 5 pads wrap slightly below the equator while wrist stays >= 5 cm above the object and capsules clear bottom.
    if is_wide_bottle and w_narrow <= 0.088 and H_up <= 0.088:
        r_cyl = float(np.clip(0.5 * math.sqrt(w_narrow * H_up), 0.0225, 0.052))
        q_pc_pre_l, q_pc_tgt_l = dex_aff.power_cylindrical_qpos(r_cyl, kin)
        q_pc_pre = kin.clip_qpos(
            dex_aff.RIGHT_JOINT_SIGNS * q_pc_pre_l if taker_side == "right" else q_pc_pre_l,
            side=taker_side,
            enforce_mcp_aa=True,
        )
        q_pc_tgt = kin.clip_qpos(
            dex_aff.RIGHT_JOINT_SIGNS * q_pc_tgt_l if taker_side == "right" else q_pc_tgt_l,
            side=taker_side,
            enforce_mcp_aa=True,
        )
        H_pc_l = np.column_stack([dex_aff.PALM_FINGERS_AXIS, dex_aff.PALM_NORMAL_AXIS, dex_aff.PALM_THUMB_AXIS])
        H_pc_r = np.column_stack([dex_aff.PALM_FINGERS_AXIS, dex_aff.PALM_NORMAL_AXIS, -dex_aff.PALM_THUMB_AXIS])
        reach_pc = dex_aff.PALM_SURFACE_POINT + (r_cyl + 0.001) * dex_aff.PALM_NORMAL_AXIS
        reach_side = (dex_aff.HAND_MIRROR_Y @ reach_pc) if taker_side == "right" else reach_pc
        cap_tgt_p0, cap_tgt_p1, cap_tgt_r = kin.link_capsules(q_pc_tgt, side=taker_side)
        cap_pre_p0, cap_pre_p1, cap_pre_r = kin.link_capsules(q_pc_pre, side=taker_side)
        obj_bot_z = float(pos[2]) - 0.5 * H_up

        u_long_u = u_long / max(float(np.linalg.norm(u_long)), 1e-9)
        for s_frac, s_bonus in ((0.28, 0.12), (0.35, 0.09), (0.41, 0.07), (0.22, 0.07)):
            s_dist = float(min(0.5 * L_long - 0.012, max(0.024, s_frac * L_long)))
            pt_cyl = pos + s_dist * u_long_u
            for palm_raw, p_bonus in (
                (np.array([0.0, 0.50, -0.866]), 0.10),
                (np.array([0.0, 0.28, -0.960]), 0.09),
                (np.array([0.0, 0.0, -1.0]), 0.08),
                (np.array([0.0, -0.50, -0.866]), 0.05),
            ):
                p_orth = palm_raw - float(np.dot(palm_raw, u_long_u)) * u_long_u
                pn = float(np.linalg.norm(p_orth))
                if pn < 1e-4:
                    continue
                p_orth /= pn
                for th_sign in (1.0, -1.0):
                    thumb_dir = th_sign * u_long_u
                    fingers_dir = np.cross(thumb_dir, p_orth)
                    fn = float(np.linalg.norm(fingers_dir))
                    if fn < 1e-6:
                        continue
                    fingers_dir /= fn
                    if taker_side == "right":
                        rm = np.column_stack([-fingers_dir, p_orth, thumb_dir]) @ H_pc_r.T
                    else:
                        rm = np.column_stack([fingers_dir, p_orth, thumb_dir]) @ H_pc_l.T
                    w_rot = Rotation.from_matrix(rm)
                    w_pos = pt_cyl - rm @ reach_side
                    # Require wrist above object & desk-safe capsule clearance for both closed and preshape poses
                    if float(w_pos[2]) < float(pt_cyl[2]) + 0.030:
                        continue
                    min_z_tgt = float(
                        min(
                            np.min((cap_tgt_p0 @ rm.T + w_pos[None, :])[:, 2] - cap_tgt_r),
                            np.min((cap_tgt_p1 @ rm.T + w_pos[None, :])[:, 2] - cap_tgt_r),
                        )
                    )
                    min_z_pre = float(
                        min(
                            np.min((cap_pre_p0 @ rm.T + w_pos[None, :])[:, 2] - cap_pre_r),
                            np.min((cap_pre_p1 @ rm.T + w_pos[None, :])[:, 2] - cap_pre_r),
                        )
                    )
                    if min_z_tgt < obj_bot_z - 0.010 or min_z_pre < obj_bot_z - 0.010:
                        continue
                    gap_grip = min(_taker_gap(w_pos, w_rot, q_pc_pre), _taker_gap(w_pos, w_rot, q_pc_tgt))
                    if gap_grip < min_clash_gap:
                        continue
                    app_pos = w_pos - 0.065 * p_orth
                    gap_app = _taker_gap(app_pos, w_rot, q_pc_pre)
                    if gap_app < min_clash_gap:
                        continue
                    ik_pen = 0.0
                    if ik_fn is not None:
                        ok_g, pen_g = ik_fn(w_pos, w_rot)
                        if not ok_g:
                            continue
                        ok_a, pen_a = ik_fn(app_pos, w_rot)
                        if not ok_a:
                            continue
                        ik_pen = 0.5 * (pen_g + pen_a)
                    gap_min = min(gap_grip, gap_app)
                    chest_bonus = 0.02 if float(w_pos[1]) > float(pt_cyl[1]) else 0.0
                    # For very long wide cylinders (>= 16 cm, e.g. cucumbers), prefer 5-finger wrap over cantilever
                    # end-pinch; for shorter wide items, keep power_wrap above side-pinches as a desk-safe alternative.
                    pw_base = 0.16 if L_long >= 0.16 else 0.06
                    score = pw_base + s_bonus + 0.5 * p_bonus + chest_bonus + 1.5 * min(gap_min, 0.09) - ik_pen
                    plan = HandoverTakerPlan(
                        wrist_pos=w_pos.copy(),
                        wrist_rot=w_rot,
                        approach_dir=p_orth.copy(),
                        preshape_q=q_pc_pre.copy(),
                        target_q=q_pc_tgt.copy(),
                        width=2.0 * r_cyl,
                        min_gap=gap_min,
                        is_top_down=True,
                        mode="free_end_power_wrap",
                        grasp_type="power_cylindrical",
                        thumb_first_joints=5,
                    )
                    if best is None or score > best[0]:
                        best = (score, plan)

    # Build pinch candidates: (mode, pinch_pt, app_u, cls_ref, width_m, is_top_down, quad, bonus)
    raw_cands: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, bool, bool, float]] = []

    # Mode 1: Lengthwise free-end pinch. For wide bottles, prefer 4-finger quad_pinch at/below equator (+0.04 bonus)
    # while keeping narrower-footprint tripod_pinch as a clash-free fallback when the untucked ring finger is tight.
    # Keep s_frac=0.42 in the schedule so tight-clearance objects (e.g. ep05/ep11) always have a clash-free escape.
    w_len = float(np.clip(w_narrow, 0.010, 0.072))
    z_off = -min(0.10 * H_up, 0.006) if is_wide_bottle else min(0.18 * H_up, 0.008)
    app_out_22 = np.array([-0.38 * t_out, 0.0, -0.925], dtype=np.float64)
    app_out_22 /= np.linalg.norm(app_out_22)
    app_top = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    app_out_40 = np.array([-0.64 * t_out, 0.0, -0.768], dtype=np.float64)
    app_out_40 /= np.linalg.norm(app_out_40)
    app_fe_side = np.array([-0.88 * t_out, 0.0, -0.475], dtype=np.float64)
    app_fe_side /= np.linalg.norm(app_fe_side)
    app_front_side = np.array([-0.75 * t_out, 0.48, -0.45], dtype=np.float64)
    app_front_side /= np.linalg.norm(app_front_side)
    app_low_side = np.array([-0.98 * t_out, 0.0, 0.20], dtype=np.float64)
    app_low_side /= np.linalg.norm(app_low_side)

    # Narrow objects keep the proven (0.36, 0.42, 0.28) end-grip schedule (handles curved/offset tools like ep12);
    # wide cylindrical bottles prefer closer (0.28, 0.35, 0.42) to grip the fuller barrel at/below equator.
    if is_wide_bottle:
        s_schedule = ((0.28, 0.13), (0.35, 0.11), (0.42, 0.08), (0.22, 0.07))
    else:
        s_schedule = ((0.36, 0.12), (0.42, 0.09), (0.28, 0.04))
    if L_long < 0.125:
        s_schedule = (*s_schedule, (0.45, 0.03))
    quad_variants = (
        ((True, "free_end_quad", 0.04), (False, "free_end", 0.0)) if is_wide_bottle else ((False, "free_end", 0.0),)
    )
    for use_quad, pinch_prefix, q_bonus in quad_variants:
        for s_frac, s_bonus in s_schedule:
            end_margin = 0.008 if s_frac >= 0.44 else 0.012
            min_s = 0.024 if is_wide_bottle else 0.032
            s_dist = float(min(0.5 * L_long - end_margin, max(min_s, s_frac * L_long)))
            pt = pos + s_dist * u_long + np.array([0.0, 0.0, z_off], dtype=np.float64)
            pt_side = pos + s_dist * u_long  # keep side-pinch centered at z=0 so tight bottles (ep11) clear giver
            sb = s_bonus + q_bonus
            raw_cands.append((f"{pinch_prefix}_tilted22", pt, app_out_22, u_narrow, w_len, True, use_quad, sb + 0.08))
            raw_cands.append((f"{pinch_prefix}_top", pt, app_top, u_narrow, w_len, True, use_quad, sb + 0.05))
            raw_cands.append((f"{pinch_prefix}_tilted40", pt, app_out_40, u_narrow, w_len, True, use_quad, sb + 0.02))
            raw_cands.append((f"{pinch_prefix}_side", pt_side, app_fe_side, u_narrow, w_len, False, use_quad, sb))
            raw_cands.append(
                (f"{pinch_prefix}_front_side", pt_side, app_front_side, u_narrow, w_len, False, use_quad, sb - 0.01)
            )
            pt_u = pos + s_dist * u_long + np.array([0.0, 0.0, -min(0.16 * H_up, 0.008)], dtype=np.float64)
            raw_cands.append(
                (f"{pinch_prefix}_low_side", pt_u, app_low_side, u_narrow, w_len, False, use_quad, sb - 0.10)
            )

    # Mode 2: Lower-half side pinch for tall objects (H_up >= 0.075 m) when giver holds top
    if H_up >= 0.075 and giver_is_top_down:
        app_side = np.array([-t_out, 0.0, -0.15], dtype=np.float64)
        app_side /= np.linalg.norm(app_side)
        pt_low = pos + 0.015 * u_long + np.array([0.0, 0.0, -min(0.38 * H_up, 0.038)], dtype=np.float64)
        cls_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        wy = abs(float(axes[1, 0])) * float(size[0]) + abs(float(axes[1, 1])) * float(size[1])
        w_side = float(np.clip(min(w_narrow, wy) if wy > 0.008 else w_narrow, 0.010, 0.072))
        raw_cands.append(("lower_side_pinch", pt_low, app_side, cls_y, w_side, False, False, 0.10))

    c_base = (dex_aff.HAND_MIRROR_Y @ geom.pinch_center) if taker_side == "right" else geom.pinch_center.copy()

    for mode, pinch_pt, app_u, cls_ref, w_use, is_td, use_quad, bonus in raw_cands:
        cls_orth = cls_ref - float(np.dot(cls_ref, app_u)) * app_u
        cn = float(np.linalg.norm(cls_orth))
        if cn < 1e-4:
            continue
        cls_base = cls_orth / cn
        q_pre, q_tgt = _taker_pinch_qpos(w_use, taker_side, kin, quad=use_quad)
        c_hand_w = c_base
        for sign in (1.0, -1.0):
            c_vec = sign * cls_base
            t_vec = np.cross(app_u, c_vec)
            tn = float(np.linalg.norm(t_vec))
            if tn < 1e-6:
                continue
            t_vec /= tn
            w_rot_l = np.column_stack([app_u, c_vec, t_vec]) @ H_pinch.T
            if taker_side == "right":
                w_rot = Rotation.from_matrix(
                    (np.eye(3) - 2.0 * np.outer(c_vec, c_vec)) @ w_rot_l @ dex_aff.HAND_MIRROR_Y
                )
            else:
                w_rot = Rotation.from_matrix(w_rot_l)
            w_pos = pinch_pt - w_rot.apply(c_hand_w)
            gap_grip = _taker_gap(w_pos, w_rot, q_pre)
            if gap_grip < min_clash_gap:
                continue
            app_pos = w_pos - 0.065 * app_u
            gap_app = _taker_gap(app_pos, w_rot, q_pre)
            if gap_app < min_clash_gap:
                continue
            ik_pen = 0.0
            if ik_fn is not None:
                ok_g, pen_g = ik_fn(w_pos, w_rot)
                if not ok_g:
                    continue
                ok_a, pen_a = ik_fn(app_pos, w_rot)
                if not ok_a:
                    continue
                ik_pen = 0.5 * (pen_g + pen_a)
            gap_min = min(gap_grip, gap_app)
            score = bonus + 1.5 * min(gap_min, 0.09) - ik_pen
            plan = HandoverTakerPlan(
                wrist_pos=w_pos.copy(),
                wrist_rot=w_rot,
                approach_dir=app_u.copy(),
                preshape_q=q_pre.copy(),
                target_q=q_tgt.copy(),
                width=w_use,
                min_gap=gap_min,
                is_top_down=is_td,
                mode=mode,
                grasp_type="quad_pinch" if use_quad else "tripod_pinch",
                thumb_first_joints=0,
            )
            if best is None or score > best[0]:
                best = (score, plan)

    return None if best is None else best[1]


def handover_anything_sharpa_affordance_actions(
    env: Any,
    *,
    affordance_map: Mapping[str, dict[str, Any] | str | Path] | None = None,
    affordance_dir: str | Path | None = None,
    verified_only: bool = False,
    part_tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
    prefer_tags: Sequence[str] | Mapping[str, float] | None = None,
    grasp_types: Sequence[str] | None = None,
    use_tactile_gate: bool = False,
    info_out: dict[str, Any] | None = None,
):
    """Yield 61D wholebody Sharpa Wave actions for `g1d_handover_anything` using Route A giver+taker tripod_pinch."""
    from scripts.dexhands import pour_beans_sharpa as pbs, x_anything_sharpa as xas
    from scripts.g1d import scripted_demo as sd
    from scripts.objects import handover_anything as ho

    centre, _, ext, bottom, _mass = xas._target_geometry(env)
    giver_side = ho.hand_of(float(centre[0]))
    taker_side = ho.other(giver_side)
    g_out = -1.0 if giver_side == "left" else 1.0
    t_out = -g_out

    # 1. Giver grasps and lifts target using Route A affordance planner biased toward giver's end
    ctx = yield from _grasp_and_lift_sharpa_affordance(
        env,
        affordance_map=affordance_map,
        affordance_dir=affordance_dir,
        verified_only=verified_only,
        part_tags=part_tags,
        exclude_tags=exclude_tags,
        prefer_tags=prefer_tags,
        grasp_types=grasp_types,
        use_tactile_gate=use_tactile_gate,
        allowed_sides=(giver_side,),
        handover_giver_side=giver_side,
        lift_raise=0.14,
        hold_after_lift=0,
        info_out=info_out,
    )
    sess = ctx.sess
    g_idx = ctx.idx
    t_idx = sess.by_side[taker_side]
    g_arm, t_arm = ctx.arm, sess.arms[t_idx]
    g_robot, t_robot = ctx.robot, sess.robots[t_idx]

    cur_obj_pos, _, obj_half_h = _live_object_half_height(env, ext)
    if float(cur_obj_pos[2]) < bottom + obj_half_h + 0.025:
        print("[sharpa_aff] handover giver missed lift; aborting cleanly", flush=True)
        return

    # 2. Neutralize waist yaw smoothly with frozen arm joints so both arms sit symmetrically about x=0
    waist_ho = np.array([0.0, float(sess.cur_waist[1])], dtype=np.float64)
    if abs(float(sess.cur_waist[0])) > 0.015:
        yield from sess.hold_steps(20, waist=waist_ho, loaded={g_arm.arm_key: True})

    # Re-read LIVE wrist & object poses AFTER waist neutralization
    g_arm.REACH = np.zeros(3, dtype=np.float64)
    g_cur_w, g_cur_rot = g_arm.pose()
    cur_obj_pos, cur_obj_rot, obj_half_h = _live_object_half_height(env, ext)
    live_g_wfo = g_cur_w - cur_obj_pos

    # Align the object's FREE horizontal long-axis end (away from the live Giver grasp!) toward taker_side
    # so the free end extends cleanly into taker's reach instead of presenting the giver-held end.
    axes_g = cur_obj_rot.as_matrix()
    up_ax = int(np.argmax(np.abs(axes_g[2])))
    horiz = [a for a in range(3) if a != up_ax]
    long_ax = max(horiz, key=lambda a: float(ext[a]))
    u_long_xy = np.array([float(axes_g[0, long_ax]), float(axes_g[1, long_ax])], dtype=np.float64)
    un = float(np.linalg.norm(u_long_xy))
    if un > 1e-4:
        u_long_xy /= un
        if float(u_long_xy[0] * t_out) < 0.0:
            u_long_xy = -u_long_xy
        # Only flip u_long_xy away from Giver when Giver clearly holds the Taker-facing end (> 25 mm off-center);
        # near-center grasps keep the minimal-rotation orientation toward t_out so Giver does not over-twist.
        g_ref_xy = g_cur_w[:2]
        if ctx.chosen is not None and ctx.chosen.execution_mode == "pinch_bridge":
            g_bridge = build_pinch_bridge_spec(ctx.chosen)
            g_ref_xy = (g_cur_w + g_cur_rot.apply(g_bridge.pinch_center_hand))[:2]
        proj_g = float(np.dot(g_ref_xy - cur_obj_pos[:2], u_long_xy))
        if proj_g > 0.025:
            u_long_xy = -u_long_xy
        cur_yaw = math.atan2(float(u_long_xy[1]), float(u_long_xy[0]))
        tgt_yaw = 0.0 if t_out > 0 else math.pi
        delta_yaw_ideal = (tgt_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
        delta_yaw_ideal = float(np.clip(delta_yaw_ideal, -math.radians(75.0), math.radians(75.0)))
    else:
        delta_yaw_ideal = 0.0

    # Verify Giver handover wrist pose with live sd.Reach so giver never stalls before midline.
    # Keep ho_obj_z comfortably in both arms' mid-workspace (still >= 2.5x above ho.AIR = 0.05 m).
    ho_obj_z = max(bottom + max(0.135, obj_half_h + 0.085), min(float(cur_obj_pos[2]), bottom + 0.175))
    g_reach = sd.Reach(g_arm)
    g_q0 = g_arm.q()
    g_best = None
    for x_off in (0.015, 0.040, 0.070):
        for y_frac in (1.0, 0.7, 0.4, 0.0):
            dy = y_frac * delta_yaw_ideal
            rz = Rotation.from_euler("z", dy)
            cand_rot = rz * g_cur_rot
            cand_wfo = rz.apply(live_g_wfo)
            cand_obj = np.array([g_out * x_off, xas.HANDOVER_Y, ho_obj_z], dtype=np.float64)
            cand_w = cand_obj + cand_wfo
            _, pe, re = g_reach.solve(cand_w, cand_rot, g_q0, iters=120)
            if pe <= 0.014 and re <= 14.0:
                g_best = (cand_w, cand_rot, dy)
                break
            cost = pe + 0.002 * re + 0.5 * x_off
            if g_best is None or (len(g_best) == 4 and cost < g_best[3]):
                g_best = (cand_w, cand_rot, dy, cost)
        if g_best is not None and len(g_best) == 3:
            break
    g_ho_wrist, g_ho_rot, g_ho_dy = g_best[0], g_best[1], float(g_best[2])
    ho_dist = float(np.linalg.norm(g_ho_wrist - g_cur_w))
    ho_steps = max(60, int(math.ceil(ho_dist / 0.0035)), int(math.ceil(abs(g_ho_dy) / 0.015)))
    yield from sess.move_arm(g_idx, g_ho_wrist, g_ho_rot, steps=ho_steps, loaded=True)
    yield from _settle_arm_closed_loop(
        sess, g_arm, g_ho_wrist, g_ho_rot, sess.h[g_arm.grip_key].copy(), max_steps=16, loaded=True, smooth=True
    )
    yield from sess.hold_steps(8, loaded={g_arm.arm_key: True})

    # 3. Taker plans exact collision-free Sharpa Wave tripod_pinch on live free end of X
    live_pos, live_rot, live_half_h = _live_object_half_height(env, ext)
    if float(live_pos[2]) < bottom + 0.5 * float(np.min(ext)) + 0.025:
        print("[sharpa_aff] handover object dropped before taker approach; aborting", flush=True)
        return
    giver_pts = _giver_hand_link_points(g_arm, giver_side)
    t_arm.REACH = np.zeros(3, dtype=np.float64)
    t_reach = sd.Reach(t_arm)
    t_q0 = t_arm.q()

    def _make_taker_ik(pos_tol: float, rot_tol: float):
        def _ik(w_pos: np.ndarray, w_rot: Rotation) -> tuple[bool, float]:
            q_s, pe, re = t_reach.solve(w_pos, w_rot, t_q0, iters=120)
            if pe > pos_tol or re > rot_tol:
                return False, 1.0
            return True, 0.1 * (pe / pos_tol) + 0.05 * (re / rot_tol) + 0.02 * float(np.linalg.norm(q_s - t_q0))

        return _ik

    taker_plan = plan_handover_taker_pinch(
        live_pos,
        live_rot,
        ext,
        taker_side,
        giver_link_pts=giver_pts,
        giver_is_top_down=ctx.is_top_down,
        ik_fn=_make_taker_ik(0.014, 14.0),
        min_clash_gap=0.044,
    )
    if taker_plan is None:
        # Relax clash margin to 36 mm (> CLASH = 30 mm) and IK slightly before adjusting Giver pose
        taker_plan = plan_handover_taker_pinch(
            live_pos,
            live_rot,
            ext,
            taker_side,
            giver_link_pts=giver_pts,
            giver_is_top_down=ctx.is_top_down,
            ik_fn=_make_taker_ik(0.020, 18.0),
            min_clash_gap=0.036,
        )
    if taker_plan is None:
        # Interactive Giver adjustment: shift/rotate Giver slightly toward Taker's workspace so Taker finds
        # a collision-free IK-valid grasp without aborting.
        g_now_w, g_now_r = g_arm.pose()
        g_q_now = g_arm.q()
        g_adj_reach = sd.Reach(g_arm)
        adj_found: tuple[np.ndarray, Rotation] | None = None
        for dx_t, dz_t, dyaw_deg in (
            (0.040, 0.0, 0.0),
            (0.060, 0.0, 0.0),
            (0.035, 0.030, 0.0),
            (0.035, -0.020, 0.0),
            (0.030, 0.0, 25.0),
            (0.030, 0.0, -25.0),
        ):
            shift_v = np.array([t_out * dx_t, 0.0, dz_t], dtype=np.float64)
            rz_a = Rotation.from_euler("z", dyaw_deg, degrees=True)
            cand_g_rot = rz_a * g_now_r
            cand_g_w = g_now_w + shift_v
            _, pe_g, re_g = g_adj_reach.solve(cand_g_w, cand_g_rot, g_q_now, iters=90)
            if pe_g > 0.018 or re_g > 16.0:
                continue
            pred_obj_p = cand_g_w + rz_a.apply(live_pos - g_now_w)
            pred_obj_r = rz_a * live_rot
            pred_g_pts = (giver_pts - g_now_w[None, :]) @ rz_a.as_matrix().T + cand_g_w[None, :]
            cand_tp = plan_handover_taker_pinch(
                pred_obj_p,
                pred_obj_r,
                ext,
                taker_side,
                giver_link_pts=pred_g_pts,
                giver_is_top_down=ctx.is_top_down,
                ik_fn=_make_taker_ik(0.020, 18.0),
                min_clash_gap=0.036,
            )
            if cand_tp is not None:
                adj_found = (cand_g_w, cand_g_rot)
                break
        if adj_found is not None:
            print("[sharpa_aff] handover: adjusting giver pose for taker clearance/IK", flush=True)
            yield from sess.move_arm(g_idx, adj_found[0], adj_found[1], steps=24, loaded=True)
            yield from _settle_arm_closed_loop(
                sess, g_arm, adj_found[0], adj_found[1], sess.h[g_arm.grip_key].copy(), max_steps=12, loaded=True
            )
            live_pos, live_rot, live_half_h = _live_object_half_height(env, ext)
            giver_pts = _giver_hand_link_points(g_arm, giver_side)
            taker_plan = plan_handover_taker_pinch(
                live_pos,
                live_rot,
                ext,
                taker_side,
                giver_link_pts=giver_pts,
                giver_is_top_down=ctx.is_top_down,
                ik_fn=_make_taker_ik(0.020, 18.0),
                min_clash_gap=0.036,
            )
    if taker_plan is None:
        print("[sharpa_aff] handover: no collision-free IK-valid taker pinch found; aborting", flush=True)
        return

    t_open = np.zeros(SHARPA_DOF, dtype=np.float64)
    t_pre = taker_plan.preshape_q
    t_app = taker_plan.wrist_pos - 0.065 * taker_plan.approach_dir
    t_hover = t_app + np.array([0.04 * t_out, 0.0, 0.05], dtype=np.float64)

    yield from sess.move_arm(t_idx, t_hover, taker_plan.wrist_rot, hand_q=t_pre, steps=42, loaded=False)
    yield from sess.move_arm(t_idx, t_app, taker_plan.wrist_rot, hand_q=t_pre, steps=22, loaded=False)
    yield from sess.move_arm(t_idx, taker_plan.wrist_pos, taker_plan.wrist_rot, hand_q=t_pre, steps=24, loaded=False)
    yield from _settle_arm_closed_loop(
        sess, t_arm, taker_plan.wrist_pos, taker_plan.wrist_rot, t_pre, max_steps=16, loaded=False, smooth=True
    )

    # Firm Taker closure (NO 0.35 N early tactile stop -> ensures strong clamping force > ho.HELD_FORCE = 2.0 N)
    kin = dex_aff.get_sharpa_kinematics()
    is_wide_bottle = taker_plan.width >= 0.044
    pinch_flex = (0, 2, 4, 5, 7, 8, 9, 11, 12)
    use_quad = taker_plan.grasp_type == "quad_pinch"
    eff_pinch_w = float(taker_plan.width)
    # Floor keeps pads from colliding with each other into phantom self-contact when closing on tapered ends
    pinch_w_floor = max(0.012, 0.42 * float(taker_plan.width))
    beyond_closed_preload = 0.0

    def _taker_force_ok(tf_arr: np.ndarray | None, min_peak: float, min_bilat: float) -> bool:
        if tf_arr is None:
            return True
        f_th = float(tf_arr[0])
        f_opp = float(np.max(tf_arr[1:]))
        return max(f_th, f_opp) >= min_peak or (f_th >= min_bilat and f_opp >= min_bilat)

    def _apply_pinch_preload(q_in: np.ndarray, preload: float) -> np.ndarray:
        if preload <= 0.0:
            return q_in
        q_out = q_in.copy()
        pos_idxs = (0, 1, 3, 5, 7, 8, 9, 11, 12, 13, 15, 16) if use_quad else (0, 1, 3, 5, 7, 8, 9, 11, 12)
        for j_idx in pos_idxs:
            q_out[j_idx] += preload
        q_out[4] -= 0.5 * preload  # thumb_ip closes negatively along the refitted pinch manifold
        return kin.clip_qpos(q_out, side=taker_side, enforce_mcp_aa=True)

    def _taker_boost_step():
        nonlocal eff_pinch_w, beyond_closed_preload
        if taker_plan.grasp_type == "power_cylindrical":
            q_next = _tighten_power_qpos(t_pre, sess.h[t_arm.grip_key], taker_plan.target_q, 0.09, taker_side, kin)
        elif not is_wide_bottle:
            q_next = sess.h[t_arm.grip_key].copy()
            for j_idx in pinch_flex:
                q_next[j_idx] += 0.06
            q_next = kin.clip_qpos(q_next, side=taker_side, enforce_mcp_aa=True)
        else:
            if eff_pinch_w > pinch_w_floor + 1e-4:
                eff_pinch_w = max(pinch_w_floor, eff_pinch_w - 0.010)
            else:
                beyond_closed_preload += 0.06
            _, q_next = _taker_pinch_qpos(
                eff_pinch_w, taker_side, kin, quad=use_quad, squeeze_m=0.018, distal_curl=0.06
            )
            q_next = _apply_pinch_preload(q_next, beyond_closed_preload)
        for h_t in pbs.interp_hand(sess.h[t_arm.grip_key], q_next, 9):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})

    if taker_plan.grasp_type == "power_cylindrical":
        t_firm = _tighten_power_qpos(t_pre, taker_plan.target_q, taker_plan.target_q, 0.09, taker_side, kin)
        k_th = int(taker_plan.thumb_first_joints)
        t_thumb = t_pre.copy()
        if k_th > 0:
            t_thumb[:k_th] = t_firm[:k_th]
            for h_t in pbs.interp_hand(t_pre, t_thumb, 12):
                yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})
        for h_t in pbs.interp_hand(t_thumb, t_firm, 28):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})
    elif not is_wide_bottle:
        # Narrow/thin objects (<= 43 mm, e.g. trim tools, plates, pasta boxes): proven uniform preload avoids
        # over-squeezing thin bars out of the pinch corridor into thumb-on-index self-contact.
        t_preload = 0.12 if taker_plan.width < 0.038 else 0.09
        t_firm = taker_plan.target_q.copy()
        for j_idx in pinch_flex:
            t_firm[j_idx] += t_preload
        t_firm = kin.clip_qpos(t_firm, side=taker_side, enforce_mcp_aa=True)
        for h_t in pbs.interp_hand(t_pre, t_firm, 28):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})
    else:
        _, t_firm = _taker_pinch_qpos(eff_pinch_w, taker_side, kin, quad=use_quad, squeeze_m=0.020, distal_curl=0.06)
        for h_t in pbs.interp_hand(t_pre, t_firm, 28):
            yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={g_arm.arm_key: True, t_arm.arm_key: True})
    yield from sess.hold_steps(4, loaded={g_arm.arm_key: True, t_arm.arm_key: True})

    # Live tactile verification: confirm firm clamping on wide bottles (without over-boosting past 10 N into
    # pop-out), and gentle boost on narrow objects only when peak < 2.5 N.
    max_boosts = 4 if (is_wide_bottle or taker_plan.grasp_type == "power_cylindrical") else 2
    for _boost_k in range(max_boosts):
        tf = xas.read_fingertip_forces(env, t_robot)
        if is_wide_bottle or taker_plan.grasp_type == "power_cylindrical":
            if _taker_force_ok(tf, 9.0, 5.5):
                break
        else:
            if tf is None or float(np.max(tf)) >= 2.5:
                break
        yield from _taker_boost_step()

    gf = xas.read_fingertip_forces(env, g_robot)
    tf = xas.read_fingertip_forces(env, t_robot)
    print(
        f"[sharpa_aff] handover dual-hold mode={taker_plan.mode} type={taker_plan.grasp_type} "
        f"plan_gap={taker_plan.min_gap:.3f}m "
        f"G_F=({float(gf[0]) if gf is not None else -1:.2f},{float(np.max(gf[1:])) if gf is not None else -1:.2f})N "
        f"T_F=({float(tf[0]) if tf is not None else -1:.2f},{float(np.max(tf[1:])) if tf is not None else -1:.2f})N",
        flush=True,
    )

    # 4. Dual-hold window (>= ho.HANDED = 5 consecutive frames with both hands holding above AIR)
    yield from sess.hold_steps(16, loaded={g_arm.arm_key: True, t_arm.arm_key: True})

    # 5. Safe Giver release: wide bottles use graduated 50% preshape + mid-transfer Taker tactile boost before
    #    completing preshape; narrow objects open smoothly to preshape in 14 steps (avoids dragging thin bars).
    #    Retreat clear UP & outward BEFORE opening fully to OPEN_POSE once clear.
    cur_gh = sess.h[g_arm.grip_key].copy()
    if is_wide_bottle or taker_plan.grasp_type == "power_cylindrical":
        mid_gh = 0.5 * (cur_gh + ctx.preshape_q)
        for h_t in pbs.interp_hand(cur_gh, mid_gh, 12):
            yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
        tf_mid = xas.read_fingertip_forces(env, t_robot)
        if not _taker_force_ok(tf_mid, 7.5, 4.5):
            yield from _taker_boost_step()
        for h_t in pbs.interp_hand(mid_gh, ctx.preshape_q, 12):
            yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    else:
        for h_t in pbs.interp_hand(cur_gh, ctx.preshape_q, 14):
            yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    g_cur_w, g_cur_r = g_arm.pose()
    if ctx.is_top_down:
        g_retreat = g_cur_w + np.array([0.09 * g_out, -0.04, 0.14], dtype=np.float64)
    else:
        g_retreat = g_cur_w - (xas.SLIDE + 0.07) * ctx.palm_in + np.array([0.06 * g_out, 0.0, 0.10], dtype=np.float64)
    yield from sess.move_arm(g_idx, g_retreat, g_cur_r, hand_q=ctx.preshape_q, steps=26, loaded=False)
    for h_t in pbs.interp_hand(ctx.preshape_q, ctx.open_q, 14):
        yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})

    # 6. Taker carries, levels, and places target onto receptacle using upgraded _carry_place_and_release
    t_arm.REACH = np.zeros(3, dtype=np.float64)
    t_obj_pos, _, t_obj_half_h = _live_object_half_height(env, ext)
    t_wrist_pos, t_wrist_rot = t_arm.pose()
    t_palm_in = np.array([-t_out, 0.0, 0.0], dtype=np.float64)
    yield from _carry_place_and_release(
        env,
        sess,
        t_idx,
        t_arm,
        t_wrist_rot,
        t_wrist_pos - t_obj_pos,
        t_obj_half_h,
        "support",
        t_pre,
        t_open,
        taker_plan.is_top_down,
        t_palm_in,
        hand_side=taker_side,
        obj_ext=ext,
        table_z=bottom,
        check_lifted=False,
        level_long_axis=True,
    )
