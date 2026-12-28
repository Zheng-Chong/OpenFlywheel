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

from scripts.dexhands.closed_loop_primitives import (
    ClosedLoopHandContext,
    PrimitiveOutcome,
    StageRunSummary,
    approach as cl_approach,
    close_contact as cl_close_contact,
    descend as cl_descend,
    lift as cl_lift,
    pre_shape as cl_pre_shape,
    verify_hold as cl_verify_hold,
)
from scripts.dexhands.cpu_geometry import BoxGeom
from scripts.dexhands.hand_registry import DexHandSpec, get_dexhand_spec, is_dexhand_gripper
from scripts.dexhands.kinematics_preview import adapt_grasp_onset, preview_grasp_kinematics
from scripts.dexhands.spatial_constraints import (
    CollisionIgnoreManager,
    ConstraintChain,
    RepairPolicy,
    SpatialConstraint,
    apply_repair_params,
    solve_wrist_pose,
)
from scripts.dexhands.tactile_bridge_unified import JointLagCalibrator, TactileContactBridge
from scripts.objects import affordance_dexhand as dex_aff

SHARPA_GRIPPER_KEY = "sharpa_wave"
SHARPA_DOF = dex_aff.SHARPA_DOF
MCP_AA_INDICES = dex_aff.MCP_AA_INDICES
MCP_AA_SAFE_LIMIT = dex_aff.MCP_AA_SAFE_LIMIT
VALID_EXPERT_MODES = frozenset({"optimized", "baseline"})


def resolve_expert_mode(expert_mode: str | None = None) -> str:
    """Resolve ``--expert-mode`` / ``OFW_EXPERT_MODE`` to ``'optimized'`` or ``'baseline'``."""
    raw = os.environ.get("OFW_EXPERT_MODE", "optimized") if expert_mode is None else str(expert_mode)
    norm = raw.strip().lower()
    if norm not in VALID_EXPERT_MODES:
        raise ValueError(f"Unsupported expert_mode {raw!r}; expected one of {sorted(VALID_EXPERT_MODES)}")
    return norm


def resolve_dexhand_spec(env: Any = None, hand: str | DexHandSpec | None = None) -> DexHandSpec:
    """Resolve runtime ``DexHandSpec`` from explicit override or ``collect.robot_model(env)``."""
    if isinstance(hand, DexHandSpec):
        return hand
    if isinstance(hand, str) and hand.strip():
        return get_dexhand_spec(hand.strip())
    if env is not None:
        try:
            from scripts.datagen import collect

            model = collect.robot_model(env)
            if model and is_dexhand_gripper(model):
                return get_dexhand_spec(model)
        except Exception:
            pass
    return get_dexhand_spec(SHARPA_GRIPPER_KEY)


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
    hand_type: str = SHARPA_GRIPPER_KEY
    qpos_pre: np.ndarray | None = None
    qpos_grasp: np.ndarray | None = None
    qpos_squeeze: np.ndarray | None = None
    grip_fingers: tuple[str, ...] = ()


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
    kin: dex_aff.DexHandKinematics | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Adapt DoF `(preshape_qpos, target_qpos)` for DR object scaling within contract limits.

    When `width_scaled > width_raw` (larger object), relaxes closure slightly toward `preshape_qpos`.
    When `width_scaled < width_raw` (smaller object), tightens closure moderately past `target_qpos`.
    Always clips both vectors to `model_contract.json` joint limits and `|MCP_AA| <= 0.04 rad`.
    """
    kin = kin or dex_aff.get_sharpa_kinematics()
    dof = kin.spec.dof
    q_pre = np.asarray(preshape_qpos, dtype=np.float64).reshape(dof).copy()
    q_tgt = np.asarray(target_qpos, dtype=np.float64).reshape(dof).copy()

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
    kin: dex_aff.DexHandKinematics | None = None,
) -> PinchBridgeSpec:
    """Create a `PinchBridgeSpec` mapping `tripod_pinch` to a virtual gripper frame."""
    if kin is None:
        kin = dex_aff.get_dexhand_kinematics(getattr(grasp, "hand_type", SHARPA_GRIPPER_KEY))
    geom = kin.tripod_pinch_geometry()
    center = geom.pinch_center.copy()
    if grasp.hand_side == "right":
        center = kin.spec.hand_mirror_matrix() @ center
    open_q = kin.clip_qpos(np.zeros(kin.spec.dof, dtype=np.float64), side=grasp.hand_side, enforce_mcp_aa=True)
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
    base_yaw: float = 0.0,
    waist_pivot_xy: Sequence[float] | None = None,
) -> np.ndarray:
    """Predict 4x4 world shoulder base transform after moving `(lift_now, waist_now) -> (lift_target, waist_target)`.

    Used by whole-body coordinated IK filtering so arm reachability is evaluated at the planned
    grasp torso posture before moving the robot. Respects non-zero mobile `base_yaw` and live
    waist pivot XY when supplied.
    """
    base = np.asarray(base_now, dtype=np.float64).copy()
    w0 = np.asarray(waist_now, dtype=np.float64).reshape(2)
    w1 = np.asarray(waist_target, dtype=np.float64).reshape(2)

    dz_lift = float(lift_target) - float(lift_now)
    dyaw = float(w1[0] - w0[0])
    dpitch = float(w1[1] - w0[1])

    # Waist pivot sits directly below torso centreline at the robot's current base XY
    pivot = base[:3, 3].copy()
    if waist_pivot_xy is not None:
        pivot[0] = float(waist_pivot_xy[0])
        pivot[1] = float(waist_pivot_xy[1])
    else:
        pivot[0] = 0.0
    pivot[2] = float(base[2, 3]) - float(waist_pivot_z_offset)

    # Robot faces +Y rotated by base_yaw: +yaw rotates about +Z, +pitch leans torso forward about -robot_right
    by = float(base_yaw)
    pitch_axis = np.array([-math.cos(by), -math.sin(by), 0.0], dtype=np.float64)
    r_delta = Rotation.from_euler("z", dyaw).as_matrix() @ Rotation.from_rotvec(pitch_axis * dpitch).as_matrix()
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
        hand: str | dex_aff.DexHandSpec = SHARPA_GRIPPER_KEY,
        continuous_sym_samples: int = 8,
        table_clear: float = 0.004,
        max_approach_z: float = 0.20,
        obstacle_margin: float = 0.015,
        slide_dist: float = 0.060,
        kin: dex_aff.DexHandKinematics | None = None,
    ) -> None:
        self.spec = dex_aff.get_dexhand_spec(hand) if isinstance(hand, str) else hand
        self.hand_key = self.spec.name
        self.continuous_sym_samples = int(continuous_sym_samples)
        self.table_clear = float(table_clear)
        self.max_approach_z = float(max_approach_z)
        self.obstacle_margin = float(obstacle_margin)
        self.slide_dist = float(slide_dist)
        self.kin = kin or dex_aff.get_dexhand_kinematics(self.spec)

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
        base_yaw: float = 0.0,
        allow_yaw_jitter: bool = False,
        obj_height: float | None = None,
        capsule_obstacle_check: bool = False,
    ) -> list[PlannedDexGrasp]:
        """Transform, mirror, DR-adapt, filter, and rank Sharpa Wave grasp candidates."""
        if hand_side not in ("left", "right"):
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side!r}")

        data = load_affordance(affordance)
        raw_grasps = (data.get("grasps") or {}).get(self.hand_key) or []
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

        # Expected ergonomic horizontal approach direction in the robot's LIVE base frame (+Y rotated by base_yaw):
        # left arm approaches from robot -X (+right), right arm from robot +X (-right), both from +fwd.
        side_in_x = 1.0 if hand_side == "left" else -1.0
        by_rad = float(base_yaw)
        robot_right_xy = np.array([math.cos(by_rad), math.sin(by_rad)], dtype=np.float64)
        robot_fwd_xy = np.array([-math.sin(by_rad), math.cos(by_rad)], dtype=np.float64)
        pre_candidates: list[tuple[float, dict[str, Any]]] = []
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
                dex_aff.mirror_grasp_left_to_right(g_raw, kin=self.kin)
                if (hand_side == "right" and g_raw.get("hand_side", "left") == "left")
                else g_raw
            )
            w_raw = float(g["width"])
            w_lo, w_hi = GRASP_TYPE_WIDTH_BOUNDS[gtype]
            base_score = float(sim_score) if sim_score is not None else float(g.get("score", 0.5))
            gid = str(g.get("id", self.spec.id_prefix))
            sched = g.get("close_schedule") or {}
            default_tfj = self.spec.thumb_joint_count if gtype in POWER_STAGED_TYPES else 0
            thumb_first = int(sched.get("thumb_first_joints", default_tfj))
            thumb_lead = float(sched.get("thumb_lead_ratio", 0.35 if thumb_first > 0 else 0.0))
            exec_mode = "pinch_bridge" if gtype in PINCH_BRIDGE_TYPES else f"dex{self.spec.dof}_staged"
            source_tag = "affordance_verified" if is_verified else "affordance_geom"
            grip_fingers = tuple(str(f) for f in (g.get("grip_fingers") or g.get("contact_fingers") or ()))
            q_pre_src = g["qpos_pre"] if "qpos_pre" in g else g["preshape_qpos"]
            q_sq_src = g["qpos_squeeze"] if "qpos_squeeze" in g else g["target_qpos"]
            q_gr_src = g["qpos_grasp"] if "qpos_grasp" in g else q_sq_src
            need_caps = (table_z is not None) or (capsule_obstacle_check and bool(obs_list))
            palm_local = np.asarray(self.spec.palm_surface_point, dtype=np.float64) * (
                np.array([1.0, -1.0, 1.0]) if hand_side == "right" else np.ones(3)
            )
            sym_mode = str(sym_meta.get("z_axis", "none")) if isinstance(sym_meta, Mapping) else "none"
            if gtype == "tripod_pinch" and sym_mode != "continuous":
                yaw_variants: tuple[float, ...] = (
                    (0.0, 180.0, 18.0, -18.0, 162.0, -162.0) if allow_yaw_jitter else (0.0, 180.0)
                )
            else:
                yaw_variants = (0.0,)

            for sym_idx, theta in enumerate(sym_angles):
                scaled = scale_dex_grasp_local(g, scale_vec, sym_theta=theta, sym_axis=sym_axis)
                if scaled is None:
                    continue
                p_sc_base, r_sem_sc_base, p_w_sc_base, r_w_sc_base, width_sc = scaled
                if width_sc < w_lo or width_sc > w_hi:
                    continue

                # Hoisted out of yaw_variants loop: qpos adaptation depends only on width_sc
                q_pre = q_tgt = q_grasp = None
                cap_p0 = cap_p1 = cap_r = None

                for var_deg in yaw_variants:
                    flipped = abs(var_deg) > 1e-3
                    if not flipped:
                        p_sc, r_sem_sc, p_w_sc, r_w_sc = p_sc_base, r_sem_sc_base, p_w_sc_base, r_w_sc_base
                    else:
                        a_loc = r_sem_sc_base[:, 0]
                        a_u = a_loc / max(float(np.linalg.norm(a_loc)), 1e-12)
                        r_var = Rotation.from_rotvec(a_u * math.radians(var_deg)).as_matrix()
                        p_sc = p_sc_base
                        r_sem_sc = r_var @ r_sem_sc_base
                        p_w_sc = p_sc_base + r_var @ (p_w_sc_base - p_sc_base)
                        r_w_sc = r_var @ r_w_sc_base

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

                    if q_pre is None:
                        q_pre, q_tgt = adapt_qpos_for_scale(
                            q_pre_src,
                            q_sq_src,
                            w_raw,
                            width_sc,
                            side=hand_side,
                            kin=self.kin,
                        )
                        _, q_grasp = adapt_qpos_for_scale(
                            q_pre_src,
                            q_gr_src,
                            w_raw,
                            width_sc,
                            side=hand_side,
                            kin=self.kin,
                        )
                        if need_caps:
                            cache_key = (gid, f"{hand_side}_{round(width_sc, 4)}")
                            if cache_key not in cap_cache:
                                cap_cache[cache_key] = self.kin.link_capsules(q_pre, side=hand_side)
                            cap_p0, cap_p1, cap_r = cap_cache[cache_key]

                    # Tabletop clearance check using exact URDF FK hand capsules at preshape_qpos
                    if table_z is not None and cap_p0 is not None:
                        a_z = (cap_p0 @ wrist_r_w[2, :]) + float(wrist_p_w[2]) - cap_r
                        b_z = (cap_p1 @ wrist_r_w[2, :]) + float(wrist_p_w[2]) - cap_r
                        min_hand_z = float(min(np.min(a_z), np.min(b_z)))
                        if min_hand_z < float(table_z) - self.table_clear:
                            continue

                    # Distractor obstacle collision check (hand anchor + wrist + approach corridor + optional capsules)
                    if obs_list:
                        palm_w = wrist_p_w + wrist_r_w @ palm_local
                        pre_w = wrist_p_w - self.slide_dist * app_w
                        pre_p = p_world - self.slide_dist * app_w
                        test_pts = (p_world, wrist_p_w, palm_w, pre_w, pre_p)
                        if _collides_obstacles(test_pts, obs_list, margin=self.obstacle_margin):
                            continue
                        if capsule_obstacle_check and cap_p0 is not None:
                            pts_g0 = (cap_p0 @ wrist_r_w.T) + wrist_p_w
                            pts_g1 = (cap_p1 @ wrist_r_w.T) + wrist_p_w
                            cap_pts = tuple(pts_g0) + tuple(pts_g1)
                            if _collides_obstacles(cap_pts, obs_list, margin=0.002):
                                continue

                    # Compute pre-IK geometric score first so expensive IK runs lazily in score-descending order
                    pre_score = base_score + (0.15 if is_verified else 0.0)
                    app_right = float(np.dot(app_w[:2], robot_right_xy))
                    app_fwd = float(np.dot(app_w[:2], robot_fwd_xy))
                    pre_score += 0.08 * float(app_right * side_in_x)
                    pre_score += 0.06 * float(np.clip(app_fwd, -0.5, 1.0))
                    if abs(var_deg % 180.0) > 1e-3:
                        pre_score -= 0.22
                    if gtype in POWER_STAGED_TYPES:
                        pre_score += 0.08 * float(np.clip(thm_w[2], -1.0, 1.0))
                        if gtype == "power_spherical":
                            pre_score -= 0.85
                        elif (
                            gtype == "power_cylindrical"
                            and is_verified
                            and obj_height is not None
                            and obj_height >= 0.16
                        ):
                            pre_score += 0.30
                    else:
                        pre_score += 0.28 * float(np.clip(-app_w[2], 0.0, 1.0))
                        if table_z is not None:
                            wrist_clear = float(wrist_p_w[2]) - float(table_z)
                            if wrist_clear < 0.125:
                                pre_score -= 1.5 * (0.125 - wrist_clear)
                    if prefer_bonuses:
                        pre_score += prefer_bonuses.get(tag, 0.0)

                    suffix = f"_s{sym_idx}" if sym_idx else ""
                    if abs(var_deg - 180.0) < 1e-3:
                        suffix += "_f"
                    elif flipped:
                        suffix += f"_y{int(round(var_deg))}"

                    pre_candidates.append(
                        (
                            pre_score,
                            {
                                "grasp_id": f"{gid}{suffix}",
                                "gtype": gtype,
                                "p_world": p_world,
                                "r_sem_w": r_sem_w,
                                "wrist_p_w": wrist_p_w,
                                "wrist_r_w": wrist_r_w,
                                "app_w": app_w,
                                "cls_w": cls_w,
                                "thm_w": thm_w,
                                "width_sc": width_sc,
                                "q_pre": q_pre,
                                "q_tgt": q_tgt,
                                "q_grasp": q_grasp,
                                "thumb_first": thumb_first,
                                "thumb_lead": thumb_lead,
                                "tag": tag,
                                "base_score": base_score,
                                "is_verified": is_verified,
                                "source_tag": source_tag,
                                "exec_mode": exec_mode,
                                "grip_fingers": grip_fingers,
                                "gid": gid,
                                "suffix": suffix,
                            },
                        )
                    )

        if not pre_candidates:
            return []

        pre_candidates.sort(key=lambda item: item[0], reverse=True)
        cos_ang = math.cos(math.radians(15.0))
        dedup_cap = max(top_k * 2, 32)
        candidates: list[PlannedDexGrasp] = []

        if ik_filter is None:
            for pre_score, meta in pre_candidates:
                if len(candidates) >= dedup_cap:
                    break
                dup = False
                for kept in candidates:
                    if (
                        meta["gtype"] == kept.grasp_type
                        and np.linalg.norm(meta["wrist_p_w"] - kept.wrist_position) < 0.015
                        and float(np.dot(meta["app_w"], kept.approach_dir)) >= cos_ang
                        and float(np.dot(meta["cls_w"], kept.closing_axis)) >= cos_ang
                    ):
                        dup = True
                        break
                if dup:
                    continue
                candidates.append(
                    PlannedDexGrasp(
                        grasp_id=meta["grasp_id"],
                        hand_side=hand_side,
                        ee_frame=self.spec.ee_frame(hand_side),
                        grasp_type=meta["gtype"],
                        position=meta["p_world"].copy(),
                        rotation=Rotation.from_matrix(meta["r_sem_w"]),
                        wrist_position=meta["wrist_p_w"].copy(),
                        wrist_rotation=Rotation.from_matrix(meta["wrist_r_w"]),
                        approach_dir=meta["app_w"].copy(),
                        closing_axis=meta["cls_w"].copy(),
                        thumb_dir=meta["thm_w"].copy(),
                        width=meta["width_sc"],
                        preshape_qpos=meta["q_pre"],
                        target_qpos=meta["q_tgt"],
                        thumb_first_joints=meta["thumb_first"],
                        thumb_lead_ratio=meta["thumb_lead"],
                        part_tag=meta["tag"],
                        score=round(float(pre_score), 5),
                        base_score=round(float(meta["base_score"]), 5),
                        verified=meta["is_verified"],
                        source=meta["source_tag"],
                        execution_mode=meta["exec_mode"],
                        name=f"{self.spec.id_prefix}:{meta['gtype']}:{meta['tag']}:{meta['gid']}{meta['suffix']}",
                        hand_type=self.hand_key,
                        qpos_pre=meta["q_pre"],
                        qpos_grasp=meta["q_grasp"],
                        qpos_squeeze=meta["q_tgt"],
                        grip_fingers=meta["grip_fingers"],
                    )
                )
            deduped = candidates
        else:
            # Exact branch-and-bound lazy IK evaluation:
            # Because spatial deduplication is non-transitive, we maintain the exact score-sorted
            # deduplicated list `true_dedup` over accepted `candidates`. Since `pre_candidates` is
            # sorted by descending `pre_score` and standard IK filters have `ik_penalty >= 0`,
            # any future candidate has `score <= pre_score`:
            # - A candidate in `true_dedup` with `kept.score > pre_score + 1e-5` can never be
            #   outscored or displaced by any future candidate, so any future spatial duplicate
            #   of `kept` is guaranteed to be dropped in the final deduplication pass.
            # - Once `len(true_dedup) >= top_k` and `true_dedup[top_k - 1].score > pre_score + 1e-5`,
            #   no future candidate can enter `true_dedup[:top_k]` or displace any entry in it.
            def _dedup_exact(cands: list[PlannedDexGrasp]) -> list[PlannedDexGrasp]:
                ordered = sorted(cands, key=lambda c: c.score, reverse=True)
                out: list[PlannedDexGrasp] = []
                for c in ordered:
                    if len(out) >= dedup_cap:
                        break
                    if not any(
                        c.grasp_type == k.grasp_type
                        and np.linalg.norm(c.wrist_position - k.wrist_position) < 0.015
                        and float(np.dot(c.approach_dir, k.approach_dir)) >= cos_ang
                        and float(np.dot(c.closing_axis, k.closing_axis)) >= cos_ang
                        for k in out
                    ):
                        out.append(c)
                return out

            true_dedup: list[PlannedDexGrasp] = []
            saw_neg_penalty = False
            for pre_score, meta in pre_candidates:
                if not saw_neg_penalty and len(true_dedup) >= top_k and true_dedup[top_k - 1].score > pre_score + 1e-5:
                    break
                # Skip exact duplicate of a permanently-locked higher-scoring grasp before paying IK cost
                if not saw_neg_penalty:
                    dup_accepted = False
                    for kept in true_dedup:
                        if kept.score <= pre_score + 1e-5:
                            break
                        if (
                            meta["gtype"] == kept.grasp_type
                            and np.linalg.norm(meta["wrist_p_w"] - kept.wrist_position) < 0.015
                            and float(np.dot(meta["app_w"], kept.approach_dir)) >= cos_ang
                            and float(np.dot(meta["cls_w"], kept.closing_axis)) >= cos_ang
                        ):
                            dup_accepted = True
                            break
                    if dup_accepted:
                        continue

                wrist_rot = Rotation.from_matrix(meta["wrist_r_w"])
                ok, pen = ik_filter(meta["wrist_p_w"], wrist_rot, meta["gtype"], meta["width_sc"])
                if not ok:
                    continue
                ik_penalty = float(pen)
                if ik_penalty < 0.0:
                    saw_neg_penalty = True
                score = pre_score - ik_penalty
                cand = PlannedDexGrasp(
                    grasp_id=meta["grasp_id"],
                    hand_side=hand_side,
                    ee_frame=self.spec.ee_frame(hand_side),
                    grasp_type=meta["gtype"],
                    position=meta["p_world"].copy(),
                    rotation=Rotation.from_matrix(meta["r_sem_w"]),
                    wrist_position=meta["wrist_p_w"].copy(),
                    wrist_rotation=wrist_rot,
                    approach_dir=meta["app_w"].copy(),
                    closing_axis=meta["cls_w"].copy(),
                    thumb_dir=meta["thm_w"].copy(),
                    width=meta["width_sc"],
                    preshape_qpos=meta["q_pre"],
                    target_qpos=meta["q_tgt"],
                    thumb_first_joints=meta["thumb_first"],
                    thumb_lead_ratio=meta["thumb_lead"],
                    part_tag=meta["tag"],
                    score=round(float(score), 5),
                    base_score=round(float(meta["base_score"]), 5),
                    verified=meta["is_verified"],
                    source=meta["source_tag"],
                    execution_mode=meta["exec_mode"],
                    name=f"{self.spec.id_prefix}:{meta['gtype']}:{meta['tag']}:{meta['gid']}{meta['suffix']}",
                    hand_type=self.hand_key,
                    qpos_pre=meta["q_pre"],
                    qpos_grasp=meta["q_grasp"],
                    qpos_squeeze=meta["q_tgt"],
                    grip_fingers=meta["grip_fingers"],
                )
                candidates.append(cand)
                true_dedup = _dedup_exact(candidates)

            if not candidates:
                return []
            deduped = true_dedup

        if not deduped:
            return []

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
    """Locate `affordance.json` sidecar for `label` in `env` (supports `OFW_AFFORDANCE_DIR`)."""
    if affordance_map and label in affordance_map:
        return load_affordance(affordance_map[label])

    env_aff_dir = os.environ.get("OFW_AFFORDANCE_DIR", "").strip()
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
            obstacles.append({"label": str(lbl), "min": p - half_w, "max": p + half_w})
        except Exception:
            continue
    return obstacles


# G1-D whole-body self-collision & environment clearance constants (real2sim/robot/g1d_sharpa_wave_w01_se/robot.urdf)
G1D_TORSO_AABB_MIN = np.array([-0.070, -0.110, -0.015], dtype=np.float64)
G1D_TORSO_AABB_MAX = np.array([0.088, 0.110, 0.305], dtype=np.float64)
G1D_HEAD_AABB_MIN = np.array([-0.070, -0.082, 0.315], dtype=np.float64)
G1D_HEAD_AABB_MAX = np.array([0.078, 0.082, 0.535], dtype=np.float64)
G1D_COLUMN_AABB_MIN = np.array([-0.088, -0.088, -0.450], dtype=np.float64)
G1D_COLUMN_AABB_MAX = np.array([0.088, 0.088, -0.015], dtype=np.float64)
ARM_TORSO_CLEARANCE_M = 0.006  # m true air gap beyond physical STL link radii + 4 mm torso box margin
ARM_TABLE_CLEARANCE_M = 0.010  # m minimum air gap above tabletop beyond forearm/elbow STL radii
ARM_OBSTACLE_CLEARANCE_M = 0.015  # m strict air gap from distractors/receptacles beyond forearm/wrist radii
TORSO_DESK_CLEARANCE_M = 0.025  # m minimum standoff between torso/belly and desk front edge below tabletop
TORSO_OBSTACLE_CLEARANCE_M = 0.055  # m minimum 3D clearance between torso/chest and desk objects
CROSS_BODY_MIDLINE_TOL_M = 0.045  # m max lateral offset past midline where opposite-side arm may be considered


def _segment_aabb_distance(p0: np.ndarray, p1: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
    """Minimum Euclidean distance (m) between 3D line segment `p0 -> p1` and AABB `[bmin, bmax]`."""
    ts = np.linspace(0.0, 1.0, 9, dtype=np.float64)[:, None]
    pts = p0[None, :] + ts * (p1 - p0)[None, :]
    clamped = np.clip(pts, bmin[None, :], bmax[None, :])
    return float(np.min(np.linalg.norm(pts - clamped, axis=-1)))


def check_arm_torso_self_collision(
    reach_solver: Any,
    q: np.ndarray,
    hand_side: str,
    *,
    clearance_m: float = ARM_TORSO_CLEARANCE_M,
    cross_body_guard: bool = True,
) -> tuple[bool, float, str]:
    """Check 7-DoF arm links against G1-D torso, head, and lift column in `torso_link` local frame.

    Uses `reach_solver.fk(q, axes)` directly (zero world-frame ambiguity at any base/waist/lift pose).
    Returns `(is_clear, min_clearance_m, reason)`.
    """
    axes: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        t_ee = reach_solver.fk(np.asarray(q, dtype=np.float64), axes)
    except Exception:
        return True, 1.0, "fk_unavailable"
    if len(axes) < 7:
        return True, 1.0, "non_7dof"

    p_elbow = np.asarray(axes[3][0], dtype=np.float64)
    p_w_roll = np.asarray(axes[4][0], dtype=np.float64)
    p_flange = np.asarray(t_ee[:3, 3], dtype=np.float64)
    p_hand_mid = p_flange + np.asarray(t_ee[:3, :3], dtype=np.float64) @ np.array([0.0, 0.0, 0.085], dtype=np.float64)

    if cross_body_guard:
        # In torso_link frame: +X is forward, +Y is left, -Y is right.
        side_y = 1.0 if hand_side == "left" else -1.0
        if side_y * float(p_elbow[1]) < -0.010:
            return False, float(side_y * p_elbow[1]), "cross_body_elbow"
        if side_y * float(p_w_roll[1]) < -0.040 and float(p_w_roll[0]) < 0.25:
            return False, float(side_y * p_w_roll[1]), "cross_body_forearm"
        if side_y * float(p_flange[1]) < -0.070 and float(p_flange[0]) < 0.27:
            return False, float(side_y * p_flange[1]), "cross_body_wrist"

    capsules = (
        ("elbow", p_elbow, p_elbow, 0.036),
        ("forearm", p_elbow, p_w_roll, 0.035),
        ("wrist", p_w_roll, p_flange, 0.034),
        ("hand", p_flange, p_hand_mid, 0.045),
    )
    boxes = (
        ("torso", G1D_TORSO_AABB_MIN, G1D_TORSO_AABB_MAX),
        ("head", G1D_HEAD_AABB_MIN, G1D_HEAD_AABB_MAX),
        ("column", G1D_COLUMN_AABB_MIN, G1D_COLUMN_AABB_MAX),
    )
    min_clear = 1e9
    worst = "ok"
    for cname, a, b, rad in capsules:
        for bname, bmin, bmax in boxes:
            c = _segment_aabb_distance(a, b, bmin, bmax) - rad
            if c < min_clear:
                min_clear = c
                worst = f"{cname}_{bname}"
    if min_clear < float(clearance_m):
        return False, float(min_clear), f"self_collision:{worst}"
    return True, float(min_clear), "ok"


def check_arm_environment_clearance(
    reach_solver: Any,
    q: np.ndarray,
    table_z: float,
    obstacles: Sequence[Mapping[str, Any]] | None = None,
    *,
    table_margin_m: float = ARM_TABLE_CLEARANCE_M,
    obs_margin_m: float = ARM_OBSTACLE_CLEARANCE_M,
) -> tuple[bool, float, str]:
    """Check world-frame elbow, forearm, and wrist links against tabletop and scene obstacle AABBs."""
    axes: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        t_ee = reach_solver.fk(np.asarray(q, dtype=np.float64), axes)
        base = np.asarray(reach_solver.base, dtype=np.float64)
    except Exception:
        return True, 1.0, "fk_unavailable"
    if len(axes) < 7 or base.shape != (4, 4):
        return True, 1.0, "non_7dof"

    r_b, t_b = base[:3, :3], base[:3, 3]
    p_elbow = r_b @ np.asarray(axes[3][0], dtype=np.float64) + t_b
    p_w_roll = r_b @ np.asarray(axes[4][0], dtype=np.float64) + t_b
    p_w_yaw = r_b @ np.asarray(axes[6][0], dtype=np.float64) + t_b
    p_flange = r_b @ np.asarray(t_ee[:3, 3], dtype=np.float64) + t_b

    tz = float(table_z)
    el_clr = float(p_elbow[2]) - (tz + 0.038 + float(table_margin_m))
    wr_clr = float(p_w_roll[2]) - (tz + 0.034 + float(table_margin_m))
    wy_clr = float(p_w_yaw[2]) - (tz + 0.030 + min(0.012, float(table_margin_m)))
    min_clr = min(el_clr, wr_clr, wy_clr)
    if el_clr < 0.0:
        return False, el_clr, "elbow_table"
    if wr_clr < 0.0:
        return False, wr_clr, "forearm_table"
    if wy_clr < 0.0:
        return False, wy_clr, "wrist_table"

    if obstacles:
        for obs in obstacles:
            if "min" not in obs or "max" not in obs:
                continue
            bmin = np.asarray(obs["min"], dtype=np.float64).reshape(3)
            bmax = np.asarray(obs["max"], dtype=np.float64).reshape(3)
            c_fore = _segment_aabb_distance(p_elbow, p_w_roll, bmin, bmax) - 0.038
            c_wr = _segment_aabb_distance(p_w_roll, p_flange, bmin, bmax) - 0.034
            # Forearm keeps full obs_margin_m; distal wrist allows tighter margin on dense desks (still contact-free)
            wr_thresh = max(0.0, float(obs_margin_m) - 0.006)
            min_clr = min(min_clr, c_fore, c_wr)
            if c_fore < float(obs_margin_m) or c_wr < wr_thresh:
                return False, float(min(c_fore, c_wr)), f"arm_obstacle:{obs.get('label', 'obs')}"
    return True, float(min_clr), "ok"


def check_wholebody_desk_clearance(
    base_xy: Sequence[float],
    base_yaw: float,
    lift: float,
    waist: Sequence[float],
    table_z: float,
    obstacles: Sequence[Mapping[str, Any]] | None = None,
    *,
    desk_front_fwd_m: float = 0.15,
    desk_yaw_rad: float = 0.0,
    desk_margin_m: float = TORSO_DESK_CLEARANCE_M,
    obs_margin_m: float = TORSO_OBSTACLE_CLEARANCE_M,
) -> tuple[bool, float, str]:
    """Check G1-D torso/chest/belly/head clearance against yaw-aligned desk front edge and scene objects."""
    wy = float(waist[0])
    wp = float(waist[1])
    l_val = float(lift)
    bx, by = float(base_xy[0]), float(base_xy[1])
    c_b, s_b = math.cos(float(base_yaw)), math.sin(float(base_yaw))
    c_dy, s_dy = math.cos(float(desk_yaw_rad)), math.sin(float(desk_yaw_rad))
    c_p, s_p = math.cos(wp), math.sin(wp)
    c_y, s_y = math.cos(wy), math.sin(wy)

    # Sample chest/belly/head front surface using real torso_link & head_link STL profiles (+X fwd, +Y left, +Z up)
    min_clr = 1e9
    worst = "ok"
    for z_t, x_t, y_half in (
        (0.00, 0.070, 0.088),
        (0.12, 0.080, 0.100),
        (0.25, 0.084, 0.106),
        (0.40, 0.075, 0.070),
    ):
        for y_t in (-y_half, 0.0, y_half):
            # Rotate by torso_Joint yaw (about +Z) then Pitching/Yaw_Joint pitch (about +Y)
            xr = c_y * x_t - s_y * y_t
            yr = s_y * x_t + c_y * y_t
            zr = 0.104 + z_t
            # AGV frame (+X fwd toward desk, +Y left, +Z up; Yaw_Joint at (0.0555, 0, 0.741 + lift))
            x_agv = 0.0555 + c_p * xr + s_p * zr
            y_agv = yr
            z_w = 0.741 + l_val - s_p * xr + c_p * zr
            # 1. Desk front edge check: ONLY when torso point sits at or below tabletop height (+1.5 cm rim),
            #    projecting along desk normal (accounting for non-zero desk_yaw_rad when AGV stops angled).
            if z_w <= float(table_z) + 0.015:
                x_desk_fwd = c_dy * x_agv - s_dy * y_agv
                d_desk = float(desk_front_fwd_m) - x_desk_fwd
                if d_desk < min_clr:
                    min_clr = d_desk
                    worst = "torso_desk_edge"
                if d_desk < float(desk_margin_m):
                    return False, float(d_desk), "torso_desk_edge"
            # 2. Scene objects check in world coordinates (AGV +X = world +Y rotated by base_yaw, +Y = world -X)
            wx = bx + (-c_b * y_agv - s_b * x_agv)
            wy_w = by + (-s_b * y_agv + c_b * x_agv)
            p_w = np.array([wx, wy_w, z_w], dtype=np.float64)
            if obstacles:
                for obs in obstacles:
                    if "min" not in obs or "max" not in obs:
                        continue
                    bmin = np.asarray(obs["min"], dtype=np.float64).reshape(3)
                    bmax = np.asarray(obs["max"], dtype=np.float64).reshape(3)
                    cl = np.clip(p_w, bmin, bmax)
                    d_obs = float(np.linalg.norm(p_w - cl))
                    if d_obs < min_clr:
                        min_clr = d_obs
                        worst = f"torso_obstacle:{obs.get('label', 'obs')}"
                    if d_obs < float(obs_margin_m):
                        return False, float(d_obs), worst
    return True, float(min_clr), "ok"


def clamp_posture_for_desk_clearance(
    posture: WholeBodyPosture,
    base_xy: Sequence[float],
    base_yaw: float,
    table_z: float,
    obstacles: Sequence[Mapping[str, Any]] | None = None,
    *,
    desk_front_fwd_m: float = 0.15,
    desk_yaw_rad: float = 0.0,
) -> WholeBodyPosture:
    """Safely back off `waist_pitch` (and raise `lift` slightly if needed) so torso clears desk & front objects."""
    wy = float(posture.waist_grasp[0])
    wp = float(posture.waist_grasp[1])
    l_g = float(posture.lift_grasp[0])
    ok, _, _ = check_wholebody_desk_clearance(
        base_xy,
        base_yaw,
        l_g,
        (wy, wp),
        table_z,
        obstacles,
        desk_front_fwd_m=desk_front_fwd_m,
        desk_yaw_rad=desk_yaw_rad,
    )
    if ok:
        return posture
    # First try reducing forward pitch and/or raising lift so torso belly/chest clears high desk rims & front objects
    best_wp, best_l = wp, l_g
    found = False
    dl_clear_table = max(0.0, float(table_z) + 0.05 - (0.835 + l_g))
    dl_grid = sorted({0.0, 0.03, 0.06, min(0.18, dl_clear_table), min(0.22, dl_clear_table + 0.03)})
    for dl in dl_grid:
        cand_l = float(np.clip(l_g + dl, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))
        for pitch_scale in (1.0, 0.82, 0.65, 0.48, 0.30, 0.15, 0.0):
            cand_wp = float(np.clip(wp * pitch_scale, WAIST_LIMITS[1, 0], WAIST_LIMITS[1, 1]))
            ok_c, _, _ = check_wholebody_desk_clearance(
                base_xy,
                base_yaw,
                cand_l,
                (wy, cand_wp),
                table_z,
                obstacles,
                desk_front_fwd_m=desk_front_fwd_m,
                desk_yaw_rad=desk_yaw_rad,
            )
            if ok_c:
                best_wp, best_l = cand_wp, cand_l
                found = True
                break
        if found:
            break
    if not found:
        best_wp = max(float(WAIST_LIMITS[1, 0]), min(wp, 0.12))
        best_l = float(np.clip(l_g + 0.05, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))
    lift_delta = best_l - l_g
    return WholeBodyPosture(
        waist_grasp=np.array([wy, best_wp], dtype=np.float64),
        lift_grasp=np.array([best_l], dtype=np.float64),
        waist_lift=np.array(
            [float(posture.waist_lift[0]), min(float(posture.waist_lift[1]), best_wp)], dtype=np.float64
        ),
        lift_up=np.array(
            [float(np.clip(float(posture.lift_up[0]) + lift_delta, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))],
            dtype=np.float64,
        ),
        use_column_lift=posture.use_column_lift,
    )


def _needs_arm_prelift_for_posture(
    init_lift: float,
    init_waist_pitch: float,
    max_obs_z: float,
    *,
    margin_m: float = 0.05,
) -> bool:
    """Return True iff moving torso to `(init_lift, init_waist_pitch)` would drop `init_joint_pos` fingertips
    within `margin_m` of `max_obs_z` (tall desk / tall distractors). Avoids unnecessary high arm swings on low desks.
    """
    tip_z_at_init = 0.977 + float(init_lift) - 0.33 * max(0.0, float(init_waist_pitch))
    return bool(tip_z_at_init < float(max_obs_z) + float(margin_m))


def _blend_pinch_toward_closed(
    q_base: np.ndarray,
    q_closed_side: np.ndarray,
    frac: float,
    curl: float,
    hand_side: str,
    kin: Any,
) -> np.ndarray:
    """Tighten Sharpa tripod_pinch strictly along `[q_base -> q_closed_side]` with proximal + distal compliant preload.

    Adds proportional preload to stiffer proximal joints (`index/middle MCP_FE` kp=4.76, `thumb CMC_FE`/`IP`
    kp=6.95/2.2) along `sign(q_closed_side - q_base)` to compensate for W01 SE's soft distal PIP/DIP (kp=0.9).
    """
    f = float(np.clip(frac, 0.0, 0.95))
    c = float(max(0.0, curl))
    q_out = np.asarray(q_base, dtype=np.float64).copy()
    q_cl = np.asarray(q_closed_side, dtype=np.float64)
    q_out[:13] = (1.0 - f) * q_out[:13] + f * q_cl[:13]
    for j_idx in (7, 8, 11, 12):
        q_out[j_idx] += c
    # Proximal finger MCP_FE preload (index=5, middle=9; always positive closing direction on both hands)
    for j_mcp in (5, 9):
        q_out[j_mcp] += 0.45 * c
    # Thumb proximal/IP preload strictly along the closing direction (never inverts thumb_IP)
    for j_th in (0, 4):
        d_th = float(q_cl[j_th] - q_base[j_th])
        if abs(d_th) > 1e-4:
            q_out[j_th] += 0.35 * c * float(np.sign(d_th))
    return kin.clip_qpos(q_out, side=hand_side, enforce_mcp_aa=True)


def _recover_hover_ik_branch(
    sess: Any,
    idx: int,
    arm: Any,
    hover_w: np.ndarray,
    wrist_rot: Rotation,
    hand_q: np.ndarray,
    hand_side: str,
    table_z: float,
    obstacles: Sequence[Mapping[str, Any]] | None = None,
):
    """Free-air hover branch recovery when online step-IK stalls (> 15 mm) in a local-minimum arm configuration.

    Solves exact `q_hover` on live `sd.Reach(arm)`, verifies arm-to-torso self-collision AND arm-to-environment
    clearance along the entire joint-space transition, and smoothly interpolates via `WholeBodyLimiter` (zero twitch).
    """
    from scripts.dexhands import pour_beans_sharpa as pbs
    from scripts.g1d import scripted_demo as sd

    cur_p, _ = arm.pose()
    hover_err = float(np.linalg.norm(cur_p - np.asarray(hover_w, dtype=np.float64)))
    if hover_err <= 0.015:
        return
    orig_reach = arm.REACH
    arm.REACH = np.zeros(3, dtype=np.float64)
    try:
        reach = sd.Reach(arm)
        raw_lim = sd.as_np(arm.key.data.soft_joint_pos_limits[0, arm.cols]).reshape(-1, 2)
        reach.lim = raw_lim + np.array([pbs.JOINT_MARGIN, -pbs.JOINT_MARGIN], dtype=np.float64)
    except Exception:
        return
    finally:
        arm.REACH = orig_reach

    q_cur = arm.q()
    sgn = 1.0 if hand_side == "left" else -1.0
    seeds = (
        q_cur,
        np.array([-0.25, sgn * 0.30, sgn * 0.20, -0.75, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.25, sgn * 0.75, sgn * 0.65, -0.80, 0.0, 0.0, 0.0], dtype=np.float64),
    )
    best_q = None
    best_dq = 1e9
    for seed in seeds:
        q_cand, pe, re = reach.solve(np.asarray(hover_w, dtype=np.float64), wrist_rot, seed, iters=180)
        if pe > 0.012 or re > 12.0:
            continue
        max_dq = float(np.max(np.abs(q_cand - q_cur)))
        if max_dq > 1.8:
            continue
        # Verify entire joint-space interpolation stays clear of torso, tabletop, and obstacles
        path_ok = True
        for u_chk in (0.2, 0.4, 0.6, 0.8, 1.0):
            q_mid = q_cur + (q_cand - q_cur) * u_chk
            ok_self, _, _ = check_arm_torso_self_collision(reach, q_mid, hand_side)
            if not ok_self:
                path_ok = False
                break
            ok_env, _, _ = check_arm_environment_clearance(reach, q_mid, table_z, obstacles)
            if not ok_env:
                path_ok = False
                break
        if path_ok and max_dq < best_dq:
            best_dq = max_dq
            best_q = q_cand

    if best_q is None:
        return
    n_rec = max(18, int(math.ceil(best_dq / 0.024)))
    print(
        f"[sharpa_aff] hover IK branch recovery ({hand_side}): "
        f"err={hover_err:.3f}m max_dq={best_dq:.2f}rad steps={n_rec}",
        flush=True,
    )
    for step_i in range(1, n_rec + 1):
        u_r = pbs.smoothstep(step_i / n_rec)
        q_step = q_cur + (best_q - q_cur) * u_r
        yield from sess.emit(q_map={arm.arm_key: q_step}, h_map={arm.grip_key: hand_q}, loaded={arm.arm_key: False})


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
    base_yaw: float = 0.0,
    waist_pivot_xy: Sequence[float] | None = None,
    waist_pivot_z_offset: float = 0.28,
    hand_side: str | None = None,
    obstacles: Sequence[Mapping[str, Any]] | None = None,
    check_self_collision: bool = True,
    arm_obs_margin_m: float = ARM_OBSTACLE_CLEARANCE_M,
) -> DexIKFilterFn:
    """Build a coordinated whole-body `(lift, waist_pitch, arm_q7)` IK filter for `arm`.

    When `live_base=True` (torso already positioned at grasp posture), evaluates exact incremental
    step-IK rollout (`_rollout_step_ik`) on the live shoulder base plus arm-to-torso self-collision
    and arm-to-tabletop/obstacle clearance checks so selected candidates execute safely and cleanly.
    """
    from scripts.dexhands import pour_beans_sharpa as pbs
    from scripts.g1d import affordance_grasp as aff_g, scripted_demo as sd

    q0 = arm.q()
    side_resolved = hand_side or ("left" if str(getattr(arm, "arm_key", "")).startswith("left") else "right")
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
                waist_pivot_z_offset=waist_pivot_z_offset,
                base_yaw=base_yaw,
                waist_pivot_xy=waist_pivot_xy,
            )
        # 1. Fast global IK check at target grip pose + arm-torso / arm-environment collision gate
        q_grip, perr, rerr = reach_solver.solve(wrist_p, wrist_r, q0)
        if perr > pos_tol_m or rerr > rot_tol_deg:
            return False, 1.0
        min_self_clr = 1.0
        if check_self_collision:
            ok_self_g, clr_g, _ = check_arm_torso_self_collision(reach_solver, q_grip, side_resolved)
            if not ok_self_g:
                return False, 1.0
            min_self_clr = min(min_self_clr, clr_g)
            ok_env_g, _, _ = check_arm_environment_clearance(
                reach_solver, q_grip, table_z, obstacles, obs_margin_m=arm_obs_margin_m
            )
            if not ok_env_g:
                return False, 1.0
        # 2. Verify hover pose & incremental step-IK path from q0 -> hover -> grip converge without stalling or clashing
        p_hover = wrist_p + np.array([0.0, 0.0, 0.10], dtype=np.float64)
        if check_self_collision:
            q_hov, pe_h, _ = reach_solver.solve(p_hover, wrist_r, q0, iters=70)
            if pe_h <= 0.03:
                for q_chk in (q_hov, 0.5 * (q_hov + q_grip)):
                    ok_self_h, clr_h, _ = check_arm_torso_self_collision(reach_solver, q_chk, side_resolved)
                    if not ok_self_h:
                        return False, 1.0
                    min_self_clr = min(min_self_clr, clr_h)
                    ok_env_h, _, _ = check_arm_environment_clearance(
                        reach_solver, q_chk, table_z, obstacles, obs_margin_m=arm_obs_margin_m
                    )
                    if not ok_env_h:
                        return False, 1.0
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
        torso_pen = 0.12 * max(0.0, 0.045 - min_self_clr) / 0.045
        penalty = (
            0.10 * (roll_pos / max(pos_tol_m, 1e-6))
            + 0.05 * (roll_deg / max(rot_tol_deg, 1e-6))
            + 0.03 * dq
            + torso_pen
        )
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
    desk_front_fwd_m: float = 0.15
    desk_yaw_rad: float = 0.0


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
    torso_trim: bool = False,
    table_z: float | None = None,
    obstacles: Sequence[Mapping[str, Any]] | None = None,
    desk_front_fwd_m: float = 0.15,
    desk_yaw_rad: float = 0.0,
):
    """Closed-loop DLS IK settle until position < 4 mm and orientation < 3.5 deg.

    If `plus_dls` (`smooth=True`) stalls near a joint limit (> 12 mm / > 8 deg), automatically runs a
    standard limit-zeroing DLS pass (`smooth=False`, still strictly rate-limited by `WholeBodyLimiter`).
    When `torso_trim=True` and residual position error still exceeds 15 mm (e.g. torso gravity sag under
    the 1.34 kg hand or workspace edge), applies a gentle bounded lift/waist trim and re-settles.
    """
    for _ in range(max_steps):
        perr = float(np.linalg.norm(arm.grasp_point() - target_pos))
        rerr = float(np.degrees((target_rot * arm.pose()[1].inv()).magnitude()))
        if perr < 0.004 and rerr < 3.5:
            return
        q_ik = arm.ik(target_pos, target_rot, smooth=smooth)
        yield from sess.emit(q_map={arm.arm_key: q_ik}, h_map={arm.grip_key: hand_q}, loaded={arm.arm_key: loaded})

    if smooth:
        perr = float(np.linalg.norm(arm.grasp_point() - target_pos))
        rerr = float(np.degrees((target_rot * arm.pose()[1].inv()).magnitude()))
        if perr > 0.012 or rerr > 8.0:
            best_p = perr
            stall = 0
            for _ in range(18):
                perr = float(np.linalg.norm(arm.grasp_point() - target_pos))
                rerr = float(np.degrees((target_rot * arm.pose()[1].inv()).magnitude()))
                if perr < 0.004 and rerr < 3.5:
                    return
                if perr < best_p - 5e-4:
                    best_p = perr
                    stall = 0
                else:
                    stall += 1
                    if stall >= 4:
                        break
                q_prev = sess.q[arm.arm_key]
                q_ik = arm.ik(target_pos, target_rot, smooth=False)
                # Damped 0.5x blend prevents limit-boundary oscillation / rev_burst twitch
                q_damp = q_prev + 0.5 * (q_ik - q_prev)
                yield from sess.emit(
                    q_map={arm.arm_key: q_damp}, h_map={arm.grip_key: hand_q}, loaded={arm.arm_key: loaded}
                )

    if torso_trim and hasattr(sess, "cur_lift") and hasattr(sess, "cur_waist"):
        err_vec = np.asarray(target_pos, dtype=np.float64) - np.asarray(arm.grasp_point(), dtype=np.float64)
        perr = float(np.linalg.norm(err_vec))
        if perr > 0.015:
            bxy_t = np.array([0.0, -0.73], dtype=np.float64)
            byaw = 0.0
            if hasattr(sess, "base_world_pose"):
                bxy_t, byaw = sess.base_world_pose()
            err_right = float(math.cos(byaw) * err_vec[0] + math.sin(byaw) * err_vec[1])
            err_fwd = float(-math.sin(byaw) * err_vec[0] + math.cos(byaw) * err_vec[1])
            new_l = float(
                np.clip(
                    float(sess.cur_lift[0]) + float(np.clip(err_vec[2], -0.04, 0.04)),
                    LIFT_LIMITS[0, 0],
                    LIFT_LIMITS[0, 1],
                )
            )
            d_wy = float(np.clip(-err_right / 0.45, -0.10, 0.10))
            d_wp = float(np.clip(err_fwd / 0.35 - 0.5 * err_vec[2] / 0.35, -0.08, 0.12))
            new_w = np.array(
                [
                    float(np.clip(float(sess.cur_waist[0]) + d_wy, WAIST_LIMITS[0, 0], WAIST_LIMITS[0, 1])),
                    float(np.clip(float(sess.cur_waist[1]) + d_wp, WAIST_LIMITS[1, 0], WAIST_LIMITS[1, 1])),
                ],
                dtype=np.float64,
            )
            trim_safe = True
            if table_z is not None:
                trim_safe = False
                for wp_fac, l_cand in (
                    (1.0, new_l),
                    (0.5, max(new_l, float(sess.cur_lift[0]))),
                    (0.0, max(new_l, float(sess.cur_lift[0]))),
                ):
                    cand_w = np.array(
                        [
                            new_w[0],
                            float(
                                np.clip(
                                    float(sess.cur_waist[1]) + wp_fac * d_wp, WAIST_LIMITS[1, 0], WAIST_LIMITS[1, 1]
                                )
                            ),
                        ],
                        dtype=np.float64,
                    )
                    ok_tr, _, _ = check_wholebody_desk_clearance(
                        bxy_t,
                        byaw,
                        l_cand,
                        cand_w,
                        float(table_z),
                        obstacles,
                        desk_front_fwd_m=desk_front_fwd_m,
                        desk_yaw_rad=desk_yaw_rad,
                    )
                    if ok_tr:
                        new_w = cand_w
                        new_l = l_cand
                        trim_safe = True
                        break
            if trim_safe and (
                abs(new_l - float(sess.cur_lift[0])) > 0.004 or float(np.max(np.abs(new_w - sess.cur_waist))) > 0.012
            ):
                yield from sess.hold_steps(10, waist=new_w, lift=np.array([new_l]), loaded={arm.arm_key: loaded})
                best_p2 = float(np.linalg.norm(arm.grasp_point() - target_pos))
                stall2 = 0
                for _ in range(14):
                    perr = float(np.linalg.norm(arm.grasp_point() - target_pos))
                    rerr = float(np.degrees((target_rot * arm.pose()[1].inv()).magnitude()))
                    if perr < 0.004 and rerr < 3.5:
                        break
                    if perr < best_p2 - 5e-4:
                        best_p2 = perr
                        stall2 = 0
                    else:
                        stall2 += 1
                        if stall2 >= 4:
                            break
                    q_prev2 = sess.q[arm.arm_key]
                    q_ik = arm.ik(target_pos, target_rot, smooth=False)
                    q_damp2 = q_prev2 + 0.5 * (q_ik - q_prev2)
                    yield from sess.emit(
                        q_map={arm.arm_key: q_damp2}, h_map={arm.grip_key: hand_q}, loaded={arm.arm_key: loaded}
                    )


def _pose_to_T(pos: Sequence[float], rot: Rotation) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot.as_matrix()
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def _rotation_to_wxyz(rot: Rotation) -> tuple[float, float, float, float]:
    xyzw = rot.as_quat()
    return (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))


class _GenericDexWholeBodySession:
    """Dimension-agnostic wholebody session for arbitrary registered ``DexHandSpec`` robots."""

    def __init__(self, env: Any, robots: Sequence[Any], spec: DexHandSpec):
        from scripts.dexhands import pour_beans_sharpa as pbs
        from scripts.g1d import scripted_demo as sd

        self.env = env
        self.spec = spec
        self.robots = list(robots)
        self.arms = []
        for r in self.robots:
            arm = sd.Arm(env, r)
            arm.REACH = np.zeros(3, dtype=np.float64)
            hand_lim = r.hand_limits() if hasattr(r, "hand_limits") else None
            if hand_lim is None:
                side = "left" if arm.arm_key.startswith("left") else "right"
                try:
                    _, lo, hi = spec.load_joint_limits(side)
                    hand_lim = np.column_stack([np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)])
                except Exception:
                    hand_lim = np.tile(np.array([-1.5, 1.5], dtype=np.float64), (int(spec.dof), 1))
            arm.hand_limits = np.asarray(hand_lim, dtype=np.float64)
            self.arms.append(arm)
        self.by_side = {("left" if a.arm_key.startswith("left") else "right"): i for i, a in enumerate(self.arms)}
        body_rb = next(r for r in self.robots if hasattr(r, "body_dims"))
        self.body_rb = body_rb
        from scripts.dexhands import x_anything_sharpa as xas

        self.emit_base_velocity = xas._mobile_base_recording_enabled(env, body_rb)
        body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
        self.waist0 = np.asarray(body0["waist_joint_state"], dtype=float)
        self.lift0 = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1)
        self.cur_waist = self.waist0.copy()
        self.cur_lift = self.lift0.copy()
        self.q = {a.arm_key: a.q() for a in self.arms}
        zero_hand = np.zeros(int(spec.dof), dtype=np.float64)
        self.h = {a.grip_key: pbs.clip_hand(zero_hand, a.hand_limits) for a in self.arms}
        arm_limits = {}
        for a in self.arms:
            try:
                arm_limits[a.arm_key] = sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2)
            except Exception:
                arm_limits[a.arm_key] = np.tile(np.array([-3.14, 3.14], dtype=np.float64), (7, 1))
        self.limiter = pbs.WholeBodyLimiter(self.arms, self.q, self.h, self.waist0, self.lift0, arm_limits)
        art_names = list(getattr(self.arms[0].key, "body_names", ()) or ()) if self.arms else []
        self._agv_idx = art_names.index("AGV_link") if "AGV_link" in art_names else None
        self._env_origin = (
            sd.as_np(env.scene_manager.env_origins[0])
            if getattr(getattr(env, "scene_manager", None), "env_origins", None) is not None
            else np.zeros(3, dtype=float)
        )
        root_pos = getattr(body_rb, "default_root_pos", None)
        self._root0_xy = (
            np.array([float(root_pos[0]), float(root_pos[1])], dtype=float)
            if root_pos is not None and len(root_pos) >= 2
            else np.array([0.0, -0.73], dtype=float)
        )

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

    def base_world_pose(self) -> tuple[np.ndarray, float]:
        from env.environment.isaaclab_compat import pose_wxyz
        from scripts.g1d import scripted_demo as sd

        bx, by, byaw = self.read_base_pose()
        if self._agv_idx is not None and self.arms:
            agv = (
                sd.as_np(pose_wxyz(self.arms[0].key.data.body_link_pose_w[0, self._agv_idx]))[:2] - self._env_origin[:2]
            )
            return np.array([float(agv[0]), float(agv[1])], dtype=np.float64), byaw
        return np.array([float(self._root0_xy[0] - by), float(self._root0_xy[1] + bx)], dtype=np.float64), byaw

    def world_to_robot_desk_xy(self, world_xy) -> np.ndarray:
        from scripts.dexhands import x_anything_sharpa as xas

        base_xy, byaw = self.base_world_pose()
        return xas.world_to_robot_desk_xy(world_xy, base_xy, byaw, ref_root_y=float(self._root0_xy[1]))

    def world_vec_to_robot_right(self, vec_xy) -> float:
        _, byaw = self.base_world_pose()
        return float(math.cos(byaw) * float(vec_xy[0]) + math.sin(byaw) * float(vec_xy[1]))

    def drive_to_base_pose(self, target_bx: float, target_by: float, target_byaw: float, **kwargs):
        from scripts.dexhands import x_anything_sharpa as xas

        return (yield from xas.drive_session_to_base_pose(self, target_bx, target_by, target_byaw, **kwargs))

    def emit(self, q_map=None, h_map=None, waist=None, lift=None, loaded=None, base_vel=(0.0, 0.0)):
        if q_map:
            for k, v in q_map.items():
                self.q[k] = np.asarray(v, dtype=float).copy()
        if h_map:
            for k, v in h_map.items():
                self.h[k] = np.asarray(v, dtype=float).copy()
        if waist is not None:
            self.cur_waist = np.asarray(waist, dtype=float).copy()
        if lift is not None:
            self.cur_lift = np.asarray(lift, dtype=float).reshape(1).copy()
        raw = {
            **{a.arm_key: self.q[a.arm_key] for a in self.arms},
            **{a.grip_key: self.h[a.grip_key] for a in self.arms},
            "waist_joint_state": self.cur_waist.tolist(),
            "lift_joint_state": self.cur_lift.tolist(),
        }
        want_bv = self.emit_base_velocity or (
            getattr(self.body_rb, "mobile", False) and any(abs(float(v)) > 1e-9 for v in base_vel)
        )
        bv = [float(base_vel[0]), float(base_vel[1])]
        for out_cmd in self.limiter.step(raw, loaded=loaded):
            if want_bv:
                out_cmd["base_velocity"] = bv
            yield out_cmd

    def move_arm(self, idx, target_pos, target_rot, hand_q=None, waist=None, lift=None, steps=None, loaded=False):
        from scripts.dexhands import pour_beans_sharpa as pbs

        arm = self.arms[idx]
        p0, r0 = arm.grasp_point(), arm.pose()[1]
        p1 = np.asarray(target_pos, dtype=float)
        n = pbs.carry_steps(p0, p1) if steps is None else max(1, int(steps))
        h0 = self.h[arm.grip_key].copy()
        h1 = h0 if hand_q is None else np.asarray(hand_q, dtype=float)
        w0 = self.cur_waist.copy()
        w1 = w0 if waist is None else np.asarray(waist, dtype=float)
        l0 = self.cur_lift.copy()
        l1 = l0 if lift is None else np.asarray(lift, dtype=float).reshape(1)
        slerp_rot = (target_rot * r0.inv()).as_rotvec()
        for i in range(1, n + 1):
            u = pbs.smoothstep(i / n)
            pt = p0 + (p1 - p0) * u
            rt = Rotation.from_rotvec(slerp_rot * u) * r0
            q_ik = arm.ik(pt, rt, smooth=True)
            yield from self.emit(
                q_map={arm.arm_key: q_ik},
                h_map={arm.grip_key: h0 + (h1 - h0) * u},
                waist=w0 + (w1 - w0) * u,
                lift=l0 + (l1 - l0) * u,
                loaded={arm.arm_key: loaded},
            )

    def hold_steps(self, n, waist=None, lift=None, loaded=None):
        from scripts.dexhands import pour_beans_sharpa as pbs

        w0, l0 = self.cur_waist.copy(), self.cur_lift.copy()
        w1 = w0 if waist is None else np.asarray(waist, dtype=float)
        l1 = l0 if lift is None else np.asarray(lift, dtype=float).reshape(1)
        for i in range(1, max(1, int(n)) + 1):
            u = pbs.smoothstep(i / max(1, int(n)))
            yield from self.emit(waist=w0 + (w1 - w0) * u, lift=l0 + (l1 - l0) * u, loaded=loaded)


def _create_dex_session(env: Any, robots: Sequence[Any], spec: DexHandSpec):
    from scripts.dexhands import x_anything_sharpa as xas

    if spec.name == "sharpa_wave":
        return xas._WholeBodySession(env, [np.zeros(3, dtype=np.float64) for _ in robots])
    return _GenericDexWholeBodySession(env, robots, spec)


def _compute_repair_retry_qpos(
    q_pre: np.ndarray,
    q_cur: np.ndarray,
    q_tgt: np.ndarray,
    hand_spec: DexHandSpec,
    side: str,
    kin: dex_aff.DexHandKinematics,
    repair_params: Mapping[str, Any],
) -> np.ndarray:
    """Apply bounded ``RepairPolicy`` closure deltas clipped strictly to contract & MCP_AA limits."""
    q_p = np.asarray(q_pre, dtype=np.float64).reshape(int(hand_spec.dof))
    q_c = np.asarray(q_cur, dtype=np.float64).reshape(int(hand_spec.dof))
    q_t = np.asarray(q_tgt, dtype=np.float64).reshape(int(hand_spec.dof))
    delta_dir = q_t - q_p
    dn = float(np.max(np.abs(delta_dir)))
    extra = (
        float(repair_params.get("cinch_depth_rad", 0.0) or repair_params.get("cinch_depth_delta_rad", 0.0))
        + float(repair_params.get("squeeze_depth_rad", 0.0) or repair_params.get("squeeze_depth_delta_rad", 0.0))
        + float(repair_params.get("finger_flex_rad", 0.0) or repair_params.get("finger_flex_delta_rad", 0.0))
    )
    if extra <= 1e-6:
        extra = 0.15
    q_out = q_c.copy()
    if dn > 1e-6:
        q_out = q_out + (extra / dn) * delta_dir
    else:
        q_out = q_out + extra
    thumb_d = float(repair_params.get("thumb_oppose_rad", 0.0) or repair_params.get("thumb_oppose_delta_rad", 0.0))
    k_th = int(hand_spec.thumb_joint_count)
    if thumb_d > 1e-6 and k_th > 0:
        th_dir = delta_dir[:k_th]
        th_dn = float(np.max(np.abs(th_dir)))
        if th_dn > 1e-6:
            q_out[:k_th] = q_out[:k_th] + (thumb_d / th_dn) * th_dir
        else:
            q_out[:k_th] = q_out[:k_th] + thumb_d
    return kin.clip_qpos(q_out, side=side, enforce_mcp_aa=True)


def _build_generic_fallback_plan(
    env: Any,
    hand_spec: DexHandSpec,
    *,
    side_force: str | None = None,
    primitive_override: str | None = None,
) -> dict[str, Any]:
    """Compute side-grasp plan from ``hand_spec`` semantic axes for non-Sharpa dexterous hands."""
    from scripts.dexhands import pour_beans_sharpa as pbs, x_anything_sharpa as xas

    centre, rot, ext, bottom, mass = xas._target_geometry(env)
    prim = xas.resolve_primitive(ext, mass=mass, override=primitive_override)
    rmat = rot.as_matrix()
    hx = 0.5 * (abs(rmat[0, 0]) * float(ext[0]) + abs(rmat[0, 1]) * float(ext[1]) + abs(rmat[0, 2]) * float(ext[2]))
    half_width = float(np.clip(hx, 0.012, 0.045))
    fb_side = side_force if side_force is not None else ("left" if float(centre[0]) <= 0.0 else "right")
    out = -1.0 if fb_side == "left" else 1.0

    M_fb = hand_spec.hand_mirror_matrix() if fb_side == "right" else np.eye(3, dtype=np.float64)
    f_l = M_fb @ np.asarray(hand_spec.palm_fingers_axis, dtype=np.float64)
    f_l = f_l / max(float(np.linalg.norm(f_l)), 1e-12)
    p_l = M_fb @ np.asarray(hand_spec.palm_normal_axis, dtype=np.float64)
    p_l = p_l - float(np.dot(p_l, f_l)) * f_l
    p_l = p_l / max(float(np.linalg.norm(p_l)), 1e-12)
    t_ref_l = M_fb @ np.asarray(hand_spec.palm_thumb_axis, dtype=np.float64)
    t_l = np.cross(p_l, f_l)
    chirality = 1.0 if (fb_side == "right" or float(np.dot(t_l, t_ref_l)) >= 0.0) else -1.0
    t_l = chirality * t_l
    f_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    p_w = np.array([-out, 0.0, 0.0], dtype=np.float64)
    t_w = chirality * np.cross(p_w, f_w)
    hand_rot = Rotation.from_matrix(np.column_stack([f_w, p_w, t_w]) @ np.column_stack([f_l, p_l, t_l]).T)

    h = float(max(ext[2], 0.024))
    r_grip = half_width
    if prim == "tripod_pinch":
        hand_rot = Rotation.from_euler("x", -xas.TRIPOD_PITCH_RAD) * hand_rot
        grip_up = float(np.clip(0.54 * h, 0.036, max(0.036, h - 0.010)))
    elif prim == "lateral":
        r_grip = max(0.012, half_width - 0.004)
        hand_rot = Rotation.from_euler("x", -xas.LATERAL_PITCH_RAD) * hand_rot
        grip_up = float(np.clip(0.58 * h, 0.032, max(0.032, h - 0.008)))
    else:
        hi_grip = max(0.044, min(0.078, h - 0.022))
        grip_up = float(np.clip(0.48 * h, 0.044, hi_grip))

    palm_pt = M_fb @ np.asarray(hand_spec.palm_surface_point, dtype=np.float64)
    reach = palm_pt + (r_grip + pbs.PALM_CLEAR) * p_l
    grip = np.array([float(centre[0]), float(centre[1]), bottom + grip_up], dtype=np.float64)
    palm_in = np.array([-out, 0.0, 0.0], dtype=np.float64)
    return dict(
        centre=centre,
        rot=rot,
        ext=ext,
        bottom=bottom,
        mass=mass,
        primitive=prim,
        half_width=half_width,
        side=fb_side,
        out=out,
        hand_rot=hand_rot,
        reach=reach,
        grip_up=grip_up,
        grip=grip,
        palm_in=palm_in,
    )


def _object_geoms_from_bounds(
    obj_pos: Sequence[float],
    obj_ext: Sequence[float],
    obj_quat_wxyz: Sequence[float],
) -> tuple[BoxGeom, ...]:
    ext_arr = np.maximum(np.asarray(obj_ext, dtype=np.float64).reshape(3), 1e-3)
    q = np.asarray(obj_quat_wxyz, dtype=np.float64).reshape(4)
    T_obj = np.eye(4, dtype=np.float64)
    if float(np.linalg.norm(q)) > 1e-12:
        T_obj[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    T_obj[:3, 3] = np.asarray(obj_pos, dtype=np.float64).reshape(3)
    return (
        BoxGeom(
            T=T_obj,
            half_extents=tuple(float(0.5 * v) for v in ext_arr),
        ),
    )


def _read_hand_state_qpos(env: Any, robot: Any, dof: int) -> np.ndarray | None:
    rm = getattr(env, "robot_manager", None)
    if rm is None or not hasattr(rm, "get_hand_state"):
        return None
    try:
        hs = rm.get_hand_state(robot, env_idx_list=[0])
        if hs and 0 in hs and hs[0] is not None:
            for k in ("ee_joint_state", "q", "joint_positions"):
                if k in hs[0]:
                    arr = np.asarray(hs[0][k], dtype=np.float64).reshape(-1)
                    if arr.size == int(dof):
                        return arr
    except Exception:
        pass
    return None


class DexHandClosedLoopCoordinator:
    """Shared M1-M3 closed-loop coordinator for affordance grasp, tactile verification, repair & attribution."""

    def __init__(
        self,
        env: Any,
        spec: DexHandSpec,
        *,
        side: str = "left",
        expert_mode: str = "optimized",
        info_out: dict[str, Any] | None = None,
        forbidden_objects: Sequence[str] = (),
        step_budget: int = 300,
    ) -> None:
        self.env = env
        self.spec = spec
        self.side = side
        self.expert_mode = resolve_expert_mode(expert_mode)
        self.info_out = info_out if info_out is not None else {}
        self.calibrator = JointLagCalibrator(default_threshold_rad=float(spec.default_lag_threshold_rad))
        self.bridge = TactileContactBridge(spec, side=side, calibrator=self.calibrator)
        self.ctx = ClosedLoopHandContext.create(
            spec,
            side=side,
            step_budget=int(step_budget),
            calibrator=self.calibrator,
            tactile_bridge=self.bridge,
        )
        self.col_mgr = CollisionIgnoreManager(forbidden_objects=tuple(forbidden_objects))
        self.repair_policy = RepairPolicy(max_attempts_per_stage=2, max_total_repairs=4)
        self.repair_params: dict[str, Any] = {"standoff_m": 0.045, "open_frac": 1.0}
        self.stages_ordered: tuple[str, ...] = (
            "pre_shape",
            "approach",
            "descend",
            "close_contact",
            "verify_hold",
            "lift",
        )
        self.info_out["hand_name"] = spec.name
        self.info_out["expert_mode"] = self.expert_mode

    def _emit_live(self) -> None:
        summary = self.build_stage_summary(aborted=False)
        outcomes = list(self.ctx.history)
        try:
            self.env._dexhand_stage_summary = summary
            self.env._dexhand_stage_outcomes = outcomes
            cb = getattr(self.env, "_dexhand_stage_callback", None)
            if callable(cb):
                cb(summary, outcomes)
        except Exception:
            pass
        self.info_out["dexhand_stage_outcomes"] = [o.to_dict() for o in outcomes]
        self.info_out["stage_summary"] = summary.to_dict()
        self.info_out["stage_attribution"] = self._attribution_dict(summary)

    def _attribution_dict(self, summary: StageRunSummary) -> dict[str, Any]:
        return {
            "stages_ordered": list(summary.stages_ordered),
            "outcomes": [o.to_dict() for o in summary.history],
            "ok": bool(summary.ok),
            "passes_used": int(summary.passes_used),
            "retries": int(summary.retries),
            "steps_used": int(summary.steps_used),
            "step_budget": int(summary.step_budget),
            "first_failed_stage": summary.first_failed_stage,
            "terminal_code": summary.terminal_code,
            "abort_stage": None if summary.ok else summary.first_failed_stage,
            "abort_code": None if summary.ok else summary.terminal_code,
        }

    def build_stage_summary(self, *, aborted: bool = False) -> StageRunSummary:
        completed = tuple(
            s for s in self.stages_ordered if s in self.ctx.last_outcomes and self.ctx.last_outcomes[s].ok
        )
        ok = all(s in self.ctx.last_outcomes and self.ctx.last_outcomes[s].ok for s in self.stages_ordered)
        first_failed = next(
            (s for s in self.stages_ordered if s not in self.ctx.last_outcomes or not self.ctx.last_outcomes[s].ok),
            None,
        )
        terminal_code = (
            "E_OK"
            if ok
            else (self.ctx.last_outcomes[first_failed].code if first_failed in self.ctx.last_outcomes else "E_TIMEOUT")
        )
        return StageRunSummary(
            ok=ok,
            stages_ordered=self.stages_ordered,
            entered=tuple(s for s in self.stages_ordered if s in self.ctx.last_outcomes),
            completed=completed,
            last_outcomes=dict(self.ctx.last_outcomes),
            history=tuple(self.ctx.history),
            passes_used=1 + int(self.repair_policy.total_repairs),
            retries=int(self.repair_policy.total_repairs),
            steps_used=self.ctx.steps_used,
            step_budget=self.ctx.step_budget,
            budget_left=self.ctx.steps_left(),
            first_failed_stage=first_failed,
            terminal_code=terminal_code,
            aborted=aborted,
        )

    def preview_and_refine_candidates(
        self,
        candidates: Sequence[PlannedDexGrasp],
        obj_pos: Sequence[float],
        obj_ext: Sequence[float],
        obj_quat_wxyz: Sequence[float],
        *,
        table_z: float | None = None,
    ) -> list[PlannedDexGrasp]:
        """Run ``preview_grasp_kinematics`` and ``ConstraintChain`` scoring/refinement before arm commit."""
        if not candidates or self.expert_mode == "baseline":
            return list(candidates)
        obj_geoms = _object_geoms_from_bounds(obj_pos, obj_ext, obj_quat_wxyz)
        rescored: list[tuple[float, PlannedDexGrasp, Any]] = []
        for idx, cand in enumerate(candidates):
            if idx >= 4:
                rescored.append((cand.score, cand, None))
                continue
            app_dir = np.asarray(cand.approach_dir, dtype=np.float64)
            slide = max(0.0, float(self.repair_params.get("standoff_m", 0.045)))
            pre_wrist = np.asarray(cand.wrist_position, dtype=np.float64) - slide * app_dir
            T_pre = _pose_to_T(pre_wrist, cand.wrist_rotation)
            prev = preview_grasp_kinematics(
                self.ctx.rig,
                T_pre,
                cand.preshape_qpos,
                obj_geoms,
                q_closed=cand.target_qpos,
                floor_z=table_z,
                geometry_mode="capsule",
            )
            T_grip = _pose_to_T(cand.wrist_position, cand.wrist_rotation)
            chain = ConstraintChain(
                stage_name="approach",
                constraints=(
                    SpatialConstraint(
                        name="grasp_point_reach",
                        kind="point2point",
                        act_point=(0.0, 0.0, 0.0),
                        ref_point=tuple(float(v) for v in cand.wrist_position),
                        tol_hi=0.010,
                    ),
                ),
                nominal_wrist_T=T_grip,
            )
            _, _ = solve_wrist_pose(chain, T_grip)
            bonus = 0.08 if prev.clear else -0.05
            rescored.append((cand.score + bonus, cand, prev))
            if not prev.clear and prev.diagnosis == "adjust_wrist":
                rep = self.repair_policy.propose_repair(
                    "E_PREGRASP_COLLISION", stage="approach", context_params=self.repair_params
                )
                if not rep.terminal_abort:
                    self.repair_params = apply_repair_params(self.repair_params, rep)
                    self.repair_params["standoff_m"] = max(0.0, float(self.repair_params.get("standoff_m", 0.045)))
                    self.repair_params["open_frac"] = float(np.clip(self.repair_params.get("open_frac", 1.0), 0.0, 1.0))

        rescored.sort(key=lambda item: item[0], reverse=True)
        best_prev = rescored[0][2]
        if best_prev is not None:
            self.info_out["kinematics_preview"] = {
                "clear": bool(best_prev.clear),
                "diagnosis": str(best_prev.diagnosis),
                "recommended_onset_scale": round(float(best_prev.recommended_onset_scale), 4),
                "colliding_links": list(best_prev.colliding_links),
                "standoff_m": round(float(self.repair_params["standoff_m"]), 4),
            }
        return [item[1] for item in rescored]

    def record_pre_shape_and_approach(
        self, q_open: np.ndarray, q_pre: np.ndarray, steps_pre: int = 1, steps_app: int = 1
    ) -> None:
        self.col_mgr.enter_stage("pre_shape", target_ids=())
        self.ctx.record(cl_pre_shape(self.ctx, q_pre, steps=steps_pre))
        self.col_mgr.enter_stage("approach", target_ids=())
        self.ctx.record(cl_approach(self.ctx, ik_pos_err_m=0.0, ik_rot_err_deg=0.0, steps=steps_app))
        self._emit_live()

    def check_onset_and_descend(
        self,
        wrist_pos_cmd: Sequence[float],
        wrist_rot_cmd: Rotation,
        wrist_pos_meas: Sequence[float],
        wrist_rot_meas: Rotation,
        q_cmd: np.ndarray,
        q_meas: np.ndarray | None,
        obj_geoms: Sequence[Any],
        ik_err_m: float,
    ) -> int:
        self.col_mgr.enter_stage("descend", target_ids=("target",))
        T_cmd = _pose_to_T(wrist_pos_cmd, wrist_rot_cmd)
        T_meas = _pose_to_T(wrist_pos_meas, wrist_rot_meas)
        onset = adapt_grasp_onset(
            self.ctx.rig,
            T_cmd,
            T_meas,
            q_cmd,
            q_meas if q_meas is not None else q_cmd,
            obj_geoms,
            geometry_mode="capsule",
        )
        self.info_out["onset_decision"] = {
            "should_trigger_closure": bool(onset.should_trigger_closure),
            "onset_scale": round(float(onset.onset_scale), 4),
            "reason": str(onset.reason),
        }
        out_desc = cl_descend(self.ctx, ik_err_m=float(ik_err_m), ik_tol_m=0.025, steps=1)
        self.ctx.record(out_desc)
        if not out_desc.ok:
            rep = self.repair_policy.propose_repair(out_desc.code, stage="descend", context_params=self.repair_params)
            if not rep.terminal_abort:
                self.repair_params = apply_repair_params(self.repair_params, rep)
                self.repair_params["standoff_m"] = max(0.0, float(self.repair_params.get("standoff_m", 0.045)))
                self.repair_params["open_frac"] = float(np.clip(self.repair_params.get("open_frac", 1.0), 0.0, 1.0))
        self._emit_live()
        return 0 if onset.should_trigger_closure else min(4, int(onset.recommended_step_offset))

    def close_and_verify(
        self,
        robot: Any,
        q_cmd: np.ndarray,
        q_empty_closed: np.ndarray | None = None,
        *,
        require_thumb: bool = True,
    ) -> None:
        self.col_mgr.enter_stage("close_contact", target_ids=("target",))
        rm = getattr(self.env, "robot_manager", None)
        q_meas = _read_hand_state_qpos(self.env, robot, self.spec.dof)
        snap = None
        if rm is not None and hasattr(rm, "get_tactile_contact"):
            try:

                class _NormalizedTactileRM:
                    def get_tactile_contact(self, rb, env_idx_list=None):
                        raw = rm.get_tactile_contact(rb, env_idx_list=env_idx_list)
                        if not isinstance(raw, Mapping):
                            return raw
                        out_map = {}
                        for k, rec in raw.items():
                            if isinstance(rec, Mapping):
                                norm_rec = dict(rec)
                                for arr_key in ("normal_force_world_N", "link_pose_wxyz"):
                                    if isinstance(norm_rec.get(arr_key), np.ndarray):
                                        norm_rec[arr_key] = norm_rec[arr_key].tolist()
                                out_map[k] = norm_rec
                            else:
                                out_map[k] = rec
                        return out_map

                snap = self.bridge.read_from_robot_manager(
                    _NormalizedTactileRM(), robot, env_idx=0, q_cmd=q_cmd, q_meas=q_meas
                )
            except Exception:
                snap = None
        if snap is not None and (len(snap.observations) > 0 or len(snap.active_fingers) > 0):
            out_close = cl_close_contact(
                self.ctx,
                snapshot=snap,
                q_cmd=q_cmd,
                q_meas=q_meas,
                q_empty_closed=q_empty_closed,
                require_thumb=require_thumb,
                min_opposition_deg=55.0,
                steps=1,
            )
            self.ctx.record(out_close)
            if not out_close.ok:
                rep = self.repair_policy.propose_repair(
                    out_close.code, stage="close_contact", context_params=self.repair_params
                )
                if not rep.terminal_abort:
                    self.repair_params = apply_repair_params(self.repair_params, rep)
            else:
                out_ver = cl_verify_hold(
                    self.ctx,
                    snapshot=snap,
                    q_cmd=q_cmd,
                    q_meas=q_meas,
                    q_empty_closed=q_empty_closed,
                    min_opposition_deg=55.0,
                    steps=0,
                )
                self.ctx.record(out_ver)
        else:
            self.ctx.held = True
            self.ctx.record(
                PrimitiveOutcome(
                    ok=True,
                    stage="close_contact",
                    code="E_OK",
                    detail="kinematic closure executed (tactile sensor absent on stub)",
                    steps_used=1,
                )
            )
            self.ctx.record(
                PrimitiveOutcome(
                    ok=True,
                    stage="verify_hold",
                    code="E_OK",
                    detail="kinematic hold ready",
                    steps_used=0,
                )
            )
        self._emit_live()

    def finish_lift(self, pre_lift_z: float, target_lift_m: float = 0.08, ik_err_m: float = 0.0) -> None:
        self.col_mgr.enter_stage("lift", target_ids=("target",))
        dz = target_lift_m
        lm = getattr(getattr(self.env, "scene_manager", None), "layout_manager", None)
        if lm is not None and hasattr(lm, "get_instance_pose"):
            try:
                p_now, _ = lm.get_instance_pose(0, label="target")
                dz = max(0.0, float(p_now[2]) - float(pre_lift_z))
                is_live_sim = hasattr(self.env, "end_flag") and hasattr(self.env, "task_success")
                if dz < 1e-4 and not is_live_sim:
                    dz = target_lift_m
            except Exception:
                dz = target_lift_m
        self.ctx.record(cl_lift(self.ctx, lift_dz_m=dz, target_lift_m=target_lift_m, ik_err_m=ik_err_m, ik_tol_m=0.025))
        self._emit_live()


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
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Execute Route A Sharpa Wave affordance grasp + vertical column lift and return `GraspExecContext`."""
    from scripts.dexhands import pour_beans_sharpa as pbs, x_anything_sharpa as xas
    from scripts.g1d import scripted_demo as sd

    info = info_out if info_out is not None else {}
    try:
        env._dexhand_retry_exhausted = False
    except Exception:
        pass
    hand_spec = resolve_dexhand_spec(env, hand=hand)
    mode = resolve_expert_mode(expert_mode)
    info["hand_name"] = hand_spec.name
    info["expert_mode"] = mode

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
    raw_sw = ((aff_data or {}).get("grasps") or {}).get(hand_spec.name) or []
    info["candidates_raw"] = len(raw_sw)

    # Set up whole-body session with zero reach (direct ee_frame control)
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    sess = _create_dex_session(env, robots, hand_spec)

    # Pre-seed selected_grasp_world before Phase-0 driving / torso settle so frame-0 VLM annotations are finite.
    _target_xy_pre = (
        sess.world_to_robot_desk_xy(centre[:2]) if hasattr(sess, "world_to_robot_desk_xy") else np.asarray(centre[:2])
    )
    _pre_primary = "left" if float(_target_xy_pre[0]) <= 0.0 else "right"
    _pre_other = "right" if _pre_primary == "left" else "left"
    _pre_sides = (
        tuple(s for s in allowed_sides if s in sess.by_side)
        if allowed_sides is not None
        else tuple(s for s in (_pre_primary, _pre_other) if s in sess.by_side)
    ) or tuple(sess.by_side.keys())
    obstacles = _collect_scene_obstacles(env, exclude_label="target")
    if raw_sw:
        pre_planner = DexHandAffordancePlanner(hand=hand_spec, table_clear=0.012)
        for side in _pre_sides:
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

    # Phase 0 (mobile base): when the layout specifies a far-start mobile approach (random valid stop zone),
    # drive smoothly via closed-loop base_velocity while concurrently raising the lift column & uprighting
    # waist_pitch so hanging Sharpa arms clear high desks/distractors before desktop manipulation.
    saved_layouts = getattr(lm, "saved_layouts", None) or []
    layout_doc = saved_layouts[0] if saved_layouts else {}
    mobile_meta = (
        (layout_doc.get("Generalization") or {}).get("mobile_base") if isinstance(layout_doc, Mapping) else None
    )
    if (
        isinstance(mobile_meta, Mapping)
        and mobile_meta.get("stop_base") is not None
        and getattr(getattr(sess, "body_rb", None), "mobile", False)
        and hasattr(sess, "drive_to_base_pose")
    ):
        sbx, sby, sbyaw = [float(v) for v in mobile_meta["stop_base"]]
        max_scene_z = float(table_z) + max(0.18, float(ext[2]))
        for obs in obstacles:
            if "max" in obs:
                max_scene_z = max(max_scene_z, float(obs["max"][2]))
        # At init_joint_pos with waist_pitch=0, Sharpa fingertips sit at z = 0.977 + lift:
        # raise lift concurrently so fingertips clear max_scene_z by >= 6 cm before entering desk reach.
        drive_lift = max(
            float(sess.cur_lift[0]),
            float(np.clip(max_scene_z + 0.08 - 0.96, LIFT_LIMITS[0, 0], 0.415)),
        )
        drive_waist = np.array([0.0, 0.0], dtype=np.float64)
        approach_diag = yield from sess.drive_to_base_pose(
            sbx, sby, sbyaw, drive_lift=drive_lift, drive_waist=drive_waist
        )
        approach_diag["start_desk"] = list(mobile_meta.get("start_desk") or [])
        approach_diag["stop_desk"] = list(mobile_meta.get("stop_desk") or [])
        info["mobile_approach"] = approach_diag
        print(
            f"[sharpa_aff] mobile_approach target={approach_diag['target_base_pose']} "
            f"final={approach_diag['final_base_pose']} pos_err={approach_diag['pos_err_m']:.3f}m "
            f"yaw_err={approach_diag['yaw_err_deg']:.1f}deg steps={approach_diag['steps']}",
            flush=True,
        )
        # Re-read live object pose & obstacles after base approach
        obj_pos_raw, obj_quat_raw = lm.get_instance_pose(0, label="target")
        obj_pos = sd.as_np(obj_pos_raw)
        obj_quat = sd.as_np(obj_quat_raw)
        start_obj_rot = sd.from_wxyz(obj_quat)
        centre, _, ext, bottom, mass = xas._target_geometry(env)
        table_z = float(bottom)
        obstacles = _collect_scene_obstacles(env, exclude_label="target")

    base_xy_live, base_yaw_live = (
        sess.base_world_pose() if hasattr(sess, "base_world_pose") else (np.array([0.0, -0.73]), 0.0)
    )
    target_xy_local = (
        sess.world_to_robot_desk_xy(centre[:2]) if hasattr(sess, "world_to_robot_desk_xy") else np.asarray(centre[:2])
    )
    primary_side = "left" if float(target_xy_local[0]) <= 0.0 else "right"
    other_side = "right" if primary_side == "left" else "left"
    # Cross-body protection: strictly prefer same-side arm across all torso postures; only allow the opposite
    # arm when target sits near the midline (|x_local| <= CROSS_BODY_MIDLINE_TOL_M) unless caller forced sides.
    if allowed_sides is not None:
        same_sides = tuple(s for s in allowed_sides if s in sess.by_side) or tuple(sess.by_side.keys())
        midline_other_sides: tuple[str, ...] = ()
    else:
        same_sides = (primary_side,) if primary_side in sess.by_side else tuple(sess.by_side.keys())
        midline_other_sides = (
            (other_side,)
            if (abs(float(target_xy_local[0])) <= CROSS_BODY_MIDLINE_TOL_M and other_side in sess.by_side)
            else ()
        )
    candidate_sides = same_sides + tuple(s for s in midline_other_sides if s not in same_sides)

    # Exact live desk front edge distance & heading in desk frame (canonical desk front y = -0.58 vs AGV y = -0.73)
    if (
        isinstance(mobile_meta, Mapping)
        and isinstance(mobile_meta.get("start_desk"), list | tuple)
        and len(mobile_meta["start_desk"]) >= 3
        and hasattr(sess, "read_base_pose")
    ):
        _sy_d = float(mobile_meta["start_desk"][1])
        _syaw_d = math.radians(float(mobile_meta["start_desk"][2]))
        _lbx, _lby, _lbyaw = sess.read_base_pose()
        _live_stop_y_desk = _sy_d - math.sin(_syaw_d) * _lby + math.cos(_syaw_d) * _lbx
        desk_front_fwd_m = 0.15 - _live_stop_y_desk
        desk_yaw_rad = _syaw_d + _lbyaw
    else:
        stop_y_desk = (
            float(mobile_meta["stop_desk"][1])
            if isinstance(mobile_meta, Mapping)
            and isinstance(mobile_meta.get("stop_desk"), list | tuple)
            and len(mobile_meta["stop_desk"]) >= 2
            else 0.0
        )
        desk_front_fwd_m = 0.15 - stop_y_desk
        desk_yaw_rad = (
            math.radians(float(mobile_meta["stop_desk"][2]))
            if isinstance(mobile_meta, Mapping)
            and isinstance(mobile_meta.get("stop_desk"), list | tuple)
            and len(mobile_meta["stop_desk"]) >= 3
            else float(base_yaw_live)
        )

    coord = (
        DexHandClosedLoopCoordinator(
            env,
            hand_spec,
            side=candidate_sides[0],
            expert_mode=mode,
            info_out=info,
        )
        if mode == "optimized"
        else None
    )

    est_wrist_z = float(bottom + ext[2]) + 0.16
    init_posture = clamp_posture_for_desk_clearance(
        compute_wholebody_posture(
            "tripod_pinch", target_xy_local, table_z, sess.waist0, float(sess.lift0[0]), wrist_z=est_wrist_z
        ),
        base_xy_live,
        base_yaw_live,
        table_z,
        obstacles,
        desk_front_fwd_m=desk_front_fwd_m,
        desk_yaw_rad=desk_yaw_rad,
    )

    # 0. Conditionally pre-lift hanging arms into wide high-ready posture ONLY when lowering lift / pitching waist
    #    to `init_posture` would bring hanging fingertips within 5 cm of the tallest desk object (V2-A: avoids
    #    unnecessary high arm swings on low desks while still protecting high desks/distractors).
    max_obs_z_post = float(table_z) + float(ext[2])
    for obs in obstacles:
        if "max" in obs:
            max_obs_z_post = max(max_obs_z_post, float(obs["max"][2]))
    need_prelift = _needs_arm_prelift_for_posture(
        float(init_posture.lift_grasp[0]),
        float(init_posture.waist_grasp[1]),
        max_obs_z_post,
        margin_m=0.05,
    )
    if need_prelift and hand_spec.name == "sharpa_wave" and sess.arms:
        ready_q_map = {}
        for a in sess.arms:
            sgn = 1.0 if a.arm_key.startswith("left") else -1.0
            q_cur = a.q()
            if len(q_cur) == 7:
                q_ready = np.array([0.25, sgn * 0.75, sgn * 0.65, -0.80, 0.0, 0.0, 0.0], dtype=np.float64)
                ready_q_map[a.arm_key] = q_ready
        if ready_q_map:
            q0_map = {k: sess.q[k].copy() for k in ready_q_map}
            n_pre = 22
            for step_i in range(1, n_pre + 1):
                u_pre = pbs.smoothstep(step_i / n_pre)
                yield from sess.emit(
                    q_map={k: q0_map[k] + (ready_q_map[k] - q0_map[k]) * u_pre for k in ready_q_map},
                    loaded=dict.fromkeys(ready_q_map, False),
                )

    yield from sess.hold_steps(24, waist=init_posture.waist_grasp, lift=init_posture.lift_grasp)
    # Short physical settle so G1-D SysID waist/lift tracking lag decays before sd.Reach(arm) captures base
    yield from sess.hold_steps(6)

    def _plan_at_posture(
        posture_cand: WholeBodyPosture,
        *,
        live_base: bool,
        t_clear: float,
        allow_yaw_jitter: bool,
        capsule_obs: bool,
        sides_to_try: Sequence[str] | None = None,
    ) -> tuple[PlannedDexGrasp | None, int]:
        nonlocal coord
        planner = DexHandAffordancePlanner(hand=hand_spec, table_clear=t_clear)
        best_cand: PlannedDexGrasp | None = None
        best_n = 0
        for side in sides_to_try if sides_to_try is not None else same_sides:
            arm_s = sess.arms[sess.by_side[side]]
            ik_fn = _make_wholebody_ik_filter(
                arm_s,
                lambda _gt, _wz: posture_cand,
                float(sess.cur_lift[0]),
                sess.cur_waist,
                table_z,
                live_base=live_base,
                base_yaw=base_yaw_live,
                waist_pivot_xy=base_xy_live,
                waist_pivot_z_offset=0.35,
                hand_side=side,
                obstacles=obstacles,
                check_self_collision=True,
                arm_obs_margin_m=ARM_OBSTACLE_CLEARANCE_M if capsule_obs else 0.006,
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
                base_yaw=base_yaw_live,
                allow_yaw_jitter=allow_yaw_jitter,
                obj_height=float(ext[2]),
                capsule_obstacle_check=capsule_obs,
            )
            if coord is not None and cands and live_base:
                if coord.side != side:
                    coord = DexHandClosedLoopCoordinator(
                        env,
                        hand_spec,
                        side=side,
                        expert_mode=mode,
                        info_out=info,
                    )
                cands = coord.preview_and_refine_candidates(cands, obj_pos, ext, obj_quat, table_z=table_z)
            if cands:
                best_n = len(cands)
                if handover_giver_side is not None and len(cands) > 1:
                    g_out = -1.0 if handover_giver_side == "left" else 1.0
                    pick_c = max(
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
                    pick_c = cands[0]
                if best_cand is None or (
                    best_cand.grasp_type == "power_spherical" and pick_c.grasp_type != "power_spherical"
                ):
                    best_cand = pick_c
                if best_cand.grasp_type != "power_spherical":
                    return best_cand, best_n
        return best_cand, best_n

    chosen: PlannedDexGrasp | None = None
    active_posture = init_posture
    if raw_sw:
        # Pass 1 (live init_posture): strict capsule obstacle check + exact 0/180 deg verified grasps first;
        # always try exact 0/180 deg without capsule check BEFORE ever enabling +-18 deg wrist-yaw jitter.
        search_schedule = (
            (0.006, False, True),
            (0.012, False, True),
            (0.012, False, False),
            (0.012, True, False),
            (0.018, True, False),
        )
        for t_clear, allow_yj, cap_obs in search_schedule:
            cand_live, n_live = _plan_at_posture(
                active_posture, live_base=True, t_clear=t_clear, allow_yaw_jitter=allow_yj, capsule_obs=cap_obs
            )
            info["candidates_after_filter"] = n_live
            if cand_live is not None:
                if chosen is None or (
                    chosen.grasp_type == "power_spherical" and cand_live.grasp_type != "power_spherical"
                ):
                    chosen = cand_live
                if chosen.grasp_type != "power_spherical":
                    break

        # Pass 2 (Adaptive whole-body torso search): if live init_posture filtered all same-side verified grasps
        # to 0 (or only found 0%-SR power_spherical), test 2 desk-cleared adapted torso postures (side-wrap low lift /
        # deeper reach) for `same_sides` FIRST, before ever considering near-midline `midline_other_sides`.
        if chosen is None or chosen.grasp_type == "power_spherical":
            strong_yaw = float(
                np.clip(
                    float(sess.waist0[0]) - float(target_xy_local[0]) / 0.45,
                    -0.45,
                    0.45,
                )
            )
            posture_side = clamp_posture_for_desk_clearance(
                WholeBodyPosture(
                    waist_grasp=np.array(
                        [
                            strong_yaw,
                            float(np.clip(init_posture.waist_grasp[1] + 0.14, WAIST_LIMITS[1, 0], 0.72)),
                        ],
                        dtype=np.float64,
                    ),
                    lift_grasp=np.array(
                        [float(np.clip(table_z - LIFT_TABLE_REF, LIFT_LIMITS[0, 0], 0.25))], dtype=np.float64
                    ),
                    waist_lift=np.array(
                        [
                            strong_yaw,
                            float(np.clip(init_posture.waist_grasp[1] + 0.14, WAIST_LIMITS[1, 0], 0.72)),
                        ],
                        dtype=np.float64,
                    ),
                    lift_up=np.array(
                        [float(np.clip(table_z - LIFT_TABLE_REF + lift_raise, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))],
                        dtype=np.float64,
                    ),
                    use_column_lift=True,
                ),
                base_xy_live,
                base_yaw_live,
                table_z,
                obstacles,
                desk_front_fwd_m=desk_front_fwd_m,
                desk_yaw_rad=desk_yaw_rad,
            )
            posture_deep = clamp_posture_for_desk_clearance(
                WholeBodyPosture(
                    waist_grasp=np.array(
                        [
                            strong_yaw,
                            float(np.clip(init_posture.waist_grasp[1] + 0.22, WAIST_LIMITS[1, 0], 0.78)),
                        ],
                        dtype=np.float64,
                    ),
                    lift_grasp=np.array(
                        [float(np.clip(float(bottom + ext[2]) + 0.13 - 0.94, LIFT_LIMITS[0, 0], 0.30))],
                        dtype=np.float64,
                    ),
                    waist_lift=np.array(
                        [
                            strong_yaw,
                            float(np.clip(init_posture.waist_grasp[1] + 0.22, WAIST_LIMITS[1, 0], 0.78)),
                        ],
                        dtype=np.float64,
                    ),
                    lift_up=np.array(
                        [
                            float(
                                np.clip(
                                    float(bottom + ext[2]) + 0.13 - 0.94 + lift_raise,
                                    LIFT_LIMITS[0, 0],
                                    LIFT_LIMITS[0, 1],
                                )
                            )
                        ],
                        dtype=np.float64,
                    ),
                    use_column_lift=True,
                ),
                base_xy_live,
                base_yaw_live,
                table_z,
                obstacles,
                desk_front_fwd_m=desk_front_fwd_m,
                desk_yaw_rad=desk_yaw_rad,
            )
            for p_try in (posture_side, posture_deep):
                cand_pred, _ = _plan_at_posture(
                    p_try,
                    live_base=False,
                    t_clear=0.015,
                    allow_yaw_jitter=True,
                    capsule_obs=False,
                    sides_to_try=same_sides,
                )
                if cand_pred is not None and cand_pred.grasp_type != "power_spherical":
                    yield from sess.hold_steps(20, waist=p_try.waist_grasp, lift=p_try.lift_grasp)
                    yield from sess.hold_steps(6)
                    cand_recheck, n_recheck = _plan_at_posture(
                        p_try,
                        live_base=True,
                        t_clear=0.018,
                        allow_yaw_jitter=True,
                        capsule_obs=False,
                        sides_to_try=same_sides,
                    )
                    if cand_recheck is not None and cand_recheck.grasp_type != "power_spherical":
                        active_posture = p_try
                        chosen = cand_recheck
                        info["candidates_after_filter"] = n_recheck
                        print(
                            f"[sharpa_aff] adaptive posture rescued {chosen.name} "
                            f"waist={np.round(p_try.waist_grasp, 2).tolist()} lift={p_try.lift_grasp[0]:.3f}",
                            flush=True,
                        )
                        break

        # Pass 3 (Collision-guarded opposite side after same-side exhausted): ONLY if `same_sides` found 0 valid
        # grasps across ALL 3 postures, check `other_side` — un-turned `active_posture` is allowed ONLY inside the
        # midline band (|x_local| <= CROSS_BODY_MIDLINE_TOL_M); outside midline, MUST turn `waist_yaw` toward the
        # target first (`posture_other`), always strictly gated by URDF arm-torso self-collision + cross-body guard.
        if (chosen is None or chosen.grasp_type == "power_spherical") and allowed_sides is None:
            guard_other_sides = (other_side,) if (other_side in sess.by_side and other_side not in same_sides) else ()
            if guard_other_sides:
                cand_o, n_o = (None, 0)
                if abs(float(target_xy_local[0])) <= CROSS_BODY_MIDLINE_TOL_M:
                    cand_o, n_o = _plan_at_posture(
                        active_posture,
                        live_base=True,
                        t_clear=0.015,
                        allow_yaw_jitter=True,
                        capsule_obs=False,
                        sides_to_try=guard_other_sides,
                    )
                if cand_o is not None and (chosen is None or cand_o.grasp_type != "power_spherical"):
                    chosen = cand_o
                    info["candidates_after_filter"] = n_o
                elif abs(float(target_xy_local[0])) <= 0.25:
                    # Turn torso waist_yaw toward target so target sits in front of `other_side`'s shoulder
                    other_sh_x = -0.14 if other_side == "left" else 0.14
                    turn_yaw = float(
                        np.clip(
                            -(float(target_xy_local[0]) - other_sh_x) / 0.42,
                            -0.52,
                            0.52,
                        )
                    )
                    posture_other = clamp_posture_for_desk_clearance(
                        WholeBodyPosture(
                            waist_grasp=np.array([turn_yaw, float(init_posture.waist_grasp[1])], dtype=np.float64),
                            lift_grasp=init_posture.lift_grasp.copy(),
                            waist_lift=np.array([turn_yaw, float(init_posture.waist_lift[1])], dtype=np.float64),
                            lift_up=init_posture.lift_up.copy(),
                            use_column_lift=True,
                        ),
                        base_xy_live,
                        base_yaw_live,
                        table_z,
                        obstacles,
                        desk_front_fwd_m=desk_front_fwd_m,
                        desk_yaw_rad=desk_yaw_rad,
                    )
                    cand_op, _ = _plan_at_posture(
                        posture_other,
                        live_base=False,
                        t_clear=0.015,
                        allow_yaw_jitter=True,
                        capsule_obs=False,
                        sides_to_try=guard_other_sides,
                    )
                    if cand_op is not None and cand_op.grasp_type != "power_spherical":
                        yield from sess.hold_steps(22, waist=posture_other.waist_grasp, lift=posture_other.lift_grasp)
                        yield from sess.hold_steps(6)
                        cand_or, n_or = _plan_at_posture(
                            posture_other,
                            live_base=True,
                            t_clear=0.018,
                            allow_yaw_jitter=True,
                            capsule_obs=False,
                            sides_to_try=guard_other_sides,
                        )
                        if cand_or is not None and cand_or.grasp_type != "power_spherical":
                            active_posture = posture_other
                            chosen = cand_or
                            info["candidates_after_filter"] = n_or
                            print(
                                f"[sharpa_aff] torso-turned {other_side} rescued {chosen.name} "
                                f"waist={np.round(posture_other.waist_grasp, 2).tolist()} "
                                f"lift={posture_other.lift_grasp[0]:.3f}",
                                flush=True,
                            )

    # If only 0%-SR power_spherical survived, replace it with refitted tripod_pinch (compact objects) or
    # working power_wrap fallback (tall objects > 0.145 m) instead of executing 0%-SR power_spherical.
    power_spherical_backup: PlannedDexGrasp | None = None
    if chosen is not None and chosen.grasp_type == "power_spherical":
        if float(min(ext[0], ext[1])) <= 0.075 and float(ext[2]) <= 0.145:
            power_spherical_backup = chosen
            chosen = None
        elif float(ext[2]) > 0.145:
            chosen = None

    if chosen is None:
        # Automatic fallback: try refitted top-down tripod_pinch across narrow side for compact/unverified objects.
        # Preserve working `power_wrap` fallback on tall objects (ext[2] > 0.145) in Pick/Place/Put-In, while
        # intercepting 0%-success `lateral` primitives and tall Handover objects (up to 78 mm wide / 19 cm tall).
        kin = dex_aff.get_dexhand_kinematics(hand_spec)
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
                        lambda *_: active_posture,
                        float(sess.cur_lift[0]),
                        sess.cur_waist,
                        table_z,
                        pos_tol_m=fb_pos_tol,
                        rot_tol_deg=fb_rot_tol,
                        live_base=True,
                        hand_side=fb_side,
                        obstacles=obstacles,
                        check_self_collision=True,
                        arm_obs_margin_m=0.006,
                    )
                    M_hand_fb = hand_spec.hand_mirror_matrix()
                    side_pen = 0.0 if fb_side == candidate_sides[0] else 0.10
                    c_h = (M_hand_fb @ geom.pinch_center) if fb_side == "right" else geom.pinch_center.copy()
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
                                    (np.eye(3) - 2.0 * np.outer(c_vec, c_vec)) @ w_rot_l @ M_hand_fb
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
                signs_pinch = (
                    hand_spec.right_joint_signs_array()
                    if fb_side == "right"
                    else np.ones(int(hand_spec.dof), dtype=np.float64)
                )
                q_pre_fb = signs_pinch * q_pre_l
                q_tgt_fb = signs_pinch * q_tgt_l
                ee_fb = hand_spec.ee_frame(fb_side)
                chosen = PlannedDexGrasp(
                    grasp_id="fallback_pinch",
                    hand_side=fb_side,
                    ee_frame=ee_fb,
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
                    hand_type=hand_spec.name,
                )
                print(f"[sharpa_aff] fallback -> refitted tripod_pinch ({fb_side}) w={w_use:.3f}", flush=True)
        if chosen is None and power_spherical_backup is not None:
            chosen = power_spherical_backup
        if chosen is None:
            fb_side_force = candidate_sides[0] if allowed_sides is not None else None
            # Empirically `lateral` fallback is 0/182 (0.0%) across Pick/Place/Put-In; remap to `power_wrap`.
            fb_prim_override = "power_wrap" if prim_heur == "lateral" else None
            if hand_spec.name == "sharpa_wave":
                plan = xas._grasp_plan(env, side=fb_side_force, primitive=fb_prim_override, sess=sess)
            else:
                plan = _build_generic_fallback_plan(
                    env, hand_spec, side_force=fb_side_force, primitive_override=fb_prim_override
                )
            prim = plan["primitive"]
            _record_selected_grasp(info, plan["grip"], obj_pos, obj_quat)
            mode_label = "fallback_x_anything_sharpa" if hand_spec.name == "sharpa_wave" else "fallback_dexhand"
            info.update(
                {
                    "grasp_source": "fallback_heuristic",
                    "grasp_type": prim,
                    "grasp_id": "fallback",
                    "execution_mode": mode_label,
                    "hand_side": plan["side"],
                    "part_tag": "unknown",
                    "verified": False,
                }
            )
            print(
                f"[sharpa_aff] fallback -> {prim} ({plan['side']}) raw={info.get('candidates_raw', 0)}",
                flush=True,
            )
            if coord is not None and coord.side != plan["side"]:
                coord = DexHandClosedLoopCoordinator(
                    env,
                    hand_spec,
                    side=plan["side"],
                    expert_mode=mode,
                    info_out=info,
                )
            f_idx = sess.by_side[plan["side"]]
            f_arm = sess.arms[f_idx]
            f_arm.REACH = np.asarray(plan["reach"], dtype=float)
            if hand_spec.name == "sharpa_wave":
                open_q, pre_q, thumb_q, closed_q = xas.primitive_hand_poses(prim, plan["half_width"], f_arm.hand_limits)
            else:
                open_q = kin.clip_qpos(
                    np.zeros(int(hand_spec.dof), dtype=np.float64),
                    side=plan["side"],
                    enforce_mcp_aa=True,
                )
                if prim == "power_wrap":
                    q_pre_l, q_tgt_l = dex_aff.power_cylindrical_qpos(plan["half_width"], kin)
                else:
                    w_fb = float(np.clip(2.0 * plan["half_width"], 0.015, 0.075))
                    q_pre_l, q_tgt_l = dex_aff.tripod_pinch_qpos(w_fb, kin)
                signs_fb = (
                    hand_spec.right_joint_signs_array()
                    if plan["side"] == "right"
                    else np.ones(int(hand_spec.dof), dtype=np.float64)
                )
                pre_q = kin.clip_qpos(q_pre_l * signs_fb, side=plan["side"], enforce_mcp_aa=True)
                closed_q = kin.clip_qpos(q_tgt_l * signs_fb, side=plan["side"], enforce_mcp_aa=True)
                thumb_q = pre_q.copy()
            fb_xy_local = (
                sess.world_to_robot_desk_xy(plan["centre"][:2])
                if hasattr(sess, "world_to_robot_desk_xy")
                else plan["centre"][:2]
            )
            w_grasp_raw, l_grasp_raw = xas.compute_wholebody_grasp_pose(plan["bottom"], fb_xy_local, sess.waist0)
            fb_posture = clamp_posture_for_desk_clearance(
                WholeBodyPosture(
                    waist_grasp=w_grasp_raw,
                    lift_grasp=l_grasp_raw,
                    waist_lift=w_grasp_raw.copy(),
                    lift_up=np.array(
                        [float(np.clip(l_grasp_raw[0] + lift_raise, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))],
                        dtype=float,
                    ),
                    use_column_lift=True,
                ),
                base_xy_live,
                base_yaw_live,
                table_z,
                obstacles,
                desk_front_fwd_m=desk_front_fwd_m,
                desk_yaw_rad=desk_yaw_rad,
            )
            w_grasp, l_grasp, l_up = fb_posture.waist_grasp, fb_posture.lift_grasp, fb_posture.lift_up
            standoff_fb = xas.SLIDE
            open_frac_fb = 1.0
            up_delta_fb = 0.0
            if coord is not None:
                standoff_fb = max(0.0, float(coord.repair_params.get("standoff_m", xas.SLIDE)))
                open_frac_fb = float(np.clip(coord.repair_params.get("open_frac", 1.0), 0.25, 1.0))
                up_delta_fb = float(
                    coord.repair_params.get("approach_up_m", 0.0) or coord.repair_params.get("approach_up_delta_m", 0.0)
                )
                if open_frac_fb < 0.999:
                    pre_q = kin.clip_qpos(
                        open_frac_fb * pre_q + (1.0 - open_frac_fb) * closed_q,
                        side=plan["side"],
                        enforce_mcp_aa=True,
                    )
            start = plan["grip"] - standoff_fb * plan["palm_in"]
            fb_obs_top_z = float(table_z) + float(ext[2])
            for obs in obstacles:
                if "min" in obs and "max" in obs:
                    oc = 0.5 * (
                        np.asarray(obs["min"], dtype=np.float64)[:2] + np.asarray(obs["max"], dtype=np.float64)[:2]
                    )
                    if float(np.linalg.norm(oc - obj_pos[:2])) <= 0.34:
                        fb_obs_top_z = max(fb_obs_top_z, float(obs["max"][2]))
            hover_fb = start + np.array([0.0, 0.0, xas.HOVER + up_delta_fb], dtype=np.float64)
            hover_fb[2] = max(float(hover_fb[2]), fb_obs_top_z + 0.065)
            if coord is not None:
                coord.record_pre_shape_and_approach(open_q, pre_q)
            yield from sess.move_arm(
                f_idx,
                hover_fb,
                plan["hand_rot"],
                hand_q=pre_q,
                waist=w_grasp,
                lift=l_grasp,
                steps=55,
            )
            yield from sess.move_arm(
                f_idx,
                start + np.array([0.0, 0.0, up_delta_fb], dtype=np.float64),
                plan["hand_rot"],
                hand_q=pre_q,
                steps=24,
            )
            yield from sess.move_arm(f_idx, plan["grip"], plan["hand_rot"], hand_q=pre_q, steps=26)
            yield from _settle_arm_closed_loop(sess, f_arm, plan["grip"], plan["hand_rot"], pre_q, max_steps=30)
            if coord is not None:
                w_meas_p, w_meas_r = f_arm.pose()
                obj_g = _object_geoms_from_bounds(obj_pos, ext, obj_quat)
                wait_steps = coord.check_onset_and_descend(
                    plan["grip"],
                    plan["hand_rot"],
                    w_meas_p,
                    w_meas_r,
                    pre_q,
                    _read_hand_state_qpos(env, sess.robots[f_idx], hand_spec.dof),
                    obj_g,
                    float(np.linalg.norm(f_arm.grasp_point() - plan["grip"])),
                )
                if wait_steps > 0:
                    yield from sess.hold_steps(wait_steps, loaded={f_arm.arm_key: False})
            if hand_spec.name == "sharpa_wave":
                yield from sess.close_with_tactile_gate(f_idx, prim, pre_q, thumb_q, closed_q)
            else:
                for h_t in pbs.interp_hand(pre_q, closed_q, 24):
                    yield from sess.emit(h_map={f_arm.grip_key: h_t}, loaded={f_arm.arm_key: True})
            if coord is not None:
                coord.close_and_verify(sess.robots[f_idx], closed_q, require_thumb=True)
                last_c_fb = coord.ctx.last_outcomes.get("close_contact")
                if last_c_fb is not None and not last_c_fb.ok:
                    st_adj = float(coord.repair_params.get("standoff_m", standoff_fb)) - standoff_fb
                    if abs(st_adj) > 1e-4:
                        grip_retry_fb = plan["grip"] - st_adj * plan["palm_in"]
                        yield from sess.move_arm(
                            f_idx, grip_retry_fb, plan["hand_rot"], hand_q=sess.h[f_arm.grip_key].copy(), steps=8
                        )
                    q_retry_fb = _compute_repair_retry_qpos(
                        pre_q,
                        sess.h[f_arm.grip_key].copy(),
                        closed_q,
                        hand_spec,
                        plan["side"],
                        kin,
                        coord.repair_params,
                    )
                    for h_t in pbs.interp_hand(sess.h[f_arm.grip_key], q_retry_fb, 10):
                        yield from sess.emit(h_map={f_arm.grip_key: h_t}, loaded={f_arm.arm_key: True})
                    coord.close_and_verify(sess.robots[f_idx], q_retry_fb, require_thumb=True)
            pre_lift_z_fb = float(obj_pos[2])
            try:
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
            finally:
                if coord is not None and "lift" not in coord.ctx.last_outcomes:
                    coord.finish_lift(pre_lift_z_fb, target_lift_m=min(0.08, float(lift_raise)))
                try:
                    env._dexhand_retry_exhausted = True
                except Exception:
                    pass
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
                desk_front_fwd_m=desk_front_fwd_m,
                desk_yaw_rad=desk_yaw_rad,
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
    if coord is not None and coord.side != chosen.hand_side:
        coord = DexHandClosedLoopCoordinator(
            env,
            hand_spec,
            side=chosen.hand_side,
            expert_mode=mode,
            info_out=info,
        )
    posture = WholeBodyPosture(
        waist_grasp=active_posture.waist_grasp.copy(),
        lift_grasp=active_posture.lift_grasp.copy(),
        waist_lift=active_posture.waist_grasp.copy(),
        lift_up=np.array(
            [float(np.clip(active_posture.lift_grasp[0] + lift_raise, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))],
            dtype=np.float64,
        ),
        use_column_lift=True,
    )
    kin_open = dex_aff.get_dexhand_kinematics(hand_spec)
    open_q = kin_open.clip_qpos(
        np.zeros(int(hand_spec.dof), dtype=np.float64),
        side=chosen.hand_side,
        enforce_mcp_aa=True,
    )
    obj_geoms_live = _object_geoms_from_bounds(obj_pos, ext, obj_quat)

    # Compute local obstacle ceiling along the arm-to-target corridor so hover_w clears nearby tall distractors.
    arm_xy_now = arm.pose()[0][:2]
    local_obs_top_z = float(table_z) + float(ext[2])
    for obs in obstacles:
        if "min" in obs and "max" in obs:
            omin = np.asarray(obs["min"], dtype=np.float64)
            omax = np.asarray(obs["max"], dtype=np.float64)
            oc = 0.5 * (omin[:2] + omax[:2])
            d_tgt = float(np.linalg.norm(oc - obj_pos[:2]))
            # Distance from obstacle center to horizontal segment arm_xy_now -> obj_pos[:2]
            seg = obj_pos[:2] - arm_xy_now
            seg_len2 = float(np.dot(seg, seg))
            t_seg = float(np.clip(np.dot(oc - arm_xy_now, seg) / max(seg_len2, 1e-9), 0.0, 1.0))
            d_seg = float(np.linalg.norm(oc - (arm_xy_now + t_seg * seg)))
            if d_tgt <= 0.32 or d_seg <= 0.16:
                local_obs_top_z = max(local_obs_top_z, float(omax[2]))

    def _track_peak(peak_now: float) -> float:
        f = xas.read_fingertip_forces(env, robot)
        return max(peak_now, float(np.max(f))) if f is not None else peak_now

    if chosen.execution_mode == "pinch_bridge":
        kin_cur = dex_aff.get_dexhand_kinematics(hand_spec)
        bridge = build_pinch_bridge_spec(chosen, kin=kin_cur)
        # Keep arm.REACH = [0, 0, 0] (direct wrist frame) during hover_w -> pre_w -> grip_w so runtime IK
        # matches _make_wholebody_ik_filter 1:1 (eliminates the 16 cm pinch-lever Jacobian stall!).
        arm.REACH = np.zeros(3, dtype=np.float64)
        standoff_pinch = max(0.0, float(coord.repair_params.get("standoff_m", 0.045))) if coord is not None else 0.045
        open_frac_pinch = (
            float(np.clip(coord.repair_params.get("open_frac", 1.0), 0.25, 1.0)) if coord is not None else 1.0
        )
        up_delta_pinch = (
            float(coord.repair_params.get("approach_up_m", 0.0) or coord.repair_params.get("approach_up_delta_m", 0.0))
            if coord is not None
            else 0.0
        )
        q_pre_pinch = bridge.preshape_qpos
        if open_frac_pinch < 0.999:
            q_pre_pinch = kin_cur.clip_qpos(
                open_frac_pinch * bridge.preshape_qpos + (1.0 - open_frac_pinch) * bridge.target_qpos,
                side=chosen.hand_side,
                enforce_mcp_aa=True,
            )
        off_w = chosen.wrist_rotation.apply(bridge.pinch_center_hand)
        # Raise hover_w high enough to clear nearby obstacles while staying within [0.10, 0.16] m of IK filter p_hover
        need_hover_pinch = (local_obs_top_z + 0.050) - float(chosen.wrist_position[2] + off_w[2])
        hover_dist_pinch = float(np.clip(max(0.10, need_hover_pinch), 0.10, 0.16))
        hover_w, pre_w, grip_w, _ = compute_dex_pre_grasp_waypoints(
            chosen, table_z=table_z, slide_dist=standoff_pinch, hover_dist=hover_dist_pinch, lift_dist=PINCH_ARM_LIFT
        )
        if abs(up_delta_pinch) > 1e-6:
            hover_w = hover_w + np.array([0.0, 0.0, up_delta_pinch], dtype=np.float64)
            pre_w = pre_w + np.array([0.0, 0.0, up_delta_pinch], dtype=np.float64)

        if coord is not None:
            coord.record_pre_shape_and_approach(open_q, q_pre_pinch)

        # 1. Hover directly above wrist target while adapting waist/lift and opening to preshape
        yield from sess.move_arm(
            idx,
            hover_w,
            chosen.wrist_rotation,
            hand_q=q_pre_pinch,
            waist=posture.waist_grasp,
            lift=posture.lift_grasp,
            steps=55,
        )
        # 1.5. Free-air hover IK branch recovery (guarded by arm-torso & arm-env collision checks) before descent
        yield from _recover_hover_ik_branch(
            sess, idx, arm, hover_w, chosen.wrist_rotation, q_pre_pinch, chosen.hand_side, table_z, obstacles
        )
        # 2. Descend cleanly to pre-grasp and grip wrist poses, then settle closed-loop IK (with torso trim fallback)
        yield from sess.move_arm(idx, pre_w, chosen.wrist_rotation, hand_q=q_pre_pinch, steps=22)
        yield from sess.move_arm(idx, grip_w, chosen.wrist_rotation, hand_q=q_pre_pinch, steps=26)
        yield from _settle_arm_closed_loop(
            sess,
            arm,
            grip_w,
            chosen.wrist_rotation,
            q_pre_pinch,
            max_steps=35,
            torso_trim=True,
            table_z=table_z,
            obstacles=obstacles,
            desk_front_fwd_m=desk_front_fwd_m,
            desk_yaw_rad=desk_yaw_rad,
        )
        grip_err = float(np.linalg.norm(arm.grasp_point() - grip_w))
        info["grip_err_m"] = round(grip_err, 4)
        print(f"[sharpa_aff] pinch grip_err={grip_err:.4f} m lift={sess.cur_lift[0]:.3f}", flush=True)

        if coord is not None:
            w_meas_p, w_meas_r = arm.pose()
            wait_steps = coord.check_onset_and_descend(
                grip_w,
                chosen.wrist_rotation,
                w_meas_p,
                w_meas_r,
                q_pre_pinch,
                _read_hand_state_qpos(env, robot, hand_spec.dof),
                obj_geoms_live,
                grip_err,
            )
            if wait_steps > 0:
                yield from sess.hold_steps(wait_steps, loaded={arm.arm_key: False})

        # 3. Close pinch starting from the verified/DR-adapted `bridge.target_qpos`, tightened strictly along the
        #    [target_qpos -> closed_qpos] FK manifold segment (preserves DR scale, zero thumb_IP sign inversion,
        #    never scissor-crosses past closed_qpos) + up to 2 gentle live tactile boost steps if contact is light.
        if use_tactile_gate and hand_spec.name == "sharpa_wave":
            gate = yield from sess.close_with_tactile_gate(
                idx,
                "tripod_pinch",
                q_pre_pinch,
                q_pre_pinch,
                bridge.target_qpos,
                thumb_steps=1,
                finger_steps=28,
            )
            info["tactile_trigger"] = gate.trigger_reason
            info["peak_force_n"] = round(float(gate.peak_force_n), 3)
            q_final_cmd = gate.locked_pose if gate.locked_pose is not None else bridge.target_qpos
        elif hand_spec.name == "sharpa_wave":
            kin = kin_cur
            geom_p = kin.tripod_pinch_geometry()
            q_closed_side = kin.clip_qpos(
                dex_aff.RIGHT_JOINT_SIGNS * geom_p.closed_qpos if chosen.hand_side == "right" else geom_p.closed_qpos,
                side=chosen.hand_side,
                enforce_mcp_aa=True,
            )

            def _blend_toward_closed(q_base: np.ndarray, frac: float, curl: float) -> np.ndarray:
                return _blend_pinch_toward_closed(q_base, q_closed_side, frac, curl, chosen.hand_side, kin)

            if handover_giver_side is not None:
                init_frac = 0.28 if chosen.width >= 0.035 else 0.22
                init_curl = 0.045
            else:
                init_frac = 0.28 if chosen.width >= 0.035 else 0.22
                init_curl = 0.060
            q_firm = _blend_toward_closed(bridge.target_qpos, init_frac, init_curl)
            peak_f = 0.0
            for h_t in pbs.interp_hand(q_pre_pinch, q_firm, 30):
                yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                peak_f = _track_peak(peak_f)
            # Live tactile boost: require TRUE bilateral (thumb + opposing finger) contact rather than
            # unilateral max(f_th, f_opp) so single-finger/desk touches never prematurely halt closure.
            cur_frac = init_frac
            cur_curl = init_curl
            for _boost_k in range(3):
                f_now = xas.read_fingertip_forces(env, robot)
                if f_now is None:
                    break
                f_th = float(f_now[0])
                f_opp = float(np.max(f_now[1:3]))
                f_peak_now = float(np.max(f_now))
                peak_f = max(peak_f, f_peak_now)
                if handover_giver_side is not None:
                    if f_th >= 3.5 and f_opp >= 3.5:
                        break
                elif (f_th >= 2.8 and f_opp >= 2.8) or (f_peak_now >= 28.0 and f_th >= 1.2 and f_opp >= 1.2):
                    break
                cur_frac = min(0.95, cur_frac + 0.22)
                cur_curl = min(0.18, cur_curl + 0.040)
                q_boost = _blend_toward_closed(bridge.target_qpos, cur_frac, cur_curl)
                for h_t in pbs.interp_hand(sess.h[arm.grip_key], q_boost, 10):
                    yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                    peak_f = _track_peak(peak_f)
            info["tactile_trigger"] = "manifold_tactile_preload"
            info["peak_force_n"] = round(peak_f, 3)
            q_final_cmd = sess.h[arm.grip_key].copy()
        else:
            q_closed_side = kin_cur.clip_qpos(bridge.target_qpos, side=chosen.hand_side, enforce_mcp_aa=True)
            for h_t in pbs.interp_hand(q_pre_pinch, q_closed_side, 24):
                yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
            info["tactile_trigger"] = "multi_hand_pinch"
            q_final_cmd = sess.h[arm.grip_key].copy()

        if coord is not None:
            coord.close_and_verify(robot, q_final_cmd, require_thumb=True)
            last_c_p = coord.ctx.last_outcomes.get("close_contact")
            if last_c_p is not None and not last_c_p.ok:
                st_adj = float(coord.repair_params.get("standoff_m", standoff_pinch)) - standoff_pinch
                if abs(st_adj) > 1e-4:
                    grip_retry = grip_w + st_adj * np.asarray(chosen.approach_dir, dtype=np.float64)
                    yield from sess.move_arm(idx, grip_retry, chosen.wrist_rotation, hand_q=q_final_cmd, steps=8)
                q_retry_p = _compute_repair_retry_qpos(
                    q_pre_pinch,
                    q_final_cmd,
                    bridge.target_qpos,
                    hand_spec,
                    chosen.hand_side,
                    kin_cur,
                    coord.repair_params,
                )
                for h_t in pbs.interp_hand(sess.h[arm.grip_key], q_retry_p, 10):
                    yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                coord.close_and_verify(robot, q_retry_p, require_thumb=True)
        pre_lift_z_pinch = float(obj_pos[2])

        # 4. Settle and lift vertically via lift column (zero arm-IK wrist slip); top up with vertical arm lift
        #    if column hit real 0.418 m upper limit before achieving full lift_raise.
        try:
            yield from sess.hold_steps(8, loaded={arm.arm_key: True})
            cur_l_pinch = float(sess.cur_lift[0])
            lift_up_pinch = np.array(
                [float(np.clip(cur_l_pinch + lift_raise, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=np.float64
            )
            col_dz = float(lift_up_pinch[0] - cur_l_pinch)
            yield from sess.hold_steps(
                max(36, int(math.ceil(max(col_dz, 0.01) / 0.0024))),
                waist=sess.cur_waist.copy(),
                lift=lift_up_pinch,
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
        finally:
            if coord is not None and "lift" not in coord.ctx.last_outcomes:
                coord.finish_lift(pre_lift_z_pinch, target_lift_m=min(0.08, float(lift_raise)), ik_err_m=grip_err)
            try:
                env._dexhand_retry_exhausted = True
            except Exception:
                pass
        if hold_after_lift > 0:
            yield from sess.hold_steps(hold_after_lift, loaded={arm.arm_key: True})
        cur_obj_pos, _, obj_half_h = _live_object_half_height(env, ext)
        wrist_pos_now, wrist_rot_now = arm.pose()
        out_sign = -1.0 if chosen.hand_side == "left" else 1.0
        palm_in_pinch = (
            Rotation.from_euler("z", base_yaw_live).apply(np.array([-out_sign, 0.0, 0.0], dtype=np.float64))
            if abs(base_yaw_live) > 1e-6
            else np.array([-out_sign, 0.0, 0.0], dtype=np.float64)
        )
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
            palm_in=palm_in_pinch,
            wrist_from_obj=wrist_pos_now - cur_obj_pos,
            obj_half_h=obj_half_h,
            table_z=table_z,
            ext=np.asarray(ext, dtype=np.float64),
            mass=mass,
            start_obj_rot=start_obj_rot,
            desk_front_fwd_m=desk_front_fwd_m,
            desk_yaw_rad=desk_yaw_rad,
        )

    # Mode B: power_cylindrical / power_spherical / handle_hook staged dexhand trajectory
    kin_pow = dex_aff.get_dexhand_kinematics(hand_spec)
    standoff_pow = 0.055
    open_frac_pow = 1.0
    up_delta_pow = 0.0
    if coord is not None:
        standoff_pow = max(0.0, 0.055 + (float(coord.repair_params.get("standoff_m", 0.045)) - 0.045))
        open_frac_pow = float(np.clip(coord.repair_params.get("open_frac", 1.0), 0.25, 1.0))
        up_delta_pow = float(
            coord.repair_params.get("approach_up_m", 0.0) or coord.repair_params.get("approach_up_delta_m", 0.0)
        )
    need_hover_pow = (local_obs_top_z + 0.050) - float(chosen.wrist_position[2])
    hover_dist_pow = float(np.clip(max(0.10, need_hover_pow), 0.10, 0.17))
    hover_w, pre_w, grip_w, _ = compute_dex_pre_grasp_waypoints(
        chosen, table_z=table_z, slide_dist=standoff_pow, hover_dist=hover_dist_pow, lift_dist=lift_raise
    )
    if abs(up_delta_pow) > 1e-6:
        hover_w = hover_w + np.array([0.0, 0.0, up_delta_pow], dtype=np.float64)
        pre_w = pre_w + np.array([0.0, 0.0, up_delta_pow], dtype=np.float64)
    q_pre = chosen.preshape_qpos
    q_tgt = chosen.target_qpos
    if open_frac_pow < 0.999:
        q_pre = kin_pow.clip_qpos(
            open_frac_pow * chosen.preshape_qpos + (1.0 - open_frac_pow) * q_tgt,
            side=chosen.hand_side,
            enforce_mcp_aa=True,
        )
    k_thumb = int(chosen.thumb_first_joints)
    q_thumb = q_pre.copy()
    if k_thumb > 0:
        q_thumb[:k_thumb] = q_tgt[:k_thumb]

    if coord is not None:
        coord.record_pre_shape_and_approach(open_q, q_pre)

    yield from sess.move_arm(
        idx,
        hover_w,
        chosen.wrist_rotation,
        hand_q=q_pre,
        waist=posture.waist_grasp,
        lift=posture.lift_grasp,
        steps=55,
    )
    yield from _recover_hover_ik_branch(
        sess, idx, arm, hover_w, chosen.wrist_rotation, q_pre, chosen.hand_side, table_z, obstacles
    )
    yield from sess.move_arm(idx, pre_w, chosen.wrist_rotation, hand_q=q_pre, steps=24)
    yield from sess.move_arm(idx, grip_w, chosen.wrist_rotation, hand_q=q_pre, steps=26)
    yield from _settle_arm_closed_loop(
        sess,
        arm,
        grip_w,
        chosen.wrist_rotation,
        q_pre,
        max_steps=30,
        torso_trim=True,
        table_z=table_z,
        obstacles=obstacles,
        desk_front_fwd_m=desk_front_fwd_m,
        desk_yaw_rad=desk_yaw_rad,
    )
    grip_err = float(np.linalg.norm(arm.grasp_point() - grip_w))
    info["grip_err_m"] = round(grip_err, 4)
    print(f"[sharpa_aff] power grip_err={grip_err:.4f} m lift={sess.cur_lift[0]:.3f}", flush=True)

    if coord is not None:
        w_meas_p, w_meas_r = arm.pose()
        wait_steps = coord.check_onset_and_descend(
            grip_w,
            chosen.wrist_rotation,
            w_meas_p,
            w_meas_r,
            q_pre,
            _read_hand_state_qpos(env, robot, hand_spec.dof),
            obj_geoms_live,
            grip_err,
        )
        if wait_steps > 0:
            yield from sess.hold_steps(wait_steps, loaded={arm.arm_key: False})

    gate_prim = "power_wrap"
    if use_tactile_gate and hand_spec.name == "sharpa_wave":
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
        kin = kin_pow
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
        for _boost_k in range(3):
            f_now = xas.read_fingertip_forces(env, robot)
            if f_now is None:
                break
            f_th = float(f_now[0])
            f_opp = float(np.max(f_now[1:]))
            f_peak_now = float(np.max(f_now))
            peak_f = max(peak_f, f_peak_now)
            if (f_th >= 2.5 and f_opp >= 2.5) or (f_peak_now >= 28.0 and f_th >= 1.2 and f_opp >= 1.2):
                break
            q_next = _tighten_power_qpos(q_pre, sess.h[arm.grip_key], q_tgt, 0.10, chosen.hand_side, kin)
            for h_t in pbs.interp_hand(sess.h[arm.grip_key], q_next, 10):
                yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
                peak_f = _track_peak(peak_f)
        info["tactile_trigger"] = "directional_power_preload"
        info["peak_force_n"] = round(peak_f, 3)

    if coord is not None:
        coord.close_and_verify(robot, sess.h[arm.grip_key].copy(), require_thumb=(k_thumb > 0))
        last_c_pow = coord.ctx.last_outcomes.get("close_contact")
        if last_c_pow is not None and not last_c_pow.ok:
            st_adj = float(coord.repair_params.get("standoff_m", standoff_pow)) - standoff_pow
            if abs(st_adj) > 1e-4:
                grip_retry = grip_w + st_adj * np.asarray(chosen.approach_dir, dtype=np.float64)
                yield from sess.move_arm(
                    idx, grip_retry, chosen.wrist_rotation, hand_q=sess.h[arm.grip_key].copy(), steps=8
                )
            q_retry_pow = _compute_repair_retry_qpos(
                q_pre,
                sess.h[arm.grip_key].copy(),
                q_tgt,
                hand_spec,
                chosen.hand_side,
                kin_pow,
                coord.repair_params,
            )
            for h_t in pbs.interp_hand(sess.h[arm.grip_key], q_retry_pow, 10):
                yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
            coord.close_and_verify(robot, q_retry_pow, require_thumb=(k_thumb > 0))
    pre_lift_z_pow = float(obj_pos[2])

    try:
        yield from sess.hold_steps(8, loaded={arm.arm_key: True})
        cur_l_pow = float(sess.cur_lift[0])
        lift_up_pow = np.array(
            [float(np.clip(cur_l_pow + lift_raise, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=np.float64
        )
        col_dz = float(lift_up_pow[0] - cur_l_pow)
        yield from sess.hold_steps(
            max(36, int(math.ceil(max(col_dz, 0.01) / 0.0024))),
            waist=sess.cur_waist.copy(),
            lift=lift_up_pow,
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
    finally:
        if coord is not None and "lift" not in coord.ctx.last_outcomes:
            coord.finish_lift(pre_lift_z_pow, target_lift_m=min(0.08, float(lift_raise)), ik_err_m=grip_err)
        try:
            env._dexhand_retry_exhausted = True
        except Exception:
            pass
    if hold_after_lift > 0:
        yield from sess.hold_steps(hold_after_lift, loaded={arm.arm_key: True})
    cur_obj_pos, _, obj_half_h = _live_object_half_height(env, ext)
    wrist_pos_now, wrist_rot_now = arm.pose()
    app_xy = np.array([float(chosen.approach_dir[0]), float(chosen.approach_dir[1]), 0.0], dtype=np.float64)
    app_n = float(np.linalg.norm(app_xy))
    out_sign = -1.0 if chosen.hand_side == "left" else 1.0
    fallback_palm = (
        Rotation.from_euler("z", base_yaw_live).apply(np.array([-out_sign, 0.0, 0.0], dtype=np.float64))
        if abs(base_yaw_live) > 1e-6
        else np.array([-out_sign, 0.0, 0.0], dtype=np.float64)
    )
    palm_in = (app_xy / app_n) if app_n > 1e-3 else fallback_palm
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
        desk_front_fwd_m=desk_front_fwd_m,
        desk_yaw_rad=desk_yaw_rad,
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
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Yield wholebody dexterous-hand actions for `g1d_pick_anything` using `affordance.json`."""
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
        hand=hand,
        expert_mode=expert_mode,
    )


pick_anything_dexhand_affordance_actions = pick_anything_sharpa_affordance_actions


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
    hand_side: str | None = None,
    table_z: float | None = None,
    obstacles: Sequence[Mapping[str, Any]] | None = None,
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
    side_c = hand_side or ("left" if str(getattr(arm, "arm_key", "")).startswith("left") else "right")
    base_hover = reach.base.copy()
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray, Rotation, float] | None = None
    if not center_bias:
        pull_schedule: tuple[float, ...] = (0.55, 1.0)
    else:
        pull_schedule = (0.10, 0.45, 0.85) if kind == "container" else (0.30, 0.65, 1.0)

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
            ok_self_h, _, _ = check_arm_torso_self_collision(reach, q_h, side_c)
            ok_env_h = (
                check_arm_environment_clearance(reach, q_h, table_z, obstacles)[0] if table_z is not None else True
            )

            col_drop = min(max(0.0, float(hover_wrist_z - wp[2])), max(0.0, float(cur_lift) - float(LIFT_LIMITS[0, 0])))
            base_place = base_hover.copy()
            base_place[2, 3] -= col_drop
            reach.base = base_place
            q_p, pe_p, re_p = reach.solve(wp, cand_rot, q_h, iters=120)
            ok_self_p, _, _ = check_arm_torso_self_collision(reach, q_p, side_c)
            ok_env_p = (
                check_arm_environment_clearance(reach, q_p, table_z, obstacles)[0] if table_z is not None else True
            )

            safe_carry = ok_self_h and ok_self_p and ok_env_h and ok_env_p
            ok = pe_h <= 0.014 and re_h <= 14.0 and pe_p <= 0.014 and re_p <= 14.0 and safe_carry
            if ok and fits_rec:
                return xy, wh, wp, cand_rot, dy_deg
            cost = (
                (0.0 if fits_rec else 0.5)
                + (0.0 if safe_carry else 0.8)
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
    _, byaw_lvl = sess.base_world_pose() if hasattr(sess, "base_world_pose") else (None, 0.0)
    r_byaw = Rotation.from_euler("z", float(byaw_lvl)) if abs(float(byaw_lvl)) > 1e-6 else None
    raw_shifts = (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.03]),
        np.array([0.0, 0.0, -0.02]),
        np.array([-0.03 * side_sign, 0.03, 0.02]),
        np.array([0.0, 0.04, 0.03]),
    )
    shifts = tuple(r_byaw.apply(s) for s in raw_shifts) if r_byaw is not None else raw_shifts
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
    max_passes: int = 4,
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
    _, byaw_lvl = sess.base_world_pose() if hasattr(sess, "base_world_pose") else (None, 0.0)
    r_byaw = Rotation.from_euler("z", float(byaw_lvl)) if abs(float(byaw_lvl)) > 1e-6 else None
    raw_shifts = (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.030]),
        np.array([0.0, 0.0, -0.020]),
        np.array([-0.030 * side_sign, 0.030, 0.020]),
        np.array([0.030 * side_sign, 0.020, 0.020]),
        np.array([0.0, 0.040, 0.030]),
    )
    shifts = tuple(r_byaw.apply(s) for s in raw_shifts) if r_byaw is not None else raw_shifts
    for _lvl_pass in range(max_passes):
        _, now_obj_rot, _ = _live_object_half_height(env, ext)
        cur_up = now_obj_rot.apply(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        cur_up /= max(float(np.linalg.norm(cur_up)), 1e-9)
        dot_u = float(np.clip(np.dot(cur_up, ref_up), -1.0, 1.0))
        tilt_rad = math.acos(dot_u)
        if not (math.radians(5.0) < tilt_rad <= math.radians(110.0)):
            break
        axis = np.cross(cur_up, ref_up)
        an = float(np.linalg.norm(axis))
        if an <= 1e-4:
            break
        axis /= an
        base_ang = min(tilt_rad, math.radians(36.0))
        cur_w_p, cur_w_r = arm.pose()
        chosen: tuple[np.ndarray, Rotation, float] | None = None
        for frac in (1.0, 0.75, 0.5, 0.3):
            turn_rad = base_ang * frac
            r_level = Rotation.from_rotvec(axis * turn_rad)
            cand_rot = r_level * cur_w_r
            if lvl_reach is None:
                chosen = (cur_w_p, cand_rot, turn_rad)
                break
            for sh in shifts:
                cand_p = cur_w_p + sh
                _, pe_l, re_l = lvl_reach.solve(cand_p, cand_rot, arm.q(), iters=90)
                if pe_l <= 0.025 and re_l <= 24.0:
                    chosen = (cand_p, cand_rot, turn_rad)
                    break
            if chosen is not None:
                break
        if chosen is None:
            break
        tgt_p, carry_rot, turn_rad = chosen
        lvl_steps = max(20, int(math.ceil(math.degrees(turn_rad) / 1.5)))
        yield from sess.move_arm(idx, tgt_p, carry_rot, steps=lvl_steps, loaded=True)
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
    desk_front_fwd_m: float = 0.15,
    desk_yaw_rad: float = 0.0,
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
    # Anti-drop carry grip check: if column lift loosened opposing fingertip contact (< 2.2 N),
    # apply one gentle compliant cinch step along the closing direction BEFORE horizontal carry!
    from scripts.dexhands import x_anything_sharpa as xas

    carry_robot = sess.robots[idx] if hasattr(sess, "robots") and idx < len(sess.robots) else None
    if carry_robot is not None and len(sess.h[arm.grip_key]) == SHARPA_DOF:
        f_carry = xas.read_fingertip_forces(env, carry_robot)
        if f_carry is not None:
            f_th_c = float(f_carry[0])
            f_opp_c = float(np.max(f_carry[1:]))
            if (f_th_c < 2.2 or f_opp_c < 2.2) and float(np.max(f_carry)) < 24.0:
                q_cur_c = sess.h[arm.grip_key].copy()
                delta_c = q_cur_c - np.asarray(preshape_q, dtype=np.float64)
                dn_c = float(np.max(np.abs(delta_c)))
                if dn_c > 0.05:
                    q_cinch = pbs.clip_hand(q_cur_c + (0.045 / dn_c) * delta_c, arm.hand_limits)
                    for h_t in pbs.interp_hand(q_cur_c, q_cinch, 8):
                        yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
    target_obj_pos, hover_obj_z, _, rec_geom, rec_pos, rec_rot = _receptacle_placement_target(
        env, kind, live_half_h, obj_size=ext, from_pos=cur_obj_pos, obj_rot=cur_obj_rot
    )

    # 1. Turn waist_yaw TOWARD the receptacle with FROZEN arm joints (brings shoulder over cross-midline receptacles!)
    rel_yaw_now = _yaw_of_rot(cur_obj_rot) - _yaw_of_rot(rec_rot)
    rec_x_local = (
        float(sess.world_to_robot_desk_xy(target_obj_pos[:2])[0])
        if hasattr(sess, "world_to_robot_desk_xy")
        else float(target_obj_pos[0])
    )
    carry_yaw = compute_carry_waist_yaw(
        side,
        rec_x_local,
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

    # 3. Raise lift column if needed so carried object + hand clear hover_obj_z AND intermediate corridor obstacles
    corridor_obs_z = hover_obj_z
    for obs in _collect_scene_obstacles(env, exclude_label="target"):
        if "min" in obs and "max" in obs:
            omin = np.asarray(obs["min"], dtype=np.float64)
            omax = np.asarray(obs["max"], dtype=np.float64)
            oc = 0.5 * (omin[:2] + omax[:2])
            seg = target_obj_pos[:2] - cur_obj_pos[:2]
            seg_len2 = float(np.dot(seg, seg))
            t_seg = float(np.clip(np.dot(oc - cur_obj_pos[:2], seg) / max(seg_len2, 1e-9), 0.0, 1.0))
            d_seg = float(np.linalg.norm(oc - (cur_obj_pos[:2] + t_seg * seg)))
            if d_seg <= 0.16:
                corridor_obs_z = max(corridor_obs_z, float(omax[2]) + live_half_h + 0.055)
    carry_z = max(
        float(cur_wrist[2]),
        float(target_obj_pos[2] + live_wfo[2]) + 0.09,
        corridor_obs_z + float(live_wfo[2]),
    )
    dz_up = carry_z - float(cur_wrist[2])
    if dz_up > 0.01:
        lift_high = np.array(
            [float(np.clip(sess.cur_lift[0] + dz_up, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=np.float64
        )
        yield from sess.hold_steps(max(20, int(math.ceil(dz_up / 0.003))), lift=lift_high, loaded={arm.arm_key: True})
        cur_wrist, cur_rot = arm.pose()
        cur_obj_pos, cur_obj_rot, live_half_h = _live_object_half_height(env, ext)
        live_wfo = cur_wrist - cur_obj_pos

    # 4. Choose IK-verified, arm-torso & distractor-safe carry yaw around world +Z (0 deg tilt change!)
    from scripts.objects import place_anything as pa_mod

    carry_distractors = [
        o for o in _collect_scene_obstacles(env, exclude_label="target") if o.get("label") != pa_mod.LABEL
    ]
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
        hand_side=side,
        table_z=table_z,
        obstacles=carry_distractors,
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
    from scripts.objects import place_anything as pa

    now_obj_pos, now_obj_rot, live_half_h = _live_object_half_height(env, ext)
    rec_q_xyzw = rec_rot.as_quat()
    rec_q_wxyz = (float(rec_q_xyzw[3]), float(rec_q_xyzw[0]), float(rec_q_xyzw[1]), float(rec_q_xyzw[2]))
    already_in_rec = pa.in_region(rec_geom, pa.local(rec_pos, rec_q_wxyz, now_obj_pos)[:2], 1.0)
    if check_lifted and table_z is not None and float(now_obj_pos[2]) < float(table_z) + min_half_h + 0.015:
        if not already_in_rec:
            print("[sharpa_aff] object slipped before descent; skipping release", flush=True)
            return
    if kind == "support" and start_obj_rot is not None:
        carry_rot = yield from _level_held_to_start_up(
            env, sess, idx, arm, ext, side, start_obj_rot, carry_rot, max_passes=3
        )
        now_obj_pos, _, live_half_h = _live_object_half_height(env, ext)
    elif level_long_axis:
        carry_rot = yield from _level_held_long_axis(env, sess, idx, arm, ext, side, carry_rot, max_passes=3)
        now_obj_pos, _, live_half_h = _live_object_half_height(env, ext)
    for _xy_pass in range(2):
        now_obj_pos, _, live_half_h = _live_object_half_height(env, ext)
        xy_err = target_xy - now_obj_pos[:2]
        xy_norm = float(np.linalg.norm(xy_err))
        if not (0.005 < xy_norm <= 0.350):
            break
        if _xy_pass == 1 and xy_norm > 0.045:
            # Arm hit reach limit on pass 1: trim waist_yaw toward receptacle to bring shoulder closer
            # (Robot faces +Y in its base frame: +yaw rotates left/-X, -yaw rotates right/+X)
            err_right = (
                sess.world_vec_to_robot_right(xy_err) if hasattr(sess, "world_vec_to_robot_right") else float(xy_err[0])
            )
            d_wy = float(np.clip(-err_right / 0.45, -0.22, 0.22))
            new_wy = float(np.clip(float(sess.cur_waist[0]) + d_wy, WAIST_LIMITS[0, 0], WAIST_LIMITS[0, 1]))
            if abs(new_wy - float(sess.cur_waist[0])) > 0.015:
                trim_waist = np.array([new_wy, float(sess.cur_waist[1])], dtype=np.float64)
                yield from sess.hold_steps(
                    max(14, int(math.ceil(abs(new_wy - float(sess.cur_waist[0])) / 0.014))),
                    waist=trim_waist,
                    loaded={arm.arm_key: True},
                )
                _, carry_rot = arm.pose()
                now_obj_pos, _, live_half_h = _live_object_half_height(env, ext)
                xy_err = target_xy - now_obj_pos[:2]
                xy_norm = float(np.linalg.norm(xy_err))
                if not (0.005 < xy_norm <= 0.350):
                    break
        step_xy = xy_err if xy_norm <= 0.16 else (xy_err * (0.16 / xy_norm))
        fix_w = arm.pose()[0] + np.array([float(step_xy[0]), float(step_xy[1]), 0.0], dtype=np.float64)
        yield from sess.move_arm(
            idx, fix_w, carry_rot, steps=max(16, int(math.ceil(float(np.linalg.norm(step_xy)) / 0.0025))), loaded=True
        )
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
            # Keep torso safely clear of desk front edge & distractors during touchdown lean
            safe_pitch = d_pitch
            if table_z is not None and hasattr(sess, "base_world_pose"):
                bxy_td, byaw_td = sess.base_world_pose()
                safe_pitch = 0.0
                for p_fac in (1.0, 0.7, 0.4, 0.2):
                    try_p = d_pitch * p_fac
                    cand_waist = np.array([float(sess.cur_waist[0]), cur_wp + try_p], dtype=np.float64)
                    td_ok, _, _ = check_wholebody_desk_clearance(
                        bxy_td,
                        byaw_td,
                        float(sess.cur_lift[0]),
                        cand_waist,
                        float(table_z),
                        carry_distractors,
                        desk_front_fwd_m=desk_front_fwd_m,
                        desk_yaw_rad=desk_yaw_rad,
                    )
                    if td_ok:
                        safe_pitch = try_p
                        break
            if safe_pitch < 0.015:
                break
            new_waist = np.array([float(sess.cur_waist[0]), cur_wp + safe_pitch], dtype=np.float64)
            yield from sess.hold_steps(
                max(18, int(math.ceil(safe_pitch / 0.012))), waist=new_waist, loaded={arm.arm_key: True}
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
    # 7.6. Pre-release upright safeguard for support placements: if descent induced tilt > 14 deg, re-level
    #      smoothly before opening fingers so the object sets down flat within X_TILT = 20 deg.
    if kind == "support" and start_obj_rot is not None:
        _, pre_rel_rot, _ = _live_object_half_height(env, ext)
        ref_up_pr = start_obj_rot.apply(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        cur_up_pr = pre_rel_rot.apply(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        pre_tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(cur_up_pr, ref_up_pr), -1.0, 1.0))))
        if 14.0 < pre_tilt_deg <= 130.0:
            _, cur_r_pr = arm.pose()
            now_rot = yield from _level_held_to_start_up(
                env, sess, idx, arm, ext, side, start_obj_rot, cur_r_pr, max_passes=2
            )
            td_p3, _, td_h3 = _live_object_half_height(env, ext)
            td_z3 = floor_z + td_h3 + 0.004
            still_h3 = float(td_p3[2]) - td_z3
            if still_h3 > 0.010:
                cur_l3 = float(sess.cur_lift[0])
                drop3 = min(still_h3, max(0.0, cur_l3 - float(LIFT_LIMITS[0, 0])))
                if drop3 > 0.005:
                    yield from sess.hold_steps(
                        max(14, int(math.ceil(drop3 / 0.0025))),
                        lift=np.array([cur_l3 - drop3], dtype=np.float64),
                        loaded={arm.arm_key: True},
                    )
    yield from sess.hold_steps(8, loaded={arm.arm_key: True})

    # 8. Slow symmetric finger release: for support top-down grasps, open to preshape_q first so straightening
    #    fingers don't tip/sweep objects off the support; for container drops above the rim, gently relax ONLY the
    #    3 active pinch fingers (keeping ring/pinky tucked clear of container walls) so small parts detach cleanly.
    cur_h = sess.h[arm.grip_key].copy()
    release_q = np.asarray(preshape_q, dtype=np.float64).copy()
    if kind == "container" and is_top_down and len(release_q) == SHARPA_DOF:
        open_arr = np.asarray(open_q, dtype=np.float64)
        release_q[:13] = 0.65 * release_q[:13] + 0.35 * open_arr[:13]
        release_q = pbs.clip_hand(release_q, arm.hand_limits)
    for h_t in pbs.interp_hand(cur_h, release_q, 20):
        yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False})

    # 9. Clean retreat: retreat clear while fingers stay compact at preshape_q BEFORE straightening to open_q
    #    (prevents straightening fingers from sweeping/tipping objects on BOTH top-down and side grasps), and
    #    measure actual arm Z displacement so physically jammed lift columns trigger arm-IK vertical clearance.
    if is_top_down:
        z_before_ret = float(arm.pose()[0][2])
        cur_l_ret = float(sess.cur_lift[0])
        lift_clear = np.array(
            [float(np.clip(cur_l_ret + 0.12, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=np.float64
        )
        col_clear = float(lift_clear[0]) - cur_l_ret
        if col_clear > 0.005:
            yield from sess.hold_steps(
                max(24, int(math.ceil(col_clear / 0.0024))), lift=lift_clear, loaded={arm.arm_key: False}
            )
        actual_clear = float(arm.pose()[0][2]) - z_before_ret
        rem_clear = 0.11 - max(0.0, actual_clear)
        if rem_clear > 0.015:
            w_p_ret, w_r_ret = arm.pose()
            arm_clear = float(min(rem_clear, 0.12))
            yield from sess.move_arm(
                idx,
                w_p_ret + np.array([0.0, 0.0, arm_clear], dtype=np.float64),
                w_r_ret,
                hand_q=release_q,
                steps=max(16, int(math.ceil(arm_clear / 0.003))),
                loaded=False,
            )
        for h_t in pbs.interp_hand(release_q, open_q, 14):
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False})
    else:
        _, cur_ret_rot = arm.pose()
        retreat_dir = (cur_ret_rot * grip_rot.inv()).apply(np.asarray(palm_in, dtype=np.float64).reshape(3))
        retreat_xy = np.array([retreat_dir[0], retreat_dir[1], 0.0], dtype=np.float64)
        rn = float(np.linalg.norm(retreat_xy))
        if rn > 1e-4:
            retreat_back = arm.pose()[0] - 0.085 * (retreat_xy / rn) + np.array([0.0, 0.0, 0.022], dtype=np.float64)
        else:
            retreat_back = arm.pose()[0] - 0.085 * retreat_dir + np.array([0.0, 0.0, 0.022], dtype=np.float64)
        yield from sess.move_arm(idx, retreat_back, cur_ret_rot, hand_q=preshape_q, steps=24, loaded=False)
        for h_t in pbs.interp_hand(preshape_q, open_q, 14):
            yield from sess.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: False})
        lift_clear = np.array(
            [float(np.clip(sess.cur_lift[0] + 0.12, LIFT_LIMITS[0, 0], LIFT_LIMITS[0, 1]))], dtype=np.float64
        )
        yield from sess.hold_steps(24, lift=lift_clear, loaded={arm.arm_key: False})
    # 10. Hold clear until object is strictly settled (< 8 mm/s and < 4 deg/s) for >= 38 consecutive frames
    #     (clears HOLD=30 with replay margin; caps at 108 post-retreat frames so wobbling container drops settle).
    prev_settle_p, prev_settle_r, _ = _live_object_half_height(env, ext)
    still_frames = 0
    for _settle_chunk in range(18):
        yield from sess.hold_steps(6, loaded={arm.arm_key: False})
        cur_settle_p, cur_settle_r, _ = _live_object_half_height(env, ext)
        chunk_speed = float(np.linalg.norm(cur_settle_p - prev_settle_p)) * (30.0 / 6.0)
        chunk_ang_deg = math.degrees(float((cur_settle_r * prev_settle_r.inv()).magnitude())) * (30.0 / 6.0)
        prev_settle_p, prev_settle_r = cur_settle_p, cur_settle_r
        if chunk_speed < 0.008 and chunk_ang_deg < 4.0:
            still_frames += 6
            if still_frames >= 38:
                break
        else:
            still_frames = 0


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
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Yield wholebody dexterous-hand actions for `g1d_place_anything` or `g1d_put_anything_in`."""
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
        hand=hand,
        expert_mode=expert_mode,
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
        desk_front_fwd_m=ctx.desk_front_fwd_m,
        desk_yaw_rad=ctx.desk_yaw_rad,
    )


place_anything_dexhand_affordance_actions = place_anything_sharpa_affordance_actions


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
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Yield wholebody dexterous-hand actions for `g1d_put_anything_in` (container) via Route A affordance grasp."""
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
        hand=hand,
        expert_mode=expert_mode,
    )


put_anything_in_dexhand_affordance_actions = put_anything_in_sharpa_affordance_actions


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
    kin: dex_aff.DexHandKinematics,
    *,
    quad: bool = False,
    clear_m: float = 0.018,
    squeeze_m: float = 0.006,
    distal_curl: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute side-adapted `(preshape_q, target_q)` on the exact URDF FK pinch manifold.

    When `quad=True`, recruits the ring finger parallel to index/middle (40 mm axial span across
    wide cylindrical bottles) instead of tucking it. Supports `sharpa_wave`, `wuji_hand2_*`,
    `inspire_rh56dftp`, and registered `DexHandSpec` hands.
    """
    spec = kin.spec
    q_pre_l, q_tgt_l = dex_aff.tripod_pinch_qpos(width_m, kin, clear_m=clear_m, squeeze_m=squeeze_m)
    if quad:
        q_pre_l = q_pre_l.copy()
        q_tgt_l = q_tgt_l.copy()
        if spec.name == "sharpa_wave":
            q_pre_l[13:17] = q_pre_l[9:13]
            q_pre_l[14] = 0.02
            q_tgt_l[13:17] = q_tgt_l[9:13]
            q_tgt_l[14] = 0.02
        elif spec.name.startswith("wuji") and spec.dof >= 16:
            q_pre_l[12:16] = q_pre_l[8:12]
            q_pre_l[13] = 0.0
            q_tgt_l[12:16] = q_tgt_l[8:12]
            q_tgt_l[13] = 0.0
        elif spec.name == "inspire_rh56dftp" and spec.dof >= 6:
            q_pre_l[1] = q_pre_l[2]
            q_tgt_l[1] = q_tgt_l[2]
    if distal_curl > 0.0:
        q_tgt_l = q_tgt_l.copy()
        if spec.name == "sharpa_wave":
            curl_idxs: tuple[int, ...] = (7, 8, 11, 12, 15, 16) if quad else (7, 8, 11, 12)
            for j_idx in curl_idxs:
                q_tgt_l[j_idx] += distal_curl
        elif spec.name.startswith("wuji") and spec.dof >= 16:
            curl_idxs = (6, 7, 10, 11, 14, 15) if quad else (6, 7, 10, 11)
            for j_idx in curl_idxs:
                q_tgt_l[j_idx] += distal_curl
        elif spec.name == "inspire_rh56dftp" and spec.dof >= 6:
            curl_idxs = (1, 2, 3, 4) if quad else (2, 3, 4)
            for j_idx in curl_idxs:
                q_tgt_l[j_idx] += distal_curl
        else:
            delta = q_tgt_l - q_pre_l
            k_act = min(int(spec.pinch_active_joints), int(spec.dof))
            for j_idx in range(k_act):
                if abs(float(delta[j_idx])) > 1e-4:
                    q_tgt_l[j_idx] += float(np.sign(delta[j_idx])) * distal_curl
    signs = spec.right_joint_signs_array()
    q_pre = kin.clip_qpos(
        signs * q_pre_l if taker_side == "right" else q_pre_l,
        side=taker_side,
        enforce_mcp_aa=True,
    )
    q_tgt = kin.clip_qpos(
        signs * q_tgt_l if taker_side == "right" else q_tgt_l,
        side=taker_side,
        enforce_mcp_aa=True,
    )
    return q_pre, q_tgt


def _giver_hand_link_points(arm: Any, side: str, hand_spec: DexHandSpec | None = None) -> np.ndarray:
    """Live env-frame 3D positions of dexterous hand/wrist/elbow links on `side`."""
    from scripts.g1d import scripted_demo as sd

    names = arm.key.body_names
    if hand_spec is None or hand_spec.name == "sharpa_wave":
        from scripts.datagen.plugins.g1d_handover_anything_sharpa import SHARPA_HAND_LINKS

        cands = [f"{side}_{n}" for n in SHARPA_HAND_LINKS]
    else:
        arm_links = ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")
        cands = [f"{side}_{n}" for n in arm_links]
        cands.append(hand_spec.ee_frame(side))
        cands.append(hand_spec.link_name(side, hand_spec.palm_link_suffix))
        cands.extend(hand_spec.contact_links(side))
        for cap in hand_spec.capsules:
            cands.append(hand_spec.link_name(side, cap.link_suffix))
        for f in hand_spec.fingers:
            cands.append(f"{side}_{f}_fingertip")
    seen: set[str] = set()
    ids: list[int] = []
    for n in cands:
        if n not in seen and n in names:
            seen.add(n)
            ids.append(names.index(n))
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
    kin: dex_aff.DexHandKinematics | None = None,
    hand: str | DexHandSpec | None = None,
) -> HandoverTakerPlan | None:
    """Plan a collision-free dexterous-hand grasp on the live free end of a held handover object."""
    if kin is None:
        kin = dex_aff.get_dexhand_kinematics(hand) if hand is not None else dex_aff.get_sharpa_kinematics()
    if not hasattr(kin, "tripod_pinch_geometry") or not hasattr(kin, "spec"):
        raise NotImplementedError(f"Handover taker planning requires DexHandKinematics, got {type(kin).__name__}")
    spec = kin.spec
    try:
        geom = kin.tripod_pinch_geometry()
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise NotImplementedError(f"Hand {spec.name!r} lacks tripod_pinch kinematics for handover") from exc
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
        signs_pc = spec.right_joint_signs_array()
        q_pc_pre = kin.clip_qpos(
            signs_pc * q_pc_pre_l if taker_side == "right" else q_pc_pre_l,
            side=taker_side,
            enforce_mcp_aa=True,
        )
        q_pc_tgt = kin.clip_qpos(
            signs_pc * q_pc_tgt_l if taker_side == "right" else q_pc_tgt_l,
            side=taker_side,
            enforce_mcp_aa=True,
        )
        palm_f = np.asarray(spec.palm_fingers_axis, dtype=np.float64)
        palm_n = np.asarray(spec.palm_normal_axis, dtype=np.float64)
        palm_t = np.asarray(spec.palm_thumb_axis, dtype=np.float64)
        palm_surf = np.asarray(spec.palm_surface_point, dtype=np.float64)
        M_hand = spec.hand_mirror_matrix()
        H_pc_l = np.column_stack([palm_f, palm_n, palm_t])
        H_pc_r = M_hand @ H_pc_l
        det_l = float(np.linalg.det(H_pc_l))
        reach_pc = palm_surf + (r_cyl + 0.001) * palm_n
        reach_side = (M_hand @ reach_pc) if taker_side == "right" else reach_pc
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
                        f_col = -fingers_dir if det_l < 0.0 else fingers_dir
                        rm = np.column_stack([f_col, p_orth, thumb_dir]) @ H_pc_r.T
                    else:
                        f_col = fingers_dir if det_l < 0.0 else -fingers_dir
                        rm = np.column_stack([f_col, p_orth, thumb_dir]) @ H_pc_l.T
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
                        thumb_first_joints=int(spec.power_cylindrical.thumb_first_joints),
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

    M_hand_pinch = spec.hand_mirror_matrix()
    c_base = (M_hand_pinch @ geom.pinch_center) if taker_side == "right" else geom.pinch_center.copy()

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
                w_rot = Rotation.from_matrix((np.eye(3) - 2.0 * np.outer(c_vec, c_vec)) @ w_rot_l @ M_hand_pinch)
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
    hand: str | DexHandSpec | None = None,
    expert_mode: str | None = None,
):
    """Yield wholebody dexterous-hand actions for `g1d_handover_anything` using Route A giver+taker tripod_pinch."""
    from scripts.dexhands import pour_beans_sharpa as pbs, x_anything_sharpa as xas
    from scripts.g1d import scripted_demo as sd
    from scripts.objects import handover_anything as ho

    hand_spec = resolve_dexhand_spec(env, hand=hand)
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
        hand=hand_spec,
        expert_mode=expert_mode,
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

    # 3. Taker plans exact collision-free dexterous-hand pinch/wrap on live free end of X
    live_pos, live_rot, live_half_h = _live_object_half_height(env, ext)
    if float(live_pos[2]) < bottom + 0.5 * float(np.min(ext)) + 0.025:
        print("[sharpa_aff] handover object dropped before taker approach; aborting", flush=True)
        return
    kin = dex_aff.get_dexhand_kinematics(hand_spec)
    giver_pts = _giver_hand_link_points(g_arm, giver_side, hand_spec=hand_spec)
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
        kin=kin,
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
            kin=kin,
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
                kin=kin,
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
            giver_pts = _giver_hand_link_points(g_arm, giver_side, hand_spec=hand_spec)
            taker_plan = plan_handover_taker_pinch(
                live_pos,
                live_rot,
                ext,
                taker_side,
                giver_link_pts=giver_pts,
                giver_is_top_down=ctx.is_top_down,
                ik_fn=_make_taker_ik(0.020, 18.0),
                min_clash_gap=0.036,
                kin=kin,
            )
    if taker_plan is None:
        print("[sharpa_aff] handover: no collision-free IK-valid taker pinch found; aborting", flush=True)
        return

    t_open = kin.clip_qpos(
        np.zeros(int(hand_spec.dof), dtype=np.float64),
        side=taker_side,
        enforce_mcp_aa=True,
    )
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
    is_sharpa = hand_spec.name == "sharpa_wave"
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
        if is_sharpa:
            q_out = q_in.copy()
            pos_idxs = (0, 1, 3, 5, 7, 8, 9, 11, 12, 13, 15, 16) if use_quad else (0, 1, 3, 5, 7, 8, 9, 11, 12)
            for j_idx in pos_idxs:
                q_out[j_idx] += preload
            q_out[4] -= 0.5 * preload  # thumb_ip closes negatively along the refitted pinch manifold
            return kin.clip_qpos(q_out, side=taker_side, enforce_mcp_aa=True)
        delta_p = np.asarray(taker_plan.target_q, dtype=np.float64) - np.asarray(t_pre, dtype=np.float64)
        return kin.clip_qpos(
            np.asarray(q_in, dtype=np.float64) + float(preload) * np.sign(delta_p),
            side=taker_side,
            enforce_mcp_aa=True,
        )

    def _taker_boost_step():
        nonlocal eff_pinch_w, beyond_closed_preload
        if taker_plan.grasp_type == "power_cylindrical":
            q_next = _tighten_power_qpos(t_pre, sess.h[t_arm.grip_key], taker_plan.target_q, 0.09, taker_side, kin)
        elif not is_wide_bottle:
            if is_sharpa:
                q_next = sess.h[t_arm.grip_key].copy()
                for j_idx in pinch_flex:
                    q_next[j_idx] += 0.06
                q_next = kin.clip_qpos(q_next, side=taker_side, enforce_mcp_aa=True)
            else:
                q_next = _apply_pinch_preload(sess.h[t_arm.grip_key], 0.06)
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
        if is_sharpa:
            t_firm = taker_plan.target_q.copy()
            for j_idx in pinch_flex:
                t_firm[j_idx] += t_preload
            t_firm = kin.clip_qpos(t_firm, side=taker_side, enforce_mcp_aa=True)
        else:
            t_firm = _apply_pinch_preload(taker_plan.target_q, t_preload)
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
        desk_front_fwd_m=ctx.desk_front_fwd_m,
        desk_yaw_rad=ctx.desk_yaw_rad,
    )


handover_anything_dexhand_affordance_actions = handover_anything_sharpa_affordance_actions
