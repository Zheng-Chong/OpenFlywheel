"""Standardized 20-DoF non-grasp primitives & 11-relation placement sampler for G1-D Wuji Hand 2.1 (Glove).

Designed strictly for `g1d_wuji_hand2_1_with_glove` (`model_contract.json`):
  - Joint order (20 DoF/hand):
      0..3:   thumb (cmc_flex, cmc_abd, mcp, ip)
      4..7:   index_finger (mcp_flex, mcp_abd, pip, dip)
      8..11:  middle_finger (mcp_flex, mcp_abd, pip, dip)
      12..15: ring_finger (mcp_flex, mcp_abd, pip, dip)
      16..19: pinky (mcp_flex, mcp_abd, pip, dip)
  - Enforces inter-finger abduction safety window `|mcp_abd| <= 0.06 rad` (indices 5, 9, 13, 17).
  - Pure geometric + kinematic primitives with zero reliance on fingertip tactile sensors.
  - Supports the 4 non-grasp P0 primitives:
      1. `index_poke`   (`press`, `turn_on`, `turn_off`)
      2. `palm_push`    (`push`, `close`)
      3. `hook_pull`    (`pull`, `open`)
      4. `pinch_twist`  (`turn`, `turn_on`, `turn_off` rotary knobs/caps)
  - Also provides `sample_relation_placement()` covering all 11 canonical `RELATIONS`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1d.wuji_skill_vocab import RELATIONS_SET

ROOT = Path(__file__).resolve().parents[2]
WUJI_GLOVE_CONTRACT_PATH = ROOT / "real2sim" / "robot" / "g1d_wuji_hand2_1_with_glove" / "model_contract.json"
HAND_DIM = 20
MCP_ABD_INDICES: tuple[int, ...] = (5, 9, 13, 17)
MAX_SAFE_MCP_ABD = 0.06  # rad: prevents inter-finger collision under 0.2 N·m abduction limit

# Mount-frame (`l_mount` / `r_mount`) contact offsets (m) matching `robot.urdf` FK (`cup_grasp_demo.WUJI`):
# fingers along -Z (tips ~0.20 m), palm normal -Y (left) / +Y (right), thumb +X (both sides, Y-mirrored).
INDEX_TIP_OFFSET_LEFT = np.array([0.028, -0.008, -0.185], dtype=np.float64)
PALM_PAD_OFFSET_LEFT = np.array([0.000, -0.022, -0.105], dtype=np.float64)
HOOK_POCKET_OFFSET_LEFT = np.array([0.000, -0.032, -0.135], dtype=np.float64)
PINCH_CENTER_OFFSET_LEFT = np.array([0.022, -0.032, -0.145], dtype=np.float64)

_LIMITS_CACHE: dict[str, np.ndarray] = {}


def glove_wuji_limits(side: str = "left") -> np.ndarray:
    """Return (20, 2) [lower, upper] joint limits from `g1d_wuji_hand2_1_with_glove/model_contract.json`."""
    if side not in ("left", "right"):
        raise ValueError(f"Invalid hand side={side!r}")
    if side in _LIMITS_CACHE:
        return _LIMITS_CACHE[side].copy()
    data = json.loads(WUJI_GLOVE_CONTRACT_PATH.read_text(encoding="utf-8"))
    hand = data["hands"][side]
    lim = np.array(
        [[float(hand["limits"][j]["lower"]), float(hand["limits"][j]["upper"])] for j in hand["joints"]],
        dtype=np.float64,
    )
    _LIMITS_CACHE[side] = lim
    return lim.copy()


def clip_safe_wuji_qpos(
    q: Sequence[float] | np.ndarray,
    side: str = "left",
    limits: np.ndarray | None = None,
    *,
    max_mcp_abd: float = MAX_SAFE_MCP_ABD,
) -> np.ndarray:
    """Clip a 20D Wuji Hand 2.1 command to contract joint limits and the safe `|mcp_abd| <= max_mcp_abd` window."""
    arr = np.asarray(q, dtype=np.float64).reshape(HAND_DIM).copy()
    lim = glove_wuji_limits(side) if limits is None else np.asarray(limits, dtype=np.float64).reshape(HAND_DIM, 2)
    arr = np.clip(arr, lim[:, 0], lim[:, 1])
    abd_cap = float(max(0.0, max_mcp_abd))
    for idx in MCP_ABD_INDICES:
        arr[idx] = float(np.clip(arr[idx], -abd_cap, abd_cap))
    return arr


def _mirror_offset(offset_left: np.ndarray, side: str) -> np.ndarray:
    """Mirror a mount-frame 3D contact offset from left hand to right hand (`l_mount` -> `r_mount`)."""
    out = np.asarray(offset_left, dtype=np.float64).reshape(3).copy()
    if side == "right":
        out[1] = -out[1]
    return out


# ---------------------------------------------------------------------------
# 1. Standardized 20-DoF Non-Grasp Hand Configurations
# ---------------------------------------------------------------------------


def index_poke_qpos(side: str = "left", limits: np.ndarray | None = None) -> np.ndarray:
    """20D `index_poke` pose: index finger straight & extended, thumb + middle/ring/pinky cleanly curled clear."""
    thumb_tuck = [0.25, -1.25, 0.95, 0.90]
    index_ext = [0.06, 0.0, 0.08, 0.05]
    curled = [1.35, 0.0, 1.65, 1.25]
    raw = np.array(thumb_tuck + index_ext + curled + curled + curled, dtype=np.float64)
    return clip_safe_wuji_qpos(raw, side=side, limits=limits)


def palm_push_qpos(side: str = "left", limits: np.ndarray | None = None) -> np.ndarray:
    """20D `palm_push` pose: 4 fingers aligned with mild protective flexion, thumb tucked at side (0 abduction)."""
    thumb_side = [0.15, -0.35, 0.35, 0.30]
    finger_flat = [0.22, 0.0, 0.18, 0.12]
    raw = np.array(thumb_side + finger_flat * 4, dtype=np.float64)
    return clip_safe_wuji_qpos(raw, side=side, limits=limits)


def hook_pull_qpos(
    side: str = "left",
    limits: np.ndarray | None = None,
    *,
    hook_strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(approach_q, hooked_q)` 20D poses for `hook_pull` (open flat -> 4-finger curled hook)."""
    s = float(np.clip(hook_strength, 0.5, 1.3))
    thumb_clear = [0.0, -0.60, 0.15, 0.10]
    approach_finger = [0.10, 0.0, 0.20, 0.15]
    hooked_finger = [0.38 * s, 0.0, 1.25 * s, 0.95 * s]
    q_app = clip_safe_wuji_qpos(np.array(thumb_clear + approach_finger * 4, dtype=np.float64), side=side, limits=limits)
    q_hook = clip_safe_wuji_qpos(np.array(thumb_clear + hooked_finger * 4, dtype=np.float64), side=side, limits=limits)
    return q_app, q_hook


def pinch_twist_qpos(
    side: str = "left",
    diameter_m: float = 0.035,
    limits: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(preshape_q, closed_q)` 20D poses for `pinch_twist` (3-finger opposition, ring/pinky tucked)."""
    d = float(np.clip(diameter_m, 0.012, 0.070))
    # Smaller knob -> slightly deeper opposition flexion
    closeness = float(np.clip((0.065 - d) / 0.053, 0.0, 1.0))
    tucked = [1.35, 0.0, 1.65, 1.25]
    pre_raw = np.array(
        [0.05, -1.35, 0.12, 0.10] + [0.12, 0.0, 0.25, 0.15] * 2 + tucked + tucked,
        dtype=np.float64,
    )
    closed_raw = np.array(
        [
            0.12 + 0.18 * closeness,
            -1.42,
            0.78 + 0.38 * closeness,
            0.82 + 0.38 * closeness,
        ]
        + [
            0.75 + 0.35 * closeness,
            0.0,
            0.95 + 0.40 * closeness,
            0.75 + 0.35 * closeness,
        ]
        * 2
        + tucked
        + tucked,
        dtype=np.float64,
    )
    q_pre = clip_safe_wuji_qpos(pre_raw, side=side, limits=limits)
    q_closed = clip_safe_wuji_qpos(closed_raw, side=side, limits=limits)
    return q_pre, q_closed


# ---------------------------------------------------------------------------
# 2. World-Frame Waypoint Planners for the 4 Non-Grasp Primitives
# ---------------------------------------------------------------------------


def _orthonormal_frame_from_neg_z(approach_dir: np.ndarray, ref_up: np.ndarray | None = None) -> Rotation:
    """Build a right-handed mount rotation whose `-Z` (finger extension axis) aligns with `approach_dir`."""
    z_neg = np.asarray(approach_dir, dtype=np.float64).reshape(3)
    zn = float(np.linalg.norm(z_neg))
    if zn < 1e-6:
        raise ValueError("approach_dir must be non-zero")
    z_axis = -(z_neg / zn)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if ref_up is None else np.asarray(ref_up, dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.92:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-9)
    return Rotation.from_matrix(np.column_stack([x_axis, y_axis, z_axis]))


@dataclass(frozen=True)
class PrimitiveWaypoints:
    """Mount-frame waypoints + 20D hand targets for executing a non-grasp primitive."""

    primitive: str
    side: str
    mount_rot: Rotation
    hover_pos: np.ndarray
    approach_pos: np.ndarray
    contact_pos: np.ndarray
    action_end_pos: np.ndarray
    retreat_pos: np.ndarray
    approach_qpos: np.ndarray
    action_qpos: np.ndarray
    action_end_rot: Rotation | None = None


def plan_index_poke_waypoints(
    target_point: Sequence[float],
    surface_normal: Sequence[float] = (0.0, 0.0, 1.0),
    *,
    side: str = "right",
    stroke_depth_m: float = 0.018,
    hover_dist_m: float = 0.075,
    approach_dist_m: float = 0.025,
    limits: np.ndarray | None = None,
) -> PrimitiveWaypoints:
    """Plan `index_poke` waypoints along `-surface_normal` for `press` / `turn_on` / `turn_off`."""
    pt = np.asarray(target_point, dtype=np.float64).reshape(3)
    n = np.asarray(surface_normal, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-6:
        raise ValueError("surface_normal must be non-zero")
    n_u = n / n_norm
    poke_dir = -n_u  # press into the surface
    mount_rot = _orthonormal_frame_from_neg_z(poke_dir)
    tip_off_w = mount_rot.apply(_mirror_offset(INDEX_TIP_OFFSET_LEFT, side))
    contact_w = pt - tip_off_w
    hover_w = contact_w + float(hover_dist_m) * n_u
    approach_w = contact_w + float(approach_dist_m) * n_u
    pressed_w = contact_w + float(stroke_depth_m) * poke_dir
    q_poke = index_poke_qpos(side=side, limits=limits)
    return PrimitiveWaypoints(
        primitive="index_poke",
        side=side,
        mount_rot=mount_rot,
        hover_pos=hover_w,
        approach_pos=approach_w,
        contact_pos=contact_w,
        action_end_pos=pressed_w,
        retreat_pos=hover_w,
        approach_qpos=q_poke,
        action_qpos=q_poke,
        action_end_rot=mount_rot,
    )


def _palm_aligned_frame(palm_dir: np.ndarray, side: str, ref_thumb: np.ndarray | None = None) -> Rotation:
    """Build a right-handed mount rotation whose palm normal (`-Y` left / `+Y` right) aligns with `palm_dir`
    while keeping thumb (`+X`) pointing roughly along `ref_thumb` (default `+Z` world-up, clear of desk/housing)."""
    d = np.asarray(palm_dir, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn < 1e-6:
        raise ValueError("palm_dir must be non-zero")
    d_u = d / dn
    palm_sign = -1.0 if side == "left" else 1.0
    y_axis = palm_sign * d_u
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if ref_thumb is None else np.asarray(ref_thumb, dtype=np.float64)
    if abs(float(np.dot(y_axis, up))) > 0.9:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = up - float(np.dot(up, y_axis)) * y_axis
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= max(float(np.linalg.norm(z_axis)), 1e-9)
    return Rotation.from_matrix(np.column_stack([x_axis, y_axis, z_axis]))


def plan_palm_push_waypoints(
    contact_point: Sequence[float],
    push_dir: Sequence[float],
    *,
    side: str = "right",
    push_dist_m: float = 0.14,
    pre_dist_m: float = 0.055,
    hover_z_m: float = 0.09,
    limits: np.ndarray | None = None,
) -> PrimitiveWaypoints:
    """Plan `palm_push` waypoints along `push_dir` for `push` / `close`."""
    pt = np.asarray(contact_point, dtype=np.float64).reshape(3)
    d = np.asarray(push_dir, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn < 1e-6:
        raise ValueError("push_dir must be non-zero")
    d_u = d / dn
    # Align true palm normal (-Y left / +Y right) with push_dir; keep thumb (+X) pointing up clear of contact
    mount_rot = _palm_aligned_frame(d_u, side)
    pad_off_w = mount_rot.apply(_mirror_offset(PALM_PAD_OFFSET_LEFT, side))
    contact_w = pt - pad_off_w
    approach_w = contact_w - float(pre_dist_m) * d_u
    hover_w = approach_w + np.array([0.0, 0.0, float(hover_z_m)], dtype=np.float64)
    end_w = contact_w + float(push_dist_m) * d_u
    retreat_w = end_w - float(pre_dist_m) * d_u + np.array([0.0, 0.0, float(hover_z_m)], dtype=np.float64)
    q_push = palm_push_qpos(side=side, limits=limits)
    return PrimitiveWaypoints(
        primitive="palm_push",
        side=side,
        mount_rot=mount_rot,
        hover_pos=hover_w,
        approach_pos=approach_w,
        contact_pos=contact_w,
        action_end_pos=end_w,
        retreat_pos=retreat_w,
        approach_qpos=q_push,
        action_qpos=q_push,
        action_end_rot=mount_rot,
    )


def plan_hook_pull_waypoints(
    handle_point: Sequence[float],
    pull_dir: Sequence[float],
    *,
    side: str = "right",
    pull_dist_m: float = 0.14,
    pre_dist_m: float = 0.055,
    hover_z_m: float = 0.09,
    limits: np.ndarray | None = None,
) -> PrimitiveWaypoints:
    """Plan `hook_pull` waypoints along `pull_dir` for `pull` / `open`."""
    pt = np.asarray(handle_point, dtype=np.float64).reshape(3)
    d = np.asarray(pull_dir, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn < 1e-6:
        raise ValueError("pull_dir must be non-zero")
    d_u = d / dn
    # Align true palm normal (-Y left / +Y right) with +pull_dir so curled 4 fingers hook behind handle and pull
    # along +pull_dir while thumb (+X) stays pointing up, clear of the tabletop/housing
    mount_rot = _palm_aligned_frame(d_u, side)
    hook_off_w = mount_rot.apply(_mirror_offset(HOOK_POCKET_OFFSET_LEFT, side))
    contact_w = pt - hook_off_w
    approach_w = contact_w + float(pre_dist_m) * d_u
    hover_w = approach_w + np.array([0.0, 0.0, float(hover_z_m)], dtype=np.float64)
    end_w = contact_w + float(pull_dist_m) * d_u
    retreat_w = end_w + np.array([0.0, 0.0, float(hover_z_m)], dtype=np.float64)
    q_app, q_hook = hook_pull_qpos(side=side, limits=limits)
    return PrimitiveWaypoints(
        primitive="hook_pull",
        side=side,
        mount_rot=mount_rot,
        hover_pos=hover_w,
        approach_pos=approach_w,
        contact_pos=contact_w,
        action_end_pos=end_w,
        retreat_pos=retreat_w,
        approach_qpos=q_app,
        action_qpos=q_hook,
        action_end_rot=mount_rot,
    )


def plan_pinch_twist_waypoints(
    knob_center: Sequence[float],
    rot_axis: Sequence[float] = (0.0, 0.0, 1.0),
    *,
    angle_rad: float = float(np.deg2rad(90.0)),
    diameter_m: float = 0.035,
    side: str = "right",
    hover_dist_m: float = 0.08,
    limits: np.ndarray | None = None,
) -> PrimitiveWaypoints:
    """Plan `pinch_twist` waypoints around `rot_axis` for `turn` / rotary `turn_on` / `turn_off`."""
    pt = np.asarray(knob_center, dtype=np.float64).reshape(3)
    ax = np.asarray(rot_axis, dtype=np.float64).reshape(3)
    an = float(np.linalg.norm(ax))
    if an < 1e-6:
        raise ValueError("rot_axis must be non-zero")
    ax_u = ax / an
    mount_rot = _orthonormal_frame_from_neg_z(-ax_u)
    pinch_off_l = _mirror_offset(PINCH_CENTER_OFFSET_LEFT, side)
    contact_w = pt - mount_rot.apply(pinch_off_l)
    approach_w = contact_w + 0.035 * ax_u
    hover_w = contact_w + float(hover_dist_m) * ax_u
    twist_rot = Rotation.from_rotvec(ax_u * float(angle_rad)) * mount_rot
    # Rotate mount position about knob_center so fingertip pinch center stays pinned on the knob axis
    end_w = pt - twist_rot.apply(pinch_off_l)
    retreat_w = end_w + float(hover_dist_m) * ax_u
    q_pre, q_closed = pinch_twist_qpos(side=side, diameter_m=diameter_m, limits=limits)
    return PrimitiveWaypoints(
        primitive="pinch_twist",
        side=side,
        mount_rot=mount_rot,
        hover_pos=hover_w,
        approach_pos=approach_w,
        contact_pos=contact_w,
        action_end_pos=end_w,
        retreat_pos=retreat_w,
        approach_qpos=q_pre,
        action_qpos=q_closed,
        action_end_rot=twist_rot,
    )


# ---------------------------------------------------------------------------
# 3. 11-Relation Spatial Placement Sampler (for `place`)
# ---------------------------------------------------------------------------


def sample_relation_placement(
    target_center: Sequence[float],
    target_size: Sequence[float],
    obj_size: Sequence[float],
    relation: str,
    *,
    table_z: float = 0.72,
    clearance_m: float = 0.035,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compute a world-frame `(x, y, z)` object center satisfying any of the 11 canonical `RELATIONS`.

    Robot convention (G1-D office / szlab): robot faces `+Y` (desk spans `y in [-0.55, -0.25]`),
    robot's left is `-X`, robot's right is `+X`, closer to robot (`in front of`) is `-Y`,
    farther from robot (`behind`) is `+Y`.
    """
    rel = str(relation).strip().lower()
    if rel not in RELATIONS_SET:
        raise ValueError(f"Unsupported relation={relation!r}; expected one of {sorted(RELATIONS_SET)}")
    tc = np.asarray(target_center, dtype=np.float64).reshape(3)
    ts = np.asarray(target_size, dtype=np.float64).reshape(3)
    os_ = np.asarray(obj_size, dtype=np.float64).reshape(3)
    gen = rng if rng is not None else np.random.default_rng(0)

    obj_z_table = float(table_z) + 0.5 * float(os_[2]) + 0.004
    obj_z_top = float(tc[2]) + 0.5 * float(ts[2]) + 0.5 * float(os_[2]) + 0.004
    dx = 0.5 * (float(ts[0]) + float(os_[0])) + float(clearance_m)
    dy = 0.5 * (float(ts[1]) + float(os_[1])) + float(clearance_m)

    if rel in ("on", "onto"):
        return np.array([float(tc[0]), float(tc[1]), obj_z_top], dtype=np.float64)
    if rel in ("in", "into", "inside"):
        # Inside container cavity (slightly above container floor)
        cavity_z = float(tc[2]) - 0.25 * float(ts[2]) + 0.5 * float(os_[2]) + 0.006
        return np.array([float(tc[0]), float(tc[1]), max(obj_z_table, cavity_z)], dtype=np.float64)
    if rel == "left of":
        return np.array([float(tc[0]) - dx, float(tc[1]), obj_z_table], dtype=np.float64)
    if rel == "right of":
        return np.array([float(tc[0]) + dx, float(tc[1]), obj_z_table], dtype=np.float64)
    if rel == "in front of":
        return np.array([float(tc[0]), float(tc[1]) - dy, obj_z_table], dtype=np.float64)
    if rel == "behind":
        return np.array([float(tc[0]), float(tc[1]) + dy, obj_z_table], dtype=np.float64)
    if rel == "next to":
        sign = -1.0 if float(gen.random()) < 0.5 else 1.0
        return np.array([float(tc[0]) + sign * dx, float(tc[1]), obj_z_table], dtype=np.float64)
    if rel == "under":
        # Below elevated shelf/arch target (bounded safely above tabletop)
        under_z = min(obj_z_table, float(tc[2]) - 0.5 * float(ts[2]) - 0.5 * float(os_[2]))
        return np.array([float(tc[0]), float(tc[1]), max(obj_z_table, under_z)], dtype=np.float64)
    raise ValueError(f"Unhandled relation={rel!r}")
