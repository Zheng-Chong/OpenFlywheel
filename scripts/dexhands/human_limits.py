"""Human physiological & comfort-zone joint limits for G1-D arms and dexterous hands.

Hardware URDF limits on G1-D and dexterous hands (especially Wuji Hand 2.1/2.2) exceed human
anatomical ranges and permit severe hyperextension:
  - G1-D elbow: URDF [-60, +120] deg; zero pose is ~82 deg flexed and +82.2 deg (+1.434 rad) is
    fully straight, so +82..+120 deg bends the forearm up to 38 deg backwards (hyperextension).
  - G1-D wrist: at zero (handshake orientation, thumb +Z, palm inward), wrist_pitch is radial/ulnar
    deviation (human [-25, +40] deg vs URDF +-92.5 deg) and wrist_yaw is flexion/extension
    (human ~[-75, +65] deg vs URDF +-92.5 deg).
  - G1-D shoulder: URDF allows 91 deg inward adduction through the torso and +-150 deg humeral yaw.
  - Wuji Hand 2.1/2.2: URDF allows -60 deg backward hyperextension on ALL four fingers' MCP/PIP/DIP
    and thumb MCP/IP, -68 deg on thumb CMC flexion, and -85 deg over-abduction on thumb CMC.

This module provides a single solver-layer source of truth without modifying hardware URDF files:
  - ``profile="anatomical"`` (default): human physiological limits — eliminates backward elbow,
    wrist, and finger hyperextension while preserving task workspace reachability.
  - ``profile="comfort"``: narrower ergonomic comfort zone for relaxed human-like trajectories.
  - ``profile="hardware"``: pass-through to raw hardware URDF / contract limits.

Runtime override via environment variable ``OFW_HUMAN_LIMITS``:
  - ``anatomical`` / ``physiological`` / ``1`` / ``on`` / ``true`` (default)
  - ``comfort``
  - ``hardware`` / ``0`` / ``off`` / ``false`` / ``none``
"""

from __future__ import annotations

import math
import os
from typing import Sequence

import numpy as np

ENV_VAR = "OFW_HUMAN_LIMITS"
TORSO_CLEARANCE_ENV_VAR = "OFW_TORSO_CLEARANCE"
DEFAULT_PROFILE = "anatomical"
DEFAULT_TORSO_CLEARANCE_M = 0.025  # 25 mm minimum surface air gap between arm/hand and torso/head/column

PROFILE_ANATOMICAL = "anatomical"
PROFILE_COMFORT = "comfort"
PROFILE_HARDWARE = "hardware"

ARM_JOINT_SUFFIXES: tuple[str, ...] = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)

# ---------------------------------------------------------------------------
# G1-D 7-DoF Arm Limits (radians) — verified against URDF FK in torso_link
#   Order: [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw]
#   Sign conventions (left arm; right arm mirrors roll, shoulder_yaw, wrist_roll, wrist_yaw):
#     shoulder_pitch: negative lifts forward/up, positive swings back/down
#     shoulder_roll:  left + outward abduction / - inward adduction; right mirrored
#     shoulder_yaw:   left + external rotation / - internal rotation; right mirrored
#     elbow:          -1.047 (~140 deg flexed) -> 0 (~82 deg flexed) -> +1.434 (straight) -> +2.094 (-38 deg hyperext!)
#     wrist_roll:     forearm pronation / supination
#     wrist_pitch:    radial (-) / ulnar (+) deviation in neutral thumb-up pose (same sign left & right)
#     wrist_yaw:      left - flexion / + extension; right + flexion / - extension
# ---------------------------------------------------------------------------

ARM_LIMITS_LEFT_ANATOMICAL = np.array(
    [
        [math.radians(-140.0), math.radians(60.0)],  # shoulder_pitch: [-2.443, +1.047]
        [math.radians(8.0), math.radians(95.0)],  # shoulder_roll:  [+0.140, +1.658] (+25 mm side torso clearance)
        [math.radians(-90.0), math.radians(90.0)],  # shoulder_yaw:   [-1.571, +1.571] (no 150 deg arm twist)
        [math.radians(-60.0), math.radians(78.0)],  # elbow:          [-1.047, +1.361] (no hyperext, >=4 deg bend)
        [math.radians(-85.0), math.radians(85.0)],  # wrist_roll:     [-1.484, +1.484] (human pronation/supination)
        [math.radians(-25.0), math.radians(40.0)],  # wrist_pitch:    [-0.436, +0.698] (human radial/ulnar deviation)
        [math.radians(-75.0), math.radians(65.0)],  # wrist_yaw:      [-1.309, +1.134] (human flexion/extension)
    ],
    dtype=np.float64,
)

ARM_LIMITS_LEFT_COMFORT = np.array(
    [
        [math.radians(-120.0), math.radians(48.0)],  # shoulder_pitch
        [math.radians(12.0), math.radians(75.0)],  # shoulder_roll (+38 mm side torso clearance)
        [math.radians(-70.0), math.radians(70.0)],  # shoulder_yaw
        [math.radians(-54.0), math.radians(68.0)],  # elbow (always >=14 deg flexed)
        [math.radians(-70.0), math.radians(70.0)],  # wrist_roll
        [math.radians(-20.0), math.radians(30.0)],  # wrist_pitch
        [math.radians(-60.0), math.radians(50.0)],  # wrist_yaw
    ],
    dtype=np.float64,
)

# Right-arm mirroring mask: -1 flips [lo, hi] -> [-hi, -lo]
_RIGHT_ARM_MIRROR_INDICES = (1, 2, 4, 6)


def _mirror_arm_bounds(left_bounds: np.ndarray) -> np.ndarray:
    out = np.asarray(left_bounds, dtype=np.float64).copy()
    for idx in _RIGHT_ARM_MIRROR_INDICES:
        lo, hi = out[idx]
        out[idx] = [-hi, -lo]
    return out


ARM_LIMITS_RIGHT_ANATOMICAL = _mirror_arm_bounds(ARM_LIMITS_LEFT_ANATOMICAL)
ARM_LIMITS_RIGHT_COMFORT = _mirror_arm_bounds(ARM_LIMITS_LEFT_COMFORT)

# Natural nullspace resting posture for 7-DoF G1-D arm (comfortable bent elbow, outward shoulder, straight wrist)
NATURAL_ARM_POSTURE_LEFT = np.array([-0.25, 0.48, 0.15, -0.65, 0.0, 0.0, 0.0], dtype=np.float64)
NATURAL_ARM_POSTURE_RIGHT = np.array([-0.25, -0.48, -0.15, -0.65, 0.0, 0.0, 0.0], dtype=np.float64)
NATURAL_ARM_POSTURE_WEIGHTS = np.array([0.03, 0.10, 0.06, 0.05, 0.12, 0.24, 0.20], dtype=np.float64)

# ---------------------------------------------------------------------------
# Wuji Hand 2.1 / 2.2 (20 DoF, identical joint sign conventions on left & right)
#   0..3:   thumb [cmc_flex, cmc_abd, mcp, ip]
#   4..7:   index [mcp_flex, mcp_abd, pip, dip]
#   8..11:  middle [mcp_flex, mcp_abd, pip, dip]
#   12..15: ring [mcp_flex, mcp_abd, pip, dip]
#   16..19: pinky [mcp_flex, mcp_abd, pip, dip]
# ---------------------------------------------------------------------------

WUJI_JOINT_SUFFIXES: tuple[str, ...] = (
    "thumb_cmc_flex",
    "thumb_cmc_abd",
    "thumb_mcp",
    "thumb_ip",
    "index_finger_mcp_flex",
    "index_finger_mcp_abd",
    "index_finger_pip",
    "index_finger_dip",
    "middle_finger_mcp_flex",
    "middle_finger_mcp_abd",
    "middle_finger_pip",
    "middle_finger_dip",
    "ring_finger_mcp_flex",
    "ring_finger_mcp_abd",
    "ring_finger_pip",
    "ring_finger_dip",
    "pinky_mcp_flex",
    "pinky_mcp_abd",
    "pinky_pip",
    "pinky_dip",
)

WUJI_LIMITS_ANATOMICAL = np.array(
    [
        # Thumb: zero backward hyperextension on cmc_flex/mcp/ip; cmc_abd >= -48 deg keeps thumb <= 90 deg
        # perpendicular to index finger (URDF has ~43.5 deg static thumb offset, so -60 deg exceeds 100 deg!).
        [0.0, math.radians(72.0)],  # 0: thumb_cmc_flex  (URDF -68..+74 deg)
        [math.radians(-48.0), math.radians(20.0)],  # 1: thumb_cmc_abd (URDF -85..+40 deg -> ~87 deg max to index)
        [0.0, math.radians(72.0)],  # 2: thumb_mcp       (URDF -60..+90 deg; avoids palm burial)
        [0.0, math.radians(80.0)],  # 3: thumb_ip        (URDF -60..+90 deg; avoids palm burial)
        # Index: zero backward hyperextension; asymmetric mcp_abd (-15 outward toward thumb, +5 inward) prevents clash
        [0.0, math.radians(90.0)],  # 4: index_mcp_flex  (URDF -60..+90 deg)
        [math.radians(-15.0), math.radians(5.0)],  # 5: index_mcp_abd   (>=22 mm min gap to middle finger)
        [0.0, math.radians(100.0)],  # 6: index_pip       (URDF -60..+120 deg)
        [0.0, math.radians(75.0)],  # 7: index_dip       (URDF -60..+90 deg)
        # Middle
        [0.0, math.radians(90.0)],  # 8: middle_mcp_flex
        [math.radians(-5.0), math.radians(5.0)],  # 9: middle_mcp_abd  (zero neighbor collision)
        [0.0, math.radians(100.0)],  # 10: middle_pip
        [0.0, math.radians(75.0)],  # 11: middle_dip
        # Ring
        [0.0, math.radians(90.0)],  # 12: ring_mcp_flex
        [math.radians(-5.0), math.radians(5.0)],  # 13: ring_mcp_abd    (zero neighbor collision)
        [0.0, math.radians(100.0)],  # 14: ring_pip
        [0.0, math.radians(75.0)],  # 15: ring_dip
        # Pinky: asymmetric mcp_abd (-5 inward toward ring, +15 outward)
        [0.0, math.radians(90.0)],  # 16: pinky_mcp_flex
        [math.radians(-5.0), math.radians(15.0)],  # 17: pinky_mcp_abd   (>=22 mm min gap to ring finger)
        [0.0, math.radians(100.0)],  # 18: pinky_pip
        [0.0, math.radians(75.0)],  # 19: pinky_dip
    ],
    dtype=np.float64,
)

WUJI_LIMITS_COMFORT = np.array(
    [
        [math.radians(2.0), math.radians(65.0)],  # thumb_cmc_flex
        [math.radians(-38.0), math.radians(15.0)],  # thumb_cmc_abd (~77 deg max to index)
        [math.radians(2.0), math.radians(68.0)],  # thumb_mcp
        [math.radians(2.0), math.radians(72.0)],  # thumb_ip
        [0.0, math.radians(85.0)],
        [math.radians(-10.0), math.radians(3.0)],
        [math.radians(3.0), math.radians(95.0)],
        [0.0, math.radians(70.0)],
        [0.0, math.radians(85.0)],
        [math.radians(-3.0), math.radians(3.0)],
        [math.radians(3.0), math.radians(95.0)],
        [0.0, math.radians(70.0)],
        [0.0, math.radians(85.0)],
        [math.radians(-3.0), math.radians(3.0)],
        [math.radians(3.0), math.radians(95.0)],
        [0.0, math.radians(70.0)],
        [0.0, math.radians(85.0)],
        [math.radians(-3.0), math.radians(10.0)],
        [math.radians(3.0), math.radians(95.0)],
        [0.0, math.radians(70.0)],
    ],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Sharpa Wave (22 DoF, identical joint sign conventions on left & right)
#   URDF already has PIP/DIP >= 0 and thumb_IP >= 0; thumb_MCP_FE=-0.524 is calibrated
#   for opposed tripod pinch when thumb_CMC_FE=1.92. We tighten finger MCP_FE hyperextension
#   and finger MCP_AA splay.
# ---------------------------------------------------------------------------

SHARPA_JOINT_SUFFIXES: tuple[str, ...] = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)

SHARPA_LIMITS_ANATOMICAL = np.array(
    [
        [math.radians(-5.0), math.radians(110.0)],  # 0: thumb_CMC_FE (keep 1.920 upper for tripod pinch)
        [math.radians(-20.0), math.radians(20.0)],  # 1: thumb_CMC_AA
        [math.radians(-30.0), math.radians(80.0)],  # 2: thumb_MCP_FE (keep -0.524 calibrated pinch range)
        [math.radians(-20.0), math.radians(20.0)],  # 3: thumb_MCP_AA
        [0.0, math.radians(90.0)],  # 4: thumb_IP
        [0.0, math.radians(90.0)],  # 5: index_MCP_FE (eliminate -10 deg hyperextension)
        [math.radians(-15.0), math.radians(15.0)],  # 6: index_MCP_AA
        [0.0, math.radians(100.0)],  # 7: index_PIP
        [0.0, math.radians(80.0)],  # 8: index_DIP
        [0.0, math.radians(90.0)],  # 9: middle_MCP_FE
        [math.radians(-12.0), math.radians(12.0)],  # 10: middle_MCP_AA
        [0.0, math.radians(100.0)],  # 11: middle_PIP
        [0.0, math.radians(80.0)],  # 12: middle_DIP
        [0.0, math.radians(90.0)],  # 13: ring_MCP_FE
        [math.radians(-12.0), math.radians(12.0)],  # 14: ring_MCP_AA
        [0.0, math.radians(100.0)],  # 15: ring_PIP
        [0.0, math.radians(80.0)],  # 16: ring_DIP
        [0.0, math.radians(15.0)],  # 17: pinky_CMC
        [0.0, math.radians(90.0)],  # 18: pinky_MCP_FE
        [math.radians(-15.0), math.radians(15.0)],  # 19: pinky_MCP_AA
        [0.0, math.radians(100.0)],  # 20: pinky_PIP
        [0.0, math.radians(80.0)],  # 21: pinky_DIP
    ],
    dtype=np.float64,
)

SHARPA_LIMITS_COMFORT = np.array(
    [
        [0.0, math.radians(105.0)],
        [math.radians(-16.0), math.radians(16.0)],
        [math.radians(-30.0), math.radians(72.0)],
        [math.radians(-15.0), math.radians(15.0)],
        [0.0, math.radians(82.0)],
        [0.0, math.radians(85.0)],
        [math.radians(-10.0), math.radians(10.0)],
        [0.0, math.radians(95.0)],
        [0.0, math.radians(72.0)],
        [0.0, math.radians(85.0)],
        [math.radians(-8.0), math.radians(8.0)],
        [0.0, math.radians(95.0)],
        [0.0, math.radians(72.0)],
        [0.0, math.radians(85.0)],
        [math.radians(-8.0), math.radians(8.0)],
        [0.0, math.radians(95.0)],
        [0.0, math.radians(72.0)],
        [0.0, math.radians(14.0)],
        [0.0, math.radians(85.0)],
        [math.radians(-10.0), math.radians(10.0)],
        [0.0, math.radians(95.0)],
        [0.0, math.radians(72.0)],
    ],
    dtype=np.float64,
)


def active_profile(profile: str | None = None) -> str:
    """Resolve active limit profile from explicit arg or ``OFW_HUMAN_LIMITS`` env var."""
    raw = DEFAULT_PROFILE if profile is None else str(profile)
    if profile is None:
        raw = os.environ.get(ENV_VAR, DEFAULT_PROFILE)
    low = raw.strip().lower()
    if low in ("", "1", "on", "true", "yes", "anatomical", "physiological", "human", "default"):
        return PROFILE_ANATOMICAL
    if low in ("comfort", "ergonomic", "relaxed"):
        return PROFILE_COMFORT
    if low in ("0", "off", "false", "no", "hardware", "raw", "none", "urdf"):
        return PROFILE_HARDWARE
    raise ValueError(f"Unknown human limit profile {raw!r}; expected 'anatomical', 'comfort', or 'hardware'")


def infer_arm_side(
    *,
    side: str | None = None,
    joint_names: Sequence[str] | None = None,
    arm_key: str | None = None,
) -> str | None:
    """Infer ``'left'`` or ``'right'`` from explicit side, arm_key, or joint names."""
    if side is not None:
        s = str(side).strip().lower()
        if s in ("l", "left"):
            return "left"
        if s in ("r", "right"):
            return "right"
    if arm_key is not None:
        k = str(arm_key).strip().lower()
        if "left" in k or k.startswith("l_"):
            return "left"
        if "right" in k or k.startswith("r_"):
            return "right"
    if joint_names:
        for name in joint_names:
            low = str(name).strip().lower()
            if low.startswith("left_") or low.startswith("l_"):
                return "left"
            if low.startswith("right_") or low.startswith("r_"):
                return "right"
    return None


def _normalize_hand_type(
    hand_type: str | None = None,
    *,
    dof: int | None = None,
    joint_names: Sequence[str] | None = None,
) -> str | None:
    if hand_type is not None:
        ht = str(hand_type).strip().lower()
        if "wuji" in ht:
            return "wuji"
        if "sharpa" in ht:
            return "sharpa"
        if "inspire" in ht:
            return "inspire"
    if joint_names:
        joined = " ".join(str(n).lower() for n in joint_names)
        if "thumb_cmc_flex" in joined or "index_finger_mcp_flex" in joined:
            return "wuji"
        if "thumb_cmc_fe" in joined or "index_mcp_fe" in joined:
            return "sharpa"
        if "thumb_swing" in joined or "little_1_joint" in joined:
            return "inspire"
    if dof == 20:
        return "wuji"
    if dof == 22:
        return "sharpa"
    return None


def human_arm_limits(side: str = "left", *, profile: str | None = None) -> np.ndarray | None:
    """Return ``(7, 2)`` ``[lower, upper]`` human arm limits in rad, or ``None`` for ``hardware``."""
    prof = active_profile(profile)
    if prof == PROFILE_HARDWARE:
        return None
    s = infer_arm_side(side=side)
    if s not in ("left", "right"):
        raise ValueError(f"Expected side='left' or 'right', got {side!r}")
    if prof == PROFILE_COMFORT:
        return (ARM_LIMITS_LEFT_COMFORT if s == "left" else ARM_LIMITS_RIGHT_COMFORT).copy()
    return (ARM_LIMITS_LEFT_ANATOMICAL if s == "left" else ARM_LIMITS_RIGHT_ANATOMICAL).copy()


def human_hand_limits(
    hand_type: str = "wuji",
    side: str = "left",
    *,
    profile: str | None = None,
) -> np.ndarray | None:
    """Return ``(D, 2)`` ``[lower, upper]`` human hand limits in rad, or ``None`` if hardware/passthrough."""
    del side  # Wuji & Sharpa share identical joint sign conventions for left and right hands
    prof = active_profile(profile)
    if prof == PROFILE_HARDWARE:
        return None
    ht = _normalize_hand_type(hand_type)
    if ht == "wuji":
        return (WUJI_LIMITS_COMFORT if prof == PROFILE_COMFORT else WUJI_LIMITS_ANATOMICAL).copy()
    if ht == "sharpa":
        return (SHARPA_LIMITS_COMFORT if prof == PROFILE_COMFORT else SHARPA_LIMITS_ANATOMICAL).copy()
    return None


def _safe_intersect(base_lo: np.ndarray, base_hi: np.ndarray, hum_lo: np.ndarray, hum_hi: np.ndarray) -> np.ndarray:
    lo = np.maximum(base_lo, hum_lo)
    hi = np.minimum(base_hi, hum_hi)
    invalid = lo > hi
    if np.any(invalid):
        mid = 0.5 * (base_lo + base_hi)
        lo = np.where(invalid, mid, lo)
        hi = np.where(invalid, mid, hi)
    return np.column_stack([lo, hi]).astype(np.float64)


def _lookup_joint_human_bound(joint_name: str, prof: str) -> tuple[float, float] | None:
    """Match a single URDF joint name to its ``(lower, upper)`` human physiological bound."""
    if prof == PROFILE_HARDWARE:
        return None
    name = str(joint_name).strip()
    low = name.lower()

    # 1. G1-D arm joints (left_* / right_*)
    side = None
    if low.startswith("left_"):
        side = "left"
        body = low[5:]
    elif low.startswith("right_"):
        side = "right"
        body = low[6:]
    else:
        body = low

    if side is not None:
        arm_tbl = ARM_LIMITS_LEFT_COMFORT if prof == PROFILE_COMFORT else ARM_LIMITS_LEFT_ANATOMICAL
        if side == "right":
            arm_tbl = ARM_LIMITS_RIGHT_COMFORT if prof == PROFILE_COMFORT else ARM_LIMITS_RIGHT_ANATOMICAL
        for idx, suffix in enumerate(ARM_JOINT_SUFFIXES):
            if body == f"{suffix}_joint" or body == suffix:
                return float(arm_tbl[idx, 0]), float(arm_tbl[idx, 1])

    # 2. Wuji Hand 2.1/2.2 joints (l_* / r_* / unsided)
    wuji_body = low[2:] if low.startswith(("l_", "r_")) else low
    wuji_tbl = WUJI_LIMITS_COMFORT if prof == PROFILE_COMFORT else WUJI_LIMITS_ANATOMICAL
    for idx, suffix in enumerate(WUJI_JOINT_SUFFIXES):
        if wuji_body == suffix:
            return float(wuji_tbl[idx, 0]), float(wuji_tbl[idx, 1])

    # 3. Sharpa Wave joints (left_* / right_* / unsided)
    sharpa_body = name[5:] if low.startswith("left_") else (name[6:] if low.startswith("right_") else name)
    sharpa_tbl = SHARPA_LIMITS_COMFORT if prof == PROFILE_COMFORT else SHARPA_LIMITS_ANATOMICAL
    for idx, suffix in enumerate(SHARPA_JOINT_SUFFIXES):
        if sharpa_body == suffix or sharpa_body.lower() == suffix.lower():
            return float(sharpa_tbl[idx, 0]), float(sharpa_tbl[idx, 1])

    return None


def apply_human_limits_by_name(
    joint_names: Sequence[str],
    hw_limits: np.ndarray,
    *,
    margin: float = 0.0,
    profile: str | None = None,
) -> np.ndarray:
    """Intersect per-joint hardware limits (inset by ``margin``) with human physiological limits."""
    hw = np.asarray(hw_limits, dtype=np.float64).reshape(-1, 2)
    if len(joint_names) != hw.shape[0]:
        raise ValueError(f"joint_names length ({len(joint_names)}) != hw_limits rows ({hw.shape[0]})")
    m = float(margin)
    base_lo = hw[:, 0] + m
    base_hi = hw[:, 1] - m
    invalid_base = base_lo > base_hi
    if np.any(invalid_base):
        mid = 0.5 * (hw[:, 0] + hw[:, 1])
        base_lo = np.where(invalid_base, mid, base_lo)
        base_hi = np.where(invalid_base, mid, base_hi)

    prof = active_profile(profile)
    if prof == PROFILE_HARDWARE:
        return np.column_stack([base_lo, base_hi]).astype(np.float64)

    hum_lo = base_lo.copy()
    hum_hi = base_hi.copy()
    for i, jname in enumerate(joint_names):
        bound = _lookup_joint_human_bound(jname, prof)
        if bound is not None:
            hum_lo[i], hum_hi[i] = bound
    return _safe_intersect(base_lo, base_hi, hum_lo, hum_hi)


def intersect_arm_limits(
    hw_limits: np.ndarray,
    *,
    side: str | None = None,
    joint_names: Sequence[str] | None = None,
    arm_key: str | None = None,
    margin: float = 0.0,
    profile: str | None = None,
) -> np.ndarray:
    """Intersect 7-DoF arm hardware limits (inset by ``margin``) with human arm limits."""
    hw = np.asarray(hw_limits, dtype=np.float64).reshape(-1, 2)
    if joint_names is not None and len(joint_names) == hw.shape[0]:
        return apply_human_limits_by_name(joint_names, hw, margin=margin, profile=profile)

    m = float(margin)
    base_lo = hw[:, 0] + m
    base_hi = hw[:, 1] - m
    invalid_base = base_lo > base_hi
    if np.any(invalid_base):
        mid = 0.5 * (hw[:, 0] + hw[:, 1])
        base_lo = np.where(invalid_base, mid, base_lo)
        base_hi = np.where(invalid_base, mid, base_hi)

    s = infer_arm_side(side=side, joint_names=joint_names, arm_key=arm_key)
    hum = human_arm_limits(s, profile=profile) if s is not None else None
    if hum is None or hw.shape[0] != hum.shape[0]:
        return np.column_stack([base_lo, base_hi]).astype(np.float64)
    return _safe_intersect(base_lo, base_hi, hum[:, 0], hum[:, 1])


def intersect_hand_limits(
    hw_limits: np.ndarray,
    *,
    hand_type: str | None = None,
    joint_names: Sequence[str] | None = None,
    side: str = "left",
    margin: float = 0.0,
    profile: str | None = None,
) -> np.ndarray:
    """Intersect dexterous hand hardware limits with human anatomical hand limits."""
    hw = np.asarray(hw_limits, dtype=np.float64).reshape(-1, 2)
    if joint_names is not None and len(joint_names) == hw.shape[0]:
        return apply_human_limits_by_name(joint_names, hw, margin=margin, profile=profile)

    m = float(margin)
    base_lo = hw[:, 0] + m
    base_hi = hw[:, 1] - m
    invalid_base = base_lo > base_hi
    if np.any(invalid_base):
        mid = 0.5 * (hw[:, 0] + hw[:, 1])
        base_lo = np.where(invalid_base, mid, base_lo)
        base_hi = np.where(invalid_base, mid, base_hi)

    ht = _normalize_hand_type(hand_type, dof=hw.shape[0], joint_names=joint_names)
    hum = human_hand_limits(ht, side=side, profile=profile) if ht is not None else None
    if hum is None or hw.shape[0] != hum.shape[0]:
        return np.column_stack([base_lo, base_hi]).astype(np.float64)
    return _safe_intersect(base_lo, base_hi, hum[:, 0], hum[:, 1])


def clip_hand_human(
    pose: np.ndarray | Sequence[float],
    hw_limits: np.ndarray | None = None,
    *,
    hand_type: str | None = None,
    joint_names: Sequence[str] | None = None,
    side: str = "left",
    margin: float = 0.0,
    profile: str | None = None,
) -> np.ndarray:
    """Clip a dexterous hand joint vector to hardware ∩ human physiological limits."""
    arr = np.asarray(pose, dtype=np.float64).reshape(-1)
    if hw_limits is not None:
        lim = intersect_hand_limits(
            hw_limits,
            hand_type=hand_type,
            joint_names=joint_names,
            side=side,
            margin=margin,
            profile=profile,
        )
        return np.clip(arr, lim[:, 0], lim[:, 1])
    ht = _normalize_hand_type(hand_type, dof=arr.size, joint_names=joint_names)
    hum = human_hand_limits(ht, side=side, profile=profile) if ht is not None else None
    if hum is None or arr.size != hum.shape[0]:
        return arr.copy()
    return np.clip(arr, hum[:, 0], hum[:, 1])


def natural_arm_posture(side: str = "left") -> np.ndarray:
    """Return a human-like neutral resting 7-DoF arm posture for nullspace regularization."""
    s = infer_arm_side(side=side)
    if s == "right":
        return NATURAL_ARM_POSTURE_RIGHT.copy()
    return NATURAL_ARM_POSTURE_LEFT.copy()


def apply_dip_pip_coupling(
    q_hand: np.ndarray | Sequence[float],
    *,
    hand_type: str = "wuji",
    ratio: float = 0.68,
    tol: float = 0.25,
) -> np.ndarray:
    """Optionally enforce physiological DIP-PIP flexion coupling (``DIP <= ratio * PIP + tol``)."""
    q = np.asarray(q_hand, dtype=np.float64).copy()
    ht = _normalize_hand_type(hand_type, dof=q.size)
    if ht == "wuji" and q.size == 20:
        pairs = ((6, 7), (10, 11), (14, 15), (18, 19))
    elif ht == "sharpa" and q.size == 22:
        pairs = ((7, 8), (11, 12), (15, 16), (20, 21))
    else:
        return q
    for pip_idx, dip_idx in pairs:
        pip = max(0.0, float(q[pip_idx]))
        q[dip_idx] = float(np.clip(q[dip_idx], 0.0, ratio * pip + tol))
    return q


def arm_joint_names_from_arm(arm) -> list[str] | None:
    """Extract ordered joint names for a ``scripted_demo.Arm`` (or compatible mock), if available."""
    key = getattr(arm, "key", None)
    cols = getattr(arm, "cols", None)
    jnames = getattr(key, "joint_names", None)
    if jnames is None or cols is None:
        return None
    try:
        return [str(jnames[int(c)]) for c in cols]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Fast Analytical Arm + Gloved-Hand to Torso / Head / Column Clearance Guard
#   Exact G1-D 7-DoF FK in `torso_link` frame (from released URDF) + signed
#   surface-to-surface clearance against torso, head, and waist/column boxes.
# ---------------------------------------------------------------------------


def _euler_xyz_mat(rpy: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = rpy
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _make_tf(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = _euler_xyz_mat(rpy)
    t[:3, 3] = xyz
    return t


# Exact G1-D URDF transforms (torso_link -> {side}_wrist_yaw_link) and rotation axis indices (0=X, 1=Y, 2=Z)
_G1D_ARM_CHAIN_SPEC: dict[str, tuple[tuple[np.ndarray, int], ...]] = {
    "left": (
        (_make_tf((0.006803, 0.100550, 0.248371), (0.264729, -0.022570, -0.019479)), 1),
        (_make_tf((-0.000369, 0.038500, -0.015838), (-0.275174, 0.0, -0.000338)), 0),
        (_make_tf((0.000349, 0.008233, -0.105071), (0.0, 0.000036, 0.003108)), 2),
        (_make_tf((0.016050, 0.000115, -0.079976), (0.002127, -0.004532, -0.000010)), 1),
        (_make_tf((0.097453, 0.001854, -0.012273), (-0.004943, 0.0, 0.001559)), 0),
        (_make_tf((0.037332, -0.003955, 0.001498), (0.0, 0.010079, 0.000531)), 1),
        (_make_tf((0.047976, -0.002396, -0.001707), (-0.000118, 0.0, 0.0)), 2),
    ),
    "right": (
        (_make_tf((0.004299, -0.101317, 0.249423), (-0.289446, -0.033299, -0.017948)), 1),
        (_make_tf((-0.000060, -0.038979, -0.015640), (0.283444, 0.0, -0.000005)), 0),
        (_make_tf((0.000337, -0.004562, -0.101513), (-0.000015, 0.004553, -0.003275)), 2),
        (_make_tf((0.011151, -0.000479, -0.081230), (-0.000468, -0.001087, 0.000001)), 1),
        (_make_tf((0.098978, -0.001747, -0.009974), (-0.009613, 0.0, -0.003110)), 0),
        (_make_tf((0.036487, 0.000444, 0.000573), (0.0, -0.000890, -0.001756)), 1),
        (_make_tf((0.050973, -0.000249, 0.007238), (0.002104, 0.0, 0.0)), 2),
    ),
}

# G1-D torso, head, and waist/column AABBs in `torso_link` frame (measured directly from STL meshes)
_BODY_KEEP_OUT_BOXES: tuple[tuple[str, np.ndarray, np.ndarray], ...] = (
    ("torso", np.array([-0.070, -0.110, -0.015], dtype=np.float64), np.array([0.086, 0.110, 0.302], dtype=np.float64)),
    ("head", np.array([-0.068, -0.080, 0.270], dtype=np.float64), np.array([0.076, 0.080, 0.482], dtype=np.float64)),
    (
        "waist_column",
        np.array([-0.108, -0.058, -0.450], dtype=np.float64),
        np.array([0.058, 0.058, -0.015], dtype=np.float64),
    ),
)

# Hand probe spheres in `{side}_wrist_yaw_link` frame (covers mount, gloved palm, fingertips, thumb)
_HAND_PROBES_BY_SIDE: dict[str, tuple[tuple[str, np.ndarray, float], ...]] = {
    "left": (
        ("wrist", np.array([0.058, 0.003, 0.000], dtype=np.float64), 0.036),
        ("palm", np.array([0.160, 0.011, 0.006], dtype=np.float64), 0.046),
        ("fingertips", np.array([0.255, 0.015, 0.008], dtype=np.float64), 0.034),
        ("thumb_tip", np.array([0.158, -0.017, 0.100], dtype=np.float64), 0.028),
    ),
    "right": (
        ("wrist", np.array([0.058, -0.003, 0.000], dtype=np.float64), 0.036),
        ("palm", np.array([0.160, -0.011, 0.006], dtype=np.float64), 0.046),
        ("fingertips", np.array([0.255, -0.015, 0.008], dtype=np.float64), 0.034),
        ("thumb_tip", np.array([0.158, 0.017, 0.100], dtype=np.float64), 0.028),
    ),
}


def torso_clearance_enabled(profile: str | None = None) -> bool:
    """Return True when arm/hand-to-torso anti-rubbing clearance guard is active."""
    if active_profile(profile) == PROFILE_HARDWARE:
        return False
    raw = os.environ.get(TORSO_CLEARANCE_ENV_VAR, "1").strip().lower()
    return raw not in ("0", "off", "false", "no", "none")


def _signed_dist_point_to_box(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Exact signed Euclidean distance from point ``p`` to AABB ``[lo, hi]`` (negative inside)."""
    clamped = np.clip(p, lo, hi)
    diff = p - clamped
    d_out = float(math.sqrt(float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])))
    if d_out > 0.0:
        return d_out
    # Inside box: negative distance to nearest face
    d_in = float(min(p[0] - lo[0], hi[0] - p[0], p[1] - lo[1], hi[1] - p[1], p[2] - lo[2], hi[2] - p[2]))
    return -d_in


def _g1d_arm_probe_spheres(q7: np.ndarray, side: str) -> tuple[tuple[str, np.ndarray, float], ...]:
    """Compute ``(name, pos_in_torso, radius_m)`` for elbow, forearm, wrist, palm, fingertips, thumb."""
    chain = _G1D_ARM_CHAIN_SPEC[side]
    t = np.eye(4, dtype=np.float64)
    p_elbow = np.zeros(3, dtype=np.float64)
    for idx, (orig, axis_i) in enumerate(chain):
        t = t @ orig
        ang = float(q7[idx])
        c, s = math.cos(ang), math.sin(ang)
        if axis_i == 0:
            rm = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
        elif axis_i == 1:
            rm = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        else:
            rm = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        t[:3, :3] = t[:3, :3] @ rm
        if idx == 3:
            p_elbow = t[:3, 3].copy()
    p_wy = t[:3, 3]
    r_wy = t[:3, :3]
    p_forearm = 0.5 * (p_elbow + p_wy)
    probes: list[tuple[str, np.ndarray, float]] = [
        ("elbow", p_elbow, 0.042),
        ("forearm_mid", p_forearm, 0.038),
    ]
    for pname, loc, rad in _HAND_PROBES_BY_SIDE[side]:
        probes.append((pname, p_wy + r_wy @ loc, rad))
    return tuple(probes)


def arm_torso_clearance(
    q7: np.ndarray | Sequence[float],
    side: str = "left",
    *,
    return_details: bool = False,
) -> float | tuple[float, dict[str, float]]:
    """Minimum surface-to-surface clearance (meters) from G1-D arm + gloved hand to torso/head/column."""
    s = infer_arm_side(side=side)
    if s not in ("left", "right"):
        raise ValueError(f"Expected side='left' or 'right', got {side!r}")
    q = np.asarray(q7, dtype=np.float64).reshape(7)
    probes = _g1d_arm_probe_spheres(q, s)
    min_clr = float("inf")
    details: dict[str, float] = {}
    for pname, pos, rad in probes:
        d_probe = float("inf")
        for _, blo, bhi in _BODY_KEEP_OUT_BOXES:
            d_box = _signed_dist_point_to_box(pos, blo, bhi) - rad
            if d_box < d_probe:
                d_probe = d_box
        details[pname] = d_probe
        if d_probe < min_clr:
            min_clr = d_probe
    if return_details:
        return min_clr, details
    return min_clr


def torso_repulsion_dq(
    q7: np.ndarray | Sequence[float],
    side: str = "left",
    *,
    margin_m: float = 0.032,
    gain: float = 0.25,
    max_step: float = 0.06,
    profile: str | None = None,
) -> np.ndarray:
    """Smooth repulsive joint-space step pushing arm + gloved hand away from torso when within ``margin_m``."""
    q = np.asarray(q7, dtype=np.float64).reshape(-1)
    if q.size != 7 or not torso_clearance_enabled(profile):
        return np.zeros_like(q)
    s = infer_arm_side(side=side)
    if s not in ("left", "right"):
        return np.zeros_like(q)
    clr = float(arm_torso_clearance(q, s))
    if clr >= float(margin_m):
        return np.zeros_like(q)

    eps = 1e-3
    grad = np.zeros(7, dtype=np.float64)
    for i in range(7):
        qp = q.copy()
        qp[i] += eps
        grad[i] = (float(arm_torso_clearance(qp, s)) - clr) / eps
    gn = float(np.linalg.norm(grad))
    if gn < 1e-6:
        # Saddle fallback: abduct shoulder_roll and rotate shoulder_yaw outward away from torso
        out_sgn = 1.0 if s == "left" else -1.0
        grad = np.array([0.0, out_sgn, 0.5 * out_sgn, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        gn = float(np.linalg.norm(grad))
    pen = float(margin_m) - clr
    mag = min(float(max_step), float(gain) * (pen / max(float(margin_m), 1e-4)))
    return (grad / gn) * mag


def _torso_violation_score(q: np.ndarray, side: str, target_clr: float) -> tuple[float, float]:
    """Return ``(min_clearance_m, negative_sum_of_violations)`` for smooth multi-probe escape."""
    min_clr, details = arm_torso_clearance(q, side, return_details=True)
    # Sum of clearances below target_clr (<= 0; 0 iff all probes >= target_clr) prevents probe chattering.
    score = 0.0
    for d in details.values():
        if d < target_clr:
            score += d - target_clr
    return float(min_clr), float(score)


def project_arm_clear_of_torso(
    q7: np.ndarray | Sequence[float],
    side: str | None = None,
    lim: np.ndarray | None = None,
    *,
    arm_key: str | None = None,
    joint_names: Sequence[str] | None = None,
    min_clearance_m: float = DEFAULT_TORSO_CLEARANCE_M,
    max_iters: int = 32,
    profile: str | None = None,
) -> np.ndarray:
    """Project a 7-DoF arm configuration clear of torso/head/column (``>= min_clearance_m``) within ``lim``."""
    q = np.asarray(q7, dtype=np.float64).copy()
    if q.size != 7 or not torso_clearance_enabled(profile):
        return q
    s = infer_arm_side(side=side, joint_names=joint_names, arm_key=arm_key)
    if s not in ("left", "right"):
        return q

    lo = None
    hi = None
    if lim is not None:
        arr_lim = np.asarray(lim, dtype=np.float64).reshape(-1, 2)
        if arr_lim.shape[0] == 7:
            lo, hi = arr_lim[:, 0], arr_lim[:, 1]
            q = np.clip(q, lo, hi)

    target_clr = float(min_clearance_m)
    clr, score = _torso_violation_score(q, s, target_clr)
    if clr >= target_clr:
        return q

    out_sgn = 1.0 if s == "left" else -1.0
    eps = 1e-3
    for _ in range(int(max_iters)):
        if clr >= target_clr:
            break
        grad = np.zeros(7, dtype=np.float64)
        for i in range(7):
            qp = q.copy()
            qp[i] += eps
            _, sc_p = _torso_violation_score(qp, s, target_clr)
            grad[i] = (sc_p - score) / eps
        if lo is not None and hi is not None:
            grad = np.where(((q <= lo + 1e-6) & (grad < 0.0)) | ((q >= hi - 1e-6) & (grad > 0.0)), 0.0, grad)
        gn = float(np.linalg.norm(grad))
        if gn < 1e-5:
            step = np.array([0.0, 0.10 * out_sgn, 0.12 * out_sgn, 0.08, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            need = max(target_clr - clr + 0.003, -0.5 * score)
            step_len = min(0.22, max(0.02, need / max(gn, 0.06)))
            step = (grad / gn) * step_len
        q_next = q + step
        if lo is not None and hi is not None:
            q_next = np.clip(q_next, lo, hi)
        clr_next, score_next = _torso_violation_score(q_next, s, target_clr)
        if score_next <= score + 1e-6 and clr_next <= clr + 1e-5:
            # Backtracking line search + outward shoulder_roll/yaw escape fallback
            improved = False
            for scale in (0.5, 0.25):
                q_try = q + step * scale
                if lo is not None and hi is not None:
                    q_try = np.clip(q_try, lo, hi)
                c_try, s_try = _torso_violation_score(q_try, s, target_clr)
                if s_try > score + 1e-6 or c_try > clr + 1e-5:
                    q, clr, score = q_try, c_try, s_try
                    improved = True
                    break
            if not improved:
                q_fb = q + np.array([0.0, 0.08 * out_sgn, 0.10 * out_sgn, 0.06, 0.0, 0.0, 0.0], dtype=np.float64)
                if lo is not None and hi is not None:
                    q_fb = np.clip(q_fb, lo, hi)
                c_fb, s_fb = _torso_violation_score(q_fb, s, target_clr)
                if s_fb > score + 1e-6 or c_fb > clr + 1e-5:
                    q, clr, score = q_fb, c_fb, s_fb
                    continue
                break
        else:
            q, clr, score = q_next, clr_next, score_next
    return q


__all__ = [
    "ARM_JOINT_SUFFIXES",
    "ARM_LIMITS_LEFT_ANATOMICAL",
    "ARM_LIMITS_LEFT_COMFORT",
    "ARM_LIMITS_RIGHT_ANATOMICAL",
    "ARM_LIMITS_RIGHT_COMFORT",
    "DEFAULT_PROFILE",
    "DEFAULT_TORSO_CLEARANCE_M",
    "ENV_VAR",
    "NATURAL_ARM_POSTURE_LEFT",
    "NATURAL_ARM_POSTURE_RIGHT",
    "NATURAL_ARM_POSTURE_WEIGHTS",
    "PROFILE_ANATOMICAL",
    "PROFILE_COMFORT",
    "PROFILE_HARDWARE",
    "SHARPA_JOINT_SUFFIXES",
    "SHARPA_LIMITS_ANATOMICAL",
    "SHARPA_LIMITS_COMFORT",
    "TORSO_CLEARANCE_ENV_VAR",
    "WUJI_JOINT_SUFFIXES",
    "WUJI_LIMITS_ANATOMICAL",
    "WUJI_LIMITS_COMFORT",
    "active_profile",
    "apply_dip_pip_coupling",
    "apply_human_limits_by_name",
    "arm_joint_names_from_arm",
    "arm_torso_clearance",
    "clip_hand_human",
    "human_arm_limits",
    "human_hand_limits",
    "infer_arm_side",
    "intersect_arm_limits",
    "intersect_hand_limits",
    "natural_arm_posture",
    "project_arm_clear_of_torso",
    "torso_clearance_enabled",
    "torso_repulsion_dq",
]
