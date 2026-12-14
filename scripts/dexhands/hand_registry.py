"""Canonical extensible registry for dexterous hand specifications (`DexHandSpec`).

Single source of truth shared by `scripts/dexhands/` (runtime validators, FK,
tactile bridge, closed-loop primitives) and `scripts/objects/` (Stage 1/2
affordance generation & verification via `scripts/objects/dexhand_spec.py`).

Supports `sharpa_wave` (22 DoF, IdealPD), `wuji_hand2_2` (20 DoF, Implicit),
`wuji_hand2_1` (20 DoF, Implicit), `inspire_rh56dftp` (6 active + 6 mimic,
Implicit), and declarative config-driven registration via `register_dexhand_spec`.
"""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DEXHAND_GRASP_TYPES = frozenset({"power_cylindrical", "power_spherical", "tripod_pinch", "handle_hook"})
DEXHAND_HAND_SIDES = frozenset({"left", "right"})
DEXHAND_FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")


def resolve_robot_dir(
    robot_model: str,
    *,
    require_meshes: bool = False,
    override: Path | None = None,
) -> Path:
    """Resolve robot asset directory with `Assets/Robots/` -> `real2sim/robot/` fallback.

    Search precedence:
      1. ``override`` (if supplied and exists)
      2. ``ROOT / "Assets" / "Robots" / robot_model``
      3. ``Path("/data/robodojo-assets/Assets/Robots") / robot_model``
      4. ``ROOT / "real2sim" / "robot" / robot_model``

    When ``require_meshes=True``, candidates must contain at least one non-pointer
    ``.stl``/``.STL`` file (> 256 bytes) under ``meshes/``.
    """
    if override is not None:
        ov = Path(override)
        if ov.is_dir():
            return ov

    candidates = (
        ROOT / "Assets" / "Robots" / robot_model,
        Path("/data/robodojo-assets/Assets/Robots") / robot_model,
        ROOT / "real2sim" / "robot" / robot_model,
    )
    for cand in candidates:
        if not ((cand / "model_contract.json").is_file() and (cand / "robot.urdf").is_file()):
            continue
        if not require_meshes:
            return cand
        meshes = cand / "meshes"
        if meshes.is_dir():
            stls = list(meshes.rglob("*.STL")) + list(meshes.rglob("*.stl"))
            if any(p.stat().st_size > 256 for p in stls):
                return cand
    return ROOT / "real2sim" / "robot" / robot_model


@dataclass(frozen=True)
class CapsuleSpec:
    """Link-local collision capsule `(p0, p1, radius)` for fast CPU FK filtering."""

    link_suffix: str
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    radius: float
    is_palm_or_wrist: bool


@dataclass(frozen=True)
class SynergyPoseTemplate:
    """Linearly interpolated (preshape, target_t0..target_t1) synergy template.

    ``t = 0`` corresponds to the largest object span in the primitive's range;
    ``t = 1`` corresponds to the smallest/tightest span.
    """

    preshape_q: tuple[float, ...]
    target_t0_q: tuple[float, ...]
    target_t1_q: tuple[float, ...]
    thumb_first_joints: int
    thumb_lead_ratio: float


@dataclass(frozen=True)
class DexHandSpec:
    """Complete declarative specification of a dexterous hand."""

    name: str
    robot_model: str
    id_prefix: str
    dof: int
    ee_frames: dict[str, str]
    side_prefixes: dict[str, str]
    grasp_types: frozenset[str]
    fingers: tuple[str, ...]
    mcp_aa_indices: tuple[int, ...]
    mcp_aa_safe_limit: float
    right_joint_signs: tuple[float, ...]
    hand_mirror_diag: tuple[float, float, float]
    thumb_joint_count: int
    pinch_active_joints: int
    # Canonical left-hand frame geometry (in left ee_frame)
    palm_fingers_axis: tuple[float, float, float]
    palm_normal_axis: tuple[float, float, float]
    palm_thumb_axis: tuple[float, float, float]
    palm_surface_point: tuple[float, float, float]
    dome_anchor_base: tuple[float, float, float]
    pinch_approach_origin: tuple[float, float, float]
    # Contact / fingertip pad links
    contact_link_suffixes: dict[str, str]
    mp_corridor_link_suffixes: tuple[str, str]
    thumb_pad_local: tuple[float, float, float]
    finger_pad_local: tuple[float, float, float]
    pad_normal_local: tuple[float, float, float]
    # Collision proxy capsules
    capsules: tuple[CapsuleSpec, ...]
    # Synergy templates
    tripod_pinch_closed_q: tuple[float, ...]
    tripod_pinch_open_q: tuple[float, ...]
    tuck_ring_pinky_q: tuple[float, ...]
    power_cylindrical: SynergyPoseTemplate
    power_spherical: SynergyPoseTemplate
    handle_hook: SynergyPoseTemplate
    # Stage 2 physics actuator mode ("ideal_pd" for Sharpa, "implicit" for Wuji/Inspire)
    actuator_type: str = "ideal_pd"
    # Optional custom robot dir override (defaults to Assets/Robots -> real2sim/robot fallback)
    robot_dir_override: Path | None = None
    # Registry & hardware metadata extensions (R1, R4)
    aliases: tuple[str, ...] = ()
    mimic_source_priority: bool = True
    contact_links_override: dict[str, tuple[str, ...]] | None = None
    tactile_mode: str = "physx_only"
    default_lag_threshold_rad: float = 0.04
    palm_link_suffix: str = "hand_C_MC"

    def resolved_robot_dir(self, *, require_meshes: bool = False) -> Path:
        """Resolve asset directory checking `Assets/Robots/<model>` -> `real2sim/robot/<model>`."""
        return resolve_robot_dir(self.robot_model, require_meshes=require_meshes, override=self.robot_dir_override)

    @property
    def robot_dir(self) -> Path:
        return self.resolved_robot_dir(require_meshes=False)

    @property
    def urdf_path(self) -> Path:
        return self.robot_dir / "robot.urdf"

    @property
    def contract_path(self) -> Path:
        return self.robot_dir / "model_contract.json"

    @property
    def vendor_dynamics_path(self) -> Path:
        return self.robot_dir / "vendor_dynamics.json"

    @property
    def palm_capsule_count(self) -> int:
        return sum(1 for c in self.capsules if c.is_palm_or_wrist)

    def ee_frame(self, side: str = "left") -> str:
        if side not in self.ee_frames:
            raise ValueError(f"Unknown hand side={side!r} for {self.name!r}; expected {sorted(self.ee_frames)}")
        return self.ee_frames[side]

    def link_name(self, side: str, suffix: str) -> str:
        if side not in self.side_prefixes:
            raise ValueError(f"Unknown hand side={side!r} for {self.name!r}; expected {sorted(self.side_prefixes)}")
        return f"{self.side_prefixes[side]}{suffix}"

    def contact_links(self, side: str = "left") -> tuple[str, ...]:
        if side not in self.ee_frames:
            raise ValueError(f"Unknown hand side={side!r} for {self.name!r}; expected {sorted(self.ee_frames)}")
        if self.contact_links_override and side in self.contact_links_override:
            return tuple(self.contact_links_override[side])
        return tuple(self.link_name(side, self.contact_link_suffixes[f]) for f in self.fingers)

    def contact_link_map(self, side: str = "left") -> dict[str, str]:
        """Return `{finger: contact_link_name}` for `side` (supporting asymmetric overrides)."""
        links = self.contact_links(side)
        if len(links) >= len(self.fingers):
            return {f: links[i] for i, f in enumerate(self.fingers)}
        return {f: self.link_name(side, self.contact_link_suffixes[f]) for f in self.fingers}

    def finger_for_link(self, link_name: str, side: str | None = None) -> str | None:
        """Map a link/sensor name to canonical finger (`thumb..pinky` or `palm`)."""
        sides = (side,) if side is not None else ("left", "right")
        for s in sides:
            lmap = self.contact_link_map(s)
            for finger, lname in lmap.items():
                if link_name == lname:
                    return finger
            if link_name == self.link_name(s, self.palm_link_suffix) or link_name == self.ee_frame(s):
                return "palm"
        low = link_name.lower()
        for finger in self.fingers:
            if finger in low:
                return finger
        if "little" in low:
            return "pinky"
        if "palm" in low or "base_link" in low or "hand_c_mc" in low or "mount" in low:
            return "palm"
        return None

    def hand_mirror_matrix(self) -> np.ndarray:
        return np.diag(np.asarray(self.hand_mirror_diag, dtype=np.float64))

    def right_joint_signs_array(self) -> np.ndarray:
        return np.asarray(self.right_joint_signs, dtype=np.float64)

    def load_joint_limits(
        self,
        side: str = "left",
        contract_path: Path | None = None,
    ) -> tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]:
        """Return ``(joint_names, lower_limits, upper_limits)`` from ``model_contract.json``."""
        return _load_joint_limits_for_spec(self, side=side, contract_path=contract_path)


_LIMITS_CACHE: dict[str, tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]] = {}


def _load_joint_limits_for_spec(
    spec: DexHandSpec,
    side: str = "left",
    contract_path: Path | None = None,
) -> tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]:
    if side not in DEXHAND_HAND_SIDES:
        raise ValueError(f"Unknown hand side={side!r}; expected one of {sorted(DEXHAND_HAND_SIDES)}")
    path = Path(contract_path) if contract_path is not None else spec.contract_path
    cache_key = f"{path.resolve()}::{side}::{int(spec.mimic_source_priority)}"
    if cache_key in _LIMITS_CACHE:
        return _LIMITS_CACHE[cache_key]
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    hand = raw["hands"][side]
    joints = tuple(str(j) for j in hand["joints"])
    limits = hand["limits"]
    eff_limits = hand.get("effective_active_limits") if spec.mimic_source_priority else None
    lowers = tuple(float((eff_limits[j] if eff_limits and j in eff_limits else limits[j])["lower"]) for j in joints)
    uppers = tuple(float((eff_limits[j] if eff_limits and j in eff_limits else limits[j])["upper"]) for j in joints)
    result = (joints, lowers, uppers)
    _LIMITS_CACHE[cache_key] = result
    return result


def load_dexhand_joint_limits(
    hand_name: str,
    side: str = "left",
    contract_path: Path | None = None,
) -> tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]:
    """Return ``(joint_names, lower_limits, upper_limits)`` for a registered dexterous hand."""
    if side not in DEXHAND_HAND_SIDES:
        raise ValueError(f"Unknown hand side={side!r}; expected one of {sorted(DEXHAND_HAND_SIDES)}")
    spec = get_dexhand_spec(hand_name)
    return _load_joint_limits_for_spec(spec, side=side, contract_path=contract_path)


# ---------------------------------------------------------------------------
# Built-in Hand Specifications
# ---------------------------------------------------------------------------

_SHARPA_TUCK_RING = (1.35, 0.0, 1.50, 1.15)
_SHARPA_TUCK_PINKY = (0.0, 1.35, 0.0, 1.50, 1.15)

SHARPA_WAVE_SPEC = DexHandSpec(
    name="sharpa_wave",
    robot_model="g1d_sharpa_wave",
    id_prefix="sw",
    dof=22,
    ee_frames={"left": "left_hand_flange", "right": "right_hand_flange"},
    side_prefixes={"left": "left_", "right": "right_"},
    grasp_types=DEXHAND_GRASP_TYPES,
    fingers=DEXHAND_FINGERS,
    mcp_aa_indices=(6, 10, 14, 19),
    mcp_aa_safe_limit=0.04,
    right_joint_signs=(1.0,) * 22,
    hand_mirror_diag=(1.0, -1.0, 1.0),
    thumb_joint_count=5,
    pinch_active_joints=13,
    palm_fingers_axis=(0.0, 0.0, 1.0),
    palm_normal_axis=(1.0, 0.0, 0.0),
    palm_thumb_axis=(0.0, -1.0, 0.0),
    palm_surface_point=(0.025, 0.0, 0.130),
    dome_anchor_base=(0.025, 0.0, 0.105),
    pinch_approach_origin=(0.02, -0.02, 0.08),
    contact_link_suffixes={
        "thumb": "thumb_elastomer",
        "index": "index_elastomer",
        "middle": "middle_elastomer",
        "ring": "ring_elastomer",
        "pinky": "pinky_elastomer",
    },
    mp_corridor_link_suffixes=("index_MP", "middle_MP"),
    thumb_pad_local=(0.0, -0.0210, -0.0078),
    finger_pad_local=(0.0, -0.0172, -0.0069),
    pad_normal_local=(0.0, 0.0, -1.0),
    capsules=(
        CapsuleSpec("hand_wrist", (0.0, 0.0, 0.004), (0.0, 0.0, 0.028), 0.019, True),
        CapsuleSpec("hand_C_MC", (0.0, -0.020, 0.020), (0.0, -0.020, 0.072), 0.021, True),
        CapsuleSpec("hand_C_MC", (0.0, 0.020, 0.020), (0.0, 0.020, 0.072), 0.021, True),
        CapsuleSpec("thumb_MC", (0.012, -0.008, -0.008), (0.062, -0.010, -0.010), 0.013, False),
        CapsuleSpec("thumb_PP", (0.012, 0.0, 0.0), (0.042, 0.0, 0.0), 0.010, False),
        CapsuleSpec("thumb_DP", (0.005, -0.002, 0.0), (0.028, -0.002, 0.0), 0.009, False),
        CapsuleSpec("index_PP", (0.012, 0.0, 0.0), (0.050, 0.0, 0.0), 0.0095, False),
        CapsuleSpec("index_MP", (0.004, 0.0, 0.0), (0.033, 0.0, 0.0), 0.0085, False),
        CapsuleSpec("index_DP", (0.004, -0.001, 0.0), (0.025, -0.001, 0.0), 0.0075, False),
        CapsuleSpec("middle_PP", (0.012, 0.0, 0.0), (0.050, 0.0, 0.0), 0.0095, False),
        CapsuleSpec("middle_MP", (0.004, 0.0, 0.0), (0.033, 0.0, 0.0), 0.0085, False),
        CapsuleSpec("middle_DP", (0.004, -0.001, 0.0), (0.025, -0.001, 0.0), 0.0075, False),
        CapsuleSpec("ring_PP", (0.012, 0.0, 0.0), (0.050, 0.0, 0.0), 0.0095, False),
        CapsuleSpec("ring_MP", (0.004, 0.0, 0.0), (0.033, 0.0, 0.0), 0.0085, False),
        CapsuleSpec("ring_DP", (0.004, -0.001, 0.0), (0.025, -0.001, 0.0), 0.0075, False),
        CapsuleSpec("pinky_PP", (0.012, 0.0, 0.0), (0.050, 0.0, 0.0), 0.0095, False),
        CapsuleSpec("pinky_MP", (0.004, 0.0, 0.0), (0.033, 0.0, 0.0), 0.0085, False),
        CapsuleSpec("pinky_DP", (0.004, -0.001, 0.0), (0.025, -0.001, 0.0), 0.0075, False),
    ),
    tripod_pinch_closed_q=(
        1.9199,
        0.166,
        -0.5236,
        0.337,
        0.05,
        1.321,
        0.003,
        0.14,
        0.10,
        1.350,
        0.003,
        0.14,
        0.10,
        *_SHARPA_TUCK_RING,
        *_SHARPA_TUCK_PINKY,
    ),
    tripod_pinch_open_q=(
        1.365,
        -0.123,
        -0.5236,
        -0.349,
        0.851,
        0.751,
        0.040,
        0.0,
        0.0,
        0.807,
        0.040,
        0.0,
        0.0,
        *_SHARPA_TUCK_RING,
        *_SHARPA_TUCK_PINKY,
    ),
    tuck_ring_pinky_q=(*_SHARPA_TUCK_RING, *_SHARPA_TUCK_PINKY),
    # Tuned origin/main (04efb415) power_cylindrical synergy
    power_cylindrical=SynergyPoseTemplate(
        preshape_q=(
            0.0,
            -0.34,
            1.35,
            -0.30,
            1.65,
            0.0,
            0.0,
            0.25,
            0.18,
            0.0,
            0.0,
            0.25,
            0.18,
            0.0,
            0.0,
            0.25,
            0.18,
            0.0,
            0.0,
            0.0,
            0.25,
            0.18,
        ),
        target_t0_q=(
            0.72,
            -0.32,
            1.12,
            -0.26,
            1.42,
            0.62,
            0.0,
            0.78,
            0.52,
            0.62,
            0.0,
            0.78,
            0.52,
            0.62,
            0.0,
            0.78,
            0.52,
            0.0,
            0.62,
            0.0,
            0.78,
            0.52,
        ),
        target_t1_q=(
            1.06,
            -0.18,
            0.84,
            -0.12,
            1.04,
            0.96,
            0.0,
            1.20,
            0.88,
            0.96,
            0.0,
            1.20,
            0.88,
            0.96,
            0.0,
            1.20,
            0.88,
            0.0,
            0.96,
            0.0,
            1.20,
            0.88,
        ),
        thumb_first_joints=5,
        thumb_lead_ratio=0.35,
    ),
    power_spherical=SynergyPoseTemplate(
        preshape_q=(
            0.25,
            -0.28,
            0.35,
            -0.20,
            0.40,
            0.15,
            -0.03,
            0.22,
            0.15,
            0.15,
            -0.01,
            0.22,
            0.15,
            0.15,
            0.01,
            0.22,
            0.15,
            0.05,
            0.15,
            0.03,
            0.22,
            0.15,
        ),
        target_t0_q=(
            0.95,
            -0.20,
            0.65,
            -0.15,
            0.85,
            0.78,
            -0.03,
            0.90,
            0.65,
            0.78,
            -0.01,
            0.90,
            0.65,
            0.78,
            0.01,
            0.90,
            0.65,
            0.08,
            0.78,
            0.03,
            0.90,
            0.65,
        ),
        target_t1_q=(
            1.35,
            -0.20,
            1.00,
            -0.15,
            1.25,
            1.30,
            -0.03,
            1.45,
            1.10,
            1.30,
            -0.01,
            1.45,
            1.10,
            1.30,
            0.01,
            1.45,
            1.10,
            0.08,
            1.30,
            0.03,
            1.45,
            1.10,
        ),
        thumb_first_joints=5,
        thumb_lead_ratio=0.30,
    ),
    # Tuned origin/main (04efb415) handle_hook synergy
    handle_hook=SynergyPoseTemplate(
        preshape_q=(
            0.10,
            -0.30,
            0.90,
            -0.25,
            1.10,
            0.10,
            0.0,
            0.25,
            0.15,
            0.10,
            0.0,
            0.25,
            0.15,
            0.10,
            0.0,
            0.25,
            0.15,
            0.0,
            1.10,
            0.0,
            1.35,
            0.95,
        ),
        target_t0_q=(
            1.05,
            -0.22,
            0.80,
            -0.16,
            1.00,
            0.90,
            0.0,
            1.15,
            0.85,
            0.90,
            0.0,
            1.15,
            0.85,
            0.90,
            0.0,
            1.15,
            0.85,
            0.0,
            1.25,
            0.0,
            1.45,
            1.05,
        ),
        target_t1_q=(
            1.40,
            -0.12,
            0.55,
            -0.08,
            0.70,
            1.22,
            0.0,
            1.50,
            1.15,
            1.22,
            0.0,
            1.50,
            1.15,
            1.22,
            0.0,
            1.50,
            1.15,
            0.0,
            1.25,
            0.0,
            1.45,
            1.05,
        ),
        thumb_first_joints=0,
        thumb_lead_ratio=0.0,
    ),
    actuator_type="ideal_pd",
    aliases=("g1d_sharpa_wave", "g1d_sharpa_wave_w01_se"),
    tactile_mode="tacmap_and_physx",
    default_lag_threshold_rad=0.045,
    palm_link_suffix="hand_C_MC",
)


# Wuji Hand 2.2 (20-DoF/hand, root `l_mount` / `r_mount`):
_WUJI_TUCK_RING = (1.30, 0.0, 1.60, 1.20)
_WUJI_TUCK_PINKY = (1.30, 0.0, 1.60, 1.20)

WUJI_HAND2_2_SPEC = DexHandSpec(
    name="wuji_hand2_2",
    robot_model="g1d_wuji_hand2_2",
    id_prefix="wj",
    dof=20,
    ee_frames={"left": "l_mount", "right": "r_mount"},
    side_prefixes={"left": "l_", "right": "r_"},
    grasp_types=DEXHAND_GRASP_TYPES,
    fingers=DEXHAND_FINGERS,
    mcp_aa_indices=(5, 9, 13, 17),
    mcp_aa_safe_limit=0.15,
    right_joint_signs=(1.0,) * 20,
    hand_mirror_diag=(1.0, -1.0, 1.0),
    thumb_joint_count=4,
    pinch_active_joints=12,
    palm_fingers_axis=(0.0, 0.0, -1.0),
    palm_normal_axis=(0.0, -1.0, 0.0),
    palm_thumb_axis=(1.0, 0.0, 0.0),
    palm_surface_point=(0.0, -0.015, -0.105),
    dome_anchor_base=(0.0, -0.015, -0.085),
    pinch_approach_origin=(0.0278, -0.02, -0.05),
    contact_link_suffixes={
        "thumb": "thumb_tip_sensor_frame",
        "index": "index_finger_tip_sensor_frame",
        "middle": "middle_finger_tip_sensor_frame",
        "ring": "ring_finger_tip_sensor_frame",
        "pinky": "pinky_tip_sensor_frame",
    },
    mp_corridor_link_suffixes=("index_finger_middle", "middle_finger_middle"),
    thumb_pad_local=(0.0, -0.0110, -0.0180),
    finger_pad_local=(0.0, -0.0090, -0.0160),
    pad_normal_local=(0.0, -1.0, 0.0),
    capsules=(
        CapsuleSpec("mount", (0.0, 0.0, -0.005), (0.0, 0.0, -0.038), 0.028, True),
        CapsuleSpec("wrist", (-0.024, 0.0, -0.014), (-0.024, 0.0, -0.068), 0.018, True),
        CapsuleSpec("wrist", (0.016, 0.0, -0.014), (0.016, 0.0, -0.068), 0.018, True),
        CapsuleSpec("thumb_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.034), 0.010, False),
        CapsuleSpec("thumb_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.036), 0.009, False),
        CapsuleSpec("thumb_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.026), 0.009, False),
        CapsuleSpec("index_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.040), 0.008, False),
        CapsuleSpec("index_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.032), 0.008, False),
        CapsuleSpec("index_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
        CapsuleSpec("middle_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.040), 0.008, False),
        CapsuleSpec("middle_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.032), 0.008, False),
        CapsuleSpec("middle_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
        CapsuleSpec("ring_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.040), 0.008, False),
        CapsuleSpec("ring_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.032), 0.008, False),
        CapsuleSpec("ring_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
        CapsuleSpec("pinky_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.036), 0.008, False),
        CapsuleSpec("pinky_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.030), 0.008, False),
        CapsuleSpec("pinky_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
    ),
    tripod_pinch_closed_q=(
        1.291,
        -0.2411,
        -0.1994,
        -0.7736,
        1.0753,
        -0.15,
        0.0118,
        0.9805,
        1.1916,
        -0.15,
        0.0,
        0.7306,
        *_WUJI_TUCK_RING,
        *_WUJI_TUCK_PINKY,
    ),
    tripod_pinch_open_q=(
        1.291,
        -0.4245,
        -0.7185,
        -0.8385,
        0.6367,
        -0.15,
        0.0,
        0.0,
        0.7577,
        -0.15,
        0.0,
        0.0,
        *_WUJI_TUCK_RING,
        *_WUJI_TUCK_PINKY,
    ),
    tuck_ring_pinky_q=(*_WUJI_TUCK_RING, *_WUJI_TUCK_PINKY),
    power_cylindrical=SynergyPoseTemplate(
        preshape_q=(
            0.0,
            -1.45,
            0.0,
            0.0,
            0.0,
            0.0,
            0.25,
            0.18,
            0.0,
            0.0,
            0.25,
            0.18,
            0.0,
            0.0,
            0.25,
            0.18,
            0.0,
            0.0,
            0.25,
            0.18,
        ),
        target_t0_q=(
            0.05,
            -1.45,
            0.95,
            1.10,
            0.85,
            0.0,
            1.05,
            0.75,
            0.85,
            0.0,
            1.05,
            0.75,
            0.85,
            0.0,
            1.05,
            0.75,
            0.85,
            0.0,
            1.05,
            0.75,
        ),
        target_t1_q=(
            0.25,
            -1.45,
            1.45,
            1.55,
            1.40,
            0.0,
            1.65,
            1.25,
            1.40,
            0.0,
            1.65,
            1.25,
            1.40,
            0.0,
            1.65,
            1.25,
            1.40,
            0.0,
            1.65,
            1.25,
        ),
        thumb_first_joints=4,
        thumb_lead_ratio=0.30,
    ),
    power_spherical=SynergyPoseTemplate(
        preshape_q=(
            0.15,
            -1.15,
            0.25,
            0.30,
            0.15,
            -0.05,
            0.22,
            0.15,
            0.15,
            -0.02,
            0.22,
            0.15,
            0.15,
            0.02,
            0.22,
            0.15,
            0.15,
            0.05,
            0.22,
            0.15,
        ),
        target_t0_q=(
            0.40,
            -1.10,
            0.75,
            0.85,
            0.78,
            -0.05,
            0.90,
            0.65,
            0.78,
            -0.02,
            0.90,
            0.65,
            0.78,
            0.02,
            0.90,
            0.65,
            0.78,
            0.05,
            0.90,
            0.65,
        ),
        target_t1_q=(
            0.75,
            -1.05,
            1.25,
            1.35,
            1.30,
            -0.05,
            1.45,
            1.10,
            1.30,
            -0.02,
            1.45,
            1.10,
            1.30,
            0.02,
            1.45,
            1.10,
            1.30,
            0.05,
            1.45,
            1.10,
        ),
        thumb_first_joints=4,
        thumb_lead_ratio=0.30,
    ),
    handle_hook=SynergyPoseTemplate(
        preshape_q=(
            0.10,
            -1.25,
            0.35,
            0.45,
            0.10,
            0.0,
            0.25,
            0.15,
            0.10,
            0.0,
            0.25,
            0.15,
            0.10,
            0.0,
            0.25,
            0.15,
            1.10,
            0.0,
            1.40,
            1.00,
        ),
        target_t0_q=(
            0.35,
            -1.20,
            0.95,
            1.05,
            0.95,
            0.0,
            1.20,
            0.90,
            0.95,
            0.0,
            1.20,
            0.90,
            0.95,
            0.0,
            1.20,
            0.90,
            1.25,
            0.0,
            1.55,
            1.10,
        ),
        target_t1_q=(
            0.65,
            -1.15,
            1.35,
            1.45,
            1.40,
            0.0,
            1.65,
            1.30,
            1.40,
            0.0,
            1.65,
            1.30,
            1.40,
            0.0,
            1.65,
            1.30,
            1.25,
            0.0,
            1.55,
            1.10,
        ),
        thumb_first_joints=0,
        thumb_lead_ratio=0.0,
    ),
    actuator_type="implicit",
    aliases=("g1d_wuji_hand2_2", "g1d_wuji_hand2_2_with_glove"),
    tactile_mode="tip_probe_and_physx",
    default_lag_threshold_rad=0.035,
    palm_link_suffix="wrist",
)


# Wuji Hand 2.1 (20-DoF/hand, root `l_mount` / `r_mount`, distal contact links):
_WUJI21_TUCK = (1.35, 0.0, 1.65, 1.25)

WUJI_HAND2_1_SPEC = DexHandSpec(
    name="wuji_hand2_1",
    robot_model="g1d_wuji_hand2_1",
    id_prefix="wj21",
    dof=20,
    ee_frames={"left": "l_mount", "right": "r_mount"},
    side_prefixes={"left": "l_", "right": "r_"},
    grasp_types=DEXHAND_GRASP_TYPES,
    fingers=DEXHAND_FINGERS,
    mcp_aa_indices=(5, 9, 13, 17),
    mcp_aa_safe_limit=0.04,
    right_joint_signs=(1.0,) * 20,
    hand_mirror_diag=(1.0, -1.0, 1.0),
    thumb_joint_count=4,
    pinch_active_joints=12,
    palm_fingers_axis=(0.0, 0.0, -1.0),
    palm_normal_axis=(0.0, -1.0, 0.0),
    palm_thumb_axis=(1.0, 0.0, 0.0),
    palm_surface_point=(0.0, -0.015, -0.105),
    dome_anchor_base=(0.0, -0.015, -0.085),
    pinch_approach_origin=(-0.0686, -0.105, -0.0931),
    contact_link_suffixes={
        "thumb": "thumb_distal",
        "index": "index_finger_distal",
        "middle": "middle_finger_distal",
        "ring": "ring_finger_distal",
        "pinky": "pinky_distal",
    },
    mp_corridor_link_suffixes=("index_finger_middle", "middle_finger_middle"),
    thumb_pad_local=(0.0, -0.009, -0.020),
    finger_pad_local=(0.0, -0.008, -0.017),
    pad_normal_local=(0.0, -1.0, 0.0),
    capsules=(
        CapsuleSpec("mount", (0.0, 0.0, -0.004), (0.0, 0.0, -0.032), 0.024, True),
        CapsuleSpec("wrist", (-0.022, 0.0, -0.015), (-0.022, 0.0, -0.068), 0.018, True),
        CapsuleSpec("wrist", (0.016, 0.0, -0.015), (0.016, 0.0, -0.068), 0.018, True),
        CapsuleSpec("thumb_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.034), 0.010, False),
        CapsuleSpec("thumb_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.035), 0.009, False),
        CapsuleSpec("thumb_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.025), 0.009, False),
        CapsuleSpec("index_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.038), 0.008, False),
        CapsuleSpec("index_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.030), 0.0075, False),
        CapsuleSpec("index_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
        CapsuleSpec("middle_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.038), 0.008, False),
        CapsuleSpec("middle_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.030), 0.0075, False),
        CapsuleSpec("middle_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
        CapsuleSpec("ring_finger_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.038), 0.008, False),
        CapsuleSpec("ring_finger_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.030), 0.0075, False),
        CapsuleSpec("ring_finger_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
        CapsuleSpec("pinky_proximal_abd", (0.0, 0.0, -0.004), (0.0, 0.0, -0.034), 0.008, False),
        CapsuleSpec("pinky_middle", (0.0, 0.0, -0.004), (0.0, 0.0, -0.028), 0.0075, False),
        CapsuleSpec("pinky_distal", (0.0, 0.0, -0.004), (0.0, 0.0, -0.022), 0.0075, False),
    ),
    tripod_pinch_closed_q=(
        1.291,
        -0.4531,
        -0.3,
        -0.3,
        1.3543,
        -0.04,
        0.0,
        0.45,
        1.3546,
        0.04,
        0.0,
        0.45,
        *_WUJI21_TUCK,
        *_WUJI21_TUCK,
    ),
    tripod_pinch_open_q=(
        1.0936,
        -0.7684,
        -0.6,
        -0.3894,
        1.0043,
        0.04,
        0.0,
        0.0,
        1.0046,
        -0.04,
        0.0,
        0.0,
        *_WUJI21_TUCK,
        *_WUJI21_TUCK,
    ),
    tuck_ring_pinky_q=(*_WUJI21_TUCK, *_WUJI21_TUCK),
    power_cylindrical=SynergyPoseTemplate(
        preshape_q=(
            0.0,
            -1.45,
            0.0,
            0.0,
            0.0,
            0.0,
            0.28,
            0.18,
            0.0,
            0.0,
            0.28,
            0.18,
            0.0,
            0.0,
            0.28,
            0.18,
            0.0,
            0.0,
            0.28,
            0.18,
        ),
        target_t0_q=(
            0.08,
            -1.45,
            0.95,
            1.00,
            0.85,
            0.0,
            1.05,
            0.78,
            0.85,
            0.0,
            1.05,
            0.78,
            0.85,
            0.0,
            1.05,
            0.78,
            0.85,
            0.0,
            1.05,
            0.78,
        ),
        target_t1_q=(
            0.24,
            -1.45,
            1.37,
            1.45,
            1.30,
            0.0,
            1.60,
            1.18,
            1.30,
            0.0,
            1.60,
            1.18,
            1.30,
            0.0,
            1.60,
            1.18,
            1.30,
            0.0,
            1.60,
            1.18,
        ),
        thumb_first_joints=4,
        thumb_lead_ratio=0.35,
    ),
    power_spherical=SynergyPoseTemplate(
        preshape_q=(
            0.15,
            -1.20,
            0.10,
            0.10,
            0.15,
            -0.03,
            0.22,
            0.15,
            0.15,
            -0.01,
            0.22,
            0.15,
            0.15,
            0.01,
            0.22,
            0.15,
            0.15,
            0.03,
            0.22,
            0.15,
        ),
        target_t0_q=(
            0.25,
            -1.20,
            0.85,
            0.85,
            0.82,
            -0.03,
            0.95,
            0.68,
            0.82,
            -0.01,
            0.95,
            0.68,
            0.82,
            0.01,
            0.95,
            0.68,
            0.82,
            0.03,
            0.95,
            0.68,
        ),
        target_t1_q=(
            0.50,
            -1.20,
            1.25,
            1.25,
            1.30,
            -0.03,
            1.47,
            1.10,
            1.30,
            -0.01,
            1.47,
            1.10,
            1.30,
            0.01,
            1.47,
            1.10,
            1.30,
            0.03,
            1.47,
            1.10,
        ),
        thumb_first_joints=4,
        thumb_lead_ratio=0.30,
    ),
    handle_hook=SynergyPoseTemplate(
        preshape_q=(
            0.05,
            -1.35,
            0.10,
            0.10,
            0.10,
            0.0,
            0.25,
            0.15,
            0.10,
            0.0,
            0.25,
            0.15,
            0.10,
            0.0,
            0.25,
            0.15,
            *_WUJI21_TUCK,
        ),
        target_t0_q=(
            0.22,
            -1.35,
            0.95,
            0.95,
            0.95,
            0.0,
            1.20,
            0.85,
            0.95,
            0.0,
            1.20,
            0.85,
            0.95,
            0.0,
            1.20,
            0.85,
            *_WUJI21_TUCK,
        ),
        target_t1_q=(
            0.40,
            -1.35,
            1.25,
            1.25,
            1.30,
            0.0,
            1.58,
            1.17,
            1.30,
            0.0,
            1.58,
            1.17,
            1.30,
            0.0,
            1.58,
            1.17,
            *_WUJI21_TUCK,
        ),
        thumb_first_joints=4,
        thumb_lead_ratio=0.35,
    ),
    actuator_type="implicit",
    aliases=("g1d_wuji_hand2_1", "g1d_wuji_hand2_1_with_glove"),
    tactile_mode="distal_physx",
    default_lag_threshold_rad=0.035,
    palm_link_suffix="wrist",
)


# Inspire RH56DFTP (6 active + 6 passive mimic = 12 joints/hand; active order:
# little_1, ring_1, middle_1, index_1, thumb_flex, thumb_swing):
INSPIRE_RH56DFTP_SPEC = DexHandSpec(
    name="inspire_rh56dftp",
    robot_model="g1d_inspire_rh56dftp",
    id_prefix="ins",
    dof=6,
    ee_frames={"left": "left_inspire_base_link", "right": "right_inspire_base_link"},
    side_prefixes={"left": "left_", "right": "right_"},
    grasp_types=DEXHAND_GRASP_TYPES,
    fingers=DEXHAND_FINGERS,
    mcp_aa_indices=(),
    mcp_aa_safe_limit=0.04,
    right_joint_signs=(1.0,) * 6,
    hand_mirror_diag=(1.0, -1.0, 1.0),
    thumb_joint_count=2,
    pinch_active_joints=6,
    palm_fingers_axis=(0.0, 0.0, 1.0),
    palm_normal_axis=(0.0, -1.0, 0.0),
    palm_thumb_axis=(-1.0, 0.0, 0.0),
    palm_surface_point=(-0.015, 0.095, 0.025),
    dome_anchor_base=(-0.015, 0.095, 0.010),
    pinch_approach_origin=(-0.035, 0.075, 0.020),
    contact_link_suffixes={
        "thumb": "thumb_3",
        "index": "index_2",
        "middle": "middle_2",
        "ring": "ring_2",
        "pinky": "little_2",
    },
    mp_corridor_link_suffixes=("index_1", "middle_1"),
    thumb_pad_local=(0.015, 0.0, -0.008),
    finger_pad_local=(0.0, 0.0, 0.025),
    pad_normal_local=(0.0, -1.0, 0.0),
    capsules=(
        CapsuleSpec("inspire_base_link", (-0.045, 0.110, -0.040), (0.015, 0.110, 0.030), 0.022, True),
        CapsuleSpec("inspire_base_link", (-0.015, 0.110, -0.045), (-0.015, 0.110, 0.040), 0.022, True),
        CapsuleSpec("thumb_1", (0.0, 0.0, 0.0), (0.035, 0.0, 0.0), 0.011, False),
        CapsuleSpec("thumb_2", (0.0, 0.0, 0.0), (0.022, 0.0, 0.0), 0.010, False),
        CapsuleSpec("thumb_3", (0.0, 0.0, 0.0), (0.020, 0.0, 0.0), 0.009, False),
        CapsuleSpec("index_1", (0.0, 0.0, 0.0), (0.0, 0.0, 0.032), 0.0085, False),
        CapsuleSpec("index_2", (0.0, 0.0, 0.0), (0.0, 0.0, 0.030), 0.0075, False),
        CapsuleSpec("middle_1", (0.0, 0.0, 0.0), (0.0, 0.0, 0.032), 0.0085, False),
        CapsuleSpec("middle_2", (0.0, 0.0, 0.0), (0.0, 0.0, 0.030), 0.0075, False),
        CapsuleSpec("ring_1", (0.0, 0.0, 0.0), (0.0, 0.0, 0.032), 0.0085, False),
        CapsuleSpec("ring_2", (0.0, 0.0, 0.0), (0.0, 0.0, 0.030), 0.0075, False),
        CapsuleSpec("little_1", (0.0, 0.0, 0.0), (0.0, 0.0, 0.030), 0.008, False),
        CapsuleSpec("little_2", (0.0, 0.0, 0.0), (0.0, 0.0, 0.028), 0.0075, False),
    ),
    tripod_pinch_closed_q=(1.35, 1.35, 1.05, 1.05, 0.65, 1.25),
    tripod_pinch_open_q=(1.35, 1.35, 0.15, 0.15, 0.10, 1.25),
    tuck_ring_pinky_q=(),
    power_cylindrical=SynergyPoseTemplate(
        preshape_q=(0.15, 0.15, 0.15, 0.15, 0.10, 1.30),
        target_t0_q=(0.85, 0.85, 0.85, 0.85, 0.45, 1.30),
        target_t1_q=(1.25, 1.25, 1.25, 1.25, 0.72, 1.30),
        thumb_first_joints=0,
        thumb_lead_ratio=0.0,
    ),
    power_spherical=SynergyPoseTemplate(
        preshape_q=(0.12, 0.12, 0.12, 0.12, 0.08, 1.05),
        target_t0_q=(0.75, 0.75, 0.75, 0.75, 0.40, 1.15),
        target_t1_q=(1.15, 1.15, 1.15, 1.15, 0.68, 1.15),
        thumb_first_joints=0,
        thumb_lead_ratio=0.0,
    ),
    handle_hook=SynergyPoseTemplate(
        preshape_q=(1.20, 0.15, 0.15, 0.15, 0.10, 1.10),
        target_t0_q=(1.25, 1.00, 1.00, 1.00, 0.45, 1.10),
        target_t1_q=(1.25, 1.35, 1.35, 1.35, 0.70, 1.10),
        thumb_first_joints=0,
        thumb_lead_ratio=0.0,
    ),
    actuator_type="implicit",
    aliases=("g1d_inspire_rh56dftp",),
    mimic_source_priority=True,
    contact_links_override={
        "left": ("left_thumb_3", "left_index_2", "left_middle_2", "left_ring_2", "left_little_2"),
        "right": ("right_thumb_4", "right_index_2", "right_middle_2", "right_ring_2", "right_little_2"),
    },
    tactile_mode="inspire_physx",
    default_lag_threshold_rad=0.05,
    palm_link_suffix="inspire_base_link",
)


def _validate_spec(spec: DexHandSpec) -> None:
    if not spec.name:
        raise ValueError("DexHandSpec.name must be non-empty")
    if spec.dof <= 0:
        raise ValueError(f"{spec.name}: dof must be positive, got {spec.dof}")
    if spec.actuator_type not in ("ideal_pd", "implicit"):
        raise ValueError(f"{spec.name}: actuator_type={spec.actuator_type!r} must be 'ideal_pd' or 'implicit'")
    for side in ("left", "right"):
        if side not in spec.ee_frames or not spec.ee_frames[side]:
            raise ValueError(f"{spec.name}: ee_frames missing non-empty {side!r} entry")
        if side not in spec.side_prefixes:
            raise ValueError(f"{spec.name}: side_prefixes missing {side!r} entry")
    if not spec.contact_links_override:
        missing_contact = [f for f in spec.fingers if f not in spec.contact_link_suffixes]
        if missing_contact:
            raise ValueError(f"{spec.name}: contact_link_suffixes missing fingers {missing_contact}")
    if len(spec.hand_mirror_diag) != 3 or any(abs(v) != 1.0 for v in spec.hand_mirror_diag):
        raise ValueError(f"{spec.name}: hand_mirror_diag must be 3 entries of +/-1.0, got {spec.hand_mirror_diag}")
    if float(np.prod(spec.hand_mirror_diag)) > 0.0:
        raise ValueError(f"{spec.name}: hand_mirror_diag must be a reflection (det=-1), got {spec.hand_mirror_diag}")
    if len(spec.right_joint_signs) != spec.dof:
        raise ValueError(f"{spec.name}: right_joint_signs length {len(spec.right_joint_signs)} != dof {spec.dof}")
    if spec.pinch_active_joints + len(spec.tuck_ring_pinky_q) != spec.dof:
        raise ValueError(
            f"{spec.name}: pinch_active_joints ({spec.pinch_active_joints}) + "
            f"len(tuck_ring_pinky_q) ({len(spec.tuck_ring_pinky_q)}) != dof ({spec.dof})"
        )
    if any(idx < 0 or idx >= spec.dof for idx in spec.mcp_aa_indices):
        raise ValueError(f"{spec.name}: mcp_aa_indices {spec.mcp_aa_indices} out of range [0, {spec.dof})")
    for label, vec in (
        ("tripod_pinch_closed_q", spec.tripod_pinch_closed_q),
        ("tripod_pinch_open_q", spec.tripod_pinch_open_q),
        ("power_cylindrical.preshape_q", spec.power_cylindrical.preshape_q),
        ("power_cylindrical.target_t0_q", spec.power_cylindrical.target_t0_q),
        ("power_cylindrical.target_t1_q", spec.power_cylindrical.target_t1_q),
        ("power_spherical.preshape_q", spec.power_spherical.preshape_q),
        ("power_spherical.target_t0_q", spec.power_spherical.target_t0_q),
        ("power_spherical.target_t1_q", spec.power_spherical.target_t1_q),
        ("handle_hook.preshape_q", spec.handle_hook.preshape_q),
        ("handle_hook.target_t0_q", spec.handle_hook.target_t0_q),
        ("handle_hook.target_t1_q", spec.handle_hook.target_t1_q),
    ):
        if len(vec) != spec.dof:
            raise ValueError(f"{spec.name}: {label} length {len(vec)} != dof {spec.dof}")
    if spec.contract_path.is_file():
        raw = json.loads(spec.contract_path.read_text(encoding="utf-8"))
        for side in ("left", "right"):
            joints = raw.get("hands", {}).get(side, {}).get("joints", ())
            if joints and len(joints) != spec.dof:
                raise ValueError(f"{spec.name}: contract {side} joint count {len(joints)} != dof {spec.dof}")


class DexHandRegistry(MutableMapping[str, DexHandSpec]):
    """Thread-safe mapping-compatible registry for ``DexHandSpec`` objects and aliases."""

    def __init__(self, specs: tuple[DexHandSpec, ...] = ()) -> None:
        self._lock = threading.RLock()
        self._specs: dict[str, DexHandSpec] = {}
        self._aliases: dict[str, str] = {}
        for spec in specs:
            self.register(spec)

    def resolve_name(self, name_or_alias: str) -> str | None:
        with self._lock:
            if name_or_alias in self._specs:
                return name_or_alias
            return self._aliases.get(name_or_alias)

    def _rebuild_aliases(self) -> None:
        aliases: dict[str, str] = {}
        for name, spec in self._specs.items():
            for alias in (spec.robot_model, *spec.aliases):
                if alias and alias != name and alias not in self._specs and alias not in aliases:
                    aliases[alias] = name
        self._aliases = aliases

    def register(self, spec: DexHandSpec) -> DexHandSpec:
        _validate_spec(spec)
        with self._lock:
            self._specs[spec.name] = spec
            self._rebuild_aliases()
        return spec

    def get_spec(self, name_or_alias: str) -> DexHandSpec:
        with self._lock:
            canonical = self.resolve_name(name_or_alias)
            if canonical is None:
                raise KeyError(f"Unknown dexhand spec {name_or_alias!r}; registered: {sorted(self._specs)}")
            return self._specs[canonical]

    def list_names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._specs))

    def __getitem__(self, key: str) -> DexHandSpec:
        return self.get_spec(key)

    def __setitem__(self, key: str, value: DexHandSpec) -> None:
        if key != value.name:
            raise ValueError(f"Registry key {key!r} != spec.name {value.name!r}")
        self.register(value)

    def __delitem__(self, key: str) -> None:
        with self._lock:
            canonical = self.resolve_name(key)
            if canonical is None:
                raise KeyError(key)
            self._specs.pop(canonical)
            self._rebuild_aliases()

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(list(self._specs.keys()))

    def __len__(self) -> int:
        with self._lock:
            return len(self._specs)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self.resolve_name(key) is not None


DEXHAND_REGISTRY = DexHandRegistry(
    (
        SHARPA_WAVE_SPEC,
        WUJI_HAND2_2_SPEC,
        WUJI_HAND2_1_SPEC,
        INSPIRE_RH56DFTP_SPEC,
    )
)


def register_dexhand_spec(spec: DexHandSpec) -> None:
    """Register (or replace) a ``DexHandSpec`` in the global registry."""
    DEXHAND_REGISTRY.register(spec)


def get_dexhand_spec(name: str) -> DexHandSpec:
    """Look up a registered ``DexHandSpec`` by gripper key or ``robot_model`` alias."""
    return DEXHAND_REGISTRY.get_spec(name)


def list_dexhand_specs() -> tuple[str, ...]:
    """Return sorted names of all registered dexterous-hand specs."""
    return DEXHAND_REGISTRY.list_names()


def is_dexhand_gripper(name: str) -> bool:
    """Return True iff ``name`` is a registered dexterous-hand gripper key or alias."""
    return name in DEXHAND_REGISTRY


__all__ = [
    "DEXHAND_FINGERS",
    "DEXHAND_GRASP_TYPES",
    "DEXHAND_HAND_SIDES",
    "DEXHAND_REGISTRY",
    "INSPIRE_RH56DFTP_SPEC",
    "SHARPA_WAVE_SPEC",
    "WUJI_HAND2_1_SPEC",
    "WUJI_HAND2_2_SPEC",
    "CapsuleSpec",
    "DexHandRegistry",
    "DexHandSpec",
    "SynergyPoseTemplate",
    "get_dexhand_spec",
    "is_dexhand_gripper",
    "list_dexhand_specs",
    "load_dexhand_joint_limits",
    "register_dexhand_spec",
    "resolve_robot_dir",
]
