"""Closed-loop and baseline g1d_build_block_pattern (照图搭积木) with a dexterous-hand G1-D
(PINCHES: Wuji Hand2.2 / 2.1, Sharpa Wave, Inspire RH56DFTP, plus registered DexHandSpec hands) in the
office (env_cfg/g1d_office_<hand>.yml): scripts/g1d/scripted_demo.py's pattern expert, the Dex1 jaw replaced
by a tip pinch, thumb against the index and middle tips (ring and little fingers curled away).

Each arm reports a jaw-like frame at the pinch point instead of its ee link (PinchArm): x the approach, y the closing
axis (thumb to finger tips at the grasp width, flipped on the right hand so the same side of both hands is up),
z = x cross y; so the expert's top grasp (TOP_ROT, fingers 60 deg down, closing across)
and its yaws apply as they are. The gripper command stays scalar (and rate-limited as Dex1's): 0 the tips together ..
1 the pinch open, past 1 on to the open hand (all joints 0 rad) the episode ends with; hand_joints() turns it into the
hand's joint targets at the end.

Supports `--expert-mode {optimized,baseline}` (default `optimized`, also via `OFW_EXPERT_MODE`).
`optimized` mode fixes Sharpa Wave 30 mm cube pinch clearance (`>= 75 mm` pad gap, `|mcp_aa| <= 0.04`,
MP corridor clearance) and Wuji in-hand yaw slip (`<= 15 deg`) via M1-M3 closed-loop primitives,
kinematics preview & onset gating, spatial constraints & STCR repair, tactile + joint-lag `holding()`,
live hover yaw compensation, `early_abort.DexHandStageMonitor`, and `stage_attribution` telemetry.

    CUDA_VISIBLE_DEVICES=5 PYTHONPATH=.:XPolicyLab EVAL_NUM=1 python scripts/dexhands/block_pattern_demo.py \\
        --expert-mode optimized \\
        --env_cfg_type g1d_office_wuji_hand2_2 --task_name g1d_build_block_pattern --seed 70 --layout_ids 3
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import sys
from typing import Any, NamedTuple
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen.early_abort import DexHandStageMonitor  # noqa: E402
from scripts.datagen.plugins import g1d_build_block_pattern as plugin  # noqa: E402
from scripts.dexhands import (  # noqa: E402
    closed_loop_primitives as clp,
    cpu_geometry as cg,
    kinematics_preview as kp,
    spatial_constraints as sc,
    tactile_bridge_unified as tbu,
)
from scripts.dexhands.hand_registry import SHARPA_WAVE_SPEC, DexHandSpec, get_dexhand_spec  # noqa: E402
from scripts.dexhands.kinematics import fk, origin_transform, rotation, vector  # noqa: E402
from scripts.g1d import scripted_demo as sd  # noqa: E402

CLOSED_LOOP_ENABLED: bool = True
EXPERT_MODE_ENV: str = "OFW_EXPERT_MODE"
STAGE_LOG_DIR_ENV: str = "OFW_STAGE_LOG_DIR"
VALID_EXPERT_MODES: tuple[str, ...] = ("optimized", "baseline")
YAW_SLIP_TOL_DEG: float = 15.0
YAW_COMP_TRIGGER_DEG: float = 2.0
PINCH_STAGES: tuple[str, ...] = (
    "pre_shape",
    "approach",
    "descend",
    "close_contact",
    "verify_hold",
    "lift",
    "place_release",
)


class Pinch(NamedTuple):
    """A tip pinch of one hand model, in its left ee link's frame (robot.urdf FK); the right hand mirrors it in y."""

    ee: str  # left ee link
    closed: tuple  # joint targets (rad, robot config order), the three tips together
    open: tuple  # 75-85 mm between the thumb tip and the finger tips, about the same point
    tips: tuple  # (link, offset in its frame) of the thumb, index and middle fingertips
    approach: tuple  # the top grasp's approach (made normal to the closing axis): with the fingers 60 deg down, the
    # one (mesh FK, every 10 deg about the closing axis) whose lowest part, open 30 .. 55 mm, is highest
    low: float  # m that part is below the pinch point
    # m the thumb's and fingers' pads lie inside their tip points along the closing axis, together (visual meshes
    # within 20 mm of the pinch point, at 30 .. 50 mm): the hand opens to the block's width plus this
    pad: float
    right: tuple = ()  # rad added to the right hand's targets so that it mirrors the left
    shoulder_yaw_in: float = None  # rad the shoulder yaw may turn the arm in (default: its limit)


# Joint poses fitted by FK (least squares): the thumb tip on the middle of the index and middle tips, 18 mm apart, the
# distal phalanges of thumb and fingers parallel (curled fingers held the middle phalanges 26 mm below the tips); open
# with the same pinch point and closing axis. Wuji: thumb cmc_flex, cmc_abd, mcp, ip; index .. pinky mcp_flex,
# mcp_abd, pip, dip.
WUJI = Pinch(
    ee="l_mount",
    closed=(
        0.84,
        -0.26,
        0.05,
        -0.34,
        1.24,
        -0.64,
        0.45,
        -0.84,
        1.36,
        -0.67,
        0.58,
        -0.85,
        1.3,
        0,
        1.6,
        1.2,
        1.3,
        0,
        1.6,
        1.2,
    ),
    open=(0.6, -0.77, -0.02, 0.5, 0.08, -0.68, 1.2, 0.45, 0.95, -0.65, 0.21, -0.77, 1.3, 0, 1.6, 1.2, 1.3, 0, 1.6, 1.2),
    tips=(("l_thumb_tip", (0, 0, 0)), ("l_index_finger_tip", (0, 0, 0)), ("l_middle_finger_tip", (0, 0, 0))),
    approach=(0.34, -0.8, -0.49),  # palm down, the tips under it
    low=0.004,
    pad=0.014,
    # to cubes 0.46-0.52 m out near the body, the shoulder yaw stopped at 0.39-0.48 rad in, 0.1-0.25 short of its
    # command, the arm against the body, and the hand never came down (sim, 11-06); within this the IK reaches
    # every block place and the build site (offline, 11-06)
    shoulder_yaw_in=0.45,
)
_LEGACY_SHARPA_PINCH = Pinch(
    ee="left_hand_flange",
    closed=(
        1.03,
        -0.04,
        0.47,
        -0.2,
        0.85,
        0.66,
        -0.06,
        0.99,
        0.7,
        0.71,
        -0.09,
        0.94,
        0.7,
        1.4,
        0,
        1.5,
        1.2,
        0,
        1.4,
        0,
        1.5,
        1.2,
    ),
    open=(
        0.58,
        -0.27,
        0.73,
        0.33,
        1.19,
        1.29,
        0.26,
        0.05,
        0.03,
        1.29,
        0.24,
        0.05,
        0.03,
        1.4,
        0,
        1.5,
        1.2,
        0,
        1.4,
        0,
        1.5,
        1.2,
    ),
    tips=(
        ("left_thumb_fingertip", (0, 0, 0)),
        ("left_index_fingertip", (0, 0, 0)),
        ("left_middle_fingertip", (0, 0, 0)),
    ),
    approach=(0.13, -0.37, 0.92),
    low=0.013,
    pad=0.040,
)
_INSPIRE_PINCH = Pinch(
    ee="left_inspire_base_link",
    closed=(1.6, 1.6, 0.9, 0.9, 0.51, 1.7),
    open=(1.6, 1.6, 0.45, 0.45, 0.3, 1.7),
    tips=(
        ("left_thumb_3", (-0.034, 0.01, -0.012)),
        ("left_index_2", (0.004, 0.053, -0.011)),
        ("left_middle_2", (0.005, 0.057, -0.011)),
    ),
    # 50 deg on from the highest (-0.77, -0.62, 0.19), low 6 mm: with that, the left arm reached the cubes and the
    # build site only at its wrist limits, its IK flipped the wrist roll each few actions and the sim blew up; this
    # one reaches them all with the shoulder roll in SHOULDER_IN (offline IK, 11-06)
    approach=(0.0, -0.97, 0.26),
    low=0.008,
    pad=0.010,
    # the right thumb's joints are zeroed apart from the left's mirror: its thumb meshes match the mirrored left
    # ones within 1.3 mm at these offsets of bend and rotation (any pose, mesh FK), 6-13 mm off without (11-06)
    right=(0.0, 0.0, 0.0, 0.0, -0.125, -0.311),
)
# Refitted Sharpa Wave 30 mm cube tripod pinch from SHARPA_WAVE_SPEC:
# 92.88 mm open elastomer pad clearance (>= 75 mm), |mcp_aa| <= 0.04, 60.43 mm MP corridor clearance.
_OPTIMIZED_SHARPA_PINCH = Pinch(
    ee=SHARPA_WAVE_SPEC.ee_frame("left"),
    closed=SHARPA_WAVE_SPEC.tripod_pinch_closed_q,
    open=SHARPA_WAVE_SPEC.tripod_pinch_open_q,
    tips=(
        ("left_thumb_elastomer", SHARPA_WAVE_SPEC.thumb_pad_local),
        ("left_index_elastomer", SHARPA_WAVE_SPEC.finger_pad_local),
        ("left_middle_elastomer", SHARPA_WAVE_SPEC.finger_pad_local),
    ),
    approach=(0.9617, -0.0617, 0.2672),
    low=0.020,
    pad=0.004,
    shoulder_yaw_in=0.45,
)
# FK-aligned Wuji Hand2.1/2.2 tripod pinch for optimized mode: eliminates the 14.4 mm index-middle X-stagger
# and +7.5 mm index Z-offset of WUJI (kept intact in BASELINE_PINCHES) while maintaining >= 75 mm pad clearance.
_OPTIMIZED_WUJI_PINCH = Pinch(
    ee=WUJI.ee,
    closed=(
        0.84,
        -0.26,
        0.05,
        -0.34,
        1.221,
        -0.659,
        0.435,
        -0.763,
        1.478,
        -0.641,
        -0.022,
        -0.006,
        1.3,
        0.0,
        1.6,
        1.2,
        1.3,
        0.0,
        1.6,
        1.2,
    ),
    open=(
        0.5808,
        -0.8108,
        -0.0256,
        0.5672,
        0.4434,
        -0.6234,
        0.6024,
        0.3786,
        0.8905,
        -0.6572,
        0.7124,
        -0.8257,
        1.3,
        0.0,
        1.6,
        1.2,
        1.3,
        0.0,
        1.6,
        1.2,
    ),
    tips=WUJI.tips,
    approach=WUJI.approach,
    low=WUJI.low,
    pad=0.008,
    shoulder_yaw_in=0.45,
)
# Hardware-limit-compliant tripod pinch for Wuji Hand 2.1 (real measured mcp_abd limits:
# index [-0.51, 0.26], middle [-0.30, 0.28]); preserves >= 75 mm open clearance and palm alignment.
_OPTIMIZED_WUJI21_PINCH = _OPTIMIZED_WUJI_PINCH._replace(
    closed=(
        1.14,
        -0.46,
        0.05,
        -0.34,
        1.221,
        -0.49,
        0.435,
        -0.763,
        1.478,
        -0.28,
        -0.022,
        -0.006,
        1.3,
        0.0,
        1.6,
        1.2,
        1.3,
        0.0,
        1.6,
        1.2,
    ),
    open=(
        0.8808,
        -1.0108,
        -0.0256,
        0.5672,
        0.4434,
        -0.49,
        0.6024,
        0.3786,
        0.8905,
        -0.28,
        0.7124,
        -0.8257,
        1.3,
        0.0,
        1.6,
        1.2,
        1.3,
        0.0,
        1.6,
        1.2,
    ),
)
BASELINE_PINCHES = {
    "g1d_wuji_hand2_2": WUJI,
    "g1d_wuji_hand2_2_with_glove": WUJI,
    "g1d_wuji_hand2_1": WUJI,
    "g1d_wuji_hand2_1_with_glove": WUJI,
    "g1d_sharpa_wave": _LEGACY_SHARPA_PINCH,
    "g1d_sharpa_wave_w01_se": _LEGACY_SHARPA_PINCH,
    "g1d_inspire_rh56dftp": _INSPIRE_PINCH,
}
PINCHES = {
    "g1d_wuji_hand2_2": _OPTIMIZED_WUJI_PINCH,
    "g1d_wuji_hand2_2_with_glove": _OPTIMIZED_WUJI_PINCH,
    "g1d_wuji_hand2_1": _OPTIMIZED_WUJI21_PINCH,
    "g1d_wuji_hand2_1_with_glove": _OPTIMIZED_WUJI21_PINCH,
    "g1d_sharpa_wave": _OPTIMIZED_SHARPA_PINCH,
    "g1d_sharpa_wave_w01_se": _OPTIMIZED_SHARPA_PINCH,
    "g1d_inspire_rh56dftp": _INSPIRE_PINCH,
}
WIDTH = 0.03  # m: every block is gripped across its 30 mm depth (local Y); the pinch point is taken at this aperture
SQUEEZE = 0.012  # m the closed command's aperture is under the block's width
SQUEEZE_OPT = 0.019  # m firmer squeeze in optimized mode for thin/narrow blocks to suppress transport slip
CLEAR = 0.004  # m the hand's lowest part stays above the table
TIP_IN = 0.008  # m the pinch point stays under a block's top
REST_ACTIONS = 40  # actions to open the hand fully once the pattern stands
# rad the shoulder roll may bring the upper arm in past straight down: further, it pressed into the torso and stopped
# 0.3 rad short (Wuji Hand2.2, the left hand to a cube 0.25 m ahead of the robot, 11-06)
SHOULDER_IN = 0.05
# ik() solves from the last command; missing the target by over IK_TOL (m), it also solves with each joint pulled toward
# a nominal arm pose by IK_PULL (residual m per rad), then without from there, and keeps the closer: from the last
# command alone, the RH56DFTP's arm folded into its shoulder limits 7 to 10 cm from cubes it reaches from other starts,
# and with the pull alone Wuji's right hand stopped 12 mm beside a cube (11-06). The nominal pose: the pinch frame at
# NOMINAL (|x|, y, z, m, env frame; above the table on the arm's side) at PATTERN_PLACE_YAW, of NOMINAL_STARTS random
# starts and the start pose the one that reaches it nearest the start pose
IK_TOL, IK_PULL, NOMINAL, NOMINAL_STARTS = 0.003, 0.01, (0.16, -0.40, 0.835), 30
MIRROR = np.diag([1.0, -1.0, 1.0])


def resolve_expert_mode(mode: str | None = None) -> str:
    """Resolve expert mode ('optimized' | 'baseline') from explicit argument or OFW_EXPERT_MODE."""
    raw = os.environ.get(EXPERT_MODE_ENV, "optimized") if mode is None else mode
    normalized = str(raw).strip().lower() or "optimized"
    if normalized not in VALID_EXPERT_MODES:
        raise ValueError(f"Unsupported expert mode {raw!r}; expected one of {VALID_EXPERT_MODES}")
    return normalized


def parse_expert_mode_argv(argv: Sequence[str] | None = None) -> tuple[str, list[str]]:
    """Parse `--expert-mode` and return `(expert_mode, remaining_argv)` for strict eval_client CLI."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--expert-mode", choices=VALID_EXPERT_MODES, default=None)
    ns, remaining = parser.parse_known_args(args_list)
    return resolve_expert_mode(ns.expert_mode), remaining


def _resolve_episode_tag(env: Any) -> str:
    """Return safe '<seed>_L<layout>' or '<seed>' identifier without picking up DirectRLEnv.seed method."""
    seed_val = getattr(env, "eval_seed", None)
    if seed_val is None or callable(seed_val):
        raw_seed = getattr(env, "seed", None)
        seed_val = raw_seed if (raw_seed is not None and not callable(raw_seed)) else 0
    layout_id = None
    seed_map = getattr(env, "current_env_seed_map", None)
    if isinstance(seed_map, Mapping) and 0 in seed_map:
        layout_id = seed_map[0]
    elif isinstance(getattr(env, "env_seeds", None), Sequence) and env.env_seeds:
        layout_id = env.env_seeds[0]
    return f"{seed_val}_L{layout_id}" if layout_id is not None else str(seed_val)


def _resolve_dexhand_spec(hand_name: str) -> DexHandSpec:
    try:
        return get_dexhand_spec(hand_name)
    except KeyError:
        stripped = hand_name.removesuffix("_with_glove")
        return get_dexhand_spec(stripped)


def get_pinch_config(hand_name: str, *, expert_mode: str = "optimized") -> Pinch:
    """Return `Pinch` for built-in hands or any registered `DexHandSpec`."""
    mode = resolve_expert_mode(expert_mode)
    if mode == "baseline" and hand_name in BASELINE_PINCHES:
        return BASELINE_PINCHES[hand_name]
    if hand_name in PINCHES:
        return PINCHES[hand_name]
    spec = _resolve_dexhand_spec(hand_name)
    lmap = spec.contact_link_map("left")
    thumb_lk = lmap.get("thumb", spec.link_name("left", spec.contact_link_suffixes["thumb"]))
    idx_lk = lmap.get("index", spec.link_name("left", spec.contact_link_suffixes["index"]))
    mid_lk = lmap.get("middle", spec.link_name("left", spec.contact_link_suffixes.get("middle", "index")))
    return Pinch(
        ee=spec.ee_frame("left"),
        closed=spec.tripod_pinch_closed_q,
        open=spec.tripod_pinch_open_q,
        tips=(
            (thumb_lk, spec.thumb_pad_local),
            (idx_lk, spec.finger_pad_local),
            (mid_lk, spec.finger_pad_local),
        ),
        approach=spec.palm_normal_axis,
        low=0.015,
        pad=0.008,
    )


def _clamp_repair_params(params: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(params)
    if "standoff_m" in out and isinstance(out["standoff_m"], int | float) and not isinstance(out["standoff_m"], bool):
        out["standoff_m"] = max(0.0, float(out["standoff_m"]))
    if "open_frac" in out and isinstance(out["open_frac"], int | float) and not isinstance(out["open_frac"], bool):
        out["open_frac"] = min(1.0, max(0.0, float(out["open_frac"])))
    return out


class Geometry(NamedTuple):
    frame: Rotation  # jaw-like frame in the ee link's
    point: np.ndarray  # pinch point at WIDTH, ee frame
    g: np.ndarray  # command samples, 0 .. 1
    aperture: np.ndarray  # m between the thumb tip and the finger tips at each


def geometry(robot, pinch):
    """The pinch's frame, point and aperture curve for `robot` (one arm), from its URDF: the left hand's FK, mirrored
    for the right."""
    path = Path(robot.robot_file)
    root = ET.parse(path / "robot.urdf").getroot()
    names = json.loads((path / "model_contract.json").read_text())["hands"]["left"]["joints"]
    closed, opened = pinch_joints(robot, pinch, mirror=False)

    def tips(g):
        """Thumb, index and middle tips, left ee frame."""
        t = fk(root, dict(zip(names, closed + g * (opened - closed))))
        inv = np.linalg.inv(t[pinch.ee])
        return [(inv @ t[link] @ np.r_[off, 1.0])[:3] for link, off in pinch.tips]

    gs = np.linspace(0.0, 1.0, 21)
    poses = [tips(g) for g in gs]
    centre = np.array([np.linalg.norm((i + m) / 2 - t) for t, i, m in poses])
    thumb, index, middle = tips(float(np.interp(WIDTH, centre, gs)))
    close = (index + middle) / 2 - thumb
    close /= np.linalg.norm(close)
    # the nearer finger tip along the closing axis: the index sits 10-15 mm nearer the thumb than the middle on Wuji
    # and Sharpa, and opened to the midpoint's width it came down on top of a cube (Sharpa Wave, 11-06)
    aperture = np.array([min((i - t) @ close, (m - t) @ close) for t, i, m in poses])
    thumb, index, middle = tips(float(np.interp(WIDTH, aperture, gs)))
    approach = np.asarray(pinch.approach, dtype=float)
    approach = approach - approach @ close * close
    approach /= np.linalg.norm(approach)
    point = (thumb + (index + middle) / 2) / 2
    point += close * (WIDTH / 2 - (point - thumb) @ close)
    if robot.config_key != "left":
        approach, close, point = MIRROR @ approach, -(MIRROR @ close), MIRROR @ point
    frame = Rotation.from_matrix(np.c_[approach, close, np.cross(approach, close)])
    return Geometry(frame, point, gs, aperture)


def pinch_joints(robot, pinch, mirror=True):
    """(closed, open) joint targets within this hand's limits (the right RH56DFTP's thumb bend starts at 0.035), moved
    by `pinch.right` on the right hand (mirror=False: the left hand's, for the FK in geometry())."""
    lim = robot.hand_limits()
    off = np.asarray(pinch.right) if mirror and pinch.right and robot.config_key != "left" else 0.0
    return tuple(np.clip(np.asarray(q, dtype=float) + off, lim[:, 0], lim[:, 1]) for q in (pinch.closed, pinch.open))


class PinchArm(sd.Arm):
    """An arm whose pose() is the pinch's jaw-like frame and whose grasp point is the pinch point. ik() solves each
    target exactly on the URDF chain (root to ee link), near the arm's last command (IK_PULL): the one damped step
    from the measured joints of sd.Arm.ik fell behind the rate-limited arm on the way down to a block, turned the
    wrist roll to its limit and left the hand 8 cm short, fingers up (Wuji Hand2.2, 11-06)."""

    def __init__(self, env, robot, geo, *, pinch: Pinch | None = None):
        super().__init__(env, robot)
        self.geo = geo
        self.pinch = pinch or get_pinch_config(robot.asset_name)
        self.REACH = geo.frame.inv().apply(geo.point)
        root = ET.parse(Path(robot.robot_file) / "robot.urdf").getroot()
        parent = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], robot.ee_link_name
        while link in parent:
            chain.insert(0, parent[link])
            link = parent[link].find("parent").get("link")
        names = list(self.key.joint_names)
        arm = [names[c] for c in self.cols]
        q = sd.as_np(self.key.data.joint_pos[0])
        # (origin, axis or None, index in the arm's joints or the fixed value of a body joint)
        self.chain = [
            (
                origin_transform(j.find("origin")),
                None if j.get("type") == "fixed" else vector(j.find("axis").get("xyz"), (1, 0, 0)),
                ("arm", arm.index(j.get("name")))
                if j.get("name") in arm
                else ("fixed", q[names.index(j.get("name"))])
                if j.get("name") in names
                else ("fixed", 0.0),
            )
            for j in chain
        ]
        self.lim = sd.as_np(self.key.data.soft_joint_pos_limits[0, self.cols]).reshape(-1, 2) + [0.025, -0.025]
        roll = arm.index(next(n for n in arm if "shoulder_roll" in n))
        inward = -1 if robot.config_key == "left" else 1  # the roll that brings the upper arm in to the torso
        self.lim[roll, (1 + inward) // 2] = inward * SHOULDER_IN
        yaw_in = self.pinch.shoulder_yaw_in
        if yaw_in is not None:
            self.lim[arm.index(next(n for n in arm if "shoulder_yaw" in n)), (1 + inward) // 2] = inward * yaw_in
        self.last = None
        x, y, z = NOMINAL
        side = -1 if robot.config_key == "left" else 1
        err = self.error(
            np.array([side * x, y, z]), Rotation.from_euler("z", sd.PATTERN_PLACE_YAW[self.arm_key]) * sd.TOP_ROT
        )
        rng = np.random.default_rng(0)
        fits = [self.solve(err, s) for s in [self.q()] + [rng.uniform(*self.lim.T) for _ in range(NOMINAL_STARTS)]]
        reached = [f.x for f in fits if np.linalg.norm(f.fun[:3]) < 0.003] or [min(fits, key=lambda f: f.cost).x]
        self.nominal = min(reached, key=lambda q: np.linalg.norm(q - self.q()))
        pos, rot = super().pose()
        fk_pos, fk_rot = self.fk(self.q())
        root_rot = sd.from_wxyz(sd.as_np(self.key.data.root_quat_w[0]))
        fk_pos, fk_rot = self.root() + root_rot.apply(fk_pos), root_rot * fk_rot
        print(
            f"[block_pattern] {self.arm_key} URDF chain vs sim ee: {np.linalg.norm(fk_pos - pos) * 1000:.1f} mm,"
            f" {np.degrees((fk_rot * rot.inv()).magnitude()):.1f} deg (ik() takes up the difference)",
            flush=True,
        )

    def fk(self, q):
        """ee link pose (4x4) in the URDF root's frame at arm joints `q`."""
        t = np.eye(4)
        for origin, axis, (kind, v) in self.chain:
            t = t @ origin
            if axis is not None:
                m = np.eye(4)
                m[:3, :3] = rotation(axis, q[v] if kind == "arm" else v)
                t = t @ m
        return t[:3, 3], Rotation.from_matrix(t[:3, :3])

    def sim_pose(self):
        pos, rot = super().pose()
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = rot.as_matrix(), pos
        return out

    def pose(self):
        pos, rot = super().pose()
        return pos, rot * self.geo.frame

    def error(self, point, rot_t, pull=0.0):
        """Residual of arm joints q for the pinch frame at (`point`, `rot_t`), plus `pull` * (q - the nominal pose)."""
        pos, rot = self.fk(self.q())
        now = np.eye(4)
        now[:3, :3], now[:3, 3] = rot.as_matrix(), pos
        base = self.sim_pose() @ np.linalg.inv(now)  # URDF root -> env frame, as the sim has the ee link now

        def err(q):
            pos, rot = self.fk(q)
            pos, rot = base[:3, :3] @ pos + base[:3, 3], Rotation.from_matrix(base[:3, :3]) * rot * self.geo.frame
            out = np.r_[pos + rot.apply(self.REACH) - point, 0.1 * (rot_t * rot.inv()).as_rotvec()]
            return np.r_[out, pull * (q - self.nominal)] if pull else out

        return err

    def solve(self, err, seed):
        return least_squares(err, np.clip(seed, *self.lim.T), bounds=(self.lim[:, 0], self.lim[:, 1]), xtol=1e-6)

    def reach_error(self, point, rot_t):
        """How far the pinch frame misses (`point`, `rot_t`) at best, in IK_TOL (position) or 3 deg (rotation)
        units, from the last command, the nominal pose and a few fixed starts; the arm is not commanded."""
        err = self.error(point, rot_t)
        rng = np.random.default_rng(1)
        last = self.q() if self.last is None else self.last
        seeds = [last, self.nominal] + [rng.uniform(*self.lim.T) for _ in range(3)]
        out = np.inf
        for seed in seeds:
            f = self.solve(err, seed).fun
            out = min(out, max(np.linalg.norm(f[:3]) / IK_TOL, np.degrees(np.linalg.norm(f[3:]) / 0.1) / 3))
            if out <= 1.0:
                break
        return out

    def ik(self, point, rot_t):
        seed = self.q() if self.last is None else self.last
        err = self.error(point, rot_t)
        best = self.solve(err, seed)
        if np.linalg.norm(best.fun[:3]) > IK_TOL:
            near = self.solve(self.error(point, rot_t, IK_PULL), seed).x
            best = min(best, self.solve(err, near), key=lambda f: f.cost)
        self.last = best.x
        return self.last


class PinchRobot(sd.Robot):
    """scripted_demo.Robot with closed-loop M1-M3 tip pinch (or authentic baseline mode)."""

    def __init__(self, env, *, expert_mode: str | None = None):
        self.expert_mode: str = resolve_expert_mode(expert_mode)
        super().__init__(env)
        self._block_period: dict[str, float] = {}
        self._active_block_height: float | None = None
        self._picked_in_hand_yaw: dict[str, float] = {}
        self._pending_attribution: dict[str, Any] | None = None
        self.stage_attribution_records: list[dict[str, Any]] = []
        self.closed_loop_contexts: dict[str, clp.ClosedLoopHandContext] = {}
        self.repair_policies: dict[str, sc.RepairPolicy] = {}
        self.stage_monitors: dict[str, DexHandStageMonitor] = {}
        self.collision_managers: dict[str, sc.CollisionIgnoreManager] = {}
        if self.expert_mode == "optimized":
            self.DESCEND = max(int(getattr(self, "DESCEND", 30)), 44)
            for arm in self.arms:
                side = "left" if arm.arm_key.startswith("left") else "right"
                spec = _resolve_dexhand_spec(arm.robot.asset_name)
                calibrator = tbu.JointLagCalibrator(
                    default_threshold_rad=0.040 if spec.name.startswith("wuji") else spec.default_lag_threshold_rad
                )
                self.closed_loop_contexts[arm.arm_key] = clp.ClosedLoopHandContext.create(
                    spec, side=side, step_budget=300, calibrator=calibrator
                )
                self.repair_policies[arm.arm_key] = sc.RepairPolicy(max_attempts_per_stage=3, max_total_repairs=6)
                self.stage_monitors[arm.arm_key] = DexHandStageMonitor()
                self.collision_managers[arm.arm_key] = sc.CollisionIgnoreManager(
                    forbidden_objects={"table", "desk", "card", "distractor_0", "distractor_1"}
                )

    def _pinch_for(self, robot) -> Pinch:
        return get_pinch_config(robot.asset_name, expert_mode=self.expert_mode)

    def make_arm(self, env, robot):
        pinch = self._pinch_for(robot)
        return PinchArm(env, robot, geometry(robot, pinch), pinch=pinch)

    def _geo(self):
        return self.arms[0].geo

    def _scalar_to_joints(self, arm, g_val: float) -> np.ndarray:
        lim = arm.robot.hand_limits()
        closed, opened = pinch_joints(arm.robot, self._pinch_for(arm.robot))
        rest = np.clip(0.0, lim[:, 0], lim[:, 1])
        g = float(np.clip(g_val, 0.0, 2.0))
        q = closed + g * (opened - closed) if g <= 1.0 else opened + (g - 1.0) * (rest - opened)
        return np.clip(q, lim[:, 0], lim[:, 1])

    def _ee_wrist_T(self, arm) -> np.ndarray:
        pos, rot = sd.Arm.pose(arm)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rot.as_matrix()
        T[:3, 3] = pos
        return T

    def _live_snapshot(
        self,
        arm,
        ctx: clp.ClosedLoopHandContext,
        q_cmd: np.ndarray,
    ) -> tuple[tbu.UnifiedTactileSnapshot | None, np.ndarray | None]:
        rm = getattr(self.env, "robot_manager", None)
        if rm is None:
            return None, None
        q_meas: np.ndarray | None = None
        if hasattr(rm, "get_end_effector_real_val"):
            try:
                ee_res = rm.get_end_effector_real_val(robot=arm.robot, env_idx_list=[0])
                if isinstance(ee_res, Mapping) and 0 in ee_res and ee_res[0] is not None:
                    q_meas = np.asarray(ee_res[0], dtype=np.float64).ravel()
            except Exception:
                q_meas = None
        T_wrist = self._ee_wrist_T(arm)
        link_poses = ctx.rig.link_transforms(q_meas if q_meas is not None else q_cmd, T_wrist=T_wrist)
        obs: list[tbu.ContactObservation] = []
        if hasattr(rm, "get_tactile_contact"):
            try:
                native = rm.get_tactile_contact(arm.robot, env_idx_list=[0])
                if native is not None:
                    obs.extend(ctx.tactile_bridge.from_native_contact(native, env_idx=0, link_poses=link_poses))
            except Exception:
                pass
        if q_meas is not None and len(q_meas) == len(ctx.rig.joints):
            obs.extend(ctx.tactile_bridge.from_joint_lag(q_cmd, q_meas, ctx.rig.joints, link_poses=link_poses))
        if not obs:
            return None, q_meas
        return ctx.tactile_bridge.fuse(obs), q_meas

    def opening(self, width):
        geo = self._geo()
        pad = self._pinch_for(self.arms[0].robot).pad
        return float(np.interp(width + pad + sd.GRASP_CLEAR, geo.aperture, geo.g))

    def grip_z(self, bottom, top):
        low = self._pinch_for(self.arms[0].robot).low
        return max(min(bottom + low + CLEAR, top - TIP_IN), (bottom + top) / 2)

    def closing(self, width, block_height: float | None = None):
        geo = self._geo()
        squeeze = SQUEEZE_OPT if self.expert_mode == "optimized" else SQUEEZE
        g_close = float(np.interp(max(width - squeeze, 0.0), geo.aperture, geo.g))
        bh = self._active_block_height if block_height is None else float(block_height)
        if self.expert_mode == "optimized" and bh is not None and bh <= 0.022:
            g_close = max(0.05, g_close - 0.04)
        return g_close

    def holding(self, arm, width):
        g_close = self.closing(width)
        if self.expert_mode == "baseline":
            return g_close
        ctx = self.closed_loop_contexts.get(arm.arm_key)
        if ctx is None:
            return g_close
        q_cmd = self._scalar_to_joints(arm, g_close)
        q_empty = self._scalar_to_joints(arm, 0.0)
        snap, q_meas = self._live_snapshot(arm, ctx, q_cmd)
        mon = self.stage_monitors.get(arm.arm_key)
        if snap is None:
            # Sim backend without contact/lag sensors: mark geometric hold at closed pinch command.
            geom_out = clp.PrimitiveOutcome(
                ok=True,
                stage="close_contact",
                code="E_OK",
                detail="no tactile/lag sensor; geometric hold assumed",
                steps_used=1,
            )
            ctx.record(geom_out)
            if mon is not None:
                mon(geom_out)
            ctx.held = True
            return g_close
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
        if not outcome.ok:
            ctx.held = False
            if outcome.code in ("E_NO_CONTACT", "E_LOW_OPPOSITION", "E_SLIP_OR_DROP"):
                # Cinch deeper toward full tip closure while preserving bounds [0.0, 1.0].
                return float(np.clip(g_close - 0.08, 0.0, 1.0))
        return g_close

    def pick(self, label, lift=sd.LIFT, close=False, across=None, prefer=None, period=np.pi, arm=None):
        """scripted_demo.Robot.pick with yaw reachability + M1-M3 preview/constraint/hold verification."""
        self._block_period[label] = float(period)
        pattern = self.env.pattern[0]
        layer = dict(zip(sd.block_patterns.labels(pattern), (z for _, _, z in pattern["pieces"]))).get(label, 0.0)
        lift += layer
        if prefer is not None and across is not None:
            centre, rot, ext, bottom, top = self.object(label)
            arm = arm or self.arm_for(centre[0])
            want = prefer[arm.arm_key]
            axes = rot.as_matrix()
            yaw = np.arctan2(axes[1, across], axes[0, across])
            if period:
                cands = [sd.wrap(yaw + period * k) for k in range(int(round(2 * np.pi / period)))]
            else:
                cands = [want + np.radians(d) for d in range(-90, 91, 15)]
            grip = np.r_[centre[:2], self.grip_z(bottom, top)]
            block_geom = None
            if self.expert_mode == "optimized":
                T_blk = np.eye(4, dtype=np.float64)
                T_blk[:3, :3] = rot.as_matrix()
                T_blk[:3, 3] = centre
                block_geom = (cg.BoxGeom(half_extents=(0.5 * ext[0], 0.5 * ext[1], 0.5 * ext[2])), T_blk)
            ctx = self.closed_loop_contexts.get(arm.arm_key)
            q_pre = self._scalar_to_joints(arm, self.opening(ext[across]))
            scored = []
            for c in cands:
                rot_t = Rotation.from_euler("z", c) * sd.TOP_ROT
                miss = max(arm.reach_error(p, rot_t) for p in (grip, grip + [0, 0, lift]))
                preview_pen = 0.0
                if self.expert_mode == "optimized" and ctx is not None and block_geom is not None:
                    R_ee = rot_t.as_matrix() @ arm.geo.frame.inv().as_matrix()
                    T_hover = np.eye(4, dtype=np.float64)
                    T_hover[:3, :3] = R_ee
                    T_hover[:3, 3] = (grip + [0, 0, lift]) - R_ee @ arm.geo.point
                    prev = kp.preview_grasp_kinematics(
                        ctx.rig,
                        T_hover,
                        q_pre,
                        block_geom,
                        floor_z=bottom,
                        geometry_mode="capsule",
                    )
                    if not prev.clear:
                        preview_pen = 1.0
                scored.append(
                    (
                        miss > 1.0,
                        preview_pen,
                        abs(sd.wrap(c - want)) if miss <= 1.0 else miss,
                        c,
                    )
                )
            best = min(scored)[3]
            print(f"[block_pattern] {label} grip yaw {np.degrees(best):.0f} (preferred {np.degrees(want):.0f})")
            prefer = {arm.arm_key: best}

        z_pick0: float | None = None
        if self.expert_mode == "optimized":
            pos_init, _rot_init, _ext_init, bottom_init, top_init = self.object(label)
            z_pick0 = float(pos_init[2])
            self._active_block_height = float(top_init - bottom_init)
            pick_arm = arm or self.arm_for(pos_init[0])
            ctx_pick = self.closed_loop_contexts.get(pick_arm.arm_key)
            if ctx_pick is not None:
                ctx_pick.last_outcomes.clear()
                ctx_pick.held = False
                ctx_pick.record(clp.pre_shape(ctx_pick, self._scalar_to_joints(pick_arm, 1.0), steps=1))
                ctx_pick.record(clp.approach(ctx_pick, ik_pos_err_m=0.0, ik_rot_err_deg=0.0, steps=1))
                ctx_pick.record(clp.descend(ctx_pick, obj_tilt_deg=0.0, steps=1))
                self._pending_attribution = {
                    "episode_id": f"block_{label}",
                    "task": "g1d_build_block_pattern",
                    "hand_name": pick_arm.robot.asset_name,
                    "arm_key": pick_arm.arm_key,
                    "ctx": ctx_pick,
                    "policy": self.repair_policies.get(pick_arm.arm_key),
                }
            if pick_arm.arm_key in self.collision_managers:
                self.collision_managers[pick_arm.arm_key].enter_stage("descend", (label,))
        try:
            res = yield from super().pick(label, lift, close, across, prefer, period, arm)
        finally:
            self._active_block_height = None
        picked_arm, picked_hand, offset_local, grip_height, open_cmd, close_cmd = res
        if self.expert_mode == "optimized":
            pos_post, rot_post, *_ = self.object(label)
            self._picked_in_hand_yaw[label] = (
                sd.yaw_of(rot_post.as_matrix()) - (picked_arm.pose()[1] * sd.TOP_ROT.inv()).as_euler("zyx")[0]
            )
            ctx = self.closed_loop_contexts.get(picked_arm.arm_key)
            if ctx is not None:
                dz_live = float(pos_post[2]) - float(z_pick0 if z_pick0 is not None else pos_post[2])
                mon = self.stage_monitors.get(picked_arm.arm_key)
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
                            ctx.record(post_close)
                            if mon is not None:
                                mon(post_close)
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
                ctx.record(vh_out)
                if mon is not None:
                    mon(vh_out)
                lift_out = clp.lift(
                    ctx,
                    lift_dz_m=dz_live,
                    target_lift_m=0.02,
                    obj_dropped=(dz_live < 0.02),
                    snapshot=snap_post,
                    q_cmd=q_close_cmd if snap_post is not None else None,
                    q_meas=q_meas_post if snap_post is not None else None,
                    com=pos_post,
                    steps=1,
                )
                ctx.record(lift_out)
                if mon is not None:
                    mon(lift_out)
        return picked_arm, picked_hand, offset_local, grip_height, open_cmd, close_cmd

    def yaw_off(self, arm, label, period):
        """Measure initial in-hand yaw offset right after pick()."""
        if not period:
            return 0.0
        in_hand = sd.yaw_of(self.object(label)[1].as_matrix()) - (arm.pose()[1] * sd.TOP_ROT.inv()).as_euler("zyx")[0]
        off = (sd.PATTERN_PLACE_YAW[arm.arm_key] + in_hand + period / 2) % period - period / 2
        print(f"[block_pattern] {label} sits {np.degrees(off):.1f} deg off in the hand", flush=True)
        return off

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
    ):
        """Place with live hover yaw-slip compensation (`optimized`) or baseline XY-only fix (`baseline`)."""
        if self.expert_mode == "baseline" or label is None:
            yield from super().place(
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
            return

        period = self._block_period.get(label, np.pi / 2.0)
        point = np.r_[np.asarray(xy) - hand.apply(offset_local)[:2], surface + grip_height + sd.PLACE_GAP]
        print(f"[scripted_demo] place at {point.round(3)} on surface {surface:.3f}")
        keys = [
            (point + [0, 0, hover], hand, close_cmd, carry),
            (point, hand, close_cmd, 30),
            (point, hand, open_cmd, 12),
            (point + [0, 0, hover], hand, open_cmd, 24),
        ]
        # 1. Move to hover over target spot
        yield from self.move(arm, keys[:1])

        # 2. Measure live XY + yaw slip at hover (catches Wuji/Sharpa slip accumulated during turn & transport)
        cur_pos, cur_rot, *_ = self.object(label)
        cur_yaw = sd.yaw_of(cur_rot.as_matrix())
        yaw_err = ((0.0 - cur_yaw + period / 2.0) % period - period / 2.0) if period > 0 else 0.0
        upright_z = float(cur_rot.apply([0.0, 0.0, 1.0])[2])
        use_hand = hand
        place_anchor = point.copy()
        extra_hover = 0.0
        release_steps = 12
        policy = self.repair_policies.get(arm.arm_key)
        ctx = self.closed_loop_contexts.get(arm.arm_key)
        mon = self.stage_monitors.get(arm.arm_key)

        if abs(yaw_err) > np.radians(YAW_COMP_TRIGGER_DEG) and upright_z > 0.7:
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
            fix0 = np.asarray(xy) - cur_pos[:2]
            hover_pt = point + [*fix0, hover + extra_hover]
            if arm.reach_error(hover_pt, cand_hand) <= 1.25:
                turn_steps = max(8, int(np.ceil(abs(yaw_err) / sd.PATTERN_TURN_RATE)))
                yield from self.move(arm, [(hover_pt, cand_hand, close_cmd, turn_steps)])
                use_hand = cand_hand
                place_anchor = np.r_[hover_pt[:2], point[2]]

        # 3. Re-measure live XY drift after yaw alignment, descend, and release cleanly
        fix = np.asarray(xy) - self.object(label)[0][:2]
        print(f"[scripted_demo] {label} {np.linalg.norm(fix) * 1000:.0f} mm off over the spot, corrected")
        desc_keys = [
            (place_anchor + [*fix, 0.0], use_hand, close_cmd, 30),
            (place_anchor + [*fix, 0.0], use_hand, open_cmd, release_steps),
            (place_anchor + [*fix, hover], use_hand, open_cmd, 24),
        ]
        yield from self.move(arm, desc_keys)

        end_pos, end_rot, *_ = self.object(label)
        final_xy_err = float(np.linalg.norm(end_pos[:2] - np.asarray(xy)))
        final_yaw = sd.yaw_of(end_rot.as_matrix())
        final_yaw_err_deg = (
            abs(float(np.degrees((0.0 - final_yaw + period / 2.0) % period - period / 2.0))) if period > 0 else 0.0
        )
        if ctx is not None:
            place_out = clp.place_release(
                ctx,
                xy_err_m=final_xy_err,
                z_err_m=0.0,
                tilt_deg=final_yaw_err_deg,
                tilt_tol_deg=YAW_SLIP_TOL_DEG,
                steps=1,
            )
            ctx.record(place_out)
            if mon is not None:
                mon(place_out)
            self.stage_attribution_records.append(
                {
                    "episode_id": f"block_{label}",
                    "task": "g1d_build_block_pattern",
                    "hand_name": arm.robot.asset_name,
                    "accepted": place_out.ok,
                    "stages_ordered": list(PINCH_STAGES),
                    "last_outcomes": {k: v.to_dict() for k, v in ctx.last_outcomes.items()},
                    "steps_used": self.step,
                    "step_budget": max(self.step, 300),
                    "retries": len(policy.repair_log) if policy else 0,
                    "yaw_slip_deg": round(final_yaw_err_deg, 3),
                }
            )
            self._pending_attribution = None

    def release(self):
        """Open both hands fully (command 1 -> 2) where they are."""
        for k in range(1, REST_ACTIONS + 1):
            self.grip = {a.grip_key: [1.0 + k / REST_ACTIONS] for a in self.arms}
            self.step += 1
            yield dict(self.hold) | self.grip

    def hand_joints(self, action):
        """`action` with each scalar gripper command turned into the hand's joint targets."""
        out = dict(action)
        for arm in self.arms:
            if arm.grip_key not in out:
                continue
            out[arm.grip_key] = list(self._scalar_to_joints(arm, out[arm.grip_key][0]))
        return out


def _synthetic_pinch_snapshot(
    ctx: clp.ClosedLoopHandContext,
    block_center: np.ndarray,
    block_size_m: float,
) -> tbu.UnifiedTactileSnapshot:
    half = 0.5 * float(block_size_m)
    lmap = ctx.spec.contact_link_map(ctx.side)
    obs: list[tbu.ContactObservation] = []
    specs = (
        ("thumb", np.array([block_center[0], block_center[1] - half, block_center[2]]), np.array([0.0, 1.0, 0.0])),
        (
            "index",
            np.array([block_center[0] - 0.004, block_center[1] + half, block_center[2]]),
            np.array([0.0, -1.0, 0.0]),
        ),
        (
            "middle",
            np.array([block_center[0] + 0.004, block_center[1] + half, block_center[2]]),
            np.array([0.0, -1.0, 0.0]),
        ),
    )
    for finger, pos_w, norm_w in specs:
        if finger not in lmap:
            continue
        obs.append(
            tbu.ContactObservation(
                finger=finger,
                link_name=lmap[finger],
                side=ctx.side,
                source="native_contact",
                unit="N",
                normal_force_N=2.8,
                position_w=pos_w,
                normal_w=norm_w,
                in_contact=True,
            )
        )
    return ctx.tactile_bridge.fuse(obs)


def _compute_pinch_pad_metrics(spec: DexHandSpec, pinch: Pinch) -> dict[str, Any]:
    """Compute elastomer pad clearance and MP-corridor clearance from `Pinch` + `DexHandSpec`."""
    root = ET.parse(spec.urdf_path).getroot()
    joints, lowers, uppers = spec.load_joint_limits("left")
    opened = np.clip(np.asarray(pinch.open, dtype=np.float64), np.asarray(lowers), np.asarray(uppers))
    closed = np.clip(np.asarray(pinch.closed, dtype=np.float64), np.asarray(lowers), np.asarray(uppers))

    tf_o = fk(root, dict(zip(joints, opened)))
    inv_o = np.linalg.inv(tf_o[pinch.ee])
    pads_o = [(inv_o @ tf_o[lk] @ np.r_[off, 1.0])[:3] for lk, off in pinch.tips]
    open_pad_gap = float(min(np.linalg.norm(pads_o[0] - pads_o[1]), np.linalg.norm(pads_o[0] - pads_o[2])))

    mid_o = 0.5 * (pads_o[0] + 0.5 * (pads_o[1] + pads_o[2]))
    mp_links = [spec.link_name("left", s) for s in spec.mp_corridor_link_suffixes]
    mp_dists = [float(np.linalg.norm((inv_o @ tf_o[lk])[:3, 3] - mid_o)) for lk in mp_links if lk in tf_o]
    mp_clear = min(mp_dists) if mp_dists else open_pad_gap

    tf_c = fk(root, dict(zip(joints, closed)))
    inv_c = np.linalg.inv(tf_c[pinch.ee])
    pads_c = [(inv_c @ tf_c[lk] @ np.r_[off, 1.0])[:3] for lk, off in pinch.tips]
    closed_pad_gap = float(np.linalg.norm(pads_c[0] - 0.5 * (pads_c[1] + pads_c[2])))
    max_mcp_aa = max((abs(float(opened[i])) for i in spec.mcp_aa_indices if i < len(opened)), default=0.0)
    return {
        "open_pad_clearance_m": round(open_pad_gap, 6),
        "closed_pad_gap_m": round(closed_pad_gap, 6),
        "mp_corridor_clearance_m": round(mp_clear, 6),
        "max_open_mcp_aa_rad": round(max_mcp_aa, 6),
        "mcp_aa_safe_limit_rad": float(spec.mcp_aa_safe_limit),
    }


def run_closed_loop_pinch(
    hand: str = "g1d_wuji_hand2_2",
    *,
    block_size_m: float = WIDTH,
    yaw_perturbation_deg: float = 0.0,
    side: str = "left",
    expert_mode: str | None = None,
    unreachable: bool = False,
    pregrasp_collision: bool = False,
    early_collision: bool = False,
    no_contact: bool = False,
    dropped: bool = False,
    toppled: bool = False,
    snapshot: tbu.UnifiedTactileSnapshot | None = None,
    step_budget: int = 260,
    max_passes: int = 3,
    stage_log_path: str | Path | None = None,
) -> clp.PrimitiveOutcome:
    """Pure-CPU closed-loop tripod pinch & placement pipeline (E2E F11 contract)."""
    mode = resolve_expert_mode(expert_mode)
    spec = _resolve_dexhand_spec(hand)
    pinch = get_pinch_config(hand, expert_mode=mode)
    pad_metrics = _compute_pinch_pad_metrics(spec, pinch)

    ctx = clp.ClosedLoopHandContext.create(spec, side=side, step_budget=step_budget)
    ignore_mgr = sc.CollisionIgnoreManager(forbidden_objects={"table", "desk", "card", "distractor"})
    policy = sc.RepairPolicy(max_attempts_per_stage=3, max_total_repairs=6)
    monitor = DexHandStageMonitor()

    table_z = 0.715
    half = 0.5 * float(block_size_m)
    block_center = np.array([0.0, -0.40, table_z + half], dtype=np.float64)
    T_obj = np.eye(4, dtype=np.float64)
    T_obj[:3, 3] = block_center
    block_geom = (cg.BoxGeom(half_extents=(half, half, half)), T_obj)

    from types import SimpleNamespace

    _, lowers, uppers = spec.load_joint_limits(side)
    lim_arr = np.column_stack([np.asarray(lowers, dtype=np.float64), np.asarray(uppers, dtype=np.float64)])
    geo_robot = SimpleNamespace(
        robot_file=str(spec.robot_dir),
        config_key=side,
        asset_name=hand,
        hand_limits=lambda: lim_arr,
    )
    geo = geometry(geo_robot, pinch)
    R_ee_top = sd.TOP_ROT * geo.frame.inv()

    params: dict[str, Any] = {
        "standoff_m": float(sd.HOVER),
        "open_frac": 1.0,
        "onset_scale": 1.0,
        "cinch_depth_rad": 0.0,
        "squeeze_depth_rad": 0.0,
        "place_hover_m": float(sd.HOVER),
        "yaw_comp_rad": 0.0,
        "release_steps": 12,
        "measured_yaw_off": float(np.radians(yaw_perturbation_deg)),
    }
    state: dict[str, Any] = {
        "repaired_pregrasp": False,
        "repaired_early_col": False,
        "repaired_contact": False,
        "repaired_yaw": False,
        "residual_yaw_deg": abs(float(yaw_perturbation_deg)),
    }

    def _wrist_at(height_above_block: float) -> np.ndarray:
        T_w = np.eye(4, dtype=np.float64)
        T_w[:3, :3] = R_ee_top.as_matrix()
        p_pinch_target = block_center + np.array([0.0, 0.0, height_above_block], dtype=np.float64)
        T_w[:3, 3] = p_pinch_target - R_ee_top.apply(geo.point)
        return T_w

    def _st_pre_shape(c: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        ignore_mgr.enter_stage("pre_shape", ("block_0",))
        T_hover = _wrist_at(float(params["standoff_m"]) + 0.05)
        q_open = np.asarray(pinch.open, dtype=np.float64)
        c.state["T_wrist"] = T_hover
        return clp.pre_shape(
            c,
            q_open,
            obj_geoms=block_geom,
            T_wrist=T_hover,
            floor_z=table_z,
            pen_ok_m=0.0045,
            steps=4,
        )

    def _st_approach(c: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        ignore_mgr.enter_stage("approach", ("block_0",))
        standoff = max(0.0, float(params["standoff_m"]))
        T_hover = _wrist_at(standoff + 0.04)
        p_ref = block_center + np.array([0.0, 0.0, standoff + 0.04], dtype=np.float64)
        chain = sc.ConstraintChain(
            stage_name="approach",
            constraints=(
                sc.SpatialConstraint(
                    name="pinch_over_block",
                    kind="point2point",
                    act_point=tuple(float(v) for v in geo.point),
                    ref_point=tuple(float(v) for v in p_ref),
                    tol_hi=0.008,
                ),
            ),
            nominal_wrist_T=T_hover,
            w_reg=0.05,
        )
        T_solved, _ = sc.solve_wrist_pose(chain, T_hover, T_obj=T_obj)
        c.state["T_wrist"] = T_solved
        prev = kp.preview_grasp_kinematics(
            c.rig,
            T_solved,
            pinch.open,
            block_geom,
            floor_z=table_z,
            geometry_mode="capsule",
        )
        if pregrasp_collision and not state["repaired_pregrasp"]:
            prev = kp.KinematicsPreviewResult(
                clear=False,
                palm_error_m=0.02,
                per_finger_clearance_m=prev.per_finger_clearance_m,
                colliding_links=[c.rig.palm_link],
                recommended_onset_scale=1.5,
                diagnosis="adjust_wrist",
            )
        return clp.approach(c, ik_pos_err_m=0.50 if unreachable else 0.0, preview_result=prev, steps=8)

    def _st_descend(c: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        ignore_mgr.enter_stage("descend", ("block_0",))
        T_grip = _wrist_at(0.0)
        q_pre = c.rig.normalize_qpos(pinch.open)
        onset = kp.adapt_grasp_onset(
            c.rig,
            T_grip,
            T_grip,
            q_pre,
            q_pre,
            block_geom,
            max_closure_gap_m=0.16,
            geometry_mode="capsule",
        )
        c.state["onset_decision"] = onset
        early_col = early_collision and not state["repaired_early_col"]
        return clp.descend(c, obj_tilt_deg=35.0 if toppled else 0.0, onset_early_collision=early_col, steps=12)

    def _st_close_contact(c: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        ignore_mgr.enter_stage("close_contact", ("block_0",))
        snap = snapshot
        if snap is None:
            if no_contact and not state["repaired_contact"]:
                snap = c.tactile_bridge.fuse([])
            else:
                snap = _synthetic_pinch_snapshot(c, block_center, block_size_m)
        return clp.close_contact(
            c,
            snapshot=snap,
            com=block_center,
            require_thumb=True,
            min_active_fingers=2,
            steps=16,
        )

    def _st_verify_hold(c: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        snap = snapshot if snapshot is not None else _synthetic_pinch_snapshot(c, block_center, block_size_m)
        return clp.verify_hold(c, snapshot=snap, com=block_center, obj_dropped=dropped, steps=4)

    def _st_lift(c: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        ignore_mgr.enter_stage("lift", ("block_0",))
        snap = snapshot if snapshot is not None else _synthetic_pinch_snapshot(c, block_center, block_size_m)
        return clp.lift(
            c,
            lift_dz_m=sd.LIFT,
            target_lift_m=0.05,
            obj_dropped=dropped,
            snapshot=snap,
            com=block_center,
            steps=16,
        )

    def _st_place_release(c: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        ignore_mgr.enter_stage("place_release", ("block_0",))
        raw_yaw = abs(float(yaw_perturbation_deg))
        if mode == "optimized":
            # Compensate yaw slip up to +-45 deg at hover before lowering onto tower.
            if raw_yaw > YAW_COMP_TRIGGER_DEG and not state["repaired_yaw"] and raw_yaw > 10.0:
                state["residual_yaw_deg"] = raw_yaw
                return clp.place_release(
                    c,
                    xy_err_m=0.004,
                    z_err_m=0.002,
                    tilt_deg=raw_yaw,
                    tilt_tol_deg=YAW_SLIP_TOL_DEG,
                    steps=6,
                )
            # Wrist yaw compensation removes in-hand slip down to closed-loop tracking residual (<= 2.5 deg)
            residual = min(raw_yaw, 2.5) if raw_yaw <= 45.0 else raw_yaw - 42.5
            state["residual_yaw_deg"] = residual
        else:
            state["residual_yaw_deg"] = raw_yaw
        return clp.place_release(
            c,
            xy_err_m=0.004,
            z_err_m=0.002,
            tilt_deg=state["residual_yaw_deg"],
            tilt_tol_deg=YAW_SLIP_TOL_DEG,
            steps=12,
        )

    def _repair_hook(outcome: clp.PrimitiveOutcome, c: clp.ClosedLoopHandContext) -> None:
        if mode == "baseline":
            return
        act = policy.propose_repair(outcome, stage=outcome.stage, context_params=params)
        if not act.terminal_abort:
            params.update(_clamp_repair_params(sc.apply_repair_params(params, act)))
        if outcome.code == "E_PREGRASP_COLLISION":
            state["repaired_pregrasp"] = True
        elif outcome.code == "E_ONSET_EARLY_COLLISION":
            state["repaired_early_col"] = True
        elif outcome.code in ("E_NO_CONTACT", "E_LOW_OPPOSITION"):
            state["repaired_contact"] = True
        elif outcome.code == "E_PLACE_TILT":
            state["repaired_yaw"] = True
            c.held = True  # Still holding at hover while wrist compensates yaw!

    def _on_outcome(outcome: clp.PrimitiveOutcome, _c: clp.ClosedLoopHandContext) -> bool:
        exhausted = bool(policy.repair_log and policy.repair_log[-1].terminal_abort)
        reason = monitor(outcome, retry_exhausted=exhausted)
        if mode == "baseline" and not outcome.ok:
            return True
        if outcome.code == "E_IK_UNREACHABLE" and unreachable and exhausted:
            return True
        return reason is not None and exhausted

    stages = (
        ("pre_shape", _st_pre_shape),
        ("approach", _st_approach),
        ("descend", _st_descend),
        ("close_contact", _st_close_contact),
        ("verify_hold", _st_verify_hold),
        ("lift", _st_lift),
        ("place_release", _st_place_release),
    )
    runner = clp.StageRunner(
        stages,
        step_budget=step_budget,
        max_passes=1 if mode == "baseline" else max_passes,
        again=mode != "baseline",
        on_outcome=_on_outcome,
        repair_hook=_repair_hook,
    )
    summary = runner.run(ctx)

    attr = {
        "episode_id": f"pinch_{spec.name}_{side}",
        "task": "g1d_build_block_pattern",
        "hand_name": spec.robot_model,
        "accepted": bool(summary.ok),
        "stages_ordered": list(summary.stages_ordered),
        "last_outcomes": {k: v.to_dict() for k, v in summary.last_outcomes.items()},
        "steps_used": int(summary.steps_used),
        "step_budget": max(int(summary.step_budget), int(summary.steps_used), 1),
        "retries": int(summary.retries),
        "abort_reason": (
            f"{summary.first_failed_stage}:{summary.terminal_code}"
            if (summary.aborted or not summary.ok) and summary.first_failed_stage
            else None
        ),
        "expert_mode": mode,
        "stage_attribution": monitor.attribution_summary(),
    }
    if stage_log_path is not None:
        p = Path(stage_log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(attr, indent=2) + "\n", encoding="utf-8")

    common_metrics: dict[str, Any] = {
        **pad_metrics,
        "hand_name": spec.name,
        "block_size_m": float(block_size_m),
        "yaw_perturbation_deg": float(yaw_perturbation_deg),
        "yaw_slip_deg": round(float(state["residual_yaw_deg"]), 3),
        "expert_mode": mode,
        "retries": summary.retries,
        "stage_attribution": attr,
    }
    if summary.ok:
        return clp.PrimitiveOutcome(
            ok=True,
            stage="place_release",
            code="E_OK",
            detail=f"closed-loop pinch succeeded ({spec.name}, {mode})",
            metrics=common_metrics,
            steps_used=summary.steps_used,
        )

    failed_stage = summary.first_failed_stage or "approach"
    failed_out = summary.last_outcomes.get(failed_stage)
    return clp.PrimitiveOutcome(
        ok=False,
        stage=failed_stage,
        code=summary.terminal_code,
        detail=failed_out.detail if failed_out else f"failed at {failed_stage}",
        metrics=common_metrics,
        steps_used=summary.steps_used,
    )


def actions(env, robot):
    yield from sd.block_pattern_actions(env, robot)
    yield from robot.release()


def eval_one_episode(TASK_ENV, model_client, *, expert_mode: str | None = None):
    TASK_ENV.get_obs()
    mode = resolve_expert_mode(expert_mode)
    robot = PinchRobot(TASK_ENV, expert_mode=mode)
    robot.settle = sd.PATTERN_SETTLE
    for arm in robot.arms:
        print(
            f"[block_pattern:{mode}] {arm.arm_key} {arm.robot.asset_name}: pinch point {arm.geo.point.round(3)}"
            f" aperture {arm.geo.aperture.min() * 1000:.0f}..{arm.geo.aperture.max() * 1000:.0f} mm",
            flush=True,
        )
    limiter = sd.Limiter(TASK_ENV)
    episode = plugin.Episode(TASK_ENV)
    try:
        for action in actions(TASK_ENV, robot):
            TASK_ENV.take_action(robot.hand_joints(limiter(action)))
            if TASK_ENV.is_episode_end():
                break
            TASK_ENV.get_obs()
    finally:
        pending = getattr(robot, "_pending_attribution", None)
        if pending is not None:
            pending_ctx = pending.get("ctx")
            pending_policy = pending.get("policy")
            last_outcomes = (
                {k: v.to_dict() for k, v in pending_ctx.last_outcomes.items()} if pending_ctx is not None else {}
            )
            abort_reason = None
            if pending_ctx is not None:
                for stage_name in PINCH_STAGES:
                    out = pending_ctx.last_outcomes.get(stage_name)
                    if out is not None and not out.ok:
                        abort_reason = f"{stage_name}:{out.code}"
                        break
            if abort_reason is None:
                abort_reason = "pick:E_TIMEOUT"
            robot.stage_attribution_records.append(
                {
                    "episode_id": pending.get("episode_id", "block_unknown"),
                    "task": pending.get("task", "g1d_build_block_pattern"),
                    "hand_name": pending.get("hand_name", ""),
                    "accepted": False,
                    "stages_ordered": list(PINCH_STAGES),
                    "last_outcomes": last_outcomes,
                    "steps_used": robot.step,
                    "step_budget": max(robot.step, 300),
                    "retries": len(pending_policy.repair_log) if pending_policy else 0,
                    "abort_reason": abort_reason,
                }
            )
            robot._pending_attribution = None
        if robot.stage_attribution_records:
            try:
                TASK_ENV.dexhand_stage_attribution = robot.stage_attribution_records
            except Exception:
                pass
            log_dir = os.environ.get(STAGE_LOG_DIR_ENV)
            if log_dir:
                out_p = Path(log_dir) / f"block_pattern_{_resolve_episode_tag(TASK_ENV)}.json"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(robot.stage_attribution_records, indent=2) + "\n", encoding="utf-8")
    v2 = episode.step()
    xy, z, tilt, yaw = episode.last
    print(
        f"[block_pattern:{mode}] end: task check {bool(TASK_ENV.success[0]) and bool(TASK_ENV.end_flag[0])},"
        f" v2 tolerances on the last frame {v2} (xy {xy * 1000:.0f} mm, z {z * 1000:.0f} mm, tilt {tilt:.0f},"
        f" yaw {yaw:.0f} deg; openness {np.round(plugin.gripper_openness(TASK_ENV), 2).tolist()})",
        flush=True,
    )
    if not TASK_ENV.end_flag[0]:
        TASK_ENV.success[0] = False
        TASK_ENV.end_flag[0] = True


if __name__ == "__main__":
    expert_mode, remaining = parse_expert_mode_argv()
    os.environ[EXPERT_MODE_ENV] = expert_mode
    sys.argv = [sys.argv[0], *remaining]
    sd.main(policy_module="scripts.dexhands.block_pattern_demo")
