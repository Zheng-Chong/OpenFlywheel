"""Scripted 57D wholebody X-Anything experts (pick / place / put_in / handover) for G1-D with Wuji Hand 2.1 hands.

Action / state space (57D fixed-base wholebody, no mobile base):
    left_arm (7) + left_hand (20) + right_arm (7) + right_hand (20) + waist [yaw, pitch] (2) + lift (1)

Wuji Hand 2.1 joint order (20 DoF per hand, matching `real2sim/robot/g1d_wuji_hand2_1/model_contract.json`):
    0..3:   thumb (cmc_flex, cmc_abd, mcp, ip)
    4..7:   index_finger (mcp_flex, mcp_abd, pip, dip)
    8..11:  middle_finger (mcp_flex, mcp_abd, pip, dip)
    12..15: ring_finger (mcp_flex, mcp_abd, pip, dip)
    16..19: pinky (mcp_flex, mcp_abd, pip, dip)

Grasp primitives (selected automatically from object geometry, or overridden via `primitive=`):
    power_wrap    all-5-finger radius-adapted side wrap (tall cylinders/bottles/cups/boxes)
    tripod_pinch  thumb + index + middle precision side-angled pinch, ring/pinky tucked clear of desk
    lateral       thumb-opposed side-edge pinch angled downward, ring/pinky tucked (flat/elongated objects)

Closure uses thumb-first gentle interpolation gated by native Wuji Hand 2.1 fingertip distal tactile contact forces
(`env.robot_manager.get_tactile_contact`), falling back cleanly to geometric closure if tactile sensors are absent.
All commands pass through `WholeBodyLimiter` so `motion_over_real_limits == 0`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dexhands import (
    cup_grasp_demo as cgd,  # noqa: E402
    humanlike_motion as hm,  # noqa: E402
    pour_beans_sharpa as pbs,  # noqa: E402
    x_anything_sharpa as xas,  # noqa: E402
)
from scripts.g1d import scripted_demo as sd  # noqa: E402
from scripts.objects import handover_anything as ho, place_anything as pa  # noqa: E402

HAND_DIM = 20
THUMB_COUNT = 4
MCP_ABD_INDICES = (5, 9, 13, 17)
RIGHT_JOINT_SIGNS = np.ones(HAND_DIM, dtype=np.float64)

WUJI_HAND = cgd.WUJI
WUJI_CONTRACT_PATH = ROOT / "real2sim" / "robot" / "g1d_wuji_hand2_1" / "model_contract.json"

OPEN_POSE = np.zeros(HAND_DIM, dtype=np.float64)
PRESHAPE_POSE = np.r_[[0.0, -0.83, 0.0, 0.0], [0.0, 0.0, 0.30, 0.20] * 4].astype(np.float64)
R_REF = 0.036  # m reference cylinder radius for adapted_closed_pose

# Active flexion indices for compliant tactile preload (strictly positive = closing direction; never ab/adduction)
_POWER_PRELOAD_IDX = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19)
_PINCH_PRELOAD_IDX = (2, 3, 4, 6, 7, 8, 10, 11)

# Primitive hand-pitch angles (rad): dip fingers slightly so tucked ring+pinky clear desk
TRIPOD_PITCH_RAD = float(np.deg2rad(12.0))
LATERAL_PITCH_RAD = float(np.deg2rad(18.0))

# Tactile contact gating parameters (native distal normal force magnitudes in N)
CONTACT_FORCE_N = 0.35
CONTACT_CAP_N = 6.0
CONTACT_HOLD_STEPS = 2
PRELOAD_DELTA = 0.18

# Approach / lift / carry geometry
SLIDE = 0.055
HOVER = 0.14
LIFT_UP = 0.12
HANDOVER_Y = -0.37
HANDOVER_Z_ABOVE_TABLE = 0.25

# Unobstructed FOV-clear park posture for the idle arm (left arm joint order:
# [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw]).
# Places the wrist ~13 cm behind the torso and ~50 cm to the side, clear of stereo cam_head FOV
# even when the waist pitches forward during grasping or placement.
IDLE_ARM_PARK_Q_LEFT = np.array([0.75, 0.40, 0.80, 0.65, 0.0, 0.0, 0.0], dtype=np.float64)
_RIGHT_ARM_MIRROR_SIGN = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)


def idle_arm_park_q(side: str, arm_limits: np.ndarray | None = None) -> np.ndarray:
    """Return a joint-limit-safe arm joint target that parks the unused hand outside cam_head FOV."""
    q = IDLE_ARM_PARK_Q_LEFT.copy()
    if side == "right":
        q = q * _RIGHT_ARM_MIRROR_SIGN
    if arm_limits is not None:
        lim = np.asarray(arm_limits, dtype=np.float64).reshape(-1, 2)
        lo = lim[: q.size, 0] + float(pbs.JOINT_MARGIN)
        hi = lim[: q.size, 1] - float(pbs.JOINT_MARGIN)
        valid = lo <= hi
        q[: lo.size] = np.where(valid, np.clip(q[: lo.size], lo, hi), q[: lo.size])
    return q


_DEFAULT_LIMITS_CACHE: np.ndarray | None = None


def default_wuji_limits(side: str = "left") -> np.ndarray:
    """Return (20, 2) [lower, upper] joint limits from `real2sim/robot/g1d_wuji_hand2_1/model_contract.json`."""
    global _DEFAULT_LIMITS_CACHE
    if side == "left" and _DEFAULT_LIMITS_CACHE is not None:
        return _DEFAULT_LIMITS_CACHE.copy()
    contract = json.loads(WUJI_CONTRACT_PATH.read_text(encoding="utf-8"))
    hand = contract["hands"][side]
    lim = np.array(
        [[float(hand["limits"][j]["lower"]), float(hand["limits"][j]["upper"])] for j in hand["joints"]],
        dtype=np.float64,
    )
    if side == "left":
        _DEFAULT_LIMITS_CACHE = lim
    return lim.copy()


def clip_wuji_hand(pose: np.ndarray | list[float], limits: np.ndarray | None = None) -> np.ndarray:
    """Clip a 20D Wuji Hand 2.1 command to hardware ∩ human physiological joint limits."""
    from scripts.dexhands import human_limits as _hl

    lim = default_wuji_limits() if limits is None else np.asarray(limits, dtype=np.float64)
    return _hl.clip_hand_human(pose, lim, hand_type="wuji")


def side_grasp(out: float, radius: float, palm_z_shift: float = 0.0) -> tuple[Rotation, np.ndarray]:
    """Wuji Hand 2.1 side-grasp rotation (thumb up, palm toward target, fingers +y) and ee-frame target point."""
    rot, reach = cgd.side_grasp(WUJI_HAND, out, radius)
    if palm_z_shift != 0.0:
        # In l_mount and r_mount, fingers point along -z (mirror in y leaves z unchanged).
        reach = np.asarray(reach, dtype=np.float64) + np.array([0.0, 0.0, float(palm_z_shift)], dtype=np.float64)
    return rot, np.asarray(reach, dtype=np.float64)


def adapted_closed_pose(
    radius: float,
    limits: np.ndarray | None = None,
    extra_mcp: float = 0.0,
    extra_pip: float = 0.0,
    extra_dip: float = 0.0,
    extra_thumb: float = 0.0,
) -> np.ndarray:
    """Radius-adapted 20D Wuji Hand 2.1 closed wrap pose (all 5 fingers, zero inter-finger abduction)."""
    delta = float(np.clip((R_REF - float(radius)) / R_REF, -0.35, 0.65))
    thumb = [
        0.10 + 0.18 * delta + 0.30 * float(extra_thumb),
        -0.83,
        1.15 + 0.35 * delta + float(extra_thumb),
        1.20 + 0.35 * delta + float(extra_thumb),
    ]
    mcp = 1.05 + 0.42 * delta + float(extra_mcp)
    pip = 1.25 + 0.50 * delta + float(extra_pip)
    dip = 0.90 + 0.35 * delta + float(extra_dip)
    pose = np.array(thumb + [mcp, 0.0, pip, dip] * 4, dtype=np.float64)
    return clip_wuji_hand(pose, limits)


def active_finger_mask(primitive: str) -> np.ndarray:
    """Boolean mask over the 20D Wuji Hand 2.1 indicating joints that actively close on the object."""
    mask = np.zeros(HAND_DIM, dtype=bool)
    mask[:THUMB_COUNT] = True
    if primitive == "power_wrap":
        mask[THUMB_COUNT:] = True
    else:
        # tripod_pinch and lateral: index [4..7] + middle [8..11]; ring/pinky stay tucked
        mask[4:12] = True
    return mask


class WujiTactileClosureGate:
    """Monitors 5-finger distal contact forces during gentle closure and locks with a compliant flexion preload."""

    def __init__(
        self,
        primitive: str,
        limits: np.ndarray | None = None,
        contact_force_n: float = CONTACT_FORCE_N,
        contact_cap_n: float = CONTACT_CAP_N,
        hold_steps: int = CONTACT_HOLD_STEPS,
        preload_delta: float = PRELOAD_DELTA,
    ) -> None:
        self.primitive = primitive
        self.limits = default_wuji_limits() if limits is None else np.asarray(limits, dtype=np.float64)
        self.contact_force_n = float(contact_force_n)
        self.contact_cap_n = float(contact_cap_n)
        self.hold_steps = int(hold_steps)
        self.preload_delta = float(preload_delta)
        self.mask = active_finger_mask(primitive)
        self.opp_slice = slice(1, 5) if primitive == "power_wrap" else slice(1, 3)
        self.contact_run = 0
        self.locked = False
        self.locked_pose: np.ndarray | None = None
        self.trigger_reason: str | None = None
        self.peak_force_n = 0.0

    def update(self, forces: np.ndarray | None, current_q: np.ndarray) -> np.ndarray | None:
        """Feed latest 5D fingertip forces (or None) and current 20D hand command; returns locked pose if triggered."""
        if self.locked:
            return self.locked_pose
        if forces is None:
            return None
        f = np.asarray(forces, dtype=np.float64).reshape(5)
        peak = float(np.max(f))
        self.peak_force_n = max(self.peak_force_n, peak)
        thumb_ok = float(f[0]) >= self.contact_force_n
        opp_ok = float(np.max(f[self.opp_slice])) >= self.contact_force_n
        if peak >= self.contact_cap_n:
            self.locked = True
            self.trigger_reason = "force_cap"
            self.locked_pose = clip_wuji_hand(current_q, self.limits)
            return self.locked_pose
        if thumb_ok and opp_ok:
            self.contact_run += 1
        else:
            self.contact_run = 0
        if self.contact_run >= self.hold_steps:
            self.locked = True
            self.trigger_reason = "opposing_contact"
            preloaded = np.asarray(current_q, dtype=np.float64).copy()
            flex_idx = _POWER_PRELOAD_IDX if self.primitive == "power_wrap" else _PINCH_PRELOAD_IDX
            for idx in flex_idx:
                preloaded[idx] += self.preload_delta
            self.locked_pose = clip_wuji_hand(preloaded, self.limits)
            return self.locked_pose
        return None


def primitive_hand_poses(
    primitive: str,
    half_width: float,
    limits: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (open_q, preshape_q, thumb_q, closed_q) 20D Wuji Hand 2.1 targets for `primitive` and `half_width`."""
    r = float(np.clip(half_width, 0.012, 0.045))
    lim = default_wuji_limits() if limits is None else np.asarray(limits, dtype=np.float64)
    open_q = clip_wuji_hand(OPEN_POSE, lim)

    if primitive == "power_wrap":
        pre_q = clip_wuji_hand(PRESHAPE_POSE, lim)
        closed_q = adapted_closed_pose(r, lim, extra_pip=0.14, extra_dip=0.14, extra_thumb=0.10)
        thumb_q = clip_wuji_hand(np.r_[closed_q[:THUMB_COUNT], pre_q[THUMB_COUNT:]], lim)
        return open_q, pre_q, thumb_q, closed_q

    tucked = [1.35, 0.0, 1.65, 1.25]
    if primitive == "tripod_pinch":
        pre_raw = np.r_[
            [0.05, -1.35, 0.10, 0.10],
            [0.10, 0.0, 0.25, 0.15] * 2,
            tucked,
            tucked,
        ]
        base_closed = adapted_closed_pose(r, None, extra_pip=0.20, extra_dip=0.20, extra_thumb=0.14)
        closed_raw = np.r_[base_closed[:12], tucked, tucked]
        pre_q = clip_wuji_hand(pre_raw, lim)
        closed_q = clip_wuji_hand(closed_raw, lim)
        thumb_q = clip_wuji_hand(np.r_[closed_q[:THUMB_COUNT], pre_q[THUMB_COUNT:]], lim)
        return open_q, pre_q, thumb_q, closed_q

    if primitive == "lateral":
        pre_raw = np.r_[
            [0.10, -1.25, 0.20, 0.20],
            [0.25, 0.0, 0.35, 0.20] * 2,
            tucked,
            tucked,
        ]
        base_closed = adapted_closed_pose(
            max(0.014, r - 0.004), None, extra_mcp=0.15, extra_pip=0.24, extra_dip=0.22, extra_thumb=0.18
        )
        closed_raw = np.r_[base_closed[:12], tucked, tucked]
        pre_q = clip_wuji_hand(pre_raw, lim)
        closed_q = clip_wuji_hand(closed_raw, lim)
        thumb_q = clip_wuji_hand(np.r_[closed_q[:THUMB_COUNT], pre_q[THUMB_COUNT:]], lim)
        return open_q, pre_q, thumb_q, closed_q

    raise ValueError(f"Unknown Wuji Hand 2.1 grasp primitive: {primitive!r}")


def primitive_grasp_frame(
    primitive: str,
    out: float,
    half_width: float,
    height: float,
) -> tuple[Rotation, np.ndarray, float]:
    """Return (hand_rot, reach_ee, grip_up) for `primitive` on side `out` (-1 left, +1 right)."""
    r = float(np.clip(half_width, 0.012, 0.045))
    h = float(max(height, 0.024))
    if primitive == "power_wrap":
        rot, reach = side_grasp(out, r)
        hi_grip = max(0.044, min(0.078, h - 0.022))
        grip_up = float(np.clip(0.48 * h, 0.044, hi_grip))
        return rot, reach, grip_up
    if primitive == "tripod_pinch":
        # Shift slightly toward knuckles (+0.015 m along +z in mount frame, i.e., z=-0.090) so compact items
        # sit cleanly inside the thumb + index/middle opposition pocket.
        rot, reach = side_grasp(out, r, palm_z_shift=0.015)
        rot = Rotation.from_euler("x", -TRIPOD_PITCH_RAD) * rot
        grip_up = float(np.clip(0.54 * h, 0.036, max(0.036, h - 0.010)))
        return rot, reach, grip_up
    if primitive == "lateral":
        rot, reach = side_grasp(out, max(0.012, r - 0.004), palm_z_shift=0.018)
        rot = Rotation.from_euler("x", -LATERAL_PITCH_RAD) * rot
        grip_up = float(np.clip(0.58 * h, 0.032, max(0.032, h - 0.008)))
        return rot, reach, grip_up
    raise ValueError(f"Unknown Wuji Hand 2.1 grasp primitive: {primitive!r}")


def resolve_primitive(size: np.ndarray, mass: float | None = None, override: str | None = None) -> str:
    """Select a Wuji Hand 2.1 grasp primitive from object geometry (intercepts low-SR `lateral` -> `tripod_pinch`)."""
    if override is not None:
        return xas.resolve_primitive(size, mass=mass, override=override)
    prim = xas.resolve_primitive(size, mass=mass, override=None)
    return "tripod_pinch" if prim == "lateral" else prim


class _WujiWholeBodySession:
    """Shared 57D Wuji Hand 2.1 wholebody controller for pick / place / put_in / handover experts."""

    def __init__(self, env: Any, reaches: list[np.ndarray]) -> None:
        self.env = env
        self.lm = env.scene_manager.layout_manager
        self.robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
        self.arms = [pbs.HandArm(env, r, reaches[i]) for i, r in enumerate(self.robots)]
        for a in self.arms:
            if a.hand_limits is None:
                side = "left" if a.arm_key.startswith("left") else "right"
                a.hand_limits = default_wuji_limits(side)
        self.by_side = {("left" if a.arm_key.startswith("left") else "right"): i for i, a in enumerate(self.arms)}
        body_rb = next(r for r in self.robots if hasattr(r, "body_dims"))
        body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
        self.waist0 = np.asarray(body0["waist_joint_state"], dtype=np.float64)
        self.lift0 = np.asarray(body0["lift_joint_state"], dtype=np.float64).reshape(1)
        self.cur_waist = self.waist0.copy()
        self.cur_lift = self.lift0.copy()
        self.q = {a.arm_key: a.q() for a in self.arms}
        self.h = {a.grip_key: clip_wuji_hand(OPEN_POSE, a.hand_limits) for a in self.arms}
        arm_limits = {
            a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in self.arms
        }
        self.arm_limits = arm_limits
        self.limiter = pbs.WholeBodyLimiter(self.arms, self.q, self.h, self.waist0, self.lift0, arm_limits)

    def emit(
        self,
        q_map: dict[str, np.ndarray] | None = None,
        h_map: dict[str, np.ndarray] | None = None,
        waist: np.ndarray | None = None,
        lift: np.ndarray | None = None,
        loaded: dict[str, bool] | None = None,
    ):
        if q_map:
            for k, v in q_map.items():
                self.q[k] = np.asarray(v, dtype=np.float64).copy()
        if h_map:
            for k, v in h_map.items():
                self.h[k] = np.asarray(v, dtype=np.float64).copy()
        if waist is not None:
            self.cur_waist = np.asarray(waist, dtype=np.float64).copy()
        if lift is not None:
            self.cur_lift = np.asarray(lift, dtype=np.float64).reshape(1).copy()
        raw = {
            **{a.arm_key: self.q[a.arm_key] for a in self.arms},
            **{a.grip_key: self.h[a.grip_key] for a in self.arms},
            "waist_joint_state": self.cur_waist.tolist(),
            "lift_joint_state": self.cur_lift.tolist(),
        }
        yield from self.limiter.step(raw, loaded=loaded)

    def move_arm(
        self,
        idx: int,
        target_pos: np.ndarray,
        target_rot: Rotation,
        hand_q: np.ndarray | None = None,
        waist: np.ndarray | None = None,
        lift: np.ndarray | None = None,
        steps: int | None = None,
        loaded: bool = False,
    ):
        arm = self.arms[idx]
        p0, r0 = arm.grasp_point(), arm.pose()[1]
        p1 = np.asarray(target_pos, dtype=np.float64)
        n = pbs.carry_steps(p0, p1) if steps is None else max(1, int(steps))
        h0 = self.h[arm.grip_key].copy()
        h1 = h0 if hand_q is None else np.asarray(hand_q, dtype=np.float64)
        w0 = self.cur_waist.copy()
        w1 = w0 if waist is None else np.asarray(waist, dtype=np.float64)
        l0 = self.cur_lift.copy()
        l1 = l0 if lift is None else np.asarray(lift, dtype=np.float64).reshape(1)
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

    def reach_to_grasp(
        self,
        idx: int,
        hover: np.ndarray,
        pre: np.ndarray,
        grip: np.ndarray,
        target_rot: Rotation,
        q_pre: np.ndarray,
        q_target: np.ndarray,
        q_open: np.ndarray,
        style: hm.MotionStyle,
        *,
        steps: int | None = None,
        idle_idx: int | None = None,
    ):
        """One continuous hover -> pre-grasp -> grip reach with coupled grip aperture and concurrent idle-arm park.

        The wrist orientation and the hand preshape are both complete when the final straight slide starts, so
        the slide itself is identical to the legacy pre -> grip segment.
        """
        arm = self.arms[idx]
        p0, r0 = arm.grasp_point(), arm.pose()[1]
        path = hm.grasp_reach_path(p0, hover, pre, grip, style)
        n = hm.reach_steps(path.length, style) if steps is None else max(1, int(steps))
        s_law = hm.reach_time_law(n, style.peak_frac)
        i_slide = int(np.searchsorted(s_law, path.slide_start - 1e-9))
        tau_end = max(1, min(n, i_slide + 1)) / n
        aperture = hm.aperture_profile(self.h[arm.grip_key], q_pre, q_target, q_open, style)
        rotvec = (target_rot * r0.inv()).as_rotvec()

        idle_key = q_idle0 = q_idle1 = None
        if idle_idx is not None and idle_idx != idx and 0 <= int(idle_idx) < len(self.arms):
            idle_arm = self.arms[int(idle_idx)]
            side = "left" if "left" in idle_arm.arm_key else "right"
            q1 = idle_arm_park_q(side, self.arm_limits.get(idle_arm.arm_key))
            if float(np.max(np.abs(q1 - self.q[idle_arm.arm_key]))) > 0.04:
                idle_key, q_idle0, q_idle1 = idle_arm.arm_key, self.q[idle_arm.arm_key].copy(), q1

        for i, s in enumerate(s_law, start=1):
            t = i / n
            u_rot = float(np.clip(s / max(path.slide_start, 1e-6), 0.0, 1.0))
            rt = Rotation.from_rotvec(rotvec * u_rot) * r0
            q_map = {arm.arm_key: arm.ik(path.point(s), rt, smooth=True)}
            if idle_key is not None:
                q_map[idle_key] = q_idle0 + (q_idle1 - q_idle0) * hm.window(t, 0.0, 0.6)
            yield from self.emit(
                q_map=q_map,
                h_map={arm.grip_key: aperture(t / tau_end)},
                loaded={arm.arm_key: False},
            )

    def close_with_tactile_gate(
        self,
        idx: int,
        primitive: str,
        pre_q: np.ndarray,
        thumb_q: np.ndarray,
        closed_q: np.ndarray,
        thumb_steps: int = 12,
        finger_steps: int = 26,
    ):
        """Thumb-first gentle closure gated by Wuji Hand 2.1 fingertip distal tactile contact."""
        arm = self.arms[idx]
        robot = self.robots[idx]
        gate = WujiTactileClosureGate(primitive, limits=arm.hand_limits)
        stage2_start = np.asarray(thumb_q, dtype=np.float64).copy()
        stage2_end = np.asarray(closed_q, dtype=np.float64).copy()
        for h_t in pbs.interp_hand(pre_q, thumb_q, thumb_steps):
            forces = xas.read_fingertip_forces(self.env, robot)
            locked = gate.update(forces, h_t)
            if locked is not None:
                if gate.trigger_reason == "opposing_contact":
                    yield from self.emit(h_map={arm.grip_key: locked}, loaded={arm.arm_key: True})
                    return gate
                stage2_start = np.asarray(h_t, dtype=np.float64).copy()
                stage2_end[:THUMB_COUNT] = stage2_start[:THUMB_COUNT]
                gate = WujiTactileClosureGate(primitive, limits=arm.hand_limits)
                yield from self.emit(h_map={arm.grip_key: stage2_start}, loaded={arm.arm_key: True})
                break
            yield from self.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
        for h_t in pbs.interp_hand(stage2_start, stage2_end, finger_steps):
            forces = xas.read_fingertip_forces(self.env, robot)
            locked = gate.update(forces, h_t)
            if locked is not None:
                yield from self.emit(h_map={arm.grip_key: locked}, loaded={arm.arm_key: True})
                return gate
            yield from self.emit(h_map={arm.grip_key: h_t}, loaded={arm.arm_key: True})
        return gate

    def hold_steps(
        self,
        n: int,
        waist: np.ndarray | None = None,
        lift: np.ndarray | None = None,
        loaded: dict[str, bool] | None = None,
    ):
        w0, l0 = self.cur_waist.copy(), self.cur_lift.copy()
        w1 = w0 if waist is None else np.asarray(waist, dtype=np.float64)
        l1 = l0 if lift is None else np.asarray(lift, dtype=np.float64).reshape(1)
        steps = max(1, int(n))
        for i in range(1, steps + 1):
            u = pbs.smoothstep(i / steps)
            yield from self.emit(waist=w0 + (w1 - w0) * u, lift=l0 + (l1 - l0) * u, loaded=loaded)

    def park_arm(
        self,
        idx: int,
        *,
        hand_q: np.ndarray | None = None,
        steps: int = 32,
        loaded: dict[str, bool] | None = None,
    ):
        """Smoothly move an unused arm in joint space to its FOV-clear park posture."""
        arm = self.arms[idx]
        side = "left" if "left" in arm.arm_key else "right"
        q0 = self.q[arm.arm_key].copy()
        q1 = idle_arm_park_q(side, self.arm_limits.get(arm.arm_key))
        dq = float(np.max(np.abs(q1 - q0)))
        h0 = self.h[arm.grip_key].copy()
        h1 = h0 if hand_q is None else np.asarray(hand_q, dtype=np.float64)
        dh = float(np.max(np.abs(h1 - h0)))
        if dq <= 0.04 and dh <= 0.04:
            return
        n = max(int(steps), int(np.ceil(dq / 0.045)), 12)
        for i in range(1, n + 1):
            u = pbs.smoothstep(i / n)
            yield from self.emit(
                q_map={arm.arm_key: q0 + (q1 - q0) * u},
                h_map={arm.grip_key: h0 + (h1 - h0) * u},
                loaded=loaded,
            )


def _select_obstacle_free_approach(
    env: Any,
    grip: np.ndarray,
    hand_rot: Rotation,
    reach: np.ndarray,
    palm_in: np.ndarray,
    slide: float = SLIDE,
) -> tuple[Rotation, np.ndarray, float]:
    """Select an obstacle-free yaw-rotated side approach `(hand_rot, palm_in, slide)` against scene AABBs."""
    from scripts.g1d import affordance_dexhand as dex_plan

    obstacles = dex_plan._collect_scene_obstacles(env, exclude_label="target")
    if not obstacles:
        return hand_rot, palm_in, slide

    for sl in (slide, 0.035, 0.022):
        for deg in (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0):
            rz = Rotation.from_euler("z", np.deg2rad(deg))
            rot_c = rz * hand_rot
            pin_c = rz.apply(palm_in)
            w_grip = grip - rot_c.apply(reach)
            w_start = w_grip - sl * pin_c
            w_mid = w_grip - 0.5 * sl * pin_c
            # Check mount, palm midpoint, and pre-grasp corridor points
            test_pts = [
                w_grip,
                w_start,
                w_mid,
                grip - sl * pin_c,
                0.5 * (w_grip + grip),
                0.5 * (w_start + grip - sl * pin_c),
            ]
            if not dex_plan._collides_obstacles(test_pts, obstacles, margin=0.018):
                return rot_c, pin_c, sl
    return hand_rot, palm_in, 0.025


def _grasp_plan(env: Any, side: str | None = None, primitive: str | None = None) -> dict[str, Any]:
    """Compute active side, primitive, half_width, obstacle-aware hand frame, grip point, and table_z."""
    centre, rot, ext, bottom, mass = xas._target_geometry(env)
    prim = resolve_primitive(ext, mass=mass, override=primitive)
    rmat = rot.as_matrix()
    hx = 0.5 * (abs(rmat[0, 0]) * float(ext[0]) + abs(rmat[0, 1]) * float(ext[1]) + abs(rmat[0, 2]) * float(ext[2]))
    half_width = float(np.clip(hx, 0.012, 0.045))
    if side is None:
        side = "left" if float(centre[0]) <= 0.0 else "right"
    out = -1.0 if side == "left" else 1.0
    hand_rot, reach, grip_up = primitive_grasp_frame(prim, out, half_width, float(ext[2]))
    grip = np.array([float(centre[0]), float(centre[1]), bottom + grip_up], dtype=np.float64)
    palm_in = np.array([-out, 0.0, 0.0], dtype=np.float64)
    hand_rot, palm_in, slide_dist = _select_obstacle_free_approach(env, grip, hand_rot, reach, palm_in, SLIDE)
    selected_local = rot.inv().apply(grip - centre)
    return dict(
        centre=centre,
        rot=rot,
        ext=ext,
        bottom=bottom,
        mass=mass,
        primitive=prim,
        half_width=half_width,
        side=side,
        out=out,
        hand_rot=hand_rot,
        reach=reach,
        grip_up=grip_up,
        grip=grip,
        palm_in=palm_in,
        slide=slide_dist,
        selected_grasp_local=selected_local,
    )


def _populate_info(
    info_out: dict[str, Any] | None,
    plan: dict[str, Any],
    gate: WujiTactileClosureGate | None = None,
) -> None:
    if info_out is None:
        return
    info_out.update(
        {
            "grasp_source": "wuji_geometric",
            "grasp_type": plan["primitive"],
            "hand_side": plan["side"],
            "selected_grasp_local": plan["selected_grasp_local"].tolist(),
        }
    )
    if gate is not None:
        info_out["tactile_trigger"] = gate.trigger_reason
        info_out["peak_force_n"] = float(gate.peak_force_n)


def _center_biased_receptacle_target(env: Any, kind: str, grip_up: float) -> tuple[np.ndarray, float, float]:
    """Compute world placement (x, y, z), safe hover_z above receptacle, and receptacle base z (center-biased)."""
    lm = env.scene_manager.layout_manager
    entries = env.entries(0)
    rec_geom = entries[pa.LABEL]["receptacle"]
    pos, quat = lm.get_instance_pose(0, label=pa.LABEL)
    pos = sd.as_np(pos)
    rot = sd.from_wxyz(sd.as_np(quat))
    center_local = np.array([float(rec_geom["region"]["center"][0]), float(rec_geom["region"]["center"][1]), 0.0])
    xy = (pos + rot.apply(center_local))[:2]
    floor_z = float(pos[2] + rec_geom["floor"])
    rim_z = float(pos[2] + rec_geom["rim"])
    top_z = float(pos[2] + rec_geom["top"])
    base_z = float(pos[2] + rec_geom.get("bottom", 0.0))
    if kind == "container":
        place_z = rim_z + max(0.036, grip_up + 0.012)
    else:
        place_z = max(floor_z + grip_up + 0.012, rim_z + 0.030)
    hover_z = max(top_z + 0.12, place_z + 0.10)
    return np.array([float(xy[0]), float(xy[1]), place_z], dtype=np.float64), float(hover_z), base_z


def _lift_with_ceiling_protection(
    sess: _WujiWholeBodySession,
    idx: int,
    hand_rot: Rotation,
    waist_target: np.ndarray,
    lift_grasp: np.ndarray,
    lift_delta: float = LIFT_UP,
    hold_n: int = 36,
):
    """Raise via lift column first; if column hits ceiling or physically jams, finish remaining lift via arm IK."""
    arm = sess.arms[idx]
    z_before = float(arm.grasp_point()[2])
    cur_lift = float(sess.cur_lift[0])
    desired_lift = float(lift_grasp[0]) + float(lift_delta)
    clamped_lift = float(np.clip(desired_lift, pbs.LIFT_LIMITS[0, 0], pbs.LIFT_LIMITS[0, 1]))
    col_dz = max(0.0, clamped_lift - cur_lift)
    residual_z = max(0.0, desired_lift - clamped_lift)
    steps_col = max(int(hold_n), int(np.ceil(max(col_dz, 0.01) / 0.0024)))
    yield from sess.hold_steps(
        steps_col,
        waist=waist_target,
        lift=np.array([clamped_lift], dtype=np.float64),
        loaded={arm.arm_key: True},
    )
    cur_pt = arm.grasp_point()
    actual_dz = float(cur_pt[2]) - z_before
    rem_z = max(residual_z, float(lift_delta) - max(0.0, actual_dz))
    if rem_z > 0.010:
        # Cap single arm-IK fallback lift so we stay well within arm workspace
        arm_dz = float(min(rem_z, float(lift_delta) + 0.02))
        yield from sess.move_arm(
            idx,
            cur_pt + np.array([0.0, 0.0, arm_dz], dtype=np.float64),
            hand_rot,
            steps=max(16, int(np.ceil(arm_dz / 0.0025))),
            loaded=True,
        )


def _toward_body_xy(arm: Any, point: np.ndarray) -> np.ndarray:
    """Unit xy direction from `point` toward the robot root (robot faces +y, so -y when the root is unavailable)."""
    try:
        d = np.asarray(arm.root(), dtype=np.float64)[:2] - np.asarray(point, dtype=np.float64)[:2]
    except AttributeError:
        return np.array([0.0, -1.0], dtype=np.float64)
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-6 else np.array([0.0, -1.0], dtype=np.float64)


def _humanlike_lift(
    sess: _WujiWholeBodySession,
    idx: int,
    hand_rot: Rotation,
    waist_target: np.ndarray,
    lift_grasp: np.ndarray,
    lift_delta: float,
    style: hm.MotionStyle,
    min_steps: int = 24,
):
    """Arm and lift column raise the object together (column takes `style.lift_column_share`), torso unpitching.

    The arm tracks a world-frame hand path (vertical first, then a small pull toward the body), so whatever the
    column does not deliver, including a column at its ceiling or jammed, the arm makes up; any residual height is
    finished by an arm-only move as in `_lift_with_ceiling_protection`.
    """
    arm = sess.arms[idx]
    p0 = np.asarray(arm.grasp_point(), dtype=np.float64)
    l0, w0 = sess.cur_lift.copy(), sess.cur_waist.copy()
    w1 = np.asarray(waist_target, dtype=np.float64)
    col = float(lift_grasp[0]) + float(style.lift_column_share) * float(lift_delta)
    l1 = np.array([float(np.clip(col, pbs.LIFT_LIMITS[0, 0], pbs.LIFT_LIMITS[0, 1]))], dtype=np.float64)
    col_dz = max(0.0, float(l1[0] - l0[0]))
    n = max(int(min_steps), int(np.ceil(col_dz / 0.0024)), int(np.ceil(float(lift_delta) / 0.0035)))
    n = max(1, int(round(n * style.duration_scale)))
    toward = _toward_body_xy(arm, p0)
    for i in range(1, n + 1):
        t = i / n
        u = hm.minimum_jerk(t)
        pt = p0 + hm.lift_offset(t, lift_delta, toward, style.lift_retract)
        yield from sess.emit(
            q_map={arm.arm_key: arm.ik(pt, hand_rot, smooth=True)},
            waist=w0 + (w1 - w0) * u,
            lift=l0 + (l1 - l0) * u,
            loaded={arm.arm_key: True},
        )
    cur_pt = np.asarray(arm.grasp_point(), dtype=np.float64)
    rem_z = float(lift_delta) - (float(cur_pt[2]) - float(p0[2]))
    if rem_z > 0.010:
        arm_dz = float(min(rem_z, float(lift_delta) + 0.02))
        yield from sess.move_arm(
            idx,
            cur_pt + np.array([0.0, 0.0, arm_dz], dtype=np.float64),
            hand_rot,
            steps=max(12, int(np.ceil(arm_dz / 0.0025))),
            loaded=True,
        )


def episode_style(centre: np.ndarray, ext: np.ndarray) -> hm.MotionStyle | None:
    """Per-episode human-like motion style, or None when `OFW_DEXHAND_MOTION=legacy`."""
    if hm.motion_profile() == "legacy":
        return None
    return hm.sample_style(hm.episode_seed(centre, ext))


def _approach_grasp(
    sess: _WujiWholeBodySession,
    idx: int,
    hover: np.ndarray,
    pre: np.ndarray,
    grip: np.ndarray,
    hand_rot: Rotation,
    pre_q: np.ndarray,
    closed_q: np.ndarray,
    style: hm.MotionStyle | None,
):
    if style is None:
        yield from sess.move_arm(idx, hover, hand_rot, hand_q=pre_q, steps=45)
        yield from sess.move_arm(idx, pre, hand_rot, hand_q=pre_q, steps=24)
        yield from sess.move_arm(idx, grip, hand_rot, hand_q=pre_q, steps=26)
        return
    open_q = clip_wuji_hand(OPEN_POSE, sess.arms[idx].hand_limits)
    yield from sess.reach_to_grasp(idx, hover, pre, grip, hand_rot, pre_q, closed_q, open_q, style)


def _lift_object(
    sess: _WujiWholeBodySession,
    idx: int,
    hand_rot: Rotation,
    waist_target: np.ndarray,
    lift_grasp: np.ndarray,
    lift_delta: float,
    hold_n: int,
    style: hm.MotionStyle | None,
):
    if style is None:
        yield from _lift_with_ceiling_protection(sess, idx, hand_rot, waist_target, lift_grasp, lift_delta, hold_n)
    else:
        yield from _humanlike_lift(
            sess, idx, hand_rot, waist_target, lift_grasp, lift_delta, style, min_steps=max(24, int(0.75 * hold_n))
        )


def _preposition_torso(
    sess: _WujiWholeBodySession,
    waist_target: np.ndarray,
    lift_target: np.ndarray,
    idle_idx: int | None = None,
):
    """Settle waist/lift FIRST so arm IK runs on a stationary base, while tucking any idle arm out of FOV."""
    w0, l0 = sess.cur_waist.copy(), sess.cur_lift.copy()
    w1 = np.asarray(waist_target, dtype=np.float64)
    l1 = np.asarray(lift_target, dtype=np.float64).reshape(1)
    dl = float(abs(float(l1[0]) - float(l0[0])))
    dw = float(np.max(np.abs(w1 - w0)))

    q_idle0 = q_idle1 = None
    idle_key = None
    dq_idle = 0.0
    if idle_idx is not None and 0 <= int(idle_idx) < len(sess.arms):
        idle_arm = sess.arms[int(idle_idx)]
        idle_key = idle_arm.arm_key
        idle_side = "left" if "left" in idle_key else "right"
        q_idle0 = sess.q[idle_key].copy()
        arm_lim = getattr(sess, "arm_limits", {}).get(idle_key)
        q_idle1 = idle_arm_park_q(idle_side, arm_lim)
        dq_idle = float(np.max(np.abs(q_idle1 - q_idle0)))

    if dl > 0.003 or dw > 0.01 or dq_idle > 0.04:
        n = max(20, int(np.ceil(dl / 0.0024)), int(np.ceil(dw / 0.011)), int(np.ceil(dq_idle / 0.045)))
        for i in range(1, n + 1):
            u = pbs.smoothstep(i / n)
            q_map = {idle_key: q_idle0 + (q_idle1 - q_idle0) * u} if idle_key is not None else None
            yield from sess.emit(q_map=q_map, waist=w0 + (w1 - w0) * u, lift=l0 + (l1 - l0) * u)


def _reuse_or_create_session(
    env: Any,
    reaches: list[np.ndarray],
    sess: _WujiWholeBodySession | None,
) -> _WujiWholeBodySession:
    """Reuse an existing `_WujiWholeBodySession` (preserving WholeBodyLimiter continuity) or create a new one."""
    if sess is None:
        return _WujiWholeBodySession(env, reaches)
    for arm, reach in zip(sess.arms, reaches):
        arm.REACH = np.asarray(reach, dtype=np.float64)
    return sess


def wuji_pick_anything_actions(
    env: Any,
    primitive: str | None = None,
    info_out: dict[str, Any] | None = None,
    sess: _WujiWholeBodySession | None = None,
):
    """Yield 57D wholebody actions for g1d_pick_anything with Wuji Hand 2.1 hands."""
    plan = _grasp_plan(env, primitive=primitive)
    _populate_info(info_out, plan)
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    reaches = []
    for r in robots:
        side = "left" if "left" in r.arm_name else "right"
        if side == plan["side"]:
            reaches.append(plan["reach"])
        else:
            _, idle_reach = side_grasp(-1.0 if side == "left" else 1.0, R_REF)
            reaches.append(idle_reach)
    sess = _reuse_or_create_session(env, reaches, sess)
    idx = sess.by_side[plan["side"]]
    arm = sess.arms[idx]

    open_q, pre_q, thumb_q, closed_q = primitive_hand_poses(plan["primitive"], plan["half_width"], arm.hand_limits)
    waist_grasp, lift_grasp = xas.compute_wholebody_grasp_pose(plan["bottom"], plan["centre"][:2], sess.waist0)
    waist_lifted = np.array([waist_grasp[0], min(waist_grasp[1], pbs.WAIST_PITCH_POUR)], dtype=np.float64)

    style = episode_style(plan["centre"], plan["ext"])
    start = plan["grip"] - float(plan.get("slide", SLIDE)) * plan["palm_in"]
    idle_idx = sess.by_side.get("right" if plan["side"] == "left" else "left")
    yield from _preposition_torso(sess, waist_grasp, lift_grasp, idle_idx=idle_idx)
    yield from _approach_grasp(
        sess, idx, start + np.array([0.0, 0.0, HOVER]), start, plan["grip"], plan["hand_rot"], pre_q, closed_q, style
    )
    gate = yield from sess.close_with_tactile_gate(idx, plan["primitive"], pre_q, thumb_q, closed_q)
    _populate_info(info_out, plan, gate)
    yield from sess.hold_steps(8 if style is None else 5, loaded={arm.arm_key: True})
    yield from _lift_object(sess, idx, plan["hand_rot"], waist_lifted, lift_grasp, LIFT_UP, 36, style)
    yield from sess.hold_steps(35, loaded={arm.arm_key: True})


def wuji_place_anything_actions(
    env: Any,
    kind: str = "support",
    primitive: str | None = None,
    info_out: dict[str, Any] | None = None,
    sess: _WujiWholeBodySession | None = None,
):
    """Yield 57D wholebody actions for g1d_place_anything (support) or g1d_put_anything_in (container)."""
    from scripts.g1d import affordance_dexhand as dex_plan

    plan = _grasp_plan(env, primitive=primitive)
    _populate_info(info_out, plan)
    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    reaches = []
    for r in robots:
        side = "left" if "left" in r.arm_name else "right"
        if side == plan["side"]:
            reaches.append(plan["reach"])
        else:
            _, idle_reach = side_grasp(-1.0 if side == "left" else 1.0, R_REF)
            reaches.append(idle_reach)
    sess = _reuse_or_create_session(env, reaches, sess)
    idx = sess.by_side[plan["side"]]
    arm = sess.arms[idx]

    open_q, pre_q, thumb_q, closed_q = primitive_hand_poses(plan["primitive"], plan["half_width"], arm.hand_limits)
    waist_grasp, lift_grasp = xas.compute_wholebody_grasp_pose(plan["bottom"], plan["centre"][:2], sess.waist0)
    waist_carry = np.array([sess.waist0[0], min(waist_grasp[1], pbs.WAIST_PITCH_POUR)], dtype=np.float64)

    style = episode_style(plan["centre"], plan["ext"])
    start = plan["grip"] - float(plan.get("slide", SLIDE)) * plan["palm_in"]
    idle_idx = sess.by_side.get("right" if plan["side"] == "left" else "left")
    yield from _preposition_torso(sess, waist_grasp, lift_grasp, idle_idx=idle_idx)
    yield from _approach_grasp(
        sess, idx, start + np.array([0.0, 0.0, HOVER]), start, plan["grip"], plan["hand_rot"], pre_q, closed_q, style
    )
    gate = yield from sess.close_with_tactile_gate(idx, plan["primitive"], pre_q, thumb_q, closed_q)
    _populate_info(info_out, plan, gate)
    yield from sess.hold_steps(8 if style is None else 5, loaded={arm.arm_key: True})
    yield from _lift_object(sess, idx, plan["hand_rot"], waist_carry, lift_grasp, LIFT_UP, 34, style)

    cur_w_pos, cur_w_rot = arm.pose()
    live_pos, _, live_half_h = dex_plan._live_object_half_height(env, plan["ext"])
    yield from dex_plan._carry_place_and_release(
        env,
        sess,
        idx,
        arm,
        cur_w_rot,
        cur_w_pos - live_pos,
        live_half_h,
        kind,
        pre_q,
        open_q,
        False,
        plan["palm_in"],
        hand_side=plan["side"],
        obj_ext=plan["ext"],
        table_z=plan["bottom"],
        start_obj_rot=plan["rot"],
    )


def wuji_put_anything_in_actions(
    env: Any,
    primitive: str | None = None,
    info_out: dict[str, Any] | None = None,
):
    """Yield 57D wholebody actions for g1d_put_anything_in (container)."""
    yield from wuji_place_anything_actions(env, kind="container", primitive=primitive, info_out=info_out)


def wuji_handover_anything_actions(
    env: Any,
    primitive: str | None = None,
    info_out: dict[str, Any] | None = None,
    sess: _WujiWholeBodySession | None = None,
):
    """Yield 57D wholebody bimanual handover actions for g1d_handover_anything with Wuji Hand 2.1 hands."""
    centre, rot, ext, bottom, _mass = xas._target_geometry(env)
    giver_side = ho.hand_of(float(centre[0]))
    taker_side = ho.other(giver_side)
    g_plan = _grasp_plan(env, side=giver_side, primitive=primitive)
    t_plan = _grasp_plan(env, side=taker_side, primitive=g_plan["primitive"])
    ho_plan = xas._handover_plan(centre, rot, ext, bottom, g_plan, t_plan)
    _populate_info(info_out, g_plan)

    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    reaches = [g_plan["reach"] if ("left" in r.arm_name) == (giver_side == "left") else t_plan["reach"] for r in robots]
    sess = _reuse_or_create_session(env, reaches, sess)
    g_idx = sess.by_side[giver_side]
    t_idx = sess.by_side[taker_side]
    g_arm, t_arm = sess.arms[g_idx], sess.arms[t_idx]

    g_open, g_pre, g_thumb, g_closed = primitive_hand_poses(
        g_plan["primitive"], g_plan["half_width"], g_arm.hand_limits
    )
    t_open, t_pre, t_thumb, t_closed = primitive_hand_poses(
        t_plan["primitive"], t_plan["half_width"], t_arm.hand_limits
    )

    waist_grasp, lift_grasp = xas.compute_wholebody_grasp_pose(bottom, ho_plan["g_grip"][:2], sess.waist0)
    waist_ho = np.array([sess.waist0[0], min(waist_grasp[1], pbs.WAIST_PITCH_POUR)], dtype=np.float64)

    style = episode_style(centre, ext)
    g_grip = ho_plan["g_grip"]
    g_start = g_grip - SLIDE * g_plan["palm_in"]
    yield from _preposition_torso(sess, waist_grasp, lift_grasp, idle_idx=t_idx)
    yield from _approach_grasp(
        sess, g_idx, g_start + np.array([0.0, 0.0, HOVER]), g_start, g_grip, g_plan["hand_rot"], g_pre, g_closed, style
    )
    g_gate = yield from sess.close_with_tactile_gate(g_idx, g_plan["primitive"], g_pre, g_thumb, g_closed)
    _populate_info(info_out, g_plan, g_gate)
    yield from sess.hold_steps(8 if style is None else 5, loaded={g_arm.arm_key: True})
    yield from _lift_object(sess, g_idx, g_plan["hand_rot"], waist_ho, lift_grasp, LIFT_UP, 30, style)

    ho_z = max(bottom + HANDOVER_Z_ABOVE_TABLE, float(g_arm.grasp_point()[2]))
    ho_center = np.array([0.0, HANDOVER_Y, ho_z], dtype=np.float64)
    # Enforce >= 75 mm vertical or >= 96 mm horizontal center-to-center separation so Wuji's
    # 77 mm wide palms/fingers maintain > 30 mm inter-hand link clearance (0 clash).
    g_off = ho_plan["g_ho_offset"].copy()
    t_off = ho_plan["t_ho_offset"].copy()
    if ho_plan["mode"] == "vertical":
        t_off[2] = max(float(t_off[2]), 0.078)
    else:
        sep = float(np.linalg.norm(t_off[:2] - g_off[:2]))
        if sep < 0.096:
            half_sep = 0.050
            g_off[0] = g_plan["out"] * half_sep
            t_off[0] = t_plan["out"] * half_sep
    g_ho_pt = ho_center + g_off
    t_ho_pt = ho_center + t_off
    yield from sess.move_arm(g_idx, g_ho_pt, ho_plan["g_ho_rot"], loaded=True)

    t_approach = t_ho_pt - (SLIDE + 0.04) * t_plan["palm_in"]
    yield from sess.move_arm(t_idx, t_approach, t_plan["hand_rot"], hand_q=t_pre, steps=35, loaded=False)
    yield from sess.move_arm(t_idx, t_ho_pt, t_plan["hand_rot"], hand_q=t_pre, steps=24, loaded=False)
    yield from sess.close_with_tactile_gate(t_idx, t_plan["primitive"], t_pre, t_thumb, t_closed)

    yield from sess.hold_steps(12, loaded={g_arm.arm_key: True, t_arm.arm_key: True})

    for h_t in pbs.interp_hand(sess.h[g_arm.grip_key], g_pre, 12):
        yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    for h_t in pbs.interp_hand(g_pre, g_open, 12):
        yield from sess.emit(h_map={g_arm.grip_key: h_t}, loaded={t_arm.arm_key: True})
    g_retreat = g_ho_pt - (SLIDE + 0.07) * g_plan["palm_in"]
    yield from sess.move_arm(g_idx, g_retreat, ho_plan["g_ho_rot"], hand_q=g_open, steps=24, loaded=False)
    yield from sess.park_arm(g_idx, hand_q=g_open, steps=32, loaded={t_arm.arm_key: True})

    place_pt, hover_z, rec_z = _center_biased_receptacle_target(env, "support", ho_plan["taker_grip_up"])
    waist_place, lift_place = xas.compute_wholebody_grasp_pose(rec_z, place_pt[:2], sess.waist0)
    above_rec = np.array([place_pt[0], place_pt[1], hover_z], dtype=np.float64)
    yield from sess.move_arm(t_idx, above_rec, t_plan["hand_rot"], loaded=True)
    yield from sess.move_arm(
        t_idx, place_pt, t_plan["hand_rot"], waist=waist_place, lift=lift_place, steps=36, loaded=True
    )
    yield from sess.hold_steps(8, loaded={t_arm.arm_key: True})
    for h_t in pbs.interp_hand(sess.h[t_arm.grip_key], t_pre, 14):
        yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={t_arm.arm_key: False})
    for h_t in pbs.interp_hand(t_pre, t_open, 14):
        yield from sess.emit(h_map={t_arm.grip_key: h_t}, loaded={t_arm.arm_key: False})
    yield from sess.move_arm(t_idx, above_rec, t_plan["hand_rot"], hand_q=t_open, steps=28, loaded=False)
    yield from sess.hold_steps(35, loaded={t_arm.arm_key: False})


WUJI_DEMOS = {
    "g1d_pick_anything": wuji_pick_anything_actions,
    "g1d_place_anything": wuji_place_anything_actions,
    "g1d_put_anything_in": wuji_put_anything_in_actions,
    "g1d_handover_anything": wuji_handover_anything_actions,
}
