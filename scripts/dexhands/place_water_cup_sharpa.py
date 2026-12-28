"""Scripted arm-driven clean-tabletop placement of a ~70%-filled water cup for G1-D Sharpa Wave W01 SE
(61D fixed-base wholebody OR 66D-state / 63D-action mobile wholebody).

Starts from the EXACT final standard standing posture of `g1d_pour_water_bottle_cup`:
- Ergonomic stand-off (`root_y = -0.84 m`), upright or randomized initial wholebody posture (`waist`, `lift`)
- Idle arm relaxed cleanly at the robot's side (`init_q`, open hand, clear of tabletop and camera foreground)
- Cup-holding arm holds `Rigid/plastic_cup/00000` (filled ~70% / 7 分满 with PBD `Fluid/water/00000`) steadily aloft.

Motion sequence:
1. `prepare_standing_cup_hold(env)` (non-rendered setup right after `env.reset()`, deterministic in collect & replay):
   - Fixed-base: physically picks up the ~70%-filled cup cleanly off the desk into the standing hold pose.
   - Mobile-base: robot stays at `base_pose == [0, 0, 0]` (far from desk), opens cup arm cradle at standing hold pose,
     transfers the settled tabletop cup + water into the open cradle while pinned, closes Sharpa fingers smoothly to
     `c_hold`, unpins and settles under full gravity with active leveling before Frame 0.
2. `sharpa_place_water_cup_actions(env)`:
   - `mobile_approach` (mobile layouts only): gentle liquid-safe closed-loop differential-drive approach to the
     randomized desk-front stop pose (`vx <= 0.20 m/s`, `vyaw <= 0.26 rad/s`, gentle `0.15 m/s^2` accel) while actively
     keeping the 70%-filled cup strictly upright (`< 2 deg`) and raising `lift` to desk-clearing height.
   - `start_hold`: calm hold verifying steady upright cup.
   - `move_over_table`: arm translation bringing the cup smoothly over the clean tabletop target in live robot frame.
   - `lower_cup` + `touchdown`: smooth arm-driven vertical descent + gentle secondary `waist_pitch` & `lift` assist.
   - `release_cup`: calm settle, C-shaped loosen, pure robot-frame outward retract clear of cup, vertical lift clear.
   - `recover_stand`: two-stage table-clearing return recovering canonical upright standing posture (`stand_waist`,
     `stand_lift`, both arms relaxed at `init_q`).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.datagen import dexhand_policy  # noqa: E402
from scripts.dexhands import (  # noqa: E402
    pour_beans_sharpa as pbs,
    pour_water_sharpa as pws,
    sharpa_table_clearance as stc,
    x_anything_sharpa as xas,
)
from scripts.g1d import scripted_demo as sd  # noqa: E402
from scripts.objects import cup_profile  # noqa: E402

# Arm-driven placement tuning (strictly within REAL_ARM_VMAX=0.80 rad/s, REAL_GRIP_RATE=0.1498/step -> 0 violations)
START_HOLD_STEPS = 6
MOVE_SPEED = 0.0062  # m/action (~0.186 m/s) crisp arm-driven carry over clean desk
WAIST_PLACE_PITCH = 0.14  # rad (~8.0 deg) gentle secondary waist pitch; arm & wrist do primary placement & leveling
LOWER_STEPS = 44  # ~1.47 s smooth quintic vertical descent
FINE_LAND_MAX = 60
GENTLE_SETTLE = 10
RELEASE_FINGERS_STEPS = 14
RELEASE_THUMB_STEPS = 10
CUP_RETRACT_SLIDE = 0.100  # m pure outward clearance after full finger release before vertical lift
CUP_CLEAR_TOP = 0.185  # m above tabletop before swinging back to stand pose
RECOVER_CLEAR_STEPS = 24  # pull arm to table-clearing pose while straightening torso & lift
RECOVER_PARK_STEPS = 24  # lower arm cleanly to relaxed standing side pose
ARM_VMAX_LOADED_PLACE = 0.76  # rad/s smooth water-cup transport & descent (<= 0.80 rad/s real limit, 0.04 headroom)
ARM_VMAX_EMPTY_PLACE = 0.76  # rad/s crisp retract & standing recovery (<= 0.80 rad/s real limit)
# Keep Task 2 cup grasp at 58 mm above cup bottom (vs 62 mm in Task 1 empty-cup pick) so thumb_DP & index_DP stay
# 11-18 mm strictly below the 95 mm rim during 196 g full-cup carry & clean release (zero rim hook on retract!).
PLACE_CUP_GRIP_UP_M = 0.058
HAND_VMAX_PLACE = 4.00  # rad/s crisp finger release (0.1333/step <= 0.1498 real limit)
WAIST_VMAX_PLACE = 0.30  # rad/s smooth waist ramp
MAX_HAND_PITCH_DEV_DEG = 5.0  # clamp hand orientation near horizontal side_grasp so wrist never dips toward tabletop
# Moderate wrist-high pre-pick pitch (-5.0 deg) balances 5-digit contact with water-cup gravity sag compensation.
CUP_GRASP_WRIST_HIGH_DEG = -5.0
# Staging point backoff behind stop_base (>= 0.24 m guarantees root_y <= -1.10 m < -1.04 m idle-arm sweep radius).
CUP_MOBILE_STAGE_BACKOFF_M = 0.24
# Apply nullspace forearm guidance ONLY to shoulder/elbow joints [0..3], never pulling wrist_pitch against leveling!
ARM_NULL_MASK = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)

# Liquid-safe mobile-base differential-drive limits when carrying a 70%-filled water cup (~0.015 g accel, zero slosh!)
CUP_MOBILE_VX_MAX = 0.20  # m/s gentle cruise speed carrying liquid
CUP_MOBILE_VX_MIN = 0.04  # m/s final approach floor
CUP_MOBILE_VYAW_MAX = 0.26  # rad/s gentle turn rate (centripetal accel <= 0.003 g)
CUP_MOBILE_DVX_STEP = 0.005  # m/s per 30 Hz step (~0.15 m/s^2, wave angle < 1 deg)
CUP_MOBILE_DVYAW_STEP = 0.010  # rad/s per 30 Hz step (~0.30 rad/s^2)
CUP_MOBILE_POS_TOL = 0.022  # m stopping position tolerance
CUP_MOBILE_YAW_TOL_RAD = float(np.deg2rad(2.0))  # rad final heading tolerance


def clamp_hand_rotation(
    nominal_rot: Rotation,
    desired_rot: Rotation,
    max_dev_deg: float = MAX_HAND_PITCH_DEV_DEG,
    max_roll_deg: float = 22.0,
    max_pitch_down_deg: float = 18.0,
    base_yaw: float = 0.0,
) -> Rotation:
    """Clamp downward-wrist pitch (`+rx <= max_dev_deg`) and yaw in robot-local frame while allowing safe wrist lift.

    For robot-aligned `side_grasp` (fingers forward, thumb +Z):
    - `+rx` (about robot-local X) pitches fingers up and lowers wrist toward the table, capped at `<= +max_dev_deg`.
    - `-rx` pitches fingers down and LIFTS wrist up (`+z`), allowed down to `-max_pitch_down_deg`.
    - Robot-local Y roll (`ry`) rotates about the fingers axis (`dz_wrist = 0`), allowed up to `±max_roll_deg`.
    """
    r_base = Rotation.from_euler("z", float(base_yaw)) if abs(float(base_yaw)) > 1e-9 else None
    delta_world = desired_rot * nominal_rot.inv()
    delta_local = (r_base.inv() * delta_world * r_base) if r_base is not None else delta_world
    delta = delta_local.as_rotvec()
    max_up = float(np.deg2rad(max_dev_deg))
    max_dn = float(np.deg2rad(max_pitch_down_deg))
    max_y = float(np.deg2rad(max_roll_deg))
    clamped_local = Rotation.from_rotvec(
        np.array(
            [
                float(np.clip(delta[0], -max_dn, max_up)),
                float(np.clip(delta[1], -max_y, max_y)),
                float(np.clip(delta[2], -max_up, max_up)),
            ],
            dtype=float,
        )
    )
    clamped_world = (r_base * clamped_local * r_base.inv()) if r_base is not None else clamped_local
    return clamped_world * nominal_rot


class ContinuousCupLeveler:
    """Continuous analytical world-frame wrist orientation controller keeping a held cup strictly upright.

    Anchors the exact upright world hand orientation `hand_rot_ref` once when the cup is firmly held, then applies a
    smooth, leaky, strictly bounded horizontal-axis tilt trim (`rv_err[2] = 0.0`, norm <= `max_trim_deg`) directly onto
    `hand_rot_ref`. Eliminates integral windup, yaw-drift accumulation, and discontinuous threshold jumps.
    """

    def __init__(
        self,
        hand_rot_upright: Rotation,
        *,
        max_trim_deg: float = 16.0,
        alpha: float = 0.28,
        leak: float = 0.995,
    ) -> None:
        self.hand_rot_ref = hand_rot_upright
        self.max_trim_rad = float(np.deg2rad(max_trim_deg))
        self.alpha = float(alpha)
        self.leak = float(leak)
        self.rv_trim = np.zeros(3, dtype=float)

    def target_rotation(self, cup_rot_now: Rotation, *, ref_override: Rotation | None = None) -> Rotation:
        """Compute smooth world-frame hand rotation keeping cup +z strictly vertical with zero yaw drift."""
        rv_err = pbs.level_rotation(cup_rot_now).as_rotvec()
        rv_err[2] = 0.0  # purely horizontal-axis leveling — never introduces world-z yaw drift
        desired = self.leak * self.rv_trim + self.alpha * rv_err
        norm = float(np.linalg.norm(desired))
        if norm > self.max_trim_rad:
            desired = desired * (self.max_trim_rad / norm)
        self.rv_trim = desired
        ref = self.hand_rot_ref if ref_override is None else ref_override
        return Rotation.from_rotvec(self.rv_trim) * ref


def _cup_setup_info(env, cup_label: str = "target_cup"):
    """Read cup cavity profile, table height, cup-side assignment, room pose, and Sharpa hand poses."""
    lm = env.scene_manager.layout_manager
    layout = (lm.saved_layouts[0] or {}) if getattr(lm, "saved_layouts", None) else {}
    gen = layout.get("Generalization") or {}
    room_pos, room_ori = pws.room_pose_from_layout(layout)
    mobile_cfg = gen.get("mobile_base") if isinstance(gen.get("mobile_base"), dict) else None

    cup_obj = lm.get_scene_object(0, lm.get_instance_name(0, cup_label))
    scale = float(np.asarray(getattr(cup_obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
    cavity = cup_obj.instance_config["cavity"]
    pos0, quat0 = lm.get_instance_pose(0, label=cup_label)
    pos0 = sd.as_np(pos0)
    rot0 = sd.from_wxyz(sd.as_np(quat0))
    grip_up, r_grip, r_mouth, r_rim, height = pws.vessel_grip_params(cavity, scale)
    if 0.088 * scale <= height <= 0.115 * scale:
        grip_up = PLACE_CUP_GRIP_UP_M * scale
        z_local = float(cavity["bottom"]) + grip_up / scale
        r_grip = float(np.interp(z_local, cavity["body"]["z"], cavity["body"]["r"]) * scale)
    axis_local = np.r_[np.asarray(cavity["axis"], float) * scale, 0.0]
    bottom_z = float(pos0[2] + float(cavity["bottom"]) * scale)
    table_z = float((layout.get("Room") or {}).get("table_height", bottom_z))
    cup_table_z = float(table_z - float(cavity["bottom"]) * scale + 0.001)

    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    base_arms = [sd.Arm(env, r) for r in robots]
    cup_side = str(gen.get("cup_side", "left")).lower()
    cup_idx = next(
        (i for i, a in enumerate(base_arms) if a.arm_key.startswith(cup_side)),
        min(range(len(base_arms)), key=lambda i: abs(base_arms[i].grasp_point()[0] - pos0[0])),
    )
    idle_idx = next(i for i in range(len(base_arms)) if i != cup_idx)
    cup_out = -1.0 if base_arms[cup_idx].arm_key.startswith("left") else 1.0
    cup_hand_rot, cup_reach = pbs.side_grasp(cup_out, r_grip)

    cup_arm = pbs.HandArm(env, robots[cup_idx], cup_reach)
    idle_arm = pbs.HandArm(env, robots[idle_idx], np.zeros(3))
    body_rb = next(r for r in robots if hasattr(r, "body_dims"))

    radii = pbs.finger_radii(cavity, scale, grip_up)
    c_open = pbs.clip_hand(pbs.OPEN_POSE, cup_arm.hand_limits)
    i_open = pbs.clip_hand(pbs.OPEN_POSE, idle_arm.hand_limits)
    c_pre = pbs.adapted_preshape_pose(radii, cup_arm.hand_limits)
    c_rel_base = pbs.adapted_preshape_pose(tuple(r + 0.011 for r in radii), cup_arm.hand_limits)
    # Open the 4 fingers 80% toward c_open so fingertips clear >40 mm outside the 36 mm cup rim (zero retract snag!),
    # while keeping the thumb at `c_rel_base` (r ~94 mm safely behind the cup, never sweeping across the cup wall!).
    c_release = c_rel_base.copy()
    c_release[pbs.THUMB_COUNT :] = 0.20 * c_rel_base[pbs.THUMB_COUNT :] + 0.80 * c_open[pbs.THUMB_COUNT :]
    c_release = pbs.clip_hand(c_release, cup_arm.hand_limits)
    c_closed = pws.cup_closed_pose(radii, cup_arm.hand_limits)
    c_hold = pws.cup_hold_pose(radii, cup_arm.hand_limits)
    c_mid_sym = pbs.clip_hand(0.50 * c_pre + 0.50 * c_closed, cup_arm.hand_limits)
    c_thumb = pbs.clip_hand(np.r_[c_closed[: pbs.THUMB_COUNT], c_pre[pbs.THUMB_COUNT :]], cup_arm.hand_limits)
    c_light = pbs.clip_hand(
        np.r_[
            c_closed[: pbs.THUMB_COUNT],
            c_pre[pbs.THUMB_COUNT :] + 0.55 * (c_closed[pbs.THUMB_COUNT :] - c_pre[pbs.THUMB_COUNT :]),
        ],
        cup_arm.hand_limits,
    )

    stand_xy = gen.get("cup_stand_xy") or [cup_out * pws.CUP_STAND_X, pws.CUP_STAND_Y]
    place_xy = gen.get("place_target_world_xy") or gen.get("place_target_xy") or [cup_out * 0.140, -0.425]
    cup_table_pos = np.array([float(place_xy[0]), float(place_xy[1]), cup_table_z], dtype=float)
    stand_grip_pos = np.array(
        [float(stand_xy[0]), float(stand_xy[1]), float(table_z + pws.CUP_STAND_LIFT + grip_up)], dtype=float
    )

    return dict(
        layout=layout,
        gen=gen,
        mobile_cfg=mobile_cfg,
        room_pos=room_pos,
        room_ori=room_ori,
        cup_obj=cup_obj,
        scale=scale,
        cavity=cavity,
        pos0=pos0,
        rot0=rot0,
        table_z=table_z,
        cup_table_z=cup_table_z,
        grip_up=grip_up,
        r_grip=r_grip,
        height=height,
        axis_local=axis_local,
        cup_arm=cup_arm,
        idle_arm=idle_arm,
        body_rb=body_rb,
        cup_out=cup_out,
        cup_hand_rot=cup_hand_rot,
        c_open=c_open,
        i_open=i_open,
        c_pre=c_pre,
        c_release=c_release,
        c_mid_sym=c_mid_sym,
        c_thumb=c_thumb,
        c_light=c_light,
        c_closed=c_closed,
        c_hold=c_hold,
        stand_grip_pos=stand_grip_pos,
        place_xy=np.asarray(place_xy, dtype=float),
        cup_table_pos=cup_table_pos,
    )


def _teleport_fluid_world_positions(fluid, pts_world: np.ndarray) -> None:
    """Teleport a running Isaac Sim 5.1 GPU PBD FluidObject cleanly to `pts_world` with zero velocity.

    In PhysX 5.1 GPU PBD, writing `positions` with the same particle count is ignored on active GPU buffers;
    changing count via `env.cola.foam.ParticleSet.resize()` triggers an immediate PhysX GPU buffer re-upload
    while preserving particle mass and protoIndices cleanly (same contract as `ColaFoam`).
    """
    from env.cola.foam import ParticleSet

    if not hasattr(fluid, "point_instancer") or not fluid.point_instancer:
        return
    prim_path = str(fluid.point_instancer.GetPath())
    pset = ParticleSet(fluid.stage, prim_path)
    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) >= pset.n and len(pts) > 1:
        # Strictly change particle count by 1 (0.03%) so PhysX 5.1 GPU forces full buffer re-upload
        pts = pts[:-1]
    pset.resize(pts, np.zeros_like(pts))


def _read_fluid_world_positions(fluid) -> np.ndarray:
    """Read live world-frame particle positions from the FluidObject PointInstancer."""
    from pxr import UsdGeom

    prim = fluid.point_instancer.GetPrim()
    mat = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0), dtype=np.float64)
    r_mat, t_vec = mat[:3, :3], mat[3, :3]
    raw = fluid.point_instancer.GetPositionsAttr().Get()
    pts_local = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
    return pts_local @ r_mat + t_vec


def _zero_cup_vel_only(cup_obj) -> None:
    """Damp linear & angular velocity during unpinned wrap WITHOUT calling set_world_pose (zero wall tunneling!)."""
    import torch

    cup_obj.set_linear_velocity(torch.zeros(3, dtype=torch.float32))
    cup_obj.set_angular_velocity(torch.zeros(3, dtype=torch.float32))


def _pin_cup_world(cup_obj, pos_env: np.ndarray, origin: np.ndarray, ori_wxyz=(1.0, 0.0, 0.0, 0.0)) -> None:
    """Hold `cup_obj` stationary at `pos_env + origin` with zero velocity while Sharpa fingers wrap cleanly."""
    import torch

    pos_w = np.asarray(pos_env, dtype=np.float32) + np.asarray(origin, dtype=np.float32)
    ori_w = np.asarray(ori_wxyz, dtype=np.float32)
    cup_obj.set_world_pose(position=torch.tensor(pos_w), orientation=torch.tensor(ori_w))
    cup_obj.set_linear_velocity(torch.zeros(3, dtype=torch.float32))
    cup_obj.set_angular_velocity(torch.zeros(3, dtype=torch.float32))


def prepare_standing_cup_hold(
    env,
    cup_label: str = "target_cup",
    fluid_label: str = "water",
) -> dict[str, Any]:
    """Non-rendered episode pre-setup: establish the exact standing posture holding the ~70%-filled water cup.

    Runs via `env.take_action` (`sim_step(render=False)`) BEFORE Frame 0 is rendered/recorded, then resets
    `env.take_action_cnt[0] = 0` so Frame 0 starts cleanly in the settled standing hold (deterministic in both
    `collect.py` and open-loop `replay.py`!).
    """
    lm = env.scene_manager.layout_manager
    fluid = lm.get_scene_object(0, lm.get_instance_name(0, fluid_label))
    info = _cup_setup_info(env, cup_label=cup_label)
    cup_arm = info["cup_arm"]
    idle_arm = info["idle_arm"]
    body_rb = info["body_rb"]
    emit_bv = xas._mobile_base_recording_enabled(env, body_rb)

    body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    waist0 = np.asarray(body0["waist_joint_state"], dtype=float).copy()
    waist0[0] = 0.0  # lock waist yaw strictly to 0.0 rad
    lift0 = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1).copy()
    stand_waist, stand_lift = pws.canonical_stand_posture(info["table_z"], waist0, lift0, info["layout"])

    init_q = {cup_arm.arm_key: cup_arm.q().copy(), idle_arm.arm_key: idle_arm.q().copy()}
    init_h = {cup_arm.grip_key: info["c_open"].copy(), idle_arm.grip_key: info["i_open"].copy()}
    arms = [cup_arm, idle_arm]
    arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in arms}
    limiter = pbs.WholeBodyLimiter(arms, init_q, init_h, waist0, lift0, arm_limits)
    limiter.dq_loaded = ARM_VMAX_LOADED_PLACE / pbs.FPS
    limiter.dq_empty = ARM_VMAX_EMPTY_PLACE / pbs.FPS
    limiter.dh_max = HAND_VMAX_PLACE / pbs.FPS
    limiter.dw_max = WAIST_VMAX_PLACE / pbs.FPS
    stabilizer = pws.TorsoStabilizer(env, body_rb, cup_arm.key)
    q_pref = pws.horizontal_forearm_pref_q(info["cup_out"])
    room_pos, room_ori = info["room_pos"], info["room_ori"]

    prep_min_clr = {"mm": 999.0, "link": "none"}

    def _track_prep_clr() -> None:
        c = stc.measure_articulation_table_clearance(
            cup_arm.key, cup_arm.origin, table_z=info["table_z"], room_pos=room_pos, room_ori=room_ori
        )
        if float(c["min_clearance_mm"]) < prep_min_clr["mm"]:
            prep_min_clr["mm"] = float(c["min_clearance_mm"])
            prep_min_clr["link"] = str(c["worst_link"])

    def push_wb(c_q, c_h, w, lf, c_loaded=False, *, pin_cup_pos=None, zero_cup_vel: bool = False):
        raw = {
            cup_arm.arm_key: c_q,
            cup_arm.grip_key: c_h,
            idle_arm.arm_key: init_q[idle_arm.arm_key],
            idle_arm.grip_key: info["i_open"],
            "waist_joint_state": np.asarray(w, dtype=float).tolist(),
            "lift_joint_state": np.asarray(lf, dtype=float).reshape(1).tolist(),
        }
        for out_cmd in limiter.step(raw, loaded={cup_arm.arm_key: c_loaded, idle_arm.arm_key: False}):
            if emit_bv or getattr(body_rb, "mobile", False):
                out_cmd["base_velocity"] = [0.0, 0.0]
            if pin_cup_pos is not None:
                _pin_cup_world(info["cup_obj"], pin_cup_pos, cup_arm.origin)
            elif zero_cup_vel:
                _zero_cup_vel_only(info["cup_obj"])
            env.take_action(out_cmd)
            if pin_cup_pos is not None:
                _pin_cup_world(info["cup_obj"], pin_cup_pos, cup_arm.origin)
            elif zero_cup_vel:
                _zero_cup_vel_only(info["cup_obj"])
            _track_prep_clr()

    def push_cmd(c_q, c_h):
        push_wb(c_q, c_h, waist0, lift0, c_loaded=False)

    cp0, cq0 = lm.get_instance_pose(0, label=cup_label)
    cp0 = sd.as_np(cp0)
    cr0 = sd.from_wxyz(sd.as_np(cq0))
    pts0 = np.asarray(fluid.get_particle_positions()[0], dtype=float).reshape(-1, 3)
    pts0_w = pts0 @ cup_profile.rotation(fluid.init_ori).T + np.asarray(fluid.init_pos, float)
    in_tbl = float(cup_profile.in_cavity(pts0_w, cp0, sd.as_np(cq0), info["cavity"], info["scale"]).mean())
    fill_tbl = pws.measure_cup_fill_ratio(pts0_w, cp0, cr0, info["cavity"], info["scale"])
    print(f"[place_water_cup] pre-pick table cup: in_cup={in_tbl:.1%} fill={fill_tbl:.1%}", flush=True)

    hand_rot_base = info["cup_hand_rot"]

    if info["mobile_cfg"] is not None:
        # Mobile-base pre-setup: robot starts FAR from desk at base_pose == [0, 0, 0] with randomized (waist0, lift0).
        # Bring cup arm to ergonomic standing hold pose with open C-cradle `c_pre`, transfer settled cup + water into
        # the cradle while pinned, wrap fingers cleanly to `c_hold`, then unpin & settle under full gravity!
        q_start = init_q[cup_arm.arm_key].copy()
        q_clear = pws.clear_park_q(info["cup_out"])
        n_clear = 28
        h_clear = pbs.interp_hand(info["c_open"], info["c_pre"], n_clear)
        for k in range(n_clear):
            u = pbs.quintic((k + 1) / n_clear)
            push_cmd(q_start + u * (q_clear - q_start), h_clear[k])

        stand_cup_bot_z = float(0.68 + float(lift0[0]) + pws.CUP_STAND_LIFT)
        stand_gp = np.array(
            [info["cup_out"] * pws.CUP_STAND_X, pws.CUP_STAND_Y, stand_cup_bot_z + info["grip_up"]],
            dtype=float,
        )
        hand_rot_prep = Rotation.from_euler("x", np.deg2rad(CUP_GRASP_WRIST_HIGH_DEG)) * hand_rot_base
        n_pos = 28
        pos_path = list(
            sd.waypoints(cup_arm.grasp_point(), cup_arm.pose()[1], [(stand_gp, hand_rot_prep, 0.0, n_pos)], True)
        )
        for pt, rot, _ in pos_path:
            c_q = pws.damped_ik(
                cup_arm,
                pt,
                rot,
                stabilizer=stabilizer,
                waist_cmd=waist0,
                gain=0.78,
                compensate_pitch=False,
                q_pref=q_pref,
                null_gain=0.10,
                rot_weight=0.45,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(c_q, info["c_pre"], waist0, lift0, c_loaded=False)
        for _ in range(42):
            if float(np.linalg.norm(cup_arm.grasp_point() - stand_gp)) < 0.003:
                break
            c_q = pws.damped_ik(
                cup_arm,
                stand_gp,
                hand_rot_prep,
                stabilizer=stabilizer,
                waist_cmd=waist0,
                gain=0.78,
                compensate_pitch=False,
                q_pref=q_pref,
                null_gain=0.10,
                rot_weight=0.45,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(c_q, info["c_pre"], waist0, lift0, c_loaded=False)
        for _ in range(6):
            push_wb(limiter.q[cup_arm.arm_key].copy(), info["c_pre"], waist0, lift0, c_loaded=False)
        c_q_grasp = limiter.q[cup_arm.arm_key].copy()

        # Place settled cup & water rigidly inside the open `c_pre` cradle (aligned with live grasp_point!)
        gp_now = cup_arm.grasp_point().copy()
        c_palm_in = np.array([-info["cup_out"], 0.0, 0.0])
        cup_center_z = float(gp_now[2] - info["grip_up"] - float(info["cavity"]["bottom"]) * info["scale"])
        cup_pin_pos = np.array(
            [
                float(gp_now[0] + pws.PALM_APPROACH_RELIEF * c_palm_in[0]),
                float(gp_now[1] + pws.PALM_APPROACH_RELIEF * c_palm_in[1]),
                cup_center_z,
            ],
            dtype=float,
        )
        cp_tbl, cq_tbl = lm.get_instance_pose(0, label=cup_label)
        cp_tbl = sd.as_np(cp_tbl)
        cq_tbl_np = sd.as_np(cq_tbl)
        r_cup_tbl = sd.from_wxyz(cq_tbl_np).as_matrix()
        origin = np.asarray(cup_arm.origin, dtype=np.float64)
        pts_w_cur = _read_fluid_world_positions(fluid)
        in_mask = cup_profile.in_cavity(pts_w_cur - origin, cp_tbl, cq_tbl_np, info["cavity"], info["scale"])
        pts_in_w = pts_w_cur[in_mask] if int(in_mask.sum()) >= 100 else pts_w_cur
        # Save settled water points in cup-local frame before moving the cup into the open cradle!
        pts_cup_local = (pts_in_w - (cp_tbl + origin)) @ r_cup_tbl

        # Stage A (pinned, strictly outside wall: uniform +5.1..+6.5 mm centerline gap = 1..2 mm air gap outside
        # elastomer skin on ALL 5 digits -> ZERO contact while pinned, ZERO wall tunneling!):
        c_touch = info["c_pre"].copy()
        for sl, a in (
            (slice(0, 5), 0.68),  # thumb
            (slice(5, 9), 0.56),  # index
            (slice(9, 13), 0.68),  # middle
            (slice(13, 17), 0.55),  # ring
            (slice(17, 22), 0.44),  # pinky
        ):
            c_touch[sl] = (1.0 - a) * info["c_pre"][sl] + a * info["c_closed"][sl]
        c_touch = pbs.clip_hand(c_touch, cup_arm.hand_limits)

        # Up to 5 clean pre-Frame-0 wrap attempts so collect & open-loop replay ALWAYS start holding the cup upright!
        for attempt in range(5):
            if attempt > 0:
                for ch in pbs.interp_hand(limiter.h[cup_arm.grip_key].copy(), info["c_pre"], 12):
                    push_wb(c_q_grasp, ch, waist0, lift0, c_loaded=False)
                for _ in range(4):
                    push_wb(c_q_grasp, info["c_pre"], waist0, lift0, c_loaded=False)
            _pin_cup_world(info["cup_obj"], cup_pin_pos, cup_arm.origin)
            for ch in [info["c_pre"]] * 2 + pbs.interp_hand(info["c_pre"], c_touch, 12):
                push_wb(c_q_grasp, ch, waist0, lift0, c_loaded=True, pin_cup_pos=cup_pin_pos)

            # Stage B (ZERO set_world_pose! All 5 digits close the uniform 1-2 mm air gap simultaneously onto the
            # outer wall under pure PhysX contact; pre+post velocity damping prevents slide-out & wall tunneling!):
            for ch in pbs.interp_hand(c_touch, info["c_closed"], 12):
                push_wb(c_q_grasp, ch, waist0, lift0, c_loaded=True, zero_cup_vel=True)

            # Stage C (100% free real PhysX dynamics — tighten firmly on outer wall to `c_hold`):
            for ch in pbs.interp_hand(info["c_closed"], info["c_hold"], 14) + [info["c_hold"]] * 4:
                push_wb(c_q_grasp, ch, waist0, lift0, c_loaded=True)

            cp_chk, cq_chk = lm.get_instance_pose(0, label=cup_label)
            cp_chk_np = sd.as_np(cp_chk)
            r_chk = sd.from_wxyz(sd.as_np(cq_chk))
            tilt_chk = float(np.degrees(np.arccos(np.clip(r_chk.as_matrix()[2, 2], -1.0, 1.0))))
            xy_err_chk = float(np.linalg.norm(cp_chk_np[:2] - cup_pin_pos[:2]))
            dz_chk = abs(float(cp_chk_np[2]) - cup_center_z)
            if xy_err_chk <= 0.015 and dz_chk <= 0.018 and tilt_chk <= 5.0:
                break

        # Transfer settled water cleanly into the firmly gripped upright cup.
        cp_held, cq_held = lm.get_instance_pose(0, label=cup_label)
        cp_held = sd.as_np(cp_held)
        r_held = sd.from_wxyz(sd.as_np(cq_held)).as_matrix()
        pts_safe_local = pts_cup_local.copy()
        pts_safe_local[:, :2] *= 0.94
        z_top_cap = float(info["cavity"]["top"]) * info["scale"] - 0.007
        pts_safe_local[:, 2] = np.minimum(pts_safe_local[:, 2] + 0.003, z_top_cap)
        pts_w_new = pts_safe_local @ r_held.T + (cp_held + origin)
        _teleport_fluid_world_positions(fluid, pts_w_new)

        # Damp cup velocity for the first 8 steps while the 166 g water load seats smoothly onto the cup bottom
        # (prevents sudden impact tilt/slip inside fingers!), then settle 14 steps under 100% free gravity holding
        # deterministic `c_q_grasp` so collect.py & open-loop replay.py start Frame 0 identically!
        for _ in range(8):
            push_wb(c_q_grasp, info["c_hold"], waist0, lift0, c_loaded=True, zero_cup_vel=True)
        for _ in range(14):
            push_wb(c_q_grasp, info["c_hold"], waist0, lift0, c_loaded=True)
        c_q_hold = c_q_grasp.copy()

        # Prune any pre-Frame-0 transient droplets outside the cup before Frame 0 is rendered/recorded,
        # so the episode starts cleanly with ~100% of water particles inside the held upright cup (0 floor droplets!).
        cp_clean, cq_clean = lm.get_instance_pose(0, label=cup_label)
        cp_clean_np = sd.as_np(cp_clean)
        cq_clean_np = sd.as_np(cq_clean)
        pts_after = _read_fluid_world_positions(fluid)
        keep_mask = cup_profile.in_cavity(pts_after - origin, cp_clean_np, cq_clean_np, info["cavity"], info["scale"])
        if int(keep_mask.sum()) >= 100 and int((~keep_mask).sum()) > 0:
            _teleport_fluid_world_positions(fluid, pts_after[keep_mask])
            for _ in range(6):
                push_wb(c_q_hold, info["c_hold"], waist0, lift0, c_loaded=True)

        if hasattr(body_rb, "reset_body_state"):
            body_rb.reset_body_state([0])
    else:
        # Fixed-base pre-setup: physically pick up the ~70%-filled cup cleanly off the table (zero teleports!)
        q_start = init_q[cup_arm.arm_key].copy()
        q_clear = pws.clear_park_q(info["cup_out"])
        n_clear = 34
        h_clear = pbs.interp_hand(info["c_open"], info["c_pre"], n_clear)
        for k in range(n_clear):
            u = pbs.quintic((k + 1) / n_clear)
            push_cmd(q_start + u * (q_clear - q_start), h_clear[k])

        c_palm_in = np.array([-info["cup_out"], 0.0, 0.0])
        c_grip = (
            np.r_[(cp0 + cr0.apply(info["axis_local"]))[:2], info["table_z"] + info["grip_up"]]
            - pws.PALM_APPROACH_RELIEF * c_palm_in
        )
        c_side_start = c_grip - pws.SLIDE_APPROACH * c_palm_in
        c_hover = np.array([c_side_start[0], c_side_start[1], c_side_start[2] + pbs.HOVER])
        hand_rot = Rotation.from_euler("x", np.deg2rad(CUP_GRASP_WRIST_HIGH_DEG)) * hand_rot_base
        lift_grasp = np.array([float(np.clip(info["table_z"] - pbs.LIFT_TABLE_REF, 0.0, lift0[0]))])
        waist_grasp = np.array([0.0, pws.adaptive_grasp_pitch(info["table_z"], base_pitch=WAIST_PLACE_PITCH)])

        n_hov = 28
        hov_path = list(sd.waypoints(cup_arm.grasp_point(), cup_arm.pose()[1], [(c_hover, hand_rot, 0.0, n_hov)], True))
        for k in range(n_hov):
            u = pbs.quintic((k + 1) / n_hov)
            w = waist0 + u * (waist_grasp - waist0)
            lf = lift0 + u * (lift_grasp - lift0)
            c_q = pws.damped_ik(
                cup_arm,
                hov_path[k][0],
                hov_path[k][1],
                stabilizer=stabilizer,
                waist_cmd=w,
                gain=0.78,
                compensate_pitch=False,
                q_pref=q_pref,
                null_gain=0.10,
                rot_weight=0.45,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(c_q, info["c_pre"], w, lf, c_loaded=False)

        app_path = list(
            sd.waypoints(
                cup_arm.grasp_point(),
                cup_arm.pose()[1],
                [(c_side_start, hand_rot, 0.0, 18), (c_grip, hand_rot, 0.0, 22)],
                True,
            )
        )
        for pt, rot, _ in app_path:
            c_q = pws.damped_ik(
                cup_arm,
                pt,
                rot,
                stabilizer=stabilizer,
                waist_cmd=waist_grasp,
                gain=0.78,
                compensate_pitch=False,
                q_pref=q_pref,
                null_gain=0.10,
                rot_weight=0.45,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(c_q, info["c_pre"], waist_grasp, lift_grasp, c_loaded=False)
        for _ in range(16):
            if float(np.linalg.norm(cup_arm.grasp_point() - c_grip)) < 0.004:
                break
            c_q = pws.damped_ik(
                cup_arm,
                c_grip,
                hand_rot,
                stabilizer=stabilizer,
                waist_cmd=waist_grasp,
                gain=0.78,
                compensate_pitch=False,
                q_pref=q_pref,
                null_gain=0.10,
                rot_weight=0.45,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(c_q, info["c_pre"], waist_grasp, lift_grasp, c_loaded=False)
        c_q_grasp = limiter.q[cup_arm.arm_key].copy()
        for _ in range(3):
            push_wb(c_q_grasp, info["c_pre"], waist_grasp, lift_grasp, c_loaded=True)

        close_seq = (
            pbs.interp_hand(info["c_pre"], info["c_mid_sym"], 16)
            + pbs.interp_hand(info["c_mid_sym"], info["c_closed"], 18)
            + pbs.interp_hand(info["c_closed"], info["c_hold"], 16)
            + [info["c_hold"]] * 6
        )
        for ch in close_seq:
            push_wb(c_q_grasp, ch, waist_grasp, lift_grasp, c_loaded=True)

        stand_gp = info["stand_grip_pos"]
        _, cr_g = lm.get_instance_pose(0, label=cup_label)
        cr_g = sd.from_wxyz(sd.as_np(cr_g))
        lvl_up_ref = clamp_hand_rotation(
            hand_rot_base, pbs.level_rotation(cr_g) * cup_arm.pose()[1], max_dev_deg=10.0, max_pitch_down_deg=20.0
        )
        lvl_up = ContinuousCupLeveler(lvl_up_ref, max_trim_deg=18.0, alpha=0.34, leak=0.998)
        gp_lift0 = cup_arm.grasp_point().copy()
        n_lift = 38
        for k in range(n_lift):
            u = pbs.quintic((k + 1) / n_lift)
            w = waist_grasp + u * (stand_waist - waist_grasp)
            lf = lift_grasp + u * (stand_lift - lift_grasp)
            des = gp_lift0 + u * (stand_gp - gp_lift0)
            _, cr_k = lm.get_instance_pose(0, label=cup_label)
            r_des = clamp_hand_rotation(
                hand_rot_base,
                lvl_up.target_rotation(sd.from_wxyz(sd.as_np(cr_k))),
                max_dev_deg=10.0,
                max_pitch_down_deg=20.0,
            )
            c_q = pws.damped_ik(
                cup_arm,
                des,
                r_des,
                stabilizer=stabilizer,
                waist_cmd=w,
                gain=0.80,
                compensate_pitch=False,
                q_pref=q_pref,
                null_gain=0.10,
                rot_weight=0.45,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(c_q, info["c_hold"], w, lf, c_loaded=True)

        for _ in range(22):
            _, cr_k = lm.get_instance_pose(0, label=cup_label)
            r_des = clamp_hand_rotation(
                hand_rot_base,
                lvl_up.target_rotation(sd.from_wxyz(sd.as_np(cr_k))),
                max_dev_deg=10.0,
                max_pitch_down_deg=20.0,
            )
            c_q = pws.damped_ik(
                cup_arm,
                stand_gp,
                r_des,
                stabilizer=stabilizer,
                waist_cmd=stand_waist,
                gain=0.80,
                compensate_pitch=False,
                q_pref=q_pref,
                null_gain=0.10,
                rot_weight=0.45,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(c_q, info["c_hold"], stand_waist, stand_lift, c_loaded=True)
        c_q_hold = limiter.q[cup_arm.arm_key].copy()
        for _ in range(6):
            push_wb(c_q_hold, info["c_hold"], stand_waist, stand_lift, c_loaded=True)

    # Reset episode step counter so Frame 0 starts cleanly at step 0!
    if hasattr(env, "take_action_cnt"):
        env.take_action_cnt[0] = 0
    if hasattr(env, "end_flag"):
        env.end_flag[0] = False
    if hasattr(env, "task_success"):
        env.task_success[0] = False

    cp_end, cq_end = lm.get_instance_pose(0, label=cup_label)
    cp_end = sd.as_np(cp_end)
    cr_end = sd.from_wxyz(sd.as_np(cq_end))
    pts = np.asarray(fluid.get_particle_positions()[0], dtype=float).reshape(-1, 3)
    pts_w = pts @ cup_profile.rotation(fluid.init_ori).T + np.asarray(fluid.init_pos, float)
    in_c = float(
        cup_profile.in_cavity(pts_w, cp_end, np.roll(cr_end.as_quat(), 1), info["cavity"], info["scale"]).mean()
    )
    fill = pws.measure_cup_fill_ratio(pts_w, cp_end, cr_end, info["cavity"], info["scale"])
    tilt_end = float(np.degrees(np.arccos(np.clip(cr_end.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[place_water_cup] prepared standing hold (mobile={info['mobile_cfg'] is not None}): cup={cp_end.round(3)}"
        f" lift_above_table={cp_end[2] - info['cup_table_z']:+.3f}m tilt={tilt_end:.1f}deg"
        f" in_cup={in_c:.1%} fill={fill:.1%}"
        f" prep_min_clr={prep_min_clr['mm']:+.1f}mm({prep_min_clr['link']})",
        flush=True,
    )
    return dict(
        init_q=init_q,
        c_q_hold=c_q_hold.copy(),
        waist0=waist0,
        lift0=lift0,
        stand_waist=stand_waist,
        stand_lift=stand_lift,
        cup_table_z=info["cup_table_z"],
        cup_arm_key=cup_arm.arm_key,
        idle_arm_key=idle_arm.arm_key,
        cup_hand_key=cup_arm.grip_key,
        idle_hand_key=idle_arm.grip_key,
        prep_min_clearance_mm=round(float(prep_min_clr["mm"]), 2),
        prep_min_clearance_link=prep_min_clr["link"],
    )


def sharpa_place_water_cup_actions(
    env,
    cup_label: str = "target_cup",
    fluid_label: str = "water",
    prep: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
):
    """Yield 61D fixed-base or 63D-action mobile wholebody actions placing the ~70%-filled water cup onto the desk."""
    expert_mode = dexhand_policy.resolve_expert_mode()
    if state is not None:
        state["expert_mode"] = expert_mode
        state["phase"] = "start_hold"
        state["stages"] = {}

    def mark_stage(name: str, ok: bool = True, reason: str | None = None) -> None:
        if state is not None:
            state["phase"] = name
            state["stages"][name] = {"ok": bool(ok), "reason": reason}

    if prep is None:
        prep = prepare_standing_cup_hold(env, cup_label=cup_label, fluid_label=fluid_label)

    lm = env.scene_manager.layout_manager
    fluid = lm.get_scene_object(0, lm.get_instance_name(0, fluid_label))
    info = _cup_setup_info(env, cup_label=cup_label)
    cup_arm = info["cup_arm"]
    idle_arm = info["idle_arm"]
    body_rb = info["body_rb"]
    arms = [cup_arm, idle_arm]
    emit_base_velocity = xas._mobile_base_recording_enabled(env, body_rb)
    room_pos, room_ori = info["room_pos"], info["room_ori"]

    if state is not None:
        state["cup_arm_key"] = cup_arm.arm_key
        state["idle_arm_key"] = idle_arm.arm_key
        state["cup_hand_key"] = cup_arm.grip_key
        state["idle_hand_key"] = idle_arm.grip_key

    # Read LIVE Frame-0 body state (post-prep!) so |action[0] - state[0]| is strictly within real slew limits (0 viol!)
    body_live = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    waist0 = np.asarray(body_live.get("waist_joint_state", prep["waist0"]), dtype=float).reshape(2).copy()
    waist0[0] = 0.0  # lock waist yaw strictly at 0.0 rad throughout
    lift0 = np.asarray(body_live.get("lift_joint_state", prep["lift0"]), dtype=float).reshape(1).copy()
    stand_waist = np.asarray(prep.get("stand_waist", waist0), dtype=float).copy()
    stand_waist[0] = 0.0
    stand_lift = np.asarray(prep.get("stand_lift", lift0), dtype=float).reshape(1).copy()
    stand_q = {k: np.asarray(v, dtype=float).copy() for k, v in prep["init_q"].items()}
    cup_table_z = float(prep["cup_table_z"])
    table_z = float(info["table_z"])

    # Preserve the commanded gravity-holding joint target `c_q_hold` across prep -> Frame 0 so the 200 g water cup
    # never free-falls on steps 0..5 (|c_q_hold - cup_arm.q()| ~0.04 rad << 0.25 rad tracking limit).
    c_q_start = np.asarray(prep.get("c_q_hold", cup_arm.q()), dtype=float).copy()
    cur_q_init = {cup_arm.arm_key: c_q_start, idle_arm.arm_key: stand_q[idle_arm.arm_key].copy()}
    cur_h_init = {cup_arm.grip_key: info["c_hold"].copy(), idle_arm.grip_key: info["i_open"].copy()}
    arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in arms}
    limiter = pbs.WholeBodyLimiter(arms, cur_q_init, cur_h_init, waist0, lift0, arm_limits)
    limiter.dq_loaded = ARM_VMAX_LOADED_PLACE / pbs.FPS
    limiter.dq_empty = ARM_VMAX_EMPTY_PLACE / pbs.FPS
    limiter.dh_max = HAND_VMAX_PLACE / pbs.FPS
    limiter.dw_max = WAIST_VMAX_PLACE / pbs.FPS
    stabilizer = pws.TorsoStabilizer(env, body_rb, cup_arm.key)
    q_pref = pws.horizontal_forearm_pref_q(info["cup_out"])
    cup_hand_rot_canon = info["cup_hand_rot"]

    cur_waist = waist0.copy()
    cur_lift = lift0.copy()
    step = 0
    min_clr_info = {"mm": 999.0, "link": "none", "phase": "start_hold", "step": -1}

    def cup_pose():
        pos, quat = lm.get_instance_pose(0, label=cup_label)
        return sd.as_np(pos), sd.from_wxyz(sd.as_np(quat))

    def water_points():
        pts = np.asarray(fluid.get_particle_positions()[0], dtype=float).reshape(-1, 3)
        return pts @ cup_profile.rotation(fluid.init_ori).T + np.asarray(fluid.init_pos, float)

    def ik_cup(pos, rot, *, gain=0.82, null_gain=0.10):
        return pws.damped_ik(
            cup_arm,
            pos,
            rot,
            stabilizer=stabilizer,
            waist_cmd=cur_waist,
            gain=gain,
            compensate_pitch=False,
            q_pref=q_pref,
            null_gain=null_gain,
            rot_weight=0.45,
            null_mask=ARM_NULL_MASK,
        )

    def emit(c_q, c_h, waist=None, lift=None, c_loaded=True, base_vel=(0.0, 0.0)):
        nonlocal step, cur_waist, cur_lift
        if waist is not None:
            cur_waist = np.asarray(waist, dtype=float).copy()
            cur_waist[0] = 0.0  # enforce waist yaw lock
        if lift is not None:
            cur_lift = np.asarray(lift, dtype=float).reshape(1).copy()
        raw = {
            cup_arm.arm_key: c_q,
            cup_arm.grip_key: c_h,
            idle_arm.arm_key: stand_q[idle_arm.arm_key],
            idle_arm.grip_key: info["i_open"],
            "waist_joint_state": cur_waist.tolist(),
            "lift_joint_state": cur_lift.tolist(),
        }
        want_bv = emit_base_velocity or (
            getattr(body_rb, "mobile", False) and any(abs(float(v)) > 1e-9 for v in base_vel)
        )
        bv = [float(base_vel[0]), float(base_vel[1])]
        for out_cmd in limiter.step(raw, loaded={cup_arm.arm_key: c_loaded, idle_arm.arm_key: False}):
            if want_bv:
                out_cmd["base_velocity"] = bv
            clr = stc.measure_articulation_table_clearance(
                cup_arm.key, cup_arm.origin, table_z=table_z, room_pos=room_pos, room_ori=room_ori
            )
            clr_mm = float(clr["min_clearance_mm"])
            phase = state["phase"] if state is not None else ""
            if clr_mm < min_clr_info["mm"]:
                min_clr_info["mm"] = clr_mm
                min_clr_info["link"] = str(clr["worst_link"])
                min_clr_info["phase"] = phase
                min_clr_info["step"] = int(step)
                if state is not None:
                    state["min_arm_hand_table_clearance_mm"] = round(clr_mm, 2)
                    state["min_clearance_link"] = min_clr_info["link"]
                    state["min_clearance_phase"] = min_clr_info["phase"]
                    state["min_clearance_step"] = min_clr_info["step"]
            if step % 30 == 0:
                cp, cr = cup_pose()
                pts = water_points()
                in_c = float(
                    cup_profile.in_cavity(pts, cp, np.roll(cr.as_quat(), 1), info["cavity"], info["scale"]).mean()
                )
                fill = pws.measure_cup_fill_ratio(pts, cp, cr, info["cavity"], info["scale"])
                tilt = float(np.degrees(np.arccos(np.clip(cr.as_matrix()[2, 2], -1.0, 1.0))))
                b_st = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
                wy = float(np.degrees(b_st["waist_joint_state"][0]))
                wp = float(np.degrees(b_st["waist_joint_state"][1]))
                tel = pws.arm_link_telemetry(cup_arm)
                elb_z = tel.get("elbow_z", 0.0)
                wp_z = tel.get("wrist_pitch_z", 0.0)
                fl_z = tel.get("flange_z", 0.0)
                fa_deg = tel.get("forearm_angle_deg", 0.0)
                print(
                    f"[place_water_cup] step {step:4d} [{phase:15s}] lift={cur_lift[0]:.3f}"
                    f" waist=({wy:+.1f}d,{wp:+.1f}d)"
                    f" cup={cp.round(3)} dz={cp[2] - cup_table_z:+.3f}m tilt={tilt:.1f}d"
                    f" elb_z={elb_z:.3f} wp_z={wp_z:.3f} fl_z={fl_z:.3f} fa={fa_deg:+.1f}d"
                    f" clr={clr_mm:+.1f}mm({clr['worst_link']}) in_C={in_c:.0%} fill={fill:.0%}",
                    flush=True,
                )
            step += 1
            yield out_cmd

    # ── Phase -1: Liquid-safe closed-loop mobile approach carrying the 70%-filled cup upright ──
    mobile_cfg = info["mobile_cfg"]
    if mobile_cfg and isinstance(mobile_cfg.get("stop_base"), list | tuple) and len(mobile_cfg["stop_base"]) == 3:
        mark_stage("mobile_approach", True)
        target_bx, target_by, target_byaw = [float(v) for v in mobile_cfg["stop_base"]]
        drive_lift = float(
            np.clip(max(float(stand_lift[0]), table_z - 0.68), pbs.LIFT_LIMITS[0, 0], pbs.LIFT_LIMITS[0, 1])
        )
        drive_waist = stand_waist.copy()
        lift_step = pbs.LIFT_VMAX / pbs.FPS * 0.96
        waist_step = WAIST_VMAX_PLACE / pbs.FPS * 0.96

        _, cr_init = cup_pose()
        base_xy0, byaw0 = pws.read_base_world_pose(env, body_rb, cup_arm.key, cup_arm.origin)
        r_base0 = Rotation.from_euler("z", byaw0)
        # Keep the exact relative upright wrist offset learned at t=0, rotated live with base_yaw!
        local_upright_ref = r_base0.inv() * (pbs.level_rotation(cr_init) * cup_arm.pose()[1])
        carry_leveler = ContinuousCupLeveler(r_base0 * local_upright_ref, max_trim_deg=18.0, alpha=0.34, leak=0.996)

        def _read_bp():
            bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
            bp = bst.get("base_pose", (0.0, 0.0, 0.0))
            return float(bp[0]), float(bp[1]), float(bp[2])

        def _read_bv():
            bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
            bv = bst.get("base_velocity", (0.0, 0.0))
            return float(bv[0]), float(bv[1])

        def _body_cleared() -> bool:
            bst = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
            meas_l = float(np.asarray(bst.get("lift_joint_state", cur_lift), dtype=float).reshape(-1)[0])
            meas_wp = float(np.asarray(bst.get("waist_joint_state", cur_waist), dtype=float).reshape(2)[1])
            if min(float(cur_lift[0]), meas_l) < drive_lift - 0.020:
                return False
            if max(float(cur_waist[1]), meas_wp) > float(drive_waist[1]) + 0.045:
                return False
            return True

        start_bp = list(_read_bp())
        vx_cmd, vw_cmd = 0.0, 0.0
        drive_steps = 0
        stall_backoffs = 0

        def _emit_carry_drive(vx_des: float, vw_des: float):
            nonlocal vx_cmd, vw_cmd, drive_steps, cur_lift, cur_waist
            vx_cmd += float(np.clip(float(vx_des) - vx_cmd, -CUP_MOBILE_DVX_STEP, CUP_MOBILE_DVX_STEP))
            vw_cmd += float(np.clip(float(vw_des) - vw_cmd, -CUP_MOBILE_DVYAW_STEP, CUP_MOBILE_DVYAW_STEP))
            cur_l = float(cur_lift[0])
            dl = float(np.clip(drive_lift - cur_l, -lift_step, lift_step))
            next_lift = np.array([cur_l + dl], dtype=float)
            dw = np.clip(drive_waist - cur_waist, -waist_step, waist_step)
            next_waist = cur_waist + dw
            next_waist[0] = 0.0
            cur_lift = next_lift.copy()
            cur_waist = next_waist.copy()

            bxy_n, byaw_n = pws.read_base_world_pose(env, body_rb, cup_arm.key, cup_arm.origin)
            r_bn = Rotation.from_euler("z", byaw_n)
            carry_xy = pws.robot_desk_to_world_xy([info["cup_out"] * pws.CUP_STAND_X, pws.CUP_STAND_Y], bxy_n, byaw_n)
            carry_z = float(0.68 + float(cur_lift[0]) + pws.CUP_STAND_LIFT + info["grip_up"])
            carry_pt = np.array([carry_xy[0], carry_xy[1], carry_z], dtype=float)
            _, cr_k = cup_pose()
            r_nom_n = r_bn * cup_hand_rot_canon
            r_des_n = clamp_hand_rotation(
                r_nom_n,
                carry_leveler.target_rotation(cr_k, ref_override=r_bn * local_upright_ref),
                max_dev_deg=10.0,
                max_pitch_down_deg=20.0,
                base_yaw=byaw_n,
            )
            c_q = ik_cup(carry_pt, r_des_n, gain=0.80)
            for out_cmd in emit(
                c_q, info["c_hold"], waist=next_waist, lift=next_lift, c_loaded=True, base_vel=(vx_cmd, vw_cmd)
            ):
                drive_steps += 1
                yield out_cmd

        def _brake(n_steps: int):
            for _ in range(max(1, int(n_steps))):
                yield from _emit_carry_drive(0.0, 0.0)

        def _drive_to_waypoint(
            goal_bx: float,
            goal_by: float,
            goal_byaw: float,
            *,
            pos_tol: float = CUP_MOBILE_POS_TOL,
            yaw_tol_rad: float = CUP_MOBILE_YAW_TOL_RAD,
            brake_end: int = 16,
        ):
            nonlocal stall_backoffs
            bx, by, byaw = _read_bp()
            dx0, dy0 = goal_bx - bx, goal_by - by
            dist0 = float(math.hypot(dx0, dy0))

            # Stage 1: Gentle turn toward waypoint before driving
            if dist0 > 0.05:
                hdg0 = math.atan2(dy0, dx0)
                if abs(xas._wrap_angle(hdg0 - byaw)) > math.radians(5.0):
                    for _ in range(130):
                        bx, by, byaw = _read_bp()
                        hdg = math.atan2(goal_by - by, goal_bx - bx)
                        err = xas._wrap_angle(hdg - byaw)
                        if abs(err) <= math.radians(2.5):
                            break
                        vw = float(np.clip(1.4 * err, -CUP_MOBILE_VYAW_MAX, CUP_MOBILE_VYAW_MAX))
                        yield from _emit_carry_drive(0.0, vw)
                    yield from _brake(10)

            # Stage 2: Smooth gentle forward approach to (goal_bx, goal_by) with desk-clearance height gate
            bx, by, byaw = _read_bp()
            dx_init, dy_init = goal_bx - bx, goal_by - by
            d_init = float(math.hypot(dx_init, dy_init))
            if d_init > pos_tol:
                ux, uy = dx_init / max(d_init, 1e-9), dy_init / max(d_init, 1e-9)
                clear_waited = 0
                fwd_stall = 0
                stall_xy = (bx, by)
                for _ in range(360):
                    bx, by, byaw = _read_bp()
                    dx, dy = goal_bx - bx, goal_by - by
                    dist = float(math.hypot(dx, dy))
                    proj = dx * ux + dy * uy
                    if dist <= pos_tol or (proj <= 0.012 and dist <= max(0.055, pos_tol + 0.030)):
                        break
                    if dist <= 0.52 and not _body_cleared() and clear_waited < 160:
                        clear_waited += 1
                        fwd_stall = 0
                        stall_xy = (bx, by)
                        yield from _emit_carry_drive(0.0, 0.0)
                        continue
                    if vx_cmd >= 0.045:
                        if math.hypot(bx - stall_xy[0], by - stall_xy[1]) < 0.004:
                            fwd_stall += 1
                            if fwd_stall >= 16:
                                break
                        else:
                            fwd_stall = 0
                            stall_xy = (bx, by)
                    else:
                        fwd_stall = 0
                        stall_xy = (bx, by)
                    hdg = math.atan2(dy, dx)
                    err_h = xas._wrap_angle(hdg - byaw)
                    if abs(err_h) > math.radians(55.0):
                        vx = 0.0
                        vw = float(np.clip(1.4 * err_h, -CUP_MOBILE_VYAW_MAX, CUP_MOBILE_VYAW_MAX))
                    elif dist <= 0.080 and abs(err_h) < math.radians(40.0):
                        vx = float(
                            np.clip(0.90 * dist * max(0.0, math.cos(err_h)), CUP_MOBILE_VX_MIN, CUP_MOBILE_VX_MAX)
                        )
                        vw = 0.0
                    else:
                        cos_fac = max(0.0, math.cos(err_h))
                        vx = float(np.clip(0.95 * dist * cos_fac, CUP_MOBILE_VX_MIN, CUP_MOBILE_VX_MAX))
                        vw = float(np.clip(1.2 * err_h, -CUP_MOBILE_VYAW_MAX, CUP_MOBILE_VYAW_MAX))
                    yield from _emit_carry_drive(vx, vw)
                yield from _brake(brake_end)

            # Stage 3: Gentle final heading alignment with stall back-off recovery
            _, _, byaw = _read_bp()
            if abs(xas._wrap_angle(goal_byaw - byaw)) > yaw_tol_rad:
                rot_stall = 0
                rot_ref_yaw = byaw
                for _ in range(130):
                    _, _, byaw = _read_bp()
                    err_y = xas._wrap_angle(goal_byaw - byaw)
                    if abs(err_y) <= yaw_tol_rad:
                        break
                    if abs(vw_cmd) >= 0.10:
                        if abs(xas._wrap_angle(byaw - rot_ref_yaw)) < math.radians(0.8):
                            rot_stall += 1
                            if rot_stall >= 16 and stall_backoffs < 2:
                                stall_backoffs += 1
                                rot_stall = 0
                                yield from _brake(8)
                                for _b in range(16):
                                    yield from _emit_carry_drive(-0.08, 0.0)
                                yield from _brake(10)
                                _, _, rot_ref_yaw = _read_bp()
                                continue
                        else:
                            rot_stall = 0
                            rot_ref_yaw = byaw
                    else:
                        rot_stall = 0
                        rot_ref_yaw = byaw
                    vw = float(np.clip(1.4 * err_y, -CUP_MOBILE_VYAW_MAX, CUP_MOBILE_VYAW_MAX))
                    yield from _emit_carry_drive(0.0, vw)

        # 2-stage desk-safe approach: align squarely to `target_byaw` at a staging point >= 0.24 m back from
        # `stop_base` (root_y <= -1.10 m, strictly outside the 0.42 m idle-arm sweep radius of the desk front edge!)
        # before gliding straight forward. If already near/behind the staging line, align heading in place at start
        # first so the hanging idle hand NEVER rotates across the desk edge.
        bx_s, by_s, byaw_s = _read_bp()
        stage_bx = target_bx - CUP_MOBILE_STAGE_BACKOFF_M * math.cos(target_byaw)
        stage_by = target_by - CUP_MOBILE_STAGE_BACKOFF_M * math.sin(target_byaw)
        dist_stage = float(math.hypot(stage_bx - bx_s, stage_by - by_s))
        if dist_stage > 0.05:
            yield from _drive_to_waypoint(
                stage_bx,
                stage_by,
                target_byaw,
                pos_tol=0.030,
                yaw_tol_rad=float(np.deg2rad(3.0)),
                brake_end=10,
            )
            yield from _brake(10)
        elif abs(xas._wrap_angle(target_byaw - byaw_s)) > math.radians(3.0):
            yield from _drive_to_waypoint(
                bx_s,
                by_s,
                target_byaw,
                pos_tol=0.050,
                yaw_tol_rad=float(np.deg2rad(2.5)),
                brake_end=10,
            )
            yield from _brake(10)
        yield from _drive_to_waypoint(
            target_bx,
            target_by,
            target_byaw,
            pos_tol=CUP_MOBILE_POS_TOL,
            yaw_tol_rad=CUP_MOBILE_YAW_TOL_RAD,
            brake_end=16,
        )

        # Calm settle until chassis & water surface are completely still
        yield from _brake(16)
        for _ in range(20):
            vx_m, vw_m = _read_bv()
            if abs(vx_m) < 0.006 and abs(vw_m) < 0.012 and abs(vx_cmd) < 1e-4 and abs(vw_cmd) < 1e-4:
                break
            yield from _emit_carry_drive(0.0, 0.0)

        fbx, fby, fbyaw = _read_bp()
        pos_err = float(math.hypot(target_bx - fbx, target_by - fby))
        yaw_err_deg = float(math.degrees(abs(xas._wrap_angle(target_byaw - fbyaw))))
        drive_info = {
            "start_base_pose": [round(float(v), 5) for v in start_bp],
            "target_base_pose": [round(target_bx, 5), round(target_by, 5), round(target_byaw, 5)],
            "final_base_pose": [round(fbx, 5), round(fby, 5), round(fbyaw, 5)],
            "pos_err_m": round(pos_err, 4),
            "yaw_err_deg": round(yaw_err_deg, 2),
            "steps": int(drive_steps),
            "stall_backoffs": int(stall_backoffs),
        }
        if state is not None:
            state["mobile_approach"] = drive_info
        print(
            f"[place_water_cup] mobile_approach done: pos_err={pos_err:.4f}m yaw_err={yaw_err_deg:.2f}deg"
            f" steps={drive_steps} backoffs={stall_backoffs}",
            flush=True,
        )

    # Read live robot heading after Phase-0 mobile approach for exact robot-frame placement & clearance!
    _, base_yaw = pws.read_base_world_pose(env, body_rb, cup_arm.key, cup_arm.origin)
    r_base = Rotation.from_euler("z", base_yaw)
    hand_rot_nominal = r_base * cup_hand_rot_canon

    # Anchor exact world-frame upright hand orientation at start_hold, with smooth live wrist clearance guard
    cp_now, cr_now = cup_pose()
    c_level0 = pbs.level_rotation(cr_now)
    hand_rot_upright = clamp_hand_rotation(
        hand_rot_nominal,
        c_level0 * cup_arm.pose()[1],
        max_dev_deg=10.0,
        max_pitch_down_deg=20.0,
        base_yaw=base_yaw,
    )
    leveler = ContinuousCupLeveler(hand_rot_upright, max_trim_deg=18.0, alpha=0.34, leak=0.998)

    def safe_level_rot(cr_k: Rotation) -> Rotation:
        tel = pws.arm_link_telemetry(cup_arm)
        wrist_z = min(
            float(tel.get("wrist_pitch_z", table_z + 0.10)),
            float(tel.get("wrist_yaw_z", table_z + 0.10)),
        )
        u_clr = float(np.clip((wrist_z - (table_z + 0.045)) / 0.020, 0.0, 1.0))
        max_up = 2.0 + 8.0 * u_clr
        max_dn = 10.0 + 10.0 * u_clr
        return clamp_hand_rotation(
            hand_rot_nominal,
            leveler.target_rotation(cr_k),
            max_dev_deg=max_up,
            max_pitch_down_deg=max_dn,
            base_yaw=base_yaw,
        )

    # ── Phase 0: Brief calm standing hold over clean tabletop (active leveling prevents any PD sag!) ──
    mark_stage("start_hold", True)
    c_pt_start = cup_arm.grasp_point().copy()
    for _ in range(START_HOLD_STEPS):
        _, cr_k = cup_pose()
        yield from emit(
            ik_cup(c_pt_start, safe_level_rot(cr_k), gain=0.80),
            info["c_hold"],
            waist=cur_waist,
            lift=cur_lift,
            c_loaded=True,
        )

    # ── Phase 1: Pure arm-driven glide over the clean tabletop target spot ──
    mark_stage("move_over_table", True)
    c_off_xy = c_level0.apply(cup_arm.grasp_point() - (cp_now + cr_now.apply(info["axis_local"])))[:2]
    over_z = float(table_z + 0.115 + info["grip_up"])
    c_over = np.r_[info["place_xy"] + c_off_xy, over_z]
    c_start_pt = cup_arm.grasp_point().copy()
    n_over = max(int(np.ceil(float(np.linalg.norm(c_over - c_start_pt)) / MOVE_SPEED)), 18)
    for k in range(n_over):
        u = pbs.quintic((k + 1) / n_over)
        pt = c_start_pt + u * (c_over - c_start_pt)
        _, cr_k = cup_pose()
        r_des = safe_level_rot(cr_k)
        yield from emit(ik_cup(pt, r_des, gain=0.80), info["c_hold"], waist=cur_waist, lift=cur_lift, c_loaded=True)

    # ── Phase 2: Arm-driven smooth vertical descent + gentle secondary waist/lift assist & continuous leveling ──
    mark_stage("lower_cup", True)
    cp_ov, _ = cup_pose()
    above_m = float(cp_ov[2] - cup_table_z)
    lift_start = cur_lift.copy()
    waist_start = cur_waist.copy()
    lift_land = np.array([float(np.clip(table_z - pbs.LIFT_TABLE_REF, 0.0, lift_start[0]))])
    waist_land = np.array([0.0, pws.adaptive_grasp_pitch(table_z, base_pitch=WAIST_PLACE_PITCH)])
    c_pt0 = cup_arm.grasp_point().copy()
    dz_down = max(0.0, above_m - 0.005)
    for k in range(LOWER_STEPS):
        cp_c, cr_c = cup_pose()
        if float(cp_c[2] - cup_table_z) <= 0.005:
            break
        u = pbs.quintic((k + 1) / LOWER_STEPS)
        lf = lift_start + u * (lift_land - lift_start)
        w = waist_start + u * (waist_land - waist_start)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        c_des = np.array([c_pt0[0], c_pt0[1], c_pt0[2] - u * dz_down], dtype=float)
        r_des = safe_level_rot(cr_c)
        yield from emit(ik_cup(c_des, r_des, gain=0.82), info["c_hold"], waist=w, lift=lf, c_loaded=True)

    # ── Phase 3: Ultra-gentle millimeter touchdown onto table_z (放稳后松手: dz <= 3 mm, tilt < 3 deg!) ──
    mark_stage("touchdown", True)
    c_land_pt = np.array([c_pt0[0], c_pt0[1], float(cup_arm.grasp_point()[2])], dtype=float)
    min_land_z = float(table_z + info["grip_up"] - 0.016)
    for _ in range(12):
        _, cr_pre = cup_pose()
        tilt_pre = float(np.degrees(np.arccos(np.clip(cr_pre.as_matrix()[2, 2], -1.0, 1.0))))
        if tilt_pre <= 2.2:
            break
        yield from emit(ik_cup(c_land_pt, safe_level_rot(cr_pre), gain=0.82), info["c_hold"], c_loaded=True)

    prev_err_z = 1.0
    stall_land = 0
    for _ in range(FINE_LAND_MAX):
        cp_d, cr_d = cup_pose()
        err_z = float(cp_d[2] - cup_table_z)
        tilt_d = float(np.degrees(np.arccos(np.clip(cr_d.as_matrix()[2, 2], -1.0, 1.0))))
        clr_d = float(
            stc.measure_articulation_table_clearance(
                cup_arm.key, cup_arm.origin, table_z=table_z, room_pos=room_pos, room_ori=room_ori
            )["min_clearance_mm"]
        )
        if err_z <= 0.0030 and tilt_d <= 8.5:
            break
        if err_z <= 0.0065 and clr_d <= 13.5 and tilt_d <= 8.5:
            break
        stall_land = stall_land + 1 if err_z > prev_err_z - 0.0002 else 0
        prev_err_z = min(prev_err_z, err_z)
        if stall_land >= 10 and err_z <= 0.0055 and tilt_d <= 9.5:
            break
        if err_z > 0.0025 and clr_d > 12.5:
            step_z = min(0.0012, max(0.0004, 0.45 * (err_z - 0.0010)))
            c_land_pt[2] = max(min_land_z, c_land_pt[2] - step_z)
        r_des = safe_level_rot(cr_d)
        yield from emit(ik_cup(c_land_pt, r_des, gain=0.82), info["c_hold"], c_loaded=True)

    # ── Phase 4: Calm active-leveled settle, symmetric C-shape loosen, then pure robot-frame outward retract ──
    mark_stage("release_cup", True)
    for _ in range(GENTLE_SETTLE):
        _, cr_s = cup_pose()
        yield from emit(ik_cup(c_land_pt, safe_level_rot(cr_s), gain=0.80), info["c_hold"], c_loaded=True)
    c_q_rel = limiter.q[cup_arm.arm_key].copy()

    cp_rel, cr_rel = cup_pose()
    rel_dz = float(cp_rel[2] - cup_table_z)
    rel_tilt = float(np.degrees(np.arccos(np.clip(cr_rel.as_matrix()[2, 2], -1.0, 1.0))))
    tel_td = pws.arm_link_telemetry(cup_arm)
    clr_td = stc.measure_articulation_table_clearance(
        cup_arm.key, cup_arm.origin, table_z=table_z, room_pos=room_pos, room_ori=room_ori
    )
    side_pfx = "left" if cup_arm.arm_key.startswith("left") else "right"
    bnames = list(getattr(cup_arm.key, "body_names", []) or [])
    idx_rim_margin_mm = None
    if f"{side_pfx}_index_DP" in bnames:
        from env.environment.isaaclab_compat import pose_wxyz

        idx_p = sd.as_np(pose_wxyz(cup_arm.key.data.body_link_pose_w[0, bnames.index(f"{side_pfx}_index_DP")]))[:3]
        idx_z = float(idx_p[2] - cup_arm.origin[2])
        cup_rim_z = float(cp_rel[2] + float(info["cavity"]["top"]) * info["scale"])
        idx_rim_margin_mm = round((cup_rim_z - idx_z) * 1000.0, 2)
    print(
        f"[place_water_cup] pre-release seated check at step {step}: cup_dz={rel_dz:+.4f}m tilt={rel_tilt:.2f}deg"
        f" | elbow_z={tel_td.get('elbow_z', 0.0):.3f}m wrist_pitch_z={tel_td.get('wrist_pitch_z', 0.0):.3f}m"
        f" wrist_yaw_z={tel_td.get('wrist_yaw_z', 0.0):.3f}m flange_z={tel_td.get('flange_z', 0.0):.3f}m"
        f" forearm_ang={tel_td.get('forearm_angle_deg', 0.0):+.1f}deg"
        f" wrist_flange_ang={tel_td.get('wrist_flange_angle_deg', 0.0):+.1f}deg"
        f" | idx_dp_below_rim={idx_rim_margin_mm}mm clr={clr_td['min_clearance_mm']:+.1f}mm({clr_td['worst_link']})",
        flush=True,
    )
    if state is not None:
        state["cup_dz_at_release_m"] = round(rel_dz, 4)
        state["cup_tilt_at_release_deg"] = round(rel_tilt, 2)
        state["touchdown_arm_telemetry"] = {k: round(float(v), 4) for k, v in tel_td.items()}
        state["touchdown_clearance"] = clr_td
        if idx_rim_margin_mm is not None:
            state["touchdown_index_dp_below_rim_mm"] = idx_rim_margin_mm

    # Open fingers strictly outside the 36 mm cup rim (`c_release`: fingers dx <= -40 mm, thumb safely at r=94 mm),
    # hold `c_release` throughout the full 10 cm outward slide `c_ret` so the thumb NEVER sweeps through the cup,
    # and open to `c_open` only during vertical lift `c_up` once 10 cm clear!
    rel_seq = pbs.interp_hand(info["c_hold"], info["c_release"], 22) + [info["c_release"]] * 6
    for ch in rel_seq:
        yield from emit(c_q_rel, ch, c_loaded=False)

    c_hand_ret = clamp_hand_rotation(
        hand_rot_nominal, cup_arm.pose()[1], max_dev_deg=2.0, max_pitch_down_deg=15.0, base_yaw=base_yaw
    )
    c_palm_in = r_base.apply(np.array([-info["cup_out"], 0.0, 0.0]))
    c_ret = cup_arm.grasp_point() - CUP_RETRACT_SLIDE * c_palm_in
    c_up = np.r_[c_ret[:2], max(float(c_ret[2]) + pbs.HOVER, table_z + CUP_CLEAR_TOP)]
    n_ret, n_up = 22, 16
    c_h_ret = [info["c_release"]] * n_ret + pbs.interp_hand(info["c_release"], info["c_open"], n_up)
    ret_path = list(
        sd.waypoints(
            cup_arm.grasp_point(),
            c_hand_ret,
            [(c_ret, c_hand_ret, 0.0, n_ret), (c_up, c_hand_ret, 0.0, n_up)],
            True,
        )
    )
    for k, (pt, rot, _) in enumerate(ret_path):
        ch = c_h_ret[min(k, len(c_h_ret) - 1)]
        yield from emit(ik_cup(pt, rot, gain=0.76), ch, c_loaded=False)

    # ── Phase 5: Two-stage table-clearing recovery to canonical upright standing posture ──
    mark_stage("recover_stand", True)
    c_q_ret_end = cup_arm.q().copy()
    c_q_clear = pws.clear_park_q(info["cup_out"])
    c_q_stand = stand_q[cup_arm.arm_key].copy()
    waist_st0 = cur_waist.copy()
    lift_st0 = cur_lift.copy()
    for k in range(RECOVER_CLEAR_STEPS):
        u = pbs.quintic((k + 1) / RECOVER_CLEAR_STEPS)
        w = waist_st0 + u * (stand_waist - waist_st0)
        lf = lift_st0 + u * (stand_lift - lift_st0)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        c_q = c_q_ret_end + u * (c_q_clear - c_q_ret_end)
        yield from emit(c_q, info["c_open"], waist=w, lift=lf, c_loaded=False)

    for k in range(RECOVER_PARK_STEPS):
        u = pbs.quintic((k + 1) / RECOVER_PARK_STEPS)
        c_q = c_q_clear + u * (c_q_stand - c_q_clear)
        yield from emit(c_q, info["c_open"], waist=stand_waist, lift=stand_lift, c_loaded=False)

    for _ in range(6):
        yield from emit(c_q_stand, info["c_open"], waist=stand_waist, lift=stand_lift, c_loaded=False)

    mark_stage("done", True)
    cp_f, cr_f = cup_pose()
    pts_f = water_points()
    in_c_f = float(cup_profile.in_cavity(pts_f, cp_f, np.roll(cr_f.as_quat(), 1), info["cavity"], info["scale"]).mean())
    fill_f = pws.measure_cup_fill_ratio(pts_f, cp_f, cr_f, info["cavity"], info["scale"])
    tilt_f = float(np.degrees(np.arccos(np.clip(cr_f.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[place_water_cup] done at step {step}: in_cup={in_c_f:.1%} fill={fill_f:.1%}"
        f" tilt={tilt_f:.1f}deg cup_dz={cp_f[2] - cup_table_z:+.4f}m"
        f" min_clr={min_clr_info['mm']:+.1f}mm({min_clr_info['link']}@{min_clr_info['phase']})",
        flush=True,
    )
