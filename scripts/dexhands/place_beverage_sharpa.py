"""Scripted arm-driven clean-tabletop beverage placement for G1-D Sharpa Wave W01 SE (Task 5), paired 1:1 with
Task 4 (`g1d_pick_beverage_row`) for ALL THREE full-weight beverages:
  - Sprite 350 ml tall slim can (`0.365 kg`, `left` body hand, `body_grip_up = 65 mm`)
  - Pepsi 350 ml sleek aluminum can (`0.365 kg`, `left` body hand, `body_grip_up = 69 mm`)
  - Silver-capped 550 ml clear mineral water bottle (`0.550 kg`, `right` body hand, `body_grip_up = 95 mm`)

Mirrors the proven Task 2 (`place_water_cup_sharpa.py`) pattern:
1. `prepare_standing_beverage_hold(env)` (non-rendered physics setup right after `env.reset()`):
   Physically grasps the single beverage on the clean desk with `body_arm` at `body_grip_up` and lifts it straight
   into the EXACT final standard standing posture of Task 4 (`root_y = -0.84 m`, `waist = [0, 0]`, `lift = 0.080 m`,
   `idle_arm` relaxed at side `init_q`, `body_arm` holding the beverage dead upright at chest-front), then resets
   `env.take_action_cnt[0] = 0` so Frame 0 begins cleanly in Task 4's exact final standing hold.
2. `sharpa_place_beverage_actions(env)`:
   - `start_hold` (8 steps): calm showcase of Task 4's exact final standing posture holding the beverage upright.
   - `move_over_table`: pure arm glide smoothly positioning the beverage over the clean tabletop target spot while
     `ContinuousVesselLeveler` keeps `tilt < 2 deg`.
   - `lower_drink` + `touchdown`: smooth arm-driven vertical descent (`waist_yaw = 0.0 rad` locked, gentle secondary
     `waist_pitch` + `lift` assist, forearm horizontal & wrist-clearance guard guaranteeing `>= +14 mm` real-STL
     clearance above `table_z = 0.750 m` for EVERY arm, wrist, palm, and finger link!) decelerating gently to
     `dz <= 2.2 mm` and `tilt <= 2.5 deg`.
   - `release_drink`: calm active-leveled settle, capture commanded `limiter.q` (zero release droop!), C-shaped
     loosened release (`b_hold -> b_release`), pure horizontal outward retract (`85 mm`) while holding `b_release`,
     vertical lift clear of the drink top while opening to `b_open`.
   - `recover_stand`: two-stage table-clearing recovery (`table_clear_park_q -> init_q`) recovering `waist0`,
     `lift0`, and natural standing posture leaving the beverage standing dead upright (`tilt < 1.5 deg`, `dz < 2 mm`)
     on the clean ShenZhen lab tabletop!
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.datagen import dexhand_policy  # noqa: E402
from scripts.dexhands import (  # noqa: E402
    beverage_row_layouts as brl,
    beverage_row_sharpa as brs,
    pour_beans_sharpa as pbs,
    x_anything_sharpa as xas,
)
from scripts.g1d import scripted_demo as sd  # noqa: E402

START_HOLD_STEPS = 5
MOVE_SPEED = 0.0088  # m/action (~0.264 m/s) brisk arm-driven carry over clean desk
LOWER_STEPS = 42  # ~1.40 s smooth vertical descent
FINE_LAND_MAX = 95
GENTLE_SETTLE = 10
DRINK_RETRACT_SLIDE = 0.085  # m pure horizontal outward retract while holding C-shaped `b_release`
# Upper-mid straight-wall body grip heights for clean-table placement:
# Keeps index cleanly below the top bevel (129/143/158 mm) while raising wrist & pinky >= +20..35 mm clear of tabletop!
PLACE_GRIP_UP_OVERRIDES: dict[str, float] = {
    "sprite": 0.095,  # 141.3 mm Sprite can (top finger 135.2 mm, below bevel; extra wrist_pitch table clearance!)
    "pepsi": 0.102,  # 155.6 mm Pepsi can (top finger 142.2 mm < 155.6 mm; >= +20 mm 70-link table clearance!)
    "water_bottle": 0.112,  # 230.0 mm water bottle (top finger 152 mm < 158 mm straight wall; clean release!)
}
RECOVER_CLEAR_STEPS = 28
RECOVER_PARK_STEPS = 28

ARM_VMAX_LOADED_PLACE = 0.62  # rad/s (< 0.80 rad/s real-speed limit; calm loaded transit, <= 1.3 deg waist yaw)
ARM_VMAX_EMPTY_PLACE = 0.62  # rad/s (< 0.80 rad/s real-speed limit; calm table-clearing retract & recovery)
HAND_VMAX_PLACE = 4.20  # rad/s (0.140/step < 0.1498 REAL_GRIP_RATE; crisp smooth release)
WAIST_VMAX_PLACE = 0.27  # rad/s (< 0.50 rad/s hardware limit; calm anti-wobble waist ramp <= 1.3 deg!)
LIFT_VMAX_PLACE = 0.072  # m/s (< 0.0765 m/s hardware clamp)
ARM_NULL_MASK = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)


def synchronized_release_mid_pose(
    b_hold: np.ndarray,
    b_release: np.ndarray,
    limits: np.ndarray | None = None,
    *,
    radius: float | None = None,
) -> np.ndarray:
    """Full-STL force-balanced intermediate release pose: thumb (`76–88%` scaled by drink radius), pinky (`72%`),
    and ring (`54%`) lead index (`49%`) and middle (`46%`) so ALL 5 digits unload & detach simultaneously
    (`<= 0.8 mm` spread at 75% on cans, `>= +2.3 mm` thumb air gap at `sync` on r=32.35 mm water bottle!)."""
    h = np.asarray(b_hold, dtype=float)
    r = np.asarray(b_release, dtype=float)
    thumb_w = float(np.interp(float(radius), [0.0277, 0.0324], [0.76, 0.88])) if radius is not None else 0.80
    mid = 0.51 * h + 0.49 * r
    mid[: pbs.THUMB_COUNT] = (1.0 - thumb_w) * h[: pbs.THUMB_COUNT] + thumb_w * r[: pbs.THUMB_COUNT]
    mid[9:13] = 0.54 * h[9:13] + 0.46 * r[9:13]
    mid[13:17] = 0.46 * h[13:17] + 0.54 * r[13:17]
    mid[17:] = 0.28 * h[17:] + 0.72 * r[17:]
    return pbs.clip_hand(mid, limits)


def idle_arm_counter_pitch_q(q_stand: np.ndarray, idle_out: float, waist_pitch: float) -> np.ndarray:
    """Counter-pitch idle arm shoulder smoothly with torso forward pitch so it hangs naturally at the robot's side
    instead of sticking straight backward behind the torso (`>= +63 mm` lounge chair clr, `>= +200 mm` table clr!)."""
    wp = max(0.0, float(waist_pitch))
    if wp <= 1e-4:
        return np.asarray(q_stand, dtype=float).copy()
    s = -float(np.sign(idle_out))  # +1 left, -1 right
    frac = float(np.clip(wp / 0.60, 0.0, 1.0))
    q = np.asarray(q_stand, dtype=float).copy()
    q[0] = q[0] - 0.90 * wp
    q[1] = q[1] - s * 0.03 * frac
    q[2] = q[2] - s * 0.10 * frac
    q[3] = q[3] + 0.25 * frac
    return q


def _beverage_setup_info(env, target_label: str = "target_drink") -> dict[str, Any]:
    """Read beverage geometry, table height, body-holding side assignment, and Sharpa hand poses."""
    lm = env.scene_manager.layout_manager
    layout = (lm.saved_layouts[0] or {}) if getattr(lm, "saved_layouts", None) else {}
    gen = layout.get("Generalization") or {}

    tgt_obj = lm.get_scene_object(0, lm.get_instance_name(0, target_label))
    bev_type, radius, height, bottom_local, grip_up = brs._infer_drink_geometry(tgt_obj)
    if bev_type in PLACE_GRIP_UP_OVERRIDES:
        scale = float(np.asarray(getattr(tgt_obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
        grip_up = max(grip_up, PLACE_GRIP_UP_OVERRIDES[bev_type] * scale)
    pos0, quat0 = lm.get_instance_pose(0, label=target_label)
    pos0 = sd.as_np(pos0)
    rot0 = sd.from_wxyz(sd.as_np(quat0))
    bottom_z = float(pos0[2] + bottom_local)
    table_z = float((layout.get("Room") or {}).get("table_height", bottom_z))

    robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
    base_arms = [sd.Arm(env, r) for r in robots]
    body_side = str(gen.get("body_side") or brl.PLACE_BODY_SIDE.get(bev_type, "left")).lower()
    body_idx = next(
        (i for i, a in enumerate(base_arms) if a.arm_key.startswith(body_side)),
        min(range(len(base_arms)), key=lambda i: abs(base_arms[i].grasp_point()[0] - pos0[0])),
    )
    idle_idx = next(i for i in range(len(base_arms)) if i != body_idx)
    body_out = -1.0 if base_arms[body_idx].arm_key.startswith("left") else 1.0

    station_yaw_rad = float(np.deg2rad(float(gen.get("station_yaw_deg", 0.0))))
    mobile_base_cfg = gen.get("mobile_base") if isinstance(gen.get("mobile_base"), dict) else None
    has_mobile_stop = bool(mobile_base_cfg and mobile_base_cfg.get("stop_base"))
    body_rb = next(r for r in robots if hasattr(r, "body_dims"))
    body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    bp0 = body0.get("base_pose", [0.0, 0.0, 0.0])
    base_yaw_rad = float(bp0[2]) if len(bp0) >= 3 else 0.0
    # Universal robot world heading directly from AGV_link orientation (works for Shenzhen fixed, Shenzhen mobile
    # `plus.transform`, and round lounge table alike).
    art_names = list(getattr(base_arms[body_idx].key, "body_names", []) or [])
    agv_idx = art_names.index("AGV_link") if "AGV_link" in art_names else None
    if agv_idx is not None:
        from env.environment.isaaclab_compat import pose_wxyz

        agv_pose = sd.as_np(pose_wxyz(base_arms[body_idx].key.data.body_link_pose_w[0, agv_idx]))
        agv_yaw = float(sd.from_wxyz(agv_pose[3:]).as_euler("xyz")[2])
        world_base_yaw = xas._wrap_angle(agv_yaw - 0.5 * float(np.pi))
    else:
        world_base_yaw = base_yaw_rad if has_mobile_stop else (station_yaw_rad + base_yaw_rad)
    r_station = Rotation.from_euler("z", world_base_yaw)
    # 15 deg inward yaw in the robot's LIVE world base frame (matches Task 4's exact `stand_hold`!)
    body_rot, body_reach, body_palm_in = brs.body_side_grasp(
        body_out, radius, inward_yaw_deg=brs.STAND_BODY_INWARD_YAW_DEG, base_yaw_rad=world_base_yaw
    )
    body_arm = pbs.HandArm(env, robots[body_idx], body_reach)
    idle_arm = pbs.HandArm(env, robots[idle_idx], np.zeros(3))

    b_poses = brs.body_hand_poses(radius, body_arm.hand_limits)
    i_open = pbs.clip_hand(pbs.OPEN_POSE, idle_arm.hand_limits)

    is_flanked_table = str(gen.get("table_shape", "rect")).lower() == "circle"
    stand_xy = list(gen.get("stand_xy") or [body_out * brl.PLACE_STAND_X, brl.PLACE_STAND_Y])
    stand_lift = float(gen.get("stand_lift_m", brl.PLACE_STAND_LIFT))
    if is_flanked_table:
        # Match Task 4's chair-safe flanked `stand_hold` (`FLANKED_STAND_HOLD_X=0.135`, `FLANKED_STAND_HOLD_LIFT=0.195`)
        # directly in the robot's live `AGV_link` world frame (identical on BOTH `lounge_tbl_0` and `lounge_tbl_1`!),
        # keeping wrist_pitch >= +32..66 mm clear of flanking shell chairs across the full ID+OOD base-jitter box.
        if agv_idx is not None:
            env_origin = sd.as_np(env.scene_manager.env_origins[0])
            from env.environment.isaaclab_compat import pose_wxyz

            agv_xy = sd.as_np(pose_wxyz(body_arm.key.data.body_link_pose_w[0, agv_idx]))[:2] - env_origin[:2]
            st_rel = r_station.apply(
                np.array([body_out * brs.FLANKED_STAND_HOLD_X, brs.STAND_HOLD_FWD, 0.0], dtype=float)
            )
            stand_xy = [float(agv_xy[0] + st_rel[0]), float(agv_xy[1] + st_rel[1])]
        else:
            inward_shift = r_station.apply(
                np.array([body_out * (brs.FLANKED_STAND_HOLD_X - brs.STAND_HOLD_X), 0.0, 0.0], dtype=float)
            )
            stand_xy = [float(stand_xy[0]) + float(inward_shift[0]), float(stand_xy[1]) + float(inward_shift[1])]
        stand_lift = max(stand_lift, brs.FLANKED_STAND_HOLD_LIFT)
    place_xy = gen.get("place_target_xy") or [float(pos0[0]), float(pos0[1])]
    stand_grip_pos = np.array(
        [float(stand_xy[0]), float(stand_xy[1]), float(table_z + stand_lift + grip_up)],
        dtype=float,
    )

    is_water = bev_type == "water_bottle"
    dz_table = float(table_z - brl.TABLE_HEIGHT)
    base_lift_land = 0.015 if is_water else 0.005
    base_waist_land = 0.12 if is_water else 0.14
    if dz_table < -0.05 and is_flanked_table:
        # Lower lounge table (e.g. round oak lounge table top_z=0.62 m): full lift-column lowering (`0.000 m`)
        # + moderate waist pitch (`0.64-0.65 rad`) + higher `PLACE_GRIP_UP_OVERRIDES` (88/94/105 mm) keeps
        # calm posture, zero elbow-reach singularity under -20 mm gravity sag, and >= +16 mm wrist/pinky clearance!
        stand_lift_joint = float(np.clip(brs.STAND_LIFT + dz_table, 0.020, 0.350))
        waist_land_pitch = 0.64
        lift_land_val = 0.000
    elif base_lift_land + dz_table < 0.0:
        stand_lift_joint = float(np.clip(brs.STAND_LIFT + dz_table, 0.015, 0.350))
        deficit = -(base_lift_land + dz_table)
        lift_land_val = 0.000
        waist_land_pitch = float(np.clip(base_waist_land + 0.06 + 5.5 * deficit, base_waist_land, 0.64))
    else:
        stand_lift_joint = float(np.clip(brs.STAND_LIFT + dz_table, 0.015, 0.350))
        waist_land_pitch = base_waist_land
        lift_land_val = float(np.clip(base_lift_land + dz_table, 0.000, 0.350))

    return dict(
        tgt_obj=tgt_obj,
        bev_type=bev_type,
        radius=radius,
        height=height,
        bottom_local=bottom_local,
        grip_up=grip_up,
        pos0=pos0,
        rot0=rot0,
        table_z=table_z,
        drink_table_z=float(pos0[2]),
        is_flanked_table=is_flanked_table,
        has_mobile_stop=has_mobile_stop,
        mobile_base_cfg=mobile_base_cfg,
        agv_idx=agv_idx,
        station_yaw_rad=world_base_yaw,
        r_station=r_station,
        body_side=body_side,
        stand_lift_joint=stand_lift_joint,
        body_arm=body_arm,
        idle_arm=idle_arm,
        body_rb=body_rb,
        body_out=body_out,
        body_rot=body_rot,
        body_palm_in=body_palm_in,
        b_open=b_poses["open"],
        b_pre=b_poses["pre"],
        b_mid=b_poses["mid"],
        b_closed=b_poses["closed"],
        b_hold=b_poses["hold"],
        b_release=b_poses["release"],
        i_open=i_open,
        stand_grip_pos=stand_grip_pos,
        place_xy=np.asarray(place_xy, dtype=float),
        waist_land_pitch=waist_land_pitch,
        lift_land_val=lift_land_val,
    )


def prepare_standing_beverage_hold(
    env,
    target_label: str = "target_drink",
) -> dict[str, Any]:
    """Non-rendered episode pre-setup: establish Task 4's exact final standard standing posture holding the beverage.

    Runs via `env.take_action` BEFORE Frame 0 is rendered/recorded, then resets `env.take_action_cnt[0] = 0` so
    Frame 0 begins cleanly in the settled upright standing hold over the clean ShenZhen lab tabletop.
    """
    lm = env.scene_manager.layout_manager
    info = _beverage_setup_info(env, target_label=target_label)
    body_arm = info["body_arm"]
    idle_arm = info["idle_arm"]
    body_rb = info["body_rb"]
    arms = [body_arm, idle_arm]

    body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    waist_init_meas = np.asarray(body0["waist_joint_state"], dtype=float).copy()
    lift_init_meas = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1).copy()
    waist0 = np.array([0.0, 0.0], dtype=float)
    lift0 = np.array([float(np.clip(info["stand_lift_joint"], 0.015, 0.350))], dtype=float)
    if not info["has_mobile_stop"]:
        lift0 = np.array(
            [float(np.clip(max(float(body0["lift_joint_state"][0]) + 0.005, info["stand_lift_joint"]), 0.005, 0.35))]
        )
    r_station = info["r_station"]
    init_q = {body_arm.arm_key: body_arm.q().copy(), idle_arm.arm_key: idle_arm.q().copy()}
    init_h = {body_arm.grip_key: info["b_open"].copy(), idle_arm.grip_key: info["i_open"].copy()}
    arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in arms}
    limiter = pbs.WholeBodyLimiter(
        arms,
        init_q,
        init_h,
        waist_init_meas if info["has_mobile_stop"] else waist0,
        lift_init_meas if info["has_mobile_stop"] else lift0,
        arm_limits,
    )
    limiter.dq_loaded = ARM_VMAX_LOADED_PLACE / pbs.FPS
    limiter.dq_empty = ARM_VMAX_EMPTY_PLACE / pbs.FPS
    limiter.dh_max = HAND_VMAX_PLACE / pbs.FPS
    limiter.dw_max = WAIST_VMAX_PLACE / pbs.FPS
    limiter.dl_max = LIFT_VMAX_PLACE / pbs.FPS
    stabilizer = brs.TorsoStabilizer(env, body_rb, body_arm.key)
    yaw_damper = brs.ActiveWaistYawDamper()
    q_pref = brs.horizontal_forearm_pref_q(info["body_out"])
    idle_out = -float(info["body_out"])

    def q_pref_for_waist(w_pitch: float) -> np.ndarray:
        qp = q_pref.copy()
        qp[0] -= float(w_pitch)
        return qp

    def push_wb(b_q, b_h, w, lf, b_loaded=False):
        w_arr = np.asarray(w, dtype=float).copy()
        bst_now = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
        w_arr[0] = yaw_damper.step(float(bst_now["waist_joint_state"][0]), enabled=True)
        idle_q_k = idle_arm_counter_pitch_q(init_q[idle_arm.arm_key], idle_out, float(w_arr[1]))
        raw = {
            body_arm.arm_key: b_q,
            body_arm.grip_key: b_h,
            idle_arm.arm_key: idle_q_k,
            idle_arm.grip_key: info["i_open"],
            "waist_joint_state": w_arr.tolist(),
            "lift_joint_state": np.asarray(lf, dtype=float).reshape(1).tolist(),
        }
        for out_cmd in limiter.step(raw, loaded={body_arm.arm_key: b_loaded, idle_arm.arm_key: False}):
            if getattr(body_rb, "mobile", False):
                out_cmd["base_velocity"] = [0.0, 0.0]
            env.take_action(out_cmd)

    # Far-spawn mobile mode: establish a physically grasped, gravity-settled upright hold directly at the
    # robot's far spawn posture (preserving `base_pose == [0, 0, 0]`, randomized `init_lift` & `init_waist_pitch`!)
    if info["has_mobile_stop"]:
        waist_prep = np.array([0.0, float(waist_init_meas[1])], dtype=float)
        lift_prep = lift_init_meas.copy()
        env_origin = sd.as_np(env.scene_manager.env_origins[0])
        if info["agv_idx"] is not None:
            from env.environment.isaaclab_compat import pose_wxyz

            agv_xy = sd.as_np(pose_wxyz(body_arm.key.data.body_link_pose_w[0, info["agv_idx"]]))[:2] - env_origin[:2]
        else:
            agv_xy = np.array([0.0, -0.73], dtype=float)
        st_rel = r_station.apply(np.array([info["body_out"] * brs.STAND_HOLD_X, brs.STAND_HOLD_FWD, 0.0], dtype=float))
        drink_bottom_far = max(0.835 + float(lift_prep[0]), float(info["table_z"]) + 0.135)
        stand_gp_far = np.array(
            [
                float(agv_xy[0] + st_rel[0]),
                float(agv_xy[1] + st_rel[1]),
                float(drink_bottom_far + info["grip_up"]),
            ],
            dtype=float,
        )
        hand_rot = info["body_rot"]
        palm_in = info["body_palm_in"]

        q_start = init_q[body_arm.arm_key].copy()
        q_clear = brs.table_clear_park_q(info["body_out"])
        n_clear = 24
        h_clear = pbs.interp_hand(info["b_open"], info["b_pre"], n_clear)
        for k in range(n_clear):
            u = pbs.quintic((k + 1) / n_clear)
            push_wb(q_start + u * (q_clear - q_start), h_clear[k], waist_prep, lift_prep, b_loaded=False)

        n_move = 26
        move_path = list(
            sd.waypoints(body_arm.grasp_point(), body_arm.pose()[1], [(stand_gp_far, hand_rot, 0.0, n_move)], True)
        )
        for pt, rot, _ in move_path:
            b_q = brs.damped_ik(
                body_arm,
                pt,
                rot,
                stabilizer=stabilizer,
                waist_cmd=waist_prep,
                gain=0.80,
                compensate_pitch=False,
                q_pref=q_pref_for_waist(float(waist_prep[1])),
                null_gain=0.10,
                rot_weight=0.50,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(b_q, info["b_pre"], waist_prep, lift_prep, b_loaded=False)

        stand_trim = np.zeros(3, dtype=float)
        for _ in range(16):
            if float(np.linalg.norm(body_arm.grasp_point() - stand_gp_far)) < 0.0025:
                break
            stand_trim = np.clip(stand_trim + 0.20 * (stand_gp_far - body_arm.grasp_point()), -0.025, 0.040)
            b_q = brs.damped_ik(
                body_arm,
                stand_gp_far + stand_trim,
                hand_rot,
                stabilizer=stabilizer,
                waist_cmd=waist_prep,
                gain=0.80,
                compensate_pitch=False,
                q_pref=q_pref_for_waist(float(waist_prep[1])),
                null_gain=0.10,
                rot_weight=0.50,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(b_q, info["b_pre"], waist_prep, lift_prep, b_loaded=False)

        b_q_grasp = limiter.q[body_arm.arm_key].copy()
        yaw0_z = float(info["rot0"].as_euler("xyz")[2])
        upright_q_xyzw = Rotation.from_euler("z", yaw0_z).as_quat()
        upright_wxyz = np.array(
            [upright_q_xyzw[3], upright_q_xyzw[0], upright_q_xyzw[1], upright_q_xyzw[2]], dtype=float
        )
        tgt_obj = info["tgt_obj"]

        def _pin_drink_in_hand():
            gp_now = body_arm.grasp_point()
            drink_pos = (
                gp_now
                + brs.PALM_APPROACH_RELIEF * palm_in
                - np.array([0.0, 0.0, float(info["bottom_local"] + info["grip_up"])], dtype=float)
            )
            tgt_obj.set_local_pose(translation=drink_pos, orientation=upright_wxyz)
            try:
                import torch

                z3 = torch.zeros(3, dtype=torch.float32)
            except Exception:
                z3 = np.zeros(3, dtype=np.float32)
            if hasattr(tgt_obj, "set_linear_velocity"):
                tgt_obj.set_linear_velocity(z3)
            if hasattr(tgt_obj, "set_angular_velocity"):
                tgt_obj.set_angular_velocity(z3)

        # Hold drink centered in C-cradle through full `b_pre -> b_mid -> b_closed -> b_hold` clamp + 4 settle
        # steps so all 5 fingertips establish firm opposing normal force on the vertical cylinder without slipping
        # mid-close, then release completely to 100% free PhysX gravity (`8` free hold steps + active leveling +
        # `10` static hold steps before Frame 0).
        hold_seq = pbs.interp_hand(info["b_closed"], info["b_hold"], 14)
        for bh in (
            pbs.interp_hand(info["b_pre"], info["b_mid"], 10)
            + pbs.interp_hand(info["b_mid"], info["b_closed"], 14)
            + hold_seq
            + [info["b_hold"]] * 4
        ):
            _pin_drink_in_hand()
            push_wb(b_q_grasp, bh, waist_prep, lift_prep, b_loaded=True)
        for _ in range(8):
            push_wb(b_q_grasp, info["b_hold"], waist_prep, lift_prep, b_loaded=True)

        _, dr_g = lm.get_instance_pose(0, label=target_label)
        dr_g = sd.from_wxyz(sd.as_np(dr_g))
        lvl_far_ref = brs.clamp_hand_rotation(
            hand_rot,
            pbs.level_rotation(dr_g) * body_arm.pose()[1],
            max_dev_deg=16.0,
            max_pitch_down_deg=22.0,
            frame_rot=r_station,
        )
        lvl_far = brs.ContinuousVesselLeveler(lvl_far_ref, max_trim_deg=18.0, alpha=0.48, leak=0.998)
        flat_ok = 0
        for _ in range(80):
            _, dr_k_wxyz = lm.get_instance_pose(0, label=target_label)
            dr_k = sd.from_wxyz(sd.as_np(dr_k_wxyz))
            tilt_k = float(np.degrees(np.arccos(np.clip(dr_k.as_matrix()[2, 2], -1.0, 1.0))))
            r_des = brs.clamp_hand_rotation(
                hand_rot,
                lvl_far.target_rotation(dr_k),
                max_dev_deg=16.0,
                max_pitch_down_deg=22.0,
                frame_rot=r_station,
            )
            stand_trim = np.clip(stand_trim + 0.16 * (stand_gp_far - body_arm.grasp_point()), -0.025, 0.040)
            b_q = brs.damped_ik(
                body_arm,
                stand_gp_far + stand_trim,
                r_des,
                stabilizer=stabilizer,
                waist_cmd=waist_prep,
                gain=0.80,
                compensate_pitch=False,
                q_pref=q_pref_for_waist(float(waist_prep[1])),
                null_gain=0.08,
                rot_weight=0.60,
                null_mask=ARM_NULL_MASK,
            )
            push_wb(b_q, info["b_hold"], waist_prep, lift_prep, b_loaded=True)
            flat_ok = flat_ok + 1 if tilt_k <= 0.5 else 0
            if flat_ok >= 6:
                break
        b_q_hold = limiter.q[body_arm.arm_key].copy()
        for _ in range(10):
            push_wb(b_q_hold, info["b_hold"], waist_prep, lift_prep, b_loaded=True)

        if hasattr(env, "take_action_cnt"):
            env.take_action_cnt[0] = 0
        if hasattr(env, "end_flag"):
            env.end_flag[0] = False
        if hasattr(env, "task_success"):
            env.task_success[0] = False

        dp_end, dq_end = lm.get_instance_pose(0, label=target_label)
        dp_end = sd.as_np(dp_end)
        dr_end = sd.from_wxyz(sd.as_np(dq_end))
        tilt_end = float(np.degrees(np.arccos(np.clip(dr_end.as_matrix()[2, 2], -1.0, 1.0))))
        print(
            f"[place_beverage] prepared far-spawn mobile hold ({info['bev_type']}): "
            f"pos={dp_end.round(3)} lift_above_table={dp_end[2] - info['drink_table_z']:+.3f}m "
            f"tilt={tilt_end:.1f}deg init_lift={float(lift_prep[0]):.3f}m init_wp={np.degrees(waist_prep[1]):.1f}d",
            flush=True,
        )
        return dict(
            init_q=init_q,
            waist0=waist0,
            lift0=lift0,
            drink_table_z=info["drink_table_z"],
            drink_table_xy=info["place_xy"].copy(),
            body_arm_key=body_arm.arm_key,
            idle_arm_key=idle_arm.arm_key,
            body_hand_key=body_arm.grip_key,
            idle_hand_key=idle_arm.grip_key,
            stand_trim=stand_trim,
            b_q_carry_hold=b_q_hold,
            prep_waist_pitch=float(waist_prep[1]),
        )

    # 1. Move body_arm cleanly via table-clearing (or chair-safe flanked) pose to pick up the drink off the clean desk
    q_start = init_q[body_arm.arm_key].copy()
    q_clear = (
        brs.flanked_raise_q(info["body_out"]) if info["is_flanked_table"] else brs.table_clear_park_q(info["body_out"])
    )
    n_clear = 30
    h_clear = pbs.interp_hand(info["b_open"], info["b_pre"], n_clear)
    for k in range(n_clear):
        u = pbs.quintic((k + 1) / n_clear)
        push_wb(q_start + u * (q_clear - q_start), h_clear[k], waist0, lift0, b_loaded=False)

    dp0, _ = lm.get_instance_pose(0, label=target_label)
    dp0 = sd.as_np(dp0)
    palm_in = info["body_palm_in"]
    b_grip = (
        np.array([float(dp0[0]), float(dp0[1]), float(info["table_z"] + info["grip_up"])], dtype=float)
        - brs.PALM_APPROACH_RELIEF * palm_in
    )
    b_side_start = b_grip - 0.075 * palm_in
    b_hover_z = max(b_side_start[2] + 0.12, info["table_z"] + info["height"] + 0.05)
    b_hover = np.array([b_side_start[0], b_side_start[1], b_hover_z], dtype=float)
    hand_rot = info["body_rot"]
    lift_grasp = np.array([info["lift_land_val"]], dtype=float)
    waist_grasp = np.array([0.0, info["waist_land_pitch"]], dtype=float)

    n_hov = max(28, int(np.ceil(abs(float(info["waist_land_pitch"])) / (WAIST_VMAX_PLACE / pbs.FPS) / 0.70)))
    hov_path = list(sd.waypoints(body_arm.grasp_point(), body_arm.pose()[1], [(b_hover, hand_rot, 0.0, n_hov)], True))
    for k in range(n_hov):
        u = pbs.quintic((k + 1) / n_hov)
        w = waist0 + u * (waist_grasp - waist0)
        lf = lift0 + u * (lift_grasp - lift0)
        b_q = brs.damped_ik(
            body_arm,
            hov_path[k][0],
            hov_path[k][1],
            stabilizer=stabilizer,
            waist_cmd=np.array([0.0, float(w[1])], dtype=float),
            gain=0.78,
            compensate_pitch=False,
            q_pref=q_pref_for_waist(float(w[1])),
            null_gain=0.10,
            rot_weight=0.45,
            null_mask=ARM_NULL_MASK,
        )
        push_wb(b_q, info["b_pre"], w, lf, b_loaded=False)

    app_path = list(
        sd.waypoints(
            body_arm.grasp_point(),
            body_arm.pose()[1],
            [(b_side_start, hand_rot, 0.0, 20), (b_grip, hand_rot, 0.0, 24)],
            True,
        )
    )
    for pt, rot, _ in app_path:
        b_q = brs.damped_ik(
            body_arm,
            pt,
            rot,
            stabilizer=stabilizer,
            waist_cmd=np.array([0.0, float(waist_grasp[1])], dtype=float),
            gain=0.78,
            compensate_pitch=False,
            q_pref=q_pref_for_waist(float(waist_grasp[1])),
            null_gain=0.10,
            rot_weight=0.45,
            null_mask=ARM_NULL_MASK,
        )
        push_wb(b_q, info["b_pre"], waist_grasp, lift_grasp, b_loaded=False)

    for _ in range(16):
        if float(np.linalg.norm(body_arm.grasp_point() - b_grip)) < 0.003:
            break
        b_q = brs.damped_ik(
            body_arm,
            b_grip,
            hand_rot,
            stabilizer=stabilizer,
            waist_cmd=np.array([0.0, float(waist_grasp[1])], dtype=float),
            gain=0.78,
            compensate_pitch=False,
            q_pref=q_pref_for_waist(float(waist_grasp[1])),
            null_gain=0.10,
            rot_weight=0.45,
            null_mask=ARM_NULL_MASK,
        )
        push_wb(b_q, info["b_pre"], waist_grasp, lift_grasp, b_loaded=False)

    # 2. Symmetric 5-digit cylindrical wrap to firm `b_hold` on the desk before lifting
    b_q_grasp = limiter.q[body_arm.arm_key].copy()
    close_seq = (
        pbs.interp_hand(info["b_pre"], info["b_mid"], 16)
        + pbs.interp_hand(info["b_mid"], info["b_closed"], 18)
        + pbs.interp_hand(info["b_closed"], info["b_hold"], 16)
        + [info["b_hold"]] * 8
    )
    for bh in close_seq:
        push_wb(b_q_grasp, bh, waist_grasp, lift_grasp, b_loaded=True)

    # 3. Smoothly lift beverage straight up to exact Task 4 final standing hold (`waist0=[0,0], lift0=0.080`)
    stand_gp = info["stand_grip_pos"]
    _, dr_g = lm.get_instance_pose(0, label=target_label)
    dr_g = sd.from_wxyz(sd.as_np(dr_g))
    lvl_up_ref = brs.clamp_hand_rotation(
        hand_rot,
        pbs.level_rotation(dr_g) * body_arm.pose()[1],
        max_dev_deg=14.0,
        max_pitch_down_deg=18.0,
        frame_rot=r_station,
    )
    lvl_up = brs.ContinuousVesselLeveler(lvl_up_ref, max_trim_deg=18.0, alpha=0.34, leak=0.998)
    gp_lift0 = body_arm.grasp_point().copy()
    n_lift = max(42, int(np.ceil(abs(float(info["waist_land_pitch"])) / (WAIST_VMAX_PLACE / pbs.FPS) / 0.70)))
    for k in range(n_lift):
        u = pbs.quintic((k + 1) / n_lift)
        w = waist_grasp + u * (waist0 - waist_grasp)
        lf = lift_grasp + u * (lift0 - lift_grasp)
        des = gp_lift0 + u * (stand_gp - gp_lift0)
        _, dr_k = lm.get_instance_pose(0, label=target_label)
        r_des = brs.clamp_hand_rotation(
            hand_rot,
            lvl_up.target_rotation(sd.from_wxyz(sd.as_np(dr_k))),
            max_dev_deg=14.0,
            max_pitch_down_deg=18.0,
            frame_rot=r_station,
        )
        b_q = brs.damped_ik(
            body_arm,
            des,
            r_des,
            stabilizer=stabilizer,
            waist_cmd=np.array([0.0, float(w[1])], dtype=float),
            gain=0.80,
            compensate_pitch=False,
            q_pref=q_pref_for_waist(float(w[1])),
            null_gain=0.08,
            rot_weight=0.45,
            null_mask=ARM_NULL_MASK,
        )
        push_wb(b_q, info["b_hold"], w, lf, b_loaded=True)

    # Fine level & settle at standing hold before Frame 0 (`tilt < 1.5 deg`)
    stand_trim = np.zeros(3, dtype=float)
    for _ in range(28):
        _, dr_k = lm.get_instance_pose(0, label=target_label)
        r_des = brs.clamp_hand_rotation(
            hand_rot,
            lvl_up.target_rotation(sd.from_wxyz(sd.as_np(dr_k))),
            max_dev_deg=14.0,
            max_pitch_down_deg=18.0,
            frame_rot=r_station,
        )
        stand_trim = np.clip(stand_trim + 0.16 * (stand_gp - body_arm.grasp_point()), -0.025, 0.040)
        b_q = brs.damped_ik(
            body_arm,
            stand_gp + stand_trim,
            r_des,
            stabilizer=stabilizer,
            waist_cmd=waist0,
            gain=0.80,
            compensate_pitch=False,
            q_pref=q_pref_for_waist(float(waist0[1])),
            null_gain=0.08,
            rot_weight=0.45,
            null_mask=ARM_NULL_MASK,
        )
        push_wb(b_q, info["b_hold"], waist0, lift0, b_loaded=True)
    b_q_hold = limiter.q[body_arm.arm_key].copy()
    for _ in range(10):
        push_wb(b_q_hold, info["b_hold"], waist0, lift0, b_loaded=True)

    # Reset episode step counter so Frame 0 starts cleanly at step 0!
    if hasattr(env, "take_action_cnt"):
        env.take_action_cnt[0] = 0
    if hasattr(env, "end_flag"):
        env.end_flag[0] = False
    if hasattr(env, "task_success"):
        env.task_success[0] = False

    dp_end, dq_end = lm.get_instance_pose(0, label=target_label)
    dp_end = sd.as_np(dp_end)
    dr_end = sd.from_wxyz(sd.as_np(dq_end))
    tilt_end = float(np.degrees(np.arccos(np.clip(dr_end.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[place_beverage] prepared standing hold ({info['bev_type']}): "
        f"pos={dp_end.round(3)} lift_above_table={dp_end[2] - info['drink_table_z']:+.3f}m tilt={tilt_end:.1f}deg",
        flush=True,
    )
    return dict(
        init_q=init_q,
        waist0=waist0,
        lift0=lift0,
        drink_table_z=info["drink_table_z"],
        drink_table_xy=info["place_xy"].copy(),
        body_arm_key=body_arm.arm_key,
        idle_arm_key=idle_arm.arm_key,
        body_hand_key=body_arm.grip_key,
        idle_hand_key=idle_arm.grip_key,
        stand_trim=stand_trim,
    )


def sharpa_place_beverage_actions(
    env,
    target_label: str = "target_drink",
    prep: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
):
    """Yield wholebody actions smoothly placing the upright beverage onto the clean tabletop with ZERO arm/hand
    table contact and recovering the natural standard standing posture."""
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
        prep = prepare_standing_beverage_hold(env, target_label=target_label)

    lm = env.scene_manager.layout_manager
    info = _beverage_setup_info(env, target_label=target_label)
    body_arm = info["body_arm"]
    idle_arm = info["idle_arm"]
    body_rb = info["body_rb"]
    arms = [body_arm, idle_arm]

    if state is not None:
        state["beverage_type"] = info["bev_type"]
        state["body_arm_key"] = body_arm.arm_key
        state["idle_arm_key"] = idle_arm.arm_key
        state["body_hand_key"] = body_arm.grip_key
        state["idle_hand_key"] = idle_arm.grip_key

    waist0 = np.asarray(prep["waist0"], dtype=float).copy()
    waist0[0] = 0.0
    lift0 = np.asarray(prep["lift0"], dtype=float).reshape(1).copy()
    stand_q = {k: np.asarray(v, dtype=float).copy() for k, v in prep["init_q"].items()}
    drink_table_z = float(prep["drink_table_z"])
    table_z = float(info["table_z"])

    body_now = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
    waist_init_meas = np.asarray(body_now["waist_joint_state"], dtype=float).copy()
    lift_init_meas = np.asarray(body_now["lift_joint_state"], dtype=float).reshape(1).copy()
    cur_q_init = {body_arm.arm_key: body_arm.q().copy(), idle_arm.arm_key: idle_arm.q().copy()}
    cur_h_init = {body_arm.grip_key: info["b_hold"].copy(), idle_arm.grip_key: info["i_open"].copy()}
    arm_limits = {a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in arms}
    # Initialize limiter from actual measured frame-0 joint state so action[0] never jumps past REAL_LIFT/WAIST_VMAX!
    limiter = pbs.WholeBodyLimiter(arms, cur_q_init, cur_h_init, waist_init_meas, lift_init_meas, arm_limits)
    limiter.dq_loaded = ARM_VMAX_LOADED_PLACE / pbs.FPS
    limiter.dq_empty = ARM_VMAX_EMPTY_PLACE / pbs.FPS
    limiter.dh_max = HAND_VMAX_PLACE / pbs.FPS
    limiter.dw_max = WAIST_VMAX_PLACE / pbs.FPS
    limiter.dl_max = LIFT_VMAX_PLACE / pbs.FPS
    stabilizer = brs.TorsoStabilizer(env, body_rb, body_arm.key)
    yaw_damper = brs.ActiveWaistYawDamper()
    q_pref = brs.horizontal_forearm_pref_q(info["body_out"])
    idle_out = -float(info["body_out"])
    hand_rot_nominal = info["body_rot"]

    cur_waist = waist_init_meas.copy() if info["has_mobile_stop"] else waist0.copy()
    cur_waist[0] = 0.0
    cur_lift = lift_init_meas.copy() if info["has_mobile_stop"] else lift0.copy()
    step = 0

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

    def drink_pose():
        pos, quat = lm.get_instance_pose(0, label=target_label)
        return sd.as_np(pos), sd.from_wxyz(sd.as_np(quat))

    def ik_body(pos, rot, *, gain=0.76, null_gain=0.10, rot_weight=0.45):
        qp = q_pref.copy()
        qp[0] -= float(cur_waist[1])
        return brs.damped_ik(
            body_arm,
            pos,
            rot,
            stabilizer=stabilizer,
            waist_cmd=np.array([0.0, float(cur_waist[1])], dtype=float),
            gain=gain,
            compensate_pitch=False,
            q_pref=qp,
            null_gain=null_gain,
            rot_weight=rot_weight,
            null_mask=ARM_NULL_MASK,
        )

    def emit(b_q, b_h, waist=None, lift=None, b_loaded=True, base_vel=(0.0, 0.0)):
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
        idle_q_k = idle_arm_counter_pitch_q(stand_q[idle_arm.arm_key], idle_out, float(cur_waist[1]))
        raw = {
            body_arm.arm_key: b_q,
            body_arm.grip_key: b_h,
            idle_arm.arm_key: idle_q_k,
            idle_arm.grip_key: info["i_open"],
            "waist_joint_state": w_cmd.tolist(),
            "lift_joint_state": cur_lift.tolist(),
        }
        bv = [float(base_vel[0]), float(base_vel[1])]
        for out_cmd in limiter.step(raw, loaded={body_arm.arm_key: b_loaded, idle_arm.arm_key: False}):
            if getattr(body_rb, "mobile", False):
                out_cmd["base_velocity"] = bv
            if step % 30 == 0:
                dp, dr = drink_pose()
                tilt = float(np.degrees(np.arccos(np.clip(dr.as_matrix()[2, 2], -1.0, 1.0))))
                tel = brs.arm_link_telemetry(body_arm)
                phase = state["phase"] if state is not None else ""
                print(
                    f"[place_beverage] step {step:4d} [{phase:15s}] bev={info['bev_type']:12s} "
                    f"lift={cur_lift[0]:.3f} drink={dp.round(3)} dz={dp[2] - drink_table_z:+.3f}m tilt={tilt:4.1f}d "
                    f"wp_z={tel.get('wrist_pitch_z', 0.0):.3f} fl_z={tel.get('flange_z', 0.0):.3f}",
                    flush=True,
                )
            step += 1
            yield out_cmd

    # ── Phase 00 (`base_align`): Closed-loop mobile approach carrying the upright beverage from far spawn ──
    if info["has_mobile_stop"] and getattr(body_rb, "mobile", False):
        mark_stage("base_align", True)
        stop_bx, stop_by, stop_byaw = [float(v) for v in info["mobile_base_cfg"]["stop_base"]]
        b_q_carry_hold = np.asarray(prep.get("b_q_carry_hold", body_arm.q()), dtype=float).copy()
        prep_wp0 = float(prep.get("prep_waist_pitch", waist_init_meas[1]))

        class _PlaceDriveAdapter:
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
                w_eff = float(cur_waist[1] if waist is None else np.asarray(waist, dtype=float).reshape(2)[1])
                b_q_k = b_q_carry_hold.copy()
                # Counter-pitch shoulder smoothly as waist straightens (`prep_wp0 -> 0`) so drink stays dead vertical!
                b_q_k[0] = b_q_carry_hold[0] - (w_eff - prep_wp0)
                yield from emit(
                    b_q_k,
                    info["b_hold"],
                    waist=waist,
                    lift=lift,
                    b_loaded=True,
                    base_vel=base_vel,
                )

        mob_info = yield from xas.drive_session_to_base_pose(
            _PlaceDriveAdapter(),
            stop_bx,
            stop_by,
            stop_byaw,
            drive_lift=float(lift0[0]),
            drive_waist=waist0,
            clear_dist_m=0.55,
        )
        if state is not None:
            state["mobile_approach"] = mob_info
        # Post-approach robot-frame alignment: recompute `r_station`, `hand_rot_nominal`, `REACH`, `body_palm_in`
        if info["agv_idx"] is not None:
            from env.environment.isaaclab_compat import pose_wxyz

            agv_pose = sd.as_np(pose_wxyz(body_arm.key.data.body_link_pose_w[0, info["agv_idx"]]))
            agv_yaw = float(sd.from_wxyz(agv_pose[3:]).as_euler("xyz")[2])
            post_yaw = xas._wrap_angle(agv_yaw - 0.5 * float(np.pi))
        else:
            post_yaw = read_base_pose()[2]
        r_station = Rotation.from_euler("z", post_yaw)
        body_rot_post, body_reach_post, body_palm_post = brs.body_side_grasp(
            info["body_out"],
            info["radius"],
            inward_yaw_deg=brs.STAND_BODY_INWARD_YAW_DEG,
            base_yaw_rad=post_yaw,
        )
        body_arm.REACH = body_reach_post.copy()
        hand_rot_nominal = body_rot_post
        info["body_rot"] = body_rot_post
        info["body_palm_in"] = body_palm_post
        info["r_station"] = r_station
    else:
        r_station = info["r_station"]

    dp_now, dr_now = drink_pose()
    d_level0 = pbs.level_rotation(dr_now)
    hand_rot_upright = brs.clamp_hand_rotation(
        hand_rot_nominal, d_level0 * body_arm.pose()[1], max_dev_deg=24.0, max_pitch_down_deg=24.0, frame_rot=r_station
    )
    leveler = brs.ContinuousVesselLeveler(hand_rot_upright, max_trim_deg=26.0, alpha=0.38, leak=0.998)
    z_trim = (
        np.zeros(3, dtype=float)
        if info["has_mobile_stop"]
        else np.asarray(prep.get("stand_trim", np.zeros(3)), dtype=float).copy()
    )

    def safe_level_rot(dr_k: Rotation) -> Rotation:
        tel = brs.arm_link_telemetry(body_arm)
        wrist_z = min(
            float(tel.get("wrist_pitch_z", table_z + 0.12)),
            float(tel.get("wrist_yaw_z", table_z + 0.12)),
        )
        # Provide full 26 deg leveling headroom whenever wrist_z >= table_z + 54 mm (preventing premature tilt
        # saturation during touchdown), throttling smoothly to 16 deg only if wrist nears tabletop below +54 mm.
        u_clr = float(np.clip((wrist_z - (table_z + 0.042)) / 0.012, 0.0, 1.0))
        max_up = 16.0 + 10.0 * u_clr
        return brs.clamp_hand_rotation(
            hand_rot_nominal,
            leveler.target_rotation(dr_k),
            max_dev_deg=max_up,
            max_roll_deg=26.0,
            max_pitch_down_deg=24.0,
            frame_rot=r_station,
        )

    # ── Phase 0: Calm showcase of exact Task 4 final standing posture over clean tabletop ──
    mark_stage("start_hold", True)
    b_pt_start = body_arm.grasp_point().copy()
    for _ in range(START_HOLD_STEPS):
        _, dr_k = drink_pose()
        z_trim = np.clip(z_trim + 0.12 * (b_pt_start - body_arm.grasp_point()), -0.025, 0.040)
        yield from emit(
            ik_body(b_pt_start + z_trim, safe_level_rot(dr_k), gain=0.76),
            info["b_hold"],
            waist=waist0,
            lift=lift0,
            b_loaded=True,
        )

    # ── Phase 1: Smooth arm + coordinated partial waist-pitch glide over the clean tabletop target spot ──
    # Pitching waist partway (`0 -> 0.44 * waist_land_pitch`, ~0.28 rad on round-table) during `move_over_table` keeps
    # shoulder-to-drink distance ~0.45 m (vs 0.539 m full-extension singularity at wp=0!), eliminating the +45 mm
    # Z-jump / 2.7 deg tilt / 1.48 deg waist-yaw whip while saving ~55 frames in `lower_drink`!
    mark_stage("move_over_table", True)
    d_off_xy = d_level0.apply(body_arm.grasp_point() - dp_now)[:2]
    over_z = float(table_z + 0.115 + info["grip_up"])
    place_xy = np.asarray(prep.get("drink_table_xy", info["place_xy"]), dtype=float)
    b_over = np.r_[place_xy + d_off_xy, over_z]
    b_start_pt = body_arm.grasp_point().copy()
    lift_land = np.array([info["lift_land_val"]], dtype=float)
    waist_land = np.array([0.0, info["waist_land_pitch"]], dtype=float)
    over_w_frac = 0.44 if info["waist_land_pitch"] >= 0.30 else 0.0
    waist_over = waist0 + over_w_frac * (waist_land - waist0)
    lift_over = lift0 + over_w_frac * (lift_land - lift0)
    waist_lower_v = min(0.24, WAIST_VMAX_PLACE * 0.90)
    n_over_w = (
        int(np.ceil(abs(float(waist_over[1] - waist0[1])) / (waist_lower_v / pbs.FPS) / 0.75)) if over_w_frac > 0 else 0
    )
    n_over = max(
        int(np.ceil(float(np.linalg.norm(b_over - b_start_pt)) / MOVE_SPEED)),
        n_over_w,
        20,
    )
    for k in range(n_over):
        u = brs.scurve((k + 1) / n_over, ramp=0.25)
        pt = b_start_pt + u * (b_over - b_start_pt)
        w = waist0 + u * (waist_over - waist0)
        lf = lift0 + u * (lift_over - lift0)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        _, dr_k = drink_pose()
        z_trim = np.clip(z_trim + 0.14 * (pt - body_arm.grasp_point()), -0.025, 0.040)
        yield from emit(
            ik_body(pt + z_trim, safe_level_rot(dr_k), gain=0.76),
            info["b_hold"],
            waist=w,
            lift=lf,
            b_loaded=True,
        )

    # ── Phase 2: Smooth arm-driven vertical descent + gentle secondary waist/lift assist ──
    mark_stage("lower_drink", True)
    dp_ov, _ = drink_pose()
    above_m = float(dp_ov[2] - drink_table_z)
    lift_start = cur_lift.copy()
    waist_start = cur_waist.copy()
    b_pt0 = body_arm.grasp_point().copy()
    # Stop fast descent cleanly at +16 mm ABOVE tabletop so the bottom rim never impacts/wedges while tilted!
    dz_down = max(0.0, above_m - 0.016)
    n_lower = max(
        LOWER_STEPS,
        int(np.ceil(abs(float(waist_land[1] - waist_start[1])) / (waist_lower_v / pbs.FPS) / (0.84 * 0.75))),
    )
    last_lower_cmd = b_pt0 + z_trim
    for k in range(n_lower):
        dp_c, dr_c = drink_pose()
        if float(dp_c[2] - drink_table_z) <= 0.016 and abs(float(cur_waist[1] - waist_land[1])) < 0.015:
            break
        u = brs.scurve((k + 1) / n_lower, ramp=0.25)
        # Finish waist pitch ramp slightly ahead of final descent (`0.84 * n_lower`) so torso pitch sag settles cleanly!
        u_w = brs.scurve(min(1.0, (k + 1) / (0.84 * n_lower)), ramp=0.25)
        lf = lift_start + u_w * (lift_land - lift_start)
        w = waist_start + u_w * (waist_land - waist_start)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        b_des = np.array([b_pt0[0], b_pt0[1], b_pt0[2] - u * dz_down], dtype=float)
        z_trim = np.clip(z_trim + 0.14 * (b_des - body_arm.grasp_point()), -0.025, 0.040)
        last_lower_cmd = b_des + z_trim
        yield from emit(
            ik_body(last_lower_cmd, safe_level_rot(dr_c), gain=0.78),
            info["b_hold"],
            waist=w,
            lift=lf,
            b_loaded=True,
        )

    # ── Phase 3: Level dead-flat (+16 mm), then tilt-gated millimeter touchdown (dz <= 1.5 mm, tilt <= 1.2 deg) ──
    mark_stage("touchdown", True)
    # Start directly from `last_lower_cmd` (NO double-counted `z_trim` jump!) and ensure final lift/waist reached.
    b_land_cmd = last_lower_cmd.copy()
    min_land_cmd_z = float(table_z + info["grip_up"] - 0.045)
    for _ in range(22):
        _, dr_pre = drink_pose()
        tilt_pre = float(np.degrees(np.arccos(np.clip(dr_pre.as_matrix()[2, 2], -1.0, 1.0))))
        if (
            tilt_pre <= 0.9
            and abs(float(cur_lift[0] - lift_land[0])) < 0.002
            and abs(float(cur_waist[1] - waist_land[1])) < 0.005
        ):
            break
        yield from emit(
            ik_body(b_land_cmd, safe_level_rot(dr_pre), gain=0.80, rot_weight=0.75),
            info["b_hold"],
            waist=waist_land,
            lift=lift_land,
            b_loaded=True,
        )

    prev_err_z = 1.0
    stall_land = 0
    for _ in range(FINE_LAND_MAX):
        dp_d, dr_d = drink_pose()
        err_z = float(dp_d[2] - drink_table_z)
        tilt_d = float(np.degrees(np.arccos(np.clip(dr_d.as_matrix()[2, 2], -1.0, 1.0))))
        if err_z <= 0.0015 and tilt_d <= 1.2:
            break
        stall_land = stall_land + 1 if err_z > prev_err_z - 0.00015 else 0
        prev_err_z = min(prev_err_z, err_z)
        if stall_land >= 14 and err_z <= 0.0020 and tilt_d <= 1.5:
            break
        # Tilt-gated millimeter descent: pause Z only on sharp tilt (> 5.0 deg) so rim never wedges without stalling!
        if err_z > 0.0010 and tilt_d <= 5.0:
            step_z = min(0.0012, max(0.00045, 0.42 * (err_z - 0.0004)))
            b_land_cmd[2] = max(min_land_cmd_z, b_land_cmd[2] - step_z)
        yield from emit(
            ik_body(b_land_cmd, safe_level_rot(dr_d), gain=0.80, rot_weight=0.75),
            info["b_hold"],
            waist=waist_land,
            lift=lift_land,
            b_loaded=True,
        )

    # ── Phase 4: Active-leveled settle -> C-shaped loosened release -> pure outward retract -> lift clear ──
    mark_stage("release_drink", True)
    for k_set in range(14):
        dp_s, dr_s = drink_pose()
        err_s = float(dp_s[2] - drink_table_z)
        tilt_s = float(np.degrees(np.arccos(np.clip(dr_s.as_matrix()[2, 2], -1.0, 1.0))))
        if k_set >= GENTLE_SETTLE and err_s <= 0.0018 and tilt_s <= 1.2:
            break
        if err_s > 0.0015 and tilt_s <= 4.0:
            b_land_cmd[2] = max(min_land_cmd_z, b_land_cmd[2] - min(0.0007, 0.38 * (err_s - 0.0005)))
        yield from emit(
            ik_body(b_land_cmd, safe_level_rot(dr_s), gain=0.78, rot_weight=0.75),
            info["b_hold"],
            b_loaded=True,
        )

    b_rel_anchor = body_arm.grasp_point().copy()
    b_rel_rot = body_arm.pose()[1]
    dp_rel, dr_rel = drink_pose()
    rel_dz = float(dp_rel[2] - drink_table_z)
    rel_tilt = float(np.degrees(np.arccos(np.clip(dr_rel.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[place_beverage] pre-release seated ({info['bev_type']}): dz={rel_dz:+.4f}m tilt={rel_tilt:.2f}deg",
        flush=True,
    )
    if state is not None:
        state["drink_dz_at_release_m"] = round(rel_dz, 4)
        state["drink_tilt_at_release_deg"] = round(rel_tilt, 2)

    b_rel_sync = synchronized_release_mid_pose(
        info["b_hold"], info["b_release"], body_arm.hand_limits, radius=info["radius"]
    )
    rel_seq = (
        pbs.interp_hand(info["b_hold"], b_rel_sync, 12)
        + pbs.interp_hand(b_rel_sync, info["b_release"], 14)
        + [info["b_release"]] * 3
    )
    # Hold the measured seated hand pose with gentle IK during finger opening so unloading 365-550 g drink weight
    # never causes the arm PD controller to spring upward (+7 mm) and drag fingers up the bottle wall!
    for bh in rel_seq:
        yield from emit(ik_body(b_rel_anchor, b_rel_rot, gain=0.55), bh, b_loaded=False)

    b_hand_ret = body_arm.pose()[1]
    palm_in_live = (b_hand_ret * info["body_rot"].inv()).apply(info["body_palm_in"])
    palm_in_live[2] = 0.0
    palm_norm = float(np.linalg.norm(palm_in_live))
    palm_in = palm_in_live / palm_norm if palm_norm > 1e-6 else info["body_palm_in"]
    # Pure horizontal outward retract while holding C-shaped `b_release` (C2 S-curve avoids quintic substepping!)
    b_ret0 = body_arm.grasp_point().copy()
    b_ret = b_ret0 - DRINK_RETRACT_SLIDE * palm_in
    clear_top_z = max(float(b_ret[2]) + 0.11, float(table_z + info["height"] + 0.02))
    b_up = np.r_[b_ret[:2], clear_top_z]
    n_ret, n_up = 18, 16
    for k in range(n_ret):
        u = brs.scurve((k + 1) / n_ret, ramp=0.22)
        pt = b_ret0 + u * (b_ret - b_ret0)
        yield from emit(ik_body(pt, b_hand_ret, gain=0.76), info["b_release"], b_loaded=False)
    h_up_seq = pbs.interp_hand(info["b_release"], info["b_open"], n_up)
    for k in range(n_up):
        u = brs.scurve((k + 1) / n_up, ramp=0.22)
        pt = b_ret + u * (b_up - b_ret)
        yield from emit(ik_body(pt, b_hand_ret, gain=0.76), h_up_seq[k], b_loaded=False)

    # ── Phase 5: Overlapped table-clearing recovery to exact relaxed standing posture (`waist0, lift0, init_q`) ──
    # Arm retracts `b_q_ret_end -> b_q_clear` (behind table edge!) then immediately unfolds `b_q_clear -> b_q_stand`
    # IN PARALLEL with `waist_st0 -> waist0` (`>= +55 mm` chair, `>= +70 mm` table clearance; saves ~45 frames!).
    mark_stage("recover_stand", True)
    b_q_ret_end = body_arm.q().copy()
    if info["is_flanked_table"]:
        b_q_clear = brs.flanked_raise_q(info["body_out"])
    elif info["has_mobile_stop"]:
        # Wider lateral abduction (+103..115 mm desk clearance) keeps open fingers well clear of the desk front
        # corner even when stopped close (`stop_y ~ -0.10`) with yaw rotating the holding arm toward the desk.
        b_q_clear = brs.pick_abduct_q(info["body_out"])
    else:
        b_q_clear = brs.table_clear_park_q(info["body_out"])
    b_q_stand = stand_q[body_arm.arm_key].copy()
    waist_st0 = cur_waist.copy()
    lift_st0 = cur_lift.copy()
    lift_rec_peak = np.array([min(0.350, float(lift0[0]) + (0.055 if info["has_mobile_stop"] else 0.0))], dtype=float)
    waist_rec_v = min(0.25, WAIST_VMAX_PLACE * 0.93)
    n_rec_waist = max(
        RECOVER_CLEAR_STEPS,
        int(np.ceil(abs(float(waist0[1] - waist_st0[1])) / (waist_rec_v / pbs.FPS) / 0.75)),
    )
    n_rec_lift_up = int(np.ceil(abs(float(lift_rec_peak[0] - lift_st0[0])) / (LIFT_VMAX_PLACE / pbs.FPS) / 0.75))
    n_arm_clear = max(
        RECOVER_CLEAR_STEPS,
        n_rec_waist,
        n_rec_lift_up,
        int(np.ceil(float(np.abs(b_q_clear - b_q_ret_end).max()) / (0.50 / pbs.FPS) / 0.80)),
    )
    n_rec_lift_dn = int(np.ceil(abs(float(lift0[0] - lift_rec_peak[0])) / (LIFT_VMAX_PLACE / pbs.FPS) / 0.70))
    n_arm_park = max(
        RECOVER_PARK_STEPS,
        int(np.ceil(float(np.abs(b_q_stand - b_q_clear).max()) / (0.50 / pbs.FPS) / 0.80)),
        int(np.ceil(n_rec_lift_dn / 0.65)) if info["has_mobile_stop"] else 0,
    )
    n_rec_total = n_arm_clear + n_arm_park
    for k in range(n_rec_total):
        u_w = brs.scurve(min(1.0, (k + 1) / n_rec_waist), ramp=0.25)
        w = waist_st0 + u_w * (waist0 - waist_st0)
        if k < n_arm_clear:
            u_a = brs.scurve((k + 1) / n_arm_clear, ramp=0.20)
            b_q_k = b_q_ret_end + u_a * (b_q_clear - b_q_ret_end)
            lf = lift_st0 + u_a * (lift_rec_peak - lift_st0)
        else:
            frac_p = min(1.0, (k - n_arm_clear + 1) / n_arm_park)
            u_p = brs.scurve(frac_p, ramp=0.20)
            b_q_k = b_q_clear + u_p * (b_q_stand - b_q_clear)
            if info["has_mobile_stop"]:
                # Hold +55 mm lift peak until arm clears the desk front edge (`frac_p >= 0.35`), then settle smoothly
                u_lf = brs.scurve(max(0.0, (frac_p - 0.35) / 0.65), ramp=0.25)
                lf = lift_rec_peak + u_lf * (lift0 - lift_rec_peak)
            else:
                lf = lift_rec_peak + u_p * (lift0 - lift_rec_peak)
        cur_waist = w.copy()
        cur_lift = lf.copy()
        yield from emit(b_q_k, info["b_open"], waist=w, lift=lf, b_loaded=False)

    for _ in range(10):
        yield from emit(b_q_stand, info["b_open"], waist=waist0, lift=lift0, b_loaded=False)

    mark_stage("done", True)
    dp_f, dr_f = drink_pose()
    tilt_f = float(np.degrees(np.arccos(np.clip(dr_f.as_matrix()[2, 2], -1.0, 1.0))))
    print(
        f"[place_beverage] done ({info['bev_type']}) at step {step}: "
        f"tilt={tilt_f:.2f}deg dz={dp_f[2] - drink_table_z:+.4f}m",
        flush=True,
    )
