"""scripts/datagen plugin for G1-D Sharpa Wave W01 SE 61D / 66D-mobile wholebody bottle-to-cup water pouring.

Acceptance `sharpa_water_v2` (~330 ml bottle pouring to ~70% / 7 分满 in the 248 ml cup):
- Cup fill ratio lands in `[MIN_CUP_FILL, MAX_CUP_FILL]` (`0.58..0.82`, targeting ~0.68-0.72 / 7 分满) and at least
  `IN_CUP` (0.35) of total water ends inside `target_cup` cavity over the last HOLD frames (with ~45-55% remaining
  cleanly inside `source_bottle`).
- Spilled water (outside both bottle and cup) <= MAX_SPILL (0.08, i.e., in_cup + in_bottle >= 0.92) over last HOLD.
- `source_bottle` returned upright within UPRIGHT_DEG (15 deg) and resting within REST_M (1.5 cm) of start_z.
- `target_cup` held upright within UPRIGHT_DEG (15 deg) and lifted at least CUP_HOLD_MIN_Z (8 cm) above start_z
  (never placed back down on the table after pouring).
- Bottle hand open (bottle_hand_openness > OPEN_SHARE) while cup hand keeps grasping the cup
  (cup_hand_openness <= CUP_HOLD_OPEN_MAX) over the last HOLD frames.
- Standard standing posture recovered over the last HOLD frames: waist within WAIST_STAND_TOL, lift within
  LIFT_STAND_TOL, and empty bottle arm within ARM_STAND_TOL of canonical standing pose.
- All 68 arm/wrist/palm/finger links maintain >= 8.0 mm clearance above the room-transformed tabletop on every frame.

Collect with:
    --task g1d_pour_water_bottle_cup --plugin g1d_pour_water_bottle_cup_sharpa \
    --env-cfg g1d_shenzhen_lab_sharpa_w01_se_water_mobile_wb
"""

from __future__ import annotations

import numpy as np

from scripts.datagen import dexhand_policy
from scripts.datagen.plugins import g1d_pour_beans_plus_sharpa as sharpa_base
from scripts.dexhands import pour_water_sharpa as expert, sharpa_table_clearance as stc
from scripts.g1d import scripted_demo as sd
from scripts.objects import cup_profile

TASK = "g1d_pour_water_bottle_cup"
ACCEPTANCE = "sharpa_water_v2"
STEP_LIM = 2600
RECORD_TO_END = True
TAIL = 25
HOLD = 20
LABELS = ("source_bottle", "target_cup")
IN_CUP = 0.35
MIN_CUP_FILL = 0.58
MAX_CUP_FILL = 0.82
MAX_SPILL = 0.08
UPRIGHT_DEG = 15.0
REST_M = 0.015
CUP_HOLD_MIN_Z = 0.08
OPEN_SHARE = 0.70
CUP_HOLD_OPEN_MAX = 0.68
WAIST_STAND_TOL = 0.06  # rad
LIFT_STAND_TOL = 0.020  # m
ARM_STAND_TOL = 0.10  # rad
MIN_ARM_HAND_TABLE_CLEARANCE_MM = stc.MIN_ARM_HAND_TABLE_CLEARANCE_MM  # 8.0 mm strict tabletop clearance across episode


class Episode:
    def __init__(self, env):
        self.env = env
        self.expert_mode = dexhand_policy.resolve_expert_mode()
        self.lm = env.scene_manager.layout_manager
        self.fluid = self.lm.get_scene_object(0, self.lm.get_instance_name(0, "water"))
        self.profiles = {}
        self.start_z = {}
        start_xy = {}
        for label in LABELS:
            obj = self.lm.get_scene_object(0, self.lm.get_instance_name(0, label))
            scale = float(np.asarray(getattr(obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
            self.profiles[label] = (obj.instance_config["cavity"], scale)
            pos, _ = self.lm.get_instance_pose(0, label=label)
            p = np.asarray(pos.detach().cpu() if hasattr(pos, "detach") else pos, float)
            self.start_z[label] = float(p[2])
            start_xy[label] = p[:2].copy()

        robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
        self.robots_by_key = {env.robot_manager.process_name(r.gripper_name): r for r in robots}
        arms = [sd.Arm(env, r) for r in robots]
        self.arms_by_key = {a.arm_key: a for a in arms}
        self.init_q = {a.arm_key: a.q().copy() for a in arms}
        self.art = arms[0].key
        self.origin = arms[0].origin
        layout = (self.lm.saved_layouts[0] or {}) if getattr(self.lm, "saved_layouts", None) else {}
        gen = layout.get("Generalization") or {}
        self.table_z = float((layout.get("Room") or {}).get("table_height", stc.SHENZHEN_TABLE_Z))
        self.room_pos, self.room_ori = expert.room_pose_from_layout(layout)

        # Determine bottle/cup arm side invariant to mobile-base spawn (prefer Generalization['bottle_side'] or desk)
        bottle_side = str(gen.get("bottle_side", "")).lower()
        if bottle_side in ("left", "right"):
            src_idx = next((i for i, a in enumerate(arms) if a.arm_key.startswith(bottle_side)), 0)
        else:
            desk_tf = stc.room_world_to_desk_transform(self.room_pos, self.room_ori)
            b_pt = np.r_[start_xy["source_bottle"], self.start_z["source_bottle"]]
            if desk_tf is not None:
                r_inv, t_inv = desk_tf
                b_pt = b_pt @ r_inv.T + t_inv
            want_pfx = "left" if b_pt[0] <= 0.0 else "right"
            src_idx = next(
                (i for i, a in enumerate(arms) if a.arm_key.startswith(want_pfx)),
                min(range(len(arms)), key=lambda i: abs(arms[i].grasp_point()[0] - start_xy["source_bottle"][0])),
            )
        tgt_idx = next(i for i in range(len(arms)) if i != src_idx)
        self.default_bottle_arm_key = arms[src_idx].arm_key
        self.default_bottle_hand_key = arms[src_idx].grip_key
        self.default_cup_hand_key = arms[tgt_idx].grip_key

        self.body_rb = next((r for r in robots if hasattr(r, "body_dims")), None)
        if self.body_rb is not None:
            body0 = env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
            raw_w0 = np.asarray(body0["waist_joint_state"], dtype=float).copy()
            raw_l0 = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1).copy()
            stand_w, stand_l = expert.canonical_stand_posture(self.table_z, raw_w0, raw_l0, layout)
            self.waist0 = stand_w
            self.lift0 = float(stand_l[0])
        else:
            self.waist0 = np.zeros(2, dtype=float)
            self.lift0 = 0.0

        self._using_actions = False
        self.hand_open = np.zeros(2, dtype=float)
        self.bottle_hand_open = 0.0
        self.cup_hand_open = 1.0
        self.state: dict = {}
        self.reject = None
        self.phase_trace: list[str] = []
        self.min_clearance_info: dict = {"mm": 999.0, "link": "none", "phase": "", "step": -1}
        self.history: dict[str, list] = {
            "in_bottle": [],
            "in_cup": [],
            "spilled": [],
            "bottle_tilt": [],
            "cup_tilt": [],
            "bottle_dz": [],
            "cup_dz": [],
            "hand_openness": [],
            "bottle_hand_openness": [],
            "cup_hand_openness": [],
            "waist_err": [],
            "waist_yaw_deg": [],
            "lift_err": [],
            "bottle_arm_err": [],
            "cup_fill_ratio": [],
            "arm_hand_table_clearance_mm": [],
        }

    def _openness_for(self, action: dict, key: str) -> float:
        rb = self.robots_by_key.get(key)
        if rb is not None and hasattr(rb, "hand_openness"):
            return float(rb.hand_openness(action[key]))
        return float(np.asarray(action[key], float).reshape(-1).mean())

    def _measured_openness(self, key: str) -> float:
        rb = self.robots_by_key.get(key)
        if rb is None:
            return 0.0
        idx = getattr(rb, "gripper_joint_indices", None)
        if idx is not None and hasattr(self.art, "data") and hasattr(self.art.data, "joint_pos"):
            q_raw = self.art.data.joint_pos[0, idx]
            q = np.asarray(q_raw.detach().cpu() if hasattr(q_raw, "detach") else q_raw, dtype=float)
            if hasattr(rb, "hand_openness"):
                return float(rb.hand_openness(q))
            return float(q.reshape(-1).mean())
        return 0.0

    def actions(self):
        self._using_actions = True
        for action in expert.sharpa_pour_water_actions(self.env, state=self.state):
            b_key = self.state.get("bottle_hand_key", self.default_bottle_hand_key)
            c_key = self.state.get("cup_hand_key", self.default_cup_hand_key)
            vals = [self._openness_for(action, key) for key in sharpa_base.hand_keys(action)]
            self.hand_open = np.asarray(vals, dtype=float)
            self.bottle_hand_open = self._openness_for(action, b_key) if b_key in action else 0.0
            self.cup_hand_open = self._openness_for(action, c_key) if c_key in action else 1.0
            yield action

    def _pose(self, label):
        pos, quat = self.lm.get_instance_pose(0, label=label)
        p = np.asarray(pos.detach().cpu() if hasattr(pos, "detach") else pos, float)
        q = np.asarray(quat.detach().cpu() if hasattr(quat, "detach") else quat, float)
        return p, q

    def step(self):
        if not self._using_actions:
            b_key = self.state.get("bottle_hand_key", self.default_bottle_hand_key)
            c_key = self.state.get("cup_hand_key", self.default_cup_hand_key)
            self.bottle_hand_open = self._measured_openness(b_key)
            self.cup_hand_open = self._measured_openness(c_key)
            self.hand_open = np.asarray([self._measured_openness(k) for k in sorted(self.robots_by_key)], dtype=float)

        pts = np.asarray(self.fluid.get_particle_positions()[0], dtype=float).reshape(-1, 3)
        pts = pts @ cup_profile.rotation(self.fluid.init_ori).T + np.asarray(self.fluid.init_pos, float)
        bp, bq = self._pose("source_bottle")
        cp, cq = self._pose("target_cup")
        in_b = cup_profile.in_cavity(pts, bp, bq, *self.profiles["source_bottle"])
        in_c = cup_profile.in_cavity(pts, cp, cq, *self.profiles["target_cup"])
        in_bottle = float(in_b.mean())
        in_cup = float(in_c.mean())
        spilled = float((~(in_b | in_c)).mean())
        b_tilt = float(np.degrees(np.arccos(np.clip(cup_profile.rotation(bq)[2, 2], -1.0, 1.0))))
        c_tilt = float(np.degrees(np.arccos(np.clip(cup_profile.rotation(cq)[2, 2], -1.0, 1.0))))
        b_dz = abs(float(bp[2]) - self.start_z["source_bottle"])
        c_dz = float(cp[2]) - self.start_z["target_cup"]  # signed lift above start_z

        if self.body_rb is not None:
            body = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
            waist = np.asarray(body["waist_joint_state"], dtype=float)
            lift = float(np.asarray(body["lift_joint_state"], dtype=float).reshape(-1)[0])
            waist_err = float(np.abs(waist - self.waist0).max())
            waist_yaw_deg = float(np.degrees(waist[0]))
            lift_err = float(abs(lift - self.lift0))
        else:
            waist_err = 0.0
            waist_yaw_deg = 0.0
            lift_err = 0.0

        cup_fill = expert.measure_cup_fill_ratio(pts, cp, sd.from_wxyz(cq), *self.profiles["target_cup"])
        b_arm_key = self.state.get("bottle_arm_key", self.default_bottle_arm_key)
        bottle_arm_err = float(np.abs(self.arms_by_key[b_arm_key].q() - self.init_q[b_arm_key]).max())
        clr = stc.measure_articulation_table_clearance(
            self.art, self.origin, table_z=self.table_z, room_pos=self.room_pos, room_ori=self.room_ori
        )
        clr_mm = float(clr["min_clearance_mm"])
        phase = str(self.state.get("phase", ""))
        step_idx = len(self.history["arm_hand_table_clearance_mm"])
        if clr_mm < self.min_clearance_info["mm"]:
            self.min_clearance_info = {
                "mm": round(clr_mm, 2),
                "link": str(clr["worst_link"]),
                "phase": phase,
                "step": int(step_idx),
            }

        self.history["in_bottle"].append(in_bottle)
        self.history["in_cup"].append(in_cup)
        self.history["spilled"].append(spilled)
        self.history["bottle_tilt"].append(b_tilt)
        self.history["cup_tilt"].append(c_tilt)
        self.history["bottle_dz"].append(b_dz)
        self.history["cup_dz"].append(c_dz)
        self.history["hand_openness"].append(self.hand_open.astype(np.float32))
        self.history["bottle_hand_openness"].append(float(self.bottle_hand_open))
        self.history["cup_hand_openness"].append(float(self.cup_hand_open))
        self.history["waist_err"].append(waist_err)
        self.history["waist_yaw_deg"].append(waist_yaw_deg)
        self.history["lift_err"].append(lift_err)
        self.history["bottle_arm_err"].append(bottle_arm_err)
        self.history["cup_fill_ratio"].append(cup_fill)
        self.history["arm_hand_table_clearance_mm"].append(clr_mm)
        self.phase_trace.append(phase)

        return (
            in_cup >= IN_CUP
            and MIN_CUP_FILL <= cup_fill <= MAX_CUP_FILL
            and spilled <= MAX_SPILL
            and b_tilt <= UPRIGHT_DEG
            and c_tilt <= UPRIGHT_DEG
            and b_dz <= REST_M
            and c_dz >= CUP_HOLD_MIN_Z
            and self.bottle_hand_open > OPEN_SHARE
            and self.cup_hand_open <= CUP_HOLD_OPEN_MAX
            and waist_err <= WAIST_STAND_TOL
            and lift_err <= LIFT_STAND_TOL
            and bottle_arm_err <= ARM_STAND_TOL
            and self.min_clearance_info["mm"] >= MIN_ARM_HAND_TABLE_CLEARANCE_MM
        )

    def privileged(self):
        return {k: np.asarray(v, dtype=np.float32) for k, v in self.history.items()}

    def summary(self):
        def _last(k, default=0.0):
            return self.history[k][-1] if self.history[k] else default

        pour_tilts = [
            t for t, ph in zip(self.history["cup_tilt"], self.phase_trace) if ph in ("meet", "pour", "return")
        ]
        out = {
            "expert_mode": self.expert_mode,
            "stage_attribution": self.state.get("stages", {}),
            "final_in_bottle": round(float(_last("in_bottle")), 4),
            "final_in_cup": round(float(_last("in_cup")), 4),
            "final_spilled": round(float(_last("spilled")), 4),
            "final_bottle_tilt_deg": round(float(_last("bottle_tilt")), 2),
            "final_cup_tilt_deg": round(float(_last("cup_tilt")), 2),
            "max_cup_tilt_meet_pour_deg": round(float(max(pour_tilts, default=0.0)), 2),
            "bottle_dz_at_release_m": self.state.get("bottle_dz_at_release_m"),
            "bottle_tilt_at_release_deg": self.state.get("bottle_tilt_at_release_deg"),
            "final_bottle_dz_m": round(float(_last("bottle_dz")), 4),
            "final_cup_lift_m": round(float(_last("cup_dz")), 4),
            "final_bottle_hand_openness": round(float(_last("bottle_hand_openness")), 4),
            "final_cup_hand_openness": round(float(_last("cup_hand_openness")), 4),
            "final_waist_err_rad": round(float(_last("waist_err")), 4),
            "max_abs_waist_yaw_deg": round(float(max((abs(v) for v in self.history["waist_yaw_deg"]), default=0.0)), 2),
            "early_waist_yaw_p2p_deg": round(
                float(
                    (max(self.history["waist_yaw_deg"][:220]) - min(self.history["waist_yaw_deg"][:220]))
                    if self.history["waist_yaw_deg"]
                    else 0.0
                ),
                2,
            ),
            "final_cup_fill_ratio": round(float(_last("cup_fill_ratio")), 4),
            "final_lift_err_m": round(float(_last("lift_err")), 4),
            "final_bottle_arm_err_rad": round(float(_last("bottle_arm_err")), 4),
            "min_arm_hand_table_clearance_mm": round(
                float(min(self.history["arm_hand_table_clearance_mm"], default=999.0)), 2
            ),
            "min_clearance_link": self.min_clearance_info["link"],
            "min_clearance_phase": self.min_clearance_info["phase"],
            "min_clearance_step": int(self.min_clearance_info["step"]),
        }
        if self.state.get("mobile_approach"):
            out["mobile_approach"] = self.state["mobile_approach"]
        return out


def audit(privileged, quality):
    frames = int(quality["frames"])
    in_cup = np.asarray(privileged["in_cup"], dtype=float)
    spilled = np.asarray(privileged["spilled"], dtype=float)
    b_tilt = np.asarray(privileged["bottle_tilt"], dtype=float)
    c_tilt = np.asarray(privileged["cup_tilt"], dtype=float)
    b_dz = np.asarray(privileged["bottle_dz"], dtype=float)
    c_dz = np.asarray(privileged["cup_dz"], dtype=float)
    b_open = np.asarray(privileged["bottle_hand_openness"], dtype=float)
    c_open = np.asarray(privileged["cup_hand_openness"], dtype=float)
    waist_err = np.asarray(privileged["waist_err"], dtype=float)
    lift_err = np.asarray(privileged["lift_err"], dtype=float)
    b_arm_err = np.asarray(privileged["bottle_arm_err"], dtype=float)
    cup_fill = np.asarray(privileged["cup_fill_ratio"], dtype=float)
    clr_mm = np.asarray(privileged["arm_hand_table_clearance_mm"], dtype=float)

    assert len(in_cup) == frames and frames >= HOLD
    assert len(clr_mm) == frames
    assert (clr_mm >= MIN_ARM_HAND_TABLE_CLEARANCE_MM).all(), (
        f"arm_hand_table_clearance_mm min {clr_mm.min():.2f}mm < {MIN_ARM_HAND_TABLE_CLEARANCE_MM:.1f}mm"
    )
    assert (in_cup[-HOLD:] >= IN_CUP).all(), f"in_cup tail min {in_cup[-HOLD:].min():.3f} < {IN_CUP}"
    assert (cup_fill[-HOLD:] >= MIN_CUP_FILL).all(), (
        f"cup_fill_ratio tail min {cup_fill[-HOLD:].min():.3f} < {MIN_CUP_FILL}"
    )
    assert (cup_fill[-HOLD:] <= MAX_CUP_FILL).all(), (
        f"cup_fill_ratio tail max {cup_fill[-HOLD:].max():.3f} > {MAX_CUP_FILL}"
    )
    assert (spilled[-HOLD:] <= MAX_SPILL).all(), f"spilled tail max {spilled[-HOLD:].max():.3f} > {MAX_SPILL}"
    assert (b_tilt[-HOLD:] <= UPRIGHT_DEG).all(), f"bottle_tilt tail max {b_tilt[-HOLD:].max():.1f} > {UPRIGHT_DEG}"
    assert (c_tilt[-HOLD:] <= UPRIGHT_DEG).all(), f"cup_tilt tail max {c_tilt[-HOLD:].max():.1f} > {UPRIGHT_DEG}"
    assert (b_dz[-HOLD:] <= REST_M).all(), f"bottle_dz tail max {b_dz[-HOLD:].max():.4f} > {REST_M}"
    assert (c_dz[-HOLD:] >= CUP_HOLD_MIN_Z).all(), f"cup_dz tail min {c_dz[-HOLD:].min():.4f} < {CUP_HOLD_MIN_Z}"
    assert (b_open[-HOLD:] > OPEN_SHARE).all(), (
        f"bottle_hand_openness tail min {b_open[-HOLD:].min():.3f} <= {OPEN_SHARE}"
    )
    assert (c_open[-HOLD:] <= CUP_HOLD_OPEN_MAX).all(), (
        f"cup_hand_openness tail max {c_open[-HOLD:].max():.3f} > {CUP_HOLD_OPEN_MAX}"
    )
    assert (waist_err[-HOLD:] <= WAIST_STAND_TOL).all(), (
        f"waist_err tail max {waist_err[-HOLD:].max():.4f} > {WAIST_STAND_TOL}"
    )
    assert (lift_err[-HOLD:] <= LIFT_STAND_TOL).all(), (
        f"lift_err tail max {lift_err[-HOLD:].max():.4f} > {LIFT_STAND_TOL}"
    )
    assert (b_arm_err[-HOLD:] <= ARM_STAND_TOL).all(), (
        f"bottle_arm_err tail max {b_arm_err[-HOLD:].max():.4f} > {ARM_STAND_TOL}"
    )
    return {
        "final_in_cup": round(float(in_cup[-1]), 4),
        "final_cup_fill_ratio": round(float(cup_fill[-1]), 4),
        "final_spilled": round(float(spilled[-1]), 4),
        "final_bottle_tilt_deg": round(float(b_tilt[-1]), 2),
        "final_cup_tilt_deg": round(float(c_tilt[-1]), 2),
        "final_bottle_dz_m": round(float(b_dz[-1]), 4),
        "final_cup_lift_m": round(float(c_dz[-1]), 4),
        "min_tail_bottle_hand_openness": round(float(b_open[-HOLD:].min()), 4),
        "max_tail_cup_hand_openness": round(float(c_open[-HOLD:].max()), 4),
        "max_tail_waist_err_rad": round(float(waist_err[-HOLD:].max()), 4),
        "max_tail_lift_err_m": round(float(lift_err[-HOLD:].max()), 4),
        "max_tail_bottle_arm_err_rad": round(float(b_arm_err[-HOLD:].max()), 4),
        "min_arm_hand_table_clearance_mm": round(float(clr_mm.min()), 2),
    }
