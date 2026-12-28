"""scripts/datagen plugin for G1-D Sharpa Wave W01 SE 61D / 66D-mobile clean-tabletop water-cup placement.

Acceptance `sharpa_place_water_v1`:
- At least IN_CUP (0.88) of water particles remain inside `target_cup` cavity over the last HOLD frames (no spilling).
- Spilled water <= MAX_SPILL (0.12) over the last HOLD frames.
- `target_cup` rests upright within UPRIGHT_DEG (15 deg) and within REST_M (1.5 cm) of clean tabletop height.
- Both Sharpa hands open (`cup_hand_openness > OPEN_SHARE`, `idle_hand_openness > OPEN_SHARE`) over last HOLD frames.
- Standard standing posture recovered: `waist_err <= WAIST_STAND_TOL`, `lift_err <= LIFT_STAND_TOL`,
  `cup_arm_err <= ARM_STAND_TOL`, `idle_arm_err <= ARM_STAND_TOL`.
- All 68 arm/wrist/palm/finger links maintain >= 8.0 mm clearance above the room-transformed tabletop on every frame.

Collect with:
    --task g1d_place_water_cup --plugin g1d_place_water_cup_sharpa \
    --env-cfg g1d_shenzhen_lab_sharpa_w01_se_water_mobile_wb
"""

from __future__ import annotations

import numpy as np

from scripts.datagen import dexhand_policy
from scripts.datagen.plugins import g1d_pour_beans_plus_sharpa as sharpa_base
from scripts.dexhands import (
    place_water_cup_sharpa as expert,
    pour_water_sharpa as pws,
    sharpa_table_clearance as stc,
)
from scripts.g1d import scripted_demo as sd
from scripts.objects import cup_profile

TASK = "g1d_place_water_cup"
ACCEPTANCE = "sharpa_place_water_v1"
STEP_LIM = 1800
RECORD_TO_END = True
TAIL = 25
HOLD = 20
LABELS = ("target_cup",)
IN_CUP = 0.88
MAX_SPILL = 0.12
UPRIGHT_DEG = 15.0
REST_M = 0.015
OPEN_SHARE = 0.70
WAIST_STAND_TOL = 0.06  # rad
LIFT_STAND_TOL = 0.020  # m
ARM_STAND_TOL = 0.10  # rad
MIN_ARM_HAND_TABLE_CLEARANCE_MM = stc.MIN_ARM_HAND_TABLE_CLEARANCE_MM  # 8.0 mm strict tabletop clearance across episode


class Episode:
    def __init__(self, env, *, prepare: bool = True):
        self.env = env
        self.expert_mode = dexhand_policy.resolve_expert_mode()
        self.lm = env.scene_manager.layout_manager
        self.fluid = self.lm.get_scene_object(0, self.lm.get_instance_name(0, "water"))
        obj = self.lm.get_scene_object(0, self.lm.get_instance_name(0, "target_cup"))
        scale = float(np.asarray(getattr(obj, "scale", (1.0, 1.0, 1.0)), float).reshape(-1)[0])
        self.cup_profile = (obj.instance_config["cavity"], scale)

        layout = (self.lm.saved_layouts[0] or {}) if getattr(self.lm, "saved_layouts", None) else {}
        self.table_z = float((layout.get("Room") or {}).get("table_height", stc.SHENZHEN_TABLE_Z))
        self.room_pos, self.room_ori = pws.room_pose_from_layout(layout)

        # Establish exact standing cup hold BEFORE Frame 0 is rendered (deterministic in collect & replay)!
        self.prep = expert.prepare_standing_cup_hold(env) if prepare else None

        if self.prep is not None:
            self.table_cup_z = float(self.prep["cup_table_z"])
            self.waist0 = np.asarray(self.prep.get("stand_waist", self.prep["waist0"]), dtype=float).copy()
            self.lift0 = float(np.asarray(self.prep.get("stand_lift", self.prep["lift0"]), dtype=float).reshape(-1)[0])
            self.init_q = {k: np.asarray(v, dtype=float).copy() for k, v in self.prep["init_q"].items()}
            self.default_cup_arm_key = self.prep["cup_arm_key"]
            self.default_idle_arm_key = self.prep["idle_arm_key"]
            self.default_cup_hand_key = self.prep["cup_hand_key"]
            self.default_idle_hand_key = self.prep["idle_hand_key"]
        else:
            pos, _ = self.lm.get_instance_pose(0, label="target_cup")
            p = np.asarray(pos.detach().cpu() if hasattr(pos, "detach") else pos, float)
            self.table_cup_z = float(p[2])
            robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
            arms = [sd.Arm(env, r) for r in robots]
            self.init_q = {a.arm_key: a.q().copy() for a in arms}
            cup_side = str((layout.get("Generalization") or {}).get("cup_side", "left")).lower()
            c_idx = next((i for i, a in enumerate(arms) if a.arm_key.startswith(cup_side)), 0)
            i_idx = next(i for i in range(len(arms)) if i != c_idx)
            self.default_cup_arm_key = arms[c_idx].arm_key
            self.default_idle_arm_key = arms[i_idx].arm_key
            self.default_cup_hand_key = arms[c_idx].grip_key
            self.default_idle_hand_key = arms[i_idx].grip_key
            body_rb = next((r for r in robots if hasattr(r, "body_dims")), None)
            if body_rb is not None:
                body0 = env.robot_manager.get_body_state(body_rb, env_idx_list=[0])[0]
                raw_w0 = np.asarray(body0["waist_joint_state"], dtype=float).copy()
                raw_l0 = np.asarray(body0["lift_joint_state"], dtype=float).reshape(1).copy()
                stand_w, stand_l = pws.canonical_stand_posture(self.table_z, raw_w0, raw_l0, layout)
                self.waist0 = stand_w
                self.lift0 = float(stand_l[0])
            else:
                self.waist0 = np.zeros(2, dtype=float)
                self.lift0 = 0.0

        robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
        self.robots_by_key = {env.robot_manager.process_name(r.gripper_name): r for r in robots}
        arms = [sd.Arm(env, r) for r in robots]
        self.arms_by_key = {a.arm_key: a for a in arms}
        self.art = arms[0].key
        self.origin = arms[0].origin
        self.body_rb = next((r for r in robots if hasattr(r, "body_dims")), None)

        self._using_actions = False
        self.hand_open = np.zeros(2, dtype=float)
        self.cup_hand_open = 0.55
        self.idle_hand_open = 1.0
        self.state: dict = {}
        self.reject = None
        self.min_clearance_info: dict = {"mm": 999.0, "link": "none", "phase": "", "step": -1}
        self.history: dict[str, list] = {
            "in_cup": [],
            "spilled": [],
            "cup_tilt": [],
            "cup_dz": [],
            "cup_fill_ratio": [],
            "hand_openness": [],
            "cup_hand_openness": [],
            "idle_hand_openness": [],
            "waist_err": [],
            "waist_yaw_deg": [],
            "lift_err": [],
            "cup_arm_err": [],
            "idle_arm_err": [],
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
        for action in expert.sharpa_place_water_cup_actions(self.env, prep=self.prep, state=self.state):
            c_key = self.state.get("cup_hand_key", self.default_cup_hand_key)
            i_key = self.state.get("idle_hand_key", self.default_idle_hand_key)
            vals = [self._openness_for(action, key) for key in sharpa_base.hand_keys(action)]
            self.hand_open = np.asarray(vals, dtype=float)
            self.cup_hand_open = self._openness_for(action, c_key) if c_key in action else 0.0
            self.idle_hand_open = self._openness_for(action, i_key) if i_key in action else 0.0
            yield action

    def _pose(self, label):
        pos, quat = self.lm.get_instance_pose(0, label=label)
        p = np.asarray(pos.detach().cpu() if hasattr(pos, "detach") else pos, float)
        q = np.asarray(quat.detach().cpu() if hasattr(quat, "detach") else quat, float)
        return p, q

    def step(self):
        if not self._using_actions:
            c_key = self.state.get("cup_hand_key", self.default_cup_hand_key)
            i_key = self.state.get("idle_hand_key", self.default_idle_hand_key)
            self.cup_hand_open = self._measured_openness(c_key)
            self.idle_hand_open = self._measured_openness(i_key)
            self.hand_open = np.asarray([self._measured_openness(k) for k in sorted(self.robots_by_key)], dtype=float)

        pts = np.asarray(self.fluid.get_particle_positions()[0], dtype=float).reshape(-1, 3)
        pts = pts @ cup_profile.rotation(self.fluid.init_ori).T + np.asarray(self.fluid.init_pos, float)
        cp, cq = self._pose("target_cup")
        in_c = cup_profile.in_cavity(pts, cp, cq, *self.cup_profile)
        in_cup = float(in_c.mean())
        spilled = float((~in_c).mean())
        c_tilt = float(np.degrees(np.arccos(np.clip(cup_profile.rotation(cq)[2, 2], -1.0, 1.0))))
        c_dz = abs(float(cp[2]) - self.table_cup_z)
        cup_fill = pws.measure_cup_fill_ratio(pts, cp, sd.from_wxyz(cq), *self.cup_profile)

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

        c_arm_key = self.state.get("cup_arm_key", self.default_cup_arm_key)
        i_arm_key = self.state.get("idle_arm_key", self.default_idle_arm_key)
        cup_arm_err = float(np.abs(self.arms_by_key[c_arm_key].q() - self.init_q[c_arm_key]).max())
        idle_arm_err = float(np.abs(self.arms_by_key[i_arm_key].q() - self.init_q[i_arm_key]).max())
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

        self.history["in_cup"].append(in_cup)
        self.history["spilled"].append(spilled)
        self.history["cup_tilt"].append(c_tilt)
        self.history["cup_dz"].append(c_dz)
        self.history["cup_fill_ratio"].append(cup_fill)
        self.history["hand_openness"].append(self.hand_open.astype(np.float32))
        self.history["cup_hand_openness"].append(float(self.cup_hand_open))
        self.history["idle_hand_openness"].append(float(self.idle_hand_open))
        self.history["waist_err"].append(waist_err)
        self.history["waist_yaw_deg"].append(waist_yaw_deg)
        self.history["lift_err"].append(lift_err)
        self.history["cup_arm_err"].append(cup_arm_err)
        self.history["idle_arm_err"].append(idle_arm_err)
        self.history["arm_hand_table_clearance_mm"].append(clr_mm)

        return (
            in_cup >= IN_CUP
            and spilled <= MAX_SPILL
            and c_tilt <= UPRIGHT_DEG
            and c_dz <= REST_M
            and self.cup_hand_open > OPEN_SHARE
            and self.idle_hand_open > OPEN_SHARE
            and waist_err <= WAIST_STAND_TOL
            and lift_err <= LIFT_STAND_TOL
            and cup_arm_err <= ARM_STAND_TOL
            and idle_arm_err <= ARM_STAND_TOL
            and self.min_clearance_info["mm"] >= MIN_ARM_HAND_TABLE_CLEARANCE_MM
        )

    def privileged(self):
        return {k: np.asarray(v, dtype=np.float32) for k, v in self.history.items()}

    def summary(self):
        def _last(k, default=0.0):
            return self.history[k][-1] if self.history[k] else default

        out = {
            "expert_mode": self.expert_mode,
            "stage_attribution": self.state.get("stages", {}),
            "final_in_cup": round(float(_last("in_cup")), 4),
            "final_spilled": round(float(_last("spilled")), 4),
            "final_cup_fill_ratio": round(float(_last("cup_fill_ratio")), 4),
            "final_cup_tilt_deg": round(float(_last("cup_tilt")), 2),
            "max_cup_tilt_traj_deg": round(float(max(self.history["cup_tilt"], default=0.0)), 2),
            "final_cup_dz_m": round(float(_last("cup_dz")), 4),
            "cup_dz_at_release_m": self.state.get("cup_dz_at_release_m"),
            "cup_tilt_at_release_deg": self.state.get("cup_tilt_at_release_deg"),
            "touchdown_arm_telemetry": self.state.get("touchdown_arm_telemetry", {}),
            "touchdown_clearance": self.state.get("touchdown_clearance", {}),
            "touchdown_index_dp_below_rim_mm": self.state.get("touchdown_index_dp_below_rim_mm"),
            "prep_min_clearance_mm": self.prep.get("prep_min_clearance_mm") if self.prep else None,
            "prep_min_clearance_link": self.prep.get("prep_min_clearance_link") if self.prep else None,
            "final_cup_hand_openness": round(float(_last("cup_hand_openness")), 4),
            "final_idle_hand_openness": round(float(_last("idle_hand_openness")), 4),
            "final_waist_err_rad": round(float(_last("waist_err")), 4),
            "max_abs_waist_yaw_deg": round(float(max((abs(v) for v in self.history["waist_yaw_deg"]), default=0.0)), 2),
            "final_lift_err_m": round(float(_last("lift_err")), 4),
            "final_cup_arm_err_rad": round(float(_last("cup_arm_err")), 4),
            "final_idle_arm_err_rad": round(float(_last("idle_arm_err")), 4),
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
    c_tilt = np.asarray(privileged["cup_tilt"], dtype=float)
    c_dz = np.asarray(privileged["cup_dz"], dtype=float)
    c_open = np.asarray(privileged["cup_hand_openness"], dtype=float)
    i_open = np.asarray(privileged["idle_hand_openness"], dtype=float)
    waist_err = np.asarray(privileged["waist_err"], dtype=float)
    lift_err = np.asarray(privileged["lift_err"], dtype=float)
    c_arm_err = np.asarray(privileged["cup_arm_err"], dtype=float)
    i_arm_err = np.asarray(privileged["idle_arm_err"], dtype=float)
    clr_mm = np.asarray(privileged["arm_hand_table_clearance_mm"], dtype=float)

    assert len(in_cup) == frames and frames >= HOLD
    assert len(clr_mm) == frames
    assert (clr_mm >= MIN_ARM_HAND_TABLE_CLEARANCE_MM).all(), (
        f"arm_hand_table_clearance_mm min {clr_mm.min():.2f}mm < {MIN_ARM_HAND_TABLE_CLEARANCE_MM:.1f}mm"
    )
    assert (in_cup[-HOLD:] >= IN_CUP).all(), f"in_cup tail min {in_cup[-HOLD:].min():.3f} < {IN_CUP}"
    assert (spilled[-HOLD:] <= MAX_SPILL).all(), f"spilled tail max {spilled[-HOLD:].max():.3f} > {MAX_SPILL}"
    assert (c_tilt[-HOLD:] <= UPRIGHT_DEG).all(), f"cup_tilt tail max {c_tilt[-HOLD:].max():.1f} > {UPRIGHT_DEG}"
    assert (c_dz[-HOLD:] <= REST_M).all(), f"cup_dz tail max {c_dz[-HOLD:].max():.4f} > {REST_M}"
    assert (c_open[-HOLD:] > OPEN_SHARE).all(), f"cup_hand_openness tail min {c_open[-HOLD:].min():.3f} <= {OPEN_SHARE}"
    assert (i_open[-HOLD:] > OPEN_SHARE).all(), (
        f"idle_hand_openness tail min {i_open[-HOLD:].min():.3f} <= {OPEN_SHARE}"
    )
    assert (waist_err[-HOLD:] <= WAIST_STAND_TOL).all(), (
        f"waist_err tail max {waist_err[-HOLD:].max():.4f} > {WAIST_STAND_TOL}"
    )
    assert (lift_err[-HOLD:] <= LIFT_STAND_TOL).all(), (
        f"lift_err tail max {lift_err[-HOLD:].max():.4f} > {LIFT_STAND_TOL}"
    )
    assert (c_arm_err[-HOLD:] <= ARM_STAND_TOL).all(), (
        f"cup_arm_err tail max {c_arm_err[-HOLD:].max():.4f} > {ARM_STAND_TOL}"
    )
    assert (i_arm_err[-HOLD:] <= ARM_STAND_TOL).all(), (
        f"idle_arm_err tail max {i_arm_err[-HOLD:].max():.4f} > {ARM_STAND_TOL}"
    )
    return {
        "final_in_cup": round(float(in_cup[-1]), 4),
        "final_spilled": round(float(spilled[-1]), 4),
        "final_cup_tilt_deg": round(float(c_tilt[-1]), 2),
        "final_cup_dz_m": round(float(c_dz[-1]), 4),
        "min_tail_cup_hand_openness": round(float(c_open[-HOLD:].min()), 4),
        "min_tail_idle_hand_openness": round(float(i_open[-HOLD:].min()), 4),
        "max_tail_waist_err_rad": round(float(waist_err[-HOLD:].max()), 4),
        "max_tail_lift_err_m": round(float(lift_err[-HOLD:].max()), 4),
        "max_tail_cup_arm_err_rad": round(float(c_arm_err[-HOLD:].max()), 4),
        "max_tail_idle_arm_err_rad": round(float(i_arm_err[-HOLD:].max()), 4),
        "min_arm_hand_table_clearance_mm": round(float(clr_mm.min()), 2),
    }
