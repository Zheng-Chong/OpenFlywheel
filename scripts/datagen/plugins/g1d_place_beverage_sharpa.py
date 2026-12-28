"""Datagen plugin for `g1d_place_beverage` (Task 5, G1-D Sharpa Wave W01 SE wholebody).

Paired 1:1 with Task 4 (`g1d_pick_beverage_row`) for all three full-weight beverages (`sprite` 365 g,
`pepsi` 365 g, and `water_bottle` 550 g): starts from Task 4's exact final standard standing posture holding
the drink upright aloft over a clean ShenZhen lab tabletop, places it smoothly upright onto the desk with
STRICT ZERO arm/hand table contact (`min_arm_hand_table_clearance >= +8.0 mm`), and recovers the standard
standing posture leaving the drink dead upright (`final_tilt <= 1.5 deg`, `final_dz <= 2.5 mm`).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.datagen import dexhand_policy  # noqa: E402
from scripts.datagen.plugins import g1d_pick_beverage_row_sharpa as pick_plugin  # noqa: E402
from scripts.dexhands import (  # noqa: E402
    beverage_row_layouts as brl,
    beverage_row_sharpa as brs,
    place_beverage_sharpa as expert,
)
from scripts.g1d import scripted_demo as sd  # noqa: E402

TASK = "g1d_place_beverage"
ACCEPTANCE = "place_beverage_sharpa_v1"
STEP_LIM = 1600
RECORD_TO_END = True
TAIL = 20
HOLD = 15

# Strict Task 5 acceptance thresholds
MAX_FINAL_TILT_DEG = 1.5  # deg drink standing dead upright on clean desk
MAX_FINAL_DZ_M = 0.002  # m (2 mm!) drink seated cleanly on tabletop
MAX_RELEASE_DZ_M = 0.003  # m (3 mm!) seated gently before release (no dropping!)
MAX_RELEASE_TILT_DEG = 2.5  # deg upright before release
MAX_RELEASE_DRIFT_XY_M = 0.012  # m (12 mm!) zero slide/tip during release & retract
MAX_WAIST_YAW_DEG = 2.0  # deg rock-solid torso yaw stability across entire episode
MAX_WAIST_YAW_DEG_ROUND_TABLE = 1.5  # deg stricter torso anti-wobble gate on round lounge table
MIN_ARM_HAND_TABLE_CLEARANCE_M = 0.008  # m (+8.0 mm!) strict ZERO hand/arm-to-table contact across ALL frames
MIN_CHAIR_CLEARANCE_M = 0.020  # m (+20.0 mm!) strict ZERO arm/hand/AGV-base chair contact across ALL frames
MAX_FIXED_BASE_MOTION_M = pick_plugin.MAX_FIXED_BASE_MOTION_M  # m (5.0 mm!) max base motion on fixed_base_align=True
OPEN_SHARE = 0.70
WAIST_STAND_TOL = 0.06  # rad
LIFT_STAND_TOL = 0.020  # m
ARM_STAND_TOL = 0.12  # rad
MIN_CAN_MASS_KG = pick_plugin.MIN_CAN_MASS_KG
MIN_WATER_BOTTLE_MASS_KG = pick_plugin.MIN_WATER_BOTTLE_MASS_KG


class Episode:
    """Episode wrapper for `g1d_place_beverage` with real-STL arm-table clearance, posture & uprightness telemetry."""

    def __init__(self, env: Any, *, prepare: bool = True) -> None:
        self.env = env
        self.lm = env.scene_manager.layout_manager
        self.expert_mode = dexhand_policy.resolve_expert_mode()
        self.reject: str | None = None
        self.state: dict[str, Any] = {}
        self.target_label = "target_drink"

        layout = self.lm.saved_layouts[0] or {}
        self.instruction = str(layout.get("Instruction", ""))
        self.gen_meta = dict(layout.get("Generalization") or {})
        self.table_z = float((layout.get("Room") or {}).get("table_height", brl.TABLE_HEIGHT))

        inst_name = self.lm.get_instance_name(0, self.target_label)
        obj = self.lm.get_scene_object(0, inst_name)
        live_m = pick_plugin._read_live_mass(obj)
        self.target_mass_kg = round(float(live_m), 4) if live_m is not None else 0.0
        self.target_beverage = str(
            (getattr(obj, "instance_config", {}) or {}).get("beverage_type") or self.gen_meta.get("target_beverage", "")
        )

        # Establish Task 4's exact final standing hold BEFORE Frame 0 is rendered!
        self.prep = expert.prepare_standing_beverage_hold(env, target_label=self.target_label) if prepare else None

        robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
        arms = [sd.Arm(env, r) for r in robots]
        self.arms_by_key = {a.arm_key: a for a in arms}
        self.robots_by_key = {env.robot_manager.process_name(r.gripper_name): r for r in robots}
        self.body_rb = next((r for r in robots if hasattr(r, "body_dims")), None)
        self.start_base_pose = [0.0, 0.0, 0.0]
        if self.body_rb is not None:
            bst0 = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
            self.start_base_pose = [float(v) for v in bst0.get("base_pose", [0.0, 0.0, 0.0])]
        self.fixed_base_align = bool(self.gen_meta.get("fixed_base_align", False))
        self.table_monitor = brs.ArmTableClearanceMonitor.from_layout(env, arms[0].key, layout)
        self.chair_monitor = brs.ChairClearanceMonitor.from_layout(env, arms[0].key, layout)

        if self.prep is not None:
            self.drink_table_z = float(self.prep["drink_table_z"])
            self.waist0 = np.asarray(self.prep["waist0"], dtype=float).copy()
            self.lift0 = float(np.asarray(self.prep["lift0"], dtype=float).reshape(-1)[0])
            self.init_q = {k: np.asarray(v, dtype=float).copy() for k, v in self.prep["init_q"].items()}
            self.default_body_arm_key = self.prep["body_arm_key"]
            self.default_idle_arm_key = self.prep["idle_arm_key"]
            self.default_body_hand_key = self.prep["body_hand_key"]
            self.default_idle_hand_key = self.prep["idle_hand_key"]
        else:
            p0, _ = self.lm.get_instance_pose(0, label=self.target_label)
            self.drink_table_z = float(sd.as_np(p0)[2])
            self.init_q = {a.arm_key: a.q().copy() for a in arms}
            body_side = str(
                self.gen_meta.get("body_side") or brl.PLACE_BODY_SIDE.get(self.target_beverage, "left")
            ).lower()
            body_idx = next((i for i, a in enumerate(arms) if a.arm_key.startswith(body_side)), 0)
            idle_idx = next((i for i in range(len(arms)) if i != body_idx), 1)
            self.default_body_arm_key = arms[body_idx].arm_key
            self.default_idle_arm_key = arms[idle_idx].arm_key
            self.default_body_hand_key = arms[body_idx].grip_key
            self.default_idle_hand_key = arms[idle_idx].grip_key
            self.waist0 = np.zeros(2, dtype=float)
            dz_table = float(self.table_z - brl.TABLE_HEIGHT)
            self.lift0 = float(np.clip(brs.STAND_LIFT + dz_table, 0.020, 0.350)) if dz_table < -0.05 else brs.STAND_LIFT

        self.body_hand_open = 0.55
        self.idle_hand_open = 1.0
        self.release_xy: np.ndarray | None = None
        self._saw_grasped: bool = False
        self.release_dz_meas: float | None = None
        self.release_tilt_meas: float | None = None
        self.history: dict[str, list[Any]] = {
            "phase": [],
            "drink_dz": [],
            "drink_tilt": [],
            "drink_xy": [],
            "body_hand_openness": [],
            "idle_hand_openness": [],
            "waist_err": [],
            "waist_yaw_deg": [],
            "lift_err": [],
            "body_arm_err": [],
            "idle_arm_err": [],
            "arm_table_clearance_m": [],
            "chair_clearance_m": [],
            "base_pose": [],
        }

    def _openness_for(self, action: dict, key: str) -> float:
        rb = self.robots_by_key.get(key)
        if rb is not None and hasattr(rb, "hand_openness"):
            return float(rb.hand_openness(action[key]))
        return float(np.asarray(action[key], float).reshape(-1).mean())

    def actions(self):
        for action in expert.sharpa_place_beverage_actions(
            self.env, target_label=self.target_label, prep=self.prep, state=self.state
        ):
            b_key = self.state.get("body_hand_key", self.default_body_hand_key)
            i_key = self.state.get("idle_hand_key", self.default_idle_hand_key)
            self.body_hand_open = self._openness_for(action, b_key) if b_key in action else 0.0
            self.idle_hand_open = self._openness_for(action, i_key) if i_key in action else 0.0
            yield action

    def _measured_openness(self, key: str, fallback: float) -> float:
        """Read live measured hand openness directly from simulator joint state (policy-agnostic)."""
        rb = self.robots_by_key.get(key)
        if rb is not None and hasattr(rb, "hand_openness"):
            try:
                rm = self.env.robot_manager
                idx = rm.robot_list.index(rb)
                q = rm.robot_key[idx].data.joint_pos[0, rb.gripper_joint_indices]
                q_np = sd.as_np(q)
                return float(rb.hand_openness(q_np))
            except Exception:
                pass
        return float(fallback)

    def step(self) -> bool:
        phase = str(self.state.get("phase", "start_hold"))
        step_idx = len(self.history["phase"])
        dp, dq = self.lm.get_instance_pose(0, label=self.target_label)
        dp, dq = sd.as_np(dp), sd.as_np(dq)
        rot = sd.from_wxyz(dq)
        tilt = float(np.degrees(np.arccos(np.clip(rot.as_matrix()[2, 2], -1.0, 1.0))))
        dz = float(dp[2] - self.drink_table_z)

        b_hand_key = self.state.get("body_hand_key", self.default_body_hand_key)
        i_hand_key = self.state.get("idle_hand_key", self.default_idle_hand_key)
        b_open_meas = self._measured_openness(b_hand_key, self.body_hand_open)
        i_open_meas = self._measured_openness(i_hand_key, self.idle_hand_open)

        expert_phases_present = bool(self.state.get("stages")) or (phase != "start_hold")
        if b_open_meas <= 0.65:
            self._saw_grasped = True
        if self.release_xy is None:
            if phase == "release_drink":
                self.release_xy = dp[:2].copy()
            elif (not expert_phases_present) and self._saw_grasped and b_open_meas > 0.65:
                self.release_xy = dp[:2].copy()
                if self.release_dz_meas is None:
                    self.release_dz_meas = dz
                    self.release_tilt_meas = tilt

        waist_err = 0.0
        waist_yaw_deg = 0.0
        lift_err = 0.0
        bp = [0.0, 0.0, 0.0]
        if self.body_rb is not None:
            bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
            waist = np.asarray(bst["waist_joint_state"], dtype=float)
            lift = float(np.asarray(bst["lift_joint_state"], dtype=float).reshape(-1)[0])
            waist_err = float(np.abs(waist - self.waist0).max())
            waist_yaw_deg = float(np.degrees(waist[0]))
            lift_err = float(abs(lift - self.lift0))
            bp = [float(v) for v in bst.get("base_pose", [0.0, 0.0, 0.0])]

        b_arm_key = self.state.get("body_arm_key", self.default_body_arm_key)
        i_arm_key = self.state.get("idle_arm_key", self.default_idle_arm_key)
        body_arm_err = float(np.abs(self.arms_by_key[b_arm_key].q() - self.init_q[b_arm_key]).max())
        idle_arm_err = float(np.abs(self.arms_by_key[i_arm_key].q() - self.init_q[i_arm_key]).max())
        tbl_clr = self.table_monitor.sample(step_idx, phase)
        ch_clr = self.chair_monitor.sample(step_idx, phase)

        self.history["phase"].append(phase)
        self.history["drink_dz"].append(dz)
        self.history["drink_tilt"].append(tilt)
        self.history["drink_xy"].append(dp[:2].tolist())
        self.history["body_hand_openness"].append(b_open_meas)
        self.history["idle_hand_openness"].append(i_open_meas)
        self.history["waist_err"].append(waist_err)
        self.history["waist_yaw_deg"].append(waist_yaw_deg)
        self.history["lift_err"].append(lift_err)
        self.history["body_arm_err"].append(body_arm_err)
        self.history["idle_arm_err"].append(idle_arm_err)
        self.history["arm_table_clearance_m"].append(tbl_clr)
        self.history["chair_clearance_m"].append(ch_clr)
        self.history["base_pose"].append(bp)
        if expert_phases_present:
            if phase != "done":
                return False
        else:
            if abs(dz) > MAX_FINAL_DZ_M or tilt > MAX_FINAL_TILT_DEG or b_open_meas <= OPEN_SHARE:
                return False
        try:
            summary = self.summary()
            audit(summary, {"frames": max(60, len(self.history["phase"]))})
            return True
        except AssertionError:
            return False

    def _compute_metrics(self) -> tuple[dict[str, Any], dict[str, Any]]:
        h = self.history
        n = len(h["drink_dz"])
        rel_drift = 0.0
        if self.release_xy is not None and n:
            end_xy = np.asarray(h["drink_xy"][-1], dtype=float)
            rel_drift = float(np.linalg.norm(end_xy - self.release_xy))

        tail_dz = [abs(v) for v in h["drink_dz"][-HOLD:]] if n >= HOLD else [abs(v) for v in h["drink_dz"]]
        tail_tilt = h["drink_tilt"][-HOLD:] if n >= HOLD else h["drink_tilt"]
        tail_b_open = h["body_hand_openness"][-HOLD:] if n >= HOLD else h["body_hand_openness"]
        tail_i_open = h["idle_hand_openness"][-HOLD:] if n >= HOLD else h["idle_hand_openness"]
        tail_w = h["waist_err"][-HOLD:] if n >= HOLD else h["waist_err"]
        tail_l = h["lift_err"][-HOLD:] if n >= HOLD else h["lift_err"]
        tail_ba = h["body_arm_err"][-HOLD:] if n >= HOLD else h["body_arm_err"]
        tail_ia = h["idle_arm_err"][-HOLD:] if n >= HOLD else h["idle_arm_err"]

        scene_profile = str(self.gen_meta.get("scene_profile", "shenzhen_lab"))
        final_phase = h["phase"][-1] if n else "start_hold"
        expert_phases_present = bool(self.state.get("stages")) or any(ph != "start_hold" for ph in h["phase"])
        rel_dz = self.state.get("drink_dz_at_release_m")
        rel_tilt = self.state.get("drink_tilt_at_release_deg")
        if not expert_phases_present:
            if rel_dz is None:
                rel_dz = getattr(self, "release_dz_meas", None)
            if rel_tilt is None:
                rel_tilt = getattr(self, "release_tilt_meas", None)
            if rel_dz is None and n:
                # Policy-agnostic fallback directly from recorded history: find first transition from grasped (<=0.65)
                # to open (>0.65) so release height/tilt are ALWAYS audited even for learned policies.
                saw_closed = False
                for idx in range(n):
                    op = float(h["body_hand_openness"][idx])
                    if op <= 0.65:
                        saw_closed = True
                    elif saw_closed and op > 0.65:
                        rel_dz = float(h["drink_dz"][idx])
                        rel_tilt = float(h["drink_tilt"][idx])
                        break

        bp0 = getattr(self, "start_base_pose", None)
        base_hist = h.get("base_pose") or []
        if bp0 is None:
            bp0 = base_hist[0] if base_hist else [0.0, 0.0, 0.0]
        base_motion_m = max(float(np.hypot(bp[0] - bp0[0], bp[1] - bp0[1])) for bp in base_hist) if base_hist else 0.0

        mob = self.state.get("mobile_approach") or {}
        # Strictly HDF5-native numeric scalars (no nested dicts, None, or Unicode arrays) for collect.write_trajectory()
        priv: dict[str, Any] = {
            "frames": int(n),
            "is_round_table": int(scene_profile.lower().startswith("round_lounge_")),
            "fixed_base_align": int(bool(self.gen_meta.get("fixed_base_align", False))),
            "base_motion_m": round(base_motion_m, 4),
            "mobile_pos_err_m": float(mob.get("pos_err_m", 0.0)),
            "mobile_yaw_err_deg": float(mob.get("yaw_err_deg", 0.0)),
            "mobile_stall_backoffs": int(mob.get("stall_backoffs", 0)),
            "mobile_steps": int(mob.get("steps", 0)),
            "target_beverage_code": int(pick_plugin._BEV_TO_CODE.get(self.target_beverage, -1)),
            "target_mass_kg": float(self.target_mass_kg),
            "policy_agnostic_eval": int(not expert_phases_present),
            "final_phase_ok": int((not expert_phases_present) or (final_phase == "done")),
            "start_dz_m": round(float(h["drink_dz"][0]), 4) if n else 0.0,
            "final_dz_m": round(float(abs(h["drink_dz"][-1])), 5) if n else 1.0,
            "tail_max_dz_m": round(float(max(tail_dz)), 5) if tail_dz else 1.0,
            "final_tilt_deg": round(float(h["drink_tilt"][-1]), 3) if n else 90.0,
            "tail_max_tilt_deg": round(float(max(tail_tilt)), 3) if tail_tilt else 90.0,
            "max_traj_tilt_deg": round(float(max(h["drink_tilt"])), 3) if n else 90.0,
            "release_drift_xy_m": round(rel_drift, 5),
            "drink_dz_at_release_m": float(rel_dz) if rel_dz is not None else float("nan"),
            "drink_tilt_at_release_deg": float(rel_tilt) if rel_tilt is not None else float("nan"),
            "min_tail_body_hand_openness": round(float(min(tail_b_open)), 4) if tail_b_open else 0.0,
            "min_tail_idle_hand_openness": round(float(min(tail_i_open)), 4) if tail_i_open else 0.0,
            "max_tail_waist_err_rad": round(float(max(tail_w)), 4) if tail_w else 1.0,
            "max_tail_lift_err_m": round(float(max(tail_l)), 4) if tail_l else 1.0,
            "max_tail_body_arm_err_rad": round(float(max(tail_ba)), 4) if tail_ba else 1.0,
            "max_tail_idle_arm_err_rad": round(float(max(tail_ia)), 4) if tail_ia else 1.0,
            "waist_yaw_max_abs_deg": round(float(max(abs(v) for v in h["waist_yaw_deg"])), 2) if n else 0.0,
            "min_arm_hand_table_clearance_m": round(float(self.table_monitor.min_clearance_m), 5),
            "worst_table_step": int(self.table_monitor.worst_step),
            "chair_monitor_active": int(bool(self.chair_monitor.active)),
            "min_chair_clearance_m": (
                round(float(self.chair_monitor.min_clearance_m), 5) if self.chair_monitor.active else float("nan")
            ),
            "min_chair_clearance_mm": (
                round(float(self.chair_monitor.min_clearance_m) * 1000.0, 2)
                if self.chair_monitor.active
                else float("nan")
            ),
            "worst_chair_step": int(self.chair_monitor.worst_step) if self.chair_monitor.active else -1,
        }

        # Strip reserved collect.py top-level quality.update() keys (`frames`, `instruction`) from summary()
        # so `quality.update(frames=frames, **summary)` never raises TypeError or clobbers obs['instruction'].
        summary_base = {k: v for k, v in priv.items() if k != "frames"}
        summary: dict[str, Any] = {
            **summary_base,
            "expert_mode": self.expert_mode,
            "scene_profile": scene_profile,
            "target_beverage": self.target_beverage,
            "body_arm": self.state.get("body_arm_key", self.default_body_arm_key),
            "idle_arm": self.state.get("idle_arm_key", self.default_idle_arm_key),
            "body_side": (
                "left" if str(self.state.get("body_arm_key", self.default_body_arm_key)).startswith("left") else "right"
            ),
            "final_phase": final_phase,
            "stages": dict(self.state.get("stages", {})),
            "drink_dz_at_release_m": rel_dz,
            "drink_tilt_at_release_deg": rel_tilt,
            "worst_table_link": self.table_monitor.worst_link,
            "worst_table_phase": self.table_monitor.worst_phase,
            "stage_attribution": {
                "stages": dict(self.state.get("stages", {})),
                "final_phase": final_phase,
            },
        }
        if self.state.get("mobile_approach"):
            summary["mobile_approach"] = dict(self.state["mobile_approach"])
        if self.chair_monitor.active:
            summary["worst_chair_link"] = self.chair_monitor.worst_link
            summary["worst_chair_name"] = self.chair_monitor.worst_chair
            summary["worst_chair_phase"] = self.chair_monitor.worst_phase
        else:
            summary.pop("min_chair_clearance_m", None)
            summary.pop("min_chair_clearance_mm", None)
            summary.pop("worst_chair_step", None)
        return priv, summary

    def privileged(self) -> dict[str, Any]:
        return self._compute_metrics()[0]

    def summary(self) -> dict[str, Any]:
        return self._compute_metrics()[1]


def audit(privileged: dict[str, Any], quality: dict[str, Any] | None = None) -> dict[str, Any]:
    """Strict Task 5 clean-table placement acceptance criteria:
    1. Started aloft in standing hold (`start_dz_m >= 0.10 m`).
    2. Seated cleanly dead upright on tabletop (`tail_max_dz <= 2 mm`, `tail_max_tilt <= 1.5 deg`, `drift <= 12 mm`).
    3. STRICT ZERO arm/hand-to-table contact across ALL frames (`min_arm_hand_table_clearance >= +8.0 mm`).
    4. Both hands open (`> 0.70`) and standard standing posture recovered (`waist`, `lift`, `arms`).
    5. Realistic full-beverage PhysX mass verified (`>= 0.34 kg` cans, `>= 0.52 kg` water bottle).
    """
    q = quality or {}

    def _meta(key: str, default: Any = None) -> Any:
        if key in privileged and privileged[key] is not None:
            return privileged[key]
        if key in q and q[key] is not None:
            return q[key]
        return default

    frames_val = q.get("frames") if q.get("frames") is not None else privileged.get("frames", 0)
    frames = int(np.asarray(frames_val).reshape(-1)[0])
    assert frames >= 60, f"episode too short ({frames})"
    start_dz = float(privileged.get("start_dz_m", 0.0))
    final_dz = float(privileged.get("tail_max_dz_m", privileged.get("final_dz_m", 1.0)))
    final_tilt = float(privileged.get("tail_max_tilt_deg", privileged.get("final_tilt_deg", 90.0)))
    rel_dz = pick_plugin._scalar_or_none(privileged.get("drink_dz_at_release_m"))
    rel_tilt = pick_plugin._scalar_or_none(privileged.get("drink_tilt_at_release_deg"))
    rel_drift = float(privileged.get("release_drift_xy_m", 0.0))
    waist_yaw = float(privileged.get("waist_yaw_max_abs_deg", 0.0))
    tbl_clr = float(privileged.get("min_arm_hand_table_clearance_m", -1.0))
    chair_active = privileged.get("chair_monitor_active")
    ch_clr = (
        None
        if (chair_active is not None and int(chair_active) == 0)
        else pick_plugin._scalar_or_none(privileged.get("min_chair_clearance_m"))
    )
    scene_profile = str(_meta("scene_profile", "")).lower()
    if not scene_profile and int(privileged.get("is_round_table", 0)) == 1:
        scene_profile = "round_lounge_table"
    max_yaw_lim = MAX_WAIST_YAW_DEG_ROUND_TABLE if scene_profile.startswith("round_lounge_") else MAX_WAIST_YAW_DEG
    b_open = float(privileged.get("min_tail_body_hand_openness", 0.0))
    i_open = float(privileged.get("min_tail_idle_hand_openness", 0.0))
    w_err = float(privileged.get("max_tail_waist_err_rad", 1.0))
    l_err = float(privileged.get("max_tail_lift_err_m", 1.0))
    ba_err = float(privileged.get("max_tail_body_arm_err_rad", 1.0))
    ia_err = float(privileged.get("max_tail_idle_arm_err_rad", 1.0))
    final_phase = _meta("final_phase")
    target_bev = str(_meta("target_beverage", ""))
    if not target_bev and "target_beverage_code" in privileged:
        target_bev = pick_plugin._CODE_TO_BEV.get(int(privileged["target_beverage_code"]), "")
    target_mass = float(privileged.get("target_mass_kg", 0.0))

    assert start_dz >= 0.10, f"beverage did not start aloft in standing hold: start_dz={start_dz:.3f}m < 0.10m"
    assert final_dz <= MAX_FINAL_DZ_M, (
        f"beverage not seated flat on table: tail_max_dz={final_dz * 1000:.2f}mm > {MAX_FINAL_DZ_M * 1000:.1f}mm"
    )
    assert final_tilt <= MAX_FINAL_TILT_DEG, (
        f"beverage tilted on table: tail_max_tilt={final_tilt:.2f}deg > {MAX_FINAL_TILT_DEG:.1f}deg"
    )
    if rel_dz is not None:
        assert abs(float(rel_dz)) <= MAX_RELEASE_DZ_M, (
            f"beverage released too high above table: drink_dz_at_release={float(rel_dz) * 1000:.2f}mm > "
            f"{MAX_RELEASE_DZ_M * 1000:.1f}mm"
        )
    if rel_tilt is not None:
        assert float(rel_tilt) <= MAX_RELEASE_TILT_DEG, (
            f"beverage tilted before release: drink_tilt_at_release={float(rel_tilt):.2f}deg > "
            f"{MAX_RELEASE_TILT_DEG:.1f}deg"
        )
    assert rel_drift <= MAX_RELEASE_DRIFT_XY_M, (
        f"beverage slid/tipped after release: drift={rel_drift * 1000:.1f}mm > {MAX_RELEASE_DRIFT_XY_M * 1000:.1f}mm"
    )
    assert waist_yaw <= max_yaw_lim, (
        f"torso waist yaw too large: waist_yaw_max_abs={waist_yaw:.2f}deg > {max_yaw_lim:.1f}deg"
    )
    assert tbl_clr >= MIN_ARM_HAND_TABLE_CLEARANCE_M, (
        f"arm/hand touched or came too close to table: "
        f"min_arm_hand_table_clearance={tbl_clr * 1000:.1f}mm < {MIN_ARM_HAND_TABLE_CLEARANCE_M * 1000:.1f}mm "
        f"(link={_meta('worst_table_link', '')}, phase={_meta('worst_table_phase', '')})"
    )
    if ch_clr is not None:
        assert float(ch_clr) >= MIN_CHAIR_CLEARANCE_M, (
            f"robot link or AGV base touched or came too close to chair: "
            f"min_chair_clearance={float(ch_clr) * 1000:.1f}mm < {MIN_CHAIR_CLEARANCE_M * 1000:.1f}mm "
            f"(link={_meta('worst_chair_link', '')}, chair={_meta('worst_chair_name', '')}, "
            f"phase={_meta('worst_chair_phase', '')}, step={_meta('worst_chair_step', -1)})"
        )
    if int(privileged.get("fixed_base_align", 0)) == 1:
        base_mot = float(privileged.get("base_motion_m", 0.0))
        assert base_mot <= MAX_FIXED_BASE_MOTION_M, (
            f"fixed_base_align robot base moved: base_motion={base_mot * 1000:.1f}mm > "
            f"{MAX_FIXED_BASE_MOTION_M * 1000:.1f}mm"
        )
    assert b_open > OPEN_SHARE, f"body_hand_openness tail min {b_open:.3f} <= {OPEN_SHARE}"
    assert i_open > OPEN_SHARE, f"idle_hand_openness tail min {i_open:.3f} <= {OPEN_SHARE}"
    assert w_err <= WAIST_STAND_TOL, f"waist_err tail max {w_err:.4f} > {WAIST_STAND_TOL}"
    assert l_err <= LIFT_STAND_TOL, f"lift_err tail max {l_err:.4f} > {LIFT_STAND_TOL}"
    assert ba_err <= ARM_STAND_TOL, f"body_arm_err tail max {ba_err:.4f} > {ARM_STAND_TOL}"
    assert ia_err <= ARM_STAND_TOL, f"idle_arm_err tail max {ia_err:.4f} > {ARM_STAND_TOL}"
    policy_agnostic = int(privileged.get("policy_agnostic_eval", 0)) == 1
    if not policy_agnostic:
        if final_phase is not None:
            assert str(final_phase) == "done", f"incomplete final_phase={final_phase!r}"
        else:
            assert int(privileged.get("final_phase_ok", 0)) == 1, "incomplete final_phase"

    if target_bev in ("sprite", "pepsi"):
        assert target_mass >= MIN_CAN_MASS_KG, (
            f"350 ml can simulated mass too light: {target_mass:.3f}kg < {MIN_CAN_MASS_KG:.3f}kg"
        )
    elif target_bev == "water_bottle":
        assert target_mass >= MIN_WATER_BOTTLE_MASS_KG, (
            f"550 ml water bottle simulated mass too light: {target_mass:.3f}kg < {MIN_WATER_BOTTLE_MASS_KG:.3f}kg"
        )

    res = {
        "target_beverage": target_bev,
        "target_mass_kg": round(target_mass, 4),
        "start_dz_m": round(start_dz, 4),
        "final_dz_mm": round(final_dz * 1000.0, 2),
        "final_tilt_deg": round(final_tilt, 2),
        "release_drift_xy_mm": round(rel_drift * 1000.0, 2),
        "min_arm_hand_table_clearance_mm": round(tbl_clr * 1000.0, 2),
        "waist_yaw_max_abs_deg": round(float(privileged.get("waist_yaw_max_abs_deg", 0.0)), 2),
        "accepted": True,
    }
    if ch_clr is not None:
        res["min_chair_clearance_mm"] = round(float(ch_clr) * 1000.0, 2)
        res["worst_chair_link"] = str(_meta("worst_chair_link", ""))
    return res


__all__ = ["ACCEPTANCE", "HOLD", "RECORD_TO_END", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
