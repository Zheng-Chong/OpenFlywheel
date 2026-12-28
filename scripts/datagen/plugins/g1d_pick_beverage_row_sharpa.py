"""Datagen plugin for `g1d_pick_beverage_row` (G1-D Sharpa Wave W01 SE wholebody).

Selects and extracts the commanded beverage (`sprite` 365 g, `pepsi` 365 g, or `water_bottle` 550 g) from
three densely packed retail-shelf columns (4-5 per column) on the ShenZhen lab tabletop with ZERO disturbance
to the remaining drinks, transfers mid-air to the second hand for a dead-upright standard standing hold, and
audits strict ZERO arm/hand-to-table contact across every frame.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.datagen import dexhand_policy  # noqa: E402
from scripts.dexhands import (  # noqa: E402
    beverage_row_layouts as brl,
    beverage_row_sharpa as brs,
    x_anything_sharpa as xas,
)
from scripts.g1d import scripted_demo as sd  # noqa: E402

TASK = "g1d_pick_beverage_row"
ACCEPTANCE = "pick_beverage_row_sharpa_v2"
STEP_LIM = 2400  # ~80 s at 30 Hz (headroom for ultra-calm C2 S-curve anti-wobble trajectories + jitter)
RECORD_TO_END = True
TAIL = 15
HOLD = 15

_BEV_TO_CODE = {"sprite": 0, "pepsi": 1, "water_bottle": 2}
_CODE_TO_BEV = {v: k for k, v in _BEV_TO_CODE.items()}

# Strict audit thresholds
MIN_LIFT_Z = 0.14  # m commanded beverage must remain lifted at episode end
MAX_TARGET_TILT_DEG = 3.0  # deg target beverage uprightness at episode end (rock-steady upright!)
MAX_HOLD_SLIP_M = 0.005  # m (5 mm!) max vertical slip during final standing hold
MAX_POST_RELEASE_DROP_M = 0.002  # m (2 mm!) max vertical drop during top-hand release load transfer
MAX_PREGRASP_TARGET_XY_M = 0.003  # m (3 mm!) max pre-grasp bump of target drink during base_align/pre_shape/approach
MAX_PREGRASP_TARGET_TILT_DEG = 1.5  # deg max pre-grasp tilt of target drink
MAX_OTHER_XY_DISTURB = 0.002  # m (2 mm!) max XY disturbance of ANY non-target beverage across entire episode
MAX_OTHER_Z_DISTURB = 0.002  # m (2 mm!) max Z disturbance of ANY non-target beverage
MAX_OTHER_TILT_DEG = 1.0  # deg max tilt of ANY non-target beverage
MAX_WAIST_YAW_DEG = 2.0  # deg rock-solid torso yaw stability across entire episode
MAX_WAIST_YAW_DEG_ROUND_TABLE = 1.5  # deg stricter torso anti-wobble gate on round lounge table
MIN_BODY_HAND_FORCE_N = 1.0  # N second hand must firmly grasp & hold the beverage body
MIN_ARM_HAND_TABLE_CLEARANCE_M = 0.008  # m (+8.0 mm!) strict ZERO hand/arm-to-table contact across ALL frames
MIN_INTER_HAND_CLEARANCE_M = 0.010  # m (+10.0 mm!) strict ZERO left-vs-right hand/wrist collision across ALL frames
MIN_CHAIR_CLEARANCE_M = 0.020  # m (+20.0 mm!) strict ZERO arm/hand/AGV-base chair contact across ALL frames
MAX_FIXED_BASE_MOTION_M = 0.005  # m (5.0 mm!) max AGV base motion when fixed_base_align=True (61D EWAM contract)
MIN_CAN_MASS_KG = 0.340  # kg minimum simulated mass for full 350 ml aluminum cans (~0.365 kg)
MIN_WATER_BOTTLE_MASS_KG = 0.520  # kg minimum simulated mass for full 550 ml water bottle (~0.550 kg)


def _read_live_mass(obj: Any) -> float | None:
    """Query actual PhysX rigid-body mass (falling back to configured `obj.mass` if sim view unavailable)."""
    for fn in ("get_mass",):
        getter = getattr(obj, fn, None)
        if callable(getter):
            try:
                val = getter()
                if val is not None:
                    arr = np.asarray(val, dtype=float).reshape(-1)
                    if arr.size and float(arr[0]) > 0.0:
                        return float(arr[0])
            except Exception:
                pass
    view = getattr(obj, "_rigid_prim_view", None)
    if view is not None and hasattr(view, "get_masses"):
        try:
            arr = np.asarray(view.get_masses(), dtype=float).reshape(-1)
            if arr.size and float(arr[0]) > 0.0:
                return float(arr[0])
        except Exception:
            pass
    m = getattr(obj, "mass", None)
    return float(m) if m is not None else None


class Episode:
    """Episode wrapper for `g1d_pick_beverage_row` with multi-drink, bimanual, base & arm-table clearance telemetry."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.lm = env.scene_manager.layout_manager
        self.expert_mode = dexhand_policy.resolve_expert_mode()
        self.reject: str | None = None
        self.state: dict[str, Any] = {}

        layout = self.lm.saved_layouts[0] or {}
        self.instruction = str(layout.get("Instruction", ""))
        self.gen_meta = dict(layout.get("Generalization") or {})
        self.table_z = float((layout.get("Room") or {}).get("table_height", brl.TABLE_HEIGHT))

        rigid = env.scene_manager.config["env0"]["Rigid"]
        self.all_labels = sorted(e["label"] for es in rigid.values() for e in es)
        self.target_label = "target_drink"
        self.other_labels = [lbl for lbl in self.all_labels if lbl != self.target_label]

        # Record exact initial poses after settle AND verify live PhysX rigid-body masses!
        self.start_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.simulated_masses_by_type: dict[str, float] = {}
        self.target_mass_kg: float = 0.0
        self.target_beverage: str = str(self.gen_meta.get("target_beverage", ""))

        for lbl in self.all_labels:
            p, q = self.lm.get_instance_pose(0, label=lbl)
            self.start_poses[lbl] = (sd.as_np(p).copy(), sd.as_np(q).copy())
            inst_name = self.lm.get_instance_name(0, lbl)
            obj = self.lm.get_scene_object(0, inst_name)
            live_m = _read_live_mass(obj)
            bev_type = str((getattr(obj, "instance_config", {}) or {}).get("beverage_type", ""))
            if not bev_type:
                cat = str((getattr(obj, "instance_config", {}) or {}).get("category", ""))
                for k, sp in brl.BEVERAGE_SPECS.items():
                    if sp.category == cat:
                        bev_type = k
                        break
            if live_m is not None and bev_type:
                self.simulated_masses_by_type[bev_type] = round(float(live_m), 4)
            if lbl == self.target_label:
                if live_m is not None:
                    self.target_mass_kg = round(float(live_m), 4)
                if bev_type:
                    self.target_beverage = bev_type

        robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
        self.body_rb = next((r for r in robots if hasattr(r, "body_dims")), None)
        self.start_base_pose = [0.0, 0.0, 0.0]
        if self.body_rb is not None:
            bst0 = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
            self.start_base_pose = [float(v) for v in bst0.get("base_pose", [0.0, 0.0, 0.0])]
        arms = [sd.Arm(env, r) for r in robots]
        self.robots_by_arm = {("left" if a.arm_key.startswith("left") else "right"): r for a, r in zip(arms, robots)}
        self.table_monitor = brs.ArmTableClearanceMonitor.from_layout(env, arms[0].key, layout)
        self.hh_monitor = brs.InterHandClearanceMonitor(env, arms[0].key)
        self.chair_monitor = brs.ChairClearanceMonitor.from_layout(env, arms[0].key, layout)
        self.expected_body_side = self._resolve_expected_body_side()
        self.fixed_base_align = bool(self.gen_meta.get("fixed_base_align", False))

        self.history: dict[str, list[Any]] = {
            "phase": [],
            "target_xy": [],
            "target_dz": [],
            "target_tilt": [],
            "max_other_xy": [],
            "max_other_z": [],
            "max_other_tilt": [],
            "left_contact_n": [],
            "right_contact_n": [],
            "pick_contact_n": [],
            "body_contact_n": [],
            "waist_yaw_deg": [],
            "arm_table_clearance_m": [],
            "inter_hand_clearance_m": [],
            "chair_clearance_m": [],
            "base_pose": [],
        }

    def _resolve_expected_body_side(self) -> str:
        """Resolve expected body-holding side from layout `Generalization` (handles all 6 column orders)."""
        side = str(self.gen_meta.get("body_side", "")).lower()
        if side in ("left", "right"):
            return side
        pick_side = str(self.gen_meta.get("pick_side", "")).lower()
        if pick_side in ("left", "right"):
            return "right" if pick_side == "left" else "left"
        if "target_col_idx" in self.gen_meta:
            return "right" if int(self.gen_meta["target_col_idx"]) == 0 else "left"
        col_order = self.gen_meta.get("column_order")
        if col_order and self.target_beverage in col_order:
            return "right" if list(col_order).index(self.target_beverage) == 0 else "left"
        return str(brl.PLACE_BODY_SIDE.get(self.target_beverage, "")).lower()

    def actions(self):
        return brs.sharpa_beverage_row_actions(self.env, target_label=self.target_label, state=self.state)

    @staticmethod
    def _pose_tilt_deg(quat_wxyz: np.ndarray) -> float:
        rot = sd.from_wxyz(quat_wxyz)
        return float(np.degrees(np.arccos(np.clip(rot.as_matrix()[2, 2], -1.0, 1.0))))

    def step(self) -> bool:
        phase = str(self.state.get("phase", "init"))
        step_idx = len(self.history["phase"])
        tp, tq = self.lm.get_instance_pose(0, label=self.target_label)
        tp, tq = sd.as_np(tp), sd.as_np(tq)
        tp0 = self.start_poses[self.target_label][0]
        t_xy = float(np.linalg.norm(tp[:2] - tp0[:2]))
        t_dz = float(tp[2] - tp0[2])
        t_tilt = self._pose_tilt_deg(tq)

        max_oxy = 0.0
        max_oz = 0.0
        max_otilt = 0.0
        for lbl in self.other_labels:
            p, q = self.lm.get_instance_pose(0, label=lbl)
            p, q = sd.as_np(p), sd.as_np(q)
            p0 = self.start_poses[lbl][0]
            max_oxy = max(max_oxy, float(np.linalg.norm(p[:2] - p0[:2])))
            max_oz = max(max_oz, abs(float(p[2] - p0[2])))
            max_otilt = max(max_otilt, self._pose_tilt_deg(q))

        left_f = 0.0
        right_f = 0.0
        pick_f = 0.0
        body_f = 0.0
        pick_key = str(self.state.get("pick_arm_key", ""))
        body_key = str(self.state.get("body_arm_key", ""))
        default_body_side = getattr(self, "expected_body_side", "") or self._resolve_expected_body_side()
        for side_tag, rb in self.robots_by_arm.items():
            f5 = xas.read_fingertip_forces(self.env, rb)
            fmax = float(np.max(f5)) if f5 is not None else 0.0
            if side_tag == "left":
                left_f = fmax
            elif side_tag == "right":
                right_f = fmax
            if pick_key.startswith(side_tag):
                pick_f = fmax
            if body_key.startswith(side_tag):
                body_f = fmax
        if not body_key:
            # Policy-agnostic fallback (when closed-loop learned policy drives env without expert self.state):
            # use target drink's paired body hand force, or max of either hand holding the lifted drink.
            if default_body_side == "left":
                body_f = left_f
            elif default_body_side == "right":
                body_f = right_f
            else:
                body_f = max(left_f, right_f)
        if not pick_key:
            pick_f = max(left_f, right_f)

        wy = 0.0
        bp = [0.0, 0.0, 0.0]
        if self.body_rb is not None:
            bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
            wy = float(np.degrees(bst["waist_joint_state"][0]))
            bp = [float(v) for v in bst.get("base_pose", [0.0, 0.0, 0.0])]

        tbl_clr = self.table_monitor.sample(step_idx, phase)
        hh_clr = self.hh_monitor.sample(step_idx, phase)
        ch_clr = self.chair_monitor.sample(step_idx, phase)

        self.history["phase"].append(phase)
        self.history["target_xy"].append(t_xy)
        self.history["target_dz"].append(t_dz)
        self.history["target_tilt"].append(t_tilt)
        self.history["max_other_xy"].append(max_oxy)
        self.history["max_other_z"].append(max_oz)
        self.history["max_other_tilt"].append(max_otilt)
        self.history["left_contact_n"].append(left_f)
        self.history["right_contact_n"].append(right_f)
        self.history["pick_contact_n"].append(pick_f)
        self.history["body_contact_n"].append(body_f)
        self.history["waist_yaw_deg"].append(wy)
        self.history["arm_table_clearance_m"].append(tbl_clr)
        self.history["inter_hand_clearance_m"].append(hh_clr)
        self.history["chair_clearance_m"].append(ch_clr)
        self.history["base_pose"].append(bp)
        expert_phases_present = bool(self.state.get("stages")) or any(ph != "init" for ph in self.history["phase"])
        if self.state.get("aborted_reason"):
            return False
        if expert_phases_present:
            if phase not in ("stand_hold", "done"):
                return False
        else:
            # Policy-agnostic mode: fast pre-filter before running full strict state check
            if t_dz < MIN_LIFT_Z or t_tilt > MAX_TARGET_TILT_DEG:
                return False
        try:
            summary = self.summary()
            audit(summary, {"frames": max(61, len(self.history["phase"]))})
            return True
        except AssertionError:
            return False

    def _compute_metrics(self) -> tuple[dict[str, Any], dict[str, Any]]:
        h = self.history
        n = len(h["target_dz"])

        expert_phases_present = bool(self.state.get("stages")) or any(ph != "init" for ph in h["phase"])

        # Vertical slip during final standard standing hold verification (last 30 + tail frames;
        # falls back to last HOLD frames under policy-agnostic rollout without expert phases)
        stand_dzs = [dz for ph, dz in zip(h["phase"], h["target_dz"]) if ph in ("stand_hold", "done")]
        if stand_dzs:
            tail_dzs = stand_dzs[-35:] if len(stand_dzs) >= 2 else []
        else:
            tail_dzs = h["target_dz"][-HOLD:] if n >= 2 else []
        hold_slip_m = max(0.0, float(max(tail_dzs) - tail_dzs[-1])) if len(tail_dzs) >= 2 else 0.0

        # Vertical drop during top-hand release load transfer onto body hand
        bim_dzs = [dz for ph, dz in zip(h["phase"], h["target_dz"]) if ph == "bimanual_hold"]
        rel_dzs = [dz for ph, dz in zip(h["phase"], h["target_dz"]) if ph == "top_release"]
        post_release_drop_m = max(0.0, float(bim_dzs[-1] - min(rel_dzs))) if (bim_dzs and rel_dzs) else 0.0

        # Pre-grasp bump on target drink strictly before grasp begins (expert phase or first contact/lift)
        if expert_phases_present:
            pregrasp_xys = [
                xy
                for ph, xy in zip(h["phase"], h["target_xy"])
                if ph in ("init", "base_align", "pre_shape", "approach")
            ]
            pregrasp_tilts = [
                tl
                for ph, tl in zip(h["phase"], h["target_tilt"])
                if ph in ("init", "base_align", "pre_shape", "approach")
            ]
        else:
            first_grasp = n
            for idx in range(n):
                if h["target_dz"][idx] >= 0.010 or max(h["left_contact_n"][idx], h["right_contact_n"][idx]) >= 0.5:
                    first_grasp = idx
                    break
            pregrasp_xys = h["target_xy"][:first_grasp]
            pregrasp_tilts = h["target_tilt"][:first_grasp]
        max_pregrasp_xy = float(max(pregrasp_xys)) if pregrasp_xys else 0.0
        max_pregrasp_tilt = float(max(pregrasp_tilts)) if pregrasp_tilts else 0.0

        if expert_phases_present:
            pick_active_f = [
                f
                for ph, f in zip(h["phase"], h["pick_contact_n"])
                if ph in ("grasp", "lift", "carry_transfer", "body_grasp")
            ]
            body_active_f = [
                f
                for ph, f in zip(h["phase"], h["body_contact_n"])
                if ph in ("body_grasp", "bimanual_hold", "top_release", "stand_hold", "done")
            ]
        else:
            pick_active_f = [max(lf, rf) for lf, rf in zip(h["left_contact_n"], h["right_contact_n"])]
            # During final lifted hold window, require live fingertip holding force on the layout-specified body hand
            # (or either hand when column order / side is unspecified in policy-agnostic mode).
            default_body_side = getattr(self, "expected_body_side", "") or self._resolve_expected_body_side()
            tail_n = min(n, HOLD)
            body_active_f = []
            for i in range(n - tail_n, n):
                if h["target_dz"][i] < MIN_LIFT_Z:
                    continue
                if default_body_side == "left":
                    body_active_f.append(h["left_contact_n"][i])
                elif default_body_side == "right":
                    body_active_f.append(h["right_contact_n"][i])
                else:
                    body_active_f.append(max(h["left_contact_n"][i], h["right_contact_n"][i]))
        bp0 = getattr(self, "start_base_pose", None)
        if bp0 is None:
            bp0 = h["base_pose"][0] if n else [0.0, 0.0, 0.0]
        bp_end = h["base_pose"][-1] if n else list(bp0)
        base_disp_m = float(np.hypot(bp_end[0], bp_end[1]))
        base_motion_m = max(float(np.hypot(bp[0] - bp0[0], bp[1] - bp0[1])) for bp in h["base_pose"]) if n else 0.0
        base_align_steps = sum(1 for ph in h["phase"] if ph == "base_align")
        hh_by_phase: dict[str, float] = {}
        for ph, hh in zip(h["phase"], h["inter_hand_clearance_m"]):
            hh_mm = round(float(hh) * 1000.0, 2)
            if ph not in hh_by_phase or hh_mm < hh_by_phase[ph]:
                hh_by_phase[ph] = hh_mm

        scene_profile = str(self.gen_meta.get("scene_profile", "shenzhen_lab"))
        final_phase = h["phase"][-1] if n else "init"
        can_masses = [float(v) for k, v in self.simulated_masses_by_type.items() if k in ("sprite", "pepsi")]
        water_masses = [float(v) for k, v in self.simulated_masses_by_type.items() if k == "water_bottle"]

        mob = self.state.get("mobile_approach") or {}
        # Strictly HDF5-native numeric scalars (no nested dicts, None, or Unicode arrays) for collect.write_trajectory()
        priv: dict[str, Any] = {
            "frames": int(n),
            "is_round_table": int(scene_profile.lower().startswith("round_lounge_")),
            "fixed_base_align": int(bool(self.gen_meta.get("fixed_base_align", False))),
            "mobile_pos_err_m": float(mob.get("pos_err_m", 0.0)),
            "mobile_yaw_err_deg": float(mob.get("yaw_err_deg", 0.0)),
            "mobile_stall_backoffs": int(mob.get("stall_backoffs", 0)),
            "mobile_steps": int(mob.get("steps", 0)),
            "target_beverage_code": int(_BEV_TO_CODE.get(self.target_beverage, -1)),
            "target_mass_kg": float(self.target_mass_kg),
            "min_can_mass_live_kg": float(min(can_masses)) if can_masses else float("nan"),
            "min_water_mass_live_kg": float(min(water_masses)) if water_masses else float("nan"),
            "total_drinks": int(len(self.all_labels)),
            "front_yaw_deg": float(self.state.get("front_yaw_deg", 0.0)),
            "base_displacement_m": round(base_disp_m, 4),
            "base_motion_m": round(base_motion_m, 4),
            "base_align_steps": int(base_align_steps),
            "base_yaw_final_deg": round(float(np.degrees(bp_end[2])), 2),
            "policy_agnostic_eval": int(not expert_phases_present),
            "final_phase_ok": int((not expert_phases_present) or (final_phase in ("done", "stand_hold"))),
            "target_dz_end": float(h["target_dz"][-1]) if n else 0.0,
            "target_dz_max": float(max(h["target_dz"])) if n else 0.0,
            "target_tilt_end_deg": float(h["target_tilt"][-1]) if n else 90.0,
            "hold_slip_m": round(hold_slip_m, 5),
            "post_release_drop_m": round(post_release_drop_m, 5),
            "pregrasp_target_xy_m": round(max_pregrasp_xy, 5),
            "pregrasp_target_tilt_deg": round(max_pregrasp_tilt, 3),
            "max_other_xy_m": float(max(h["max_other_xy"])) if n else 0.0,
            "max_other_z_m": float(max(h["max_other_z"])) if n else 0.0,
            "max_other_tilt_deg": float(max(h["max_other_tilt"])) if n else 0.0,
            "pick_hand_peak_force_n": float(max(pick_active_f)) if pick_active_f else 0.0,
            "body_hand_peak_force_n": float(max(body_active_f)) if body_active_f else 0.0,
            "waist_yaw_max_abs_deg": float(max(abs(w) for w in h["waist_yaw_deg"])) if n else 0.0,
            "min_arm_hand_table_clearance_m": round(float(self.table_monitor.min_clearance_m), 5),
            "worst_table_step": int(self.table_monitor.worst_step),
            "min_inter_hand_clearance_m": round(float(self.hh_monitor.min_clearance_m), 5),
            "min_inter_hand_clearance_mm": round(float(self.hh_monitor.min_clearance_m) * 1000.0, 2),
            "worst_hh_step": int(self.hh_monitor.worst_step),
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
            "simulated_masses_by_type_kg": dict(self.simulated_masses_by_type),
            "pick_arm": self.state.get("pick_arm_key", ""),
            "body_arm": self.state.get("body_arm_key", ""),
            "expected_body_side": getattr(self, "expected_body_side", ""),
            "column_order": list(self.gen_meta.get("column_order") or []),
            "per_col_counts": list(self.gen_meta.get("per_col_counts") or []),
            "final_phase": final_phase,
            "stages": dict(self.state.get("stages", {})),
            "worst_table_link": self.table_monitor.worst_link,
            "worst_table_phase": self.table_monitor.worst_phase,
            "worst_hh_left_link": self.hh_monitor.worst_left_link,
            "worst_hh_right_link": self.hh_monitor.worst_right_link,
            "worst_hh_phase": self.hh_monitor.worst_phase,
            "min_inter_hand_clearance_by_phase_mm": hh_by_phase,
            "stage_attribution": {
                "stages": dict(self.state.get("stages", {})),
                "final_phase": final_phase,
            },
        }
        if self.state.get("mobile_approach"):
            summary["mobile_approach"] = dict(self.state["mobile_approach"])
        if self.state.get("aborted_reason"):
            summary["aborted_reason"] = str(self.state["aborted_reason"])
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


def _scalar_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(np.asarray(val).reshape(-1)[0])
    return None if np.isnan(f) else f


def audit(privileged: dict[str, Any], quality: dict[str, Any] | None = None) -> dict[str, Any]:
    """Strict Task 4 acceptance criteria:
    1. Zero pre-grasp collision on target drink (XY <= 3 mm, tilt <= 1.5 deg).
    2. ALL 11-14 remaining densely packed drinks strictly undisturbed (XY <= 2 mm, Z <= 2 mm, tilt <= 1.0 deg).
    3. Unified bimanual top-pick -> body-grasp completed: second hand holds beverage firmly aloft
       (dz >= 0.14 m, tilt <= 3.0 deg, hold_slip <= 5 mm, post_release_drop <= 2 mm, body_hand_force >= 1.0 N).
    4. STRICT ZERO arm/hand-to-table contact across ALL frames (min_arm_hand_table_clearance >= +8.0 mm).
    5. Realistic full-beverage PhysX mass verified for ALL drink types (>= 0.34 kg cans, >= 0.52 kg water bottle).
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
    assert frames > 60, f"episode too short ({frames})"
    dz_end = float(privileged.get("target_dz_end", 0.0))
    tilt_end = float(privileged.get("target_tilt_end_deg", 90.0))
    hold_slip = float(privileged.get("hold_slip_m", 1.0))
    post_drop = float(privileged.get("post_release_drop_m", 0.0))
    pre_xy = float(privileged.get("pregrasp_target_xy_m", 0.0))
    pre_tilt = float(privileged.get("pregrasp_target_tilt_deg", 0.0))
    oxy = float(privileged.get("max_other_xy_m", 1.0))
    oz = float(privileged.get("max_other_z_m", 1.0))
    otilt = float(privileged.get("max_other_tilt_deg", 90.0))
    body_f = float(privileged.get("body_hand_peak_force_n", 0.0))
    waist_yaw = float(privileged.get("waist_yaw_max_abs_deg", 0.0))
    tbl_clr = float(privileged.get("min_arm_hand_table_clearance_m", -1.0))
    hh_clr = float(privileged.get("min_inter_hand_clearance_m", -1.0))
    chair_active = privileged.get("chair_monitor_active")
    ch_clr = (
        None
        if (chair_active is not None and int(chair_active) == 0)
        else _scalar_or_none(privileged.get("min_chair_clearance_m"))
    )
    scene_profile = str(_meta("scene_profile", "")).lower()
    if not scene_profile and int(privileged.get("is_round_table", 0)) == 1:
        scene_profile = "round_lounge_table"
    max_yaw_lim = MAX_WAIST_YAW_DEG_ROUND_TABLE if scene_profile.startswith("round_lounge_") else MAX_WAIST_YAW_DEG
    final_phase = _meta("final_phase")
    target_bev = str(_meta("target_beverage", ""))
    if not target_bev and "target_beverage_code" in privileged:
        target_bev = _CODE_TO_BEV.get(int(privileged["target_beverage_code"]), "")
    target_mass = float(privileged.get("target_mass_kg", 0.0))
    masses_by_type = dict(_meta("simulated_masses_by_type_kg") or {})

    assert pre_xy <= MAX_PREGRASP_TARGET_XY_M, (
        f"target beverage bumped before grasp: "
        f"pregrasp_xy={pre_xy * 1000:.1f}mm > {MAX_PREGRASP_TARGET_XY_M * 1000:.1f}mm"
    )
    assert pre_tilt <= MAX_PREGRASP_TARGET_TILT_DEG, (
        f"target beverage tilted before grasp: pregrasp_tilt={pre_tilt:.1f}deg > {MAX_PREGRASP_TARGET_TILT_DEG:.1f}deg"
    )
    assert dz_end >= MIN_LIFT_Z, f"target_dz_end={dz_end:.3f}m < {MIN_LIFT_Z}m"
    assert tilt_end <= MAX_TARGET_TILT_DEG, f"target_tilt_end={tilt_end:.1f}deg > {MAX_TARGET_TILT_DEG}deg"
    assert hold_slip <= MAX_HOLD_SLIP_M, (
        f"beverage slipped during hold: hold_slip={hold_slip * 1000:.1f}mm > {MAX_HOLD_SLIP_M * 1000:.1f}mm"
    )
    assert post_drop <= MAX_POST_RELEASE_DROP_M, (
        f"beverage dropped during top-hand release: {post_drop * 1000:.1f}mm > {MAX_POST_RELEASE_DROP_M * 1000:.1f}mm"
    )
    assert oxy <= MAX_OTHER_XY_DISTURB, (
        f"neighbor beverage moved horizontally: max_other_xy={oxy * 1000:.2f}mm > {MAX_OTHER_XY_DISTURB * 1000:.1f}mm"
    )
    assert oz <= MAX_OTHER_Z_DISTURB, (
        f"neighbor beverage moved vertically: max_other_z={oz * 1000:.2f}mm > {MAX_OTHER_Z_DISTURB * 1000:.1f}mm"
    )
    assert otilt <= MAX_OTHER_TILT_DEG, (
        f"neighbor beverage tilted: max_other_tilt={otilt:.2f}deg > {MAX_OTHER_TILT_DEG}deg"
    )
    assert body_f >= MIN_BODY_HAND_FORCE_N, (
        f"second hand body grasp too weak or missing: body_hand_peak_force={body_f:.2f}N < {MIN_BODY_HAND_FORCE_N}N"
    )
    assert waist_yaw <= max_yaw_lim, (
        f"torso waist yaw too large: waist_yaw_max_abs={waist_yaw:.2f}deg > {max_yaw_lim:.1f}deg"
    )
    assert tbl_clr >= MIN_ARM_HAND_TABLE_CLEARANCE_M, (
        f"arm/hand touched or came too close to table: "
        f"min_arm_hand_table_clearance={tbl_clr * 1000:.1f}mm < {MIN_ARM_HAND_TABLE_CLEARANCE_M * 1000:.1f}mm "
        f"(link={_meta('worst_table_link', '')}, phase={_meta('worst_table_phase', '')})"
    )
    assert hh_clr >= MIN_INTER_HAND_CLEARANCE_M, (
        f"left and right hands collided or came too close during handoff: "
        f"min_inter_hand_clearance={hh_clr * 1000:.1f}mm < {MIN_INTER_HAND_CLEARANCE_M * 1000:.1f}mm "
        f"(pair={_meta('worst_hh_left_link', '')}<->{_meta('worst_hh_right_link', '')}, "
        f"phase={_meta('worst_hh_phase', '')}, step={_meta('worst_hh_step', -1)})"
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
    policy_agnostic = int(privileged.get("policy_agnostic_eval", 0)) == 1
    if not policy_agnostic:
        if final_phase is not None:
            assert str(final_phase) in ("done", "stand_hold"), f"incomplete final_phase={final_phase!r}"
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

    min_can_live = _scalar_or_none(privileged.get("min_can_mass_live_kg"))
    if min_can_live is not None:
        assert min_can_live >= MIN_CAN_MASS_KG, (
            f"350 ml can simulated mass too light: {min_can_live:.3f}kg < {MIN_CAN_MASS_KG:.3f}kg"
        )
    min_water_live = _scalar_or_none(privileged.get("min_water_mass_live_kg"))
    if min_water_live is not None:
        assert min_water_live >= MIN_WATER_BOTTLE_MASS_KG, (
            f"550 ml water bottle simulated mass too light: {min_water_live:.3f}kg < {MIN_WATER_BOTTLE_MASS_KG:.3f}kg"
        )

    for bev_k, m_val in masses_by_type.items():
        m_f = float(m_val)
        if bev_k in ("sprite", "pepsi"):
            assert m_f >= MIN_CAN_MASS_KG, (
                f"350 ml can ({bev_k}) simulated mass too light: {m_f:.3f}kg < {MIN_CAN_MASS_KG:.3f}kg"
            )
        elif bev_k == "water_bottle":
            assert m_f >= MIN_WATER_BOTTLE_MASS_KG, (
                f"550 ml water bottle simulated mass too light: {m_f:.3f}kg < {MIN_WATER_BOTTLE_MASS_KG:.3f}kg"
            )

    res = {
        "target_beverage": target_bev,
        "target_mass_kg": round(target_mass, 4),
        "target_dz_end_m": round(dz_end, 4),
        "target_tilt_end_deg": round(tilt_end, 2),
        "hold_slip_mm": round(hold_slip * 1000.0, 2),
        "post_release_drop_mm": round(post_drop * 1000.0, 2),
        "pregrasp_target_xy_mm": round(pre_xy * 1000.0, 2),
        "pregrasp_target_tilt_deg": round(pre_tilt, 2),
        "max_other_xy_mm": round(oxy * 1000.0, 2),
        "max_other_z_mm": round(oz * 1000.0, 2),
        "max_other_tilt_deg": round(otilt, 2),
        "pick_hand_peak_force_n": round(float(privileged.get("pick_hand_peak_force_n", 0.0)), 2),
        "body_hand_peak_force_n": round(body_f, 2),
        "waist_yaw_max_abs_deg": round(float(privileged.get("waist_yaw_max_abs_deg", 0.0)), 2),
        "min_arm_hand_table_clearance_mm": round(tbl_clr * 1000.0, 2),
        "min_inter_hand_clearance_mm": round(hh_clr * 1000.0, 2),
        "worst_hh_pair": f"{_meta('worst_hh_left_link', '')}<->{_meta('worst_hh_right_link', '')}",
        "worst_hh_phase": str(_meta("worst_hh_phase", "")),
        "base_displacement_m": round(float(privileged.get("base_displacement_m", 0.0)), 4),
        "base_yaw_final_deg": round(float(privileged.get("base_yaw_final_deg", 0.0)), 2),
        "accepted": True,
    }
    if ch_clr is not None:
        res["min_chair_clearance_mm"] = round(float(ch_clr) * 1000.0, 2)
        res["worst_chair_link"] = str(_meta("worst_chair_link", ""))
    return res


__all__ = ["ACCEPTANCE", "HOLD", "RECORD_TO_END", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
