"""scripts/datagen plugin for G1-D Wuji Hand 2.1 57D wholebody `g1d_handover_anything` (把 X 交给另一只手再放到 Y 上).

Uses `scripts.dexhands.x_anything_wuji.wuji_handover_anything_actions` and native Wuji Hand 2.1 fingertip
`*_distal` contact sensors (`get_tactile_contact`) for the handover `pad_forces` check ([thumb_N, max_opp_N])
and exact Wuji Hand 2.1 link names (`l_/r_` prefix) for inter-hand clearance (`hand_gap`).

Collect with:
    ofw-sim python scripts/datagen/collect.py \\
        --task g1d_handover_anything --plugin g1d_handover_anything_wuji_hand2_1 \\
        --env-cfg g1d_office_wuji_hand2_1_x_anything_wb --seed <seed> --layout-ids 0..19 \\
        --record-depth --record-affordance-2d --record-tactile --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from scripts.datagen import early_abort
from scripts.datagen.plugins import g1d_handover_anything as base
from scripts.datagen.plugins.g1d_build_block_pattern import gripper_openness
from scripts.dexhands import humanlike_motion as hm, x_anything_sharpa as xas
from scripts.g1d import affordance_dexhand as dex_plan, affordance_wuji as wuji_plan, scripted_demo as demo

TASK = base.TASK
KIND = base.KIND
ACCEPTANCE = "handover_anything_wuji_hand2_1_v1"
STEP_LIM = 2400  # 80 s at 30 Hz: giver grasp (incl. retry) + mid-air handover + taker place + release + HOLD
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit

WUJI_ARM_LINKS = (
    "elbow_link",
    "wrist_roll_link",
    "wrist_pitch_link",
    "wrist_yaw_link",
)
WUJI_HAND_LINKS = (
    "mount",
    "wrist",
    "thumb_distal",
    "thumb_tip",
    "index_finger_distal",
    "index_finger_tip",
    "middle_finger_distal",
    "middle_finger_tip",
    "ring_finger_distal",
    "ring_finger_tip",
    "pinky_distal",
    "pinky_tip",
)


def wuji_hand_bodies(env: Any):
    """[(arm, [body_idx, ...]) per target arm] using Wuji Hand 2.1 link names, in robot_list order."""
    out, sides = [], []
    for robot in env.robot_manager.robot_list:
        if robot.type != "target":
            continue
        arm = demo.Arm(env, robot)
        side = "left" if "left" in robot.gripper_name else "right"
        prefix = "l_" if side == "left" else "r_"
        names = arm.key.body_names
        candidates = [f"{side}_{n}" for n in WUJI_ARM_LINKS] + [f"{prefix}{n}" for n in WUJI_HAND_LINKS]
        ids = [names.index(n) for n in candidates if n in names]
        out.append((arm, ids))
        sides.append(side)
    return out, sides


def wuji_pad_forces(env: Any, robot: Any) -> np.ndarray:
    """Return [thumb_N, max_opposing_finger_N] from native Wuji Hand 2.1 `*_distal` contact sensors."""
    f = xas.read_fingertip_forces(env, robot)
    if f is None:
        return np.zeros(2, dtype=np.float32)
    return np.array([float(f[0]), float(np.max(f[1:]))], dtype=np.float32)


class Episode(base.Episode):
    """Handover-anything episode driven by Wuji Hand 2.1 57D wholebody expert."""

    task, kind = TASK, KIND

    def __init__(self, env: Any) -> None:
        super().__init__(env)
        self.grasp_info: dict[str, Any] = {}
        self.expert_mode = dex_plan.resolve_expert_mode()
        self.dexhand_stage_outcomes = []
        self.stage_runner = None
        self._gen = None
        bodies, hands = wuji_hand_bodies(env)
        if all(ids for _, ids in bodies):
            self.bodies = bodies
            self.meta["hands"] = hands

    def _on_stage_summary(self, summary, outcomes) -> None:
        self.stage_runner = summary
        self.dexhand_stage_outcomes = list(outcomes)

    @property
    def selected_grasp_world(self) -> np.ndarray | None:
        return dex_plan.resolve_live_selected_grasp_world(self.env, self.grasp_info, label="target")

    def actions(self):
        self.env._dexhand_stage_callback = self._on_stage_summary
        verified_only = os.environ.get("OFW_WUJI_VERIFIED_ONLY", "").strip().lower() in ("1", "true", "yes")
        self._gen = wuji_plan.handover_anything_wuji_affordance_actions(
            self.env, verified_only=verified_only, info_out=self.grasp_info, expert_mode=self.expert_mode
        )
        return self._gen

    def step(self):
        poses = self.poses()
        opening = np.asarray(gripper_openness(self.env), dtype=np.float32)
        forces = np.asarray([wuji_pad_forces(self.env, arm.robot) for arm, _ in self.bodies], dtype=np.float32)
        gap = base.hand_gap(self.bodies)
        for key, value in (("object_poses", poses), ("gripper_openness", opening), ("pad_forces", forces)):
            self.history[key].append(np.asarray(value, dtype=np.float32))
        self.history["hand_gap"].append(np.float32(gap))
        self.fail = self.tracker.update(self.frame, poses, opening, forces, gap)
        self.frame += 1
        self.last = self.fail is None
        return self.last

    def summary(self):
        if getattr(self, "_gen", None) is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        out = super().summary()
        if self.stage_runner is None and hasattr(self.env, "_dexhand_stage_summary"):
            self.stage_runner = self.env._dexhand_stage_summary
        if not self.dexhand_stage_outcomes and hasattr(self.env, "_dexhand_stage_outcomes"):
            self.dexhand_stage_outcomes = list(self.env._dexhand_stage_outcomes)
        out.update(
            {
                "grasp_source": self.grasp_info.get("grasp_source", "unknown"),
                "grasp_type": self.grasp_info.get("grasp_type", "unknown"),
                "grasp_id": self.grasp_info.get("grasp_id", ""),
                "execution_mode": self.grasp_info.get("execution_mode", "unknown"),
                "hand_side": self.grasp_info.get("hand_side", "unknown"),
                "part_tag": self.grasp_info.get("part_tag", "unknown"),
                "verified": bool(self.grasp_info.get("verified", False)),
                "candidates_raw": int(self.grasp_info.get("candidates_raw", 0)),
                "candidates_after_filter": int(self.grasp_info.get("candidates_after_filter", 0)),
                "tactile_trigger": self.grasp_info.get("tactile_trigger"),
                "peak_force_n": self.grasp_info.get("peak_force_n"),
                "grasp_retry": bool(self.grasp_info.get("grasp_retry", False)),
                "hand_name": self.grasp_info.get("hand_name", wuji_plan.WUJI_GRIPPER_KEY),
                "expert_mode": self.expert_mode,
                "motion_profile": self.grasp_info.get("motion_profile") or hm.motion_profile(),
                "stage_attribution": early_abort.build_episode_stage_attribution(self),
            }
        )
        return out


__all__ = ["ACCEPTANCE", "HOLD", "KIND", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
