"""scripts/datagen plugin for G1-D Wuji Hand 2.1 57D wholebody `g1d_pick_anything`.

Uses `scripts.dexhands.x_anything_wuji.wuji_pick_anything_actions` (multi-primitive grasp: power_wrap /
tripod_pinch / lateral + thumb-first tactile-gated closure on native 10-channel `*_distal` contact sensors +
adaptive waist/lift, rate-limited by WholeBodyLimiter). Exposes `selected_grasp_world` for 2D affordance recording.

Collect with:
    ofw-sim python scripts/datagen/collect.py \\
        --task g1d_pick_anything --plugin g1d_pick_anything_wuji_hand2_1 \\
        --env-cfg g1d_office_wuji_hand2_1_x_anything_wb --seed <seed> --layout-ids 0..19 \\
        --record-depth --record-affordance-2d --record-tactile --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from scripts.datagen import early_abort
from scripts.datagen.plugins import g1d_pick_anything as base
from scripts.dexhands import humanlike_motion as hm
from scripts.g1d import affordance_dexhand as dex_plan, affordance_wuji as wuji_plan

TASK = base.TASK
ACCEPTANCE = "pick_anything_wuji_hand2_1_v1"
STEP_LIM = 900  # 30 s at 30 Hz: wholebody adapt + side approach + tactile closure + column lift
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit


class Episode(base.Episode):
    """Pick-anything episode driven by Wuji Hand 2.1 57D wholebody expert with per-episode diagnostics."""

    def __init__(self, env: Any) -> None:
        super().__init__(env)
        self.grasp_info: dict[str, Any] = {}
        self.expert_mode = dex_plan.resolve_expert_mode()
        self.dexhand_stage_outcomes = []
        self.stage_runner = None
        self._gen = None

    def _on_stage_summary(self, summary, outcomes) -> None:
        self.stage_runner = summary
        self.dexhand_stage_outcomes = list(outcomes)

    @property
    def selected_grasp_world(self) -> np.ndarray | None:
        return dex_plan.resolve_live_selected_grasp_world(self.env, self.grasp_info, label="target")

    def actions(self):
        self.env._dexhand_stage_callback = self._on_stage_summary
        verified_only = os.environ.get("OFW_WUJI_VERIFIED_ONLY", "").strip().lower() in ("1", "true", "yes")
        self._gen = wuji_plan.pick_anything_wuji_affordance_actions(
            self.env, verified_only=verified_only, info_out=self.grasp_info, expert_mode=self.expert_mode
        )
        return self._gen

    def summary(self):
        if getattr(self, "_gen", None) is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        out = super().summary()
        poses = np.asarray(self.history["object_poses"], dtype=np.float64)
        attribution = dex_plan.classify_pick_failure(
            poses,
            self.labels,
            np.asarray(self.meta["start"], dtype=np.float64),
            lift_thresh=base.LIFT,
            stay_xy=base.STAY,
            stay_z=base.STAY_Z,
            hold_frames=HOLD,
        )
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
                "failure_attribution": attribution,
                "hand_name": self.grasp_info.get("hand_name", wuji_plan.WUJI_GRIPPER_KEY),
                "expert_mode": self.expert_mode,
                "motion_profile": self.grasp_info.get("motion_profile") or hm.motion_profile(),
                "stage_attribution": early_abort.build_episode_stage_attribution(self),
            }
        )
        return out


__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
