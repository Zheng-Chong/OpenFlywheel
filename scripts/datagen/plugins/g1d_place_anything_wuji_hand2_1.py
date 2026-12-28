"""scripts/datagen plugin for G1-D Wuji Hand 2.1 57D wholebody `g1d_place_anything` (把 X 放到 Y 上).

Uses `scripts.dexhands.x_anything_wuji.wuji_place_anything_actions` (multi-primitive tactile-gated grasp +
wholebody carry/placement + clean fingers-first release). Exposes `selected_grasp_world` for 2D affordance recording.

Collect with:
    ofw-sim python scripts/datagen/collect.py \\
        --task g1d_place_anything --plugin g1d_place_anything_wuji_hand2_1 \\
        --env-cfg g1d_office_wuji_hand2_1_x_anything_wb --seed <seed> --layout-ids 0..19 \\
        --record-depth --record-affordance-2d --record-tactile --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from scripts.datagen import early_abort
from scripts.datagen.plugins import g1d_place_anything as base
from scripts.dexhands import humanlike_motion as hm
from scripts.g1d import affordance_dexhand as dex_plan, affordance_wuji as wuji_plan

TASK = base.TASK
KIND = base.KIND
ACCEPTANCE = "place_anything_wuji_hand2_1_v1"
STEP_LIM = 1500  # 50 s at 30 Hz: wholebody adapt + grasp + carry + receptacle descent + release
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit


class Episode(base.Episode):
    """Place-anything episode driven by Wuji Hand 2.1 57D wholebody expert."""

    task, kind = TASK, KIND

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
        self._gen = wuji_plan.place_anything_wuji_affordance_actions(
            self.env,
            kind=self.kind,
            verified_only=verified_only,
            info_out=self.grasp_info,
            expert_mode=self.expert_mode,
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
