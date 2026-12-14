"""scripts/datagen plugin for G1-D Sharpa Wave `g1d_handover_anything` using Route A giver affordance grasp.

Uses `scripts.g1d.affordance_dexhand.handover_anything_sharpa_affordance_actions` for giver grasp/lift +
collision-free bimanual mid-air handover + taker placement, paired with native Sharpa fingertip elastomer
contact sensors (`sharpa_pad_forces`) and `selected_grasp_world` 2D affordance tracking.

Collect with:
    OFW_AFFORDANCE_DIR=/path/to/affordances \\
    ofw-sim python scripts/datagen/collect.py \\
        --task g1d_handover_anything --plugin g1d_handover_anything_sharpa_wave \\
        --env-cfg g1d_office_sharpa_x_anything_wb --seed <seed> --layout-ids 0..19 \\
        --record-depth --record-affordance-2d --record-tactile --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from scripts.datagen import early_abort
from scripts.datagen.plugins import g1d_handover_anything_sharpa as base
from scripts.g1d import affordance_dexhand as dex_plan

TASK = base.TASK
KIND = base.KIND
ACCEPTANCE = "handover_anything_sharpa_wave_v1"
STEP_LIM = 1800  # 60 s at 30 Hz: Route A giver grasp + mid-air handover + taker place + release
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit


class Episode(base.Episode):
    """Handover-anything episode driven by Route A Sharpa Wave giver affordance grasp + bimanual handover."""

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
        verified_only = os.environ.get("OFW_SHARPA_VERIFIED_ONLY", "").strip().lower() in ("1", "true", "yes")
        self._gen = dex_plan.handover_anything_sharpa_affordance_actions(
            self.env,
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
                "hand_name": self.grasp_info.get("hand_name", dex_plan.SHARPA_GRIPPER_KEY),
                "expert_mode": self.expert_mode,
                "stage_attribution": early_abort.build_episode_stage_attribution(self),
            }
        )
        return out


__all__ = ["ACCEPTANCE", "HOLD", "KIND", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
