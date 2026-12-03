"""scripts/datagen plugin for G1-D Sharpa Wave `g1d_handover_anything` using Route A giver affordance grasp.

Uses `scripts.g1d.affordance_dexhand.handover_anything_sharpa_affordance_actions` for giver grasp/lift +
collision-free bimanual mid-air handover + taker placement, paired with native Sharpa fingertip elastomer
contact sensors (`sharpa_pad_forces`) and `selected_grasp_world` 2D affordance tracking.

Collect with:
    BZF_AFFORDANCE_DIR=/path/to/affordances \\
    bzf-sim python scripts/datagen/collect.py \\
        --task g1d_handover_anything --plugin g1d_handover_anything_sharpa_wave \\
        --env-cfg g1d_office_sharpa_x_anything_wb --seed <seed> --layout-ids 0..19 \\
        --record-depth --record-affordance-2d --record-tactile --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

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

    @property
    def selected_grasp_world(self) -> np.ndarray | None:
        return dex_plan.resolve_live_selected_grasp_world(self.env, self.grasp_info, label="target")

    def actions(self):
        verified_only = os.environ.get("BZF_SHARPA_VERIFIED_ONLY", "").strip().lower() in ("1", "true", "yes")
        return dex_plan.handover_anything_sharpa_affordance_actions(
            self.env,
            verified_only=verified_only,
            info_out=self.grasp_info,
        )

    def summary(self):
        out = super().summary()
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
            }
        )
        return out


__all__ = ["ACCEPTANCE", "HOLD", "KIND", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
