"""scripts/datagen plugin for G1-D Sharpa Wave `g1d_pick_anything` using `affordance.json`.

Consumes Stage 1+2 verified Sharpa Wave `affordance.json["grasps"]["sharpa_wave"]` sidecars
(from the asset directory or `OFW_AFFORDANCE_DIR`) via `scripts.g1d.affordance_dexhand` and
automatically falls back to the geometric `x_anything_sharpa` heuristic when no affordance applies.

Records per-episode `grasp_type`, `grasp_source`, `grasp_id`, `execution_mode`, `hand_side`,
`part_tag`, `verified`, and `failure_attribution` in `summary()` / `quality.json`.

Collect / smoke-test with:
    OFW_AFFORDANCE_DIR=/path/to/affordances \\
    ofw-sim python scripts/datagen/collect.py \\
        --task g1d_pick_anything --plugin g1d_pick_anything_sharpa_wave \\
        --env-cfg g1d_office_sharpa_wave --seed <seed> --layout-ids 0..19 \\
        --output /shared/tmp/$USER/sharpa-s3-smoke --device cuda:0 --device_id 0
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from scripts.datagen import early_abort
from scripts.datagen.plugins import g1d_pick_anything as base
from scripts.g1d import affordance_dexhand as dex_plan

TASK = base.TASK
ACCEPTANCE = "pick_anything_sharpa_wave_v1"
STEP_LIM = 900  # 30 s at 30 Hz: wholebody adapt + approach + staged/pinch closure + lift (+360 on mobile base)
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit


class Episode(base.Episode):
    """Pick-anything episode driven by Sharpa Wave affordance planner with per-episode diagnostics."""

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
        self._gen = dex_plan.pick_anything_sharpa_affordance_actions(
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
                "failure_attribution": attribution,
                "hand_name": self.grasp_info.get("hand_name", dex_plan.SHARPA_GRIPPER_KEY),
                "expert_mode": self.expert_mode,
                "stage_attribution": early_abort.build_episode_stage_attribution(self),
                **(
                    {"mobile_approach": self.grasp_info["mobile_approach"]}
                    if "mobile_approach" in self.grasp_info
                    else {}
                ),
            }
        )
        return out


__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
