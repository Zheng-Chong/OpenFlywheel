"""scripts/datagen plugin for G1-D Wuji Hand 2.1 (54D fixed-base, glove/bare) `g1d_rotate_block_parallel`.

Collect with:
    OFW_WUJI_KNIT_GLOVE=1 ofw-sim python scripts/datagen/collect.py \\
        --task g1d_rotate_block_parallel --plugin g1d_rotate_block_parallel_wuji_hand2_1 \\
        --env-cfg g1d_blocks_studio_wuji_hand2_1_with_glove --seed <seed> --layout-ids 0..7 \\
        --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

from typing import Any

from scripts.datagen import dexhand_policy, early_abort
from scripts.datagen.plugins import g1d_rotate_block_parallel as base
from scripts.dexhands import blocks_wuji

TASK = base.TASK
ACCEPTANCE = base.ACCEPTANCE
STEP_LIM = base.STEP_LIM
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit


class Episode(base.Episode):
    def __init__(self, env: Any) -> None:
        super().__init__(env)
        self.expert_mode = dexhand_policy.resolve_expert_mode()
        self.dexhand_stage_outcomes: list[Any] = []
        self.stage_runner: Any = None
        self._gen: Any = None

    def _on_stage_summary(self, summary: Any, outcomes: Any) -> None:
        self.stage_runner = summary
        self.dexhand_stage_outcomes = list(outcomes)

    def actions(self):
        self.env._dexhand_stage_callback = self._on_stage_summary
        self._gen = blocks_wuji.rotate_block_parallel_actions(self.env, expert_mode=self.expert_mode)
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
                "hand_name": blocks_wuji.detect_env_hand_name(self.env),
                "expert_mode": self.expert_mode,
                "stage_attribution": early_abort.build_episode_stage_attribution(self),
            }
        )
        return out


__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
