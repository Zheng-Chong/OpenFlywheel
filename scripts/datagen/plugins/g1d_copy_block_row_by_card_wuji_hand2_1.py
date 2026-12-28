"""scripts/datagen plugin for G1-D Wuji Hand 2.1 (54D fixed-base, glove/bare) `g1d_copy_block_row_by_card`.

Collect with:
    ofw-sim python scripts/datagen/collect.py \\
        --task g1d_copy_block_row_by_card --plugin g1d_copy_block_row_by_card_wuji_hand2_1 \\
        --env-cfg g1d_blocks_studio_wuji_hand2_1_with_glove --seed <seed> --layout-ids 0..7 \\
        --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

from scripts.datagen import dexhand_policy
from scripts.datagen.plugins import g1d_copy_block_row_by_card as base
from scripts.datagen.plugins._dexhand_blocks_base import make_block_episode_cls
from scripts.dexhands import blocks_wuji

TASK = base.TASK
ACCEPTANCE = base.ACCEPTANCE
STEP_LIM = base.STEP_LIM
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit
Episode = make_block_episode_cls(
    base.Episode,
    blocks_wuji,
    "copy_block_row_by_card_actions",
    module_name=__name__,
    expert_mode_fn=dexhand_policy.resolve_expert_mode,
)

__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
