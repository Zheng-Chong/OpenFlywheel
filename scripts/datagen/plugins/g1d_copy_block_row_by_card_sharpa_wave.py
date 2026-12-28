"""scripts/datagen plugin for G1-D Sharpa Wave W01 SE (58D fixed-base / 63D mobile wb) `g1d_copy_block_row_by_card`.

Collect with:
    ofw-sim python scripts/datagen/collect.py \\
        --task g1d_copy_block_row_by_card --plugin g1d_copy_block_row_by_card_sharpa_wave \\
        --env-cfg g1d_blocks_studio_sharpa_wave_w01_se --seed <seed> --layout-ids 0..7 \\
        --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

from scripts.datagen import dexhand_policy
from scripts.datagen.plugins import g1d_copy_block_row_by_card as base
from scripts.datagen.plugins._dexhand_blocks_base import make_block_episode_cls
from scripts.dexhands import blocks_sharpa

TASK = base.TASK
ACCEPTANCE = base.ACCEPTANCE
STEP_LIM = base.STEP_LIM + 400
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit
Episode = make_block_episode_cls(
    base.Episode,
    blocks_sharpa,
    "copy_block_row_by_card_actions",
    module_name=__name__,
    track_mobile_info=True,
    expert_mode_fn=dexhand_policy.resolve_expert_mode,
)

__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
