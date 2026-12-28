"""scripts/datagen plugin for G1-D Sharpa Wave W01 SE (66D/63D mobile wholebody) `g1d_build_block_pattern`.

Collect with:
    ofw-sim python scripts/datagen/collect.py \\
        --task g1d_build_block_pattern --plugin g1d_build_block_pattern_sharpa_wave \\
        --env-cfg g1d_blocks_studio_sharpa_w01_se_mobile_wb --seed <seed> --layout-ids 0..7 \\
        --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

from scripts.datagen import dexhand_policy
from scripts.datagen.plugins import g1d_build_block_pattern as base
from scripts.datagen.plugins._dexhand_blocks_base import make_block_episode_cls
from scripts.dexhands import blocks_sharpa

TASK = base.TASK
ACCEPTANCE = base.ACCEPTANCE
MOBILE_STEP_SLACK = 400
STEP_LIM = base.STEP_LIM + MOBILE_STEP_SLACK
TAIL = base.TAIL
HOLD = base.HOLD
audit = base.audit
Episode = make_block_episode_cls(
    base.Episode,
    blocks_sharpa,
    "build_block_pattern_actions",
    module_name=__name__,
    track_mobile_info=True,
    step_lim_slack_after_init=MOBILE_STEP_SLACK,
    expert_mode_fn=dexhand_policy.resolve_expert_mode,
)

__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
