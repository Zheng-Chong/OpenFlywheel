"""scripts/datagen plugin for G1-D Wuji Hand 2.1 57D wholebody `g1d_put_anything_in` (把 X 放进 Y 里).

Collect with:
    bzf-sim python scripts/datagen/collect.py \\
        --task g1d_put_anything_in --plugin g1d_put_anything_in_wuji_hand2_1 \\
        --env-cfg g1d_office_wuji_hand2_1_x_anything_wb --seed <seed> --layout-ids 0..19 \\
        --record-depth --record-affordance-2d --record-tactile --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

from scripts.datagen.plugins import g1d_place_anything_wuji_hand2_1 as base

TASK = "g1d_put_anything_in"
KIND = "container"
ACCEPTANCE = base.ACCEPTANCE
STEP_LIM, TAIL, HOLD = base.STEP_LIM, base.TAIL, base.HOLD
audit = base.audit


class Episode(base.Episode):
    task, kind = TASK, KIND


__all__ = ["ACCEPTANCE", "HOLD", "KIND", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
