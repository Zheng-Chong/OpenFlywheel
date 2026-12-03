"""scripts/datagen plugin for G1-D Sharpa Wave `g1d_put_anything_in` (把 X 放进 Y 里) using Route A affordance grasp.

Collect with:
    BZF_AFFORDANCE_DIR=/path/to/affordances \\
    bzf-sim python scripts/datagen/collect.py \\
        --task g1d_put_anything_in --plugin g1d_put_anything_in_sharpa_wave \\
        --env-cfg g1d_office_sharpa_x_anything_wb --seed <seed> --layout-ids 0..19 \\
        --record-depth --record-affordance-2d --record-tactile --output <out> --device cuda:0 --device_id 0
"""

from __future__ import annotations

from scripts.datagen.plugins import g1d_place_anything_sharpa_wave as base

TASK = "g1d_put_anything_in"
KIND = "container"
ACCEPTANCE = base.ACCEPTANCE
STEP_LIM, TAIL, HOLD = base.STEP_LIM, base.TAIL, base.HOLD
audit = base.audit


class Episode(base.Episode):
    task, kind = TASK, KIND


__all__ = ["ACCEPTANCE", "HOLD", "KIND", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
