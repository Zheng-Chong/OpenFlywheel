"""scripts/datagen plugin for g1d_put_anything_in using AffordancePutRobot (`--plugin g1d_put_anything_in_affordance`).

Consumes object `affordance.json` sidecars with the `put` semantic `part_tag` policy
(preferring `body_top`/`neck`/`handle`/`body`, excluding `base`/`blade`/`spout`) and
combines it with v4.2/v4.4 `ik_within` placing and `PATTERN_SETTLE` stall-break.
Automatically falls back to GraspRobot41's BBox heuristic when no affordance applies.
"""

from scripts.datagen.plugins import g1d_place_anything_affordance as base, g1d_put_anything_in as put
from scripts.datagen.plugins.g1d_put_anything_in import ACCEPTANCE  # noqa: F401 (experts.py follows the import)
from scripts.g1d import affordance_grasp

TASK, KIND = put.TASK, put.KIND
STEP_LIM = base.STEP_LIM
TAIL, HOLD = put.TAIL, put.HOLD
audit = put.audit


class Episode(base.Episode):
    task, kind = TASK, KIND
    expert = staticmethod(affordance_grasp.put_anything_in_affordance_actions)


__all__ = ["ACCEPTANCE", "HOLD", "KIND", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
