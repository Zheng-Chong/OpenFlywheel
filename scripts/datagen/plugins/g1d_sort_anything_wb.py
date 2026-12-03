"""scripts/datagen plugin for 19D fixed-base wholebody g1d_sort_anything (`--plugin g1d_sort_anything_wb`):
scripts.g1d.x_anything_wb.sort_anything_wb_actions (pre-grasp lift/waist adaptation + affordance grasp + sort v4.4),
through WholebodyLimiter. Acceptance, privileged data and audit are g1d_sort_anything's."""

from scripts.datagen.plugins import g1d_sort_anything as base
from scripts.datagen.plugins.g1d_sort_anything import ACCEPTANCE  # noqa: F401 (experts.py follows the import)
from scripts.g1d import wholebody_demo as wb, x_anything_wb

TASK = base.TASK
STEP_LIM = 4200  # 140 s: accommodates pre-grasp lift/waist adaptation + multi-item sort v4.4 + hold
TAIL, HOLD = base.TAIL, base.HOLD
audit = base.audit


class Episode(base.Episode):
    def actions(self):
        limiter = wb.WholebodyLimiter(self.env)
        return (limiter(action) for action in x_anything_wb.sort_anything_wb_actions(self.env))


__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
