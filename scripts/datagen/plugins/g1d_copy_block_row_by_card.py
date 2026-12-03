"""scripts/datagen plugin for g1d_copy_block_row_by_card (visual card -> 1D row): see _block_intermediate.py."""

from scripts.datagen.plugins._block_intermediate import ACCEPTANCE, HOLD, TAIL, Episode, audit

TASK = "g1d_copy_block_row_by_card"
STEP_LIM = 2400

__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
