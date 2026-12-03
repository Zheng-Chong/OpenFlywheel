"""scripts/datagen plugin for g1d_push_block_to_zone (planar non-prehensile push): see _block_intermediate.py."""

from scripts.datagen.plugins._block_intermediate import ACCEPTANCE, HOLD, TAIL, Episode, audit

TASK = "g1d_push_block_to_zone"
STEP_LIM = 1000

__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
