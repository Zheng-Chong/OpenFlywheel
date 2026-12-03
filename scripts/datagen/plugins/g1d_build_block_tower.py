"""scripts/datagen plugin for g1d_build_block_tower (3-4 layer ordered vertical tower): see _block_intermediate.py."""

from scripts.datagen.plugins._block_intermediate import ACCEPTANCE, HOLD, TAIL, Episode, audit

TASK = "g1d_build_block_tower"
STEP_LIM = 2200

__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
