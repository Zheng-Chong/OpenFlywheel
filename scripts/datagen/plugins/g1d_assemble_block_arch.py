"""scripts/datagen plugin for g1d_assemble_block_arch (two pillars + spanning lintel): see _block_intermediate.py."""

from scripts.datagen.plugins._block_intermediate import ACCEPTANCE, HOLD, TAIL, Episode, audit

TASK = "g1d_assemble_block_arch"
STEP_LIM = 2200

__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
