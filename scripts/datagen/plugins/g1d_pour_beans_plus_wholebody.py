"""scripts/datagen plugin for Wholebody g1d_pour_beans_plus (19D fixed-base g1d_wb19: waist + lift + dual arms).

Inherits g1d_pour_beans_plus_limited (plus_v3 acceptance, smooth real-speed sync_steps for arms, grippers, waist and
lift, 2x empty-arm approach/retract) with STEP_LIM raised to 2100 (70 s) to accommodate wholebody lift/waist adaptation
before grasping and upright recovery after releasing both cups. Collect with --plugin g1d_pour_beans_plus_wholebody.
"""

from scripts.datagen.plugins import g1d_pour_beans_plus_limited as limited
from scripts.datagen.plugins.g1d_pour_beans_plus_v3 import ACCEPTANCE  # noqa: F401 (experts.py follows the import)

TASK, HOLD, LABELS = limited.TASK, limited.HOLD, limited.LABELS
STEP_LIM = 2100  # 70 s: accommodates wholebody lift/waist adaptation + 90%-filled pour + upright recovery + tail
RECORD_TO_END, TAIL, OPEN, IN_B = limited.RECORD_TO_END, limited.TAIL, limited.OPEN, limited.IN_B
audit = limited.audit


class Episode(limited.Episode):
    pass
