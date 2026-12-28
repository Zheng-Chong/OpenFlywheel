"""Optimized scripts/datagen plugin for G1-D Sharpa Wave / W01 SE pour-beans (g1d_pour_beans_plus),
supporting both 61D fixed-base wholebody and 66D-state / 63D-action mobile wholebody.

Acceptance `sharpa_plus_v1` (strictly preserved):
- Same bean & cup criteria as plus_v3 (`IN_B = 0.95` of beans in target cup over the last `HOLD` frames,
  both cups upright within 15 deg and within 1 cm of `start_z`, no cup-to-cup contact, distractors <= 2 cm).
- Both Sharpa Wave hands commanded open (`hand_openness > OPEN_SHARE`) over the last `HOLD` frames.
- Records to end of script plus `TAIL` still frames (`RECORD_TO_END = True`).

Adds `expert_mode` (`OFW_EXPERT_MODE`, default `optimized`), `hand_name`, `stage_attribution`,
`mobile_approach`, and `safety_guards` telemetry in `summary()`.

Collect with:
    --task g1d_pour_beans_plus --plugin g1d_pour_beans_plus_sharpa_wave \
    --env-cfg g1d_shenzhen_lab_sharpa_w01_se_beans_mobile_wb
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scripts.datagen import dexhand_policy, early_abort
from scripts.datagen.plugins import g1d_pour_beans_plus as base, g1d_pour_beans_plus_sharpa as legacy
from scripts.dexhands import pour_beans_sharpa as expert

TASK = base.TASK
ACCEPTANCE = legacy.ACCEPTANCE  # "sharpa_plus_v1"
STEP_LIM = 2550  # 85 s at 30 Hz: Phase -1 mobile approach + wholebody adapt + grasp + lift + pour + place + release
RECORD_TO_END = True
TAIL = legacy.TAIL  # 45 frames (1.5 s still frames after script ends)
HOLD = base.HOLD
LABELS = base.LABELS
IN_B = legacy.IN_B  # 0.95
OPEN_SHARE = legacy.OPEN_SHARE  # 0.70

hand_keys = legacy.hand_keys
openness_from_limits = legacy.openness_from_limits
audit = legacy.audit


class Episode(legacy.Episode):
    """Optimized Sharpa Wave / W01 SE pour-beans episode with mobile wholebody & stage attribution telemetry."""

    IN_B = IN_B

    def __init__(self, env: Any) -> None:
        super().__init__(env)
        self.expert_mode = dexhand_policy.resolve_expert_mode()
        self.expert_state: dict[str, Any] = {}
        self.dexhand_stage_outcomes: list[dict[str, Any]] = []
        self._gen = None
        robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
        self.hand_name = "sharpa_wave_w01_se" if expert.is_w01_se_robot(robots) else "sharpa_wave"

    def actions(self):
        self._gen = expert.sharpa_pour_actions(
            self.env,
            state=self.expert_state,
            expert_mode=self.expert_mode,
        )
        for action in self._gen:
            vals = []
            for key in hand_keys(action):
                rb = self.robots_by_key.get(key)
                if rb is not None and hasattr(rb, "hand_openness"):
                    vals.append(rb.hand_openness(action[key]))
                else:
                    vals.append(float(np.asarray(action[key], float).reshape(-1).mean()))
            self.hand_open = np.asarray(vals, dtype=float)
            self.dexhand_stage_outcomes = list(self.expert_state.get("stage_outcomes", ()))
            yield action
        self.dexhand_stage_outcomes = list(self.expert_state.get("stage_outcomes", ()))

    def summary(self):
        if getattr(self, "_gen", None) is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        self.dexhand_stage_outcomes = list(self.expert_state.get("stage_outcomes", ()))
        out = super().summary()
        out.update(
            {
                "expert_mode": self.expert_mode,
                "hand_name": self.expert_state.get("hand_name", self.hand_name),
                "stage_attribution": early_abort.build_episode_stage_attribution(self),
            }
        )
        if "mobile_approach" in self.expert_state:
            out["mobile_approach"] = self.expert_state["mobile_approach"]
        if "safety_guards" in self.expert_state:
            out["safety_guards"] = self.expert_state["safety_guards"]
        return out


__all__ = [
    "ACCEPTANCE",
    "HOLD",
    "IN_B",
    "LABELS",
    "OPEN_SHARE",
    "RECORD_TO_END",
    "STEP_LIM",
    "TAIL",
    "TASK",
    "Episode",
    "audit",
    "hand_keys",
    "openness_from_limits",
]
