"""scripts/datagen plugin for g1d_place_anything using AffordancePlaceRobot (`--plugin g1d_place_anything_affordance`).

Consumes object `affordance.json` sidecars with the `place` semantic `part_tag` policy
(preferring `body_top`/`body`/`handle`/`neck`, excluding `base`/`blade`/`spout`) and
combines it with v4.2/v4.4 `ik_within` placing and `PATTERN_SETTLE` stall-break.
Automatically falls back to GraspRobot41's BBox heuristic when no affordance applies.
"""

from scripts.datagen import collect, early_abort
from scripts.datagen.plugins import g1d_place_anything_v41 as base
from scripts.datagen.plugins.g1d_place_anything import ACCEPTANCE  # noqa: F401
from scripts.dexhands.hand_registry import get_dexhand_spec, is_dexhand_gripper
from scripts.g1d import affordance_dexhand, affordance_grasp, scripted_demo as demo

TASK, KIND = base.TASK, base.KIND
STEP_LIM, TAIL, HOLD = base.STEP_LIM, base.TAIL, base.HOLD
audit = base.audit


class Episode(base.Episode):
    expert = staticmethod(affordance_grasp.place_anything_affordance_actions)

    def __init__(self, env):
        super().__init__(env)
        model = collect.robot_model(env)
        self._is_dexhand = bool(model and is_dexhand_gripper(model))
        if self._is_dexhand:
            self._hand_spec = get_dexhand_spec(model)
            self.expert_mode = affordance_dexhand.resolve_expert_mode()
            self.dexhand_stage_outcomes = []
            self.stage_runner = None
            self.grasp_info = {}

    def _on_stage_summary(self, summary, outcomes) -> None:
        self.stage_runner = summary
        self.dexhand_stage_outcomes = list(outcomes)

    def actions(self):
        if self._is_dexhand:
            self.env._dexhand_stage_callback = self._on_stage_summary
            self._gen = self.expert(self.env, expert_mode=self.expert_mode, info_out=self.grasp_info)
            return self._gen
        limiter = demo.Limiter(self.env)
        return (limiter(action) for action in self.expert(self.env))

    def summary(self):
        if getattr(self, "_gen", None) is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        env = self.env
        out = dict(super().summary(), place_log=getattr(env, "place_log", None))
        if self._is_dexhand:
            if self.stage_runner is None and hasattr(env, "_dexhand_stage_summary"):
                self.stage_runner = env._dexhand_stage_summary
            if not self.dexhand_stage_outcomes and hasattr(env, "_dexhand_stage_outcomes"):
                self.dexhand_stage_outcomes = list(env._dexhand_stage_outcomes)
            out.update(
                hand_name=self._hand_spec.name,
                expert_mode=self.expert_mode,
                grasp_info=dict(self.grasp_info),
                stage_attribution=early_abort.build_episode_stage_attribution(self),
            )
        return out


__all__ = ["ACCEPTANCE", "HOLD", "KIND", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
