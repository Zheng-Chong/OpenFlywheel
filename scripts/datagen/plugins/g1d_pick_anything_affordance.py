"""scripts/datagen plugin for g1d_pick_anything using AffordanceGraspRobot (`--plugin g1d_pick_anything_affordance`).

Consumes object `affordance.json` sidecars (from the asset directory or `OFW_AFFORDANCE_DIR`) and
falls back automatically to GraspRobot41's bounding-box heuristic when no affordance applies.
"""

from scripts.datagen import collect, early_abort
from scripts.datagen.plugins import g1d_pick_anything_v4 as base
from scripts.datagen.plugins.g1d_pick_anything import ACCEPTANCE  # noqa: F401
from scripts.dexhands.hand_registry import get_dexhand_spec, is_dexhand_gripper
from scripts.g1d import affordance_dexhand, affordance_grasp, scripted_demo as demo

TASK = base.TASK
STEP_LIM, TAIL, HOLD = base.STEP_LIM, base.TAIL, base.HOLD
audit = base.audit


class Episode(base.Episode):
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
            self._gen = affordance_grasp.pick_anything_affordance_actions(
                self.env, expert_mode=self.expert_mode, info_out=self.grasp_info
            )
            return self._gen
        limiter = demo.Limiter(self.env)
        return (limiter(action) for action in affordance_grasp.pick_anything_affordance_actions(self.env))

    def summary(self):
        if getattr(self, "_gen", None) is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        out = super().summary()
        if self._is_dexhand:
            if self.stage_runner is None and hasattr(self.env, "_dexhand_stage_summary"):
                self.stage_runner = self.env._dexhand_stage_summary
            if not self.dexhand_stage_outcomes and hasattr(self.env, "_dexhand_stage_outcomes"):
                self.dexhand_stage_outcomes = list(self.env._dexhand_stage_outcomes)
            out.update(
                hand_name=self._hand_spec.name,
                expert_mode=self.expert_mode,
                grasp_info=dict(self.grasp_info),
                stage_attribution=early_abort.build_episode_stage_attribution(self),
            )
        return out


__all__ = ["ACCEPTANCE", "HOLD", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
