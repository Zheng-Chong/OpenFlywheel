import json
from pathlib import Path

from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager
from env.scene_manager.objects.garment_grasp import GarmentGrasp


class TowelG1dCommon:
    """The G1-D towel tasks (env config g1d_shenzhen_lab_cloth, GPU pipeline): one microfiber towel, label "towel",
    held by a closing gripper through an idealized attachment (env/scene_manager/objects/garment_grasp.py) updated
    before every physics step."""

    TASK = None  # the task name: its platform files are under real2sim/tasks/<TASK>/
    STEP_LIM = 900  # actions: 30 s
    OPEN = 0.8  # both grippers at least this open at the end

    def __init__(self, config, app, **kwargs):
        self.grasp = None
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = self.STEP_LIM

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def sim_step(self, render: bool = True):
        if self.grasp is not None:
            self.grasp.update()
        super().sim_step(render=render)

    def reset(self, seed=None, options=None):
        if self.grasp is not None:
            self.grasp.reset()
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
        if self.grasp is None:  # the robots' articulations exist from the first reset on
            self.grasp = GarmentGrasp(self, "towel")
        self.grasp.reset()

    def gen_instruction(self, env_idx):
        """The task's platform instruction set (real2sim/tasks/<task>/instructions.json), sentence i naming the towel
        by its i-th instruction name in that language (its category name first, then simple to detailed)."""
        path = Path(__file__).resolve().parents[3] / "real2sim/tasks" / self.TASK / "instructions.json"
        sets = json.loads(path.read_text(encoding="utf-8"))
        lm = self.scene_manager.layout_manager
        out = []
        for lang in ("zh", "en"):
            names = lm.get_label_descriptions(env_idx, "towel", lang=lang) or ["毛巾" if lang == "zh" else "towel"]
            out += [s.replace("<towel>", names[i % len(names)]) for i, s in enumerate(sets.get(lang, []))]
        return out


class FoldTowelG1dCommon(TowelG1dCommon):
    """G1-D: fold the towel lying flat on the table in half, its near edge onto its far edge, and let go.
    Geometry and tolerances: scripts/objects/towel_fold.py; layouts: scripts/g1d/build_asset.py (PATTERN_TASKS)."""

    TASK = "g1d_fold_towel"

    def run_reward(self):
        rm = self.reward_manager
        for env_idx in range(self.num_envs):
            rm.check_single_env(
                env_idx, [rm.is_towel_folded("towel"), rm.is_all_gripper_open(open_threshold=self.OPEN)]
            )


class g1d_fold_towel(FoldTowelG1dCommon, TaskEnv):
    pass
