from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager

UPRIGHT_DEG = 8.0
REST_M = 0.010


class G1dPlaceBeverageCommon:
    """Clean-tabletop beverage placement for G1-D Sharpa Wave W01 SE (`sprite` 365 g, `pepsi` 365 g, or
    `water_bottle` 550 g), paired 1:1 with Task 4 (`g1d_pick_beverage_row`).

    Starts from the exact final standard standing posture of Task 4 holding the commanded beverage upright aloft
    in the body-grasping hand over a clean ShenZhen lab tabletop (no other drinks present). Success requires
    setting the beverage gently upright onto the clean tabletop (`is_not_lift`, `is_axis_up`) with zero arm/hand
    table contact and recovering the natural standing posture.
    """

    STEP_LIM = 1600  # ~53 s at 30 Hz (headroom for far-start mobile approach + clean placement)

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = self.STEP_LIM

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def soft_reset(self, seed=None, options=None):
        super().soft_reset(seed=seed, options=options)
        self.reward_manager.reset()

    def run_reward(self):
        rm = self.reward_manager
        rm.check(
            [
                rm.is_axis_up(label="target_drink", axis=[0, 0, 1], threshold=UPRIGHT_DEG),
                rm.is_not_lift(label="target_drink", z_threshold=REST_M),
            ]
        )

    def gen_instruction(self, env_idx):
        layout = self.scene_manager.layout_manager.saved_layouts[env_idx] or {}
        if layout.get("Instruction"):
            out = [layout["Instruction"]]
            zh = (layout.get("Generalization") or {}).get("instruction_zh")
            if zh:
                out.append(zh)
            return out
        return [
            "From the standard standing posture holding the beverage upright, smoothly place it onto the clean tabletop without arm or hand table contact and return to the standard standing posture.",
            "保持稳握饮料的标准站姿，将饮料平稳直立地平放到干净的桌面上，手和手臂不碰桌面，然后收手恢复标准站姿。",
        ]


class g1d_place_beverage(G1dPlaceBeverageCommon, TaskEnv):
    pass
