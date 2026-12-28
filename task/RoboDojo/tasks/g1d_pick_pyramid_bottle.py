from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager

LIFT_Z = 0.14  # m target bottle must rise cleanly clear of neighboring bottles
UPRIGHT_DEG = 20.0  # max tilt for target bottle held upright
OTHER_STAY_XY = 0.008  # m tight XY disturbance tolerance on the 5 non-target bottles
OTHER_UPRIGHT_DEG = 4.0  # deg tilt tolerance on the 5 non-target bottles


class G1dPickPyramidBottleCommon:
    """Six full clear PET water bottles with silver metallic caps (`Rigid/plastic_bottle_silver_cap/00000`)
    arranged on the ShenZhen lab tabletop in a 1+2+3 pyramid formation.

    The robot picks one designated bottle (`target_bottle`) from above by its silver metallic cap without touching
    or disturbing any of the other 5 bottles (`bottle_1`..`bottle_5`), lifts it cleanly out of the pyramid, and
    then grasps the bottle body firmly with the other hand.
    """

    STEP_LIM = 1200  # ~40 s at 30 Hz

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = self.STEP_LIM
        self.start = [{} for _ in range(self.num_envs)]

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
        self.start = [
            {label: e["default_pos"][:2] for label, e in self.entries(env_idx).items()}
            for env_idx in range(self.num_envs)
        ]

    def soft_reset(self, seed=None, options=None):
        super().soft_reset(seed=seed, options=options)
        self.reward_manager.reset()
        self.start = [
            {label: e["default_pos"][:2] for label, e in self.entries(env_idx).items()}
            for env_idx in range(self.num_envs)
        ]

    def entries(self, env_idx):
        rigid = self.scene_manager.config[f"env{env_idx}"]["Rigid"]
        return {e["label"]: e for es in rigid.values() for e in es}

    def other_bottles(self, env_idx):
        return sorted(k for k in self.entries(env_idx) if k != "target_bottle")

    def run_reward(self):
        rm = self.reward_manager
        for env_idx in range(self.num_envs):
            checks = [
                rm.is_lift(label="target_bottle", z_threshold=LIFT_Z),
                rm.is_axis_up(label="target_bottle", axis=[0, 0, 1], threshold=UPRIGHT_DEG),
            ]
            for lbl in self.other_bottles(env_idx):
                checks.append(rm.is_block_near(lbl, self.start[env_idx][lbl], tol=OTHER_STAY_XY))
                checks.append(rm.is_axis_up(label=lbl, axis=[0, 0, 1], threshold=OTHER_UPRIGHT_DEG))
            rm.check_single_env(env_idx, checks)

    def gen_instruction(self, env_idx):
        layout = self.scene_manager.layout_manager.saved_layouts[env_idx] or {}
        if layout.get("Instruction"):
            return [layout["Instruction"]]
        return [
            "Pick up one full water bottle from the 1+2+3 pyramid on the table by grasping its silver metallic cap from above without touching any of the other five bottles, then hold its body firmly with the other hand.",
            "从桌面 1+2+3 金字塔型摆放的 6 瓶满水矿泉水中，单手从顶部抓起其中一瓶的银色金属瓶盖并垂直提起，不要碰到其他水瓶，然后用另一只手稳稳握住瓶身。",
        ]


class g1d_pick_pyramid_bottle(G1dPickPyramidBottleCommon, TaskEnv):
    pass
