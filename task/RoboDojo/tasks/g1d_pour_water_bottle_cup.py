from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager

IN_CUP = 0.35  # share of ~330 ml bottle water that must end inside target_cup (~70% cup fill / 7 分满)
UPRIGHT_DEG = 15.0
REST_M = 0.015
CUP_HOLD_MIN_Z = 0.08  # target_cup must stay lifted & held upright (not placed back on desk)


class G1dPourWaterBottleCupCommon:
    """Bimanual water pouring from clear rigid plastic bottle (Rigid/plastic_bottle/00000) into clear disposable
    plastic cup (Rigid/plastic_cup/00000) using PBD liquid water (Fluid/water/00000).

    Both vessels carry 3D cavity/body profiles (`scripts/objects/cup_profile.py`, `plastic_bottle_shape.py`)
    written by `scripts/dexhands/pour_water_layouts.py`. Success requires >= IN_CUP of the water inside
    `target_cup`, `source_bottle` returned upright onto the desk, and `target_cup` held upright off the desk.
    """

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = (
            2600  # ~87 s at 30 Hz: mobile approach + adapt + grasp + lift + pour + place bottle + stand holding cup
        )

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def soft_reset(self, seed=None, options=None):
        super().soft_reset(seed=seed, options=options)
        self.reward_manager.reset()

    def pour_check(self):
        return self.reward_manager.is_fluid_in_cup_profile("water", "target_cup", share=IN_CUP)

    def run_reward(self):
        rm = self.reward_manager
        rm.check(
            [
                self.pour_check(),
                *(
                    rm.is_axis_up(label=lbl, axis=[0, 0, 1], threshold=UPRIGHT_DEG)
                    for lbl in ("source_bottle", "target_cup")
                ),
                rm.is_not_lift(label="source_bottle", z_threshold=REST_M),
                rm.is_lift(label="target_cup", z_threshold=CUP_HOLD_MIN_Z),
            ]
        )

    def gen_instruction(self, env_idx):
        layout = self.scene_manager.layout_manager.saved_layouts[env_idx] or {}
        if layout.get("Instruction"):
            return [layout["Instruction"]]
        return [
            "Pick up the clear plastic water bottle and the clear disposable plastic cup, pour the water into the cup, set the bottle back on the table, and hold the cup upright in a standing posture.",
            "拿起无盖透明塑料矿泉水瓶和透明一次性塑料杯，将瓶里的水倒入塑料杯中，然后把水瓶放回桌面，拿着水杯恢复标准站姿。",
        ]


class g1d_pour_water_bottle_cup(G1dPourWaterBottleCupCommon, TaskEnv):
    pass
