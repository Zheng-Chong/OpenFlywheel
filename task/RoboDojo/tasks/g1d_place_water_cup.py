from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager

IN_CUP = 0.88  # share of water particles that must remain inside target_cup (no spilling!)
UPRIGHT_DEG = 15.0
REST_M = 0.015


class G1dPlaceWaterCupCommon:
    """Clean-tabletop water-cup placement for G1-D Sharpa Wave W01 SE (`Rigid/plastic_cup/00000` + `Fluid/water/00000`).

    Starts from the exact final standard standing posture of `g1d_pour_water_bottle_cup` holding the ~70%-filled
    water cup aloft over a clean ShenZhen lab tabletop (no water bottle present). Success requires placing the cup
    upright onto the clean tabletop (`is_not_lift`, `is_axis_up`) while keeping >= IN_CUP of the water inside.
    """

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = (
            1800  # ~60 s at 30 Hz: liquid-safe mobile approach + align over desk + lower + release + stand pose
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

    def water_kept_check(self):
        return self.reward_manager.is_fluid_in_cup_profile("water", "target_cup", share=IN_CUP)

    def run_reward(self):
        rm = self.reward_manager
        rm.check(
            [
                self.water_kept_check(),
                rm.is_axis_up(label="target_cup", axis=[0, 0, 1], threshold=UPRIGHT_DEG),
                rm.is_not_lift(label="target_cup", z_threshold=REST_M),
            ]
        )

    def gen_instruction(self, env_idx):
        layout = self.scene_manager.layout_manager.saved_layouts[env_idx] or {}
        if layout.get("Instruction"):
            return [layout["Instruction"]]
        return [
            "From the standing posture holding the 70%-filled water cup, smoothly place the cup upright onto the clean tabletop without spilling and return to the standard standing posture.",
            "保持拿着七分满水杯的标准站姿，将水杯平稳直立地放到干净的桌面上不洒水，然后收手恢复标准站姿。",
        ]


class g1d_place_water_cup(G1dPlaceWaterCupCommon, TaskEnv):
    pass
