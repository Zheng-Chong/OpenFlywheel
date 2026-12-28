from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager

LIFT_Z = 0.14  # m commanded beverage must rise cleanly clear of table and neighboring drinks
UPRIGHT_DEG = 18.0  # deg max tilt for lifted beverage
OTHER_STAY_XY = 0.008  # m tight XY disturbance tolerance on all non-target beverages
OTHER_UPRIGHT_DEG = 4.0  # deg tilt tolerance on all non-target beverages


class G1dPickBeverageRowCommon:
    """Three beverage types arranged in three parallel columns (4-5 items per column) on the ShenZhen lab tabletop:
    - Full silver-capped clear mineral water bottle (`Rigid/plastic_bottle_silver_cap/00000`, ~550 g)
    - Full 350 ml Pepsi aluminum soda can (`Rigid/soda_can/00017`, ~365 g)
    - Full 350 ml green Chinese-logo Sprite slim tall can
      (`Rigid/geniesim_iros_beverage_bottle_iros_beverage_bottle_001/00000`, ~365 g)

    According to the language instruction, the robot selects and picks up the commanded beverage (`target_drink`)
    cleanly without disturbing any of the remaining drinks in the three columns.
    """

    STEP_LIM = 2400  # ~80 s at 30 Hz (matches plugin STEP_LIM; headroom for C2 S-curve anti-wobble + jitter)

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

    def other_drinks(self, env_idx):
        return sorted(k for k in self.entries(env_idx) if k != "target_drink")

    def run_reward(self):
        rm = self.reward_manager
        for env_idx in range(self.num_envs):
            checks = [
                rm.is_lift(label="target_drink", z_threshold=LIFT_Z),
                rm.is_axis_up(label="target_drink", axis=[0, 0, 1], threshold=UPRIGHT_DEG),
            ]
            for lbl in self.other_drinks(env_idx):
                checks.append(rm.is_block_near(lbl, self.start[env_idx][lbl], tol=OTHER_STAY_XY))
                checks.append(rm.is_axis_up(label=lbl, axis=[0, 0, 1], threshold=OTHER_UPRIGHT_DEG))
            rm.check_single_env(env_idx, checks)

    def gen_instruction(self, env_idx):
        layout = self.scene_manager.layout_manager.saved_layouts[env_idx] or {}
        if layout.get("Instruction"):
            out = [layout["Instruction"]]
            zh = (layout.get("Generalization") or {}).get("instruction_zh")
            if zh:
                out.append(zh)
            return out
        return [
            "Pick up the requested beverage from the three columns of drinks on the table without touching any other bottles or cans.",
            "根据指令从桌面排成三列的饮料中选择并拿起指定的那一瓶，不要碰到其他饮料。",
        ]


class g1d_pick_beverage_row(G1dPickBeverageRowCommon, TaskEnv):
    pass
