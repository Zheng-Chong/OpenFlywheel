from env.environment.task_env import TaskEnv
from scripts.objects import block_intermediate as bi
from task.RoboDojo.tasks.g1d_place_block_on_mark import BlockAtomicG1dCommon


class g1d_push_block_to_zone(BlockAtomicG1dCommon, TaskEnv):
    """G1-D: non-prehensile planar push of `target_block` into the visual-only target `zone` (Geometry,
    physics.collision=False) with strict zero-lift anti-cheating (max_lift < 15 mm)."""

    STEP_LIM = 1000
    HANDS_OPEN = False  # closed-finger pusher blade; zero-lift check prevents pick-and-place cheating

    def entries(self, env_idx):
        """Read both Rigid blocks and visual-only Geometry target zone."""
        env_cfg = self.scene_manager.config[f"env{env_idx}"]
        out = {}
        for section in ("Rigid", "Geometry"):
            for es in (env_cfg.get(section) or {}).values():
                for e in es:
                    if "label" in e:
                        out[e["label"]] = e
        return out

    def checks(self, env_idx):
        rm = self.reward_manager
        size, table = self.size(env_idx, "target_block"), self.table_z(env_idx)
        others = [b for b in self.blocks(env_idx) if b != "target_block"]
        # Place sticky zero-lift check FIRST so RewardManager.step() short-circuiting never skips lift tracking
        # while target_block is outside the zone.
        return [
            rm.is_block_never_lifted("target_block", size, table, max_lift=bi.PUSH_MAX_LIFT),
            rm.is_block_placed_on("target_block", "zone", size, table, radius=bi.PUSH_ZONE_RADIUS),
            *[rm.is_block_near(b, self.start[env_idx][b], tol=0.03) for b in others],
        ]

    def instructions(self, env_idx):
        zh, en = self.names(env_idx, "target_block", "zh"), self.names(env_idx, "target_block", "en")
        return [
            f"把{zh[0]}推到绿色目标区域里，不要拿起来",
            f"沿桌面将{zh[-1]}推入方框目标区",
            f"轻轻把{zh[0]}滑推到目标框内",
            f"Push the {en[0]} into the target zone without lifting it.",
            f"Slide the {en[-1]} across the table into the teal zone.",
            f"Push the {en[0]} smoothly into the marked square zone.",
        ]
