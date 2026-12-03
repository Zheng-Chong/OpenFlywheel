from env.environment.task_env import TaskEnv
from scripts.objects import block_intermediate as bi
from task.RoboDojo.tasks.g1d_place_block_on_mark import BlockAtomicG1dCommon


class g1d_build_block_tower(BlockAtomicG1dCommon, TaskEnv):
    """G1-D: stack 3-4 named blocks vertically in bottom-to-top order (`block_0` at bottom -> `block_{n-1}` at top),
    leaving distractors undisturbed and both hands open."""

    STEP_LIM = 2200

    def tower_labels(self, env_idx):
        labels = [k for k in self.blocks(env_idx) if k.startswith("block_")]
        return sorted(labels, key=lambda s: int(s.split("_")[1]))

    def checks(self, env_idx):
        rm = self.reward_manager
        tower = self.tower_labels(env_idx)
        table = self.table_z(env_idx)
        checks = []
        # Bottom block resting upright on tabletop; each subsequent block stacked on the one below
        base_size = self.size(env_idx, tower[0])
        checks.append(rm.is_block_placed_on(tower[0], tower[0], base_size, table, radius=0.01))
        for bot, top in zip(tower[:-1], tower[1:]):
            checks.append(rm.is_block_stacked_on(top, bot, self.size(env_idx, top), self.size(env_idx, bot)))
        others = [b for b in self.blocks(env_idx) if b not in tower]
        checks.extend(rm.is_block_near(b, self.start[env_idx][b], tol=0.03) for b in others)
        return checks

    def instructions(self, env_idx):
        tower = self.tower_labels(env_idx)
        entries = self.entries(env_idx)
        zh_seq = "、".join(bi.block_phrase(entries[b]["category"], entries[b]["category_idx"], "zh") for b in tower)
        en_seq = ", ".join(bi.block_phrase(entries[b]["category"], entries[b]["category_idx"], "en") for b in tower)
        return [
            f"从下到上依次把{zh_seq}叠成一座塔",
            f"按照从底到顶的顺序堆叠积木：{zh_seq}",
            f"把积木从下往上叠起来，顺序是{zh_seq}",
            f"Stack the blocks into a tower from bottom to top: {en_seq}.",
            f"Build a vertical tower in bottom-to-top order: {en_seq}.",
            f"Place {en_seq} stacked one on top of another from bottom to top.",
        ]
