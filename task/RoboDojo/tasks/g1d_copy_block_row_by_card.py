from env.environment.task_env import TaskEnv
from scripts.objects import block_intermediate as bi
from task.RoboDojo.tasks.g1d_place_block_on_mark import BlockAtomicG1dCommon


class g1d_copy_block_row_by_card(BlockAtomicG1dCommon, TaskEnv):
    """G1-D: inspect the printed 1D row card on the table (`card`) and line up the matching blocks left-to-right
    (`block_0..block_{n-1}`), leaving distractors undisturbed and both hands open."""

    STEP_LIM = 2400

    def pattern_of(self, env_idx):
        card = self.entries(env_idx)["card"]
        return bi.ROW_PATTERNS[card["category_idx"]]

    def checks(self, env_idx):
        rm = self.reward_manager
        pat = self.pattern_of(env_idx)
        labels = bi.row_labels(pat)
        groups = bi.row_groups(pat)
        others = [b for b in self.blocks(env_idx) if b not in labels]
        return [
            rm.is_blocks_in_row_grouped(labels, groups=groups, gap_range=bi.ROW_GAP, y_tol=bi.ROW_Y_TOL),
            *[rm.is_block_near(b, self.start[env_idx][b], tol=0.03) for b in others],
        ]

    def instructions(self, env_idx):
        return [
            "照着卡片上的顺序，从左到右把对应积木排成一排",
            "按桌上卡片显示的排列，从左往右摆出一排积木",
            "看卡片上的图案，把对应的积木从左到右排好",
            "Line up the matching blocks from left to right according to the card.",
            "Copy the row sequence shown on the card from left to right.",
            "Arrange the blocks in a left-to-right row matching the printed card.",
        ]
