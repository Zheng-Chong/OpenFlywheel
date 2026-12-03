from env.environment.task_env import TaskEnv
from scripts.objects import block_intermediate as bi
from task.RoboDojo.tasks.g1d_place_block_on_mark import BlockAtomicG1dCommon


class g1d_assemble_block_arch(BlockAtomicG1dCommon, TaskEnv):
    """G1-D: place two upright pillars (`pillar_left`, `pillar_right`) spaced apart and bridge them with the horizontal
    `lintel` plank resting across both tops, leaving distractors undisturbed and both hands open."""

    STEP_LIM = 2200

    def checks(self, env_idx):
        rm = self.reward_manager
        entries = self.entries(env_idx)
        table = self.table_z(env_idx)
        l_cat = entries["lintel"]["category"]
        l_scale = entries["lintel"].get("scale")
        l_scale_x = float(l_scale[0]) if l_scale is not None else 1.0
        span_range = bi.arch_span_range(l_cat, scale=l_scale_x)
        required = {"pillar_left", "pillar_right", "lintel"}
        others = [b for b in self.blocks(env_idx) if b not in required]
        return [
            rm.is_block_arch_assembled(
                "pillar_left",
                "pillar_right",
                "lintel",
                self.size(env_idx, "pillar_left"),
                self.size(env_idx, "pillar_right"),
                self.size(env_idx, "lintel"),
                table,
                span_range=span_range,
            ),
            *[rm.is_block_near(b, self.start[env_idx][b], tol=0.03) for b in others],
        ]

    def instructions(self, env_idx):
        entries = self.entries(env_idx)
        p_zh = bi.block_phrase(entries["pillar_left"]["category"], entries["pillar_left"]["category_idx"], "zh")
        l_zh = bi.block_phrase(entries["lintel"]["category"], entries["lintel"]["category_idx"], "zh")
        p_en = bi.block_phrase(entries["pillar_left"]["category"], entries["pillar_left"]["category_idx"], "en")
        l_en = bi.block_phrase(entries["lintel"]["category"], entries["lintel"]["category_idx"], "en")
        return [
            f"把两块{p_zh}立在桌上作为桥墩，再把{l_zh}横架在它们上面搭成拱门",
            f"用两块{p_zh}做柱子，上面放上{l_zh}组成拱桥结构",
            f"先放好两块{p_zh}，再把{l_zh}搭在两块柱子顶端",
            f"Stand the two {p_en}s apart as pillars and place the {l_en} across both tops to form an arch.",
            f"Build an arch using the two {p_en}s as pillars with the {l_en} spanning across them.",
            f"Place the two {p_en}s upright side by side and bridge them with the {l_en}.",
        ]
