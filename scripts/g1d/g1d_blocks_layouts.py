#!/usr/bin/env python3
"""Formalized 5D x 4L unified layout generator for the G1-D Blocks Benchmark & Dual-Loop RSI.

Supports all 13 G1-D block tasks across 4 tiers:
    Tier 1 (Atomic + Non-Prehensile):
        g1d_place_block_on_mark, g1d_stack_block_on_block, g1d_pick_named_block,
        g1d_put_block_in_tray, g1d_rotate_block_parallel, g1d_line_up_blocks,
        g1d_push_block_to_zone
    Tier 2 (Sorting):
        g1d_sort_blocks_by_color, g1d_sort_blocks_by_shape
    Tier 3 (Transitional Intermediate):
        g1d_build_block_tower, g1d_copy_block_row_by_card, g1d_assemble_block_arch
    Tier 4 (Long-Horizon Pattern):
        g1d_build_block_pattern

Desensitized procedural scenes only (zero company Real2Sim assets or textures):
    - Train / L0-L2:  g1d_blocks_studio     (real2sim/scenes/blocks_studio,     profile studio_train)
    - Held-out L3:    g1d_blocks_studio_alt (real2sim/scenes/blocks_studio_alt, profile studio_ood)

5D x 4L Taxonomy (L0 canonical -> L1 mild ID -> L2 full ID training boundary -> L3 strictly disjoint OOD):
    spatial   workspace scatter, yaw jitter, robot base shift, desk lift (L3 outside L2 bounds)
    visual    scene, studio lighting, surface material pools (studio_train vs studio_ood), distractors
    object    paint split (TRAIN_PAINTS vs EVAL_OOD_PAINTS), scale band, friction, row/pattern split
    camera    photometric jitter (L1), head/wrist extrinsics + noise (L2), OOD extrinsics + exposure/blur (L3)
    language  typed split: `language_lex` (TRAIN vs EVAL templates) & `language_ref` (minimal-pair distractors)

Modes:
    train     L0-L2 training set with TRAIN_MIX = (0.10, 0.30, 0.60), marks split.json=train
    bench     Matched-counterfactual benchmark: G0-G3 + single-axis diagnostics sharing exact G0 anchors
              (separating diag_language_lex vs diag_language_ref)
    shadow    Frozen rotating shadow validation set (independent RNG namespace, never seen by RSI)
    recipe    Targeted RSI strata from a JSON recipe (strictly enforces L0-L2, rejects any L3 leakage)
    frontier  L3->L2 boundary proxy: outer 25% of L2 training envelope with ZERO L3 leakage

Usage:
    python scripts/g1d/g1d_blocks_layouts.py bench --tasks g1d_push_block_to_zone --out /tmp/b --seed 2000
    python scripts/g1d/g1d_blocks_layouts.py train --tasks g1d_push_block_to_zone --out /tmp/t --seed 2100 --count 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.objects import block_atomic as ba, block_intermediate as bi, block_patterns as bp, block_sorting as bs  # noqa: E402
from scripts.scenes import appearance  # noqa: E402

DIMS = ("spatial", "visual", "object", "camera", "language")
DIAG_AXES = ("spatial", "visual", "object", "camera", "language_lex", "language_ref")

TASK_TIERS = {
    "tier1_atomic": (
        "g1d_place_block_on_mark",
        "g1d_stack_block_on_block",
        "g1d_pick_named_block",
        "g1d_put_block_in_tray",
        "g1d_rotate_block_parallel",
        "g1d_line_up_blocks",
        "g1d_push_block_to_zone",
    ),
    "tier2_sorting": (
        "g1d_sort_blocks_by_color",
        "g1d_sort_blocks_by_shape",
    ),
    "tier3_intermediate": (
        "g1d_build_block_tower",
        "g1d_copy_block_row_by_card",
        "g1d_assemble_block_arch",
    ),
    "tier4_pattern": ("g1d_build_block_pattern",),
}
ALL_TASKS = tuple(t for ts in TASK_TIERS.values() for t in ts)

TRAIN_SCENE = "g1d_blocks_studio"
HELD_SCENE = "g1d_blocks_studio_alt"
SCENE_DIRS = {
    TRAIN_SCENE: ("blocks_studio", "blocks_studio", [0.0, -0.30, 0.0]),
    HELD_SCENE: ("blocks_studio_alt", "blocks_studio_alt", [0.0, -0.30, 0.0]),
}
ROBOT_ROOT = np.array([0.0, -0.73], dtype=float)
BASE_TABLE_Z = 0.75

TRAIN_MIX = (0.10, 0.30, 0.60)  # L0 / L1 / L2 default probabilities
BENCH_COUNTS = {"G0": 10, "G1": 15, "G2": 15, "G3": 15}
DIAG_COUNT = 8  # per (diag_axis, level L1-L3), matched counterfactually to G0 anchors

# ------------------------------------------------------------------ 5D x 4L parameter envelopes
# Spatial: base shifts (m / deg) and tabletop lift delta (m) — strictly disjoint between L2 and L3
SPATIAL_BASE_L2 = {"lateral": (0.0, 0.03), "distance": (0.0, 0.03), "yaw": (0.0, 5.0), "table_dz": (0.0, 0.03)}
SPATIAL_BASE_L3 = {"lateral": (0.035, 0.06), "distance": (0.035, 0.05), "yaw": (6.0, 10.0), "table_dz": (0.035, 0.06)}
SPATIAL_YAW_JITTER = {0: 8.0, 1: 18.0, 2: 28.0, 3: 38.0}

# Visual: studio lighting parameters (matching env/scene_manager/objects/light.py schema)
# Calibrated for enclosed procedural studios so additive lights shift shading/color temp naturally without whiteout.
LIGHT_REF = 6000.0
LIGHT_TILT = 20.0
LIGHT_BOX = ((-0.65, 0.65), (-0.85, 0.25), (1.75, 2.45))
LIGHT_SHAPE = {
    "Sphere": {"radius_range": (0.06, 0.18)},
    "Disk": {"radius_range": (0.06, 0.18)},
    "Rect": {"width_range": (0.25, 0.65), "height_range": (0.25, 0.65)},
}
LIGHTS_BY_LEVEL = {
    0: None,
    1: ((1, 1), (0.15, 0.35), (4500, 6500)),
    2: ((1, 2), (0.20, 0.65), (3800, 7000)),
    3: ((2, 3), (0.25, 0.90), (3000, 8000)),
}

# Object: paint splits, scale bands, friction bands (strictly disjoint L2 vs L3)
OBJECT_PAINTS = {
    0: (1, 2, 5),  # blue, red, yellow
    1: (1, 2, 4, 5),  # + green
    2: tuple(bi.TRAIN_PAINTS.values()),  # blue, red, green, yellow, pink
    3: tuple(bi.EVAL_OOD_PAINTS.values()),  # natural(0), orange(3), purple(6) — 100% disjoint from L0-L2
}
OBJECT_SCALE_L2 = (0.92, 1.08)
OBJECT_SCALE_L3 = ((0.84, 0.90), (1.10, 1.16))  # strictly outside L2
OBJECT_FRICTION_L2 = (0.45, 0.75)
OBJECT_FRICTION_L3 = ((0.25, 0.38), (0.85, 1.05))  # strictly outside L2

# Camera: photometric & extrinsic perturbations (strictly disjoint L2 vs L3)
CAMERA_EXTRINSIC = {
    2: {"head": ((0.0, 0.010), (0.0, 2.0)), "wrist": ((0.0, 0.005), (0.0, 2.0))},
    3: {"head": ((0.012, 0.022), (2.5, 5.0)), "wrist": ((0.006, 0.012), (2.5, 4.5))},
}
CAMERA_IMAGE = {1: 0.08, 2: 0.15, 3: 0.22}
CAMERA_NOISE = {2: (0.002, 0.008), 3: (0.010, 0.016)}

# Language: strictly disjoint TRAIN_TEMPLATES (L0-L2) vs EVAL_TEMPLATES (L3)
# Each entry is (template_id, en_template, zh_template).
TRAIN_TEMPLATES = {
    "g1d_push_block_to_zone": {
        0: [("push_t0", "Push the {target_en} into the target zone.", "把{target_zh}推到目标区域里。")],
        1: [
            (
                "push_t1a",
                "Slide the {target_en} across the table into the square zone.",
                "沿桌面把{target_zh}滑推到方形目标区。",
            ),
            (
                "push_t1b",
                "Push the {target_en} into the teal marked box without lifting it.",
                "不要拿起，把{target_zh}推进绿色标记框内。",
            ),
        ],
        2: [
            (
                "push_t2a",
                "Keeping it flat on the desk, push the {target_en} into the marked zone "
                "and leave the other blocks still.",
                "保持贴桌滑动，把{target_zh}推入标记区域，不要碰动其他积木。",
            ),
            (
                "push_t2b",
                "Non-prehensile push: guide the {target_en} into the square target zone without picking it up.",
                "仅通过推动方式将{target_zh}送入目标方框，切勿抓起。",
            ),
        ],
    },
    "g1d_build_block_tower": {
        0: [("tower_t0", "Stack the blocks from bottom to top: {seq_en}.", "从下到上叠积木：{seq_zh}。")],
        1: [
            (
                "tower_t1a",
                "Build a vertical tower ordered bottom to top as {seq_en}.",
                "按从底到顶的顺序{seq_zh}搭一座积木塔。",
            ),
            ("tower_t1b", "Place {seq_en} stacked upward in that exact order.", "按{seq_zh}的顺序从下往上竖直堆叠。"),
        ],
        2: [
            (
                "tower_t2a",
                "Assemble a neat tower starting with {first_en} at the base and ascending through {seq_en}; "
                "ignore extra blocks.",
                "以{first_zh}为底座，按{seq_zh}从下往上搭成高塔，不要动干扰积木。",
            ),
            (
                "tower_t2b",
                "Construct a single-column stack in bottom-to-top sequence ({seq_en}) and release both hands.",
                "按从下到上顺序（{seq_zh}）叠成单列积木塔并松开双手。",
            ),
        ],
    },
    "g1d_copy_block_row_by_card": {
        0: [("row_t0", "Line up the blocks from left to right matching the card.", "照着卡片从左到右排成一排。")],
        1: [
            (
                "row_t1a",
                "Copy the left-to-right block sequence printed on the card.",
                "按卡片上的图案从左往右排列对应积木。",
            ),
            (
                "row_t1b",
                "Arrange the matching wooden blocks in a row following the card.",
                "看桌上卡片，把对应积木排成一行。",
            ),
        ],
        2: [
            (
                "row_t2a",
                "Inspect the reference card and line up the exact matching blocks left-to-right, "
                "leaving distractors untouched.",
                "观察参考卡片，从左到右摆出完全对应的积木序列，别碰多余积木。",
            ),
            (
                "row_t2b",
                "Reproduce the 1D row depicted on the card from left to right and open both grippers.",
                "按照卡片所示的一维顺序从左到右复现积木排列，完成后张开夹爪。",
            ),
        ],
    },
    "g1d_assemble_block_arch": {
        0: [
            (
                "arch_t0",
                "Build an arch with the two {pillar_en}s and the {lintel_en} on top.",
                "用两块{pillar_zh}做柱子，上面架上{lintel_zh}搭成拱门。",
            )
        ],
        1: [
            (
                "arch_t1a",
                "Stand two {pillar_en}s apart as pillars and bridge them with the {lintel_en}.",
                "把两块{pillar_zh}分开立好当桥墩，顶部横放{lintel_zh}。",
            ),
            (
                "arch_t1b",
                "Assemble a portal arch using the {pillar_en} pillars and spanning {lintel_en}.",
                "先摆好两块{pillar_zh}柱子，再把{lintel_zh}搭在顶端组成拱桥。",
            ),
        ],
        2: [
            (
                "arch_t2a",
                "Construct a 3-piece arch: place both {pillar_en}s upright with a gap, "
                "then span the {lintel_en} cleanly across both tops.",
                "搭建三件式拱门：将两块{pillar_zh}留出间距竖立，再将{lintel_zh}平稳横跨在两柱顶部。",
            ),
            (
                "arch_t2b",
                "Set the two {pillar_en} supports side by side and crown them with the {lintel_en}, "
                "ignoring distractor blocks.",
                "将两块{pillar_zh}并排作为支撑柱，上方架设{lintel_zh}，不要触碰干扰积木。",
            ),
        ],
    },
    "g1d_place_block_on_mark": {
        0: [("mark_t0", "Put the {target_en} on the red mark.", "把{target_zh}放到红色圆形标记上。")],
        1: [
            ("mark_t1a", "Place the {target_en} on the red dot on the table.", "把{target_zh}放在桌上的红点上。"),
            (
                "mark_t1b",
                "Set the {target_en} down in the center of the round mark.",
                "将{target_zh}放到圆形标记的中间。",
            ),
        ],
        2: [
            (
                "mark_t2a",
                "Pick up the {target_en}, set it upright onto the red circular mark, and open both hands.",
                "抓起{target_zh}并竖直放稳在红色圆点标记上，然后松开双手。",
            ),
            (
                "mark_t2b",
                "Move the {target_en} cleanly onto the red mark on the desk and release it.",
                "将{target_zh}平稳移到桌面红点处放下并张开夹爪。",
            ),
        ],
    },
    "g1d_stack_block_on_block": {
        0: [("stack_t0", "Stack the {top_en} on the {base_en}.", "把{top_zh}叠到{base_zh}上。")],
        1: [
            ("stack_t1a", "Put the {top_en} on top of the {base_en}.", "把{top_zh}放到{base_zh}上面。"),
            ("stack_t1b", "Place the {top_en} upright onto the {base_en}.", "将{top_zh}平稳叠放在{base_zh}顶端。"),
        ],
        2: [
            (
                "stack_t2a",
                "Pick the {top_en} and stack it centered on top of the {base_en} without disturbing it.",
                "抓起{top_zh}并对准中心叠放在{base_zh}上，不要碰倒底层积木。",
            ),
            (
                "stack_t2b",
                "Balance the {top_en} on the {base_en} and open both grippers.",
                "将{top_zh}稳稳搭在{base_zh}上方并张开双手夹爪。",
            ),
        ],
    },
    "g1d_pick_named_block": {
        0: [("pick_t0", "Pick up the {target_en}.", "把{target_zh}拿起来。")],
        1: [
            ("pick_t1a", "Lift the {target_en} off the table.", "把桌上的{target_zh}抓起来。"),
            ("pick_t1b", "Grasp the {target_en} and raise it above the desk.", "抓住{target_zh}并提离桌面。"),
        ],
        2: [
            (
                "pick_t2a",
                "Identify the {target_en} and lift it cleanly off the desk without moving other blocks.",
                "辨认出{target_zh}并将其平稳提离桌面，不要碰动其他积木。",
            ),
            (
                "pick_t2b",
                "Grasp only the {target_en} and hold it up above the tabletop.",
                "只抓起{target_zh}并举高离桌。",
            ),
        ],
    },
    "g1d_put_block_in_tray": {
        0: [("tray_t0", "Put the {target_en} into the tray.", "把{target_zh}放进托盘里。")],
        1: [
            ("tray_t1a", "Place the {target_en} inside the wooden tray.", "把{target_zh}放进木托盘里面。"),
            ("tray_t1b", "Pick up the {target_en} and drop it into the tray.", "拿起{target_zh}放入托盘内。"),
        ],
        2: [
            (
                "tray_t2a",
                "Move the {target_en} into the center tray while leaving the other blocks outside.",
                "将{target_zh}放入桌面中央的托盘里，其余积木留在盘外不动。",
            ),
            (
                "tray_t2b",
                "Set the {target_en} neatly inside the tray and release both grippers.",
                "把{target_zh}稳妥放进托盘内部并张开双手。",
            ),
        ],
    },
    "g1d_rotate_block_parallel": {
        0: [
            (
                "rot_t0",
                "Turn the {target_en} parallel to the front edge of the table.",
                "把{target_zh}转到和桌沿平行。",
            )
        ],
        1: [
            (
                "rot_t1a",
                "Rotate the {target_en} so its long side runs left-to-right.",
                "旋转{target_zh}，使它的长边沿左右方向摆正。",
            ),
            ("rot_t1b", "Align the {target_en} horizontally along the table edge.", "将{target_zh}水平对齐桌边。"),
        ],
        2: [
            (
                "rot_t2a",
                "Reorient the {target_en} in place until it lies parallel to the table front, then release.",
                "在原地调整{target_zh}朝向使其与桌前沿平行，随后松开夹爪。",
            ),
            (
                "rot_t2b",
                "Turn the long {target_en} flat and parallel to the horizontal edge without dragging it away.",
                "不要大幅移位，把{target_zh}摆正至与桌边平行。",
            ),
        ],
    },
    "g1d_line_up_blocks": {
        0: [("line_t0", "Line up the blocks from left to right: {seq_en}.", "从左到右把积木排成一排：{seq_zh}。")],
        1: [
            (
                "line_t1a",
                "Arrange {seq_en} in a horizontal row from left to right.",
                "把{seq_zh}按从左往右的顺序排成一行。",
            ),
            ("line_t1b", "Place {seq_en} side by side from left to right.", "按{seq_zh}的次序从左到右并排摆好。"),
        ],
        2: [
            (
                "line_t2a",
                "Form a straight left-to-right row ordered {seq_en} on the table and open both hands.",
                "在桌面上按从左到右顺序{seq_zh}摆成笔直一排并松开双手。",
            ),
            (
                "line_t2b",
                "Order the three blocks horizontally from leftmost to rightmost as {seq_en}.",
                "将三块积木自左向右依次排列为{seq_zh}。",
            ),
        ],
    },
    "g1d_sort_blocks_by_color": {
        0: [("scol_t0", "Sort the blocks into the trays by the color cards.", "按颜色卡片把积木分拣到对应托盘里。")],
        1: [
            (
                "scol_t1a",
                "Put each block into the tray whose color card behind it matches.",
                "照托盘后面的颜色卡片，把积木放进对应颜色的托盘。",
            ),
            (
                "scol_t1b",
                "Group the wooden blocks into the two trays according to their color.",
                "根据积木颜色把它们分别放进两个托盘。",
            ),
        ],
        2: [
            (
                "scol_t2a",
                "Check the color swatch cards behind both trays and place every matching block inside its tray.",
                "查看两个托盘后的色卡，将每块积木放入颜色匹配的托盘中并松手。",
            ),
            (
                "scol_t2b",
                "Sort all blocks by color into the left and right trays matching their reference cards.",
                "按参考色卡将所有积木按颜色分类放入左右托盘。",
            ),
        ],
    },
    "g1d_sort_blocks_by_shape": {
        0: [("sshp_t0", "Sort the blocks into the trays by the shape cards.", "按形状卡片把积木分拣到对应托盘里。")],
        1: [
            (
                "sshp_t1a",
                "Put each block into the tray whose shape icon behind it matches.",
                "照托盘后面的形状卡片，把积木放进对应形状的托盘。",
            ),
            (
                "sshp_t1b",
                "Separate the wooden blocks into the two trays by their geometry.",
                "根据积木形状把它们分别放进两个托盘。",
            ),
        ],
        2: [
            (
                "sshp_t2a",
                "Inspect the shape cards behind both trays and place every block into the matching tray.",
                "观察托盘后的形状示意卡，将每块积木放入形状匹配的托盘中并松手。",
            ),
            (
                "sshp_t2b",
                "Classify all blocks by shape into the left and right trays according to the cards.",
                "按卡片所示形状把所有积木分类放入左右托盘。",
            ),
        ],
    },
    "g1d_build_block_pattern": {
        0: [("pat_t0", "Build the block pattern shown on the card.", "照着卡片上的图案用积木搭出来。")],
        1: [
            ("pat_t1a", "Use the blocks to build the shape pictured on the card.", "用桌上的积木搭出卡片上的造型。"),
            (
                "pat_t1b",
                "Copy the multi-block structure shown on the card on the table.",
                "在桌面上复现卡片展示的积木结构。",
            ),
        ],
        2: [
            (
                "pat_t2a",
                "Inspect the printed pattern card and assemble the exact matching block structure, then release.",
                "查看打印图案卡并搭出完全一致的积木造型，完成后松开双手。",
            ),
            (
                "pat_t2b",
                "Reconstruct the 2D/3D block model depicted on the reference card on the workspace.",
                "在桌面操作区照参考卡片拼搭出完整的积木模型。",
            ),
        ],
    },
}

# Strictly held-out L3 OOD templates (zero ID overlap with TRAIN_TEMPLATES!)
EVAL_TEMPLATES = {
    "g1d_push_block_to_zone": [
        (
            "push_eval_3a",
            "Without grasping or lifting off the surface, nudge the {target_en} smoothly "
            "until it rests centered inside the teal square.",
            "全程贴桌面推进且不可抓起，把{target_zh}稳稳送进青绿色方框中心。",
        ),
        (
            "push_eval_3b",
            "Keep the {target_en} in continuous contact with the table and sweep it into the target patch.",
            "保持{target_zh}始终接触桌面，将其平移推入指定方框目标区内。",
        ),
    ],
    "g1d_build_block_tower": [
        (
            "tower_eval_3a",
            "Starting from the table surface upward, erect a balanced column ordered {seq_en} "
            "without disturbing any spare piece.",
            "从桌面向上依次码放{seq_zh}建成稳固积木柱，其余积木维持原位。",
        ),
        (
            "tower_eval_3b",
            "Form a vertical stack whose layers from lowest to highest read {seq_en}.",
            "请按最低层到最高层为{seq_zh}的次序竖直堆叠积木。",
        ),
    ],
    "g1d_copy_block_row_by_card": [
        (
            "row_eval_3a",
            "Use the illustrated card as a blueprint and lay out the corresponding blocks "
            "horizontally from left to right.",
            "以桌上示意卡片为蓝本，将对应的积木自左向右水平排齐。",
        ),
        (
            "row_eval_3b",
            "Mirror the horizontal lineup shown on the card from leftmost to rightmost slot, skipping distractors.",
            "严格复刻卡片上从最左到最右的一字排列，忽略无关干扰块。",
        ),
    ],
    "g1d_assemble_block_arch": [
        (
            "arch_eval_3a",
            "Erect a miniature bridge using both {pillar_en}s as vertical piers "
            "supporting the horizontal {lintel_en} beam.",
            "把两块{pillar_zh}立作桥墩，并将{lintel_zh}水平架设于双墩之上构成小桥。",
        ),
        (
            "arch_eval_3b",
            "Create an open-span gate: position the two {pillar_en}s apart on the table "
            "and balance the {lintel_en} across them.",
            "搭出一座镂空门洞：先间隔摆正两块{pillar_zh}，再把{lintel_zh}横跨平衡在顶部。",
        ),
    ],
    "g1d_place_block_on_mark": [
        (
            "mark_eval_3a",
            "Transfer the {target_en} onto the crimson circular target spot and settle it upright.",
            "将{target_zh}转移并竖直放稳在桌面的红圆目标点中央。",
        ),
        (
            "mark_eval_3b",
            "Position the {target_en} squarely over the red dot printed on the mat, then let go.",
            "把{target_zh}正对红色圆点放好随后松手。",
        ),
    ],
    "g1d_stack_block_on_block": [
        (
            "stack_eval_3a",
            "Crown the {base_en} with the {top_en} so both stay steady and centered.",
            "把{top_zh}稳稳架到{base_zh}顶面中央并保持稳定。",
        ),
        (
            "stack_eval_3b",
            "Lift the {top_en} and perch it cleanly atop the {base_en} without nudging the base.",
            "提起{top_zh}轻放于{base_zh}正上方，保持底层位置不变。",
        ),
    ],
    "g1d_pick_named_block": [
        (
            "pick_eval_3a",
            "Single out the {target_en} among the pieces and elevate it cleanly above the desk.",
            "在桌面积木中挑出{target_zh}并干脆地提离桌面。",
        ),
        (
            "pick_eval_3b",
            "Reach for the {target_en} specifically and hoist it up while leaving every other piece still.",
            "准确抓取{target_zh}并向上提起，保持其他所有积木静止。",
        ),
    ],
    "g1d_put_block_in_tray": [
        (
            "tray_eval_3a",
            "Deposit the {target_en} inside the wooden receptacle without tipping the tray.",
            "把{target_zh}投放入木质收纳托盘内部，不要碰歪托盘。",
        ),
        (
            "tray_eval_3b",
            "Collect only the {target_en} and drop it cleanly into the central box.",
            "仅取走{target_zh}并将其平稳放进中间托盘盒里。",
        ),
    ],
    "g1d_rotate_block_parallel": [
        (
            "rot_eval_3a",
            "Square up the {target_en} so its long axis aligns neatly with the near table rim.",
            "将{target_zh}转正，使其长轴与桌面近端边缘整齐平行。",
        ),
        (
            "rot_eval_3b",
            "Pivot the {target_en} horizontally parallel to the desk edge and release cleanly.",
            "原地旋转{target_zh}直至与桌边水平平行后松手。",
        ),
    ],
    "g1d_line_up_blocks": [
        (
            "line_eval_3a",
            "Compose an orderly left-to-right queue of {seq_en} along a horizontal line.",
            "沿水平线自左向右整齐排出一列：{seq_zh}。",
        ),
        (
            "line_eval_3b",
            "Align the blocks laterally from left end to right end in sequence: {seq_en}.",
            "请按从左端到右端的次序横向排齐积木：{seq_zh}。",
        ),
    ],
    "g1d_sort_blocks_by_color": [
        (
            "scol_eval_3a",
            "Match each wooden piece's paint hue to the swatch card behind the trays and bin it accordingly.",
            "对照托盘后的色块示意卡，按颜色将所有积木准确归类入盘。",
        ),
        (
            "scol_eval_3b",
            "Categorize every block into the left or right tray strictly following the color cards.",
            "严格依据颜色参考卡把全部积木分拣进左右托盘。",
        ),
    ],
    "g1d_sort_blocks_by_shape": [
        (
            "sshp_eval_3a",
            "Match each wooden piece's silhouette to the shape icon behind the trays and bin it accordingly.",
            "对照托盘后的几何轮廓卡，按形状将所有积木准确归类入盘。",
        ),
        (
            "sshp_eval_3b",
            "Categorize every block into the left or right tray strictly following the shape cards.",
            "严格依据形状参考卡把全部积木分拣进左右托盘。",
        ),
    ],
    "g1d_build_block_pattern": [
        (
            "pat_eval_3a",
            "Treat the tabletop card as an architectural blueprint and recreate the full block assembly.",
            "以桌面卡片为搭建蓝图，用积木完整复刻图示组合结构。",
        ),
        (
            "pat_eval_3b",
            "Construct the exact multi-piece wooden formation illustrated on the reference card.",
            "精确拼搭出参考卡片所绘的多块实木组合造型。",
        ),
    ],
}

TRAIN_TEMPLATE_IDS = {tid for by_lv in TRAIN_TEMPLATES.values() for tlist in by_lv.values() for tid, _, _ in tlist}
EVAL_TEMPLATE_IDS = {tid for tlist in EVAL_TEMPLATES.values() for tid, _, _ in tlist}
assert TRAIN_TEMPLATE_IDS.isdisjoint(EVAL_TEMPLATE_IDS), "train/eval language template IDs must be disjoint"

RECIPE_ALLOWED_KEYS = {
    "name",
    "why",
    "task",
    "target",
    "levels",
    "level_weights",
    "frontier",
    "frontier_axes",
    "lang",
    "seed_offset",
}


def _yaw_quat(deg: float) -> list[float]:
    rad = math.radians(deg) / 2.0
    return [round(math.cos(rad), 6), 0.0, 0.0, round(math.sin(rad), 6)]


def _signed(rng: random.Random, lo: float, hi: float) -> float:
    return rng.choice((-1.0, 1.0)) * rng.uniform(lo, hi)


def _frontier_band(lo: float, hi: float, frac: float = 0.25) -> tuple[float, float]:
    """Outer `frac` envelope of a [lo, hi] interval (for L3->L2 boundary proxy)."""
    span = hi - lo
    return (hi - frac * span, hi)


def _fallback_size(cat: str) -> list[float]:
    if cat in bp.SIZES:
        return list(bp.SIZES[cat])
    if cat == "block_mark":
        return [0.070, 0.070, 0.001]
    if cat == "block_zone":
        return list(bi.ZONE_SIZE)
    if cat == "block_tray":
        return list(bs.BOX_SIZE)
    if cat in ("block_pattern_card", "block_sort_card", "block_row_card"):
        return [0.148, 0.105, 0.002]
    return [0.030, 0.030, 0.030]


def _make_rigid_entry(
    top_z: float,
    cat: str,
    idx: int,
    label: str,
    xy: tuple[float, float],
    yaw: float,
    *,
    scale: float = 1.0,
    friction: float | None = None,
) -> dict:
    sz = _fallback_size(cat)
    phys = {
        "type": "rigid",
        "size": [round(v * scale, 6) for v in sz],
        "mass": 0.035 if cat.startswith("wood_block_") else 0.02,
    }
    if friction is not None and cat.startswith("wood_block_"):
        phys["static_friction"] = round(friction, 3)
        phys["dynamic_friction"] = round(max(0.15, friction * 0.85), 3)
    return {
        "category": cat,
        "category_idx": int(idx),
        "label": label,
        "default_pos": [round(float(xy[0]), 5), round(float(xy[1]), 5), round(top_z + sz[2] * scale / 2.0 + 1e-3, 5)],
        "default_ori": _yaw_quat(yaw),
        "scale": [round(scale, 4)] * 3,
        "physics": phys,
        "visual": {},
        "relative_plane": "Table",
        "need_check_stable": True,
    }


def _make_geometry_entry(top_z: float, cat: str, idx: int, label: str, xy: tuple[float, float], yaw: float) -> dict:
    sz = _fallback_size(cat)
    return {
        "category": cat,
        "category_idx": int(idx),
        "label": label,
        "default_pos": [round(float(xy[0]), 5), round(float(xy[1]), 5), round(top_z + sz[2] / 2.0 + 2e-4, 5)],
        "default_ori": _yaw_quat(yaw),
        "scale": [1.0, 1.0, 1.0],
        "physics": {"type": "geometry", "collision": False, "size": list(sz)},
        "visual": {"visible": True},
        "relative_plane": "Table",
        "need_check_stable": False,
    }


def _room_entry(scene_cfg: str, top_z: float = BASE_TABLE_Z) -> dict:
    _, room, pos = SCENE_DIRS[scene_cfg]
    return {
        "default": room,
        "default_pos": list(pos),
        "default_ori": [1.0, 0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "table_height": round(float(top_z), 4),
    }


def _load_scene_context() -> dict[str, tuple[dict, dict, dict]]:
    ctx = {}
    for cfg, (folder, _, _) in SCENE_DIRS.items():
        parts, _, library = appearance.load(ROOT / "real2sim" / "scenes" / folder)
        # Strict desensitization: strip ALL company category=="scene" materials
        clean_lib = {k: v for k, v in library.items() if v.get("category") != "scene"}
        ctx[cfg] = (parts, folder, clean_lib)
    return ctx


def _surface_pool_ids(scene_name: str, role: str) -> list[str]:
    profile = appearance.SURFACE_POOLS["scenes"][scene_name]
    groups = appearance.SURFACE_POOLS["profiles"][profile][role]
    return [f"mdl/{mid}" for g in groups for mid in appearance.SURFACE_POOLS["pools"][role][g]]


def _apply_visual(
    layout: dict,
    rng: random.Random,
    v_level: int,
    scene_ctx: dict,
    *,
    frontier: bool = False,
) -> dict:
    """Apply desensitized scene, studio lighting, and non-company MDL materials."""
    scene_cfg = HELD_SCENE if v_level == 3 else TRAIN_SCENE
    parts, scene_name, clean_lib = scene_ctx[scene_cfg]
    layout["Room"] = _room_entry(scene_cfg, BASE_TABLE_Z)

    lights_out: dict[str, dict] = {}
    light_records: list[dict] = []
    if v_level >= 1:
        (c_lo, c_hi), (i_lo, i_hi), (t_lo, t_hi) = LIGHTS_BY_LEVEL[v_level]
        if frontier and v_level == 2:
            i_lo, i_hi = _frontier_band(i_lo, i_hi, 0.35)
        n_lights = rng.randint(c_lo, c_hi)
        for k in range(n_lights):
            kind = "Sphere" if v_level == 1 else rng.choice(sorted(LIGHT_SHAPE))
            pos = [round(rng.uniform(*LIGHT_BOX[a]), 3) for a in range(3)]
            ori = [round(rng.uniform(-LIGHT_TILT, LIGHT_TILT), 1) for _ in range(2)] + [0.0]
            intensity = round(LIGHT_REF * rng.uniform(i_lo, i_hi), 1)
            temp = round(rng.uniform(t_lo, t_hi), 1)
            shape_cfg = {sk: [v := round(rng.uniform(*sr), 3), v] for sk, sr in LIGHT_SHAPE[kind].items()}
            lights_out[f"light_{k}"] = {
                "types": kind,
                "common": {
                    "initial_pos_range": pos + pos,
                    "initial_ori_range": ori + ori,
                    "color_temperature_range": [temp, temp],
                },
                kind: {"intensity_range": [intensity, intensity], **shape_cfg},
            }
            light_records.append({"type": kind, "pos": pos, "intensity": intensity, "color_temperature": temp})
    if lights_out:
        layout["Light"] = lights_out

    chosen_mats = {}
    if v_level >= 2:
        choice = {}
        for role in appearance.ROLES:
            pool = _surface_pool_ids(scene_name, role)
            mid = rng.choice(pool)
            choice[role] = mid
            chosen_mats[role] = mid
        room_ov, _ = appearance.overrides(parts, choice, clean_lib)
        if room_ov.get("appearance"):
            layout["Room"]["appearance"] = room_ov["appearance"]
        layout["Room"]["appearance_choice"] = choice

    return {
        "scene_cfg": scene_cfg,
        "scene": scene_name,
        "lights": len(light_records),
        "materials": chosen_mats,
    }


def _apply_spatial_base_and_lift(
    layout: dict,
    rng: random.Random,
    s_level: int,
    scene_ctx: dict,
    *,
    frontier: bool = False,
) -> dict:
    """Apply robot base shift (rigid inverse shift of room + objects about ROBOT_ROOT) and tabletop lift."""
    if s_level < 2:
        return {"base_shift": [0.0, 0.0], "base_yaw_deg": 0.0, "table_top_z": BASE_TABLE_Z}

    cfg = SPATIAL_BASE_L3 if s_level == 3 else SPATIAL_BASE_L2
    lat_lo, lat_hi = _frontier_band(*cfg["lateral"]) if (frontier and s_level == 2) else cfg["lateral"]
    dist_lo, dist_hi = _frontier_band(*cfg["distance"]) if (frontier and s_level == 2) else cfg["distance"]
    yaw_lo, yaw_hi = _frontier_band(*cfg["yaw"]) if (frontier and s_level == 2) else cfg["yaw"]
    dz_lo, dz_hi = _frontier_band(*cfg["table_dz"]) if (frontier and s_level == 2) else cfg["table_dz"]

    dx = round(_signed(rng, lat_lo, lat_hi), 4)
    dy = round(_signed(rng, dist_lo, dist_hi), 4)
    yaw_deg = round(_signed(rng, yaw_lo, yaw_hi), 3)
    # Fixed-base 16-DoF G1-D reaches its downward tabletop floor near z=0.720 m (verified on 5090 PhysX:
    # dz=-3.7..-5.8 cm yields 0/8 reachability due to vertical arm-length limit, whereas +dz=+5.0 cm passes).
    # L3 lifts upward only (+3.5..+6.0 cm -> [0.785, 0.810] m): strictly disjoint from L2 [0.720, 0.780] m
    # and physically reachable across all tasks.
    dz = round(rng.uniform(dz_lo, dz_hi), 4) if s_level == 3 else round(_signed(rng, dz_lo, dz_hi), 4)
    new_top_z = round(BASE_TABLE_Z + dz, 4)

    # Apply table_lift via parts.json
    room_name = layout["Room"]["default"]
    scene_cfg = HELD_SCENE if room_name == "blocks_studio_alt" else TRAIN_SCENE
    parts, _, clean_lib = scene_ctx[scene_cfg]
    lift_ov, top = appearance.overrides(parts, {"table_top_z": new_top_z}, clean_lib)
    if lift_ov.get("table_lift"):
        layout["Room"]["table_lift"] = lift_ov["table_lift"]
    layout["Room"]["table_height"] = top

    # Shift all Rigid / Geometry z by dz, plus rigid XY/yaw shift about ROBOT_ROOT
    th = math.radians(-yaw_deg)
    c, s = math.cos(th), math.sin(th)

    def xform_xy(xy):
        vx = xy[0] - ROBOT_ROOT[0] - dx
        vy = xy[1] - ROBOT_ROOT[1] - dy
        return [round(ROBOT_ROOT[0] + c * vx - s * vy, 5), round(ROBOT_ROOT[1] + s * vx + c * vy, 5)]

    def compose_yaw(q):
        # Multiply wxyz quat by z-rotation th
        w0, x0, y0, z0 = q
        cw, cz = math.cos(th / 2.0), math.sin(th / 2.0)
        return [
            round(cw * w0 - cz * z0, 6),
            round(cw * x0 - cz * y0, 6),
            round(cw * y0 + cz * x0, 6),
            round(cw * z0 + cz * w0, 6),
        ]

    rpos = layout["Room"]["default_pos"]
    rxy = xform_xy(rpos[:2])
    layout["Room"]["default_pos"] = [rxy[0], rxy[1], rpos[2]]
    layout["Room"]["default_ori"] = compose_yaw(layout["Room"]["default_ori"])

    for sec in ("Rigid", "Geometry"):
        for es in (layout.get(sec) or {}).values():
            for e in es:
                px, py, pz = e["default_pos"]
                nxy = xform_xy((px, py))
                e["default_pos"] = [nxy[0], nxy[1], round(pz + dz, 5)]
                e["default_ori"] = compose_yaw(e["default_ori"])

    return {"base_shift": [dx, dy], "base_yaw_deg": yaw_deg, "table_top_z": top}


def _apply_camera(layout: dict, rng: random.Random, c_level: int, *, frontier: bool = False) -> dict:
    """Apply photometric and extrinsic camera perturbations matching env/observation_manager/imaging.py
    and env/camera_manager/camera_pose.py schemas (strictly disjoint L2 vs L3)."""
    info: dict = {"extrinsics": {}, "imaging": {}}
    if c_level == 0:
        return info

    delta = CAMERA_IMAGE[c_level]
    if frontier and c_level == 2:
        b = round(1.0 + _signed(rng, delta * 0.70, delta), 3)
        co = round(1.0 + _signed(rng, delta * 0.70, delta), 3)
        sa = round(1.0 + _signed(rng, delta * 0.70, delta), 3)
    else:
        b = round(1.0 + rng.uniform(-delta, delta), 3)
        co = round(1.0 + rng.uniform(-delta, delta), 3)
        sa = round(1.0 + rng.uniform(-delta, delta), 3)
    imaging: dict = {"brightness": b, "contrast": co, "saturation": sa}

    if c_level >= 2:
        n_lo, n_hi = CAMERA_NOISE[c_level]
        if frontier and c_level == 2:
            n_lo, n_hi = _frontier_band(n_lo, n_hi)
        imaging["noise"] = round(rng.uniform(n_lo, n_hi), 4)
    if c_level == 3:
        imaging["blur"] = round(rng.uniform(0.35, 0.90), 3)
        # Strictly disjoint from L2 brightness [0.85, 1.15] while staying photorealistic (no whiteout or crushing):
        # dark OOD ev in [-0.52, -0.32] -> brightness [0.697, 0.801]; bright OOD ev in [+0.25, +0.36] -> [1.189, 1.283].
        ev = round(rng.uniform(-0.52, -0.32) if rng.random() < 0.5 else rng.uniform(0.25, 0.36), 3)
        imaging["brightness"] = round(2.0**ev, 3)
        info["exposure_ev"] = ev
    imaging["seed"] = rng.randrange(2**31)

    layout["Imaging"] = imaging
    info["imaging"] = imaging

    if c_level >= 2:
        spec = CAMERA_EXTRINSIC[c_level]
        cams = {}
        for cname, grp in (
            ("cam_head", "head"),
            ("cam_left_wrist", "wrist"),
            ("cam_right_wrist", "wrist"),
        ):
            (p_lo, p_hi), (r_lo, r_hi) = spec[grp]
            if frontier and c_level == 2:
                p_lo, p_hi = _frontier_band(p_lo, p_hi)
                r_lo, r_hi = _frontier_band(r_lo, r_hi)
            pos_off = [round(_signed(rng, p_lo, p_hi), 5) for _ in range(3)]
            rot_deg = [round(_signed(rng, r_lo, r_hi), 3) for _ in range(3)]
            cams[cname] = {"pos": pos_off, "ori": rot_deg}
        layout["Camera"] = cams
        info["extrinsics"] = cams

    return info


def _build_instruction(
    task: str,
    layout: dict,
    rng: random.Random,
    l_level: int,
    *,
    lang: str = "en",
    lang_mode: str = "both",
) -> tuple[str, dict]:
    """Generate task-specific, unambiguous instruction with strict TRAIN_TEMPLATES (L0-L2) vs EVAL_TEMPLATES (L3)
    split and typed support for `language_lex` (phrasing) vs `language_ref` (referential disambiguation)."""
    entries = {}
    for sec in ("Rigid", "Geometry"):
        for es in (layout.get(sec) or {}).values():
            for e in es:
                if "label" in e:
                    entries[e["label"]] = e

    detailed = l_level >= 2 or lang_mode == "ref"
    fmt = {
        "target_en": "wood block",
        "target_zh": "积木",
        "top_en": "top block",
        "top_zh": "上方积木",
        "base_en": "base block",
        "base_zh": "底层积木",
        "seq_en": "",
        "seq_zh": "",
        "first_en": "",
        "first_zh": "",
        "pillar_en": "pillar block",
        "pillar_zh": "柱子积木",
        "lintel_en": "plank block",
        "lintel_zh": "木板积木",
    }

    if (
        task in ("g1d_push_block_to_zone", "g1d_pick_named_block", "g1d_put_block_in_tray")
        and "target_block" in entries
    ):
        e = entries["target_block"]
        fmt["target_en"] = bi.block_phrase(e["category"], e["category_idx"], "en", detailed=detailed)
        fmt["target_zh"] = bi.block_phrase(e["category"], e["category_idx"], "zh", detailed=detailed)
    elif task in ("g1d_place_block_on_mark", "g1d_rotate_block_parallel") and "block" in entries:
        e = entries["block"]
        fmt["target_en"] = bi.block_phrase(e["category"], e["category_idx"], "en", detailed=detailed)
        fmt["target_zh"] = bi.block_phrase(e["category"], e["category_idx"], "zh", detailed=detailed)
    elif task == "g1d_stack_block_on_block" and "top_block" in entries and "base_block" in entries:
        te, be = entries["top_block"], entries["base_block"]
        fmt["top_en"] = bi.block_phrase(te["category"], te["category_idx"], "en", detailed=detailed)
        fmt["top_zh"] = bi.block_phrase(te["category"], te["category_idx"], "zh", detailed=detailed)
        fmt["base_en"] = bi.block_phrase(be["category"], be["category_idx"], "en", detailed=detailed)
        fmt["base_zh"] = bi.block_phrase(be["category"], be["category_idx"], "zh", detailed=detailed)
    elif task in ("g1d_build_block_tower", "g1d_line_up_blocks"):
        tlabels = sorted((k for k in entries if k.startswith("block_")), key=lambda s: int(s.split("_")[1]))
        en_parts = [
            bi.block_phrase(entries[k]["category"], entries[k]["category_idx"], "en", detailed=detailed)
            for k in tlabels
        ]
        zh_parts = [
            bi.block_phrase(entries[k]["category"], entries[k]["category_idx"], "zh", detailed=detailed)
            for k in tlabels
        ]
        fmt["seq_en"] = ", ".join(en_parts)
        fmt["seq_zh"] = "、".join(zh_parts)
        if en_parts:
            fmt["first_en"], fmt["first_zh"] = en_parts[0], zh_parts[0]
    elif task == "g1d_assemble_block_arch" and "pillar_left" in entries and "lintel" in entries:
        pe, le = entries["pillar_left"], entries["lintel"]
        fmt["pillar_en"] = bi.block_phrase(pe["category"], pe["category_idx"], "en", detailed=detailed)
        fmt["pillar_zh"] = bi.block_phrase(pe["category"], pe["category_idx"], "zh", detailed=detailed)
        fmt["lintel_en"] = bi.block_phrase(le["category"], le["category_idx"], "en", detailed=detailed)
        fmt["lintel_zh"] = bi.block_phrase(le["category"], le["category_idx"], "zh", detailed=detailed)

    if l_level == 3 and lang_mode != "ref":
        pool = EVAL_TEMPLATES[task]
    else:
        by_lvl = TRAIN_TEMPLATES[task]
        pool = by_lvl[min(2, l_level if lang_mode != "ref" else 0)]

    tid, en_t, zh_t = rng.choice(pool)
    en_txt = en_t.format(**fmt)
    zh_txt = zh_t.format(**fmt)

    # Referential disambiguation suffix when distractors / minimal-pair distractors are active
    if lang_mode in ("ref", "both") and l_level >= 2:
        distractors = [
            e
            for k, e in sorted(entries.items())
            if e["category"].startswith("wood_block_") and (k.startswith("other_") or k.startswith("distractor_"))
        ]
        if distractors:
            de = distractors[0]
            d_en = bi.block_phrase(de["category"], de["category_idx"], "en", detailed=True)
            d_zh = bi.block_phrase(de["category"], de["category_idx"], "zh", detailed=True)
            if l_level == 3:
                en_txt += f" (Do not touch the {d_en}.)"
                zh_txt += f"（不要碰{d_zh}。）"
            else:
                en_txt += f" Leave the {d_en} untouched."
                zh_txt += f"保持{d_zh}不动。"

    chosen = zh_txt if lang == "zh" else en_txt
    return chosen, {
        "template_id": tid,
        "language_mode": lang_mode,
        "en": en_txt,
        "zh": zh_txt,
    }


def _draw_object_params(
    rng: random.Random, o_level: int, *, frontier: bool = False
) -> tuple[tuple[int, ...], float, float | None]:
    paints = OBJECT_PAINTS[o_level]
    if o_level <= 1:
        return paints, 1.0, None
    if o_level == 2:
        if frontier:
            band = rng.choice(
                ((OBJECT_SCALE_L2[0], OBJECT_SCALE_L2[0] + 0.02), (OBJECT_SCALE_L2[1] - 0.02, OBJECT_SCALE_L2[1]))
            )
            scale = round(rng.uniform(*band), 4)
            f_band = rng.choice(
                (
                    (OBJECT_FRICTION_L2[0], OBJECT_FRICTION_L2[0] + 0.06),
                    (OBJECT_FRICTION_L2[1] - 0.06, OBJECT_FRICTION_L2[1]),
                )
            )
            fric = round(rng.uniform(*f_band), 3)
        else:
            scale = round(rng.uniform(*OBJECT_SCALE_L2), 4)
            fric = round(rng.uniform(*OBJECT_FRICTION_L2), 3)
        return paints, scale, fric
    # L3 OOD: strictly disjoint paints, scale band, and friction band
    scale = round(rng.uniform(*rng.choice(OBJECT_SCALE_L3)), 4)
    fric = round(rng.uniform(*rng.choice(OBJECT_FRICTION_L3)), 3)
    return paints, scale, fric


def _build_task_objects(
    task: str,
    rng: random.Random,
    levels: dict[str, int],
    *,
    lang_mode: str = "both",
    frontier_obj: bool = False,
    frontier_spatial: bool = False,
    distractor_rng: random.Random | None = None,
) -> tuple[dict, dict]:
    """Generate Rigid (and Geometry for push) entries for `task` under 5D x 4L settings."""
    s_lv, v_lv, o_lv, l_lv = levels["spatial"], levels["visual"], levels["object"], levels["language"]
    paints, scale, friction = _draw_object_params(rng, o_lv, frontier=frontier_obj)
    # BuildBlockPatternG1dCommon evaluates fixed unscaled block_patterns.targets(pat)
    if task == "g1d_build_block_pattern":
        scale = 1.0
    yaw_jitter = SPATIAL_YAW_JITTER[s_lv]

    # Distractor count increases with Visual level and Language referential disambiguation level
    n_dist = 0
    minimal_pair = False
    if lang_mode == "ref" and l_lv >= 1:
        n_dist = max(n_dist, 2 if l_lv == 3 else 1)
        minimal_pair = l_lv >= 2
    elif lang_mode == "both" and l_lv >= 2:
        n_dist = max(n_dist, 2 if l_lv == 3 else 1)
        minimal_pair = True
    if v_lv == 1:
        n_dist = max(n_dist, 1)
    elif v_lv == 2:
        n_dist = max(n_dist, 1)
    elif v_lv == 3:
        n_dist = max(n_dist, 2)

    # Workspace bounds sharpen in X at L0 (enough Y height for 2-3 blocks/side), widen at L1/L2, and stay clear of
    # G1-D's home forearm (y ~ -0.60) and wrist-reach boundary AFTER L3 base shift (+-6 cm, +-5 cm, +-10 deg).
    if s_lv == 0:
        side_x, scatter_y = (0.13, 0.16), (-0.50, -0.37)
    elif s_lv == 1:
        side_x, scatter_y = (0.125, 0.18), (-0.52, -0.36)
    elif s_lv == 2:
        side_x = (0.165, 0.20) if frontier_spatial else (0.125, 0.20)
        scatter_y = (-0.53, -0.35)
    else:
        side_x, scatter_y = (0.160, 0.205), (-0.49, -0.36)

    def r_entry(cat, idx, label, xy, yaw):
        sc = scale if cat.startswith("wood_block_") else 1.0
        return _make_rigid_entry(BASE_TABLE_Z, cat, idx, label, xy, yaw, scale=sc, friction=friction)

    def g_entry(cat, idx, label, xy, yaw):
        return _make_geometry_entry(BASE_TABLE_Z, cat, idx, label, xy, yaw)

    obj_meta = {
        "paints_pool": list(paints),
        "scale": scale,
        "friction": friction,
        "n_distractors": n_dist,
        "minimal_pair": minimal_pair,
    }

    if task == "g1d_push_block_to_zone":
        z_x = (-0.02, 0.02) if s_lv == 0 else ((-0.05, 0.05) if s_lv <= 2 else (-0.04, 0.04))
        p_dist = (0.10, 0.12) if s_lv == 0 else ((0.09, 0.15) if s_lv <= 2 else (0.11, 0.15))
        layout = bi.push_to_zone(
            rng,
            r_entry,
            g_entry,
            paints=paints,
            n_distractors=n_dist,
            zone_x=z_x,
            push_dist=p_dist,
            yaw_jitter=yaw_jitter,
            distractor_rng=distractor_rng,
            minimal_pair=minimal_pair,
        )
        return layout, obj_meta

    if task == "g1d_build_block_tower":
        n_layers = 3 if (o_lv <= 1 and s_lv <= 1) else rng.choice((3, 4))
        rigid = bi.build_tower(
            rng,
            r_entry,
            n_layers=n_layers,
            paints=paints,
            n_distractors=n_dist,
            side_x=side_x,
            scatter_y=scatter_y,
            yaw_jitter=yaw_jitter,
            distractor_rng=distractor_rng,
            minimal_pair=minimal_pair,
        )
        obj_meta["n_layers"] = n_layers
        return {"Rigid": rigid}, obj_meta

    if task == "g1d_copy_block_row_by_card":
        split = "eval" if o_lv == 3 else "train"
        indices = bi.EVAL_ROW_INDICES if split == "eval" else bi.TRAIN_ROW_INDICES
        pat_idx = rng.choice(indices)
        rigid = bi.copy_row_by_card(
            rng,
            r_entry,
            pattern_idx=pat_idx,
            split=split,
            n_distractors=n_dist,
            distractor_paints=paints,
            side_x=side_x,
            scatter_y=scatter_y,
            yaw_jitter=yaw_jitter,
            distractor_rng=distractor_rng,
            minimal_pair=minimal_pair,
        )
        obj_meta["row_pattern_idx"] = int(pat_idx)
        obj_meta["row_pattern_name"] = bi.ROW_PATTERNS[pat_idx]["name"]
        return {"Rigid": rigid}, obj_meta

    if task == "g1d_assemble_block_arch":
        rigid = bi.assemble_arch(
            rng,
            r_entry,
            paints=paints,
            n_distractors=n_dist,
            side_x=side_x,
            scatter_y=scatter_y,
            yaw_jitter=yaw_jitter,
            distractor_rng=distractor_rng,
            minimal_pair=minimal_pair,
        )
        return {"Rigid": rigid}, obj_meta

    if task in ba.LAYOUTS:
        # Existing 6 atomic block tasks: remap paints at OOD L3 while preserving distinct (cat, paint) identities
        rigid = ba.LAYOUTS[task](rng, r_entry)
        if o_lv == 3:
            blocks_list = [e for cat, es in sorted(rigid.items()) if cat.startswith("wood_block_") for e in es]
            used_pairs: set[tuple[str, int]] = set()
            alt_shapes = list(ba.SHAPES)
            for idx_i, e in enumerate(blocks_list):
                cat = e["category"]
                chosen_p = next((p for p in paints if (cat, p) not in used_pairs), None)
                if chosen_p is None:
                    # >3 blocks of identical shape with 3 OOD paints: switch this distractor's shape to stay unique
                    for alt_c in alt_shapes:
                        cand_p = next((p for p in paints if (alt_c, p) not in used_pairs), None)
                        if cand_p is not None:
                            rigid[cat].remove(e)
                            if not rigid[cat]:
                                del rigid[cat]
                            e["category"] = alt_c
                            sz = _fallback_size(alt_c)
                            e["physics"]["size"] = [round(v * scale, 6) for v in sz]
                            e["default_pos"][2] = round(BASE_TABLE_Z + sz[2] * scale / 2.0 + 1e-3, 5)
                            rigid.setdefault(alt_c, []).append(e)
                            cat, chosen_p = alt_c, cand_p
                            break
                    else:
                        chosen_p = paints[idx_i % len(paints)]
                e["category_idx"] = chosen_p
                used_pairs.add((cat, chosen_p))
        return {"Rigid": rigid}, obj_meta

    if task in ("g1d_sort_blocks_by_color", "g1d_sort_blocks_by_shape"):
        by = "color" if task.endswith("color") else "shape"
        classes = rng.sample(bs.COLORS if by == "color" else bs.SHAPES, 2)
        rigid = {bs.BOX[0]: [], "block_sort_card": []}
        for box, key in enumerate(classes):
            rigid[bs.BOX[0]].append(r_entry(bs.BOX[0], bs.BOX[1], f"box_{box}", bs.box_xy(box), 0.0))
            rigid["block_sort_card"].append(
                r_entry("block_sort_card", bs.card_index(by, key), f"card_{box}", bs.card_xy(box), 0.0)
            )
        specs = []
        for box, key in enumerate(classes):
            for k in range(bs.PER_CLASS):
                cat = rng.choice(bs.SHAPES) if by == "color" else key
                paint = bs.PAINTS.index(key) if by == "color" else rng.choice(list(paints))
                # Match block_sorting.ACROSS=1: place one block of each class on the opposite side of its tray
                side = bs.side(box) if k < bs.PER_CLASS - bs.ACROSS else -bs.side(box)
                specs.append((cat, paint, f"block_{box * bs.PER_CLASS + k}", side))
        blk_rigid = bi._place_rigid_blocks(
            rng,
            r_entry,
            specs,
            taken=[(bs.box_xy(0), 0.07), (bs.box_xy(1), 0.07)],
            side_x=side_x,
            scatter_y=scatter_y,
            yaw_jitter=yaw_jitter,
        )
        for c, es in blk_rigid.items():
            rigid.setdefault(c, []).extend(es)
        return {"Rigid": rigid}, obj_meta

    if task == "g1d_build_block_pattern":
        # Strictly disjoint train painted patterns (3..6, paints in {1,2,4,5} subset TRAIN_PAINTS)
        # vs held-out L3 natural-wood patterns (0,1,2,8, paint {0} subset EVAL_OOD_PAINTS), preserving exact card paints
        pat_indices = (0, 1, 2, 8) if o_lv == 3 else (3, 4, 5, 6)
        pat_idx = rng.choice(pat_indices)
        pat = bp.PATTERNS[pat_idx]
        p_paints = bp.paints(pat)
        rigid = {"block_pattern_card": [r_entry("block_pattern_card", pat_idx, "card", bp.CARD_XY, 0.0)]}
        specs = []
        for i, ((cat, px, _), pnt) in enumerate(zip(pat["pieces"], p_paints)):
            side = -1 if px < 0 else (1 if px > 0 else (-1 if i % 2 == 0 else 1))
            specs.append((cat, int(pnt), f"block_{i}", side))
        # Large 4-8 piece patterns (e.g. bridge, big_house) need full lateral scatter room
        pat_side_x = (min(side_x[0], 0.12), max(side_x[1], 0.25))
        pat_scatter_y = (min(scatter_y[0], -0.54), max(scatter_y[1], -0.34))
        blk_rigid = bi._place_rigid_blocks(
            rng,
            r_entry,
            specs,
            taken=[(bp.CARD_XY, 0.070), (bp.BUILD_XY, 0.065)],
            side_x=pat_side_x,
            scatter_y=pat_scatter_y,
            flat_y=(-0.52, -0.35),
            yaw_jitter=yaw_jitter,
        )
        for c, es in blk_rigid.items():
            rigid.setdefault(c, []).extend(es)
        obj_meta["pattern_idx"] = int(pat_idx)
        obj_meta["pattern_name"] = pat["name"]
        return {"Rigid": rigid}, obj_meta

    raise ValueError(f"Unsupported block task: {task}")


def make_layout(
    task: str,
    levels: dict[str, int],
    *,
    rng_seed: str,
    set_name: str,
    scene_ctx: dict,
    lang: str = "en",
    lang_mode: str = "both",
    frontier: bool = False,
    frontier_axes: set[str] | list[str] | tuple[str, ...] | None = None,
    counterfactual_of: str | None = None,
    anchor_seed: str | None = None,
) -> dict:
    """Construct one complete 5D x 4L layout with full auditable provenance."""
    f_axes = set(frontier_axes) if frontier_axes else (set(DIMS) if frontier else set())
    # For matched-counterfactual diagnostics, base target placement uses `anchor_seed` when spatial & object are L0,
    # while distractors always draw from an independent RNG so target poses stay bit-identical to G0.
    obj_rng = (
        random.Random(anchor_seed)
        if (anchor_seed and levels["spatial"] == 0 and levels["object"] == 0)
        else random.Random(f"{rng_seed}/obj")
    )
    dist_rng = random.Random(f"{rng_seed}/dist")
    vis_rng = random.Random(f"{rng_seed}/vis")
    sp_rng = random.Random(f"{rng_seed}/sp")
    cam_rng = random.Random(f"{rng_seed}/cam")
    lang_rng = random.Random(f"{rng_seed}/lang")

    layout, obj_meta = _build_task_objects(
        task,
        obj_rng,
        levels,
        lang_mode=lang_mode,
        frontier_obj="object" in f_axes,
        frontier_spatial="spatial" in f_axes,
        distractor_rng=dist_rng,
    )
    vis_meta = _apply_visual(layout, vis_rng, levels["visual"], scene_ctx, frontier="visual" in f_axes)
    sp_meta = _apply_spatial_base_and_lift(layout, sp_rng, levels["spatial"], scene_ctx, frontier="spatial" in f_axes)
    cam_meta = _apply_camera(layout, cam_rng, levels["camera"], frontier="camera" in f_axes)
    instr, lang_meta = _build_instruction(task, layout, lang_rng, levels["language"], lang=lang, lang_mode=lang_mode)

    # Record actual block paints present in the layout for automated OOD disjointness auditing
    actual_paints = sorted(
        {
            int(e["category_idx"])
            for es in (layout.get("Rigid") or {}).values()
            for e in es
            if e["category"].startswith("wood_block_")
        }
    )

    layout["Instruction"] = instr
    layout["Generalization"] = {
        "task": task,
        "set": set_name,
        "levels": {d: int(levels[d]) for d in DIMS},
        "counterfactual_of": counterfactual_of,
        "frontier": bool(frontier or f_axes),
        "frontier_axes": sorted(f_axes),
        "spatial": sp_meta,
        "visual": vis_meta,
        "object": {**obj_meta, "actual_paints": actual_paints},
        "camera": cam_meta,
        "language": lang_meta,
    }
    return layout


def check_stratum(stratum: dict) -> list[str]:
    """Validate an RSI recipe stratum: strictly enforces L0-L2 training boundaries (ZERO L3 leakage)."""
    problems = []
    unknown = set(stratum) - RECIPE_ALLOWED_KEYS
    if unknown:
        problems.append(f"unknown keys: {sorted(unknown)}")
    task = stratum.get("task")
    if task not in ALL_TASKS:
        problems.append(f"invalid task: {task!r}")
    target = stratum.get("target")
    if not isinstance(target, int) or target <= 0:
        problems.append(f"target must be positive int, got {target!r}")
    levels = stratum.get("levels")
    if levels is not None:
        if not isinstance(levels, dict):
            problems.append("levels must be a dict")
        else:
            for d, lv in levels.items():
                if d not in DIMS:
                    problems.append(f"unknown dim {d!r}")
                elif not isinstance(lv, int) or not (0 <= lv <= 2):
                    problems.append(f"L3 leakage or invalid level for {d}: {lv!r} (must be 0..2)")
    lw = stratum.get("level_weights")
    if lw is not None:
        if not isinstance(lw, dict):
            problems.append("level_weights must be a dict")
        else:
            for d, ws in lw.items():
                if d not in DIMS:
                    problems.append(f"unknown dim {d!r} in level_weights")
                elif not isinstance(ws, (list, tuple)) or len(ws) != 3 or any(w < 0 for w in ws) or sum(ws) <= 0:
                    problems.append(f"level_weights[{d}] must be 3 non-negative weights (L0,L1,L2), got {ws!r}")
    fa = stratum.get("frontier_axes")
    if fa is not None:
        if not isinstance(fa, (list, tuple)) or any(d not in DIMS for d in fa):
            problems.append(f"frontier_axes must be a list of valid dims, got {fa!r}")
    return problems


def check_ood_disjointness(train_layouts: list[dict], eval_layouts: list[dict]) -> dict:
    """Automated programmatic audit guaranteeing ZERO train/L3-OOD leakage, ZERO company textures,
    and runtime schema validity (`Light`, `Camera`, `Imaging`)."""
    violations: list[str] = []

    train_scenes: set[str] = set()
    l3_scenes: set[str] = set()
    train_mats: dict[str, set[str]] = {r: set() for r in appearance.ROLES}
    l3_mats: dict[str, set[str]] = {r: set() for r in appearance.ROLES}
    train_paints: set[int] = set()
    l3_paints: set[int] = set()
    train_row_ids: set[int] = set()
    l3_row_ids: set[int] = set()
    train_pat_ids: set[int] = set()
    l3_pat_ids: set[int] = set()
    train_tids: set[str] = set()
    l3_lex_tids: set[str] = set()
    train_scales: list[float] = []
    l3_scales: list[float] = []
    train_hashes: set[str] = set()
    eval_hashes: set[str] = set()

    clean_lib = {m["id"]: m for m in json.loads(appearance.LIBRARY.read_text(encoding="utf-8"))}

    def _layout_hash(lay: dict) -> str:
        core = {k: lay[k] for k in ("Rigid", "Geometry", "Room", "Instruction") if k in lay}
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()

    def _check_runtime_schema(tag: str, lay: dict) -> None:
        if "Lights" in lay:
            violations.append(f"{tag} uses invalid key 'Lights' (must be 'Light' dict for SceneManager)")
        if "Light" in lay and not isinstance(lay["Light"], dict):
            violations.append(f"{tag} 'Light' must be a dict")
        if "Camera" in lay:
            for cname, coff in lay["Camera"].items():
                if not isinstance(coff, dict) or "pos" not in coff or "ori" not in coff:
                    violations.append(f"{tag} Camera[{cname}] must contain 'pos' and 'ori'")
        if "Imaging" in lay:
            im = lay["Imaging"]
            if "noise_std" in im or "blur_sigma" in im:
                violations.append(f"{tag} Imaging uses deprecated keys (must use 'noise'/'blur')")

    for idx, lay in enumerate(train_layouts):
        _check_runtime_schema(f"train[{idx}]", lay)
        gen = lay.get("Generalization") or {}
        lvls = gen.get("levels") or {}
        for d in DIMS:
            if int(lvls.get(d, 0)) > 2:
                violations.append(f"train[{idx}] has level {d}=L{lvls[d]} > L2")
        vis = gen.get("visual") or {}
        if vis.get("scene"):
            train_scenes.add(vis["scene"])
        for role, mid in (vis.get("materials") or {}).items():
            if clean_lib.get(mid, {}).get("category") == "scene":
                violations.append(f"train[{idx}] uses company scene texture {mid}")
            train_mats.setdefault(role, set()).add(mid)
        obj = gen.get("object") or {}
        train_paints.update(obj.get("actual_paints") or [])
        if "row_pattern_idx" in obj:
            train_row_ids.add(int(obj["row_pattern_idx"]))
        if "pattern_idx" in obj:
            train_pat_ids.add(int(obj["pattern_idx"]))
        if "scale" in obj:
            train_scales.append(float(obj["scale"]))
        lang_info = gen.get("language") or {}
        if lang_info.get("template_id"):
            train_tids.add(lang_info["template_id"])
        train_hashes.add(_layout_hash(lay))

    for idx, lay in enumerate(eval_layouts):
        _check_runtime_schema(f"eval[{idx}]", lay)
        gen = lay.get("Generalization") or {}
        lvls = gen.get("levels") or {}
        vis = gen.get("visual") or {}
        for role, mid in (vis.get("materials") or {}).items():
            if clean_lib.get(mid, {}).get("category") == "scene":
                violations.append(f"eval[{idx}] uses company scene texture {mid}")
            if int(lvls.get("visual", 0)) == 3:
                l3_mats.setdefault(role, set()).add(mid)
        if int(lvls.get("visual", 0)) == 3 and vis.get("scene"):
            l3_scenes.add(vis["scene"])
        obj = gen.get("object") or {}
        if int(lvls.get("object", 0)) == 3:
            # g1d_sort_blocks_by_color is constrained to the 5 printed swatch cards (bs.COLORS -> {1,2,4,5,7});
            # its L3 object OOD is enforced via strictly disjoint scale & friction bands (checked below).
            if gen.get("task") != "g1d_sort_blocks_by_color":
                l3_paints.update(obj.get("actual_paints") or [])
            if "row_pattern_idx" in obj:
                l3_row_ids.add(int(obj["row_pattern_idx"]))
            if "pattern_idx" in obj:
                l3_pat_ids.add(int(obj["pattern_idx"]))
            if "scale" in obj and gen.get("task") != "g1d_build_block_pattern":
                l3_scales.append(float(obj["scale"]))
        lang_info = gen.get("language") or {}
        if int(lvls.get("language", 0)) == 3 and lang_info.get("language_mode") != "ref":
            if lang_info.get("template_id"):
                l3_lex_tids.add(lang_info["template_id"])
        eval_hashes.add(_layout_hash(lay))

    if train_scenes & l3_scenes:
        violations.append(f"scene overlap train vs L3: {sorted(train_scenes & l3_scenes)}")
    for role in appearance.ROLES:
        ov = train_mats[role] & l3_mats[role]
        if ov:
            violations.append(f"material overlap ({role}) train vs L3: {sorted(ov)}")
    if train_paints & l3_paints:
        violations.append(f"paint overlap train vs L3: {sorted(train_paints & l3_paints)}")
    if train_row_ids & l3_row_ids:
        violations.append(f"row_pattern_idx overlap train vs L3: {sorted(train_row_ids & l3_row_ids)}")
    if train_pat_ids & l3_pat_ids:
        violations.append(f"pattern_idx overlap train vs L3: {sorted(train_pat_ids & l3_pat_ids)}")
    if train_tids & l3_lex_tids:
        violations.append(f"language template overlap train vs L3: {sorted(train_tids & l3_lex_tids)}")
    if l3_scales:
        bad_scales = [s for s in l3_scales if OBJECT_SCALE_L2[0] <= s <= OBJECT_SCALE_L2[1]]
        if bad_scales:
            violations.append(f"L3 scale inside L2 range {OBJECT_SCALE_L2}: {bad_scales[:5]}")
    if train_hashes & eval_hashes:
        violations.append(f"exact layout hash collision between train and eval: {len(train_hashes & eval_hashes)}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "summary": {
            "train_count": len(train_layouts),
            "eval_count": len(eval_layouts),
            "train_scenes": sorted(train_scenes),
            "l3_scenes": sorted(l3_scenes),
            "train_paints": sorted(train_paints),
            "l3_paints": sorted(l3_paints),
            "train_templates": len(train_tids),
            "l3_templates": len(l3_lex_tids),
        },
    }


def generate_train(
    tasks: list[str],
    count_per_task: int,
    seed: int,
    *,
    lang: str = "en",
    mix: tuple[float, float, float] = TRAIN_MIX,
    frontier: bool = False,
) -> list[tuple[str, str, dict]]:
    """Return `[(scene_cfg, filename, layout_dict)]` for train or frontier mode (strictly L0-L2)."""
    scene_ctx = _load_scene_context()
    out = []
    mode_tag = "frontier" if frontier else "train"
    for task in tasks:
        for i in range(count_per_task):
            lrng = random.Random(f"{mode_tag}/{task}/{seed}/{i}/levels")
            if frontier:
                levels = {d: 2 for d in DIMS}
            else:
                levels = {d: lrng.choices((0, 1, 2), weights=mix, k=1)[0] for d in DIMS}
            lay = make_layout(
                task,
                levels,
                rng_seed=f"{mode_tag}/{task}/{seed}/{i}",
                set_name=mode_tag,
                scene_ctx=scene_ctx,
                lang=lang,
                frontier=frontier,
            )
            out.append((lay["Generalization"]["visual"]["scene_cfg"], f"{task}_{i}.json", lay))
    return out


def generate_bench(
    tasks: list[str],
    seed: int,
    *,
    lang: str = "en",
    bench_counts: dict[str, int] | None = None,
    diag_count: int = DIAG_COUNT,
    shadow: bool = False,
) -> tuple[list[tuple[str, str, dict]], dict]:
    """Generate matched-counterfactual hierarchical benchmark (`G0-G3` + single-axis diagnostics)
    or frozen shadow validation set (`shadow=True`)."""
    scene_ctx = _load_scene_context()
    counts = dict(BENCH_COUNTS if bench_counts is None else bench_counts)
    ns = "shadow" if shadow else "bench"
    out = []
    sets_meta = {}
    subsets = []

    for task in tasks:
        seq = 0
        g0_anchor_seeds = []
        # 1. Graded G0..G3 sets (scored)
        for g_name in ("G0", "G1", "G2", "G3"):
            lv = int(g_name[1])
            n = int(counts.get(g_name, 0))
            sub_id = f"shadow_{g_name}" if shadow else g_name
            for k in range(n):
                rseed = f"{ns}/{task}/{seed}/{g_name}/{k}"
                if g_name == "G0":
                    g0_anchor_seeds.append(f"{rseed}/obj")
                lay = make_layout(
                    task,
                    {d: lv for d in DIMS},
                    rng_seed=rseed,
                    set_name=sub_id,
                    scene_ctx=scene_ctx,
                    lang=lang,
                )
                fname = f"{task}_{seq}.json"
                out.append((lay["Generalization"]["visual"]["scene_cfg"], fname, lay))
                sets_meta[f"{task}:{fname}"] = {"set": sub_id, "levels": lay["Generalization"]["levels"]}
                seq += 1
            if n > 0 and not any(s["id"] == sub_id for s in subsets):
                subsets.append({"id": sub_id, "scored": not shadow, "level": g_name})

        # 2. Matched-counterfactual single-axis diagnostics (bench only, unscored)
        if not shadow and diag_count > 0:
            n_anchors = max(1, len(g0_anchor_seeds))
            for diag_ax in DIAG_AXES:
                sub_id = f"diag_{diag_ax}"
                if not any(s["id"] == sub_id for s in subsets):
                    subsets.append({"id": sub_id, "scored": False, "axis": diag_ax})
                for lv in (1, 2, 3):
                    for k in range(diag_count):
                        anchor_idx = k % n_anchors
                        anchor_seed = g0_anchor_seeds[anchor_idx] if g0_anchor_seeds else None
                        levels = {d: 0 for d in DIMS}
                        if diag_ax in ("language_lex", "language_ref"):
                            levels["language"] = lv
                            lmode = "lex" if diag_ax == "language_lex" else "ref"
                        else:
                            levels[diag_ax] = lv
                            lmode = "both"
                        lay = make_layout(
                            task,
                            levels,
                            rng_seed=f"{ns}/{task}/{seed}/{sub_id}_L{lv}/{k}",
                            set_name=f"{sub_id}_L{lv}",
                            scene_ctx=scene_ctx,
                            lang=lang,
                            lang_mode=lmode,
                            counterfactual_of=f"G0:{anchor_idx}",
                            anchor_seed=anchor_seed,
                        )
                        fname = f"{task}_{seq}.json"
                        out.append((lay["Generalization"]["visual"]["scene_cfg"], fname, lay))
                        sets_meta[f"{task}:{fname}"] = {
                            "set": f"{sub_id}_L{lv}",
                            "subset": sub_id,
                            "counterfactual_of": f"G0:{anchor_idx}",
                            "levels": lay["Generalization"]["levels"],
                        }
                        seq += 1

    manifest = {
        "mode": ns,
        "seed": seed,
        "tasks": list(tasks),
        "subsets": subsets,
        "generalization": {d: {"max": 3} for d in DIMS},
        "total_layouts": len(out),
        "layouts": sets_meta,
    }
    return out, manifest


def generate_from_recipe(recipe: dict, seed: int) -> tuple[list[tuple[str, str, dict]], dict]:
    """Generate targeted RSI training layouts from a validated recipe JSON (strictly L0-L2)."""
    strata = recipe.get("strata")
    if not isinstance(strata, list) or not strata:
        raise ValueError("recipe must contain a non-empty 'strata' list")
    all_problems = []
    for idx, st in enumerate(strata):
        probs = check_stratum(st)
        if probs:
            all_problems.append(f"stratum[{idx}] ({st.get('name', '?')}): {'; '.join(probs)}")
    if all_problems:
        raise ValueError("Invalid RSI recipe (possible L3 leakage):\n" + "\n".join(all_problems))

    scene_ctx = _load_scene_context()
    out = []
    per_stratum = []
    counters: dict[str, int] = {}

    for s_idx, st in enumerate(strata):
        task = st["task"]
        target = int(st["target"])
        frontier = bool(st.get("frontier", False))
        frontier_axes = st.get("frontier_axes")
        lang = st.get("lang", recipe.get("lang", "en"))
        s_seed = seed + int(st.get("seed_offset", s_idx * 1000))
        name = st.get("name") or f"stratum_{s_idx}"
        for k in range(target):
            lrng = random.Random(f"recipe/{name}/{task}/{s_seed}/{k}/levels")
            if st.get("levels"):
                levels = {d: int(st["levels"].get(d, 0)) for d in DIMS}
            elif st.get("level_weights"):
                levels = {
                    d: lrng.choices((0, 1, 2), weights=st["level_weights"].get(d, TRAIN_MIX), k=1)[0] for d in DIMS
                }
            else:
                levels = {d: 2 if frontier else lrng.choices((0, 1, 2), weights=TRAIN_MIX, k=1)[0] for d in DIMS}
            lay = make_layout(
                task,
                levels,
                rng_seed=f"recipe/{name}/{task}/{s_seed}/{k}",
                set_name=f"recipe:{name}",
                scene_ctx=scene_ctx,
                lang=lang,
                frontier=frontier,
                frontier_axes=frontier_axes,
            )
            seq = counters.get(task, 0)
            counters[task] = seq + 1
            out.append((lay["Generalization"]["visual"]["scene_cfg"], f"{task}_{seq}.json", lay))
        per_stratum.append({"name": name, "task": task, "target": target, "frontier": frontier})

    return out, {"mode": "recipe", "seed": seed, "strata": per_stratum, "total_layouts": len(out)}


def _write_layouts(
    out_dir: Path,
    seed: int,
    items: list[tuple[str, str, dict]],
    *,
    split: str | None = None,
    manifest: dict | None = None,
) -> None:
    by_scene: dict[str, list[tuple[str, dict]]] = {}
    for sc, fname, lay in items:
        by_scene.setdefault(sc, []).append((fname, lay))
    for sc, pairs in by_scene.items():
        folder = out_dir / "Eval_Layout" / "RoboDojo" / sc / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        for fname, lay in pairs:
            (folder / fname).write_text(json.dumps(lay, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if split:
            (folder / "split.json").write_text(
                json.dumps({"split": split, "seed": seed}, indent=2) + "\n", encoding="utf-8"
            )
    if manifest is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"manifest_seed{seed}.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "bench", "shadow", "recipe", "frontier"))
    parser.add_argument("--tasks", nargs="+", default=list(bi.TASKS), choices=list(ALL_TASKS))
    parser.add_argument("--out", type=Path, required=True, help="output root directory (Assets/ or scratch dir)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=50, help="layouts per task (train / frontier)")
    parser.add_argument("--diag-count", type=int, default=DIAG_COUNT, help="layouts per (diag_axis, level) in bench")
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    parser.add_argument("--recipe", type=Path, help="RSI recipe JSON (required for recipe mode)")
    args = parser.parse_args()

    if args.mode in ("train", "frontier"):
        items = generate_train(args.tasks, args.count, args.seed, lang=args.lang, frontier=(args.mode == "frontier"))
        _write_layouts(args.out, args.seed, items, split="train")
        print(f"wrote {len(items)} {args.mode} layouts under {args.out} (seed {args.seed})")
    elif args.mode in ("bench", "shadow"):
        items, manifest = generate_bench(
            args.tasks, args.seed, lang=args.lang, diag_count=args.diag_count, shadow=(args.mode == "shadow")
        )
        _write_layouts(args.out, args.seed, items, manifest=manifest)
        print(f"wrote {len(items)} {args.mode} layouts under {args.out} (seed {args.seed})")
    elif args.mode == "recipe":
        if not args.recipe:
            parser.error("--recipe is required for recipe mode")
        recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
        items, manifest = generate_from_recipe(recipe, args.seed)
        _write_layouts(args.out, args.seed, items, split="train", manifest=manifest)
        print(f"wrote {len(items)} recipe layouts under {args.out} (seed {args.seed})")


if __name__ == "__main__":
    main()
