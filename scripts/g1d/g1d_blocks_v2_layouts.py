#!/usr/bin/env python3
"""g1d_blocks@v2.0 (seed 2200-2299) stress benchmark generator & dual-loop firewall auditor.

Loop B (independent evaluation evolution & audit) implementation following
`g1d_blocks_v2_eval_evolution_spec.md` (zero-modeling v2.0 scope):

- Strict seed namespace lock:
    train / recipe / frontier : 1000-1999, 2100-2199, 3000+ (never 2000-2099, 2200-2299, 2900-2999)
    g1d_blocks@v1 (anchor)    : 2000-2099 (primary 2000)
    g1d_blocks@v2 (stress)    : 2200-2299 (primary 2200)
    g1d_blocks@v1_shadow      : 2900-2999 (primary 2900)
- Full difficulty gradient across all 13 G1-D block tasks (default 975 layouts = 845 scored + 130 recovery):
    G0 (optional, default 0) -> G1_stress (10) -> G2_stress (10)
    -> G2.5a (20: 2 axes L3 + 3 axes L2-frontier, 5 high-value pairs)
    -> G2.5b (15: 3 axes L3 + 2 axes L2-frontier, 3 core triplets)
    -> G3_stress (10: all 5 axes L3)
    + recovery (10 unscored: initial-state misplaced blocker clearance)
- Zero-modeling v2.0 stress upgrades using native engine schemas:
    Visual/Clutter : 3-6 dense distractors + dual minimal-pair + close-proximity clutter +
                     cross-shape non-task blocks + 50% stainless/ceramic reflective tabletop +
                     low-elevation oblique Rect/Disk hard lights (2700K-8500K)
    Object/Physics : bimodal mass spectrum (0.015-0.022 vs 0.085-0.140 kg), eccentric center_of_mass
                     on elongated blocks, polarized friction ([0.18,0.28] vs [0.92,1.15]),
                     per-axis +-5% non-uniform micro-scaling
    Language       : strictly disjoint V2_EVAL_TEMPLATES with relative spatial grounding (twin
                     same-color/same-shape disambiguation), negation constraints, multi-clause
                     reversed ordering, and L3 code-switching / distractor clauses
    Camera         : asymmetric single-wrist extrinsic drift + head perturbation, single-view
                     targeted imaging degradation via `Imaging.cameras`
    Spatial        : cross-midline handover layouts, tight-clearance tall cylinder corridors,
                     safe upward table lift (+3.5..+6.0 cm) coupled with base yaw/shift
- Automated `check_firewall_audit()` + CLI verifying all 5 firewall invariants.

Usage:
    python scripts/g1d/g1d_blocks_v2_layouts.py generate --out /tmp/eval_private/v2 --seed 2200
    python scripts/g1d/g1d_blocks_v2_layouts.py audit --train-dir /tmp/t --v1-dir /tmp/v1 --v2-dir /tmp/v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.g1d import g1d_blocks_layouts as v1  # noqa: E402
from scripts.objects import block_atomic as ba, block_intermediate as bi  # noqa: E402
from scripts.scenes import appearance  # noqa: E402

# ------------------------------------------------------------------ Seed Domain Registry (Layer 1 Firewall)
SEED_DOMAINS: dict[str, dict[str, Any]] = {
    "train": {
        "loop": "A",
        "split": "train",
        "allowed_ranges": ((1000, 1999), (2100, 2199), (3000, None)),
        "forbidden_ranges": ((2000, 2099), (2200, 2299), (2900, 2999)),
    },
    "eval_anchor": {
        "loop": "B",
        "split": "eval_anchor",
        "allowed_ranges": ((2000, 2099),),
    },
    "eval_v2_private": {
        "loop": "B",
        "split": "eval_v2_private",
        "allowed_ranges": ((2200, 2299),),
    },
    "eval_shadow_private": {
        "loop": "B",
        "split": "eval_shadow_private",
        "allowed_ranges": ((2900, 2999),),
    },
}

MODE_TO_DOMAIN = {
    "train": "train",
    "recipe": "train",
    "frontier": "train",
    "bench": "eval_anchor",
    "v1": "eval_anchor",
    "eval_anchor": "eval_anchor",
    "bench_v2": "eval_v2_private",
    "v2": "eval_v2_private",
    "eval_v2_private": "eval_v2_private",
    "shadow": "eval_shadow_private",
    "v1_shadow": "eval_shadow_private",
    "eval_shadow_private": "eval_shadow_private",
}

V2_SEED_MIN = 2200
V2_SEED_MAX = 2299

# ------------------------------------------------------------------ v2.0 Gradient & Coupling Definitions
V2_BENCH_COUNTS: dict[str, int] = {
    "G0": 0,
    "G1_stress": 10,
    "G2_stress": 10,
    "G2.5a": 20,
    "G2.5b": 15,
    "G3_stress": 10,
    "recovery": 10,
}

G25A_PAIRS: tuple[tuple[str, str], ...] = (
    ("visual", "camera"),
    ("visual", "object"),
    ("object", "spatial"),
    ("camera", "spatial"),
    ("language", "visual"),
)

G25B_TRIPLETS: tuple[tuple[str, str, str], ...] = (
    ("visual", "camera", "spatial"),
    ("object", "spatial", "language"),
    ("visual", "object", "language"),
)

# ------------------------------------------------------------------ v2.0 Zero-Modeling Stress Envelopes
V2_REFLECTIVE_TABLETOPS = ("mdl/material_0473", "mdl/material_0088")  # stainless, smooth_ceramic
V2_NON_TASK_CLUTTER_SHAPES = ("wood_block_arch", "wood_block_prism", "wood_block_plank")
V2_ELONGATED_SHAPES = (
    "wood_block_plank",
    "wood_block_short_plank",
    "wood_block_cuboid",
    "wood_block_cylinder",
)

V2_MASS_G1 = (0.025, 0.050)
V2_MASS_BIMODAL = ((0.015, 0.022), (0.085, 0.140))
V2_COM_FRAC = (0.22, 0.30)
V2_FRICTION_L3 = ((0.18, 0.28), (0.92, 1.15))  # strictly disjoint from v1.OBJECT_FRICTION_L2=(0.45, 0.75)

V2_SPATIAL_BASE_L3 = {
    "lateral": (0.040, 0.065),
    "distance": (0.035, 0.050),
    "yaw": (6.0, 11.0),
    "table_dz": (0.035, 0.060),  # strictly upward -> [0.785, 0.810] m
}
MIN_REACHABLE_TABLE_Z = 0.720

V2_CAMERA_EXTRINSIC_L2 = {
    "head": ((0.004, 0.012), (0.8, 2.5)),
    "wrist": ((0.008, 0.014), (2.5, 5.0)),
}
V2_CAMERA_EXTRINSIC_L3 = {
    "head": ((0.012, 0.024), (2.5, 5.5)),
    "wrist": ((0.008, 0.014), (2.5, 5.0)),
}

# ------------------------------------------------------------------ Strictly Disjoint V2_EVAL_TEMPLATES
# Every template ID starts with `v2_` and is asserted 100% disjoint from TRAIN_TEMPLATE_IDS and EVAL_TEMPLATE_IDS.
V2_EVAL_TEMPLATES: dict[str, dict[str, list[tuple[str, str, str]]]] = {
    "g1d_place_block_on_mark": {
        "relative": [
            (
                "v2_mark_rel_a",
                "Put the {target_en} {rel_en} onto the red mark.",
                "把{rel_zh}那块{target_zh}放到红点标记上。",
            ),
            (
                "v2_mark_rel_b",
                "Among the identical pieces, transfer the {target_en} {rel_en} squarely onto the red dot.",
                "在相同积木中，将{rel_zh}{target_zh}稳稳移到红色圆点上。",
            ),
        ],
        "negation": [
            (
                "v2_mark_neg_a",
                "Place the {color_en} block that is NOT a {neg_shape_en} onto the red mark.",
                "不要拿{neg_shape_zh}，把另一块{color_zh}积木放到红点上。",
            ),
            (
                "v2_mark_neg_b",
                "Ignoring any {neg_shape_en}, set the remaining {color_en} piece down on the crimson dot.",
                "避开{neg_shape_zh}，将剩下的{color_zh}积木放稳在红色圆点处。",
            ),
        ],
        "standard": [
            (
                "v2_mark_std_a",
                "Amid the cluttered workspace, locate the {target_en} and seat it cleanly on the red circular mark.",
                "在杂乱桌面中找到{target_zh}，并将其端正放到红色圆形标记上。",
            ),
            (
                "v2_mark_std_b",
                "Carefully clear nearby obstacles as you move the {target_en} onto the tabletop red spot.",
                "避开周边障碍块，把{target_zh}平稳移到桌面的红点位置。",
            ),
        ],
    },
    "g1d_pick_named_block": {
        "relative": [
            (
                "v2_pick_rel_a",
                "Pick up the {target_en} {rel_en} and lift it clear of the table.",
                "把{rel_zh}那块{target_zh}抓起来提离桌面。",
            ),
            (
                "v2_pick_rel_b",
                "Grasp only the {target_en} {rel_en}, leaving its twin untouched on the desk.",
                "只抓起{rel_zh}{target_zh}，另一块相同的积木留在桌上别动。",
            ),
        ],
        "negation": [
            (
                "v2_pick_neg_a",
                "Grasp the {color_en} block that is NOT a {neg_shape_en} and raise it above the table.",
                "不要碰{neg_shape_zh}，把另一块{color_zh}积木提起来。",
            ),
            (
                "v2_pick_neg_b",
                "Skip the {neg_shape_en} and hoist the other {color_en} wooden piece straight up.",
                "跳过{neg_shape_zh}，将另一块{color_zh}木块竖直抓起。",
            ),
        ],
        "standard": [
            (
                "v2_pick_std_a",
                "Through the dense clutter, isolate the {target_en} and lift it vertically off the tabletop.",
                "在密集干扰物中挑出{target_zh}并将其竖直提离桌面。",
            ),
            (
                "v2_pick_std_b",
                "Extract the {target_en} cleanly without toppling neighboring blocks.",
                "精准抓起{target_zh}，不要碰倒旁边紧邻的积木。",
            ),
        ],
    },
    "g1d_put_block_in_tray": {
        "relative": [
            (
                "v2_tray_rel_a",
                "Put the {target_en} {rel_en} into the wooden tray.",
                "把{rel_zh}那块{target_zh}放进木托盘里。",
            ),
            (
                "v2_tray_rel_b",
                "Drop the {target_en} {rel_en} inside the tray while leaving the other identical block outside.",
                "将{rel_zh}{target_zh}放进托盘内，另一块相同的留在盘外。",
            ),
        ],
        "negation": [
            (
                "v2_tray_neg_a",
                "Grasp the {color_en} block that is NOT a {neg_shape_en} and place it in the wooden tray.",
                "不要拿{neg_shape_zh}，把另一块{color_zh}积木放进木托盘里。",
            ),
            (
                "v2_tray_neg_b",
                "Leave the {neg_shape_en} on the table; deposit the other {color_en} block into the tray.",
                "把{neg_shape_zh}留在桌上，将另一块{color_zh}积木放入托盘中。",
            ),
        ],
        "standard": [
            (
                "v2_tray_std_a",
                "Navigate around nearby clutter to place the {target_en} neatly inside the wooden tray.",
                "绕开周边杂物，把{target_zh}平稳放进木质托盘里。",
            ),
            (
                "v2_tray_std_b",
                "Carry the {target_en} into the tray receptacle and open both fingers cleanly.",
                "将{target_zh}送入托盘收纳盒并干净松开夹爪。",
            ),
        ],
    },
    "g1d_push_block_to_zone": {
        "relative": [
            (
                "v2_push_rel_a",
                "Push the {target_en} {rel_en} into the target zone without lifting it.",
                "不要抬起，把{rel_zh}那块{target_zh}推到目标区域里。",
            ),
            (
                "v2_push_rel_b",
                "Keeping continuous table contact, slide the {target_en} {rel_en} into the marked square.",
                "保持贴桌滑动，将{rel_zh}{target_zh}推进方形目标区。",
            ),
        ],
        "negation": [
            (
                "v2_push_neg_a",
                "Without lifting, slide the {color_en} block that is NOT a {neg_shape_en} into the target square.",
                "不要推{neg_shape_zh}，贴桌把另一块{color_zh}积木推进目标方框。",
            ),
            (
                "v2_push_neg_b",
                "Leave the {neg_shape_en} still and glide the other {color_en} piece into the teal patch.",
                "保持{neg_shape_zh}不动，将另一块{color_zh}积木滑推入青色标记区。",
            ),
        ],
        "standard": [
            (
                "v2_push_std_a",
                "Steer the {target_en} across the cluttered tabletop into the square zone without picking it up.",
                "全程不离桌，绕开干扰块将{target_zh}稳步推入方形目标区。",
            ),
            (
                "v2_push_std_b",
                "Perform a flat non-prehensile push to settle the {target_en} centered inside the marked box.",
                "通过贴桌平推方式将{target_zh}送入标记方框中央。",
            ),
        ],
    },
    "g1d_stack_block_on_block": {
        "reversed": [
            (
                "v2_stack_rev_a",
                "Ensure the {base_en} supports the {top_en} directly on its upper face without tipping.",
                "让{base_zh}稳稳托住{top_zh}，把上方积木对准叠放并保持平衡。",
            ),
            (
                "v2_stack_rev_b",
                "Use the {base_en} as the stationary foundation and crown it cleanly with the {top_en}.",
                "以{base_zh}作为固定底座，在其顶面平稳架上{top_zh}。",
            ),
        ],
        "standard": [
            (
                "v2_stack_std_a",
                "Amid surrounding clutter, hoist the {top_en} and balance it squarely atop the {base_en}.",
                "在杂乱桌面中抓起{top_zh}，正对中心稳稳叠放到{base_zh}上。",
            ),
        ],
    },
    "g1d_rotate_block_parallel": {
        "standard": [
            (
                "v2_rot_std_a",
                "Ignore surrounding clutter and reorient the {target_en} "
                "so its long edge aligns parallel to the front rim.",
                "忽略周边杂物，在原地旋转{target_zh}使其长边与桌前沿平行。",
            ),
            (
                "v2_rot_std_b",
                "Grip the {target_en} carefully to compensate for weight balance, "
                "turning it flush with the horizontal desk edge.",
                "注意平衡握持{target_zh}，将其原地摆正至与桌边水平平行。",
            ),
        ],
    },
    "g1d_line_up_blocks": {
        "reversed": [
            (
                "v2_line_rev_a",
                "Working backward from the rightmost end to the leftmost slot, arrange {seq_rev_en} in a straight row.",
                "按从最右到最左的逆向次序，将{seq_rev_zh}排成一条直线。",
            ),
            (
                "v2_line_rev_b",
                "Place {last_en} on the far right, preceded leftward by the remaining pieces "
                "so right-to-left reads {seq_rev_en}.",
                "最右侧放{last_zh}，依次向左排列，使从右到左顺序为{seq_rev_zh}。",
            ),
        ],
        "standard": [
            (
                "v2_line_std_a",
                "Ignoring extra clutter pieces, align {seq_en} horizontally from left to right.",
                "无视多余干扰块，按从左到右的顺序把{seq_zh}排成水平一排。",
            ),
        ],
    },
    "g1d_sort_blocks_by_color": {
        "standard": [
            (
                "v2_scol_std_a",
                "Read the color cards behind the trays and sort every matching block "
                "into its corresponding bin, ignoring unmapped clutter.",
                "对照托盘后的颜色卡片将匹配积木分类入盘，其余干扰块留在盘外。",
            ),
            (
                "v2_scol_std_b",
                "Separate the painted blocks by hue into the left and right trays "
                "strictly as indicated by the reference swatches.",
                "严格按照参考色卡把对应颜色的积木分别归类进左右托盘。",
            ),
        ],
    },
    "g1d_sort_blocks_by_shape": {
        "standard": [
            (
                "v2_sshp_std_a",
                "Inspect the silhouette cards behind both trays and bin each matching geometric block "
                "while leaving clutter outside.",
                "观察托盘后的形状卡片，将几何形状匹配的积木归类入盘，不要放错干扰块。",
            ),
            (
                "v2_sshp_std_b",
                "Group the blocks into the two trays purely by shape icon, regardless of paint color or weight.",
                "无视颜色和重量差异，仅按形状卡片将对应积木分拣进两个托盘。",
            ),
        ],
    },
    "g1d_build_block_tower": {
        "reversed": [
            (
                "v2_tower_rev_a",
                "Crown the stack with the {last_en}, resting above {mid_rev_en}, "
                "which itself stands on the {first_en}.",
                "最顶层放{last_zh}，其下依次为{mid_rev_zh}，最底层以{first_zh}支撑搭成高塔。",
            ),
            (
                "v2_tower_rev_b",
                "Build a vertical column whose layers read from top down as {seq_rev_en}, ignoring all spare blocks.",
                "搭一座竖直积木塔，使其从顶到底的顺序为{seq_rev_zh}，不要动多余积木。",
            ),
        ],
        "standard": [
            (
                "v2_tower_std_a",
                "Erect a stable tower from bottom to top ({seq_en}) while avoiding the surrounding clutter blocks.",
                "避开周围干扰块，按从下到上顺序（{seq_zh}）稳稳搭起积木塔。",
            ),
        ],
    },
    "g1d_copy_block_row_by_card": {
        "standard": [
            (
                "v2_row_std_a",
                "Read the tabletop blueprint card and reproduce its left-to-right block lineup "
                "while ignoring all clutter pieces.",
                "观察桌面示意卡，精准复刻卡片从左到右的积木序列，忽略全部干扰物。",
            ),
            (
                "v2_row_std_b",
                "Select only the pieces matching the printed row card "
                "and align them left-to-right cleanly on the workspace.",
                "仅挑选与卡片匹配的积木，在桌面上从左往右整齐排成一排。",
            ),
        ],
    },
    "g1d_assemble_block_arch": {
        "standard": [
            (
                "v2_arch_std_a",
                "Span the {lintel_en} across two upright {pillar_en} piers "
                "to form a clear arch amid the cluttered table.",
                "在杂乱桌面中先立好两根{pillar_zh}桥墩，再将{lintel_zh}横跨顶部搭成稳固拱门。",
            ),
            (
                "v2_arch_std_b",
                "Construct a balanced portal gate topped by the {lintel_en}, supported below by both {pillar_en}s.",
                "以两块{pillar_zh}为支撑柱，上方架设{lintel_zh}构成平衡拱桥，别碰干扰块。",
            ),
        ],
    },
    "g1d_build_block_pattern": {
        "standard": [
            (
                "v2_pat_std_a",
                "Study the printed pattern card and assemble the exact block formation "
                "while ignoring extra clutter on the desk.",
                "仔细查看图案参考卡，在桌面拼搭出完全一致的积木造型，忽略多余干扰块。",
            ),
            (
                "v2_pat_std_b",
                "Recreate the multi-piece structure shown on the card cleanly "
                "in the build area and release both hands.",
                "在搭建区照卡片完整复现多块积木结构，完成后松开双手。",
            ),
        ],
    },
}

V2_TEMPLATE_IDS: set[str] = {
    tid for by_style in V2_EVAL_TEMPLATES.values() for tlist in by_style.values() for tid, _, _ in tlist
}
assert V2_TEMPLATE_IDS.isdisjoint(v1.TRAIN_TEMPLATE_IDS), "V2 templates must be disjoint from TRAIN templates"
assert V2_TEMPLATE_IDS.isdisjoint(v1.EVAL_TEMPLATE_IDS), "V2 templates must be disjoint from V1 EVAL templates"

# Code-switching / distractor prefixes (L3 language stress, ~20% probability)
V2_DISTRACTOR_PREFIXES_EN = (
    "Quick check before starting — table looks busy today, so focus carefully: ",
    "Ignore the lighting glare on the surface and proceed: ",
    "Note that some blocks feel heavier than others; ",
)
V2_DISTRACTOR_PREFIXES_ZH = (
    "桌面有点乱，请专注看清目标：",
    "别管桌面反光，按要求操作：",
    "注意积木手感可能不同，请稳妥执行：",
)
V2_CODE_SWITCH_PREFIXES = (
    "Okay 开始操作，注意稳住夹爪：",
    "Ready? 请仔细辨认目标块：",
)


# ------------------------------------------------------------------ Seed Domain Validation
def _in_ranges(seed: int, ranges: tuple[tuple[int, int | None], ...]) -> bool:
    for lo, hi in ranges:
        if hi is None:
            if seed >= lo:
                return True
        elif lo <= seed <= hi:
            return True
    return False


def validate_seed_domain(mode: str, seed: int) -> str:
    """Validate `seed` against the Layer-1 Seed Namespace Disjointness registry.

    Returns the canonical domain name (`train`, `eval_anchor`, `eval_v2_private`, `eval_shadow_private`).
    Raises ValueError if `mode` is unknown or `seed` violates its domain boundaries.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    domain = MODE_TO_DOMAIN.get(mode)
    if domain is None:
        raise ValueError(f"unknown mode/domain {mode!r}; expected one of {sorted(MODE_TO_DOMAIN)}")
    spec = SEED_DOMAINS[domain]
    if "forbidden_ranges" in spec and _in_ranges(seed, spec["forbidden_ranges"]):
        raise ValueError(f"Firewall violation: mode={mode!r} (domain={domain!r}) cannot use reserved eval seed {seed}")
    if not _in_ranges(seed, spec["allowed_ranges"]):
        raise ValueError(
            f"Firewall violation: mode={mode!r} (domain={domain!r}) requires seed in "
            f"{spec['allowed_ranges']}, got {seed}"
        )
    return domain


def _validate_isolated_out_dir(out_dir: Path) -> None:
    """Reject accidental writes of eval_v2_private layouts into training dataset directories."""
    resolved = str(out_dir)
    for forbidden_tok in ("ofw-datasets", "/train_layouts", "/train/"):
        if forbidden_tok in resolved:
            raise ValueError(
                f"Firewall violation: refusing to write eval_v2_private outputs into training path {out_dir}"
            )
    if out_dir.exists():
        for sp_file in out_dir.rglob("split.json"):
            try:
                data = json.loads(sp_file.read_text(encoding="utf-8"))
                if data.get("split") == "train":
                    raise ValueError(
                        f"Firewall violation: target directory {out_dir} already contains split='train' ({sp_file})"
                    )
            except (OSError, json.JSONDecodeError):
                continue


# ------------------------------------------------------------------ Internal Geometry & Placement Helpers
def _iter_entries(layout: dict, sections: tuple[str, ...] = ("Rigid", "Geometry")):
    for sec in sections:
        for cat, es in (layout.get(sec) or {}).items():
            for e in es:
                yield sec, cat, e


def _entry_radius(e: dict, scale_margin: float = 1.0) -> float:
    sz = (e.get("physics") or {}).get("size") or v1._fallback_size(e["category"])
    return math.hypot(float(sz[0]), float(sz[1])) / 2.0 * scale_margin


def _collect_taken(
    layout: dict,
    *,
    exclude_labels: set[str] | None = None,
    sections: tuple[str, ...] = ("Rigid", "Geometry"),
    scale_margin: float = 1.0,
) -> list[tuple[tuple[float, float], float]]:
    taken = []
    skip = exclude_labels or set()
    for _, _, e in _iter_entries(layout, sections):
        if e.get("label") in skip:
            continue
        px, py = float(e["default_pos"][0]), float(e["default_pos"][1])
        m = scale_margin if e["category"].startswith("wood_block_") else 1.0
        taken.append(((px, py), _entry_radius(e, scale_margin=m)))
    return taken


def _find_primary_target(task: str, layout: dict) -> dict | None:
    by_label = {e["label"]: e for _, _, e in _iter_entries(layout) if "label" in e}
    for key in ("target_block", "block", "top_block", "block_0", "pillar_left"):
        if key in by_label:
            return by_label[key]
    return None


def _sample_free_xy(
    rng: random.Random,
    radius: float,
    taken: list[tuple[tuple[float, float], float]],
    *,
    near_xy: tuple[float, float] | None = None,
    near_dist: tuple[float, float] = (0.050, 0.075),
    gap: float = 0.008,
    x_bounds: tuple[float, float] = (-0.24, 0.24),
    y_bounds: tuple[float, float] = (-0.54, -0.33),
) -> tuple[float, float] | None:
    if near_xy is not None:
        for _ in range(180):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            dist = rng.uniform(*near_dist)
            xy = (near_xy[0] + dist * math.cos(ang), near_xy[1] + dist * math.sin(ang))
            if not (x_bounds[0] <= xy[0] <= x_bounds[1] and y_bounds[0] <= xy[1] <= y_bounds[1]):
                continue
            if all(math.dist(xy, q) >= radius + r + gap for q, r in taken):
                return (round(xy[0], 5), round(xy[1], 5))
    for _ in range(250):
        xy = (rng.uniform(*x_bounds), rng.uniform(*y_bounds))
        if all(math.dist(xy, q) >= radius + r + gap for q, r in taken):
            return (round(xy[0], 5), round(xy[1], 5))
    return None


def _add_rigid_entry(layout: dict, entry: dict) -> None:
    layout.setdefault("Rigid", {}).setdefault(entry["category"], []).append(entry)


def _apply_cross_midline(task: str, layout: dict, rng: random.Random, *, scale_margin: float = 1.0) -> bool:
    """Force cross-midline handover geometry (target on one side, destination on the opposite side)
    while preserving strict collision-free clearance against all other objects."""
    by_label = {e["label"]: e for _, _, e in _iter_entries(layout) if "label" in e}
    side = rng.choice((-1.0, 1.0))

    pair_spec: tuple[tuple[str, tuple[float, float]], tuple[str, tuple[float, float]]] | None = None
    if task == "g1d_place_block_on_mark" and "block" in by_label and "mark" in by_label:
        pair_spec = (("block", (0.14, 0.20)), ("mark", (0.045, 0.075)))
    elif task == "g1d_put_block_in_tray" and "target_block" in by_label and "tray" in by_label:
        pair_spec = (("target_block", (0.14, 0.20)), ("tray", (0.035, 0.065)))
    elif task == "g1d_stack_block_on_block" and "top_block" in by_label and "base_block" in by_label:
        pair_spec = (("top_block", (0.14, 0.20)), ("base_block", (0.12, 0.17)))
    if pair_spec is None:
        return False

    (lbl_a, range_a), (lbl_b, range_b) = pair_spec
    ent_a, ent_b = by_label[lbl_a], by_label[lbl_b]
    others = _collect_taken(layout, exclude_labels={lbl_a, lbl_b}, scale_margin=scale_margin)
    rad_a = _entry_radius(ent_a, scale_margin=scale_margin if ent_a["category"].startswith("wood_block_") else 1.0)
    rad_b = _entry_radius(ent_b, scale_margin=scale_margin if ent_b["category"].startswith("wood_block_") else 1.0)
    ya0, yb0 = float(ent_a["default_pos"][1]), float(ent_b["default_pos"][1])
    gap = 0.008

    for attempt in range(120):
        xa = round(side * rng.uniform(*range_a), 5)
        xb = round(-side * rng.uniform(*range_b), 5)
        if attempt < 40:
            ya, yb = ya0, yb0
        else:
            ya = round(rng.uniform(-0.52, -0.34), 5)
            yb = round(rng.uniform(-0.52, -0.34), 5)
        if math.dist((xa, ya), (xb, yb)) < rad_a + rad_b + gap:
            continue
        if not all(math.dist((xa, ya), q) >= rad_a + r + gap for q, r in others):
            continue
        if not all(math.dist((xb, yb), q) >= rad_b + r + gap for q, r in others):
            continue
        ent_a["default_pos"][0], ent_a["default_pos"][1] = xa, ya
        ent_b["default_pos"][0], ent_b["default_pos"][1] = xb, yb
        return True
    return False


# ------------------------------------------------------------------ v2.0 Stress Modifiers
def _inject_v2_clutter_and_spatial_obstacles(
    task: str,
    layout: dict,
    rng: random.Random,
    *,
    subset_id: str,
    levels: dict[str, int],
    paints: tuple[int, ...],
    want_relative_twin: bool,
    scale_margin: float = 1.0,
) -> dict[str, Any]:
    """Inject v2.0 dense clutter (3-6 blocks), dual minimal-pair, close-proximity distractor,
    cross-shape non-task wood blocks, tight-clearance cylinder corridor, and optional identical twin."""
    is_tier1 = task in v1.TASK_TIERS["tier1_atomic"]
    target_n = 0
    if subset_id == "G1_stress":
        target_n = 3
    elif subset_id in ("G2_stress", "G2.5a", "G2.5b", "recovery"):
        target_n = rng.randint(4, 5)
    elif subset_id == "G3_stress":
        target_n = rng.randint(5, 6)

    existing_dist = [
        e
        for _, _, e in _iter_entries(layout, ("Rigid",))
        if e["category"].startswith("wood_block_")
        and (e.get("label", "").startswith("distractor_") or e.get("label", "").startswith("other_"))
    ]
    need = max(0, target_n - len(existing_dist))
    taken = _collect_taken(layout, scale_margin=scale_margin)
    primary = _find_primary_target(task, layout)
    prim_xy = (float(primary["default_pos"][0]), float(primary["default_pos"][1])) if primary else None

    added_labels: list[str] = []
    twin_label: str | None = None
    dual_minimal_pair = False
    has_close_distractor = False
    corridor_count = 0

    def _next_label(prefix: str) -> str:
        idx = len(existing_dist) + len(added_labels)
        return f"{prefix}_{idx}"

    def _spawn(
        cat: str,
        paint: int,
        label: str,
        *,
        near_xy: tuple[float, float] | None = None,
        near_dist: tuple[float, float] = (0.050, 0.075),
    ) -> dict | None:
        sz = v1._fallback_size(cat)
        rad = math.hypot(sz[0], sz[1]) / 2.0 * scale_margin
        xy = _sample_free_xy(rng, rad, taken, near_xy=near_xy, near_dist=near_dist)
        if xy is None:
            return None
        yaw = rng.uniform(0.0, 360.0)
        entry = v1._make_rigid_entry(v1.BASE_TABLE_Z, cat, int(paint), label, xy, yaw, scale=1.0)
        _add_rigid_entry(layout, entry)
        taken.append((xy, rad))
        added_labels.append(label)
        return entry

    # 1. Identical twin for relative spatial grounding (G2+ on eligible single-target tasks)
    if want_relative_twin and primary is not None:
        t_cat, t_paint = primary["category"], int(primary["category_idx"])
        # Place twin at >= 0.09 m away so spatial relation (left/right or nearer/farther) is unambiguous
        sz = v1._fallback_size(t_cat)
        rad = math.hypot(sz[0], sz[1]) / 2.0 * scale_margin
        twin_xy = None
        for _ in range(200):
            cand = _sample_free_xy(rng, rad, taken)
            if cand is not None and prim_xy is not None and math.dist(cand, prim_xy) >= 0.09:
                twin_xy = cand
                break
        if twin_xy is not None:
            lbl = _next_label("distractor_twin")
            entry = v1._make_rigid_entry(v1.BASE_TABLE_Z, t_cat, t_paint, lbl, twin_xy, rng.uniform(0, 360), scale=1.0)
            _add_rigid_entry(layout, entry)
            taken.append((twin_xy, rad))
            added_labels.append(lbl)
            twin_label = lbl
            need = max(0, need - 1)

    # 2. Dual minimal-pair in G2+ (same-color diff-shape + diff-color same-shape), one placed in close envelope
    if subset_id in ("G2_stress", "G2.5a", "G2.5b", "G3_stress") and primary is not None:
        t_cat, t_paint = primary["category"], int(primary["category_idx"])
        alt_shapes = [s for s in ba.SHAPES if s != t_cat]
        alt_paints = [p for p in paints if p != t_paint]
        mp1 = None
        mp2 = None
        if alt_shapes:
            sc_cat = rng.choice(alt_shapes)
            mp1 = _spawn(
                sc_cat,
                t_paint if t_paint in paints else rng.choice(paints),
                _next_label("distractor_mp_color"),
                near_xy=prim_xy,
                near_dist=(0.050, 0.075),
            )
            if mp1 is not None:
                has_close_distractor = True
                need = max(0, need - 1)
        if alt_paints:
            dc_paint = rng.choice(alt_paints)
            mp2 = _spawn(t_cat, dc_paint, _next_label("distractor_mp_shape"))
            if mp2 is not None:
                need = max(0, need - 1)
        dual_minimal_pair = (mp1 is not None) and (mp2 is not None)

    # 3. Tight-clearance corridor (1-2 tall 6 cm cylinders flanking target at 5.0-7.0 cm) in G2+
    if subset_id in ("G2_stress", "G2.5a", "G2.5b", "G3_stress") and prim_xy is not None and need > 0:
        n_corr = min(need, 2 if subset_id in ("G2.5a", "G2.5b", "G3_stress") else 1)
        for _ in range(n_corr):
            p = rng.choice(paints)
            c_ent = _spawn(
                "wood_block_cylinder",
                p,
                _next_label("distractor_corridor"),
                near_xy=prim_xy,
                near_dist=(0.050, 0.070),
            )
            if c_ent is not None:
                corridor_count += 1
                has_close_distractor = True
                need = max(0, need - 1)

    # 4. Remaining clutter (mix in cross-shape non-task wood blocks for Tier 1 tasks)
    shape_pool = list(ba.SHAPES) + (list(V2_NON_TASK_CLUTTER_SHAPES) if is_tier1 else [])
    for k in range(need):
        if is_tier1 and k == 0:
            cat = rng.choice(V2_NON_TASK_CLUTTER_SHAPES)
        else:
            cat = rng.choice(shape_pool)
        p = rng.choice(paints)
        near = prim_xy if (not has_close_distractor and prim_xy is not None) else None
        ent = _spawn(cat, p, _next_label("distractor_clutter"), near_xy=near, near_dist=(0.050, 0.075))
        if ent is not None and near is not None:
            has_close_distractor = True

    total_distractors = len(existing_dist) + len(added_labels)
    return {
        "total_distractors": total_distractors,
        "added_distractors": len(added_labels),
        "dual_minimal_pair": dual_minimal_pair,
        "has_close_distractor": has_close_distractor,
        "corridor_obstacles": corridor_count,
        "twin_label": twin_label,
    }


def _inject_recovery_blocker(
    task: str,
    layout: dict,
    rng: random.Random,
    paints: tuple[int, ...],
    *,
    scale_margin: float = 1.0,
) -> dict[str, Any]:
    """Place an initial-state misplaced blocker occupying or obstructing the target zone/mark/tray/build area,
    while guaranteeing zero 3D overlap with existing rigid blocks."""
    by_label = {e["label"]: e for _, _, e in _iter_entries(layout) if "label" in e}
    anchor_xy: tuple[float, float] = (0.0, -0.42)
    zone_kind = "build_zone"
    if "mark" in by_label:
        anchor_xy = (float(by_label["mark"]["default_pos"][0]), float(by_label["mark"]["default_pos"][1]))
        zone_kind = "mark"
    elif "tray" in by_label:
        anchor_xy = (float(by_label["tray"]["default_pos"][0]), float(by_label["tray"]["default_pos"][1]))
        zone_kind = "tray"
    elif "box_0" in by_label:
        box = rng.choice(("box_0", "box_1"))
        anchor_xy = (float(by_label[box]["default_pos"][0]), float(by_label[box]["default_pos"][1]))
        zone_kind = box
    elif "zone" in by_label:
        anchor_xy = (float(by_label["zone"]["default_pos"][0]), float(by_label["zone"]["default_pos"][1]))
        zone_kind = "push_zone"

    cat = rng.choice(("wood_block_cube", "wood_block_short_cylinder", "wood_block_cuboid"))
    paint = rng.choice(paints)
    sz = v1._fallback_size(cat)
    rad = math.hypot(sz[0], sz[1]) / 2.0 * scale_margin

    # Avoid all existing rigid blocks (skipping only container tray/box that the blocker sits inside)
    skip_labels = {zone_kind} if zone_kind in ("tray", "box_0", "box_1") else set()
    taken_rigids = _collect_taken(layout, exclude_labels=skip_labels, sections=("Rigid",), scale_margin=scale_margin)

    bx, by = round(anchor_xy[0], 5), round(anchor_xy[1], 5)
    placed = False
    for max_off in (0.015, 0.035, 0.065, 0.11):
        for _ in range(80):
            cx = round(anchor_xy[0] + rng.uniform(-max_off, max_off), 5)
            cy = round(anchor_xy[1] + rng.uniform(-max_off, max_off), 5)
            if not (-0.24 <= cx <= 0.24 and -0.54 <= cy <= -0.33):
                continue
            if all(math.dist((cx, cy), q) >= rad + r + 0.008 for q, r in taken_rigids):
                bx, by = cx, cy
                placed = True
                break
        if placed:
            break
    if not placed:
        fallback = _sample_free_xy(rng, rad, taken_rigids, near_xy=anchor_xy, near_dist=(0.04, 0.12))
        if fallback is not None:
            bx, by = fallback

    blocker = v1._make_rigid_entry(
        v1.BASE_TABLE_Z + (0.008 if zone_kind in ("tray", "box_0", "box_1") else 0.0),
        cat,
        int(paint),
        "recovery_blocker_0",
        (bx, by),
        rng.uniform(0.0, 360.0),
        scale=1.0,
    )
    _add_rigid_entry(layout, blocker)
    return {
        "type": "initial_state_blocker",
        "blocker_label": "recovery_blocker_0",
        "obstructed_zone": zone_kind,
        "blocker_xy": [bx, by],
    }


def _apply_v2_object_physics(
    task: str,
    layout: dict,
    rng: random.Random,
    *,
    subset_id: str,
    o_level: int,
    base_scale: float,
    frontier_obj: bool,
) -> dict[str, Any]:
    """Apply v2.0 physics stress overrides: bimodal mass, eccentric CoM, polarized friction, non-uniform scale."""
    masses: list[float] = []
    com_blocks: list[str] = []
    frictions: list[float] = []
    non_uniform_scaled = False

    # Friction band
    if o_level == 3:
        fric_val = round(rng.uniform(*rng.choice(V2_FRICTION_L3)), 3)
    elif o_level == 2:
        if frontier_obj:
            f_band = rng.choice(
                (
                    (v1.OBJECT_FRICTION_L2[0], v1.OBJECT_FRICTION_L2[0] + 0.06),
                    (v1.OBJECT_FRICTION_L2[1] - 0.06, v1.OBJECT_FRICTION_L2[1]),
                )
            )
            fric_val = round(rng.uniform(*f_band), 3)
        else:
            fric_val = round(rng.uniform(*v1.OBJECT_FRICTION_L2), 3)
    else:
        fric_val = None

    allow_non_uniform = (
        subset_id in ("G2.5a", "G2.5b", "G3_stress") and task != "g1d_build_block_pattern" and o_level >= 2
    )

    for _, cat, e in _iter_entries(layout, ("Rigid",)):
        if not cat.startswith("wood_block_"):
            continue
        phys = e.setdefault("physics", {})

        # 1. Mass spectrum
        if subset_id == "G1_stress":
            m = round(rng.uniform(*V2_MASS_G1), 4)
            phys["mass"] = m
            masses.append(m)
        elif subset_id in ("G2_stress", "G2.5a", "G2.5b", "G3_stress", "recovery"):
            m = round(rng.uniform(*rng.choice(V2_MASS_BIMODAL)), 4)
            phys["mass"] = m
            masses.append(m)

        # 2. Non-uniform micro-scaling (+-5% per axis on top of base_scale)
        sz = v1._fallback_size(cat)
        # Preserve any floor offset (e.g. +0.008 m tray floor for recovery_blocker_0) across rescaling
        old_sz = phys.get("size") or sz
        extra_z = max(0.0, float(e["default_pos"][2]) - (v1.BASE_TABLE_Z + float(old_sz[2]) / 2.0 + 1e-3))
        if allow_non_uniform:
            sc_vec = [round(base_scale * rng.uniform(0.95, 1.05), 4) for _ in range(3)]
            e["scale"] = sc_vec
            phys["size"] = [round(sz[a] * sc_vec[a], 6) for a in range(3)]
            e["default_pos"][2] = round(v1.BASE_TABLE_Z + extra_z + sz[2] * sc_vec[2] / 2.0 + 1e-3, 5)
            non_uniform_scaled = True
        else:
            sc = 1.0 if task == "g1d_build_block_pattern" else base_scale
            e["scale"] = [round(sc, 4)] * 3
            phys["size"] = [round(v * sc, 6) for v in sz]
            e["default_pos"][2] = round(v1.BASE_TABLE_Z + extra_z + sz[2] * sc / 2.0 + 1e-3, 5)

        # 3. Eccentric center_of_mass along the elongated principal axis in G2+
        if subset_id in ("G2_stress", "G2.5a", "G2.5b", "G3_stress", "recovery") and cat in V2_ELONGATED_SHAPES:
            long_axis = max(range(3), key=lambda a: float(phys["size"][a]))
            offset = round(v1._signed(rng, *V2_COM_FRAC) * float(phys["size"][long_axis]), 5)
            com_vec = [0.0, 0.0, 0.0]
            com_vec[long_axis] = offset
            phys["center_of_mass"] = com_vec
            com_blocks.append(e.get("label", cat))

        # 4. Polarized friction
        if fric_val is not None:
            phys["static_friction"] = fric_val
            phys["dynamic_friction"] = round(max(0.12, fric_val * 0.85), 3)
            frictions.append(fric_val)

    return {
        "mass_range": [min(masses), max(masses)] if masses else None,
        "eccentric_com_blocks": com_blocks,
        "friction": fric_val,
        "non_uniform_scale": non_uniform_scaled,
    }


def _apply_v2_visual(
    layout: dict,
    rng: random.Random,
    v_level: int,
    scene_ctx: dict,
    *,
    frontier: bool = False,
) -> dict[str, Any]:
    """Apply v2.0 visual upgrades: 50% stainless/smooth_ceramic reflective tabletop at L3 +
    main overhead light + 1-2 low-elevation oblique Rect/Disk hard lights (2700K-8500K)."""
    scene_cfg = v1.HELD_SCENE if v_level == 3 else v1.TRAIN_SCENE
    parts, scene_name, clean_lib = scene_ctx[scene_cfg]
    layout["Room"] = v1._room_entry(scene_cfg, v1.BASE_TABLE_Z)

    lights_out: dict[str, dict] = {}
    light_records: list[dict] = []

    if v_level == 3:
        # 1 main diffuse overhead light
        ov_kind = rng.choice(("Sphere", "Disk"))
        ov_pos = [
            round(rng.uniform(-0.35, 0.35), 3),
            round(rng.uniform(-0.60, 0.0), 3),
            round(rng.uniform(1.85, 2.35), 3),
        ]
        ov_ori = [round(rng.uniform(-12.0, 12.0), 1), round(rng.uniform(-12.0, 12.0), 1), 0.0]
        ov_int = round(v1.LIGHT_REF * rng.uniform(0.30, 0.65), 1)
        ov_temp = round(rng.uniform(4200.0, 6800.0), 1)
        ov_shape = {sk: [val := round(rng.uniform(*sr), 3), val] for sk, sr in v1.LIGHT_SHAPE[ov_kind].items()}
        lights_out["light_0"] = {
            "types": ov_kind,
            "common": {
                "initial_pos_range": ov_pos + ov_pos,
                "initial_ori_range": ov_ori + ov_ori,
                "color_temperature_range": [ov_temp, ov_temp],
            },
            ov_kind: {"intensity_range": [ov_int, ov_int], **ov_shape},
        }
        light_records.append({"type": ov_kind, "role": "overhead", "pos": ov_pos, "intensity": ov_int, "temp": ov_temp})

        # 1-2 low-elevation oblique Rect/Disk hard lights (z in [1.25, 1.65], tilt in [25, 45] deg, 2700K-8500K)
        n_oblique = rng.randint(1, 2)
        for k in range(1, n_oblique + 1):
            kind = rng.choice(("Rect", "Disk"))
            side = -1.0 if (k % 2 == 1) else 1.0
            pos = [
                round(side * rng.uniform(0.45, 0.80), 3),
                round(rng.uniform(-0.75, 0.15), 3),
                round(rng.uniform(1.25, 1.65), 3),
            ]
            ori = [
                round(v1._signed(rng, 25.0, 45.0), 1),
                round(v1._signed(rng, 25.0, 45.0), 1),
                0.0,
            ]
            intensity = round(v1.LIGHT_REF * rng.uniform(0.40, 0.95), 1)
            temp = round(rng.uniform(2700.0, 8500.0), 1)
            shape_cfg = {sk: [val := round(rng.uniform(*sr), 3), val] for sk, sr in v1.LIGHT_SHAPE[kind].items()}
            lights_out[f"light_{k}"] = {
                "types": kind,
                "common": {
                    "initial_pos_range": pos + pos,
                    "initial_ori_range": ori + ori,
                    "color_temperature_range": [temp, temp],
                },
                kind: {"intensity_range": [intensity, intensity], **shape_cfg},
            }
            light_records.append(
                {"type": kind, "role": "oblique_hard", "pos": pos, "ori": ori, "intensity": intensity, "temp": temp}
            )
    elif v_level >= 1:
        (c_lo, c_hi), (i_lo, i_hi), (t_lo, t_hi) = v1.LIGHTS_BY_LEVEL[v_level]
        if frontier and v_level == 2:
            i_lo, i_hi = v1._frontier_band(i_lo, i_hi, 0.35)
        n_lights = rng.randint(c_lo, c_hi)
        for k in range(n_lights):
            kind = "Sphere" if v_level == 1 else rng.choice(sorted(v1.LIGHT_SHAPE))
            pos = [round(rng.uniform(*v1.LIGHT_BOX[a]), 3) for a in range(3)]
            ori = [round(rng.uniform(-v1.LIGHT_TILT, v1.LIGHT_TILT), 1) for _ in range(2)] + [0.0]
            intensity = round(v1.LIGHT_REF * rng.uniform(i_lo, i_hi), 1)
            temp = round(rng.uniform(t_lo, t_hi), 1)
            shape_cfg = {sk: [val := round(rng.uniform(*sr), 3), val] for sk, sr in v1.LIGHT_SHAPE[kind].items()}
            lights_out[f"light_{k}"] = {
                "types": kind,
                "common": {
                    "initial_pos_range": pos + pos,
                    "initial_ori_range": ori + ori,
                    "color_temperature_range": [temp, temp],
                },
                kind: {"intensity_range": [intensity, intensity], **shape_cfg},
            }
            light_records.append({"type": kind, "pos": pos, "intensity": intensity, "temp": temp})

    if lights_out:
        layout["Light"] = lights_out

    chosen_mats: dict[str, str] = {}
    if v_level >= 2:
        choice = {}
        for role in appearance.ROLES:
            pool = v1._surface_pool_ids(scene_name, role)
            if v_level == 3 and role == "tabletop":
                reflective = [m for m in pool if m in V2_REFLECTIVE_TABLETOPS]
                non_reflective = [m for m in pool if m not in V2_REFLECTIVE_TABLETOPS]
                if reflective and non_reflective:
                    mid = rng.choice(reflective) if rng.random() < 0.5 else rng.choice(non_reflective)
                else:
                    mid = rng.choice(pool)
            else:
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
        "oblique_hard_lights": sum(1 for r in light_records if r.get("role") == "oblique_hard"),
        "reflective_tabletop": chosen_mats.get("tabletop") in V2_REFLECTIVE_TABLETOPS,
        "materials": chosen_mats,
    }


def _apply_v2_spatial_base_and_lift(
    layout: dict,
    rng: random.Random,
    s_level: int,
    scene_ctx: dict,
    *,
    frontier: bool = False,
) -> dict[str, Any]:
    """Apply robot base shift and safe upward table lift (L3: +3.5..+6.0 cm, yaw +-6..11 deg, lat +-4..6.5 cm)."""
    if s_level < 2:
        return {"base_shift": [0.0, 0.0], "base_yaw_deg": 0.0, "table_top_z": v1.BASE_TABLE_Z}

    cfg = V2_SPATIAL_BASE_L3 if s_level == 3 else v1.SPATIAL_BASE_L2
    lat_lo, lat_hi = v1._frontier_band(*cfg["lateral"]) if (frontier and s_level == 2) else cfg["lateral"]
    dist_lo, dist_hi = v1._frontier_band(*cfg["distance"]) if (frontier and s_level == 2) else cfg["distance"]
    yaw_lo, yaw_hi = v1._frontier_band(*cfg["yaw"]) if (frontier and s_level == 2) else cfg["yaw"]
    dz_lo, dz_hi = v1._frontier_band(*cfg["table_dz"]) if (frontier and s_level == 2) else cfg["table_dz"]

    dx = round(v1._signed(rng, lat_lo, lat_hi), 4)
    dy = round(v1._signed(rng, dist_lo, dist_hi), 4)
    yaw_deg = round(v1._signed(rng, yaw_lo, yaw_hi), 3)
    # Strictly upward for L3 (+3.5..+6.0 cm); for L2 keep >= MIN_REACHABLE_TABLE_Z (0.720 m)
    dz = round(rng.uniform(dz_lo, dz_hi), 4) if s_level == 3 else round(v1._signed(rng, dz_lo, dz_hi), 4)
    new_top_z = round(max(MIN_REACHABLE_TABLE_Z, v1.BASE_TABLE_Z + dz), 4)
    dz = round(new_top_z - v1.BASE_TABLE_Z, 4)

    room_name = layout["Room"]["default"]
    scene_cfg = v1.HELD_SCENE if room_name == "blocks_studio_alt" else v1.TRAIN_SCENE
    parts, _, clean_lib = scene_ctx[scene_cfg]
    lift_ov, top = appearance.overrides(parts, {"table_top_z": new_top_z}, clean_lib)
    if lift_ov.get("table_lift"):
        layout["Room"]["table_lift"] = lift_ov["table_lift"]
    layout["Room"]["table_height"] = top

    th = math.radians(-yaw_deg)
    c, s = math.cos(th), math.sin(th)

    def xform_xy(xy):
        vx = xy[0] - v1.ROBOT_ROOT[0] - dx
        vy = xy[1] - v1.ROBOT_ROOT[1] - dy
        return [
            round(v1.ROBOT_ROOT[0] + c * vx - s * vy, 5),
            round(v1.ROBOT_ROOT[1] + s * vx + c * vy, 5),
        ]

    def compose_yaw(q):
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


def _apply_v2_camera(
    layout: dict,
    rng: random.Random,
    c_level: int,
    *,
    subset_id: str,
    frontier: bool = False,
) -> dict[str, Any]:
    """Apply v2.0 camera stress: asymmetric single-wrist extrinsic drift + head perturbation,
    and single-view targeted imaging degradation via `Imaging.cameras`."""
    info: dict[str, Any] = {"extrinsics": {}, "imaging": {}, "asymmetric_wrist": None, "targeted_cameras": None}
    if c_level == 0:
        return info

    delta = v1.CAMERA_IMAGE[c_level]
    if frontier and c_level == 2:
        b = round(1.0 + v1._signed(rng, delta * 0.70, delta), 3)
        co = round(1.0 + v1._signed(rng, delta * 0.70, delta), 3)
        sa = round(1.0 + v1._signed(rng, delta * 0.70, delta), 3)
    else:
        b = round(1.0 + rng.uniform(-delta, delta), 3)
        co = round(1.0 + rng.uniform(-delta, delta), 3)
        sa = round(1.0 + rng.uniform(-delta, delta), 3)
    imaging: dict[str, Any] = {"brightness": b, "contrast": co, "saturation": sa}

    if c_level >= 2:
        n_lo, n_hi = v1.CAMERA_NOISE[c_level]
        if frontier and c_level == 2:
            n_lo, n_hi = v1._frontier_band(n_lo, n_hi)
        imaging["noise"] = round(rng.uniform(n_lo, n_hi), 4)

    if c_level == 3:
        imaging["blur"] = round(rng.uniform(0.45, 0.95), 3)
        ev = round(rng.uniform(-0.55, -0.35) if rng.random() < 0.5 else rng.uniform(0.25, 0.38), 3)
        imaging["brightness"] = round(2.0**ev, 3)
        info["exposure_ev"] = ev
        # Single-view targeted degradation: degrade head only OR wrists only (testing multi-view fusion)
        target_cams = ["cam_head"] if rng.random() < 0.5 else ["cam_left_wrist", "cam_right_wrist"]
        imaging["cameras"] = target_cams
        info["targeted_cameras"] = target_cams

    imaging["seed"] = rng.randrange(2**31)
    layout["Imaging"] = imaging
    info["imaging"] = imaging

    if c_level >= 2:
        spec = V2_CAMERA_EXTRINSIC_L3 if c_level == 3 else V2_CAMERA_EXTRINSIC_L2
        cams: dict[str, dict[str, list[float]]] = {}
        # Head extrinsic drift
        (hp_lo, hp_hi), (hr_lo, hr_hi) = spec["head"]
        if frontier and c_level == 2:
            hp_lo, hp_hi = v1._frontier_band(hp_lo, hp_hi)
            hr_lo, hr_hi = v1._frontier_band(hr_lo, hr_hi)
        cams["cam_head"] = {
            "pos": [round(v1._signed(rng, hp_lo, hp_hi), 5) for _ in range(3)],
            "ori": [round(v1._signed(rng, hr_lo, hr_hi), 3) for _ in range(3)],
        }

        # Asymmetric single-wrist drift (only left OR only right wrist perturbed)
        active_wrist = rng.choice(("cam_left_wrist", "cam_right_wrist"))
        inactive_wrist = "cam_right_wrist" if active_wrist == "cam_left_wrist" else "cam_left_wrist"
        (wp_lo, wp_hi), (wr_lo, wr_hi) = spec["wrist"]
        if frontier and c_level == 2:
            wp_lo, wp_hi = v1._frontier_band(wp_lo, wp_hi)
            wr_lo, wr_hi = v1._frontier_band(wr_lo, wr_hi)
        cams[active_wrist] = {
            "pos": [round(v1._signed(rng, wp_lo, wp_hi), 5) for _ in range(3)],
            "ori": [round(v1._signed(rng, wr_lo, wr_hi), 3) for _ in range(3)],
        }
        cams[inactive_wrist] = {"pos": [0.0, 0.0, 0.0], "ori": [0.0, 0.0, 0.0]}
        layout["Camera"] = cams
        info["extrinsics"] = cams
        info["asymmetric_wrist"] = active_wrist

    return info


def _build_v2_instruction(
    task: str,
    layout: dict,
    rng: random.Random,
    *,
    subset_id: str,
    l_level: int,
    lang: str,
    twin_label: str | None,
) -> tuple[str, dict[str, Any]]:
    """Build v2.0 instruction using strictly disjoint V2_EVAL_TEMPLATES with relative spatial grounding,
    negation constraints, reversed multi-clause ordering, and L3 code-switching / distractor clauses."""
    entries = {e["label"]: e for _, _, e in _iter_entries(layout) if "label" in e}
    primary = _find_primary_target(task, layout)

    fmt: dict[str, str] = {
        "target_en": "wood block",
        "target_zh": "积木",
        "color_en": "wooden",
        "color_zh": "木色",
        "neg_shape_en": "cylinder block",
        "neg_shape_zh": "圆柱积木",
        "rel_en": "closer to the left edge of the table",
        "rel_zh": "更靠近桌沿左侧的",
        "top_en": "top block",
        "top_zh": "上方积木",
        "base_en": "base block",
        "base_zh": "底层积木",
        "seq_en": "",
        "seq_zh": "",
        "seq_rev_en": "",
        "seq_rev_zh": "",
        "mid_rev_en": "",
        "mid_rev_zh": "",
        "first_en": "",
        "first_zh": "",
        "last_en": "",
        "last_zh": "",
        "pillar_en": "pillar block",
        "pillar_zh": "柱子积木",
        "lintel_en": "plank block",
        "lintel_zh": "木板积木",
    }

    if primary is not None:
        p_cat, p_idx = primary["category"], int(primary["category_idx"])
        fmt["target_en"] = bi.block_phrase(p_cat, p_idx, "en", detailed=True)
        fmt["target_zh"] = bi.block_phrase(p_cat, p_idx, "zh", detailed=True)
        pname = next((k for k, v in bi.ALL_PAINTS.items() if v == p_idx), "blue")
        fmt["color_en"] = bi.PAINT_EN.get(pname, pname)
        fmt["color_zh"] = bi.PAINT_ZH.get(pname, pname)

    if task == "g1d_stack_block_on_block" and "top_block" in entries and "base_block" in entries:
        te, be = entries["top_block"], entries["base_block"]
        fmt["top_en"] = bi.block_phrase(te["category"], te["category_idx"], "en", detailed=True)
        fmt["top_zh"] = bi.block_phrase(te["category"], te["category_idx"], "zh", detailed=True)
        fmt["base_en"] = bi.block_phrase(be["category"], be["category_idx"], "en", detailed=True)
        fmt["base_zh"] = bi.block_phrase(be["category"], be["category_idx"], "zh", detailed=True)
    elif task in ("g1d_build_block_tower", "g1d_line_up_blocks"):
        tlabels = sorted((k for k in entries if k.startswith("block_")), key=lambda s: int(s.split("_")[1]))
        en_parts = [
            bi.block_phrase(entries[k]["category"], entries[k]["category_idx"], "en", detailed=True) for k in tlabels
        ]
        zh_parts = [
            bi.block_phrase(entries[k]["category"], entries[k]["category_idx"], "zh", detailed=True) for k in tlabels
        ]
        fmt["seq_en"] = ", ".join(en_parts)
        fmt["seq_zh"] = "、".join(zh_parts)
        fmt["seq_rev_en"] = ", ".join(reversed(en_parts))
        fmt["seq_rev_zh"] = "、".join(reversed(zh_parts))
        if en_parts:
            fmt["first_en"], fmt["first_zh"] = en_parts[0], zh_parts[0]
            fmt["last_en"], fmt["last_zh"] = en_parts[-1], zh_parts[-1]
            mid_en = list(reversed(en_parts[1:-1]))
            mid_zh = list(reversed(zh_parts[1:-1]))
            fmt["mid_rev_en"] = ", ".join(mid_en) if mid_en else fmt["first_en"]
            fmt["mid_rev_zh"] = "、".join(mid_zh) if mid_zh else fmt["first_zh"]
    elif task == "g1d_assemble_block_arch" and "pillar_left" in entries and "lintel" in entries:
        pe, le = entries["pillar_left"], entries["lintel"]
        fmt["pillar_en"] = bi.block_phrase(pe["category"], pe["category_idx"], "en", detailed=True)
        fmt["pillar_zh"] = bi.block_phrase(pe["category"], pe["category_idx"], "zh", detailed=True)
        fmt["lintel_en"] = bi.block_phrase(le["category"], le["category_idx"], "en", detailed=True)
        fmt["lintel_zh"] = bi.block_phrase(le["category"], le["category_idx"], "zh", detailed=True)

    task_templates = V2_EVAL_TEMPLATES[task]
    style = "standard"

    # Relative spatial grounding if identical twin was injected
    if twin_label and twin_label in entries and primary is not None and "relative" in task_templates:
        tx, ty = float(primary["default_pos"][0]), float(primary["default_pos"][1])
        wx, wy = float(entries[twin_label]["default_pos"][0]), float(entries[twin_label]["default_pos"][1])
        if abs(tx - wx) >= abs(ty - wy):
            if tx < wx:
                fmt["rel_en"], fmt["rel_zh"] = "closer to the left edge of the table", "更靠近桌沿左侧的"
            else:
                fmt["rel_en"], fmt["rel_zh"] = "closer to the right edge of the table", "更靠近桌沿右侧的"
        else:
            if ty < wy:
                fmt["rel_en"], fmt["rel_zh"] = "closer to the robot", "更靠近机器人的"
            else:
                fmt["rel_en"], fmt["rel_zh"] = "farther from the robot", "离机器人更远的"
        style = "relative"
    # Negation constraint if same-color different-shape distractor exists
    elif "negation" in task_templates and primary is not None and subset_id != "G1_stress":
        same_color_diff_shape = [
            e
            for k, e in sorted(entries.items())
            if (k.startswith("distractor_") or k.startswith("other_"))
            and e["category"].startswith("wood_block_")
            and int(e["category_idx"]) == int(primary["category_idx"])
            and e["category"] != primary["category"]
        ]
        if same_color_diff_shape and rng.random() < 0.65:
            neg_e = same_color_diff_shape[0]
            fmt["neg_shape_en"] = bi.SHAPE_EN.get(neg_e["category"], neg_e["category"])
            fmt["neg_shape_zh"] = bi.SHAPE_ZH.get(neg_e["category"], neg_e["category"])
            style = "negation"
    # Reversed multi-clause ordering on tower / line-up / stack
    elif "reversed" in task_templates and subset_id != "G1_stress":
        style = "reversed"

    tid, en_t, zh_t = rng.choice(task_templates[style])
    en_txt = en_t.format(**fmt)
    zh_txt = zh_t.format(**fmt)

    # L3 language stress: 20% probability of distractor prefix or code-switching
    code_switched = False
    distractor_clause = False
    if l_level == 3 and rng.random() < 0.20:
        if rng.random() < 0.5:
            en_txt = rng.choice(V2_DISTRACTOR_PREFIXES_EN) + en_txt
            zh_txt = rng.choice(V2_DISTRACTOR_PREFIXES_ZH) + zh_txt
            distractor_clause = True
        else:
            prefix = rng.choice(V2_CODE_SWITCH_PREFIXES)
            en_txt = prefix + " " + en_txt
            zh_txt = prefix + zh_txt
            code_switched = True

    chosen = zh_txt if lang == "zh" else en_txt
    return chosen, {
        "template_id": tid,
        "language_mode": "v2_stress",
        "style": style,
        "twin_label": twin_label,
        "code_switched": code_switched,
        "distractor_clause": distractor_clause,
        "en": en_txt,
        "zh": zh_txt,
    }


# ------------------------------------------------------------------ Main v2.0 Layout Constructor
def make_layout_v2(
    task: str,
    levels: dict[str, int],
    *,
    rng_seed: str,
    subset_id: str,
    scene_ctx: dict,
    lang: str = "en",
    frontier_axes: set[str] | tuple[str, ...] | list[str] | None = None,
    coupling_axes: tuple[str, ...] | None = None,
) -> dict:
    """Construct one complete g1d_blocks@v2.0 layout with full auditable provenance."""
    f_axes = set(frontier_axes) if frontier_axes else set()
    obj_rng = random.Random(f"{rng_seed}/obj")
    dist_rng = random.Random(f"{rng_seed}/dist")
    clut_rng = random.Random(f"{rng_seed}/clutter")
    phys_rng = random.Random(f"{rng_seed}/phys")
    vis_rng = random.Random(f"{rng_seed}/vis")
    sp_rng = random.Random(f"{rng_seed}/sp")
    cam_rng = random.Random(f"{rng_seed}/cam")
    lang_rng = random.Random(f"{rng_seed}/lang")

    # 1. Base task objects via existing v1 builder (keeping all task-specific invariants)
    layout, obj_meta = v1._build_task_objects(
        task,
        obj_rng,
        levels,
        lang_mode="both",
        frontier_obj="object" in f_axes,
        frontier_spatial="spatial" in f_axes,
        distractor_rng=dist_rng,
    )

    # Compute worst-case XY scale margin so placement remains collision-free after physics scaling
    eff_scale = 1.0 if task == "g1d_build_block_pattern" else float(obj_meta["scale"])
    scale_margin = max(1.0, eff_scale) * (1.06 if subset_id in ("G2.5a", "G2.5b", "G3_stress") else 1.01)

    # 2. Cross-midline handover layout (G2.5+, 40% probability on eligible tasks)
    cross_midline = False
    if subset_id in ("G2.5a", "G2.5b", "G3_stress") and sp_rng.random() < 0.40:
        cross_midline = _apply_cross_midline(task, layout, sp_rng, scale_margin=scale_margin)

    # 3. Initial-state recovery blocker (placed before clutter so clutter avoids the blocker)
    paints = tuple(v1.OBJECT_PAINTS[levels["object"]])
    recovery_meta = None
    if subset_id == "recovery":
        recovery_meta = _inject_recovery_blocker(task, layout, clut_rng, paints, scale_margin=scale_margin)

    # 4. Dense clutter + dual minimal-pair + corridor + optional relative twin
    eligible_relative = task in (
        "g1d_place_block_on_mark",
        "g1d_pick_named_block",
        "g1d_put_block_in_tray",
        "g1d_push_block_to_zone",
    )
    want_relative_twin = (
        eligible_relative and subset_id in ("G2_stress", "G2.5a", "G2.5b", "G3_stress") and lang_rng.random() < 0.45
    )
    clutter_meta = _inject_v2_clutter_and_spatial_obstacles(
        task,
        layout,
        clut_rng,
        subset_id=subset_id,
        levels=levels,
        paints=paints,
        want_relative_twin=want_relative_twin,
        scale_margin=scale_margin,
    )

    # 5. Object physics stress (bimodal mass, eccentric CoM, polarized friction, non-uniform micro-scale)
    phys_meta = _apply_v2_object_physics(
        task,
        layout,
        phys_rng,
        subset_id=subset_id,
        o_level=levels["object"],
        base_scale=float(obj_meta["scale"]),
        frontier_obj="object" in f_axes,
    )

    # 6. Visual stress (50% stainless/ceramic at L3 + low-elevation oblique hard lights)
    vis_meta = _apply_v2_visual(layout, vis_rng, levels["visual"], scene_ctx, frontier="visual" in f_axes)

    # 7. Spatial base shift + safe upward table lift
    sp_meta = _apply_v2_spatial_base_and_lift(
        layout, sp_rng, levels["spatial"], scene_ctx, frontier="spatial" in f_axes
    )
    sp_meta["cross_midline"] = cross_midline
    sp_meta["corridor_obstacles"] = clutter_meta["corridor_obstacles"]

    # 8. Camera stress (asymmetric single-wrist drift + single-view targeted imaging degradation)
    cam_meta = _apply_v2_camera(layout, cam_rng, levels["camera"], subset_id=subset_id, frontier="camera" in f_axes)

    # 9. Language stress (computed after spatial transform so relative spatial grounding matches final coords)
    instr, lang_meta = _build_v2_instruction(
        task,
        layout,
        lang_rng,
        subset_id=subset_id,
        l_level=levels["language"],
        lang=lang,
        twin_label=clutter_meta["twin_label"],
    )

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
        "benchmark": "g1d_blocks@v2.0",
        "task": task,
        "set": subset_id,
        "levels": {d: int(levels[d]) for d in v1.DIMS},
        "coupling_l3_axes": list(coupling_axes) if coupling_axes else [d for d in v1.DIMS if levels[d] == 3],
        "frontier": bool(f_axes),
        "frontier_axes": sorted(f_axes),
        "spatial": sp_meta,
        "visual": {**vis_meta, "clutter": clutter_meta},
        "object": {**obj_meta, **phys_meta, "actual_paints": actual_paints},
        "camera": cam_meta,
        "language": lang_meta,
        "recovery": recovery_meta,
    }
    return layout


def generate_bench_v2(
    tasks: list[str] | tuple[str, ...] = v1.ALL_TASKS,
    seed: int = 2200,
    *,
    lang: str = "en",
    bench_counts: dict[str, int] | None = None,
) -> tuple[list[tuple[str, str, dict]], dict]:
    """Generate g1d_blocks@v2.0 stress benchmark (seed strictly locked to 2200-2299).

    Default scale across all 13 tasks:
        G1_stress(10) + G2_stress(10) + G2.5a(20) + G2.5b(15) + G3_stress(10) = 65 scored/task (845)
        + recovery(10) unscored/task (130) = 975 layouts total.
    """
    validate_seed_domain("bench_v2", seed)
    for t in tasks:
        if t not in v1.ALL_TASKS:
            raise ValueError(f"Unsupported block task: {t!r}")

    scene_ctx = v1._load_scene_context()
    counts = dict(V2_BENCH_COUNTS)
    if bench_counts is not None:
        counts.update(bench_counts)

    out: list[tuple[str, str, dict]] = []
    sets_meta: dict[str, dict] = {}
    subsets: list[dict] = []

    subset_order = (
        ("G0", True),
        ("G1_stress", True),
        ("G2_stress", True),
        ("G2.5a", True),
        ("G2.5b", True),
        ("G3_stress", True),
        ("recovery", False),
    )

    for sub_id, scored in subset_order:
        if int(counts.get(sub_id, 0)) > 0:
            subsets.append({"id": sub_id, "scored": scored})

    for task in tasks:
        seq = 0
        for sub_id, scored in subset_order:
            n = int(counts.get(sub_id, 0))
            if n <= 0:
                continue
            for k in range(n):
                if sub_id == "G0":
                    levels = {d: 0 for d in v1.DIMS}
                    f_axes: set[str] = set()
                    coupling: tuple[str, ...] | None = None
                elif sub_id == "G1_stress":
                    levels = {d: 1 for d in v1.DIMS}
                    f_axes = set()
                    coupling = None
                elif sub_id in ("G2_stress", "recovery"):
                    levels = {d: 2 for d in v1.DIMS}
                    f_axes = set()
                    coupling = None
                elif sub_id == "G2.5a":
                    pair = G25A_PAIRS[k % len(G25A_PAIRS)]
                    levels = {d: (3 if d in pair else 2) for d in v1.DIMS}
                    f_axes = {d for d in v1.DIMS if d not in pair}
                    coupling = pair
                elif sub_id == "G2.5b":
                    triplet = G25B_TRIPLETS[k % len(G25B_TRIPLETS)]
                    levels = {d: (3 if d in triplet else 2) for d in v1.DIMS}
                    f_axes = {d for d in v1.DIMS if d not in triplet}
                    coupling = triplet
                elif sub_id == "G3_stress":
                    levels = {d: 3 for d in v1.DIMS}
                    f_axes = set()
                    coupling = tuple(v1.DIMS)
                else:
                    raise ValueError(f"Unknown subset: {sub_id}")

                rseed = f"bench_v2/{task}/{seed}/{sub_id}/{k}"
                lay = make_layout_v2(
                    task,
                    levels,
                    rng_seed=rseed,
                    subset_id=sub_id,
                    scene_ctx=scene_ctx,
                    lang=lang,
                    frontier_axes=f_axes,
                    coupling_axes=coupling,
                )
                fname = f"{task}_{seq}.json"
                out.append((lay["Generalization"]["visual"]["scene_cfg"], fname, lay))
                sets_meta[f"{task}:{fname}"] = {
                    "set": sub_id,
                    "scored": scored,
                    "levels": lay["Generalization"]["levels"],
                    "coupling_l3_axes": lay["Generalization"]["coupling_l3_axes"],
                    "frontier_axes": lay["Generalization"]["frontier_axes"],
                }
                seq += 1

    manifest = {
        "benchmark": "g1d_blocks@v2.0",
        "mode": "bench_v2",
        "split": "eval_v2_private",
        "seed": seed,
        "tasks": list(tasks),
        "subsets": subsets,
        "generalization": {d: {"max": 3} for d in v1.DIMS},
        "total_layouts": len(out),
        "scored_layouts": sum(1 for m in sets_meta.values() if m["scored"]),
        "unscored_layouts": sum(1 for m in sets_meta.values() if not m["scored"]),
        "layouts": sets_meta,
    }
    return out, manifest


# ------------------------------------------------------------------ Automated Dual-Loop Firewall Auditor
def layout_core_hash(lay: dict) -> str:
    """Deterministic SHA-256 over the canonical layout core (`Rigid`, `Geometry`, `Room`, `Instruction`)."""
    core = {k: lay[k] for k in ("Rigid", "Geometry", "Room", "Instruction") if k in lay}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()


def check_firewall_audit(
    *,
    train_layouts: list[dict] | None = None,
    v1_layouts: list[dict] | None = None,
    v2_layouts: list[dict] | None = None,
    shadow_layouts: list[dict] | None = None,
    seeds: dict[str, list[int] | int] | None = None,
) -> dict[str, Any]:
    """Automated 5-check dual-loop firewall auditor (`check_firewall_audit`).

    Checks:
      1. Seed domain hard isolation (`train` vs `v1 2000-2099` vs `v2 2200-2299` vs `shadow 2900-2999`).
      2. Cross-set layout core SHA-256 zero-collision across all distinct tracks.
      3. Zero L3 leakage in `train` + strict L3 asset/parameter disjointness (scenes, surface materials,
         paints, row/pattern indices, language template IDs, scale, friction).
      4. Zero company scene textures (`category != "scene"`).
      5. Runtime schema & physical reachability validity (`Light`, `Camera`, `Imaging`, `physics`, `table_height`).
    """
    violations: list[str] = []
    check_status = {
        "seed_domain_isolation": True,
        "cross_set_hash_disjointness": True,
        "ood_l3_disjointness": True,
        "zero_company_textures": True,
        "runtime_schema_and_reachability": True,
    }

    def _fail(check_key: str, msg: str) -> None:
        check_status[check_key] = False
        violations.append(msg)

    # 1. Seed domain hard isolation
    seen_seeds: dict[int, str] = {}
    if seeds:
        for track, raw_s in seeds.items():
            s_list = [raw_s] if isinstance(raw_s, int) else list(raw_s)
            for s in s_list:
                try:
                    domain = validate_seed_domain(track, s)
                except ValueError as exc:
                    _fail("seed_domain_isolation", str(exc))
                    continue
                if s in seen_seeds and seen_seeds[s] != domain:
                    _fail(
                        "seed_domain_isolation",
                        f"Seed {s} reused across distinct domains: {seen_seeds[s]} vs {domain}",
                    )
                seen_seeds[s] = domain

    sets_map: dict[str, list[dict]] = {
        "train": list(train_layouts or []),
        "v1": list(v1_layouts or []),
        "v2": list(v2_layouts or []),
        "shadow": list(shadow_layouts or []),
    }

    # 2. Cross-set layout core SHA-256 zero-collision
    hashes_by_set: dict[str, set[str]] = {name: set() for name in sets_map}
    for name, lays in sets_map.items():
        for lay in lays:
            hashes_by_set[name].add(layout_core_hash(lay))

    set_names = list(sets_map.keys())
    for i in range(len(set_names)):
        for j in range(i + 1, len(set_names)):
            a, b = set_names[i], set_names[j]
            overlap = hashes_by_set[a] & hashes_by_set[b]
            if overlap:
                _fail(
                    "cross_set_hash_disjointness",
                    f"Exact layout core hash collision between {a} and {b}: {len(overlap)} colliding layout(s)",
                )

    # Load material library once
    clean_lib = {m["id"]: m for m in json.loads(appearance.LIBRARY.read_text(encoding="utf-8"))}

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
    l3_scales: list[float] = []
    l3_frictions: list[float] = []

    def _check_schema_and_textures(tag: str, lay: dict) -> None:
        if "Lights" in lay:
            _fail("runtime_schema_and_reachability", f"{tag} uses invalid key 'Lights' (must be 'Light')")
        if "Light" in lay and not isinstance(lay["Light"], dict):
            _fail("runtime_schema_and_reachability", f"{tag} 'Light' must be a dict")
        if "Camera" in lay:
            if not isinstance(lay["Camera"], dict):
                _fail("runtime_schema_and_reachability", f"{tag} 'Camera' must be a dict")
            else:
                for cname, coff in lay["Camera"].items():
                    if not isinstance(coff, dict) or "pos" not in coff or "ori" not in coff:
                        _fail("runtime_schema_and_reachability", f"{tag} Camera[{cname}] must contain 'pos' and 'ori'")
        if "Imaging" in lay:
            im = lay["Imaging"]
            if "noise_std" in im or "blur_sigma" in im:
                _fail("runtime_schema_and_reachability", f"{tag} Imaging uses deprecated keys")
            if "cameras" in im and (
                not isinstance(im["cameras"], list) or not all(isinstance(c, str) for c in im["cameras"])
            ):
                _fail("runtime_schema_and_reachability", f"{tag} Imaging.cameras must be list[str]")

        room = lay.get("Room") or {}
        th = room.get("table_height")
        if th is not None and float(th) < MIN_REACHABLE_TABLE_Z - 1e-6:
            _fail(
                "runtime_schema_and_reachability",
                f"{tag} table_height={th} below fixed-base reachability floor {MIN_REACHABLE_TABLE_Z}",
            )

        for _, cat, e in _iter_entries(lay, ("Rigid",)):
            phys = e.get("physics") or {}
            if "mass" in phys and float(phys["mass"]) <= 0:
                _fail("runtime_schema_and_reachability", f"{tag} {cat} has non-positive mass {phys['mass']}")
            if "center_of_mass" in phys:
                com = phys["center_of_mass"]
                if not isinstance(com, list | tuple) or len(com) != 3:
                    _fail("runtime_schema_and_reachability", f"{tag} {cat} center_of_mass must be 3-vector")
            if "static_friction" in phys and float(phys["static_friction"]) <= 0:
                _fail("runtime_schema_and_reachability", f"{tag} {cat} has non-positive static_friction")

        gen = lay.get("Generalization") or {}
        vis = gen.get("visual") or {}
        for _, mid in (vis.get("materials") or {}).items():
            if clean_lib.get(mid, {}).get("category") == "scene":
                _fail("zero_company_textures", f"{tag} uses company scene texture {mid}")
        for _, mid in (room.get("appearance_choice") or {}).items():
            if clean_lib.get(mid, {}).get("category") == "scene":
                _fail("zero_company_textures", f"{tag} Room.appearance_choice uses company scene texture {mid}")

    # Inspect train layouts
    for idx, lay in enumerate(sets_map["train"]):
        tag = f"train[{idx}]"
        _check_schema_and_textures(tag, lay)
        gen = lay.get("Generalization") or {}
        lvls = gen.get("levels") or {}
        for d in v1.DIMS:
            if int(lvls.get(d, 0)) > 2:
                _fail("ood_l3_disjointness", f"{tag} leaks L3 level: {d}=L{lvls[d]}")
        vis = gen.get("visual") or {}
        if vis.get("scene"):
            train_scenes.add(vis["scene"])
        for role, mid in (vis.get("materials") or {}).items():
            train_mats.setdefault(role, set()).add(mid)
        obj = gen.get("object") or {}
        train_paints.update(obj.get("actual_paints") or [])
        if "row_pattern_idx" in obj:
            train_row_ids.add(int(obj["row_pattern_idx"]))
        if "pattern_idx" in obj:
            train_pat_ids.add(int(obj["pattern_idx"]))
        lang_info = gen.get("language") or {}
        if lang_info.get("template_id"):
            tid = lang_info["template_id"]
            train_tids.add(tid)
            if tid in v1.EVAL_TEMPLATE_IDS or tid in V2_TEMPLATE_IDS:
                _fail("ood_l3_disjointness", f"{tag} uses held-out eval template {tid!r}")

    # Inspect all eval tracks (v1, v2, shadow)
    for track in ("v1", "v2", "shadow"):
        for idx, lay in enumerate(sets_map[track]):
            tag = f"{track}[{idx}]"
            _check_schema_and_textures(tag, lay)
            gen = lay.get("Generalization") or {}
            lvls = gen.get("levels") or {}
            vis = gen.get("visual") or {}
            if int(lvls.get("visual", 0)) == 3:
                if vis.get("scene"):
                    l3_scenes.add(vis["scene"])
                for role, mid in (vis.get("materials") or {}).items():
                    l3_mats.setdefault(role, set()).add(mid)
            obj = gen.get("object") or {}
            if int(lvls.get("object", 0)) == 3:
                if gen.get("task") != "g1d_sort_blocks_by_color":
                    l3_paints.update(obj.get("actual_paints") or [])
                if "row_pattern_idx" in obj:
                    l3_row_ids.add(int(obj["row_pattern_idx"]))
                if "pattern_idx" in obj:
                    l3_pat_ids.add(int(obj["pattern_idx"]))
                if "scale" in obj and gen.get("task") != "g1d_build_block_pattern":
                    l3_scales.append(float(obj["scale"]))
                if obj.get("friction") is not None:
                    l3_frictions.append(float(obj["friction"]))
            lang_info = gen.get("language") or {}
            if int(lvls.get("language", 0)) == 3 and lang_info.get("language_mode") != "ref":
                if lang_info.get("template_id"):
                    l3_lex_tids.add(lang_info["template_id"])

    # 3. Disjointness checks between train and L3
    if train_scenes & l3_scenes:
        _fail("ood_l3_disjointness", f"Scene overlap train vs L3: {sorted(train_scenes & l3_scenes)}")
    for role in appearance.ROLES:
        ov = train_mats[role] & l3_mats[role]
        if ov:
            _fail("ood_l3_disjointness", f"Material overlap ({role}) train vs L3: {sorted(ov)}")
    if train_paints & l3_paints:
        _fail("ood_l3_disjointness", f"Paint overlap train vs L3: {sorted(train_paints & l3_paints)}")
    if train_row_ids & l3_row_ids:
        _fail("ood_l3_disjointness", f"row_pattern_idx overlap train vs L3: {sorted(train_row_ids & l3_row_ids)}")
    if train_pat_ids & l3_pat_ids:
        _fail("ood_l3_disjointness", f"pattern_idx overlap train vs L3: {sorted(train_pat_ids & l3_pat_ids)}")
    if train_tids & l3_lex_tids:
        _fail("ood_l3_disjointness", f"Language template overlap train vs L3: {sorted(train_tids & l3_lex_tids)}")
    bad_scales = [s for s in l3_scales if v1.OBJECT_SCALE_L2[0] <= s <= v1.OBJECT_SCALE_L2[1]]
    if bad_scales:
        _fail("ood_l3_disjointness", f"L3 scale inside L2 range {v1.OBJECT_SCALE_L2}: {bad_scales[:5]}")
    bad_frics = [f for f in l3_frictions if v1.OBJECT_FRICTION_L2[0] <= f <= v1.OBJECT_FRICTION_L2[1]]
    if bad_frics:
        _fail("ood_l3_disjointness", f"L3 friction inside L2 range {v1.OBJECT_FRICTION_L2}: {bad_frics[:5]}")

    return {
        "passed": len(violations) == 0,
        "checks": check_status,
        "violations": violations,
        "summary": {
            "counts": {k: len(v) for k, v in sets_map.items()},
            "unique_hashes": {k: len(v) for k, v in hashes_by_set.items()},
            "train_scenes": sorted(train_scenes),
            "l3_scenes": sorted(l3_scenes),
            "train_paints": sorted(train_paints),
            "l3_paints": sorted(l3_paints),
        },
    }


def _load_layouts_from_dir(root_dir: Path) -> tuple[list[dict], list[int]]:
    """Load all layout JSONs and discovered seed directory integers under `root_dir`."""
    layouts: list[dict] = []
    found_seeds: set[int] = set()
    for p in sorted(root_dir.rglob("*.json")):
        if p.name == "split.json" or p.name.startswith("manifest_"):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "Rigid" in data and "Room" in data:
            layouts.append(data)
            if p.parent.name.isdigit():
                found_seeds.add(int(p.parent.name))
    return layouts, sorted(found_seeds)


# ------------------------------------------------------------------ CLI Entry Point
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate g1d_blocks@v2.0 layouts (seed strictly 2200-2299)")
    p_gen.add_argument("--tasks", nargs="+", default=list(v1.ALL_TASKS), choices=list(v1.ALL_TASKS))
    p_gen.add_argument("--out", type=Path, required=True, help="Isolated output directory (e.g. eval_private/v2)")
    p_gen.add_argument("--seed", type=int, default=2200, help="Benchmark seed (must be in 2200-2299)")
    p_gen.add_argument("--lang", choices=("en", "zh"), default="en")

    p_aud = sub.add_parser("audit", help="Run check_firewall_audit() across layout directories")
    p_aud.add_argument("--train-dir", type=Path, help="Training layouts root directory")
    p_aud.add_argument("--v1-dir", type=Path, help="g1d_blocks@v1 layouts root directory")
    p_aud.add_argument("--v2-dir", type=Path, help="g1d_blocks@v2 layouts root directory")
    p_aud.add_argument("--shadow-dir", type=Path, help="g1d_blocks@v1_shadow layouts root directory")
    p_aud.add_argument("--json-out", type=Path, help="Optional path to save audit JSON report")

    args = parser.parse_args(argv)

    if args.cmd == "generate":
        validate_seed_domain("bench_v2", args.seed)
        _validate_isolated_out_dir(args.out)
        items, manifest = generate_bench_v2(args.tasks, args.seed, lang=args.lang)
        v1._write_layouts(args.out, args.seed, items, split="eval_v2_private", manifest=manifest)
        print(
            f"wrote {len(items)} g1d_blocks@v2.0 layouts "
            f"(scored={manifest['scored_layouts']}, recovery={manifest['unscored_layouts']}) "
            f"under {args.out} (seed {args.seed})"
        )
        return 0

    if args.cmd == "audit":
        loaded: dict[str, list[dict]] = {}
        seeds: dict[str, list[int]] = {}
        for key, dpath in (
            ("train", args.train_dir),
            ("v1", args.v1_dir),
            ("v2", args.v2_dir),
            ("shadow", args.shadow_dir),
        ):
            if dpath is not None:
                lays, s_list = _load_layouts_from_dir(dpath)
                loaded[key] = lays
                if s_list:
                    seeds[key] = s_list
        report = check_firewall_audit(
            train_layouts=loaded.get("train"),
            v1_layouts=loaded.get("v1"),
            v2_layouts=loaded.get("v2"),
            shadow_layouts=loaded.get("shadow"),
            seeds=seeds or None,
        )
        txt = json.dumps(report, indent=2, ensure_ascii=False)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if report["passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
