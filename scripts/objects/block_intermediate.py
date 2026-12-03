"""New non-prehensile and Tier-3 transitional intermediate G1-D block tasks (stdlib only at import).

Forms a coherent 4-tier G1-D block manipulation ladder bridging atomic skills and sorting to
long-horizon 2D/3D pattern construction (`g1d_build_block_pattern`):

    Tier 1 (Atomic + New Non-Prehensile):
        g1d_push_block_to_zone      Push a named block across the table into a visual-only target zone
                                    (Geometry, physics.collision=False) with zero-lift anti-cheating (< 15 mm).
    Tier 3 (Transitional Intermediate):
        g1d_build_block_tower       Stack 3-4 named blocks vertically in a specified bottom-to-top order.
        g1d_copy_block_row_by_card  Read a printed 1D row card and line up 3-4 matching blocks left-to-right.
        g1d_assemble_block_arch     Place two upright pillars and span a lintel plank across both tops.

All constants, disjoint train/OOD paint pools, row pattern definitions, and pure-Python layout
builders live here so tasks, experts (`scripts/g1d/block_intermediate_demo.py`), plugins, and
the 5D x 4L layout generator (`scripts/g1d/g1d_blocks_layouts.py`) share one source of truth.
"""

from __future__ import annotations

import math

TASKS = (
    "g1d_push_block_to_zone",
    "g1d_build_block_tower",
    "g1d_copy_block_row_by_card",
    "g1d_assemble_block_arch",
)

# Strictly disjoint train vs held-out L3 OOD paints (exact indices into make_wood_blocks.PALETTE)
TRAIN_PAINTS = {"blue": 1, "red": 2, "green": 4, "yellow": 5, "pink": 7}
EVAL_OOD_PAINTS = {"natural": 0, "orange-red": 3, "orange": 6}
ALL_PAINTS = {**TRAIN_PAINTS, **EVAL_OOD_PAINTS}

PAINT_ZH = {
    "natural": "原木色",
    "blue": "蓝色",
    "red": "红色",
    "orange-red": "橘红色",
    "green": "绿色",
    "yellow": "黄色",
    "orange": "橙色",
    "pink": "粉色",
}
PAINT_EN = {
    "natural": "natural wood",
    "blue": "blue",
    "red": "red",
    "orange-red": "orange-red",
    "green": "green",
    "yellow": "yellow",
    "orange": "orange",
    "pink": "pink",
}

SHAPE_ZH = {
    "wood_block_cube": "正方体积木",
    "wood_block_cuboid": "长方体积木",
    "wood_block_short_cylinder": "矮圆柱积木",
    "wood_block_cylinder": "高圆柱积木",
    "wood_block_tile": "薄方片积木",
    "wood_block_half_cylinder": "半圆柱积木",
    "wood_block_small_prism": "小三角棱柱积木",
    "wood_block_prism": "三角棱柱积木",
    "wood_block_plank": "长木板积木",
    "wood_block_short_plank": "短木板积木",
    "wood_block_arch": "拱门积木",
}
SHAPE_EN = {
    "wood_block_cube": "cube block",
    "wood_block_cuboid": "cuboid block",
    "wood_block_short_cylinder": "short cylinder block",
    "wood_block_cylinder": "tall cylinder block",
    "wood_block_tile": "flat tile block",
    "wood_block_half_cylinder": "half-cylinder block",
    "wood_block_small_prism": "small prism block",
    "wood_block_prism": "prism block",
    "wood_block_plank": "long plank block",
    "wood_block_short_plank": "short plank block",
    "wood_block_arch": "arch block",
}

# Shape sets
PUSH_SHAPES = ("wood_block_cube", "wood_block_short_cylinder", "wood_block_cuboid", "wood_block_tile")
TOWER_BASE_SHAPES = ("wood_block_cube", "wood_block_short_cylinder", "wood_block_cuboid")
TOWER_TOP_SHAPES = (
    "wood_block_cube",
    "wood_block_short_cylinder",
    "wood_block_tile",
    "wood_block_half_cylinder",
    "wood_block_small_prism",
)
ROW_SHAPES = ("wood_block_cube", "wood_block_short_cylinder", "wood_block_tile", "wood_block_half_cylinder")
ARCH_PILLAR_SHAPES = ("wood_block_cube", "wood_block_short_cylinder")
ARCH_LINTEL_SHAPES = ("wood_block_plank", "wood_block_short_plank")

# Workspace geometry (aligned with Shenzhen 1.20 x 0.60 x 0.75 m table, front edge y=-0.60)
SIDE_X = (0.125, 0.19)
SCATTER_Y = (-0.52, -0.37)
FLAT_Y = (-0.49, -0.38)
GAP = 0.015
GRASP_YAW = 20.0

# Push task constants
ZONE = ("block_zone", 0)
ZONE_SIZE = (0.090, 0.090, 0.0006)  # 90 mm visual-only pad
PUSH_ZONE_X = (-0.05, 0.05)
PUSH_ZONE_Y = (-0.48, -0.42)  # verified G1-D planar push reach at tabletop height (y > -0.40 hits wrist reach limit)
PUSH_DIST = (0.09, 0.14)  # start-to-zone planar push distance (m)
PUSH_ZONE_RADIUS = 0.030  # task check radius (m)
PUSH_STRICT_RADIUS = 0.025  # strict plugin radius (m)
PUSH_MAX_LIFT = 0.015  # m: strict zero-lift anti-cheating ceiling

# Tower task constants
TOWER_XY = (0.0, -0.42)
TOWER_CLEAR = 0.08

# Row-by-card task constants
ROW_CARD_CATEGORY = "block_row_card"
ROW_CARD_XY = (0.0, -0.26)
ROW_XY = (0.0, -0.42)
ROW_STEP = 0.045
ROW_GAP = (0.034, 0.068)
ROW_Y_TOL = 0.015

# Arch task constants
ARCH_XY = (0.0, -0.42)
ARCH_SPAN_LONG = 0.050  # for 90 mm plank (30 mm cubes at +-25 mm -> 20 mm opening, full overlap)
ARCH_SPAN_SHORT = 0.042  # for 60 mm short_plank (30 mm cubes at +-21 mm -> 12 mm opening, 24 mm overlap/side)
ARCH_SPAN_RANGE_LONG = (0.036, 0.064)
ARCH_SPAN_RANGE_SHORT = (0.032, 0.054)

# 12 deterministic 1D row patterns for g1d_copy_block_row_by_card:
#   Indices 0..7  -> Train split (uses TRAIN_PAINTS only)
#   Indices 8..11 -> Held-out L3 OOD split (novel compositions + EVAL_OOD_PAINTS)
ROW_PATTERNS = [
    # --- Train 3-block rows (0..5) ---
    {
        "name": "row_rgb_cubes",
        "split": "train",
        "pieces": [("wood_block_cube", 2), ("wood_block_cube", 4), ("wood_block_cube", 1)],
    },
    {
        "name": "row_ybp_mixed",
        "split": "train",
        "pieces": [
            ("wood_block_short_cylinder", 5),
            ("wood_block_cube", 1),
            ("wood_block_tile", 7),
        ],
    },
    {
        "name": "row_bry_cyl",
        "split": "train",
        "pieces": [
            ("wood_block_cube", 1),
            ("wood_block_half_cylinder", 2),
            ("wood_block_short_cylinder", 5),
        ],
    },
    {
        "name": "row_gyp_tiles",
        "split": "train",
        "pieces": [
            ("wood_block_tile", 4),
            ("wood_block_cube", 5),
            ("wood_block_short_cylinder", 7),
        ],
    },
    {
        "name": "row_prb_dome",
        "split": "train",
        "pieces": [
            ("wood_block_cube", 7),
            ("wood_block_cube", 2),
            ("wood_block_half_cylinder", 1),
        ],
    },
    {
        "name": "row_yrg_mixed",
        "split": "train",
        "pieces": [
            ("wood_block_short_cylinder", 5),
            ("wood_block_tile", 2),
            ("wood_block_cube", 4),
        ],
    },
    # --- Train 4-block rows (6..7) ---
    {
        "name": "row4_bryg",
        "split": "train",
        "pieces": [
            ("wood_block_cube", 1),
            ("wood_block_short_cylinder", 2),
            ("wood_block_cube", 5),
            ("wood_block_tile", 4),
        ],
    },
    {
        "name": "row4_pybr",
        "split": "train",
        "pieces": [
            ("wood_block_short_cylinder", 7),
            ("wood_block_cube", 5),
            ("wood_block_half_cylinder", 1),
            ("wood_block_cube", 2),
        ],
    },
    # --- Held-out L3 OOD rows (8..11): strictly uses EVAL_OOD_PAINTS ---
    {
        "name": "row_ood_nop",
        "split": "eval",
        "pieces": [
            ("wood_block_cube", 0),
            ("wood_block_short_cylinder", 3),
            ("wood_block_cube", 6),
        ],
    },
    {
        "name": "row_ood_pon",
        "split": "eval",
        "pieces": [
            ("wood_block_tile", 6),
            ("wood_block_cube", 3),
            ("wood_block_half_cylinder", 0),
        ],
    },
    {
        "name": "row4_ood_onpo",
        "split": "eval",
        "pieces": [
            ("wood_block_cube", 3),
            ("wood_block_short_cylinder", 0),
            ("wood_block_cube", 6),
            ("wood_block_tile", 3),
        ],
    },
    {
        "name": "row4_ood_pnon",
        "split": "eval",
        "pieces": [
            ("wood_block_short_cylinder", 6),
            ("wood_block_tile", 0),
            ("wood_block_half_cylinder", 3),
            ("wood_block_cube", 0),
        ],
    },
]

TRAIN_ROW_INDICES = tuple(i for i, p in enumerate(ROW_PATTERNS) if p["split"] == "train")
EVAL_ROW_INDICES = tuple(i for i, p in enumerate(ROW_PATTERNS) if p["split"] == "eval")


def paint_name(paint_idx: int) -> str:
    return next(k for k, v in ALL_PAINTS.items() if v == paint_idx)


def block_phrase(cat: str, paint_idx: int, lang: str = "en", detailed: bool = False) -> str:
    pname = paint_name(paint_idx)
    if lang == "zh":
        p = PAINT_ZH[pname]
        s = SHAPE_ZH[cat] if detailed else SHAPE_ZH[cat].removesuffix("积木") + "积木"
        return f"{p}的{s}" if detailed else f"{p}{s}"
    p = PAINT_EN[pname]
    s = SHAPE_EN[cat] if detailed else SHAPE_EN[cat].removesuffix(" block") + " block"
    return f"{p} wooden {s}" if detailed else f"{p} {s}"


def row_labels(pattern: dict) -> list[str]:
    return [f"block_{i}" for i in range(len(pattern["pieces"]))]


def row_groups(pattern: dict) -> list[int]:
    keys = list(pattern["pieces"])
    return [keys.index(k) for k in keys]


def row_slots(n: int, center: tuple[float, float] = ROW_XY, step: float = ROW_STEP) -> list[tuple[float, float]]:
    half = (n - 1) / 2.0
    return [(round(center[0] + (i - half) * step, 4), float(center[1])) for i in range(n)]


def arch_span(lintel_cat: str, scale: float = 1.0) -> float:
    base = ARCH_SPAN_LONG if lintel_cat == "wood_block_plank" else ARCH_SPAN_SHORT
    return round(base * float(scale), 5)


def arch_span_range(lintel_cat: str, scale: float = 1.0) -> tuple[float, float]:
    lo, hi = ARCH_SPAN_RANGE_LONG if lintel_cat == "wood_block_plank" else ARCH_SPAN_RANGE_SHORT
    s = float(scale)
    return (round(lo * s, 5), round(hi * s, 5))


def _sizes() -> dict[str, tuple[float, float, float]]:
    from scripts.objects.block_patterns import SIZES

    return SIZES


def _grip_turn(rng, cat: str, xy: tuple[float, float], yaw_jitter: float = GRASP_YAW) -> float:
    from scripts.objects.block_patterns import YAW_PERIOD, grip_yaw

    period = YAW_PERIOD[cat]
    if not period:
        return rng.uniform(0.0, 360.0)
    return grip_yaw(*xy) - 90.0 + rng.uniform(-yaw_jitter, yaw_jitter) + period * rng.randrange(360 // period)


def _point_to_seg_dist(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    px, py = pt
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def scatter_blocks(
    rng,
    blocks: list[tuple[str, int]],
    taken: list[tuple[tuple[float, float], float]] = (),
    *,
    side_x: tuple[float, float] = SIDE_X,
    scatter_y: tuple[float, float] = SCATTER_Y,
    flat_y: tuple[float, float] = FLAT_Y,
    gap: float = GAP,
) -> list[tuple[float, float]] | None:
    """Scatter `[(category, side)]` clear of each other and of `taken` `[(xy, radius)]`."""
    sizes = _sizes()
    placed = list(taken)
    out = []
    for cat, side in blocks:
        w, d, h = sizes[cat]
        radius = math.hypot(w, d) / 2.0
        ys = flat_y if h < 0.02 else scatter_y
        for _ in range(600):
            s = side or rng.choice((-1, 1))
            xy = (s * rng.uniform(*side_x), rng.uniform(*ys))
            if all(math.dist(xy, q) >= radius + r + gap for q, r in placed):
                break
        else:
            return None
        placed.append((xy, radius))
        out.append(xy)
    return out


def _choose_distractors(
    drng,
    pool: list[tuple[str, int]],
    used: set[tuple[str, int]],
    n_distractors: int,
    *,
    minimal_pair: bool = False,
) -> list[tuple[str, int]]:
    """Sample up to `n_distractors` blocks from `pool` not in `used`.
    When `minimal_pair=True`, prioritize candidates sharing either shape or paint with a target block."""
    avail = [x for x in pool if x not in used]
    k = min(max(0, n_distractors), len(avail))
    if k == 0:
        return []
    if minimal_pair and used:
        used_cats = {c for c, _ in used}
        used_paints = {p for _, p in used}
        pairs = [x for x in avail if (x[0] in used_cats) ^ (x[1] in used_paints)]
        if len(pairs) >= k:
            return drng.sample(pairs, k)
        rem = [x for x in avail if x not in pairs]
        return pairs + drng.sample(rem, k - len(pairs))
    return drng.sample(avail, k)


def _place_rigid_blocks(
    rng,
    entry,
    blocks: list[tuple[str, int, str, int]],
    taken: list[tuple[tuple[float, float], float]] = (),
    *,
    side_x: tuple[float, float] = SIDE_X,
    scatter_y: tuple[float, float] = SCATTER_Y,
    flat_y: tuple[float, float] = FLAT_Y,
    yaw_jitter: float = GRASP_YAW,
    distractors: list[tuple[str, int, str, int]] = (),
    distractor_rng=None,
) -> dict[str, list[dict]]:
    """Place target `blocks` using `rng` first, then append `distractors` using `distractor_rng` (or `rng`) so
    matched-counterfactual layouts keep bit-identical target block poses regardless of distractor count."""
    sizes = _sizes()
    for _ in range(120):
        spots = scatter_blocks(
            rng,
            [(c, s) for c, _, _, s in blocks],
            taken,
            side_x=side_x,
            scatter_y=scatter_y,
            flat_y=flat_y,
        )
        if spots is not None:
            break
    else:
        raise RuntimeError(f"no room for {[lbl for _, _, lbl, _ in blocks]}")
    rigid: dict[str, list[dict]] = {}
    placed = list(taken)
    for (cat, paint, label, _), xy in zip(blocks, spots):
        w, d, _ = sizes[cat]
        placed.append((xy, math.hypot(w, d) / 2.0))
        rigid.setdefault(cat, []).append(entry(cat, paint, label, xy, _grip_turn(rng, cat, xy, yaw_jitter)))

    if distractors:
        drng = distractor_rng if distractor_rng is not None else rng
        for cat, paint, label, side in distractors:
            w, d, h = sizes[cat]
            rad = math.hypot(w, d) / 2.0
            ys = flat_y if h < 0.02 else scatter_y
            for _ in range(600):
                s = side or drng.choice((-1, 1))
                xy = (s * drng.uniform(*side_x), drng.uniform(*ys))
                if all(math.dist(xy, q) >= rad + r + GAP for q, r in placed):
                    placed.append((xy, rad))
                    rigid.setdefault(cat, []).append(
                        entry(cat, paint, label, xy, _grip_turn(drng, cat, xy, yaw_jitter))
                    )
                    break
    return rigid


def push_to_zone(
    rng,
    rigid_entry,
    geometry_entry,
    *,
    paints: tuple[int, ...] = tuple(TRAIN_PAINTS.values()),
    n_distractors: int = 1,
    zone_x: tuple[float, float] = PUSH_ZONE_X,
    zone_y: tuple[float, float] = PUSH_ZONE_Y,
    push_dist: tuple[float, float] = PUSH_DIST,
    yaw_jitter: float = 15.0,
    distractor_rng=None,
    minimal_pair: bool = False,
) -> dict[str, dict[str, list[dict]]]:
    """Layout for g1d_push_block_to_zone: visual-only Geometry `zone` + target Rigid block + distractors
    guaranteed clear of the push corridor from start to zone (and behind the block for pusher approach)."""
    sizes = _sizes()
    pool = [(c, p) for c in PUSH_SHAPES for p in paints]
    t_cat, t_paint = rng.choice(pool)
    tw, td, _ = sizes[t_cat]
    t_rad = math.hypot(tw, td) / 2.0

    # Choose side (-1 left arm pushes +X toward centre; +1 right arm pushes -X toward centre)
    side = rng.choice((-1, 1))
    zx = rng.uniform(max(zone_x[0], -0.02), zone_x[1]) if side < 0 else rng.uniform(zone_x[0], min(zone_x[1], 0.02))
    zy = rng.uniform(*zone_y)
    zone_xy = (round(zx, 4), round(zy, 4))

    for _ in range(300):
        dist = rng.uniform(*push_dist)
        ang = rng.uniform(-0.25, 0.25)  # mostly along +/-X toward zone
        bx = zone_xy[0] + side * dist * math.cos(ang)
        by = zone_xy[1] + dist * math.sin(ang)
        if 0.08 <= abs(bx) <= 0.195 and -0.51 <= by <= -0.415:
            block_xy = (round(bx, 4), round(by, 4))
            break
    else:
        block_xy = (round(zone_xy[0] + side * 0.115, 4), zone_xy[1])

    # Corridor segment extends 6.5 cm behind start block so the pusher blade approaches collision-free
    ux = (zone_xy[0] - block_xy[0]) / max(1e-6, math.dist(block_xy, zone_xy))
    uy = (zone_xy[1] - block_xy[1]) / max(1e-6, math.dist(block_xy, zone_xy))
    corridor_a = (block_xy[0] - ux * 0.065, block_xy[1] - uy * 0.065)
    corridor_b = zone_xy
    corridor_clear = t_rad + 0.055

    # Target yaw roughly aligned with push axis
    push_yaw = math.degrees(math.atan2(uy, ux)) + rng.uniform(-yaw_jitter, yaw_jitter)
    rigid: dict[str, list[dict]] = {t_cat: [rigid_entry(t_cat, t_paint, "target_block", block_xy, push_yaw)]}

    drng = distractor_rng if distractor_rng is not None else rng
    dist_choices = _choose_distractors(drng, pool, {(t_cat, t_paint)}, n_distractors, minimal_pair=minimal_pair)
    placed = [(block_xy, t_rad), (zone_xy, 0.06)]
    for j, (d_cat, d_paint) in enumerate(dist_choices):
        dw, dd, dh = sizes[d_cat]
        dr = math.hypot(dw, dd) / 2.0
        ys = FLAT_Y if dh < 0.02 else SCATTER_Y
        for _ in range(500):
            s = drng.choice((-1, 1))
            xy = (s * drng.uniform(*SIDE_X), drng.uniform(*ys))
            if (
                all(math.dist(xy, q) >= dr + r + GAP for q, r in placed)
                and _point_to_seg_dist(xy, corridor_a, corridor_b) >= corridor_clear + dr
            ):
                placed.append((xy, dr))
                rigid.setdefault(d_cat, []).append(
                    rigid_entry(d_cat, d_paint, f"other_{j}", xy, _grip_turn(drng, d_cat, xy, yaw_jitter))
                )
                break

    geometry = {ZONE[0]: [geometry_entry(ZONE[0], ZONE[1], "zone", zone_xy, 0.0)]}
    return {"Rigid": rigid, "Geometry": geometry}


def build_tower(
    rng,
    entry,
    *,
    n_layers: int | None = None,
    paints: tuple[int, ...] = tuple(TRAIN_PAINTS.values()),
    n_distractors: int = 1,
    side_x: tuple[float, float] = SIDE_X,
    scatter_y: tuple[float, float] = SCATTER_Y,
    yaw_jitter: float = GRASP_YAW,
    distractor_rng=None,
    minimal_pair: bool = False,
) -> dict[str, list[dict]]:
    """Layout for g1d_build_block_tower: `n_layers` (3 or 4) distinct blocks (`block_0` bottom .. top)
    + `n_distractors` (`distractor_0..`)."""
    layers = n_layers if n_layers is not None else rng.choice((3, 4))
    if layers < 3 or layers > 4:
        raise ValueError(f"n_layers must be 3 or 4, got {layers}")
    base_pool = [(c, p) for c in TOWER_BASE_SHAPES for p in paints]
    top_pool = [(c, p) for c in TOWER_TOP_SHAPES for p in paints]
    # Use distinct paints whenever the paint pool is large enough so colour-only order instructions are unambiguous
    if len(paints) >= layers:
        chosen_paints = rng.sample(list(paints), layers)
        tower_blocks = [(rng.choice(TOWER_BASE_SHAPES), p) for p in chosen_paints[:-1]]
        tower_blocks.append((rng.choice(TOWER_TOP_SHAPES), chosen_paints[-1]))
    else:
        base_choices = rng.sample(base_pool, layers - 1)
        top_choice = rng.choice([x for x in top_pool if x not in base_choices])
        tower_blocks = [*base_choices, top_choice]

    drng = distractor_rng if distractor_rng is not None else rng
    used = set(tower_blocks)
    dist_pool = [(c, p) for c in TOWER_TOP_SHAPES for p in paints]
    distractors = _choose_distractors(drng, dist_pool, used, n_distractors, minimal_pair=minimal_pair)

    specs = [(cat, paint, f"block_{i}", -1 if i % 2 == 0 else 1) for i, (cat, paint) in enumerate(tower_blocks)]
    dist_specs = [(cat, paint, f"distractor_{j}", 0) for j, (cat, paint) in enumerate(distractors)]
    return _place_rigid_blocks(
        rng,
        entry,
        specs,
        taken=[(TOWER_XY, TOWER_CLEAR)],
        side_x=side_x,
        scatter_y=scatter_y,
        yaw_jitter=yaw_jitter,
        distractors=dist_specs,
        distractor_rng=drng,
    )


def copy_row_by_card(
    rng,
    entry,
    *,
    pattern_idx: int | None = None,
    split: str = "train",
    n_distractors: int = 1,
    distractor_paints: tuple[int, ...] | None = None,
    side_x: tuple[float, float] = SIDE_X,
    scatter_y: tuple[float, float] = SCATTER_Y,
    yaw_jitter: float = GRASP_YAW,
    distractor_rng=None,
    minimal_pair: bool = False,
) -> dict[str, list[dict]]:
    """Layout for g1d_copy_block_row_by_card: visual row card + pattern blocks (`block_0..`) + distractors."""
    if pattern_idx is None:
        indices = TRAIN_ROW_INDICES if split == "train" else EVAL_ROW_INDICES
        pattern_idx = rng.choice(indices)
    pattern = ROW_PATTERNS[pattern_idx]
    pieces = pattern["pieces"]
    n = len(pieces)
    used = set(pieces)
    dpaints = (
        distractor_paints
        if distractor_paints is not None
        else (tuple(TRAIN_PAINTS.values()) if pattern["split"] == "train" else tuple(EVAL_OOD_PAINTS.values()))
    )
    drng = distractor_rng if distractor_rng is not None else rng
    dist_pool = [(c, p) for c in ROW_SHAPES for p in dpaints]
    distractors = _choose_distractors(drng, dist_pool, used, n_distractors, minimal_pair=minimal_pair)

    # Leftmost block on left side, rightmost on right side, middle blocks balanced
    specs = []
    for i, (cat, paint) in enumerate(pieces):
        side = -1 if i == 0 else (1 if i == n - 1 else (-1 if i < n / 2 else 1))
        specs.append((cat, paint, f"block_{i}", side))
    dist_specs = [(cat, paint, f"distractor_{j}", 0) for j, (cat, paint) in enumerate(distractors)]

    taken = [(ROW_CARD_XY, 0.085), (ROW_XY, 0.08)]
    rigid = {ROW_CARD_CATEGORY: [entry(ROW_CARD_CATEGORY, pattern_idx, "card", ROW_CARD_XY, 0.0)]}
    blocks_rigid = _place_rigid_blocks(
        rng,
        entry,
        specs,
        taken=taken,
        side_x=side_x,
        scatter_y=scatter_y,
        yaw_jitter=yaw_jitter,
        distractors=dist_specs,
        distractor_rng=drng,
    )
    for cat, entries in blocks_rigid.items():
        rigid.setdefault(cat, []).extend(entries)
    return rigid


def assemble_arch(
    rng,
    entry,
    *,
    paints: tuple[int, ...] = tuple(TRAIN_PAINTS.values()),
    n_distractors: int = 1,
    lintel_cat: str | None = None,
    side_x: tuple[float, float] = SIDE_X,
    scatter_y: tuple[float, float] = SCATTER_Y,
    yaw_jitter: float = GRASP_YAW,
    distractor_rng=None,
    minimal_pair: bool = False,
) -> dict[str, list[dict]]:
    """Layout for g1d_assemble_block_arch: `pillar_left`, `pillar_right`, `lintel` + distractors."""
    p_cat = rng.choice(ARCH_PILLAR_SHAPES)
    l_cat = lintel_cat or rng.choice(ARCH_LINTEL_SHAPES)
    if len(paints) >= 2:
        p_paint, l_paint = rng.sample(list(paints), 2)
    else:
        p_paint = l_paint = paints[0]
    used = {(p_cat, p_paint), (l_cat, l_paint)}
    drng = distractor_rng if distractor_rng is not None else rng
    dist_pool = [(c, p) for c in ROW_SHAPES for p in paints]
    distractors = _choose_distractors(drng, dist_pool, used, n_distractors, minimal_pair=minimal_pair)

    specs = [
        (p_cat, p_paint, "pillar_left", -1),
        (p_cat, p_paint, "pillar_right", 1),
        (l_cat, l_paint, "lintel", rng.choice((-1, 1))),
    ]
    dist_specs = [(cat, paint, f"distractor_{j}", 0) for j, (cat, paint) in enumerate(distractors)]
    return _place_rigid_blocks(
        rng,
        entry,
        specs,
        taken=[(ARCH_XY, 0.085)],
        side_x=side_x,
        scatter_y=scatter_y,
        yaw_jitter=yaw_jitter,
        distractors=dist_specs,
        distractor_rng=drng,
    )
