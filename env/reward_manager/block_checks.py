"""Checks of the atomic block tasks (scripts/objects/block_atomic.py), numpy only: func_parser's is_block_* read the
poses and call these, the collection plugins call them on recorded poses with tighter tolerances.

Poses are a centre (x, y, z) and a 3x3 rotation; sizes are a block's model extents (X, Y, Z: block_patterns.SIZES).
"""

from itertools import permutations, product

import numpy as np

from env.reward_manager.pattern_match import wrap_deg, yaw_of


def tilt_deg(rot):
    """How far a block's local Z is off vertical."""
    return float(np.degrees(np.arccos(np.clip(np.asarray(rot, float)[2, 2], -1.0, 1.0))))


def placed_on(pos, rot, size, mark, table_z, radius, tilt=10.0):
    """A block (centre `pos`) resting upright on the table or a flat mark there, its centre within `radius` of `mark`
    (x, y) horizontally."""
    pos = np.asarray(pos, float)
    resting = abs(pos[2] - (table_z + size[2] / 2)) < 0.006  # a thin mark under it, at most a few mm
    return bool(np.linalg.norm(pos[:2] - np.asarray(mark, float)[:2]) < radius and resting and tilt_deg(rot) < tilt)


def stacked_on(top_pos, top_rot, top_size, base_pos, base_size, xy_tol, z_tol, tilt=10.0):
    """Block `top` resting upright on block `base`: centre over the base's within `xy_tol`, its bottom on the base's
    top within `z_tol`."""
    top_pos, base_pos = np.asarray(top_pos, float), np.asarray(base_pos, float)
    gap = (top_pos[2] - top_size[2] / 2) - (base_pos[2] + base_size[2] / 2)
    over = np.linalg.norm(top_pos[:2] - base_pos[:2])
    return bool(over < xy_tol and abs(gap) < z_tol and tilt_deg(top_rot) < tilt)


def lift_height(pos, size, table_z):
    """Height of a block's bottom above the table (m, >= 0)."""
    return float(max(0.0, np.asarray(pos, float)[2] - float(size[2]) / 2.0 - float(table_z)))


def lifted(pos, size, table_z, height):
    """A block's bottom at least `height` above the table."""
    return bool(np.asarray(pos, float)[2] - size[2] / 2 - table_z > height)


def yaw_aligned(rot, axis_deg, period, tol):
    """A block's local X (its long side) within `tol` deg of the world yaw `axis_deg`, mod `period`."""
    return bool(abs(wrap_deg(np.degrees(yaw_of(np.asarray(rot, float))) - axis_deg, period)) < tol)


def in_row(positions, rots, gap_range, y_tol, tilt=10.0):
    """Blocks standing in a row along world X in the given order (left to right, -X first): x increasing with each
    neighbour's centre `gap_range` (m, min / max) apart, all within `y_tol` of their mean y, upright."""
    p = np.asarray(positions, float)
    steps = np.diff(p[:, 0])
    return bool(
        np.all(steps > gap_range[0])
        and np.all(steps < gap_range[1])
        and np.all(np.abs(p[:, 1] - p[:, 1].mean()) < y_tol)
        and all(tilt_deg(r) < tilt for r in rots)
    )


def in_row_grouped(positions, rots, groups, gap_range, y_tol, tilt=10.0):
    """Like `in_row`, allowing blocks with the same `groups` id (identical shape + paint) to swap slots."""
    n = len(positions)
    if groups is None or len(set(groups)) == n:
        return in_row(positions, rots, gap_range, y_tol, tilt=tilt)
    by_group = {}
    for idx, g in enumerate(groups):
        by_group.setdefault(g, []).append(idx)
    group_lists = [by_group[g] for g in by_group]
    for combo in product(*(permutations(idxs) for idxs in group_lists)):
        perm = list(range(n))
        for orig_idxs, perm_idxs in zip(group_lists, combo):
            for dst, src in zip(orig_idxs, perm_idxs):
                perm[dst] = src
        if in_row([positions[i] for i in perm], [rots[i] for i in perm], gap_range, y_tol, tilt=tilt):
            return True
    return False


def arch_assembled(
    left_pos,
    left_rot,
    left_size,
    right_pos,
    right_rot,
    right_size,
    lintel_pos,
    lintel_rot,
    lintel_size,
    table_z,
    span_range=(0.032, 0.068),
    xy_tol=0.015,
    z_tol=0.008,
    tilt=10.0,
    yaw_tol=15.0,
):
    """Two upright pillars resting on `table_z` spaced within `span_range`, spanned horizontally by an upright
    lintel resting on top of both pillars (translation- and global-yaw-invariant, symmetric under pillar swap)."""
    lp, rp, tp = np.asarray(left_pos, float), np.asarray(right_pos, float), np.asarray(lintel_pos, float)
    if not (tilt_deg(left_rot) < tilt and tilt_deg(right_rot) < tilt and tilt_deg(lintel_rot) < tilt):
        return False
    left_rest = abs(lp[2] - (table_z + left_size[2] / 2.0)) < 0.006
    right_rest = abs(rp[2] - (table_z + right_size[2] / 2.0)) < 0.006
    if not (left_rest and right_rest):
        return False
    delta = rp[:2] - lp[:2]
    span = float(np.linalg.norm(delta))
    if not (span_range[0] < span < span_range[1]):
        return False
    left_top = lp[2] + left_size[2] / 2.0
    right_top = rp[2] + right_size[2] / 2.0
    if abs(left_top - right_top) >= z_tol:
        return False
    lintel_bot = tp[2] - lintel_size[2] / 2.0
    pillar_top = 0.5 * (left_top + right_top)
    if abs(lintel_bot - pillar_top) >= z_tol:
        return False
    mid = 0.5 * (lp[:2] + rp[:2])
    if float(np.linalg.norm(tp[:2] - mid)) >= xy_tol:
        return False
    axis_deg = float(np.degrees(np.arctan2(delta[1], delta[0])))
    return yaw_aligned(lintel_rot, axis_deg, 180, yaw_tol)
