"""Folding a flat towel in half onto its far edge (task g1d_fold_towel): the geometry the layouts
(scripts/g1d/build_asset.py), the task check (env/reward_manager/func_parser.py), the scripted expert
(scripts/g1d/scripted_demo.py) and the datagen plugin share. Numpy only.

Towel frame: the mesh's (scripts/objects/make_microfiber_towel.py), length along local X, width along local Y, centred
on the origin. On the table local -Y faces the robot; the near edge (local y = -width / 2) is folded over onto the
far edge (local y = +width / 2), so the fold line runs along local X through the middle.
"""

import numpy as np

TOWELS = {0: (0.30, 0.30), 1: (0.70, 0.30)}  # Garment/microfiber_towel index: (length, width), m
LAYOUT_TOWELS = (0,)  # the towels the layouts use: the 30 x 30 cm one
# Layouts (env frame of the ShenZhen lab config g1d_shenzhen_lab, as the office: the robot-side table edge at y -0.60,
# the robot root at y -0.73)
# the near edge's middle, before the jitter below: the hands grip ~2.5 cm in from it and lay it ~2.5 cm short of the
# far edge, both near the ends of their reach (scripts/g1d/scripted_demo.py, TOWEL_*)
NEAR_EDGE_Y = -0.555
CENTRE_X = {0: 0.04, 1: 0.02}  # m: the towel's centre x within +- this
EDGE_Y = 0.01  # m: the near edge's y within +- this of NEAR_EDGE_Y
YAW = 6.0  # deg: the towel turned within +- this about z
# Success, at the episode's end (the towel's own frame from its layout pose)
CORNER_TOL = 0.04  # m: each near corner this close (xy) to the far corner on its side
FAR_TOL = 0.03  # m: each far corner within this of where it started
DEPTH = (0.35, 0.65)  # the folded towel's extent along local Y, over its width
CROSSING = 0.01  # share of the folded half's nodes allowed below the half under it (beyond one rest offset)
REST_OFFSET = 0.0003  # m, the particle cloth's solid rest offset (runtime_config.json)
HALF_MARGIN = 0.02  # m: nodes this near the fold line belong to neither half in the layer-order check


def yaw_quat(deg):
    """wxyz quaternion of a turn by `deg` about z."""
    t = np.radians(deg) / 2
    return [float(np.cos(t)), 0.0, 0.0, float(np.sin(t))]


def rotation(quat):
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def to_world(points, pos, quat):
    return np.asarray(points, dtype=float) @ rotation(quat).T + np.asarray(pos, dtype=float)


def to_local(points, pos, quat):
    return (np.asarray(points, dtype=float) - np.asarray(pos, dtype=float)) @ rotation(quat)


def corners(rest_local):
    """Node indices of the corners: {"near_left", "near_right", "far_left", "far_right"} (left = local -X)."""
    out = {}
    for name, sx, sy in (("near_left", -1, -1), ("near_right", 1, -1), ("far_left", -1, 1), ("far_right", 1, 1)):
        out[name] = int(np.argmax(sx * rest_local[:, 0] + sy * rest_local[:, 1]))
    return out


def fold(rest_local, now_local):
    """Fold metrics of the towel's nodes now (local frame) against its flat start (local frame)."""
    c = corners(rest_local)
    gap = [
        float(np.linalg.norm(now_local[c[f"near_{s}"], :2] - now_local[c[f"far_{s}"], :2])) for s in ("left", "right")
    ]
    far_moved = [
        float(np.linalg.norm(now_local[c[f"far_{s}"], :2] - rest_local[c[f"far_{s}"], :2])) for s in ("left", "right")
    ]
    width = float(np.ptp(rest_local[:, 1]))
    return {"corner_gap_m": gap, "far_corner_moved_m": far_moved, "depth_ratio": float(np.ptp(now_local[:, 1])) / width}


def crossing(rest_local, now_local):
    """Share of the folded half's nodes below the bottom half's node nearest to them (xy) by more than one rest
    offset: the folded half went through the other."""
    top = np.flatnonzero(rest_local[:, 1] < -HALF_MARGIN)
    bottom = np.flatnonzero(rest_local[:, 1] > HALF_MARGIN)
    near = np.argmin(np.linalg.norm(now_local[top, None, :2] - now_local[None, bottom, :2], axis=-1), axis=1)
    gap = now_local[top, 2] - now_local[bottom[near], 2]
    return float((gap < -REST_OFFSET).mean())


def folded(rest_local, now_local):
    """(passed, metrics): near corners on the far ones, the far edge where it was, folded to about half its width
    and the folded half lying on the other (layer order)."""
    m = fold(rest_local, now_local)
    ok = (
        max(m["corner_gap_m"]) < CORNER_TOL
        and max(m["far_corner_moved_m"]) < FAR_TOL
        and DEPTH[0] < m["depth_ratio"] < DEPTH[1]
    )
    if ok:  # the costly check last
        m["crossing"] = crossing(rest_local, now_local)
        ok = m["crossing"] <= CROSSING
    return ok, m


def fold_points(local, gap, line=0.0, axis=1):
    """The towel, flat or already folded, folded in half by hand in its own frame: the part below `line` along `axis`
    (1: y, its near half; 0: x, its left half) turned over about a horizontal line `gap` / 2 above its top layer, so
    it lies `gap` above that layer, upside down; the nodes on the fold line on the bend, each layer at its own
    radius."""
    out = np.asarray(local, dtype=float).copy()
    hinge = out[:, 2].max() + gap / 2
    near = out[:, axis] < line - 1e-9
    crease = np.abs(out[:, axis] - line) < 1e-9
    out[near, axis] = 2 * line - out[near, axis]
    out[near, 2] = 2 * hinge - out[near, 2]
    out[crease, axis] = line - (hinge - out[crease, 2])
    out[crease, 2] = hinge
    return out


def layout_pose(index, rng):
    """(centre (x, y), yaw deg) of towel `index`'s layout: the near edge near NEAR_EDGE_Y, jittered."""
    _, width = TOWELS[index]
    yaw = rng.uniform(-YAW, YAW)
    x = rng.uniform(-CENTRE_X[index], CENTRE_X[index])
    y = NEAR_EDGE_Y + rng.uniform(-EDGE_Y, EDGE_Y) + width / 2
    return (x, y), yaw
