"""Wiping a stain off the table with the folded towel (task g1d_wipe_table_towel): the geometry the layouts
(scripts/g1d/build_asset.py), the task (task/RoboDojo/tasks/g1d_wipe_table_towel.py), the scripted expert
(scripts/g1d/scripted_demo.py) and the datagen plugin share. Numpy only.

The towel (Garment/microfiber_towel/00000, 30 x 30 cm) starts folded twice, into a 15 x 15 cm pad of four layers
(FOLDS, towel_fold.fold_points: it covers its own frame's x and y 0 .. 0.15), beside a spilt puddle of soy sauce on the
table: an irregular blob with a few drops (stain_mask, drawn from the layout's seed) inside a STAIN_SIZE box cut into
CELL cells; the cells it covers are the stain. A cell is wiped once a node of the towel's lower layers passes over it
touching the table (within CONTACT of the tabletop) and moving (more than MOVE between two actions): pressing the towel
down on it does not wipe it.
"""

import numpy as np

from scripts.objects import towel_fold

TOWEL = 0  # Garment/microfiber_towel index
# m: each layer this far above the one under it: the asset's particles are 0.6 mm across (solid rest offset 0.3 mm),
# contact 1 mm; at 3 mm the bottom layer's bend at the second fold (4.5 mm radius, 1 cm node spacing) started 50%
# stretched and the pad sprang open
FOLD_GAP = 0.001
# in half, the near half onto the far one, then in half again, the left half onto the right one
FOLDS = ({"gap": FOLD_GAP, "axis": 1}, {"gap": FOLD_GAP, "axis": 0})
LAYERS = 2 ** len(FOLDS)
FOLDED = (0.15, 0.15)  # m: the folded towel's extent along its own x and y
# Layouts (env frame of g1d_shenzhen_lab: the robot-side table edge at y -0.60); the right hand reaches the towel at
# 75 deg (scripts/g1d/scripted_demo.py reach notes: |x| <= 0.19, y -0.50 .. -0.38) and rubs the stain's centre
# +- WIPE_STROKE (scripted_demo), its right hand down to x -0.10
TOWEL_CENTRE = ((0.13, 0.15), (-0.46, -0.44))  # m: the folded towel's centre, x and y ranges
TOWEL_YAW = 5.0  # deg, +- this
STAIN_CENTRE = ((-0.06, -0.045), (-0.46, -0.44))  # m: the stain box's centre, x and y ranges: >= 2 cm left of the towel
STAIN_SIZE = (0.14, 0.10)  # m: the box the puddle and its drops lie in, along x and y (no turn)
CELL = 0.02  # m: stain cell size
COVER = 0.05  # share of a cell the sauce covers for it to be part of the stain
MASK_RES = 0.0005  # m: stain_mask's pixel
# Wiping
CONTACT = 0.004  # m: a lower-layer node this close to the tabletop touches it
MOVE = 0.0005  # m between two actions (1.5 cm/s at 30 Hz): a node moving less does not wipe
WIPED = 0.9  # share of the stain's cells wiped for success
# m: at the end the towel's nodes at most this high above the tabletop, the median one (let go of: a towel wiped into
# a heap stands 3-4 cm high, its top no measure)
ON_TABLE = 0.015
# Soy sauce on the white tabletop, translucent: amber where thin (a narrow rim, thinner patches), dark reddish brown
# where it stands deepest
SAUCE_THIN, SAUCE_THICK = (0.58, 0.28, 0.09), (0.17, 0.065, 0.025)
SAUCE_DEPTH = 0.0025  # m in from its edge the puddle reaches its full depth
SAUCE_PATCHES = 0.45  # how much thinner its thinnest patches are than its deepest


def folded_points(local):
    """The towel's nodes (n, 3, its own frame) folded as it starts: FOLDS in turn."""
    for fold in FOLDS:
        local = towel_fold.fold_points(local, fold["gap"], 0.0, fold["axis"])
    return local


def towel_pose(centre, yaw_deg):
    """Layout (position, wxyz) of the towel's frame placing the folded towel's centre at `centre` (x, y)."""
    quat = towel_fold.yaw_quat(yaw_deg)
    offset = towel_fold.rotation(quat)[:2, :2] @ (np.array(FOLDED) / 2)
    return np.asarray(centre, dtype=float) - offset, quat


def layout(rng):
    """(towel layout position (x, y), towel yaw deg, stain centre (x, y), stain seed)."""
    centre = (rng.uniform(*TOWEL_CENTRE[0]), rng.uniform(*TOWEL_CENTRE[1]))
    yaw = rng.uniform(-TOWEL_YAW, TOWEL_YAW)
    pos, _ = towel_pose(centre, yaw)
    stain = (rng.uniform(*STAIN_CENTRE[0]), rng.uniform(*STAIN_CENTRE[1]))
    return (float(pos[0]), float(pos[1])), yaw, stain, rng.randrange(2**31)


def stain_mask(seed, size=STAIN_SIZE, res=MASK_RES):
    """The sauce (bool, rows along y from the box's low edge, columns along x) in the box: a wobbly puddle, a lobe or
    two run out of it, a few drops around it, all drawn from `seed`."""
    rng = np.random.default_rng(seed)
    w, h = size
    x = (np.arange(round(w / res)) + 0.5) * res - w / 2
    y = (np.arange(round(h / res)) + 0.5) * res - h / 2
    gx, gy = np.meshgrid(x, y)

    def blob(cx, cy, ax, ay, wobble):
        dx, dy = (gx - cx) / ax, (gy - cy) / ay
        theta = np.arctan2(dy, dx)
        edge = 1.0 + sum(
            rng.uniform(0, wobble / k) * np.cos(k * theta + rng.uniform(0, 2 * np.pi)) for k in range(2, 7)
        )
        return np.hypot(dx, dy) < edge

    ax, ay = rng.uniform(0.32, 0.38) * w, rng.uniform(0.32, 0.38) * h
    cx, cy = rng.uniform(-0.05, 0.05) * w, rng.uniform(-0.05, 0.05) * h
    mask = blob(cx, cy, ax, ay, 0.35)
    for _ in range(rng.integers(1, 3)):
        a = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.25, 0.4)
        mask |= blob(cx + 0.8 * ax * np.cos(a), cy + 0.8 * ay * np.sin(a), r * ax, r * ay, 0.2)
    for _ in range(rng.integers(3, 7)):
        a = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(1.15, 1.45)
        mask |= np.hypot(gx - cx - d * ax * np.cos(a), gy - cy - d * ay * np.sin(a)) < rng.uniform(0.002, 0.005)
    return mask


def cells(centre, size=STAIN_SIZE, cell=CELL, seed=None):
    """Cell centres (k, 2) of a stain whose box is centred at `centre` (x, y): with a seed the cells its sauce covers
    (at least COVER of a cell, stain_mask), without one the whole box."""
    nx, ny = round(size[0] / cell), round(size[1] / cell)
    xs = centre[0] + (np.arange(nx) - (nx - 1) / 2) * cell
    ys = centre[1] + (np.arange(ny) - (ny - 1) / 2) * cell
    gx, gy = np.meshgrid(xs, ys)
    xy = np.c_[gx.ravel(), gy.ravel()]
    if seed is None:
        return xy
    mask = stain_mask(seed, size)
    k = round(cell / MASK_RES)
    cover = mask[: ny * k, : nx * k].reshape(ny, k, nx, k).mean(axis=(1, 3))
    return xy[cover.ravel() >= COVER]


def stain_rgba(seed, size=STAIN_SIZE):
    """The sauce's texture (uint8 rows x columns x RGBA, the first row at the box's high-y edge, as an image is
    stored): its colour deepening from SAUCE_THIN at the edge to SAUCE_THICK SAUCE_DEPTH in, in smooth patches up to
    SAUCE_PATCHES thinner; transparent off it."""
    mask = stain_mask(seed, size)
    rng = np.random.default_rng(seed + 1)
    gy, gx = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]] * MASK_RES
    waves = sum(np.cos(rng.uniform(80, 300) * (gx * np.cos(a) + gy * np.sin(a)) + rng.uniform(0, 2 * np.pi))
                for a in rng.uniform(0, np.pi, 5))  # fmt: skip
    patches = 1 - SAUCE_PATCHES * (waves - waves.min()) / np.ptp(waves)
    depth = np.zeros(mask.shape)
    inner = mask.copy()
    steps = round(SAUCE_DEPTH / MASK_RES)
    for _ in range(steps):
        depth += inner
        inner = inner & np.roll(inner, 1, 0) & np.roll(inner, -1, 0) & np.roll(inner, 1, 1) & np.roll(inner, -1, 1)
    t = ((depth / steps) ** 0.6 * patches)[..., None]
    rgb = (1 - t) * np.array(SAUCE_THIN) + t * np.array(SAUCE_THICK)
    rgba = np.concatenate([rgb, mask[..., None]], axis=-1)
    return (rgba[::-1] * 255).round().astype(np.uint8)


def wiped_now(cell_xy, before, now, table_z, cell=CELL):
    """Cells (bool, k) a towel wipes between two frames of its nodes (n, 3, env frame): nodes touching the table now,
    moved more than MOVE since `before`, over the cell."""
    touching = now[:, 2] - table_z < CONTACT
    moving = np.linalg.norm(now[:, :2] - before[:, :2], axis=1) > MOVE
    pts = now[touching & moving, :2]
    if not len(pts):
        return np.zeros(len(cell_xy), dtype=bool)
    inside = np.all(np.abs(pts[None, :, :] - cell_xy[:, None, :]) <= cell / 2, axis=-1)
    return inside.any(axis=1)


def done(wiped, nodes, table_z):
    """(passed, metrics): WIPED of the stain's cells wiped, the towel lying on the table."""
    share = float(np.mean(wiped))
    height = float(np.median(nodes[:, 2]) - table_z)
    return share >= WIPED and height < ON_TABLE, {"wiped": share, "towel_median_height_m": height}
