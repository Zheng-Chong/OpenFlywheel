#!/usr/bin/env python3
"""Generate ShenZhen lab (`real_scene5_shenzhen_lab`) dense 3-column beverage layouts for `g1d_pick_beverage_row`.

Arranges 3 distinct beverage types in 3 tightly packed parallel columns (4-5 items per column, default 5 = 15 drinks
total — matching a crowded retail shelf / convenience-store tabletop display) on the tabletop (`z = 0.75 m`), ordered
tallest-to-shortest away from `cam_third` (`x = +0.70 m`) for clear visibility in both `cam_head` and `cam_third`:
  - Column 0 (Left,   x = -0.086 m): Full silver-capped mineral water bottle (`Rigid/plastic_bottle_silver_cap/00000`)
      height = 230.0 mm, OD = 64.7 mm, simulated mass = 0.550 kg (full 550 ml water bottle)
  - Column 1 (Center, x =  0.000 m): Full 350 ml Pepsi sleek aluminum can (`Rigid/soda_can/00017`)
      height = 155.6 mm, OD = 58.0 mm, simulated mass = 0.365 kg (350 g soda + 15 g aluminum can)
  - Column 2 (Right,  x = +0.086 m): Full 350 ml green Chinese-logo Sprite slim tall can
      (`Rigid/geniesim_iros_beverage_bottle_iros_beverage_bottle_001/00000`)
      height = 141.3 mm, OD = 55.4 mm, simulated mass = 0.365 kg (350 g soda + 15 g aluminum can)

Tight retail-shelf surface-to-surface clearances (impossible for open-air side grasping; requires narrow-corridor
overhead vertical extraction):
  - Adjacent columns (`86 mm` center pitch): `24.65 mm` Water-Pepsi gap, `29.28 mm` Pepsi-Sprite gap
  - Adjacent rows    (`82 mm` center pitch): `17.3 mm` Water-Water, `24.0 mm` Pepsi-Pepsi, `26.6 mm` Sprite-Sprite gap

Layout IDs cycle cleanly over the 3 beverage types (`sprite`, `pepsi`, `water_bottle`) so layouts 0, 1, 2
each select a distinct commanded beverage from the same dense 3-column tabletop arrangement.

Usage:
    PYTHONPATH=. python scripts/dexhands/beverage_row_layouts.py --assets Assets --seed 8400 --count 3
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.datagen import pick_anything_layouts as pal, pour_beans_plus_layouts as plus  # noqa: E402
from scripts.g1d import build_asset  # noqa: E402
from scripts.objects import plastic_bottle_shape as pbs  # noqa: E402
from scripts.scenes import appearance  # noqa: E402

ROOM_CATEGORY = "real_scene5"
ROOM_NAME = "real_scene5_shenzhen_lab"
ROOM_POS = [0.0, -0.30, 0.0]
TABLE_HEIGHT = 0.75

# Default dense 3-column × 5-row retail-shelf placement on ShenZhen lab desk (1.20 m × 0.60 m, y in [-0.60, 0.00]):
# 86 mm column pitch (24.7 mm Water-Pepsi / 29.3 mm Pepsi-Sprite surface gap) & 82 mm row pitch (17.3-26.6 mm row gap).
# Verified in CPU URDF real-STL clearance + 7-DOF wholebody IK (0.0-0.1 mm IK error, >= +6.7 mm STL neighbor clearance).
DEFAULT_COL_X = (-0.086, 0.000, 0.086)
DEFAULT_FRONT_Y = -0.430
DEFAULT_ROW_PITCH = 0.082  # m center-to-center along depth (+Y); 5 rows -> [-0.430, -0.348, -0.266, -0.184, -0.102]
DEFAULT_PER_COL = 5  # 4-5 per column supported (12-15 drinks tightly clustered like a real retail shelf)

# Round Lounge (`round_lounge_room`, Room pos [0, -0.25, 0]) 1F North Curtain-Wall Round Oak Lounge Table
# `Furniture1F/lounge_tbl_0` (CAD (24.8, 36.6) -> Room (9.25, 20.60) -> env (9.25, 20.35), r=0.38 m, top_z=0.62 m).
# Robot enters via the unobstructed 125-deg NE gap (+27.5 deg -> faces SW -152.5 deg; station_yaw = +117.5 deg):
#   - Dense 3x5 drinks at local front_y=-0.245 -> max outer corner radius 0.292 m (+88 mm inside r=0.38 m rim!)
#   - Robot starts at d=0.720 m and rolls straight forward +0.060 m to d=0.660 m (>= +29 mm AGV chair clr!)
LOUNGE_ROOM_CATEGORY = "round_lounge_room"
LOUNGE_ROOM_NAME = "round_lounge_room"
LOUNGE_ROOM_POS = [0.0, -0.25, 0.0]
LOUNGE_TABLE_CENTER_XY = (9.25, 20.35)
LOUNGE_TABLE_RADIUS = 0.38
LOUNGE_TABLE_HEIGHT = 0.62
LOUNGE_STATION_YAW_DEG = 117.5
LOUNGE_CHAIR_RING_RADIUS = 0.88
LOUNGE_CHAIR_ANGLES_DEG = (-35.0, 90.0, 215.0)
# Exact `furniture.shell_chair` PhysX collider OBBs in chair local frame (seat + backrest boxes):
LOUNGE_SHELL_CHAIR_BOXES: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((-0.38, -0.37, 0.00), (0.38, 0.37, 0.42)),
    ((-0.38, -0.37, 0.42), (0.38, -0.17, 0.80)),
)
LOUNGE_HIDE_PRIMS = (
    "Background/Props/Lounge1F/bottle_0",
    "Background/Props/Lounge1F/brochure_0",
    "Background/Props/Lounge1F/brochure_stand_0",
)
# Exact Round-table robot spawn root from `env_cfg/robot/g1d_sharpa_wave_w01_se.yml`
LOUNGE_ROBOT_ROOT_POS: tuple[float, float, float] = (9.8886, 20.6825, 0.1115)
LOUNGE_ROBOT_ROOT_ROT_WXYZ: tuple[float, float, float, float] = (0.237686, 0.0, 0.0, -0.971342)

# Round Oak Lounge Table #2 (`Furniture1F/lounge_tbl_1`, CAD (28.2, 36.8) -> env (12.65, 20.55)) for Place (`放水`):
# Exact rigid shift (+3.40 m, +0.20 m) from `lounge_tbl_0` with identical radius, height, 3 shell chairs, & NE gap.
LOUNGE_PLACE_TABLE_SHIFT_XY: tuple[float, float] = (3.40, 0.20)
LOUNGE_PLACE_TABLE_CENTER_XY: tuple[float, float] = (
    round(LOUNGE_TABLE_CENTER_XY[0] + LOUNGE_PLACE_TABLE_SHIFT_XY[0], 5),
    round(LOUNGE_TABLE_CENTER_XY[1] + LOUNGE_PLACE_TABLE_SHIFT_XY[1], 5),
)  # (12.65, 20.55)
LOUNGE_PLACE_HIDE_PRIMS = (
    "Background/Props/Lounge1F/bottle_1",
    "Background/Props/Lounge1F/brochure_1",
    "Background/Props/Lounge1F/brochure_stand_1",
)
# Exact Round-table Place robot spawn root from `env_cfg/robot/g1d_sharpa_wave_w01_se.yml`
LOUNGE_PLACE_ROBOT_ROOT_POS: tuple[float, float, float] = (
    round(LOUNGE_ROBOT_ROOT_POS[0] + LOUNGE_PLACE_TABLE_SHIFT_XY[0], 5),
    round(LOUNGE_ROBOT_ROOT_POS[1] + LOUNGE_PLACE_TABLE_SHIFT_XY[1], 5),
    LOUNGE_ROBOT_ROOT_POS[2],
)  # (13.2886, 20.8825, 0.1115)
_LOUNGE_AGV_CLEARANCE_CTX: dict[str, Any] | None = None


def lounge_chair_obstacles(
    table_idx: int = 0,
    table_center_xy: tuple[float, float] | None = None,
) -> list[dict]:
    """Return exact world-frame OBB metadata for the 3 cream shell chairs flanking `Furniture1F/lounge_tbl_{idx}`."""
    if table_center_xy is None:
        cx0, cy0 = LOUNGE_PLACE_TABLE_CENTER_XY if int(table_idx) == 1 else LOUNGE_TABLE_CENTER_XY
    else:
        cx0, cy0 = float(table_center_xy[0]), float(table_center_xy[1])
    out: list[dict] = []
    for k, ang in enumerate(LOUNGE_CHAIR_ANGLES_DEG):
        rad = math.radians(float(ang))
        out.append(
            {
                "name": f"lounge_ch_{int(table_idx)}_{k}",
                "center_xy": [
                    round(cx0 + LOUNGE_CHAIR_RING_RADIUS * math.cos(rad), 5),
                    round(cy0 + LOUNGE_CHAIR_RING_RADIUS * math.sin(rad), 5),
                ],
                "yaw_deg": round(float(ang + 180.0), 4),
                "boxes": [[list(lo), list(hi)] for lo, hi in LOUNGE_SHELL_CHAIR_BOXES],
            }
        )
    return out


def _fallback_agv_perimeter_cloud(edge_step_m: float = 0.006) -> tuple[np.ndarray, float]:
    """Conservative outer-perimeter AGV chassis cloud (used only if Git LFS AGV_link.STL is unavailable)."""
    lo = np.array([-0.2650, -0.2625, -0.0775], dtype=np.float64)
    hi = np.array([0.2727, 0.2625, 0.0855], dtype=np.float64)
    xs = np.linspace(lo[0], hi[0], int(math.ceil((hi[0] - lo[0]) / edge_step_m)) + 1)
    ys = np.linspace(lo[1], hi[1], int(math.ceil((hi[1] - lo[1]) / edge_step_m)) + 1)
    zs = np.array([lo[2], 0.0, hi[2]], dtype=np.float64)
    pts: list[np.ndarray] = []
    for z in zs:
        for y in (lo[1], hi[1]):
            pts.append(np.column_stack([xs, np.full_like(xs, y), np.full_like(xs, z)]))
        for x in (lo[0], hi[0]):
            pts.append(np.column_stack([np.full_like(ys, x), ys, np.full_like(ys, z)]))
    return np.unique(np.vstack(pts), axis=0), 0.0005


def _get_lounge_agv_clearance_ctx() -> dict[str, Any]:
    """Load and cache exact AGV_link outer surface cloud + lounge shell-chair OBBs matching ChairClearanceMonitor."""
    global _LOUNGE_AGV_CLEARANCE_CTX
    if _LOUNGE_AGV_CLEARANCE_CTX is not None:
        return _LOUNGE_AGV_CLEARANCE_CTX

    from scipy.spatial.transform import Rotation

    from scripts.dexhands import beverage_row_sharpa as brs

    agv_meta = brs._load_agv_collision_hull()
    if agv_meta and agv_meta.get("verts") is not None and len(agv_meta["verts"]) > 0:
        verts = np.asarray(agv_meta["verts"], dtype=np.float64)
        pad = float(agv_meta["pad_m"])
        exact_stl = True
    else:
        verts, pad = _fallback_agv_perimeter_cloud()
        exact_stl = False

    w, x, y, z = LOUNGE_ROBOT_ROOT_ROT_WXYZ
    r_root = Rotation.from_quat([x, y, z, w])
    p_root = np.asarray(LOUNGE_ROBOT_ROOT_POS, dtype=np.float64)
    agv_r = float(np.linalg.norm(verts, axis=1).max()) + pad

    obstacles: list[tuple[str, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], float]] = []
    for obs in lounge_chair_obstacles():
        cxy = np.asarray(obs["center_xy"], dtype=np.float64)
        yaw_rad = math.radians(float(obs["yaw_deg"]))
        rmat_inv = Rotation.from_euler("z", -yaw_rad).as_matrix()
        boxes = [(np.asarray(b[0], dtype=np.float64), np.asarray(b[1], dtype=np.float64)) for b in obs["boxes"]]
        obs_r = max(
            float(math.hypot(bx, by))
            for lo, hi in boxes
            for bx in (float(lo[0]), float(hi[0]))
            for by in (float(lo[1]), float(hi[1]))
        )
        obstacles.append((str(obs["name"]), cxy, rmat_inv, boxes, obs_r))

    _LOUNGE_AGV_CLEARANCE_CTX = {
        "verts": verts,
        "pad": pad,
        "agv_r": agv_r,
        "exact_stl": exact_stl,
        "p_root": p_root,
        "r_root": r_root,
        "obstacles": obstacles,
        "obb_dist_fn": brs._point_cloud_obb_distance,
    }
    return _LOUNGE_AGV_CLEARANCE_CTX


def lounge_agv_chair_clearance_m(
    base_x_m: float,
    base_y_m: float = 0.0,
    base_yaw_deg: float = 0.0,
) -> float:
    """Compute exact conservative `AGV_link` surface clearance (m) to all 3 lounge shell chairs.

    Matches `beverage_row_sharpa.ChairClearanceMonitor` identically (URDF chain `base_world -> base_x_joint ->
    base_y_joint -> base_yaw_joint -> AGV_link` + exact outer-surface STL cloud vs seat/backrest OBBs).
    """
    from scipy.spatial.transform import Rotation

    ctx = _get_lounge_agv_clearance_ctx()
    p_agv = ctx["p_root"] + ctx["r_root"].apply(np.array([float(base_x_m), float(base_y_m), 0.0], dtype=np.float64))
    r_agv = (ctx["r_root"] * Rotation.from_euler("z", math.radians(float(base_yaw_deg)))).as_matrix()
    pw = (r_agv @ ctx["verts"].T).T + p_agv

    step_min = 1.0
    pad = ctx["pad"]
    agv_r = ctx["agv_r"]
    obb_dist = ctx["obb_dist_fn"]
    for _cname, cxy, rmat_inv, boxes, obs_r in ctx["obstacles"]:
        if math.hypot(float(p_agv[0] - cxy[0]), float(p_agv[1] - cxy[1])) - agv_r - obs_r > step_min:
            continue
        for lo, hi in boxes:
            d = float(obb_dist(pw, cxy, rmat_inv, lo, hi)) - pad
            if d < step_min:
                step_min = d
    return float(step_min)


def lounge_agv_chair_clearance_mm(
    base_x_m: float,
    base_y_m: float = 0.0,
    base_yaw_deg: float = 0.0,
) -> float:
    """Exact `AGV_link` surface clearance (mm) to all 3 lounge shell chairs."""
    return 1000.0 * lounge_agv_chair_clearance_m(base_x_m, base_y_m, base_yaw_deg)


@dataclass(frozen=True)
class SceneStationProfile:
    scene_key: str
    env_cfg: str
    room_category: str
    room_name: str
    room_pos: tuple[float, float, float]
    table_shape: str  # "rect" or "circle"
    table_height: float
    table_center_xy: tuple[float, float]
    table_radius: float
    table_x_bounds: tuple[float, float]
    table_y_bounds: tuple[float, float]
    station_origin_xy: tuple[float, float]
    station_yaw_deg: float
    front_y: float
    robot_align_bx: float
    base_align_center_lateral: bool
    place_base_x_offset: float
    place_target_x: float
    place_target_y: float
    place_stand_x: float
    place_stand_y: float
    static_bodies: bool = False
    hide_prims: tuple[str, ...] = ()
    table_idx: int = 0
    table_name: str = ""
    canonical_scene_profile: str = ""


SCENE_PROFILES: dict[str, SceneStationProfile] = {
    "shenzhen_lab": SceneStationProfile(
        scene_key="shenzhen_lab",
        env_cfg="g1d_shenzhen_lab",
        room_category=ROOM_CATEGORY,
        room_name=ROOM_NAME,
        room_pos=tuple(ROOM_POS),
        table_shape="rect",
        table_height=TABLE_HEIGHT,
        table_center_xy=(0.0, -0.30),
        table_radius=0.0,
        table_x_bounds=(-0.60, 0.60),
        table_y_bounds=(-0.60, 0.00),
        station_origin_xy=(0.0, 0.0),
        station_yaw_deg=0.0,
        front_y=DEFAULT_FRONT_Y,
        robot_align_bx=0.075,
        base_align_center_lateral=True,
        place_base_x_offset=0.06,
        place_target_x=0.100,
        place_target_y=-0.430,
        place_stand_x=0.165,
        place_stand_y=-0.500,
        static_bodies=False,
        hide_prims=(),
        table_idx=0,
        table_name="shenzhen_desk",
        canonical_scene_profile="shenzhen_lab",
    ),
    "round_lounge_table": SceneStationProfile(
        scene_key="round_lounge_table",
        env_cfg="g1d_school",
        room_category=LOUNGE_ROOM_CATEGORY,
        room_name=LOUNGE_ROOM_NAME,
        room_pos=tuple(LOUNGE_ROOM_POS),
        table_shape="circle",
        table_height=LOUNGE_TABLE_HEIGHT,
        table_center_xy=LOUNGE_TABLE_CENTER_XY,
        table_radius=LOUNGE_TABLE_RADIUS,
        table_x_bounds=(
            LOUNGE_TABLE_CENTER_XY[0] - LOUNGE_TABLE_RADIUS,
            LOUNGE_TABLE_CENTER_XY[0] + LOUNGE_TABLE_RADIUS,
        ),
        table_y_bounds=(
            LOUNGE_TABLE_CENTER_XY[1] - LOUNGE_TABLE_RADIUS,
            LOUNGE_TABLE_CENTER_XY[1] + LOUNGE_TABLE_RADIUS,
        ),
        station_origin_xy=LOUNGE_TABLE_CENTER_XY,
        station_yaw_deg=LOUNGE_STATION_YAW_DEG,
        front_y=-0.245,
        robot_align_bx=0.060,
        base_align_center_lateral=False,
        place_base_x_offset=0.060,
        place_target_x=0.065,
        place_target_y=-0.150,
        place_stand_x=0.165,
        place_stand_y=-0.320,
        static_bodies=True,
        hide_prims=LOUNGE_HIDE_PRIMS,
        table_idx=0,
        table_name="lounge_tbl_0",
        canonical_scene_profile="round_lounge_table",
    ),
    "round_lounge_table_place": SceneStationProfile(
        scene_key="round_lounge_table_place",
        env_cfg="g1d_school",
        room_category=LOUNGE_ROOM_CATEGORY,
        room_name=LOUNGE_ROOM_NAME,
        room_pos=tuple(LOUNGE_ROOM_POS),
        table_shape="circle",
        table_height=LOUNGE_TABLE_HEIGHT,
        table_center_xy=LOUNGE_PLACE_TABLE_CENTER_XY,
        table_radius=LOUNGE_TABLE_RADIUS,
        table_x_bounds=(
            LOUNGE_PLACE_TABLE_CENTER_XY[0] - LOUNGE_TABLE_RADIUS,
            LOUNGE_PLACE_TABLE_CENTER_XY[0] + LOUNGE_TABLE_RADIUS,
        ),
        table_y_bounds=(
            LOUNGE_PLACE_TABLE_CENTER_XY[1] - LOUNGE_TABLE_RADIUS,
            LOUNGE_PLACE_TABLE_CENTER_XY[1] + LOUNGE_TABLE_RADIUS,
        ),
        station_origin_xy=LOUNGE_PLACE_TABLE_CENTER_XY,
        station_yaw_deg=LOUNGE_STATION_YAW_DEG,
        front_y=-0.245,
        robot_align_bx=0.060,
        base_align_center_lateral=False,
        place_base_x_offset=0.060,
        place_target_x=0.065,
        place_target_y=-0.150,
        place_stand_x=0.165,
        place_stand_y=-0.320,
        static_bodies=True,
        hide_prims=LOUNGE_PLACE_HIDE_PRIMS,
        table_idx=1,
        table_name="lounge_tbl_1",
        canonical_scene_profile="round_lounge_table",
    ),
}


def station_to_world_xy(
    xy_local: tuple[float, float],
    origin_xy: tuple[float, float] = (0.0, 0.0),
    station_yaw_deg: float = 0.0,
) -> tuple[float, float]:
    """Map station-frame `(x_local, y_local)` into env world `(x, y)` via SE(2) `(origin_xy, station_yaw_deg)`."""
    rad = math.radians(float(station_yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    xl, yl = float(xy_local[0]), float(xy_local[1])
    return (float(origin_xy[0]) + c * xl - s * yl, float(origin_xy[1]) + s * xl + c * yl)


# Full 350 ml aluminum can mass: 350 g liquid + ~15 g aluminum shell = 0.365 kg
FULL_CAN_350ML_MASS_KG = 0.365
FULL_CAN_MASS_CAP_KG = 0.500
CAN_STATIC_FRICTION = 1.10
CAN_DYNAMIC_FRICTION = 0.90
CAN_FRICTION_COMBINE = "max"


@dataclass(frozen=True)
class BeverageSpec:
    key: str
    category: str
    category_idx: int
    library: str  # "Real2Sim" or "RoboDojo"
    radius_m: float
    height_m: float
    bottom_local_m: float
    grip_up_m: float
    mass_kg: float
    mass_cap_kg: float
    static_friction: float
    dynamic_friction: float
    friction_combine: str
    yaw_deg: float
    name_en: str
    name_zh: str
    instruction_en: str
    instruction_zh: str


BEVERAGE_SPECS: dict[str, BeverageSpec] = {
    "water_bottle": BeverageSpec(
        key="water_bottle",
        category="plastic_bottle_silver_cap",
        category_idx=0,
        library="Real2Sim",
        radius_m=float(pbs.R),
        height_m=float(pbs.H_CAPPED),
        bottom_local_m=-0.5 * float(pbs.H_CAPPED),
        grip_up_m=float(pbs.GRIP_UP),
        mass_kg=float(pbs.FULL_MASS_KG),  # 0.550 kg full 550 ml water bottle
        mass_cap_kg=max(0.60, round(float(pbs.FULL_MASS_KG) + 0.05, 3)),
        static_friction=float(pbs.FULL_STATIC_FRICTION),
        dynamic_friction=float(pbs.FULL_DYNAMIC_FRICTION),
        friction_combine=str(pbs.FULL_FRICTION_COMBINE),
        yaw_deg=0.0,
        name_en="full clear mineral water bottle with silver metallic cap",
        name_zh="带银色瓶盖的满水矿泉水瓶",
        instruction_en=(
            "Pick up a full clear mineral water bottle with a silver metallic cap from the three columns of "
            "beverages on the table without touching any other drinks."
        ),
        instruction_zh="从桌面排成三列的饮料中，拿起一瓶带银色金属瓶盖的矿泉水，不要碰到其他饮料。",
    ),
    "pepsi": BeverageSpec(
        key="pepsi",
        category="soda_can",
        category_idx=17,
        library="Real2Sim",
        radius_m=0.0290,
        height_m=0.1556,
        bottom_local_m=-0.0778,
        grip_up_m=0.069,
        mass_kg=FULL_CAN_350ML_MASS_KG,  # 0.365 kg full 350 ml Pepsi can
        mass_cap_kg=FULL_CAN_MASS_CAP_KG,
        static_friction=CAN_STATIC_FRICTION,
        dynamic_friction=CAN_DYNAMIC_FRICTION,
        friction_combine=CAN_FRICTION_COMBINE,
        yaw_deg=0.0,
        name_en="blue Pepsi aluminum soda can (350 ml)",
        name_zh="百事可乐易拉罐（350 ml）",
        instruction_en=(
            "Pick up a blue Pepsi aluminum soda can from the three columns of beverages on the table without "
            "touching any other drinks."
        ),
        instruction_zh="从桌面排成三列的饮料中，拿起一罐百事可乐易拉罐，不要碰到其他饮料。",
    ),
    "sprite": BeverageSpec(
        key="sprite",
        category="geniesim_iros_beverage_bottle_iros_beverage_bottle_001",
        category_idx=0,
        library="RoboDojo",
        radius_m=0.02772,
        height_m=0.14132,
        bottom_local_m=-0.07066,
        grip_up_m=0.065,
        mass_kg=FULL_CAN_350ML_MASS_KG,  # 0.365 kg full 350 ml Sprite tall slim can
        mass_cap_kg=FULL_CAN_MASS_CAP_KG,
        static_friction=CAN_STATIC_FRICTION,
        dynamic_friction=CAN_DYNAMIC_FRICTION,
        friction_combine=CAN_FRICTION_COMBINE,
        yaw_deg=0.0,
        name_en="tall slim green Sprite soda can with Chinese logo (350 ml)",
        name_zh="绿色中文标志雪碧细高罐（350 ml）",
        instruction_en=(
            "Pick up a tall slim green Sprite can with the Chinese logo from the three columns of beverages on "
            "the table without touching any other drinks."
        ),
        instruction_zh="从桌面排成三列的饮料中，拿起一罐绿色中文标志雪碧细高罐，不要碰到其他饮料。",
    ),
}

# Column order left (-X) -> center (0) -> right (+X): tallest -> medium -> shortest away from cam_third (+X)
DEFAULT_COLUMN_ORDER = ("water_bottle", "pepsi", "sprite")

# All 6 column-order permutations (index 0 == DEFAULT_COLUMN_ORDER)
ALL_COLUMN_ORDERS: tuple[tuple[str, str, str], ...] = (
    ("water_bottle", "pepsi", "sprite"),
    ("water_bottle", "sprite", "pepsi"),
    ("pepsi", "water_bottle", "sprite"),
    ("pepsi", "sprite", "water_bottle"),
    ("sprite", "water_bottle", "pepsi"),
    ("sprite", "pepsi", "water_bottle"),
)
PER_COL_MIN = 3
PER_COL_MAX = 5

# Layout ID 0 -> Sprite, Layout ID 1 -> Pepsi, Layout ID 2 -> Water bottle (matches order in user prompt!)
TARGET_BEVERAGE_ORDER = ("sprite", "pepsi", "water_bottle")

# Paired Task 5 (`g1d_place_beverage`) clean-tabletop defaults (matching Task 4's exact final holding hand!)
PLACE_BODY_SIDE: dict[str, str] = {
    "sprite": "left",
    "pepsi": "left",
    "water_bottle": "right",
}
PLACE_STAND_X = 0.165  # m lateral offset toward body-holding arm in standard standing posture (matches Task 4!)
PLACE_STAND_Y = -0.500  # m world y in standard standing posture (0.34 m ahead of root_y = -0.84 m, matches Task 4!)
PLACE_STAND_LIFT = 0.165  # m drink bottom height above tabletop in standard standing posture
PLACE_TARGET_X = 0.100  # m lateral offset for clean-table placement spot
PLACE_TARGET_Y = -0.430  # m world y for clean-table placement spot
PLACE_BASE_X_OFFSET = 0.06  # m forward from default_root_pos y=-0.90 m -> ergonomic root_y = -0.84 m


def quat_z_wxyz(yaw_deg: float) -> list[float]:
    rad = 0.5 * math.radians(float(yaw_deg))
    return [round(math.cos(rad), 6), 0.0, 0.0, round(math.sin(rad), 6)]


def normalize_per_col_counts(per_col: int | Sequence[int]) -> tuple[int, int, int]:
    """Normalize a uniform int or 3-element sequence into `(n_col0, n_col1, n_col2)` (each in 1..6)."""
    if isinstance(per_col, int | np.integer):
        n = int(per_col)
        assert 1 <= n <= 6, f"per_col must be in 1..6, got {n}"
        return (n, n, n)
    counts = tuple(int(v) for v in per_col)
    assert len(counts) == 3, f"per_col sequence must have length 3, got {counts!r}"
    for ci, n in enumerate(counts):
        assert 1 <= n <= 6, f"per_col[{ci}] must be in 1..6, got {n}"
    return counts


def column_slot_positions(
    *,
    col_x: tuple[float, float, float] = DEFAULT_COL_X,
    front_y: float = DEFAULT_FRONT_Y,
    row_pitch: float | None = None,
    per_col: int | Sequence[int] = DEFAULT_PER_COL,
) -> list[list[tuple[float, float]]]:
    """Return 3 lists of `per_col[c]` (x, y) coordinates going front (-Y, closest to robot) to back (+Y)."""
    counts = normalize_per_col_counts(per_col)
    if row_pitch is None:
        row_pitch = DEFAULT_ROW_PITCH
    cols = []
    for x, n_col in zip(col_x, counts):
        cols.append([(float(x), float(front_y + r * row_pitch)) for r in range(n_col)])
    return cols


def load_meta(assets: Path, spec: BeverageSpec) -> dict:
    rel = Path("Rigid") / spec.category / f"{spec.category_idx:05d}" / "metadata.json"
    for lib in (spec.library, "Real2Sim", "RoboDojo"):
        p = assets / "Object" / lib / rel
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _room_entry(prof: SceneStationProfile) -> dict:
    room: dict = {
        "default": prof.room_category,
        "default_pos": list(prof.room_pos),
        "default_ori": [1.0, 0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "collision": False,
        "table_height": float(prof.table_height),
    }
    if prof.static_bodies:
        room["static_bodies"] = True
    if prof.hide_prims:
        room["hide_prims"] = list(prof.hide_prims)
    return room


def _station_meta(prof: SceneStationProfile) -> dict:
    # Preserve canonical `scene_profile == "round_lounge_table"` across both `lounge_tbl_0` (Pick) and
    # `lounge_tbl_1` (Place) so untouched datagen plugins detect round-table waist/chair gates cleanly.
    canon_prof = prof.canonical_scene_profile or prof.scene_key
    meta: dict = {
        "scene_profile": canon_prof,
        "table_name": prof.table_name or f"lounge_tbl_{prof.table_idx}",
        "table_idx": int(prof.table_idx),
        "table_shape": prof.table_shape,
        "table_center_xy": [round(float(prof.table_center_xy[0]), 5), round(float(prof.table_center_xy[1]), 5)],
        "table_radius_m": round(float(prof.table_radius), 5),
        "table_height_m": round(float(prof.table_height), 5),
        "table_x_bounds": [round(float(prof.table_x_bounds[0]), 5), round(float(prof.table_x_bounds[1]), 5)],
        "table_y_bounds": [round(float(prof.table_y_bounds[0]), 5), round(float(prof.table_y_bounds[1]), 5)],
        "station_origin_xy": [round(float(prof.station_origin_xy[0]), 5), round(float(prof.station_origin_xy[1]), 5)],
        "station_yaw_deg": round(float(prof.station_yaw_deg), 4),
        "robot_align_bx_m": round(float(prof.robot_align_bx), 5),
        "base_align_center_lateral": bool(prof.base_align_center_lateral),
    }
    if canon_prof == "round_lounge_table":
        meta["chair_obstacles"] = lounge_chair_obstacles(prof.table_idx, prof.table_center_xy)
    return meta


def make_beverage_entry(
    spec: BeverageSpec,
    label: str,
    xy: tuple[float, float],
    *,
    col_idx: int,
    row_idx: int,
    meta: dict | None = None,
    yaw_deg: float | None = None,
    local_yaw_deg: float | None = None,
    table_height: float = TABLE_HEIGHT,
) -> dict:
    meta = meta or {}
    # Use verified bottom_local_m (or metadata bbox z-min if present) + 0.5 mm spawn clearance so PhysX settles cleanly
    bottom_local = spec.bottom_local_m
    if spec.key == "water_bottle":
        cavity = meta.get("cavity") or pbs.bottle_cavity_profile(with_cap=True)
        bottom_local = float(cavity["bottom"])
    else:
        cavity = None
    drink_z = float(table_height) - bottom_local + 0.0005

    physics = {
        "mass": round(float(spec.mass_kg), 4),
        "mass_cap": round(float(spec.mass_cap_kg), 4),
        "size": [round(2.0 * spec.radius_m, 5), round(2.0 * spec.radius_m, 5), round(spec.height_m, 5)],
        "static_friction": float(spec.static_friction),
        "dynamic_friction": float(spec.dynamic_friction),
        "friction_combine": str(spec.friction_combine),
        "restitution": 0.0,
        "type": "rigid",
    }

    eff_world_yaw = spec.yaw_deg if yaw_deg is None else float(yaw_deg)
    eff_local_yaw = eff_world_yaw if local_yaw_deg is None else float(local_yaw_deg)
    entry: dict = {
        "category": spec.category,
        "category_idx": int(spec.category_idx),
        "label": label,
        "default_pos": [round(float(xy[0]), 5), round(float(xy[1]), 5), round(float(drink_z), 5)],
        "default_ori": quat_z_wxyz(eff_world_yaw),
        "scale": [1.0, 1.0, 1.0],
        "physics": physics,
        "visual": {},
        "relative_plane": "Table",
        "need_check_stable": True,
        "beverage_type": spec.key,
        "beverage_name_en": spec.name_en,
        "beverage_name_zh": spec.name_zh,
        "beverage_radius_m": round(float(spec.radius_m), 5),
        "beverage_height_m": round(float(spec.height_m), 5),
        "beverage_bottom_local_m": round(float(bottom_local), 5),
        "beverage_grip_up_m": round(float(spec.grip_up_m), 5),
        "beverage_yaw_deg": round(float(eff_local_yaw), 3),
        "column_idx": int(col_idx),
        "row_idx": int(row_idx),
    }
    if cavity is not None:
        entry["cavity"] = cavity
    return entry


def make_layout(
    assets: Path,
    *,
    target_beverage: str = "sprite",
    target_row: int = 0,
    per_col: int | Sequence[int] = DEFAULT_PER_COL,
    column_order: tuple[str, str, str] = DEFAULT_COLUMN_ORDER,
    col_x: tuple[float, float, float] = DEFAULT_COL_X,
    front_y: float | None = None,
    row_pitch: float | None = None,
    yaw_overrides: dict[str, float] | None = None,
    per_drink_yaws: Sequence[Sequence[float]] | None = None,
    base_pose: tuple[float, float, float] | None = None,
    scene: str = "shenzhen_lab",
) -> dict:
    """Create a RoboDojo layout JSON with 3 parallel beverage columns (3-5 each) and 1 commanded target."""
    assert target_beverage in BEVERAGE_SPECS, f"Unknown target_beverage: {target_beverage!r}"
    assert target_beverage in column_order, f"{target_beverage!r} not in column_order {column_order}"
    assert len(set(column_order)) == 3, f"column_order must contain 3 unique beverages: {column_order!r}"
    counts = normalize_per_col_counts(per_col)
    target_col_idx = column_order.index(target_beverage)
    assert 0 <= target_row < counts[target_col_idx], (
        f"target_row={target_row} out of range 0..{counts[target_col_idx] - 1}"
    )
    assert scene in SCENE_PROFILES, f"Unknown scene profile: {scene!r}"
    if per_drink_yaws is not None:
        assert len(per_drink_yaws) == 3, f"per_drink_yaws must have 3 columns, got {len(per_drink_yaws)}"
        for ci, (col_yaws, n_col) in enumerate(zip(per_drink_yaws, counts)):
            assert len(col_yaws) == n_col, f"per_drink_yaws[{ci}] length {len(col_yaws)} != {n_col}"

    prof = SCENE_PROFILES[scene]
    eff_row_pitch = DEFAULT_ROW_PITCH if row_pitch is None else float(row_pitch)
    eff_front_y = prof.front_y if front_y is None else float(front_y)
    grid = column_slot_positions(col_x=col_x, front_y=eff_front_y, row_pitch=eff_row_pitch, per_col=counts)
    metas = {k: load_meta(assets, BEVERAGE_SPECS[k]) for k in column_order}
    yaw_overrides = yaw_overrides or {}

    rigid: dict[str, list[dict]] = {}
    other_counter = 1
    drink_yaws_by_col: list[list[float]] = []
    target_local_yaw = 0.0
    for ci, bev_key in enumerate(column_order):
        spec = BEVERAGE_SPECS[bev_key]
        entries = rigid.setdefault(spec.category, [])
        base_yaw = float(yaw_overrides.get(bev_key, spec.yaw_deg))
        col_yaws_recorded: list[float] = []
        for ri, xy_loc in enumerate(grid[ci]):
            local_yaw = float(per_drink_yaws[ci][ri]) if per_drink_yaws is not None else base_yaw
            world_yaw = local_yaw + float(prof.station_yaw_deg)
            col_yaws_recorded.append(round(local_yaw, 3))
            if ci == target_col_idx and ri == target_row:
                lbl = "target_drink"
                target_local_yaw = local_yaw
            else:
                lbl = f"drink_{other_counter:02d}"
                other_counter += 1
            xy_world = station_to_world_xy(xy_loc, prof.station_origin_xy, prof.station_yaw_deg)
            entries.append(
                make_beverage_entry(
                    spec,
                    lbl,
                    xy_world,
                    col_idx=ci,
                    row_idx=ri,
                    meta=metas[bev_key],
                    yaw_deg=world_yaw,
                    local_yaw_deg=local_yaw,
                    table_height=prof.table_height,
                )
            )
        drink_yaws_by_col.append(col_yaws_recorded)

    tgt_spec = BEVERAGE_SPECS[target_beverage]
    uniform_counts = len(set(counts)) == 1
    formation = f"3x{counts[0]}" if uniform_counts else f"{counts[0]}+{counts[1]}+{counts[2]}"
    pick_side = "left" if target_col_idx == 0 else "right"
    body_side = "right" if pick_side == "left" else "left"
    gen: dict[str, Any] = {
        "task": "g1d_pick_beverage_row",
        "scene": prof.room_name,
        **_station_meta(prof),
        "formation": formation,
        "per_col": int(counts[0] if uniform_counts else max(counts)),
        "per_col_counts": [int(n) for n in counts],
        "total_drinks": int(sum(counts)),
        "column_order": list(column_order),
        "col_x_m": [round(float(x), 5) for x in col_x],
        "front_y_m": round(eff_front_y, 5),
        "row_pitch_m": round(eff_row_pitch, 5),
        "target_beverage": target_beverage,
        "target_col_idx": int(target_col_idx),
        "target_row_idx": int(target_row),
        "pick_side": pick_side,
        "body_side": body_side,
        "target_mass_kg": round(float(tgt_spec.mass_kg), 4),
        "target_yaw_deg": round(float(target_local_yaw), 3),
        "per_drink_yaws_deg": drink_yaws_by_col,
        "masses_kg": {k: round(float(BEVERAGE_SPECS[k].mass_kg), 4) for k in column_order},
        "instruction_en": tgt_spec.instruction_en,
        "instruction_zh": tgt_spec.instruction_zh,
    }
    layout: dict[str, Any] = {
        "Instruction": tgt_spec.instruction_en,
        "Room": _room_entry(prof),
        "Rigid": rigid,
        "Generalization": gen,
    }
    if base_pose is not None:
        bx_r = round(float(base_pose[0]), 5)
        by_r = round(float(base_pose[1]), 5)
        byaw_deg = float(base_pose[2])
        byaw_rad_r = round(math.radians(byaw_deg), 6)
        byaw_deg_eff = math.degrees(byaw_rad_r)
        layout["Robot"] = {
            "init_joint_pos": {
                "base_x_joint": bx_r,
                "base_y_joint": by_r,
                "base_yaw_joint": byaw_rad_r,
            }
        }
        gen["base_jitter_x_m"] = round(bx_r - float(prof.robot_align_bx), 5)
        gen["base_jitter_y_m"] = by_r
        gen["base_jitter_yaw_deg"] = round(byaw_deg, 3)
        if (prof.canonical_scene_profile or prof.scene_key) == "round_lounge_table":
            gen["spawn_chair_clearance_mm"] = round(lounge_agv_chair_clearance_mm(bx_r, by_r, byaw_deg_eff), 2)
    return layout


def generate_seed(
    assets: Path,
    seed: int,
    count: int = 3,
    *,
    env_cfg: str | None = None,
    per_col: int = DEFAULT_PER_COL,
    jitter_xy: float = 0.0,
    yaw_overrides: dict[str, float] | None = None,
    scene: str = "shenzhen_lab",
) -> Path:
    """Generate `count` deterministic 3-column beverage lineup layouts under Eval_Layout/RoboDojo/<env_cfg>/<seed>.

    Layouts 0, 1, 2 share the exact canonical 3-column alignment and command:
      - Layout 0: Sprite tall slim green can (`sprite`, 365 g)
      - Layout 1: Pepsi blue aluminum soda can (`pepsi`, 365 g)
      - Layout 2: Silver-capped full mineral water bottle (`water_bottle`, 550 g)
    """
    assert scene in SCENE_PROFILES, f"Unknown scene profile: {scene!r}"
    prof = SCENE_PROFILES[scene]
    eff_env_cfg = prof.env_cfg if env_cfg is None else str(env_cfg)
    rng = np.random.default_rng(int(seed))
    out_dir = assets / "Eval_Layout/RoboDojo" / eff_env_cfg / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lid in range(count):
        target_bev = TARGET_BEVERAGE_ORDER[lid % len(TARGET_BEVERAGE_ORDER)]
        if lid < 3 or jitter_xy <= 0.0:
            col_x = DEFAULT_COL_X
            fy = prof.front_y
        else:
            dx = float(rng.uniform(-jitter_xy, jitter_xy))
            dy = float(rng.uniform(-jitter_xy, jitter_xy))
            col_x = tuple(x + dx for x in DEFAULT_COL_X)
            fy = prof.front_y + dy
        layout = make_layout(
            assets,
            target_beverage=target_bev,
            target_row=0,
            per_col=per_col,
            col_x=col_x,
            front_y=fy,
            yaw_overrides=yaw_overrides,
            scene=scene,
        )
        out_path = out_dir / f"g1d_pick_beverage_row_{lid}.json"
        out_path.write_text(json.dumps(layout, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[beverage_row_layouts] wrote {count} [{scene}] layouts (3x{per_col}={3 * per_col} drinks) to {out_dir} | "
        f"masses: sprite={FULL_CAN_350ML_MASS_KG:.3f}kg pepsi={FULL_CAN_350ML_MASS_KG:.3f}kg "
        f"water={pbs.FULL_MASS_KG:.3f}kg",
        flush=True,
    )
    return out_dir


def make_place_layout(
    assets: Path,
    *,
    target_beverage: str = "sprite",
    body_side: str | None = None,
    place_xy: tuple[float, float] | None = None,
    stand_xy: tuple[float, float] | None = None,
    yaw_deg: float | None = None,
    base_pose: tuple[float, float, float] | None = None,
    scene: str = "shenzhen_lab",
) -> dict:
    """Create a clean-tabletop RoboDojo layout JSON for `g1d_place_beverage` (Task 5) paired 1:1 with Task 4.

    Spawns ONLY the single target beverage (`target_drink`, full realistic 365 g / 550 g mass) on a completely
    clean tabletop (`shenzhen_lab` desk or `round_lounge_table` oak table) and positions the robot at its aligned
    (or chair-safe jittered) `(base_x_joint, base_y_joint, base_yaw_joint)` stance.
    """
    assert target_beverage in BEVERAGE_SPECS, f"Unknown target_beverage: {target_beverage!r}"
    assert scene in SCENE_PROFILES, f"Unknown scene profile: {scene!r}"
    prof = SCENE_PROFILES[scene]
    spec = BEVERAGE_SPECS[target_beverage]
    side = (body_side or PLACE_BODY_SIDE[target_beverage]).lower()
    assert side in ("left", "right"), f"Invalid body_side: {side!r}"
    out = -1.0 if side == "left" else 1.0

    if base_pose is None:
        bx_r, by_r, byaw_deg = round(float(prof.place_base_x_offset), 5), 0.0, 0.0
    else:
        bx_r, by_r, byaw_deg = round(float(base_pose[0]), 5), round(float(base_pose[1]), 5), float(base_pose[2])
    byaw_rad_r = round(math.radians(byaw_deg), 6)
    byaw_deg_eff = math.degrees(byaw_rad_r)

    pxy_loc = (
        (out * prof.place_target_x, prof.place_target_y)
        if place_xy is None
        else (float(place_xy[0]), float(place_xy[1]))
    )
    if stand_xy is not None:
        sxy_loc = (float(stand_xy[0]), float(stand_xy[1]))
    elif base_pose is None:
        sxy_loc = (out * prof.place_stand_x, prof.place_stand_y)
    else:
        # Keep chest-front standing hold rigidly aligned to the robot's spawned (bx, by, byaw) frame!
        stand_fwd = 0.340
        base_y_canon_sta = prof.place_stand_y - stand_fwd
        cb, sb = math.cos(byaw_rad_r), math.sin(byaw_rad_r)
        rel_x, rel_y = out * prof.place_stand_x, stand_fwd
        sxy_loc = (
            -by_r + cb * rel_x - sb * rel_y,
            (base_y_canon_sta + (bx_r - float(prof.place_base_x_offset))) + sb * rel_x + cb * rel_y,
        )

    pxy = station_to_world_xy(pxy_loc, prof.station_origin_xy, prof.station_yaw_deg)
    sxy = station_to_world_xy(sxy_loc, prof.station_origin_xy, prof.station_yaw_deg)
    local_yaw = float(spec.yaw_deg if yaw_deg is None else yaw_deg)
    world_yaw = local_yaw + float(prof.station_yaw_deg)
    meta = load_meta(assets, spec)
    entry = make_beverage_entry(
        spec,
        "target_drink",
        pxy,
        col_idx=0,
        row_idx=0,
        meta=meta,
        yaw_deg=world_yaw,
        local_yaw_deg=local_yaw,
        table_height=prof.table_height,
    )
    inst_en = (
        f"From the standard standing posture holding the {spec.name_en} upright, smoothly place it upright onto the "
        "clean tabletop without hand or arm table contact and recover the standard standing posture."
    )
    inst_zh = (
        f"保持稳握{spec.name_zh}的标准站姿，将饮料平稳直立地平放到干净的桌面上，"
        "全程手和手臂不碰桌面，然后收手恢复标准站姿。"
    )
    gen: dict[str, Any] = {
        "task": "g1d_place_beverage",
        "scene": prof.room_name,
        **_station_meta(prof),
        "target_beverage": target_beverage,
        "target_mass_kg": round(float(spec.mass_kg), 4),
        "target_yaw_deg": round(local_yaw, 3),
        "body_side": side,
        "body_grip_up_m": round(float(spec.grip_up_m), 5),
        "stand_xy": [round(float(sxy[0]), 5), round(float(sxy[1]), 5)],
        "stand_lift_m": round(float(PLACE_STAND_LIFT), 5),
        "place_target_xy": [round(float(pxy[0]), 5), round(float(pxy[1]), 5)],
        "base_jitter_x_m": round(bx_r - float(prof.place_base_x_offset), 5),
        "base_jitter_y_m": by_r,
        "base_jitter_yaw_deg": round(byaw_deg, 3),
        "instruction_en": inst_en,
        "instruction_zh": inst_zh,
    }
    if (prof.canonical_scene_profile or prof.scene_key) == "round_lounge_table":
        gen["spawn_chair_clearance_mm"] = round(lounge_agv_chair_clearance_mm(bx_r, by_r, byaw_deg_eff), 2)
    return {
        "Instruction": inst_en,
        "Room": _room_entry(prof),
        "Robot": {
            "init_joint_pos": {
                "base_x_joint": bx_r,
                "base_y_joint": by_r,
                "base_yaw_joint": byaw_rad_r,
            }
        },
        "Rigid": {spec.category: [entry]},
        "Generalization": gen,
    }


def generate_place_seed(
    assets: Path,
    seed: int,
    count: int = 3,
    *,
    env_cfg: str | None = None,
    jitter_xy: float = 0.0,
    yaw_overrides: dict[str, float] | None = None,
    scene: str = "shenzhen_lab",
) -> Path:
    """Generate `count` clean-tabletop placement layouts for `g1d_place_beverage` (Task 5).

    Layouts 0, 1, 2 pair 1:1 with Task 4:
      - Layout 0: Sprite 365 g (`left` hand)
      - Layout 1: Pepsi 365 g (`left` hand)
      - Layout 2: Silver-capped Water Bottle 550 g (`right` hand)
    """
    assert scene in SCENE_PROFILES, f"Unknown scene profile: {scene!r}"
    prof = SCENE_PROFILES[scene]
    eff_env_cfg = prof.env_cfg if env_cfg is None else str(env_cfg)
    rng = np.random.default_rng(int(seed))
    out_dir = assets / "Eval_Layout/RoboDojo" / eff_env_cfg / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    yaw_overrides = yaw_overrides or {}
    for lid in range(count):
        target_bev = TARGET_BEVERAGE_ORDER[lid % len(TARGET_BEVERAGE_ORDER)]
        side = PLACE_BODY_SIDE[target_bev]
        out = -1.0 if side == "left" else 1.0
        if lid < 3 or jitter_xy <= 0.0:
            pxy_loc = (out * prof.place_target_x, prof.place_target_y)
        else:
            pxy_loc = (
                out * prof.place_target_x + float(rng.uniform(-jitter_xy, jitter_xy)),
                prof.place_target_y + float(rng.uniform(-jitter_xy, jitter_xy)),
            )
        layout = make_place_layout(
            assets,
            target_beverage=target_bev,
            body_side=side,
            place_xy=pxy_loc,
            yaw_deg=yaw_overrides.get(target_bev),
            scene=scene,
        )
        out_path = out_dir / f"g1d_place_beverage_{lid}.json"
        out_path.write_text(json.dumps(layout, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[beverage_row_layouts] wrote {count} [{scene}] clean-table place layouts to {out_dir} | "
        f"masses: sprite={FULL_CAN_350ML_MASS_KG:.3f}kg pepsi={FULL_CAN_350ML_MASS_KG:.3f}kg "
        f"water={pbs.FULL_MASS_KG:.3f}kg",
        flush=True,
    )
    return out_dir


# Full 5-axis ShenZhen lab (`real_scene5_shenzhen_lab`) mobile wholebody (66D state / 63D action) ranges:
#   1. Object/layout: column order (all 6 permutations), per-col count 3..5, col/row pitch, per-drink XY/yaw jitter
#   2. Scene appearance: desk/floor/wall materials (`plus.draw_materials` + `appearance.overrides`) & lights
#   3. Camera: head extrinsics & imaging DR (`plus.draw_camera`)
#   4. Wholebody posture: liftable desk height (`0.68..0.87 m`) + randomized initial lift & waist pitch
#   5. Mobile base: far collision-free random spawn (`start_x`, `start_y`, `start_yaw_deg`) via `plus.transform`
#      so `base_pose == [0, 0, 0]` at t=0, plus randomized valid desk-front stopping band (never a fixed point!).
FIVE_AXIS_SZLAB_TABLE_Z = (0.68, 0.87)
FIVE_AXIS_SZLAB_INIT_LIFT = (0.00, 0.34)
FIVE_AXIS_SZLAB_INIT_WAIST_PITCH_DEG = (0.0, 12.0)
FIVE_AXIS_SZLAB_MIN_LIFT_DELTA = 0.04
FIVE_AXIS_SZLAB_MOBILE_PICK = {
    "start_x": (-0.42, 0.42),
    "start_y": (-0.85, -0.35),
    "start_yaw_deg": (-22.0, 22.0),
    "stop_x": (-0.15, 0.14),
    "stop_y": (-0.160, -0.095),
    "stop_yaw_deg": (-6.0, 6.0),
    "center_stop_yaw_deg": (-11.5, -5.0),
}
FIVE_AXIS_SZLAB_MOBILE_PLACE = {
    "start_x": (-0.42, 0.42),
    "start_y": (-0.85, -0.35),
    "start_yaw_deg": (-22.0, 22.0),
    "stop_x": (-0.14, 0.14),
    "stop_y": (-0.160, -0.095),
    "stop_yaw_deg": (-7.0, 7.0),
}
_SZLAB_APPEARANCE_CACHE: tuple[dict[str, Any], Any, dict[str, Any]] | None = None


def _load_szlab_appearance() -> tuple[dict[str, Any], Any, dict[str, Any]]:
    global _SZLAB_APPEARANCE_CACHE
    if _SZLAB_APPEARANCE_CACHE is None:
        _SZLAB_APPEARANCE_CACHE = appearance.load(build_asset.SCENES_DIR / plus.SCENES["g1d_shenzhen_lab"])
    return _SZLAB_APPEARANCE_CACHE


def _apply_plus_transform_xy(xy: tuple[float, float], base: dict[str, float]) -> list[float]:
    """Exact 2D counterpart of `pour_beans_plus_layouts.transform(layout, base)`."""
    yaw = math.radians(-float(base["yaw"]))
    c, s = math.cos(yaw), math.sin(yaw)
    px, py = float(plus.ROBOT_ROOT[0]), float(plus.ROBOT_ROOT[1])
    dx, dy = float(xy[0]) - px, float(xy[1]) - py
    wx = px + c * dx - s * dy - float(base["lateral"])
    wy = py + s * dx + c * dy - float(base["distance"])
    return [round(wx, 5), round(wy, 5)]


def _draw_szlab_mobile_base_pose(
    rng: random.Random,
    *,
    spec: dict[str, tuple[float, float]],
    stop_x_range: tuple[float, float],
    stop_y_range: tuple[float, float],
    stop_yaw_range: tuple[float, float],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Sample far collision-free Shenzhen lab spawn + randomized valid desk-front stopping pose.

    Maps `(sx, sy, syaw_deg)` into `plus.transform` `base` so at t=0 `base_pose == [0, 0, 0]` (zero privilege leak)
    and returns exact `stop_base = [bx, by, byaw]` in the robot's initial `base_pose` frame.
    """
    sx = rng.uniform(*spec["start_x"])
    sy = rng.uniform(*spec["start_y"])
    syaw_deg = rng.uniform(*spec["start_yaw_deg"])

    tx = rng.uniform(min(stop_x_range), max(stop_x_range))
    ty = rng.uniform(min(stop_y_range), max(stop_y_range))
    tyaw_deg = rng.uniform(min(stop_yaw_range), max(stop_yaw_range))

    syaw = math.radians(syaw_deg)
    tyaw = math.radians(tyaw_deg)
    c, s = math.cos(-syaw), math.sin(-syaw)
    lx = c * sx - s * sy
    dy = s * sx + c * sy
    base = {"lateral": lx, "distance": dy, "yaw": syaw_deg, "lift": 0.0, "table": 0.0}

    dx_d, dy_d = tx - sx, ty - sy
    d_wx = c * dx_d - s * dy_d
    d_wy = s * dx_d + c * dy_d
    stop_bx = d_wy
    stop_by = -d_wx
    stop_byaw = tyaw - syaw

    mobile_info = {
        "start_desk": [round(sx, 4), round(sy, 4), round(syaw_deg, 2)],
        "stop_desk": [round(tx, 4), round(ty, 4), round(tyaw_deg, 2)],
        "stop_base": [round(stop_bx, 5), round(stop_by, 5), round(stop_byaw, 5)],
    }
    return base, mobile_info


def _sample_init_wholebody_posture(
    rng: random.Random,
    *,
    table_top_z: float,
    lift_range: tuple[float, float] = FIVE_AXIS_SZLAB_INIT_LIFT,
    waist_pitch_deg_range: tuple[float, float] = FIVE_AXIS_SZLAB_INIT_WAIST_PITCH_DEG,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    work_lift = float(min(max(0.080 + (float(table_top_z) - TABLE_HEIGHT), 0.010), 0.350))
    l_lo, l_hi = float(lift_range[0]), float(lift_range[1])
    init_lift = rng.uniform(l_lo, l_hi)
    for _ in range(20):
        if abs(init_lift - work_lift) >= FIVE_AXIS_SZLAB_MIN_LIFT_DELTA:
            break
        init_lift = rng.uniform(l_lo, l_hi)
    init_pitch = math.radians(rng.uniform(*waist_pitch_deg_range))
    robot_sec = {
        "init_joint_pos": {
            "LZ_mt_Joint": round(init_lift / 2.0, 5),
            "LZ_it_Joint": round(init_lift / 2.0, 5),
            "Yaw_Joint": round(init_pitch, 5),
            "torso_Joint": 0.0,
        }
    }
    wb_info = {
        "table_top_z": round(float(table_top_z), 4),
        "init_lift": round(init_lift, 4),
        "work_lift": round(work_lift, 4),
        "init_waist_pitch": round(init_pitch, 4),
    }
    return robot_sec, wb_info


def make_five_axis_mobile_pick_layout(
    assets: Path,
    *,
    rng_key: str,
    target_beverage: str | None = None,
    round_name: str = "g1d_pick_beverage_row_sharpa_w01_se_mob_wb-r1",
    level: int = 2,
    mobile_base: bool = True,
) -> dict[str, Any]:
    """Generate one full 5-axis Shenzhen Lab mobile wholebody `g1d_pick_beverage_row` layout."""
    rng = random.Random(str(rng_key))
    prof = SCENE_PROFILES["shenzhen_lab"]
    parts, _, library = _load_szlab_appearance()

    # Axis 2 (Scene appearance): materials & lighting
    mats = plus.draw_materials(rng, "g1d_shenzhen_lab", level)
    z_lo, z_hi = FIVE_AXIS_SZLAB_TABLE_Z
    if parts.get("lift"):
        r_lo, r_hi = parts["lift"]["range"]
        z_lo, z_hi = max(z_lo, r_lo), min(z_hi, r_hi)
    top = round(rng.uniform(z_lo, z_hi), 4)
    choice = {**mats, "table_top_z": top if abs(top - parts["top_z"]) > 1e-6 else None}
    room_over, top = appearance.overrides(parts, choice, library)
    _, room_cat, room_pos, _ = build_asset.SCENES["g1d_shenzhen_lab"]
    room_entry = build_asset.room_entry(room_cat, room_pos, top)
    room_entry.update({k: v for k, v in room_over.items() if v}, table_height=round(top, 4), appearance_choice=choice)

    # Axis 1 (Object / layout): column order, counts, pitch, group shift, micro per-drink XY & full 360° yaw jitter
    col_order = rng.choice(ALL_COLUMN_ORDERS)
    counts = tuple(rng.randint(PER_COL_MIN, PER_COL_MAX) for _ in range(3))
    bev_choice = target_beverage or rng.choice(TARGET_BEVERAGE_ORDER)
    target_col_idx = col_order.index(bev_choice)
    target_row = 0

    col_pitch = round(rng.uniform(0.085, 0.095), 4)
    row_pitch = round(rng.uniform(0.080, 0.088), 4)
    group_dx = round(rng.uniform(-0.050, 0.050), 4)
    front_y = round(DEFAULT_FRONT_Y + rng.uniform(-0.025, 0.025), 4)
    col_x = (round(group_dx - col_pitch, 5), round(group_dx, 5), round(group_dx + col_pitch, 5))

    grid = column_slot_positions(col_x=col_x, front_y=front_y, row_pitch=row_pitch, per_col=counts)
    metas = {k: load_meta(assets, BEVERAGE_SPECS[k]) for k in col_order}

    rigid: dict[str, list[dict[str, Any]]] = {}
    other_counter = 1
    drink_yaws_by_col: list[list[float]] = []
    target_desk_xy = (0.0, front_y)
    target_local_yaw = 0.0
    for ci, bev_key in enumerate(col_order):
        spec = BEVERAGE_SPECS[bev_key]
        entries = rigid.setdefault(spec.category, [])
        col_yaws_rec: list[float] = []
        for ri, (gx, gy) in enumerate(grid[ci]):
            # Micro XY jitter (±3.5 mm) preserving tight corridor STL clearance >= 15 mm
            jx = rng.uniform(-0.0035, 0.0035)
            jy = rng.uniform(-0.0035, 0.0035)
            xy_desk = (round(gx + jx, 5), round(gy + jy, 5))
            local_yaw = round(rng.uniform(0.0, 360.0), 2)
            col_yaws_rec.append(local_yaw)
            if ci == target_col_idx and ri == target_row:
                lbl = "target_drink"
                target_desk_xy = xy_desk
                target_local_yaw = local_yaw
            else:
                lbl = f"drink_{other_counter:02d}"
                other_counter += 1
            entries.append(
                make_beverage_entry(
                    spec,
                    lbl,
                    xy_desk,
                    col_idx=ci,
                    row_idx=ri,
                    meta=metas[bev_key],
                    yaw_deg=local_yaw,
                    local_yaw_deg=local_yaw,
                    table_height=top,
                )
            )
        drink_yaws_by_col.append(col_yaws_rec)

    # Axis 4 (Wholebody posture): randomized initial lift + waist pitch
    robot_sec, wb_info = _sample_init_wholebody_posture(rng, table_top_z=top)

    # Axis 2 & 3 (Lights + Camera extrinsics & imaging DR)
    lights, light_record = plus.draw_lights(rng, level, scene="g1d_shenzhen_lab")
    camera, imaging = plus.draw_camera(rng, level)

    # Axis 5 (Mobile base): far collision-free random spawn + randomized valid desk-front stopping band
    spec_mob = FIVE_AXIS_SZLAB_MOBILE_PICK
    pick_side = "left" if target_col_idx == 0 else "right"
    body_side = "right" if pick_side == "left" else "left"
    is_center = target_col_idx == 1
    # Keep target drink distance from robot base (`target_y - (-0.73 + stop_y)`) in [0.390, 0.460] m
    sy_lo = max(spec_mob["stop_y"][0], target_desk_xy[1] + 0.73 - 0.460)
    sy_hi = min(spec_mob["stop_y"][1], target_desk_xy[1] + 0.73 - 0.390)
    if sy_lo > sy_hi:
        sy_mid = min(max(0.5 * (sy_lo + sy_hi), spec_mob["stop_y"][0]), spec_mob["stop_y"][1])
        sy_lo = sy_hi = sy_mid
    if is_center:
        # Biased left of center column & angled right so right arm reaches center corridor cleanly
        sx_lo = max(spec_mob["stop_x"][0], group_dx - 0.130)
        sx_hi = min(spec_mob["stop_x"][1], group_dx - 0.055)
        yaw_rng = spec_mob["center_stop_yaw_deg"]
    else:
        sx_lo = max(spec_mob["stop_x"][0], group_dx - 0.065)
        sx_hi = min(spec_mob["stop_x"][1], group_dx + 0.065)
        yaw_rng = spec_mob["stop_yaw_deg"]
    if sx_lo > sx_hi:
        sx_mid = min(max(0.5 * (sx_lo + sx_hi), spec_mob["stop_x"][0]), spec_mob["stop_x"][1])
        sx_lo = sx_hi = sx_mid

    if mobile_base:
        base, mobile_info = _draw_szlab_mobile_base_pose(
            rng,
            spec=spec_mob,
            stop_x_range=(sx_lo, sx_hi),
            stop_y_range=(sy_lo, sy_hi),
            stop_yaw_range=yaw_rng,
        )
    else:
        base = plus.draw_base(rng, level)
        base = {**base, "lift": 0.0, "table": 0.0}
        mobile_info = None

    tgt_spec = BEVERAGE_SPECS[bev_choice]
    uniform_counts = len(set(counts)) == 1
    formation = f"3x{counts[0]}" if uniform_counts else f"{counts[0]}+{counts[1]}+{counts[2]}"
    station_origin_world = _apply_plus_transform_xy((0.0, 0.0), base)
    table_center_world = _apply_plus_transform_xy(prof.table_center_xy, base)
    desk_yaw_world_deg = round(-float(base["yaw"]), 4)

    gen: dict[str, Any] = {
        "task": "g1d_pick_beverage_row",
        "round": round_name,
        "split": "train",
        "levels": dict.fromkeys(pal.DIMS, int(level)),
        "scene": prof.room_name,
        **_station_meta(prof),
        "table_height_m": round(float(top), 5),
        "station_origin_xy": station_origin_world,
        "station_yaw_deg": desk_yaw_world_deg,
        "table_center_xy": table_center_world,
        "desk_pose_world": {"center_xy": table_center_world, "yaw_deg": desk_yaw_world_deg},
        "formation": formation,
        "per_col": int(counts[0] if uniform_counts else max(counts)),
        "per_col_counts": [int(n) for n in counts],
        "total_drinks": int(sum(counts)),
        "column_order": list(col_order),
        "col_x_m": list(col_x),
        "front_y_m": round(front_y, 5),
        "row_pitch_m": round(row_pitch, 5),
        "target_beverage": bev_choice,
        "target_col_idx": int(target_col_idx),
        "target_row_idx": int(target_row),
        "pick_side": pick_side,
        "body_side": body_side,
        "target_mass_kg": round(float(tgt_spec.mass_kg), 4),
        "target_yaw_deg": round(float(target_local_yaw), 3),
        "per_drink_yaws_deg": drink_yaws_by_col,
        "masses_kg": {k: round(float(BEVERAGE_SPECS[k].mass_kg), 4) for k in col_order},
        "base": {k: round(float(v), 4) for k, v in base.items()},
        "materials": mats,
        "lights": light_record,
        "wholebody": wb_info,
        "instruction_en": tgt_spec.instruction_en,
        "instruction_zh": tgt_spec.instruction_zh,
    }
    if mobile_info is not None:
        gen["mobile_base"] = mobile_info

    layout: dict[str, Any] = {
        "Instruction": tgt_spec.instruction_en,
        "Room": room_entry,
        "Robot": robot_sec,
        "Rigid": rigid,
        "Generalization": gen,
    }
    for key, value in (("Light", lights), ("Camera", camera), ("Imaging", imaging)):
        if value:
            layout[key] = value
    plus.transform(layout, base)
    return layout


def make_five_axis_mobile_place_layout(
    assets: Path,
    *,
    rng_key: str,
    target_beverage: str | None = None,
    body_side: str | None = None,
    round_name: str = "g1d_place_beverage_sharpa_w01_se_mob_wb-r1",
    level: int = 2,
    mobile_base: bool = True,
) -> dict[str, Any]:
    """Generate one full 5-axis Shenzhen Lab mobile wholebody `g1d_place_beverage` layout."""
    rng = random.Random(str(rng_key))
    prof = SCENE_PROFILES["shenzhen_lab"]
    parts, _, library = _load_szlab_appearance()

    # Axis 2 (Scene appearance): materials & lighting
    mats = plus.draw_materials(rng, "g1d_shenzhen_lab", level)
    z_lo, z_hi = FIVE_AXIS_SZLAB_TABLE_Z
    if parts.get("lift"):
        r_lo, r_hi = parts["lift"]["range"]
        z_lo, z_hi = max(z_lo, r_lo), min(z_hi, r_hi)
    top = round(rng.uniform(z_lo, z_hi), 4)
    choice = {**mats, "table_top_z": top if abs(top - parts["top_z"]) > 1e-6 else None}
    room_over, top = appearance.overrides(parts, choice, library)
    _, room_cat, room_pos, _ = build_asset.SCENES["g1d_shenzhen_lab"]
    room_entry = build_asset.room_entry(room_cat, room_pos, top)
    room_entry.update({k: v for k, v in room_over.items() if v}, table_height=round(top, 4), appearance_choice=choice)

    # Axis 1 (Object / layout): target beverage, holding arm side, clean-table target XY & full 360° yaw
    bev_choice = target_beverage or rng.choice(TARGET_BEVERAGE_ORDER)
    spec = BEVERAGE_SPECS[bev_choice]
    side = (body_side or rng.choice(("left", "right"))).lower()
    out = -1.0 if side == "left" else 1.0

    # Randomize clean-table placement spot & stop zone together so placement spot is comfortably reachable
    # on the body-holding arm's side while spanning a wide desk area & stop band!
    spec_mob = FIVE_AXIS_SZLAB_MOBILE_PLACE
    stop_x = rng.uniform(*spec_mob["stop_x"])
    stop_y = rng.uniform(*spec_mob["stop_y"])
    stop_yaw_deg = rng.uniform(*spec_mob["stop_yaw_deg"])
    # Place target relative to stopped robot: lateral offset [0.08, 0.17] on body arm side, depth [0.36, 0.45] m ahead
    lat_off = out * rng.uniform(0.085, 0.170)
    fwd_off = rng.uniform(0.365, 0.445)
    tyaw_rad = math.radians(stop_yaw_deg)
    cb, sb = math.cos(tyaw_rad), math.sin(tyaw_rad)
    px_desk = float(np.clip(stop_x + cb * lat_off - sb * fwd_off, -0.36, 0.36))
    py_desk = float(np.clip((-0.73 + stop_y) + sb * lat_off + cb * fwd_off, -0.49, -0.32))
    local_yaw = round(rng.uniform(0.0, 360.0), 2)

    meta = load_meta(assets, spec)
    entry = make_beverage_entry(
        spec,
        "target_drink",
        (px_desk, py_desk),
        col_idx=0,
        row_idx=0,
        meta=meta,
        yaw_deg=local_yaw,
        local_yaw_deg=local_yaw,
        table_height=top,
    )

    # Axis 4 (Wholebody): randomized initial lift (clamped so standing hold stays >= 0.13 m aloft) + waist pitch
    min_place_init_lift = max(FIVE_AXIS_SZLAB_INIT_LIFT[0], round(top - 0.78, 4))
    robot_sec, wb_info = _sample_init_wholebody_posture(
        rng,
        table_top_z=top,
        lift_range=(min_place_init_lift, FIVE_AXIS_SZLAB_INIT_LIFT[1]),
    )

    # Axis 2 & 3 (Lights + Camera extrinsics & imaging DR)
    lights, light_record = plus.draw_lights(rng, level, scene="g1d_shenzhen_lab")
    camera, imaging = plus.draw_camera(rng, level)

    # Axis 5 (Mobile base): far collision-free random spawn + the randomized valid stopping pose
    if mobile_base:
        base, mobile_info = _draw_szlab_mobile_base_pose(
            rng,
            spec=spec_mob,
            stop_x_range=(stop_x, stop_x),
            stop_y_range=(stop_y, stop_y),
            stop_yaw_range=(stop_yaw_deg, stop_yaw_deg),
        )
    else:
        base = plus.draw_base(rng, level)
        base = {**base, "lift": 0.0, "table": 0.0}
        mobile_info = None

    station_origin_world = _apply_plus_transform_xy((0.0, 0.0), base)
    table_center_world = _apply_plus_transform_xy(prof.table_center_xy, base)
    place_xy_world = _apply_plus_transform_xy((px_desk, py_desk), base)
    stand_xy_world = _apply_plus_transform_xy((out * prof.place_stand_x, prof.place_stand_y), base)
    desk_yaw_world_deg = round(-float(base["yaw"]), 4)

    inst_en = (
        f"Approach the table while holding the {spec.name_en} upright, smoothly place it upright onto the "
        "clean tabletop without hand or arm table contact, and recover the standard standing posture."
        if mobile_base
        else f"From the standard standing posture holding the {spec.name_en} upright, smoothly place it upright onto "
        "the clean tabletop without hand or arm table contact and recover the standard standing posture."
    )
    inst_zh = (
        f"保持稳握{spec.name_zh}靠近桌面，将饮料平稳直立地平放到干净的桌面上，"
        "全程手和手臂不碰桌面，然后收手恢复标准站姿。"
        if mobile_base
        else f"保持稳握{spec.name_zh}的标准站姿，将饮料平稳直立地平放到干净的桌面上，"
        "全程手和手臂不碰桌面，然后收手恢复标准站姿。"
    )

    gen: dict[str, Any] = {
        "task": "g1d_place_beverage",
        "round": round_name,
        "split": "train",
        "levels": dict.fromkeys(pal.DIMS, int(level)),
        "scene": prof.room_name,
        **_station_meta(prof),
        "table_height_m": round(float(top), 5),
        "station_origin_xy": station_origin_world,
        "station_yaw_deg": desk_yaw_world_deg,
        "table_center_xy": table_center_world,
        "desk_pose_world": {"center_xy": table_center_world, "yaw_deg": desk_yaw_world_deg},
        "target_beverage": bev_choice,
        "target_mass_kg": round(float(spec.mass_kg), 4),
        "target_yaw_deg": round(float(local_yaw), 3),
        "body_side": side,
        "body_grip_up_m": round(float(spec.grip_up_m), 5),
        "stand_xy": stand_xy_world,
        "stand_lift_m": round(float(PLACE_STAND_LIFT), 5),
        "place_target_xy": place_xy_world,
        "base": {k: round(float(v), 4) for k, v in base.items()},
        "materials": mats,
        "lights": light_record,
        "wholebody": wb_info,
        "instruction_en": inst_en,
        "instruction_zh": inst_zh,
    }
    if mobile_info is not None:
        gen["mobile_base"] = mobile_info

    layout: dict[str, Any] = {
        "Instruction": inst_en,
        "Room": room_entry,
        "Robot": robot_sec,
        "Rigid": {spec.category: [entry]},
        "Generalization": gen,
    }
    for key, value in (("Light", lights), ("Camera", camera), ("Imaging", imaging)):
        if value:
            layout[key] = value
    plus.transform(layout, base)
    return layout


def generate_five_axis_mobile_seed(
    assets: Path,
    seed: int,
    count: int = 12,
    *,
    task: str = "pick",
    round_name: str | None = None,
    level: int = 2,
    mobile_base: bool = True,
) -> Path:
    """Write `count` balanced 5-axis Shenzhen Lab mobile wholebody layouts into `<seed>`."""
    assert task in ("pick", "place"), f"Invalid task: {task!r}"
    task_name = "g1d_pick_beverage_row" if task == "pick" else "g1d_place_beverage"
    rname = round_name or f"{task_name}_sharpa_w01_se_mob_wb-r1"
    out_dir = assets / "Eval_Layout/RoboDojo" / "g1d_shenzhen_lab" / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lid in range(count):
        target_bev = TARGET_BEVERAGE_ORDER[lid % len(TARGET_BEVERAGE_ORDER)]
        key = f"{rname}/g1d_shenzhen_lab/{seed}/{lid}"
        if task == "pick":
            layout = make_five_axis_mobile_pick_layout(
                assets, rng_key=key, target_beverage=target_bev, round_name=rname, level=level, mobile_base=mobile_base
            )
        else:
            side = "left" if (lid // len(TARGET_BEVERAGE_ORDER)) % 2 == 0 else "right"
            layout = make_five_axis_mobile_place_layout(
                assets,
                rng_key=key,
                target_beverage=target_bev,
                body_side=side,
                round_name=rname,
                level=level,
                mobile_base=mobile_base,
            )
        (out_dir / f"{task_name}_{lid}.json").write_text(
            json.dumps(layout, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"[beverage_row_layouts] wrote {count} 5-axis mobile [{task_name}] layouts to {out_dir}", flush=True)
    return out_dir


def generate_five_axis_mobile_units(
    assets: Path,
    *,
    task: str,
    folders: tuple[int, int],
    units: int = 12,
    per_unit: int = 50,
    round_name: str | None = None,
    level: int = 2,
    mobile_base: bool = True,
) -> list[Path]:
    """Generate filler unit folders `<folder*100+50+k>` (`per_unit` layouts each) for `ofw-filler`."""
    assert task in ("pick", "place"), f"Invalid task: {task!r}"
    task_name = "g1d_pick_beverage_row" if task == "pick" else "g1d_place_beverage"
    rname = round_name or f"{task_name}_sharpa_w01_se_mob_wb-r1"
    written: list[Path] = []
    for folder in range(int(folders[0]), int(folders[1]) + 1):
        for k in range(int(units)):
            seed = folder * 100 + 50 + k
            dst = assets / "Eval_Layout/RoboDojo" / "g1d_shenzhen_lab" / str(seed)
            dst.mkdir(parents=True, exist_ok=False)
            for j in range(int(per_unit)):
                idx = int(per_unit) * k + j
                target_bev = TARGET_BEVERAGE_ORDER[idx % len(TARGET_BEVERAGE_ORDER)]
                key = f"{rname}/g1d_shenzhen_lab/{folder}/{idx}"
                if task == "pick":
                    layout = make_five_axis_mobile_pick_layout(
                        assets,
                        rng_key=key,
                        target_beverage=target_bev,
                        round_name=rname,
                        level=level,
                        mobile_base=mobile_base,
                    )
                else:
                    side = "left" if (idx // len(TARGET_BEVERAGE_ORDER)) % 2 == 0 else "right"
                    layout = make_five_axis_mobile_place_layout(
                        assets,
                        rng_key=key,
                        target_beverage=target_bev,
                        body_side=side,
                        round_name=rname,
                        level=level,
                        mobile_base=mobile_base,
                    )
                (dst / f"{task_name}_{j}.json").write_text(
                    json.dumps(layout, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            written.append(dst)
    print(
        f"[beverage_row_layouts] wrote {len(written)} filler units x {per_unit} [{task_name}] 5-axis mobile layouts "
        f"(folders {folders[0]}..{folders[1]})",
        flush=True,
    )
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Task 4 (3-column pick) & Task 5 (clean-table place) layouts")
    ap.add_argument("--assets", type=Path, default=ROOT / "Assets")
    ap.add_argument("--scene", choices=tuple(SCENE_PROFILES.keys()), default="shenzhen_lab")
    ap.add_argument("--task", choices=("pick", "place", "both"), default="pick")
    ap.add_argument("--seed", type=int, default=8400)
    ap.add_argument("--place-seed", type=int, default=8500)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--per-col", type=int, default=DEFAULT_PER_COL)
    ap.add_argument("--jitter-xy", type=float, default=0.0)
    ap.add_argument("--sprite-yaw", type=float, default=None)
    ap.add_argument("--pepsi-yaw", type=float, default=None)
    ap.add_argument("--five-axis", action="store_true", help="enable full 5-axis Shenzhen lab generalization")
    ap.add_argument(
        "--mobile-base",
        action="store_true",
        help="enable 66D/63D far-spawn mobile wholebody 5-axis mode (implies --five-axis)",
    )
    ap.add_argument("--round", default=None, help="collection round tag for 5-axis RNG seeding")
    ap.add_argument("--level", type=int, default=2, choices=(0, 1, 2))
    ap.add_argument("--folders", type=int, nargs=2, default=None, help="filler folder range F0 F1 (writes F*100+50+k)")
    ap.add_argument("--units", type=int, default=12, help="filler units per folder")
    ap.add_argument("--per-unit", type=int, default=50, help="layouts per filler unit")
    args = ap.parse_args()

    if args.five_axis or args.mobile_base:
        assert args.scene == "shenzhen_lab", "5-axis mobile mode currently targets scene='shenzhen_lab'"
        tasks = ("pick", "place") if args.task == "both" else (args.task,)
        for t in tasks:
            if args.folders is not None:
                generate_five_axis_mobile_units(
                    args.assets,
                    task=t,
                    folders=(int(args.folders[0]), int(args.folders[1])),
                    units=args.units,
                    per_unit=args.per_unit,
                    round_name=args.round,
                    level=args.level,
                    mobile_base=bool(args.mobile_base),
                )
            else:
                s = args.place_seed if (t == "place" and args.task == "both") else args.seed
                generate_five_axis_mobile_seed(
                    args.assets,
                    s,
                    count=args.count,
                    task=t,
                    round_name=args.round,
                    level=args.level,
                    mobile_base=bool(args.mobile_base),
                )
        return

    yaws = {}
    if args.sprite_yaw is not None:
        yaws["sprite"] = args.sprite_yaw
    if args.pepsi_yaw is not None:
        yaws["pepsi"] = args.pepsi_yaw
    if args.task in ("pick", "both"):
        generate_seed(
            args.assets,
            args.seed,
            args.count,
            per_col=args.per_col,
            jitter_xy=args.jitter_xy,
            yaw_overrides=yaws or None,
            scene=args.scene,
        )
    if args.task in ("place", "both"):
        p_seed = args.place_seed if args.task == "both" else args.seed
        generate_place_seed(
            args.assets,
            p_seed,
            args.count,
            jitter_xy=args.jitter_xy,
            yaw_overrides=yaws or None,
            scene=args.scene,
        )


if __name__ == "__main__":
    main()
