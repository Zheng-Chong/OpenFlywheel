#!/usr/bin/env python3
"""Generate ShenZhen lab (`g1d_shenzhen_lab`) layouts for:
1. `g1d_pour_water_bottle_cup`: bimanual pouring from `Rigid/plastic_bottle/00000` into `Rigid/plastic_cup/00000`
   targeting ~70% cup fill (7 分满, ~140 ml settled inside 248 ml cup).
2. `g1d_place_water_cup`: clean-tabletop placement of the ~70%-filled water cup starting from the exact final
   standard standing posture of Task 1 (NO water bottle on the table).

Supports:
- Standard fixed-base mode (`fast=False`: `fro=0.0015 m` ~17k bottle / ~8.7k cup pts; `fast=True`: `fro=0.0024 m`
  coarse preview without isosurface).
- Full 5-axis mobile whole-body mode (`--mobile-base` / `--five-axis`):
  1. Object/layout: bottle & cup XY + yaw jitter within ergonomic bimanual pouring/placing workspace;
  2. Scene appearance: desk/floor/wall materials (`pour_beans_plus_layouts.draw_materials` + `appearance.overrides`) &
     intensity-capped lights (`draw_lights(..., scene="g1d_shenzhen_lab")`);
  3. Camera: head pose + imaging DR (`draw_camera`);
  4. Whole-body posture: randomized `table_top_z` (`[0.70, 0.86]` m) + randomized `init_lift` & `init_waist_pitch`;
  5. Mobile base: far random collision-free initial spawn in Shenzhen Lab (`base_pose == [0, 0, 0]` at `t=0` via
     `transform_about_root`, zero privilege leak) + randomized valid desk-front stopping zone (never a fixed point!).

Usage:
    python scripts/dexhands/pour_water_layouts.py --assets Assets --seed 8100 --count 4 --task both --fast
    python scripts/dexhands/pour_water_layouts.py --assets Assets --seed 8200 --count 10 --task both --mobile-base
    python scripts/dexhands/pour_water_layouts.py --assets Assets --folders 4330 4335 --units 12 --per-unit 40 \
        --task pour --mobile-base --round g1d_pour_water_bottle_cup_sharpa_w01_se_mob_wb-r1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.datagen import pour_beans_plus_layouts as plus  # noqa: E402
from scripts.g1d import build_asset  # noqa: E402
from scripts.objects import plastic_bottle_shape as pbs  # noqa: E402
from scripts.scenes import appearance  # noqa: E402

# ShenZhen lab (real_scene5_shenzhen_lab): tabletop z=0.75 m, front edge y=-0.60 m,
# ergonomic water-task robot root at y=-0.84 m (env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml)
ROOM_CATEGORY = "real_scene5"
ROOM_NAME = "real_scene5_shenzhen_lab"
ROOM_POS = [0.0, -0.30, 0.0]
TABLE_HEIGHT = 0.75
WATER_ROBOT_ROOT = np.array([0.0, -0.84], dtype=np.float64)

# Exact profile of Rigid/plastic_cup/00000 (make_water_cup.py --plastic:
# H=0.095, R0=0.026, R1=0.036, T_WALL=0.002, T_BOT=0.003, interior volume ~248 ml)
CUP_H = 0.095
CUP_R0, CUP_R1 = 0.026, 0.036
CUP_T_WALL, CUP_T_BOT = 0.002, 0.003

# Target relaxed PBD water volumes:
# - Bottle starts with 330 ml (~60% full of 550 ml PET bottle, clearly visibly half-to-two-thirds full!)
# - Pour stops at ~70% cup fill (7 分满, ~150-158 ml HCP / ~66 mm settled water height inside 95 mm / 248 ml cup),
#   leaving ~170-180 ml remaining cleanly inside the bottle when placed back upright on the desk.
BOTTLE_TARGET_VOL_ML = 330.0  # ~60% full in 550 ml bottle; pours ~45-48% (~155 ml) to reach 7 分满 in cup
CUP_TARGET_VOL_ML = 166.0  # Task 2 cup starts directly at ~70% full (7 分满)

WATER_FRO_FULL = 0.0015  # high-precision preview / final render (~17k bottle / ~8.7k cup pts)
WATER_FRO_PROD = 0.0020  # production 5-axis mobile datagen (~7.3k bottle / ~3.6k cup pts, real isosurface!)
WATER_FRO_FAST = 0.0024  # fast coarse preview (~4,200 bottle / ~1,850 cup pts, no isosurface)
WATER_FRO = WATER_FRO_FULL
WATER_SPACING = 2.0 * WATER_FRO_FULL
WATER_TARGET_MASS_KG = BOTTLE_TARGET_VOL_ML / 1000.0

WATER_MDL = "$Robodojo_ASSETS/Material/Fluid/Water_Clear.mdl"

# Final standing posture cup XY (must stay synchronized 1:1 with pour_water_sharpa.CUP_STAND_{X,Y})
CUP_STAND_X = 0.140
CUP_STAND_Y = -0.460

# Whole-body posture generalization bounds for 5-axis water tasks in ShenZhen lab (real_scene5_shenzhen_lab)
WATER_WHOLEBODY_DEFAULT = {
    "table_top_z": (0.70, 0.86),
    "init_lift": (0.02, 0.30),
    "init_waist_pitch_deg": (0.0, 10.0),
    "init_waist_pitch_deg_place": (0.0, 8.0),
    "min_lift_delta": 0.04,
}

# Collision-free far initial spawn & randomized valid desk-front stopping band (relative to WATER_ROBOT_ROOT=[0,-0.84],
# facing +Y in real_scene5_shenzhen_lab open floor y in [-8.0, -0.30], x in [-5.0, 1.5]).
# Never stops at a fixed point: each episode samples a random reachable (stop_x, stop_y, stop_yaw).
WATER_MOBILE_BASE_SPEC = {
    "start_x": (-0.42, 0.42),
    "start_y": (-0.85, -0.25),
    "start_yaw_deg": (-22.0, 22.0),
    "stop_x": (-0.08, 0.08),
    "stop_y": (-0.08, -0.02),
    "stop_yaw_deg": (-6.0, 6.0),
}

POUR_INSTRUCTIONS_EN = (
    (
        "Walk up to the table, pick up the clear plastic water bottle on the {bottle_side} and the clear plastic cup"
        " on the {cup_side}, pour water to about 70% full into the cup, set the bottle back upright on the table,"
        " and hold the filled cup upright in a standing posture."
    ),
    (
        "Approach the desk, grasp the transparent water bottle on the {bottle_side} and the disposable plastic cup"
        " on the {cup_side}, pour water until the cup is roughly 70% full, return the bottle upright onto the"
        " tabletop, and stand holding the cup steadily."
    ),
    (
        "Move to the front of the workbench, pick up the capless water bottle ({bottle_side}) and plastic cup"
        " ({cup_side}), pour drinking water to around seven-tenths full in the cup, place the bottle back on the"
        " desk, and keep holding the cup upright."
    ),
)

POUR_INSTRUCTIONS_ZH = (
    "走到桌前，拿起{bottle_side}的无盖透明塑料矿泉水瓶和{cup_side}的透明一次性塑料杯，将水倒入塑料杯至约七分满，然后把水瓶放回桌面，拿着水杯恢复标准站姿。",
    "移动到实验桌前，分别拿起{bottle_side}的透明水瓶和{cup_side}的塑料杯，向杯中倒水至七分满左右，把水瓶直立放回桌面并端稳水杯站立。",
    "靠近工作台，抓取{bottle_side}的矿泉水瓶和{cup_side}的一次性水杯，平稳倒水至大约七分满，放回水瓶后保持端杯标准站姿。",
)

PLACE_INSTRUCTIONS_EN = (
    (
        "Carry the 70%-filled water cup smoothly to the table, place the cup upright onto the clean tabletop without"
        " spilling, and return to the standard standing posture."
    ),
    (
        "Walk gently up to the desk while keeping the filled water cup level, set the cup steadily onto the clean"
        " tabletop without splashing, and retract to a relaxed standing pose."
    ),
    (
        "Approach the workbench carefully holding the 70%-full plastic water cup, lower it upright onto the tabletop"
        " without spilling any water, release it, and recover the standing posture."
    ),
)

PLACE_INSTRUCTIONS_ZH = (
    "平稳端着七分满的水杯走到桌前，将水杯直立轻放到干净的桌面上不洒水，然后收手恢复标准站姿。",
    "保持手中七分满水杯水平不晃动，移动到实验桌前把水杯稳稳放上桌面，松手后恢复站姿。",
    "端稳装有七分满水的塑料杯靠近工作台，平稳放到干净桌面并避免洒水，随后收回手臂保持标准站姿。",
)


def plastic_cup_cavity_profile() -> dict:
    """Exact cup_profile-compatible cavity/body profile for Rigid/plastic_cup/00000 (root at bbox centre)."""
    half_h = CUP_H / 2.0
    zs_bot = np.linspace(CUP_T_BOT, CUP_H, 20)
    r_in = [round(float(CUP_R0 + (CUP_R1 - CUP_R0) * z / CUP_H - CUP_T_WALL), 5) for z in zs_bot]
    z_cav = [round(float(z - half_h), 5) for z in zs_bot]

    zb_bot = np.linspace(0.0, CUP_H, 16)
    r_out = [round(float(CUP_R0 + (CUP_R1 - CUP_R0) * z / CUP_H), 5) for z in zb_bot]
    z_body = [round(float(z - half_h), 5) for z in zb_bot]

    return {
        "axis": [0.0, 0.0],
        "z": z_cav,
        "r": r_in,
        "r_in": r_in,
        "bottom": round(-half_h, 5),
        "top": round(half_h, 5),
        "body": {"z": z_body, "r": r_out},
        "handle": None,
        # Mid-to-upper cup grasp (62 mm above bottom on 95 mm cup): balanced near 70%-filled water CoM,
        # gives >= +12 mm pinky_MC tabletop clearance across full [0.70, 0.86] m 5-axis table height range.
        "grip_up": 0.062,
    }


def hex_cylinder_points(radius: float, z0: float, z1: float, spacing: float) -> list[list[float]]:
    """Hexagonal close-packed particle centres inside cylinder r <= radius, z in [z0, z1] (vessel-centred coords)."""
    dz = spacing * math.sqrt(2.0 / 3.0)
    dy = spacing * math.sqrt(3.0) / 2.0
    pts = []
    for layer, z in enumerate(np.arange(z0, z1 + 1e-9, dz)):
        for row, y in enumerate(np.arange(-radius, radius + 1e-9, dy)):
            off = spacing / 2.0 * ((row + layer) % 2) + (spacing * math.sqrt(3.0) / 6.0 if layer % 2 else 0.0)
            xs = np.arange(-radius + off, radius + 1e-9, spacing)
            keep = (xs * xs + y * y) <= (radius * radius)
            for x in xs[keep]:
                pts.append([round(float(x), 5), round(float(y), 5), round(float(z), 5)])
    return pts


def hex_bottle_water_points(fro: float, target_vol_ml: float = BOTTLE_TARGET_VOL_ML) -> list[list[float]]:
    """Generate relaxed-spacing HCP water particles strictly inside Rigid/plastic_bottle/00000 for target_vol_ml.

    Follows the true axisymmetric inner cavity profile (`pbs.inner_collider_radius(z)`) from the bottom slab up
    into the lower shoulder so 300-340 ml fits cleanly with zero wall overlap or neck particles.
    """
    spacing = 2.0 * fro
    v_cell_ml = ((spacing * 1000.0) ** 3) / math.sqrt(2.0) / 1000.0
    target_n = max(100, int(round(target_vol_ml / v_cell_ml)))

    half_h = pbs.H / 2.0
    dz = spacing * math.sqrt(2.0 / 3.0)
    dy = spacing * math.sqrt(3.0) / 2.0
    z0_bot = pbs.FIL + 1.5 * fro + 0.001
    z1_max = pbs.Z_NECK - 0.008  # stay comfortably below the narrow bottle neck
    pts: list[list[float]] = []
    for layer, z_bot in enumerate(np.arange(z0_bot, z1_max + 1e-9, dz)):
        r_in_z = pbs.inner_collider_radius(float(z_bot))
        rc = r_in_z - 1.35 * fro - 0.001
        if rc <= 0.004:
            break
        for row, y in enumerate(np.arange(-rc, rc + 1e-9, dy)):
            off = spacing / 2.0 * ((row + layer) % 2) + (spacing * math.sqrt(3.0) / 6.0 if layer % 2 else 0.0)
            xs = np.arange(-rc + off, rc + 1e-9, spacing)
            keep = (xs * xs + y * y) <= (rc * rc)
            for x in xs[keep]:
                pts.append([round(float(x), 5), round(float(y), 5), round(float(z_bot - half_h), 5)])
        if len(pts) >= target_n:
            break
    if len(pts) > target_n:
        pts = pts[:target_n]
    return pts


def hex_cup_frustum_points(fro: float, target_vol_ml: float = CUP_TARGET_VOL_ML) -> list[list[float]]:
    """Generate relaxed-spacing HCP water particles strictly inside Rigid/plastic_cup/00000 for ~70% full."""
    spacing = 2.0 * fro
    v_cell_ml = ((spacing * 1000.0) ** 3) / math.sqrt(2.0) / 1000.0
    target_n = max(100, int(round(target_vol_ml / v_cell_ml)))

    half_h = CUP_H / 2.0
    dz = spacing * math.sqrt(2.0 / 3.0)
    dy = spacing * math.sqrt(3.0) / 2.0
    z0_bot = CUP_T_BOT + 2.2 * fro + 0.0020
    z1_max = 0.088  # 7 mm below 95 mm rim; zero initial contact-offset overlap with cup walls/bottom at 300 Hz
    pts: list[list[float]] = []
    for layer, z_bot in enumerate(np.arange(z0_bot, z1_max + 1e-9, dz)):
        r_in_z = CUP_R0 + (CUP_R1 - CUP_R0) * (z_bot / CUP_H) - CUP_T_WALL
        rc = max(0.004, r_in_z - 2.0 * fro - 0.0020)
        for row, y in enumerate(np.arange(-rc, rc + 1e-9, dy)):
            off = spacing / 2.0 * ((row + layer) % 2) + (spacing * math.sqrt(3.0) / 6.0 if layer % 2 else 0.0)
            xs = np.arange(-rc + off, rc + 1e-9, spacing)
            keep = (xs * xs + y * y) <= (rc * rc)
            for x in xs[keep]:
                pts.append([round(float(x), 5), round(float(y), 5), round(float(z_bot - half_h), 5)])
        if len(pts) >= target_n:
            break
    if len(pts) > target_n:
        pts = pts[:target_n]
    return pts


def load_meta(assets: Path, rel_id: str) -> dict:
    p = assets / "Object/Real2Sim" / rel_id / "metadata.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def draw_water_mobile_base(
    py_rng: random.Random,
    focus_xy: tuple[float, float],
    obj_points_xy: list[tuple[float, float]] | None = None,
    *,
    root_xy: np.ndarray = WATER_ROBOT_ROOT,
    spec_override: dict | None = None,
) -> tuple[dict, dict]:
    """Draw a collision-free far initial spawn and randomized valid desk-front stopping pose for ShenZhen lab water.

    Returns `(base, mobile_info)` where `base` is fed to `transform_about_root(layout, base, root_xy)` so that at t=0
    `base_pose == [0, 0, 0]` (zero privilege leak) while the robot sits at `root_xy + start_desk` in the desk frame,
    and `mobile_info["stop_base"] = [bx, by, byaw]` is the exact target in the robot's initial `base_pose` frame
    (`+bx` forward / world `+Y`, `+by` left / world `-X`, `+byaw` CCW rad).
    """
    spec = dict(WATER_MOBILE_BASE_SPEC)
    if isinstance(spec_override, dict):
        spec.update(spec_override)

    sx = py_rng.uniform(*spec["start_x"])
    sy = py_rng.uniform(*spec["start_y"])
    syaw_deg = py_rng.uniform(*spec["start_yaw_deg"])

    fx = float(focus_xy[0])
    tx_lo, tx_hi = float(spec["stop_x"][0]), float(spec["stop_x"][1])
    ty_lo, ty_hi = float(spec["stop_y"][0]), float(spec["stop_y"][1])
    pts = list(obj_points_xy or ())
    if pts:
        # Keep every vessel comfortably within ergonomic dual-arm bimanual reach relative to robot at root_xy + [tx, ty]
        max_lat = 0.23
        for ox, oy in pts:
            tx_lo = max(tx_lo, float(ox) - max_lat)
            tx_hi = min(tx_hi, float(ox) + max_lat)
            # Distance ahead of robot root y = root_xy[1] + ty must stay in [0.36, 0.51] m
            ty_lo = max(ty_lo, float(oy) - float(root_xy[1]) - 0.51)
            ty_hi = min(ty_hi, float(oy) - float(root_xy[1]) - 0.36)
    if tx_lo > tx_hi:
        tx_mid = 0.5 * (tx_lo + tx_hi)
        tx_lo = tx_hi = float(min(max(tx_mid, spec["stop_x"][0]), spec["stop_x"][1]))
    if ty_lo > ty_hi:
        ty_mid = 0.5 * (ty_lo + ty_hi)
        ty_lo = ty_hi = float(min(max(ty_mid, spec["stop_y"][0]), spec["stop_y"][1]))

    tx_raw = 0.30 * fx + py_rng.uniform(-0.08, 0.08)
    tx = float(min(max(tx_raw, tx_lo), tx_hi))
    ty = float(py_rng.uniform(ty_lo, ty_hi))
    tyaw_deg = float(py_rng.uniform(*spec["stop_yaw_deg"]))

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
        "root_xy": [round(float(root_xy[0]), 4), round(float(root_xy[1]), 4)],
    }
    return base, mobile_info


def transform_point_about_root(pt_xyz, base: dict, root_xy: np.ndarray = WATER_ROBOT_ROOT) -> np.ndarray:
    """Apply the rigid robot-frame base transform `(lateral, distance, yaw)` to a 3D desk-frame point."""
    yaw = math.radians(-float(base["yaw"]))
    rot = Rotation.from_euler("z", yaw)
    shift = -np.array([float(base["lateral"]), float(base["distance"]), 0.0], dtype=np.float64)
    pivot = np.array([float(root_xy[0]), float(root_xy[1]), 0.0], dtype=np.float64)
    return pivot + rot.apply(np.asarray(pt_xyz, dtype=np.float64) - pivot) + shift


def transform_about_root(layout: dict, base: dict, root_xy: np.ndarray = WATER_ROBOT_ROOT) -> None:
    """Rigidly transform Room/Rigid/Fluid/Light around `root_xy` so robot starts at `base_pose == [0, 0, 0]`."""
    yaw = math.radians(-float(base["yaw"]))
    rot = Rotation.from_euler("z", yaw)
    shift = -np.array([float(base["lateral"]), float(base["distance"]), 0.0], dtype=np.float64)
    pivot = np.array([float(root_xy[0]), float(root_xy[1]), 0.0], dtype=np.float64)

    def move(entry: dict) -> None:
        entry["default_pos"] = [
            round(float(v), 5) for v in pivot + rot.apply(np.asarray(entry["default_pos"], dtype=float) - pivot) + shift
        ]
        w, x, y, z = entry["default_ori"]
        qx, qy, qz, qw = (rot * Rotation.from_quat([x, y, z, w])).as_quat()
        entry["default_ori"] = [float(qw), float(qx), float(qy), float(qz)]

    move(layout["Room"])
    for section in ("Rigid", "Fluid"):
        for group in (layout.get(section) or {}).values():
            for entry in group:
                move(entry)
    for lcfg in (layout.get("Light") or {}).values():
        common = lcfg.get("common") if isinstance(lcfg, dict) else None
        if isinstance(common, dict) and "initial_pos_range" in common:
            pr = common["initial_pos_range"]
            if len(pr) == 6:
                p0 = pivot + rot.apply(np.asarray(pr[:3], dtype=float) - pivot) + shift
                p1 = pivot + rot.apply(np.asarray(pr[3:], dtype=float) - pivot) + shift
                common["initial_pos_range"] = [round(float(v), 4) for v in (*p0, *p1)]


def _scene_appearance_bundle():
    """Load real_scene5_shenzhen_lab parts & material library for 5-axis material + table-height DR."""
    return appearance.load(build_asset.SCENES_DIR / ROOM_NAME)


def _apply_five_axis_scene_camera_body(
    layout: dict,
    py_rng: random.Random,
    *,
    table_z: float,
    is_place: bool,
    wholebody_cfg: dict | None = None,
) -> tuple[dict, dict, list]:
    """Attach 5-axis scene materials, capped lights, camera/imaging DR, and randomized wholebody init posture."""
    parts, _, library = _scene_appearance_bundle()
    wb = dict(WATER_WHOLEBODY_DEFAULT, **(wholebody_cfg or {}))
    mats = plus.draw_materials(py_rng, "g1d_shenzhen_lab", 2)
    choice = {**mats, "table_top_z": round(table_z, 4) if abs(table_z - parts["top_z"]) > 1e-6 else None}
    room_over, actual_top = appearance.overrides(parts, choice, library)
    layout["Room"].update({k: v for k, v in room_over.items() if v}, appearance_choice=choice)
    layout["Room"]["table_height"] = round(float(actual_top), 4)
    dz_top = float(actual_top) - float(table_z)
    if abs(dz_top) > 1e-6:
        for section in ("Rigid", "Fluid"):
            for group in (layout.get(section) or {}).values():
                for entry in group:
                    pos = list(entry["default_pos"])
                    pos[2] = round(float(pos[2]) + dz_top, 5)
                    entry["default_pos"] = pos

    lights, light_record = plus.draw_lights(py_rng, 2, scene="g1d_shenzhen_lab")
    camera, imaging = plus.draw_camera(py_rng, 2)
    for key, value in (("Light", lights), ("Camera", camera), ("Imaging", imaging)):
        if value:
            layout[key] = value

    # Whole-body initial lift & waist pitch randomization (robot adapts cleanly to target desk height!)
    work_lift = float(min(max(actual_top - 0.68, 0.02), 0.25))
    l_lo, l_hi = wb["init_lift"]
    min_dl = float(wb["min_lift_delta"])
    init_lift = py_rng.uniform(l_lo, l_hi)
    for _ in range(20):
        if abs(init_lift - work_lift) >= min_dl:
            break
        init_lift = py_rng.uniform(l_lo, l_hi)
    pitch_key = "init_waist_pitch_deg_place" if is_place else "init_waist_pitch_deg"
    p_lo, p_hi = wb[pitch_key]
    init_pitch = math.radians(py_rng.uniform(p_lo, p_hi))
    layout["Robot"] = {
        "init_joint_pos": {
            "LZ_mt_Joint": round(init_lift / 2.0, 5),
            "LZ_it_Joint": round(init_lift / 2.0, 5),
            "Yaw_Joint": round(init_pitch, 5),
            "torso_Joint": 0.0,
        }
    }
    wb_info = {
        "table_top_z": round(float(actual_top), 4),
        "init_lift": round(float(init_lift), 4),
        "work_lift": round(float(work_lift), 4),
        "init_waist_pitch": round(float(init_pitch), 4),
    }
    return wb_info, mats, light_record


def _water_entry(
    default_pos: list[float],
    relative_plane: str,
    water_pts: list[list[float]],
    fro: float,
    target_vol_ml: float,
    fast: bool,
    *,
    default_ori: list[float] | None = None,
) -> dict:
    spacing = 2.0 * fro
    mass_kg = round(target_vol_ml / 1000.0, 4)
    n_pts = max(len(water_pts), 1)
    p_mass = round(mass_kg / n_pts, 8)
    contact_off = round(max(0.0025, 1.55 * fro), 5)
    rest_off = round(max(0.0020, 1.25 * fro), 5)

    if fast:
        # Plan B fast preview: disable expensive GPU marching-cubes isosurface & smoothing passes so
        # FluidObject renders visible water particle spheres directly (~3-5x faster iteration).
        iso_cfg = {}
    else:
        is_prod = fro >= 0.0019
        iso_cfg = {
            "max_vertices": 1024 * 1024,
            "max_triangles": 2 * 1024 * 1024,
            "max_subgrids": 1024 if is_prod else 4096,
            "grid_spacing": round((1.85 if is_prod else 1.5) * fro, 6),
            "surface_distance": round((2.6 if is_prod else 2.4) * fro, 6),
            "smoothing_radius": round((1.8 if is_prod else 1.6) * fro, 6),
            "filtering_passes": "GS" if is_prod else "GSRS",
            "mesh_smoothing_passes": 1 if is_prod else 2,
            "normal_smoothing_passes": 1 if is_prod else 2,
        }

    return {
        "category": "water",
        "category_idx": 0,
        "label": "water",
        "default_pos": list(default_pos),
        "default_ori": list(default_ori) if default_ori is not None else [1.0, 0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "relative_plane": relative_plane,
        "visual": {
            "visible": True,
            "visual_mdl_path": WATER_MDL,
            "scale": [1.0, 1.0, 1.0],
        },
        "physics": {
            "type": "fluid",
            "mass": mass_kg,
            "particle_mass": p_mass,
            "interaction_with_object": True,
            "spawn": {"points": water_pts},
            "particle_system": {
                "particle_contact_offset": contact_off,
                "contact_offset": contact_off,
                "rest_offset": rest_off,
                "fluid_rest_offset": fro,
                "solid_rest_offset": fro,
                "max_velocity": 2.0,
                "smoothing": not fast,
                "anisotropy": not fast,
                "isosurface": not fast,
            },
            "particle_material": {
                "cohesion": 0.015,
                "friction": 0.05,
                "damping": 0.02,
                "gravity_scale": 1.0,
                "viscosity": 0.005,
                "surface_tension": 0.008,
                "vorticity_confinement": 0.5,
            },
            "water": {
                "volume_ml": round(target_vol_ml, 1),
                "density": 1000.0,
                "spacing": round(spacing, 6),
                "fast_preview": bool(fast),
                "isosurface": iso_cfg,
                "anisotropy": {} if fast else {"scale": 4.0, "min": 0.8, "max": 2.0},
                "smoothing": {} if fast else {"strength": 0.35},
            },
        },
    }


def _yaw_quat_wxyz(yaw_deg: float) -> list[float]:
    half = math.radians(float(yaw_deg)) * 0.5
    return [round(math.cos(half), 6), 0.0, 0.0, round(math.sin(half), 6)]


def _cup_entry(
    assets: Path,
    cup_xy: tuple[float, float],
    need_check_stable: bool = True,
    *,
    table_height: float = TABLE_HEIGHT,
    yaw_deg: float = 0.0,
) -> dict:
    cup_meta = load_meta(assets, "Rigid/plastic_cup/00000")
    cup_cav = plastic_cup_cavity_profile()
    cup_z = float(table_height) - float(cup_cav["bottom"])
    cup_physics = dict(
        cup_meta.get(
            "physics",
            {
                "mass": 0.03,
                "size": [0.072, 0.072, 0.095],
            },
        ),
        type="rigid",
    )
    return {
        "category": "plastic_cup",
        "category_idx": 0,
        "label": "target_cup",
        "default_pos": [round(float(cup_xy[0]), 4), round(float(cup_xy[1]), 4), round(float(cup_z + 0.001), 5)],
        "default_ori": _yaw_quat_wxyz(yaw_deg),
        "scale": [1.0, 1.0, 1.0],
        "physics": cup_physics,
        "visual": {},
        "relative_plane": "Table",
        "need_check_stable": bool(need_check_stable),
        "cavity": cup_cav,
    }


def make_layout(
    assets: Path,
    bottle_xy: tuple[float, float],
    cup_xy: tuple[float, float],
    rng: np.random.Generator,
    *,
    fast: bool = False,
    fro: float | None = None,
    five_axis: bool = False,
    mobile_base: bool = False,
    py_rng: random.Random | None = None,
    round_name: str | None = None,
) -> dict:
    """Task 1 layout: bottle + empty cup + water inside bottle (sized for ~70% cup fill / 7 分满)."""
    if mobile_base:
        five_axis = True
    if py_rng is None:
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))

    table_height = TABLE_HEIGHT
    bottle_yaw_deg = 0.0
    cup_yaw_deg = 0.0
    if five_axis:
        parts, _, _ = _scene_appearance_bundle()
        z_lo, z_hi = WATER_WHOLEBODY_DEFAULT["table_top_z"]
        if parts.get("lift"):
            r_lo, r_hi = parts["lift"]["range"]
            z_lo, z_hi = max(z_lo, r_lo), min(z_hi, r_hi)
        table_height = round(py_rng.uniform(z_lo, z_hi), 4)
        bottle_yaw_deg = round(py_rng.uniform(-180.0, 180.0), 2)
        cup_yaw_deg = round(py_rng.uniform(-180.0, 180.0), 2)

    bottle_meta = load_meta(assets, "Rigid/plastic_bottle/00000")
    bottle_cav = bottle_meta.get("cavity") or pbs.bottle_cavity_profile()
    bottle_z = table_height - float(bottle_cav["bottom"])

    if fro is None:
        if fast:
            fro = WATER_FRO_FAST
        elif five_axis:
            fro = WATER_FRO_PROD
        else:
            fro = WATER_FRO_FULL
    water_pts = hex_bottle_water_points(float(fro), BOTTLE_TARGET_VOL_ML)
    n_pts = len(water_pts)

    bottle_side = "right" if bottle_xy[0] > cup_xy[0] else "left"
    cup_side = "left" if bottle_xy[0] > cup_xy[0] else "right"
    side_zh = "右边" if bottle_side == "right" else "左边"
    cup_side_zh = "左边" if bottle_side == "right" else "右边"
    if five_axis:
        if py_rng.random() < 0.5:
            instr = py_rng.choice(POUR_INSTRUCTIONS_EN).format(bottle_side=bottle_side, cup_side=cup_side)
        else:
            instr = py_rng.choice(POUR_INSTRUCTIONS_ZH).format(bottle_side=side_zh, cup_side=cup_side_zh)
    else:
        instr = (
            f"Pick up the clear plastic water bottle on the {bottle_side} and the clear plastic cup on the {cup_side}, "
            f"pour water to about 70% full into the cup, set the bottle back upright on the table, "
            f"and hold the filled cup upright in a standing posture."
            if rng.random() < 0.5
            else (
                f"拿起{side_zh}的无盖透明塑料矿泉水瓶和{cup_side_zh}的透明一次性塑料杯，"
                "将水倒入塑料杯至约七分满，然后把水瓶放回桌面，拿着水杯恢复标准站姿。"
            )
        )

    bottle_physics = dict(
        bottle_meta.get(
            "physics",
            {
                "mass": pbs.MASS_KG,
                "size": [round(2 * pbs.R, 5), round(2 * pbs.R, 5), round(pbs.H, 5)],
                "static_friction": pbs.STATIC_FRICTION,
                "dynamic_friction": pbs.DYNAMIC_FRICTION,
            },
        ),
        type="rigid",
    )
    bottle_ori = _yaw_quat_wxyz(bottle_yaw_deg)
    bottle_entry = {
        "category": "plastic_bottle",
        "category_idx": 0,
        "label": "source_bottle",
        "default_pos": [
            round(float(bottle_xy[0]), 4),
            round(float(bottle_xy[1]), 4),
            round(float(bottle_z + 0.001), 5),
        ],
        "default_ori": bottle_ori,
        "scale": [1.0, 1.0, 1.0],
        "physics": bottle_physics,
        "visual": {},
        "relative_plane": "Table",
        "need_check_stable": True,
        "cavity": bottle_cav,
    }
    cup_entry = _cup_entry(assets, cup_xy, need_check_stable=True, table_height=table_height, yaw_deg=cup_yaw_deg)
    water_entry = _water_entry(
        bottle_entry["default_pos"],
        "source_bottle",
        water_pts,
        float(fro),
        BOTTLE_TARGET_VOL_ML,
        fast=fast,
        default_ori=bottle_ori,
    )

    layout: dict = {
        "Instruction": instr,
        "Room": {
            "default": ROOM_CATEGORY,
            "default_pos": list(ROOM_POS),
            "default_ori": [1.0, 0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "collision": False,
            "table_height": table_height,
        },
        "Rigid": {
            "plastic_bottle": [bottle_entry],
            "plastic_cup": [cup_entry],
        },
        "Fluid": {
            "water": [water_entry],
        },
        "Generalization": {
            "task": "g1d_pour_water_bottle_cup",
            "scene": ROOM_NAME,
            "source_bottle": "Real2Sim/Rigid/plastic_bottle/00000",
            "target_cup": "Real2Sim/Rigid/plastic_cup/00000",
            "bottle_side": bottle_side,
            "cup_side": cup_side,
            "bottle_desk_xy": [round(float(bottle_xy[0]), 4), round(float(bottle_xy[1]), 4)],
            "cup_desk_xy": [round(float(cup_xy[0]), 4), round(float(cup_xy[1]), 4)],
            "bottle_yaw_deg": bottle_yaw_deg,
            "cup_yaw_deg": cup_yaw_deg,
            "water_particles": n_pts,
            "water_fro": round(float(fro), 6),
            "water_mass_kg": round(BOTTLE_TARGET_VOL_ML / 1000.0, 4),
            "target_cup_fill": 0.70,
            "fast_preview": bool(fast),
        },
    }
    if round_name:
        layout["Generalization"]["round"] = str(round_name)

    if five_axis:
        wb_info, mats, light_record = _apply_five_axis_scene_camera_body(
            layout, py_rng, table_z=table_height, is_place=False
        )
        layout["Generalization"]["levels"] = {"spatial": 2, "scene": 2, "object": 2, "camera": 2, "language": 2}
        layout["Generalization"]["wholebody"] = wb_info
        layout["Generalization"]["materials"] = mats
        layout["Generalization"]["lights"] = light_record

    if mobile_base:
        focus_xy = (0.5 * (bottle_xy[0] + cup_xy[0]), 0.5 * (bottle_xy[1] + cup_xy[1]))
        base, mobile_info = draw_water_mobile_base(py_rng, focus_xy, obj_points_xy=[bottle_xy, cup_xy])
        transform_about_root(layout, base, WATER_ROBOT_ROOT)
        layout["Generalization"]["base"] = {k: round(float(v), 4) for k, v in base.items()}
        layout["Generalization"]["mobile_base"] = mobile_info

    return layout


def make_place_layout(
    assets: Path,
    cup_side: str,
    place_xy: tuple[float, float],
    rng: np.random.Generator,
    *,
    fast: bool = False,
    fro: float | None = None,
    five_axis: bool = False,
    mobile_base: bool = False,
    py_rng: random.Random | None = None,
    round_name: str | None = None,
) -> dict:
    """Task 2 layout: clean tabletop (NO bottle), ~70%-filled water cup placed from Task 1's final standing hold."""
    if cup_side not in ("left", "right"):
        raise ValueError(f"cup_side must be 'left' or 'right', got {cup_side!r}")
    if mobile_base:
        five_axis = True
    if py_rng is None:
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))

    table_height = TABLE_HEIGHT
    cup_yaw_deg = 0.0
    if five_axis:
        parts, _, _ = _scene_appearance_bundle()
        z_lo, z_hi = WATER_WHOLEBODY_DEFAULT["table_top_z"]
        if parts.get("lift"):
            r_lo, r_hi = parts["lift"]["range"]
            z_lo, z_hi = max(z_lo, r_lo), min(z_hi, r_hi)
        table_height = round(py_rng.uniform(z_lo, z_hi), 4)
        cup_yaw_deg = round(py_rng.uniform(-180.0, 180.0), 2)

    cup_stand_xy = (-CUP_STAND_X if cup_side == "left" else CUP_STAND_X, CUP_STAND_Y)
    if fro is None:
        if fast:
            fro = WATER_FRO_FAST
        elif five_axis:
            fro = WATER_FRO_PROD
        else:
            fro = WATER_FRO_FULL
    water_pts = hex_cup_frustum_points(float(fro), CUP_TARGET_VOL_ML)
    n_pts = len(water_pts)

    # During env.reset() (300 settle steps), target_cup sits stably on the tabletop at cup_spawn_xy so water settles
    # cleanly; prepare_standing_cup_hold then transfers/picks it into the standing hold before Frame 0.
    cup_spawn_xy = place_xy if mobile_base else cup_stand_xy
    cup_entry = _cup_entry(assets, cup_spawn_xy, need_check_stable=True, table_height=table_height, yaw_deg=cup_yaw_deg)
    water_entry = _water_entry(
        cup_entry["default_pos"],
        "target_cup",
        water_pts,
        float(fro),
        CUP_TARGET_VOL_ML,
        fast=fast,
        default_ori=cup_entry["default_ori"],
    )

    if five_axis:
        instr = py_rng.choice(PLACE_INSTRUCTIONS_EN if py_rng.random() < 0.5 else PLACE_INSTRUCTIONS_ZH)
    else:
        instr = (
            "From the standing posture holding the 70%-filled water cup, smoothly place the cup upright onto the clean "
            "tabletop without spilling and return to the standard standing posture."
            if rng.random() < 0.5
            else "保持拿着七分满水杯的标准站姿，将水杯平稳直立地放到干净的桌面上不洒水，然后收手恢复标准站姿。"
        )

    layout: dict = {
        "Instruction": instr,
        "Room": {
            "default": ROOM_CATEGORY,
            "default_pos": list(ROOM_POS),
            "default_ori": [1.0, 0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "collision": False,
            "table_height": table_height,
        },
        "Rigid": {
            "plastic_cup": [cup_entry],
        },
        "Fluid": {
            "water": [water_entry],
        },
        "Generalization": {
            "task": "g1d_place_water_cup",
            "scene": ROOM_NAME,
            "target_cup": "Real2Sim/Rigid/plastic_cup/00000",
            "cup_side": cup_side,
            "cup_stand_xy": [round(float(cup_stand_xy[0]), 4), round(float(cup_stand_xy[1]), 4)],
            "place_target_xy": [round(float(place_xy[0]), 4), round(float(place_xy[1]), 4)],
            "cup_yaw_deg": cup_yaw_deg,
            "water_particles": n_pts,
            "water_fro": round(float(fro), 6),
            "water_mass_kg": round(CUP_TARGET_VOL_ML / 1000.0, 4),
            "target_cup_fill": 0.70,
            "clean_tabletop": True,
            "fast_preview": bool(fast),
        },
    }
    if round_name:
        layout["Generalization"]["round"] = str(round_name)

    if five_axis:
        wb_info, mats, light_record = _apply_five_axis_scene_camera_body(
            layout, py_rng, table_z=table_height, is_place=True
        )
        layout["Generalization"]["levels"] = {"spatial": 2, "scene": 2, "object": 2, "camera": 2, "language": 2}
        layout["Generalization"]["wholebody"] = wb_info
        layout["Generalization"]["materials"] = mats
        layout["Generalization"]["lights"] = light_record

    if mobile_base:
        base, mobile_info = draw_water_mobile_base(py_rng, place_xy, obj_points_xy=[place_xy])
        transform_about_root(layout, base, WATER_ROBOT_ROOT)
        place_world = transform_point_about_root([place_xy[0], place_xy[1], table_height], base, WATER_ROBOT_ROOT)
        layout["Generalization"]["place_target_world_xy"] = [
            round(float(place_world[0]), 5),
            round(float(place_world[1]), 5),
        ]
        layout["Generalization"]["base"] = {k: round(float(v), 4) for k, v in base.items()}
        layout["Generalization"]["mobile_base"] = mobile_info

    return layout


def _sample_pour_pair(
    idx: int, rng: np.random.Generator, *, five_axis: bool
) -> tuple[tuple[float, float], tuple[float, float]]:
    if not five_axis:
        presets = [
            ((0.145, -0.425), (-0.145, -0.425)),
            ((-0.145, -0.425), (0.145, -0.425)),
        ]
        if idx < len(presets):
            return presets[idx]
    b_sign = 1.0 if idx % 2 == 0 else -1.0
    b_xy = (float(b_sign * rng.uniform(0.115, 0.175)), float(rng.uniform(-0.460, -0.390)))
    c_xy = (float(-b_sign * rng.uniform(0.115, 0.175)), float(rng.uniform(-0.460, -0.390)))
    return b_xy, c_xy


def _sample_place_target(idx: int, rng: np.random.Generator, *, five_axis: bool) -> tuple[str, tuple[float, float]]:
    if not five_axis:
        place_presets = [
            ("left", (-0.140, -0.425)),
            ("right", (0.140, -0.425)),
        ]
        if idx < len(place_presets):
            return place_presets[idx]
    cup_side = "left" if idx % 2 == 0 else "right"
    sign = -1.0 if cup_side == "left" else 1.0
    p_xy = (float(sign * rng.uniform(0.105, 0.175)), float(rng.uniform(-0.455, -0.390)))
    return cup_side, p_xy


def _write_seed_folder(
    assets: Path,
    env_cfg: str,
    seed: int,
    count: int,
    task: str,
    *,
    fast: bool,
    fro: float | None,
    five_axis: bool,
    mobile_base: bool,
    round_name: str | None = None,
    quiet: bool = False,
) -> Path:
    out_dir = assets / "Eval_Layout/RoboDojo" / env_cfg / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if task in ("pour", "both"):
        for idx in range(count):
            b_xy, c_xy = _sample_pour_pair(idx, rng, five_axis=five_axis or mobile_base)
            py_rng = random.Random(f"{round_name or 'pour_water'}/{env_cfg}/{seed}/pour/{idx}")
            layout = make_layout(
                assets,
                b_xy,
                c_xy,
                rng,
                fast=fast,
                fro=fro,
                five_axis=five_axis,
                mobile_base=mobile_base,
                py_rng=py_rng,
                round_name=round_name,
            )
            out = out_dir / f"g1d_pour_water_bottle_cup_{idx}.json"
            out.write_text(json.dumps(layout, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            if not quiet:
                print(
                    f"[pour_water_layouts] wrote {out} | fast={fast} mobile={mobile_base} "
                    f"bottle={np.round(b_xy, 3).tolist()} cup={np.round(c_xy, 3).tolist()} "
                    f"table_z={layout['Room']['table_height']:.3f} pts={layout['Generalization']['water_particles']}",
                    flush=True,
                )

    if task in ("place", "both"):
        for idx in range(count):
            cup_side, p_xy = _sample_place_target(idx, rng, five_axis=five_axis or mobile_base)
            py_rng = random.Random(f"{round_name or 'place_water'}/{env_cfg}/{seed}/place/{idx}")
            layout = make_place_layout(
                assets,
                cup_side,
                p_xy,
                rng,
                fast=fast,
                fro=fro,
                five_axis=five_axis,
                mobile_base=mobile_base,
                py_rng=py_rng,
                round_name=round_name,
            )
            out = out_dir / f"g1d_place_water_cup_{idx}.json"
            out.write_text(json.dumps(layout, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            if not quiet:
                print(
                    f"[pour_water_layouts] wrote {out} | fast={fast} mobile={mobile_base} "
                    f"cup_side={cup_side} place={np.round(p_xy, 3).tolist()} "
                    f"table_z={layout['Room']['table_height']:.3f} pts={layout['Generalization']['water_particles']}",
                    flush=True,
                )
    return out_dir


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("Assets"))
    p.add_argument("--env-cfg", "--config", dest="env_cfg", default="g1d_shenzhen_lab")
    p.add_argument("--seed", type=int, default=8100)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--folders", type=int, nargs=2, default=None, help="Filler candidate folder range [f0, f1]")
    p.add_argument("--units", type=int, default=12, help="Units per filler folder (seed = folder*100+50+k)")
    p.add_argument("--per-unit", type=int, default=40, help="Layouts per filler unit")
    p.add_argument("--round", dest="round_name", default=None, help="Collection round tag recorded in Generalization")
    p.add_argument("--task", choices=("pour", "place", "both"), default="both")
    p.add_argument("--fast", action="store_true", help="Use coarse PBD water spacing (~2.5k pts) without isosurface")
    p.add_argument("--fro", type=float, default=None, help="Explicit PBD fluid_rest_offset (m)")
    p.add_argument("--five-axis", action="store_true", help="Enable 5-axis DR (spatial/scene/camera/posture/language)")
    p.add_argument(
        "--mobile-base",
        action="store_true",
        help="Enable far-start mobile-base 5-axis wholebody mode (implies --five-axis)",
    )
    args = p.parse_args(argv)

    if args.folders is not None:
        f0, f1 = args.folders
        for folder in range(f0, f1 + 1):
            for k in range(args.units):
                seed = folder * 100 + 50 + k
                dst = _write_seed_folder(
                    args.assets,
                    args.env_cfg,
                    seed,
                    args.per_unit,
                    args.task,
                    fast=args.fast,
                    fro=args.fro,
                    five_axis=args.five_axis or args.mobile_base,
                    mobile_base=args.mobile_base,
                    round_name=args.round_name,
                    quiet=True,
                )
                print(dst, flush=True)
    else:
        _write_seed_folder(
            args.assets,
            args.env_cfg,
            args.seed,
            args.count,
            args.task,
            fast=args.fast,
            fro=args.fro,
            five_axis=args.five_axis or args.mobile_base,
            mobile_base=args.mobile_base,
            round_name=args.round_name,
            quiet=False,
        )


if __name__ == "__main__":
    main()
