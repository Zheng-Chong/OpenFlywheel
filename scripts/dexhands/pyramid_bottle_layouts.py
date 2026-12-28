#!/usr/bin/env python3
"""Generate ShenZhen lab (`real_scene5_shenzhen_lab`) 1+2+3 pyramid layouts for `g1d_pick_pyramid_bottle`.

Arranges 6 full clear PET water bottles with silver metallic screw caps (`Rigid/plastic_bottle_silver_cap/00000`)
on the tabletop in a neat 1 + 2 + 3 equilateral triangle (pyramid) formation:
  - Row 0 (front apex, closest to robot): 1 bottle  (slot 0)
  - Row 1 (middle row):                   2 bottles (slots 1=left, 2=right)
  - Row 2 (back row):                     3 bottles (slots 3=left, 4=center, 5=right)

Default center-to-center pitch = 82 mm (body OD 64.7 mm -> 17.3 mm body gap so side-approach is impossible without
hitting neighbors; silver cap OD 33.4 mm -> 48.6 mm cap gap for clean collision-free top-down cap extraction!).

Supports:
  1. Legacy fixed-base canonical generation (`--seed 8300 --count 6`).
  2. Full 5-axis + mobile whole-body generalization (`--five-axis` / `--mobile-base`, single seed or
     `--folders F0 F1 --units N` batch mode for `ofw-filler`):
     - Axis 1 (Object / Layout): pyramid XY/yaw jitter, pitch variation, target bottle slot variation, bilingual EN/ZH.
     - Axis 2 (Scene Appearance): desk/floor/wall materials (`draw_materials` + `appearance.overrides`) & lighting
       (`draw_lights`, L2 training cap, zero L3 leak).
     - Axis 3 (Camera): head extrinsics & imaging DR (`draw_camera`, L2 training cap).
     - Axis 4 (Whole-Body Posture): tabletop height variation (`table_top_z`) + randomized initial lift & waist pitch.
     - Axis 5 (Mobile Base): far collision-free initial spawn in ShenZhen lab (`base_pose == [0, 0, 0]` at t=0 via
       `plus.transform`, zero privilege leak) + randomized valid desk-front stopping range (never a fixed point!).

Usage:
    PYTHONPATH=. python scripts/dexhands/pyramid_bottle_layouts.py --assets Assets --seed 8300 --count 6
    PYTHONPATH=. python scripts/dexhands/pyramid_bottle_layouts.py --assets Assets --seed 8350 --count 12 --mobile-base
    PYTHONPATH=. python scripts/dexhands/pyramid_bottle_layouts.py \\
        --assets Assets --folders 4320 4325 --units 12 --mobile-base
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.datagen import pour_beans_plus_layouts as plus  # noqa: E402
from scripts.g1d import build_asset  # noqa: E402
from scripts.objects import plastic_bottle_shape as pbs  # noqa: E402
from scripts.scenes import appearance  # noqa: E402

TASK = "g1d_pick_pyramid_bottle"
ROUND_DEFAULT = "g1d_pick_pyramid_bottle_sharpa_w01_se_mob_wb-r1"
CONFIG_NAME = "g1d_shenzhen_lab"
ROOM_CATEGORY = "real_scene5"
ROOM_NAME = "real_scene5_shenzhen_lab"
ROOM_POS = [0.0, -0.30, 0.0]
TABLE_HEIGHT = 0.75
PER_UNIT = 50
DIMS = ("spatial", "scene", "object", "camera", "language")
LEVEL_DEFAULT = 2

# Default 1+2+3 pyramid placement on ShenZhen lab tabletop (table front edge y=-0.60 m, back y=0.00 m):
DEFAULT_CENTER_X = 0.00
DEFAULT_APEX_Y = -0.430
DEFAULT_PITCH = 0.082  # m center-to-center (17.3 mm body gap, 48.6 mm cap gap)

# Slot order cycled across layouts: start with interior/surrounded Row 1 right (slot 2), then Row 1 left (slot 1),
# Row 2 center (slot 4), Row 0 apex (slot 0), Row 2 right (slot 5), Row 2 left (slot 3).
TARGET_SLOT_ORDER = (2, 1, 4, 0, 5, 3)

SLOT_NAMES = (
    "row0_apex",
    "row1_left",
    "row1_right",
    "row2_left",
    "row2_center",
    "row2_right",
)

SLOT_PHRASES_EN = {
    "row0_apex": ("front apex", "front-most", "front row"),
    "row1_left": ("middle-left", "second-row left"),
    "row1_right": ("middle-right", "second-row right"),
    "row2_left": ("back-left", "rear-left"),
    "row2_center": ("back-center", "rear middle"),
    "row2_right": ("back-right", "rear-right"),
}

SLOT_PHRASES_ZH = {
    "row0_apex": ("前排顶点", "最前面"),
    "row1_left": ("中排左侧", "第二排左边"),
    "row1_right": ("中排右侧", "第二排右边"),
    "row2_left": ("后排左侧", "第三排左边"),
    "row2_center": ("后排中间", "第三排正中"),
    "row2_right": ("后排右侧", "第三排右边"),
}

EN_TEMPLATES = (
    (
        "Approach the table, pick up the {slot} full silver-capped water bottle from above by its silver cap "
        "without disturbing the other five bottles in the 1+2+3 pyramid, lift it clear, and hold its body firmly "
        "with your other hand."
    ),
    (
        "Move to the desk and extract the {slot} mineral water bottle from the 1+2+3 pyramid by gripping its "
        "silver metallic cap from directly above without touching any neighboring bottle, then grasp its body "
        "with the other hand."
    ),
    (
        "Drive up to the lab table, vertically lift the {slot} water bottle out of the six-bottle pyramid by its "
        "silver cap while keeping all other bottles undisturbed, and transfer it to a firm body grasp with the "
        "opposite hand."
    ),
)

ZH_TEMPLATES = (
    (
        "移动到实验桌前，从桌面 1+2+3 金字塔型摆放的 6 瓶满水矿泉水中，单手从正上方捏住{slot}那一瓶的"
        "银色金属瓶盖并垂直提起，不要碰到其他水瓶，然后用另一只手稳稳握住瓶身。"
    ),
    (
        "靠近桌子，从 1+2+3 金字塔阵列中垂直抓起{slot}那瓶银盖矿泉水（保持其余五瓶完全不受扰动），"
        "提离后再用另一只手稳固握持瓶身。"
    ),
    (
        "前移至桌前，从顶部抓取金字塔{slot}位置的满水矿泉水瓶银色瓶盖并垂直抽出，"
        "避免碰倒或触碰旁瓶，随后交由另一只手握紧瓶身。"
    ),
)

# 5-axis training ranges (capped at L2, zero L3 benchmark leakage)
FIVE_AXIS_OBJECT_SPEC = {
    "center_x": (-0.09, 0.09),  # m lateral pyramid shift on 1.20 m tabletop
    "apex_y": (-0.455, -0.415),  # m front apex Y on [-0.60, 0.00] tabletop
    "pitch": (0.082, 0.092),  # m center-to-center (17.3..27.3 mm body gap, 48.6..58.6 mm cap gap)
    "pyramid_yaw_deg": (-14.0, 14.0),  # deg rotation of 1+2+3 pyramid about centroid
    "bottle_xy_jitter": 0.0015,  # m subtle per-bottle placement jitter (preserves >= 80 mm min spacing)
}

WHOLEBODY_SPEC = {
    # Keep lift_grasp = 0.10 + (top - 0.75) in [0.01, 0.21] and lift_extract = 0.275 + (top - 0.75) in [0.185, 0.385]
    # strictly inside G1-D's [0.00, 0.42] m lift column stroke!
    "table_top_z": (0.66, 0.86),
    "init_lift": (0.005, 0.34),  # >= 0.005 m stays cleanly inside LIFT_LIMITS [0.002, 0.418] with margin
    "init_waist_pitch_deg": (0.0, 12.0),
    "min_lift_delta": 0.04,
}

# Collision-free far initial spawn in ShenZhen lab open floor + randomized valid desk-front stopping zone
# (desk-canonical frame relative to plus.ROBOT_ROOT = [0.0, -0.73] facing +Y).
MOBILE_BASE_SPEC = {
    "start_x": (-0.42, 0.42),
    "start_y": (-0.85, -0.25),
    "start_yaw_deg": (-22.0, 22.0),
    "stop_x": (-0.16, 0.16),
    "stop_y": (-0.10, -0.03),  # root_y_desk in [-0.83, -0.76] -> zero chassis-desk wedge & 0 mm overhead IK
    "stop_yaw_deg": (-8.0, 8.0),
    "max_target_lat": 0.16,  # m max |target_x - stop_x| for guaranteed 0 mm overhead cap IK
    "target_fwd_range": (0.33, 0.51),  # m target_y - root_y_desk for guaranteed 0 mm overhead cap IK
}


def pyramid_slot_positions(
    center_x: float = DEFAULT_CENTER_X,
    apex_y: float = DEFAULT_APEX_Y,
    pitch: float = DEFAULT_PITCH,
    yaw_deg: float = 0.0,
) -> list[tuple[float, float]]:
    """Return 6 (x, y) coordinates of a 1+2+3 equilateral pyramid pointing toward the robot (-Y),
    optionally rotated by `yaw_deg` around the triangle's centroid."""
    dy = float(pitch) * math.sqrt(3.0) / 2.0
    pts = [
        # Row 0 (1 bottle — front apex)
        (center_x, apex_y),
        # Row 1 (2 bottles — middle)
        (center_x - 0.5 * pitch, apex_y + dy),
        (center_x + 0.5 * pitch, apex_y + dy),
        # Row 2 (3 bottles — back)
        (center_x - 1.0 * pitch, apex_y + 2.0 * dy),
        (center_x, apex_y + 2.0 * dy),
        (center_x + 1.0 * pitch, apex_y + 2.0 * dy),
    ]
    if abs(float(yaw_deg)) <= 1e-9:
        return pts
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    rad = math.radians(float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    return [(cx + c * (x - cx) - s * (y - cy), cy + s * (x - cx) + c * (y - cy)) for x, y in pts]


def load_meta(assets: Path, rel_id: str) -> dict:
    p = assets / "Object/Real2Sim" / rel_id / "metadata.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def make_bottle_entry(
    label: str,
    xy: tuple[float, float],
    bottle_z: float,
    physics: dict,
    cavity: dict,
    slot_idx: int,
    *,
    yaw_rad: float = 0.0,
) -> dict:
    half = 0.5 * float(yaw_rad)
    ori = [round(math.cos(half), 6), 0.0, 0.0, round(math.sin(half), 6)]
    return {
        "category": "plastic_bottle_silver_cap",
        "category_idx": 0,
        "label": label,
        "default_pos": [round(float(xy[0]), 5), round(float(xy[1]), 5), round(float(bottle_z), 5)],
        "default_ori": ori,
        "scale": [1.0, 1.0, 1.0],
        "physics": dict(physics),
        "visual": {},
        "relative_plane": "Table",
        "need_check_stable": True,
        "cavity": cavity,
        "pyramid_slot": int(slot_idx),
        "pyramid_slot_name": SLOT_NAMES[slot_idx],
    }


def draw_pyramid_mobile_base(
    rng: random.Random,
    target_xy: tuple[float, float],
    *,
    cfg_override: dict | None = None,
) -> tuple[dict, dict]:
    """Draw a collision-free far initial robot pose and a randomized valid desk-front stopping pose.

    Returns `(base, mobile_info)` where `base` is passed to `plus.transform(layout, base)` so that at t=0
    `base_pose == [0, 0, 0]` (zero privilege leak) while the robot sits at `ROBOT_ROOT + start_desk` in the
    desk frame, and `mobile_info["stop_base"] = [bx, by, byaw]` is the exact target in the robot's initial
    `base_pose` frame (`+bx` forward / world `+Y`, `+by` left / world `-X`, `+byaw` CCW rad).
    """
    spec = dict(MOBILE_BASE_SPEC)
    if isinstance(cfg_override, dict):
        spec.update(cfg_override)

    sx = rng.uniform(*spec["start_x"])
    sy = rng.uniform(*spec["start_y"])
    syaw_deg = rng.uniform(*spec["start_yaw_deg"])

    ox, oy = float(target_xy[0]), float(target_xy[1])
    max_lat = float(spec["max_target_lat"])
    fwd_min, fwd_max = float(spec["target_fwd_range"][0]), float(spec["target_fwd_range"][1])

    tx_lo = max(float(spec["stop_x"][0]), ox - max_lat)
    tx_hi = min(float(spec["stop_x"][1]), ox + max_lat)
    if tx_lo > tx_hi:
        tx_mid = 0.5 * (tx_lo + tx_hi)
        tx_lo = tx_hi = float(min(max(tx_mid, spec["stop_x"][0]), spec["stop_x"][1]))

    # target_fwd = oy - (-0.73 + ty) in [fwd_min, fwd_max]  =>  ty in [oy + 0.73 - fwd_max, oy + 0.73 - fwd_min]
    ref_y = float(plus.ROBOT_ROOT[1])  # -0.73
    ty_lo = max(float(spec["stop_y"][0]), oy - ref_y - fwd_max)
    ty_hi = min(float(spec["stop_y"][1]), oy - ref_y - fwd_min)
    if ty_lo > ty_hi:
        ty_mid = 0.5 * (ty_lo + ty_hi)
        ty_lo = ty_hi = float(min(max(ty_mid, spec["stop_y"][0]), spec["stop_y"][1]))

    tx = float(rng.uniform(tx_lo, tx_hi))
    ty = float(rng.uniform(ty_lo, ty_hi))
    tyaw_deg = float(rng.uniform(*spec["stop_yaw_deg"]))

    # Map desk-frame start pose to plus.transform's base dict:
    # p_world = pivot + R_z(-syaw) @ (p_desk - pivot) - [lx, dy]  =>  [lx, dy] = R_z(-syaw) @ [sx, sy]
    syaw = math.radians(syaw_deg)
    tyaw = math.radians(tyaw_deg)
    c, s = math.cos(-syaw), math.sin(-syaw)
    lx = c * sx - s * sy
    dy = s * sx + c * sy
    base = {"lateral": lx, "distance": dy, "yaw": syaw_deg, "lift": 0.0, "table": 0.0}

    # Exact target stop pose in robot's initial base_pose frame (+base_x = world +Y, +base_y = world -X)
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


def make_layout(
    assets: Path,
    *,
    target_slot: int = 2,
    center_x: float = DEFAULT_CENTER_X,
    apex_y: float = DEFAULT_APEX_Y,
    pitch: float = DEFAULT_PITCH,
    pyramid_yaw_deg: float = 0.0,
    table_height: float = TABLE_HEIGHT,
) -> dict:
    """Create a complete RoboDojo layout JSON with 6 full silver-capped bottles in a 1+2+3 pyramid."""
    assert 0 <= target_slot < 6, f"target_slot must be in 0..5, got {target_slot}"
    meta = load_meta(assets, "Rigid/plastic_bottle_silver_cap/00000")
    cavity = meta.get("cavity") or pbs.bottle_cavity_profile(with_cap=True)
    # Place bottle flush on tabletop (+0.5 mm spawn clearance so PhysX settles smoothly without bounce)
    bottle_z = float(table_height) - float(cavity["bottom"]) + 0.0005

    physics = dict(
        meta.get(
            "physics",
            {
                "mass": pbs.FULL_MASS_KG,
                "size": [round(2.0 * pbs.R, 5), round(2.0 * pbs.R, 5), round(pbs.H_CAPPED, 5)],
            },
        ),
        mass=pbs.FULL_MASS_KG,
        mass_cap=max(0.60, round(pbs.FULL_MASS_KG + 0.05, 3)),
        static_friction=pbs.FULL_STATIC_FRICTION,
        dynamic_friction=pbs.FULL_DYNAMIC_FRICTION,
        friction_combine=pbs.FULL_FRICTION_COMBINE,
        type="rigid",
    )

    slots = pyramid_slot_positions(center_x=center_x, apex_y=apex_y, pitch=pitch, yaw_deg=pyramid_yaw_deg)
    entries = []
    other_idx = 1
    for s_idx, xy in enumerate(slots):
        if s_idx == target_slot:
            lbl = "target_bottle"
        else:
            lbl = f"bottle_{other_idx}"
            other_idx += 1
        entries.append(make_bottle_entry(lbl, xy, bottle_z, physics, cavity, s_idx))

    slot_name = SLOT_NAMES[target_slot]
    instruction = (
        f"Pick up the full silver-capped water bottle at pyramid slot {slot_name} from above by its silver cap "
        "without touching any of the other five bottles, lift it clear of the 1+2+3 pyramid, and grasp its body "
        "with the other hand."
    )

    return {
        "Instruction": instruction,
        "Room": {
            "default": ROOM_CATEGORY,
            "default_pos": list(ROOM_POS),
            "default_ori": [1.0, 0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "collision": False,
            "table_height": round(float(table_height), 4),
        },
        "Rigid": {
            "plastic_bottle_silver_cap": entries,
        },
        "Generalization": {
            "task": TASK,
            "scene": ROOM_NAME,
            "formation": "1+2+3",
            "count": 6,
            "pitch_m": round(float(pitch), 5),
            "center_x_m": round(float(center_x), 5),
            "apex_y_m": round(float(apex_y), 5),
            "pyramid_yaw_deg": round(float(pyramid_yaw_deg), 2),
            "target_slot": int(target_slot),
            "target_slot_name": slot_name,
            "body_gap_mm": round((pitch - 2.0 * pbs.R) * 1000.0, 2),
            "cap_gap_mm": round((pitch - 2.0 * pbs.CAP_R) * 1000.0, 2),
        },
    }


class FiveAxisGenerator:
    """Full 5-axis + mobile whole-body layout generator for `g1d_pick_pyramid_bottle` in ShenZhen lab."""

    task = TASK

    def __init__(
        self,
        assets: Path,
        *,
        round_: str = ROUND_DEFAULT,
        levels: dict[str, int] | None = None,
        wholebody: bool | dict = True,
        mobile_base: bool | dict = True,
    ) -> None:
        self.assets = Path(assets)
        self.round = str(round_)
        self.levels = dict(dict.fromkeys(DIMS, LEVEL_DEFAULT), **(levels or {}))
        self.mobile_base = mobile_base if mobile_base else None
        if self.mobile_base and not wholebody:
            wholebody = True
        self.wholebody = (
            dict(WHOLEBODY_SPEC, **(wholebody if isinstance(wholebody, dict) else {})) if wholebody else None
        )
        self.parts, _, self.library = appearance.load(build_asset.SCENES_DIR / plus.SCENES[CONFIG_NAME])
        meta = load_meta(self.assets, "Rigid/plastic_bottle_silver_cap/00000")
        self.cavity = meta.get("cavity") or pbs.bottle_cavity_profile(with_cap=True)
        self.physics = dict(
            meta.get(
                "physics",
                {
                    "mass": pbs.FULL_MASS_KG,
                    "size": [round(2.0 * pbs.R, 5), round(2.0 * pbs.R, 5), round(pbs.H_CAPPED, 5)],
                },
            ),
            mass=pbs.FULL_MASS_KG,
            mass_cap=max(0.60, round(pbs.FULL_MASS_KG + 0.05, 3)),
            static_friction=pbs.FULL_STATIC_FRICTION,
            dynamic_friction=pbs.FULL_DYNAMIC_FRICTION,
            friction_combine=pbs.FULL_FRICTION_COMBINE,
            type="rigid",
        )

    def _draw_pyramid_slots(
        self, rng: random.Random, lv_spatial: int, lv_object: int
    ) -> tuple[list[tuple[float, float]], dict]:
        if lv_spatial == 0 and lv_object == 0:
            pts = pyramid_slot_positions(DEFAULT_CENTER_X, DEFAULT_APEX_Y, DEFAULT_PITCH, 0.0)
            return pts, {
                "center_x_m": DEFAULT_CENTER_X,
                "apex_y_m": DEFAULT_APEX_Y,
                "pitch_m": DEFAULT_PITCH,
                "pyramid_yaw_deg": 0.0,
            }

        scale_sp = 0.5 if lv_spatial <= 1 else 1.0
        scale_ob = 0.5 if lv_object <= 1 else 1.0
        spec = FIVE_AXIS_OBJECT_SPEC
        for _ in range(40):
            cx = rng.uniform(spec["center_x"][0] * scale_sp, spec["center_x"][1] * scale_sp)
            ay_mid = 0.5 * (spec["apex_y"][0] + spec["apex_y"][1])
            ay_half = 0.5 * (spec["apex_y"][1] - spec["apex_y"][0]) * scale_sp
            ay = rng.uniform(ay_mid - ay_half, ay_mid + ay_half)
            p_lo = spec["pitch"][0]
            p_hi = p_lo + (spec["pitch"][1] - p_lo) * scale_ob
            pitch = rng.uniform(p_lo, p_hi)
            pyaw = rng.uniform(spec["pyramid_yaw_deg"][0] * scale_sp, spec["pyramid_yaw_deg"][1] * scale_sp)
            base_pts = pyramid_slot_positions(cx, ay, pitch, pyaw)
            jit = float(spec["bottle_xy_jitter"]) * scale_ob
            pts = [(x + rng.uniform(-jit, jit), y + rng.uniform(-jit, jit)) for x, y in base_pts]
            # Validate all 6 bottles stay safely inside ShenZhen lab tabletop & keep >= 80 mm pairwise pitch
            min_pair = min(
                math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) for i in range(6) for j in range(i + 1, 6)
            )
            in_bounds = all(abs(x) <= 0.36 and -0.52 <= y <= -0.22 for x, y in pts)
            if in_bounds and min_pair >= 0.0795:
                return pts, {
                    "center_x_m": round(cx, 5),
                    "apex_y_m": round(ay, 5),
                    "pitch_m": round(pitch, 5),
                    "pyramid_yaw_deg": round(pyaw, 2),
                    "min_pair_mm": round(min_pair * 1000.0, 2),
                }
        pts = pyramid_slot_positions(DEFAULT_CENTER_X, DEFAULT_APEX_Y, DEFAULT_PITCH, 0.0)
        return pts, {
            "center_x_m": DEFAULT_CENTER_X,
            "apex_y_m": DEFAULT_APEX_Y,
            "pitch_m": DEFAULT_PITCH,
            "pyramid_yaw_deg": 0.0,
            "min_pair_mm": round(DEFAULT_PITCH * 1000.0, 2),
        }

    def _draw_instruction(self, rng: random.Random, slot_name: str, lv_lang: int) -> tuple[str, dict[str, str]]:
        if lv_lang == 0:
            en = EN_TEMPLATES[0].format(slot=SLOT_PHRASES_EN[slot_name][0])
            zh = ZH_TEMPLATES[0].format(slot=SLOT_PHRASES_ZH[slot_name][0])
            return en, {"en": en, "zh": zh}
        en = rng.choice(EN_TEMPLATES).format(slot=rng.choice(SLOT_PHRASES_EN[slot_name]))
        zh = rng.choice(ZH_TEMPLATES).format(slot=rng.choice(SLOT_PHRASES_ZH[slot_name]))
        primary = en if rng.random() < 0.5 else zh
        return primary, {"en": en, "zh": zh}

    def layout(self, folder: int, index: int, *, config: str = CONFIG_NAME) -> dict:
        rng = random.Random(f"{self.round}/{config}/{folder}/{index}")
        lv = self.levels

        # Axis 2 (Scene materials) + Axis 4 (Tabletop height)
        mats = plus.draw_materials(rng, config, lv["scene"])
        base = plus.draw_base(rng, lv["spatial"])
        wb_info = None
        if self.wholebody:
            base = {**base, "lift": 0.0, "table": 0.0}
            z_lo, z_hi = self.wholebody["table_top_z"]
            if self.parts.get("lift"):
                r_lo, r_hi = self.parts["lift"]["range"]
                z_lo, z_hi = max(z_lo, r_lo), min(z_hi, r_hi)
            top = round(rng.uniform(z_lo, z_hi), 4)
        else:
            top = self.parts["top_z"] + base["table"] - base["lift"]

        choice = {**mats, "table_top_z": round(top, 4) if abs(top - self.parts["top_z"]) > 1e-6 else None}
        room_over, top = appearance.overrides(self.parts, choice, self.library)
        _, room, room_pos, _ = build_asset.SCENES[config]

        # Axis 1 (Pyramid geometry + target slot + bottle yaw + language)
        target_slot = TARGET_SLOT_ORDER[index % len(TARGET_SLOT_ORDER)]
        slot_name = SLOT_NAMES[target_slot]
        pts, pyr_info = self._draw_pyramid_slots(rng, lv["spatial"], lv["object"])
        bottle_z = float(top) - float(self.cavity["bottom"]) + 0.0005

        entries = []
        other_idx = 1
        for s_idx, xy in enumerate(pts):
            lbl = "target_bottle" if s_idx == target_slot else f"bottle_{other_idx}"
            if s_idx != target_slot:
                other_idx += 1
            b_yaw = rng.uniform(-math.pi, math.pi) if lv["object"] >= 1 else 0.0
            entries.append(make_bottle_entry(lbl, xy, bottle_z, self.physics, self.cavity, s_idx, yaw_rad=b_yaw))
        rigid = {"plastic_bottle_silver_cap": entries}
        instruction, instructions_bilingual = self._draw_instruction(rng, slot_name, lv["language"])

        out: dict = {
            "Instruction": instruction,
            "Rigid": rigid,
            "Room": build_asset.room_entry(room, room_pos, top),
        }
        out["Room"].update({k: v for k, v in room_over.items() if v}, appearance_choice=choice)
        out["Room"]["table_height"] = round(float(top), 4)

        # Axis 4 (Whole-body initial posture: lift + waist pitch)
        if self.wholebody:
            work_lift = float(min(max(0.100 + (top - TABLE_HEIGHT), 0.01), 0.34))
            l_lo, l_hi = self.wholebody["init_lift"]
            min_dl = float(self.wholebody["min_lift_delta"])
            init_lift = rng.uniform(l_lo, l_hi)
            for _ in range(20):
                if abs(init_lift - work_lift) >= min_dl:
                    break
                init_lift = rng.uniform(l_lo, l_hi)
            p_lo, p_hi = self.wholebody["init_waist_pitch_deg"]
            init_pitch = math.radians(rng.uniform(p_lo, p_hi))
            out["Robot"] = {
                "init_joint_pos": {
                    "LZ_mt_Joint": round(init_lift / 2.0, 5),
                    "LZ_it_Joint": round(init_lift / 2.0, 5),
                    "Yaw_Joint": round(init_pitch, 5),
                    "torso_Joint": 0.0,
                }
            }
            wb_info = {
                "table_top_z": round(float(top), 4),
                "init_lift": round(init_lift, 4),
                "work_lift": round(work_lift, 4),
                "init_waist_pitch": round(init_pitch, 4),
            }

        # Axis 2 (Lights) & Axis 3 (Camera extrinsics + imaging DR)
        lights, light_record = plus.draw_lights(rng, lv["scene"], scene=config)
        camera, imaging = plus.draw_camera(rng, lv["camera"])
        for key, value in (("Light", lights), ("Camera", camera), ("Imaging", imaging)):
            if value:
                out[key] = value

        # Axis 5 (Mobile base: far collision-free spawn + randomized valid stopping zone, t=0 base_pose=[0,0,0])
        target_xy_desk = tuple(pts[target_slot])
        mobile_info = None
        if self.mobile_base:
            base, mobile_info = draw_pyramid_mobile_base(
                rng,
                target_xy_desk,
                cfg_override=self.mobile_base if isinstance(self.mobile_base, dict) else None,
            )
        plus.transform(out, base)

        pitch_val = float(pyr_info["pitch_m"])
        out["Generalization"] = {
            "round": self.round,
            "split": "train",
            "levels": dict(lv),
            "task": TASK,
            "scene": config,
            "room": ROOM_NAME,
            "formation": "1+2+3",
            "count": 6,
            **pyr_info,
            "target_slot": int(target_slot),
            "target_slot_name": slot_name,
            "target_xy_desk": [round(float(target_xy_desk[0]), 5), round(float(target_xy_desk[1]), 5)],
            "body_gap_mm": round((pitch_val - 2.0 * pbs.R) * 1000.0, 2),
            "cap_gap_mm": round((pitch_val - 2.0 * pbs.CAP_R) * 1000.0, 2),
            "instructions": instructions_bilingual,
            "base": {k: round(float(v), 4) for k, v in base.items()},
            "materials": mats,
            "lights": light_record,
        }
        if wb_info is not None:
            out["Generalization"]["wholebody"] = wb_info
        if mobile_info is not None:
            out["Generalization"]["mobile_base"] = mobile_info
        return out

    def write_seed(self, seed: int, count: int = 12, *, config: str = CONFIG_NAME) -> Path:
        dst = self.assets / "Eval_Layout" / "RoboDojo" / config / str(seed)
        dst.mkdir(parents=True, exist_ok=True)
        for j in range(count):
            doc = self.layout(seed, j, config=config)
            (dst / f"{self.task}_{j}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        return dst

    def write_unit(self, folder: int, k: int, *, per: int = PER_UNIT, config: str = CONFIG_NAME) -> Path:
        dst = self.assets / "Eval_Layout" / "RoboDojo" / config / str(folder * 100 + 50 + k)
        dst.mkdir(parents=True, exist_ok=False)
        for j in range(per):
            doc = self.layout(folder, per * k + j, config=config)
            (dst / f"{self.task}_{j}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        return dst


def generate_seed(
    assets: Path,
    seed: int,
    count: int = 6,
    *,
    env_cfg: str = CONFIG_NAME,
    pitch: float = DEFAULT_PITCH,
    jitter_xy: float = 0.010,
    five_axis: bool = False,
    mobile_base: bool = False,
    round_: str = ROUND_DEFAULT,
    levels: dict[str, int] | None = None,
) -> Path:
    """Generate `count` deterministic 1+2+3 pyramid layouts under Eval_Layout/RoboDojo/<env_cfg>/<seed>."""
    if five_axis or mobile_base:
        gen = FiveAxisGenerator(
            assets,
            round_=round_,
            levels=levels,
            wholebody=True,
            mobile_base=mobile_base,
        )
        out_dir = gen.write_seed(seed, count, config=env_cfg)
        print(
            f"[pyramid_bottle_layouts] wrote {count} 5-axis (mobile={mobile_base}) layouts to {out_dir}",
            flush=True,
        )
        return out_dir

    rng = np.random.default_rng(int(seed))
    out_dir = assets / "Eval_Layout/RoboDojo" / env_cfg / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lid in range(count):
        slot = TARGET_SLOT_ORDER[lid % len(TARGET_SLOT_ORDER)]
        # Layout 0 uses canonical exact center; subsequent layouts add subtle ergonomic table jitter
        if lid == 0:
            cx, ay = DEFAULT_CENTER_X, DEFAULT_APEX_Y
        else:
            cx = DEFAULT_CENTER_X + float(rng.uniform(-jitter_xy, jitter_xy))
            ay = DEFAULT_APEX_Y + float(rng.uniform(-jitter_xy, jitter_xy))
        layout = make_layout(assets, target_slot=slot, center_x=cx, apex_y=ay, pitch=pitch)
        out_path = out_dir / f"{TASK}_{lid}.json"
        out_path.write_text(json.dumps(layout, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[pyramid_bottle_layouts] wrote {count} layouts to {out_dir} | "
        f"pitch={pitch * 1000:.1f}mm body_gap={(pitch - 2 * pbs.R) * 1000:.1f}mm "
        f"cap_gap={(pitch - 2 * pbs.CAP_R) * 1000:.1f}mm",
        flush=True,
    )
    return out_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate 1+2+3 pyramid bottle layouts in ShenZhen lab")
    ap.add_argument("--assets", type=Path, default=ROOT / "Assets")
    ap.add_argument("--config", default=CONFIG_NAME, help=f"layout config folder (default {CONFIG_NAME})")
    ap.add_argument("--seed", type=int, default=8300, help="single seed folder (ignored when --folders is given)")
    ap.add_argument("--count", type=int, default=6, help="layouts per --seed folder")
    ap.add_argument("--folders", type=int, nargs=2, default=None, help="first and last filler candidate folder")
    ap.add_argument("--units", type=int, default=12, help="units per folder when --folders is given")
    ap.add_argument("--per-unit", type=int, default=PER_UNIT, help=f"layouts per unit (default {PER_UNIT})")
    ap.add_argument("--round", default=ROUND_DEFAULT, help=f"collection round tag (default {ROUND_DEFAULT})")
    ap.add_argument("--levels", default="", help="axis=level,... overrides (default all L2)")
    ap.add_argument("--five-axis", action="store_true", help="enable full 5-axis wholebody generalization")
    ap.add_argument(
        "--mobile-base",
        action="store_true",
        help="enable far-start mobile-base + 5-axis wholebody generalization (implies --five-axis)",
    )
    ap.add_argument("--pitch", type=float, default=DEFAULT_PITCH, help="legacy fixed-base pitch (m)")
    ap.add_argument("--jitter-xy", type=float, default=0.010, help="legacy fixed-base XY jitter (m)")
    args = ap.parse_args(argv)

    levels = {k: int(v) for k, v in (item.split("=") for item in args.levels.split(",") if item)}
    if set(levels) - set(DIMS) or not all(0 <= v <= LEVEL_DEFAULT for v in levels.values()):
        ap.error(f"--levels: axes of {DIMS} at 0-{LEVEL_DEFAULT}")

    if args.folders is not None:
        gen = FiveAxisGenerator(
            args.assets,
            round_=args.round,
            levels=levels,
            wholebody=True,
            mobile_base=bool(args.mobile_base or not args.five_axis),
        )
        for folder in range(args.folders[0], args.folders[1] + 1):
            for k in range(args.units):
                print(gen.write_unit(folder, k, per=args.per_unit, config=args.config))
        return

    generate_seed(
        args.assets,
        args.seed,
        args.count,
        env_cfg=args.config,
        pitch=args.pitch,
        jitter_xy=args.jitter_xy,
        five_axis=bool(args.five_axis or args.mobile_base),
        mobile_base=bool(args.mobile_base),
        round_=args.round,
        levels=levels,
    )


if __name__ == "__main__":
    main()
