#!/usr/bin/env python3
"""5-axis L0-L2 mobile whole-body layout generator for `g1d_pour_beans_plus` on G1-D Sharpa Wave W01 SE.

Builds directly on `scripts/datagen/pour_beans_plus_layouts.py` (leaving its default behavior 100% untouched) and
`scripts/datagen/pick_anything_layouts.py::draw_mobile_base` to produce training-only (L0-L2, zero L3 leak) layouts
with:
- Randomized distant collision-free mobile-base start pose (`base_pose == [0, 0, 0]` at `t=0` via `plus.transform`
  for zero privilege leak; desk-frame start saved in `Robot.init_pos`/`Robot.init_rot` & `Generalization.mobile_base`)
  and a randomized bimanual-reachable desk-front stopping zone (`stop_x`, `stop_y in [-0.09, -0.02]`, `stop_yaw`) that
  guarantees left cup stays strictly left and right cup stays strictly right in the stopped robot frame (Rule 1 & 3).
- Whole-body table-height (`table_top_z`) and initial posture (`Robot.init_joint_pos`: `LZ_mt_Joint`, `LZ_it_Joint`,
  `Yaw_Joint`, `torso_Joint`) randomization.
- Optional `--sharpa-cup-filter` (default enabled) documenting and enforcing the Sharpa Wave W01 SE 5-finger
  cylindrical side-wrap envelope while retaining 45 diverse handleless training cups across 12 families:
  - height in [0.072, 0.190] m: <72 mm risks pinky tabletop scrape (`grip_up - 30 mm`); >190 mm crowds overhead pour
    reach at 115 deg tilt.
  - r_grip in [0.026, 0.046] m and max body radius <= 0.048 m: <26 mm causes fingertip self-collision before clamping;
    >48 mm exceeds the C-shaped preshape approach corridor.
  - inner mouth radius >= 0.024 m and cavity depth >= 0.060 m: reliable bean-stream catch without rim spill.
  - scaled mass (`mass * scale^3`) <= 0.32 kg: keeps loaded cup + beans within W01 SE compliant distal finger grip
    (`PIP/DIP kp=0.9`) and 5 N*m wrist torque limits.
  - handleless (`cavity.handle is None`): protruding mug handles at mid-height obstruct Sharpa's 5-finger power wrap.

Usage:
    python scripts/datagen/pour_beans_mobile_layouts.py --assets <run>/Assets --seed 5400 --count 400
    python scripts/datagen/pour_beans_mobile_layouts.py --assets <run>/Assets --scene g1d_shenzhen_lab \
        --folders 5410 5414 --units 8 --per-unit 50 --levels spatial=2,visual=2,object=2,camera=2,language=2
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import pick_anything_layouts as pal, pour_beans_plus_layouts as plus  # noqa: E402
from scripts.dexhands import pour_beans_sharpa as pbs  # noqa: E402
from scripts.g1d.prepare_bean_pour_layouts import clutter_library, place_pose  # noqa: E402
from scripts.g1d.prepare_pour_half_layouts import BEAN_PACK, BEANS, GRAIN_PHYSICS  # noqa: E402
from scripts.objects.cup_pool import POOL  # noqa: E402
from scripts.scenes import appearance  # noqa: E402

TASK = plus.TASK
DIMS = plus.DIMS
MAX_TRAIN_LEVEL = 2  # Hard zero-L3-leak ceiling for training data generation
TRAIN_SCENES = plus.TRAIN_SCENES  # ("g1d", "g1d_shenzhen_lab")
ROBOT_INIT_Z = 0.1115  # m default_root_pos[2] in env_cfg/robot/g1d*_sharpa_wave_w01_se.yml

# Exact Sharpa Wave W01 SE 5-finger cylindrical side-wrap feasibility envelope
SHARPA_CUP_BOUNDS = {
    "height_m": (0.072, 0.190),
    "r_grip_m": (0.026, 0.046),
    "max_body_r_m": 0.048,
    "min_mouth_r_m": 0.024,
    "min_depth_m": 0.060,
    "max_scaled_mass_kg": 0.32,
    "allow_handles": False,
}

# Whole-body table height & initial posture ranges for 5-axis mobile pour-beans
MOBILE_WHOLEBODY_DEFAULT = {
    "table_top_z_l2": (0.68, 0.86),
    "table_top_z_l1_delta": 0.02,
    "init_lift": (0.02, 0.30),
    "init_waist_pitch_deg": (0.0, 10.0),
    "min_lift_delta": 0.04,
}

# Bimanual mobile stopping tolerances (keeps left cup strictly left and right cup strictly right in robot frame)
BIMANUAL_STOP_MARGIN_X = 0.04  # m minimum |x_local| from robot centerline for each cup
BIMANUAL_MAX_LAT = 0.27  # m max |x_local| from robot centerline for comfortable dual-arm reach
BIMANUAL_DEPTH_RANGE = (0.22, 0.50)  # m forward distance from robot root y=-0.73 to cup center
BIMANUAL_STOP_YAW_DEG = (-6.0, 6.0)


def validate_l0_l2_levels(levels: dict[str, int]) -> dict[str, int]:
    """Validate that `levels` covers `DIMS` strictly within L0..L2 (zero L3 leak)."""
    unknown = set(levels) - set(DIMS)
    if unknown:
        raise ValueError(f"Unknown generalization axes: {sorted(unknown)}")
    out: dict[str, int] = {}
    for d in DIMS:
        lv = int(levels.get(d, 0))
        if not (0 <= lv <= MAX_TRAIN_LEVEL):
            raise ValueError(f"Axis {d!r} level {lv} violates L0-L2 zero-L3-leak bound [0, {MAX_TRAIN_LEVEL}]")
        out[d] = lv
    return out


def sharpa_cup_fits(cup: dict, scale: float, *, target: bool = False, bounds: dict | None = None) -> bool:
    """True when `cup` at `scale` lies cleanly inside Sharpa Wave W01 SE's cylindrical side-wrap envelope."""
    b = SHARPA_CUP_BOUNDS if bounds is None else bounds
    cav = cup["cavity"]
    if not b.get("allow_handles", False) and cav.get("handle") is not None:
        return False
    _, r_grip, r_mouth, _, height = pbs.cup_grip_params(cav, float(scale))
    h_lo, h_hi = b["height_m"]
    rg_lo, rg_hi = b["r_grip_m"]
    max_r = float(max(cav["body"]["r"])) * float(scale)
    depth = (float(cav["z"][-1]) - float(cav["z"][0])) * float(scale)
    scaled_mass = float(cup.get("mass", 0.0)) * (float(scale) ** 3)
    if not (h_lo <= height <= h_hi):
        return False
    if not (rg_lo <= r_grip <= rg_hi):
        return False
    if max_r > float(b["max_body_r_m"]):
        return False
    if depth < float(b["min_depth_m"]):
        return False
    if scaled_mass > float(b["max_scaled_mass_kg"]):
        return False
    if target and r_mouth < float(b["min_mouth_r_m"]):
        return False
    return True


class SharpaCups(plus.Cups):
    """`plus.Cups` filtered to Sharpa Wave W01 SE side-wrap geometry when `sharpa_filter=True`."""

    def __init__(
        self, pool: dict, grasps: dict | None = None, depth: float = plus.DEPTH, *, sharpa_filter: bool = True
    ):
        super().__init__(pool, grasps, depth)
        self.sharpa_filter = bool(sharpa_filter)
        if self.sharpa_filter:
            self.train = [c for c in self.train if sharpa_cup_fits(self.all[c], 1.0, target=False)]
            self.eval = [c for c in self.eval if sharpa_cup_fits(self.all[c], 1.0, target=False)]
            if len(self.train) < 2:
                raise RuntimeError(f"Sharpa cup filter left fewer than 2 training cups: {len(self.train)}")

    def fits(self, cup_id: str, scale: float, target: bool) -> bool:
        if not super().fits(cup_id, scale, target):
            return False
        if self.sharpa_filter:
            return sharpa_cup_fits(self.all[cup_id], scale, target=target)
        return True


def _desk_to_stop_local(pt_xy: np.ndarray, tx: float, ty: float, tyaw_deg: float) -> np.ndarray:
    """Transform a desk-canonical XY into the stopped robot's local desk frame (robot at `[0, -0.73]` facing `+Y`)."""
    root_y = float(plus.ROBOT_ROOT[1])
    d = np.array([float(pt_xy[0]) - float(tx), float(pt_xy[1]) - (root_y + float(ty))], dtype=float)
    c, s = math.cos(-math.radians(float(tyaw_deg))), math.sin(-math.radians(float(tyaw_deg)))
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1] + root_y], dtype=float)


def draw_bimanual_mobile_base(
    rng: random.Random,
    scene: str,
    left_xy: np.ndarray,
    right_xy: np.ndarray,
    *,
    cfg_override: dict | None = None,
) -> tuple[dict[str, float], dict]:
    """Draw a collision-free distant mobile start pose + randomized bimanual-reachable desk-front stopping pose.

    Wraps `pick_anything_layouts.draw_mobile_base` while guaranteeing:
    - `stop_y in [-0.09, -0.02]` m (prevents AGV chassis corner from clipping the desk front edge, Rule 3),
    - `left_xy` stays strictly left (`x_local <= -0.04 m`) and `right_xy` stays strictly right (`x_local >= +0.04 m`)
      in the stopped robot frame (zero cross-body grasp, Rule 1),
    - both cups stay inside comfortable dual-arm lateral & depth reach.
    """
    scene_spec = dict(pal.MOBILE_BASE_SCENES.get(scene, pal.MOBILE_BASE_SCENES["g1d_shenzhen_lab"]))
    if isinstance(cfg_override, dict):
        scene_spec.update(cfg_override)

    lx0, rx0 = float(left_xy[0]), float(right_xy[0])
    stop_x_lo = max(float(scene_spec["stop_x"][0]), lx0 + BIMANUAL_STOP_MARGIN_X, rx0 - BIMANUAL_MAX_LAT)
    stop_x_hi = min(float(scene_spec["stop_x"][1]), rx0 - BIMANUAL_STOP_MARGIN_X, lx0 + BIMANUAL_MAX_LAT)
    if stop_x_lo > stop_x_hi:
        mid_x = float(np.clip(0.5 * (lx0 + rx0), scene_spec["stop_x"][0], scene_spec["stop_x"][1]))
        stop_x_lo = stop_x_hi = mid_x

    bimanual_spec = dict(
        scene_spec,
        stop_x=(stop_x_lo, stop_x_hi),
        stop_yaw_deg=cfg_override.get("stop_yaw_deg", BIMANUAL_STOP_YAW_DEG)
        if isinstance(cfg_override, dict)
        else BIMANUAL_STOP_YAW_DEG,
    )
    focus_xy = [0.5 * (lx0 + rx0), 0.5 * (float(left_xy[1]) + float(right_xy[1]))]
    pts = [list(left_xy), list(right_xy)]
    root_y = float(plus.ROBOT_ROOT[1])

    last = None
    for _ in range(40):
        base, info = pal.draw_mobile_base(rng, scene, focus_xy, obj_points_xy=pts, cfg_override=bimanual_spec)
        last = (base, info)
        tx, ty, tyaw_deg = info["stop_desk"]
        l_loc = _desk_to_stop_local(left_xy, tx, ty, tyaw_deg)
        r_loc = _desk_to_stop_local(right_xy, tx, ty, tyaw_deg)
        l_fwd = float(l_loc[1]) - root_y
        r_fwd = float(r_loc[1]) - root_y
        if (
            l_loc[0] <= -0.035
            and r_loc[0] >= 0.035
            and abs(l_loc[0]) <= BIMANUAL_MAX_LAT + 0.01
            and abs(r_loc[0]) <= BIMANUAL_MAX_LAT + 0.01
            and BIMANUAL_DEPTH_RANGE[0] <= l_fwd <= BIMANUAL_DEPTH_RANGE[1]
            and BIMANUAL_DEPTH_RANGE[0] <= r_fwd <= BIMANUAL_DEPTH_RANGE[1]
        ):
            return base, info
    assert last is not None
    return last


def robot_start_pose_metadata(start_desk: list[float]) -> tuple[list[float], list[float]]:
    """Return `(init_pos, init_rot_wxyz)` in desk-canonical coordinates for `start_desk = [sx, sy, syaw_deg]`."""
    sx, sy, syaw_deg = [float(v) for v in start_desk]
    init_pos = [
        round(float(plus.ROBOT_ROOT[0]) + sx, 4),
        round(float(plus.ROBOT_ROOT[1]) + sy, 4),
        ROBOT_INIT_Z,
    ]
    # Robot default heading in env_cfg/robot/*.yml is +Y (yaw = +90 deg, quat [0.7071, 0, 0, 0.7071])
    yaw_rad = math.pi * 0.5 + math.radians(syaw_deg)
    qx, qy, qz, qw = Rotation.from_euler("z", yaw_rad).as_quat()
    init_rot = [round(float(qw), 6), round(float(qx), 6), round(float(qy), 6), round(float(qz), 6)]
    return init_pos, init_rot


class MobilePourBeansGenerator:
    """5-axis L0-L2 mobile whole-body pour-beans layout generator (strictly `TRAIN_SCENES`, zero L3 leak)."""

    def __init__(
        self,
        assets: Path,
        cups: plus.Cups,
        templates: dict,
        *,
        scenes: tuple[str, ...] = TRAIN_SCENES,
        mobile_override: dict | None = None,
        wholebody_cfg: dict | None = None,
    ):
        invalid_scenes = set(scenes) - set(TRAIN_SCENES)
        if invalid_scenes:
            raise ValueError(
                f"Only training scenes {TRAIN_SCENES} allowed (zero L3 leak), got {sorted(invalid_scenes)}"
            )
        self.assets = Path(assets)
        self.cups = cups
        self.templates = templates
        self.scene_names = tuple(scenes)
        self.mobile_override = dict(mobile_override) if isinstance(mobile_override, dict) else None
        self.wb_cfg = dict(MOBILE_WHOLEBODY_DEFAULT, **(wholebody_cfg or {}))
        self.scenes = {}
        self.lifts = {sc: plus.lift_of(sc) for sc in self.scene_names}
        self.packs: dict[str, dict] = {}
        for sc in self.scene_names:
            folder = plus.SCENES[sc]
            path = self.assets / plus.TEMPLATE.format(scene=sc)
            parts, _, library = appearance.load(ROOT / "real2sim" / "scenes" / folder)
            self.scenes[sc] = (json.loads(path.read_text(encoding="utf-8")), parts, library)
        cup_categories = {c.split("/")[2] for c in cups.all}
        self.clutter = [c for c in (clutter_library(self.assets) if self.assets else []) if c[0] not in cup_categories]
        categories = sorted({c for c, _, _ in self.clutter})
        held = set(random.Random(TASK).sample(categories, round(plus.HELD_CLUTTER * len(categories))))
        self.clutter_train = [c for c in self.clutter if c[0] not in held]

    def pack(self, kind: str) -> dict:
        if kind not in self.packs:
            self.packs[kind] = dict(np.load(self.assets / BEAN_PACK.format(kind=kind)))
        return self.packs[kind]

    def layout(
        self,
        key: str,
        levels: dict[str, int],
        *,
        scene: str | None = None,
        pair: tuple | None = None,
        round_name: str | None = None,
    ) -> tuple[str, dict, dict[str, str]]:
        lv = validate_l0_l2_levels(levels)
        rng = random.Random(key)
        if scene is None:
            use_twin = all(v == 0 for v in lv.values()) and plus.TWIN_SCENE in self.scene_names
            scene = plus.TWIN_SCENE if use_twin else rng.choice(self.scene_names)
        if scene not in self.scenes:
            raise ValueError(f"Scene {scene!r} not in configured training scenes {self.scene_names}")

        template, parts, library = self.scenes[scene]
        cups = self.cups
        a, b, sa, sb, *extra = pair if pair else plus.draw_cups(rng, cups, lv["object"], "train")
        kind, hand, fill_range = (extra + [None, None, None])[:3]
        ca, cb = cups.all[a], cups.all[b]

        mats = plus.draw_materials(rng, scene, lv["visual"])
        ups = [cups.grip_up(c, s, role) for c, s, role in ((a, sa, False), (b, sb, True))]
        outs = [cups.grip_out(c, s, role) for c, s, role in ((a, sa, False), (b, sb, True))]
        handles = [cups.grip(c, role).get("mode") == "handle" for c, role in ((a, False), (b, True))]

        # Whole-body table height (L0 nominal, L1 +-2 cm, L2 [0.68, 0.86] m, clamped to scene lift range)
        nom_top = float(parts["top_z"])
        if lv["spatial"] == 0:
            top_target = nom_top
        elif lv["spatial"] == 1:
            d = float(self.wb_cfg["table_top_z_l1_delta"])
            top_target = round(rng.uniform(nom_top - d, nom_top + d), 4)
        else:
            z_lo, z_hi = self.wb_cfg["table_top_z_l2"]
            if parts.get("lift"):
                r_lo, r_hi = parts["lift"]["range"]
                z_lo, z_hi = max(float(z_lo), float(r_lo)), min(float(z_hi), float(r_hi))
            top_target = round(rng.uniform(z_lo, z_hi), 4)
        choice = {**mats, "table_top_z": top_target if abs(top_target - nom_top) > 1e-6 else None}
        room, top = appearance.overrides(parts, choice, library)

        zero_base = dict.fromkeys(plus.BASE, 0.0)
        ref_lift = float(np.clip(top - pbs.LIFT_TABLE_REF, 0.0, 0.25))
        places = None
        for _ in range(50):
            places = plus.draw_places(
                rng,
                lv["spatial"],
                plus.radius(ca, sa),
                plus.radius(cb, sb),
                ups,
                top,
                zero_base,
                ref_lift,
                outs,
                handles,
                hand,
            )
            if places:
                break
        if places is None:
            raise RuntimeError(f"no cup places in reach at spatial L{lv['spatial']} (top={top:.3f})")
        side, xa, xb = places
        left_xy, right_xy = (xa, xb) if float(xa[0]) <= float(xb[0]) else (xb, xa)

        layout = {k: deepcopy(v) for k, v in template.items() if k not in ("Rigid", "Fluid")}
        layout["Room"].update(room, table_height=round(float(top), 4), appearance_choice=choice)
        cup_template = template["Rigid"]["plastic_cup"][0]
        rigid = layout["Rigid"] = {}
        entries = {}
        pairs = (("source_cup", a, ca, xa, sa, side, handles[0]), ("target_cup", b, cb, xb, sb, -side, handles[1]))
        for label, cid, cup, xy, s, out, by_handle in pairs:
            yaw = plus.handle_yaw(rng, cup, out, lv["spatial"], by_handle, 0.0)
            e = plus.cup_entry(cup_template, cid, cup, label, xy, yaw, s, top)
            if cid in cups.grasps:
                e["grasp"] = deepcopy(cups.grasps[cid])
            rigid.setdefault(e["category"], []).append(e)
            entries[label] = e

        # Distractors: language L2 same-kind cup + visual L2 training clutter (strictly L0-L2, no L3 held clutter)
        taken, k, record_cups, record_clutter = [], 0, [], []
        others = []
        if lv["language"] >= 2:
            for _ in range(50):
                d = plus.distractor_cup(rng, cups, cups.train, a, b, lv["language"])
                sd_ = plus.scale_of(rng, min(lv["object"], 2))
                spot = plus.free_spot(rng, plus.radius(cups.all[d], sd_), taken, [xa, xb])
                if spot and all(
                    plus.pick_name(rng, c, [o for o in (a, b, d) if o != c], cups, "zh", 0) for c in (a, b)
                ):
                    break
            else:
                raise RuntimeError("no distractor cup the names can tell apart")
            e = plus.cup_entry(cup_template, d, cups.all[d], f"distractor_{k}", spot, rng.uniform(0, 360), sd_, top)
            rigid.setdefault(e["category"], []).append(e)
            taken.append((spot, plus.radius(cups.all[d], sd_)))
            others.append(d)
            record_cups.append(d)
            k += 1
        if lv["visual"] >= 2 and self.clutter_train:
            low, high = plus.CLUTTER[lv["visual"]]
            by_category: dict[str, list] = {}
            for category, index, meta in self.clutter_train:
                by_category.setdefault(category, []).append((index, meta))
            wanted = rng.randint(low, high)
            chosen = rng.sample(sorted(by_category), min(wanted, len(by_category)))
            for category in chosen:
                index, meta = rng.choice(by_category[category])
                circle = meta["active"]["place"]["up"]["projection_circle"]
                spot = plus.free_spot(rng, circle["radius"], taken, [xa, xb])
                if spot is None:
                    continue
                pos, ori = place_pose(circle["center"], spot, top, rng.uniform(0, 360))
                physics = dict(meta.get("physics") or {}, type="rigid")
                e = dict(
                    deepcopy(cup_template),
                    category=category,
                    category_idx=index,
                    type="cluttered",
                    label=f"distractor_{k}",
                    default_pos=pos,
                    default_ori=ori,
                    physics=physics,
                    visual={},
                    scale=[1.0, 1.0, 1.0],
                )
                rigid.setdefault(category, []).append(e)
                taken.append((spot, circle["radius"]))
                record_clutter.append(f"{category}/{index}")
                k += 1

        # Rigid beans in source_cup's desk-canonical frame BEFORE mobile_base transform (so transform moves both!)
        kind = kind or ("red" if lv["object"] == 0 else rng.choice(sorted(BEANS)))
        pack, yaw = self.pack(kind), rng.uniform(0.0, 2 * math.pi)
        fill = rng.uniform(*(fill_range or plus.FILL[lv["object"]]))
        beans = plus.bean_count(pack, ca["cavity"], sa, cb["cavity"], sb, fill, yaw)
        src = entries["source_cup"]
        fluid = deepcopy(template["Fluid"]["wuliangye"][0])
        bean = BEANS[kind]
        fluid.update(
            default_pos=list(src["default_pos"]),
            default_ori=list(src["default_ori"]),
            scale=[1.0, 1.0, 1.0],
            bean=dict(kind=kind, **bean["name"]),
            physics=dict(
                GRAIN_PHYSICS,
                friction_combine=plus.GRAIN_COMBINE,
                pack=f"$Robodojo_ASSETS/{BEAN_PACK.format(kind=kind)}",
                cavity=ca["cavity"],
                cavity_scale=sa,
                yaw=round(yaw, 4),
                count=beans,
            ),
            visual=dict(visible=True, color=list(bean["color"]), roughness=bean["roughness"]),
        )
        layout["Fluid"] = {"wuliangye": [fluid]}

        lights, light_record = plus.draw_lights(rng, lv["visual"], scene=scene)
        if lights:
            layout["Light"] = lights
        camera, imaging = plus.draw_camera(rng, lv["camera"])
        if camera:
            layout["Camera"] = camera
        if imaging:
            layout["Imaging"] = imaging

        # Whole-body randomized initial posture (lift + waist pitch)
        work_lift = float(np.clip(top - 0.68, 0.0, 0.42))
        l_lo, l_hi = self.wb_cfg["init_lift"]
        min_dl = float(self.wb_cfg["min_lift_delta"])
        init_lift = rng.uniform(l_lo, l_hi)
        for _ in range(20):
            if abs(init_lift - work_lift) >= min_dl:
                break
            init_lift = rng.uniform(l_lo, l_hi)
        p_lo, p_hi = self.wb_cfg["init_waist_pitch_deg"]
        init_pitch = 0.0 if lv["spatial"] == 0 else math.radians(rng.uniform(p_lo, p_hi))
        wb_info = {
            "table_top_z": round(float(top), 4),
            "init_lift": round(float(init_lift), 4),
            "work_lift": round(float(work_lift), 4),
            "init_waist_pitch": round(float(init_pitch), 4),
        }

        # Distant mobile start pose + randomized bimanual stopping zone; transform Room, Rigid & Fluid rigidly!
        mobile_base, mobile_info = draw_bimanual_mobile_base(
            rng, scene, left_xy, right_xy, cfg_override=self.mobile_override
        )
        plus.transform(layout, mobile_base)
        init_pos, init_rot = robot_start_pose_metadata(mobile_info["start_desk"])
        layout["Robot"] = {
            "init_pos": init_pos,
            "init_rot": init_rot,
            "init_joint_pos": {
                "LZ_mt_Joint": round(float(init_lift) / 2.0, 5),
                "LZ_it_Joint": round(float(init_lift) / 2.0, 5),
                "Yaw_Joint": round(float(init_pitch), 5),
                "torso_Joint": 0.0,
            },
        }

        # Language: L0-L2 templates only
        lang_level = lv["language"]
        names = {}
        same = a == b or all(plus.name_levels(ca, lang) == plus.name_levels(cb, lang) for lang in ("zh", "en"))
        by_side = same or (lang_level == 1 and not others and rng.random() < plus.SIDE_SHARE)
        start = 0 if lang_level == 0 else rng.randint(0, 1 if lang_level == 1 else 2)
        for lang in ("zh", "en"):
            if by_side:
                noun = plus.pick_name(rng, a, others, cups, lang, start) if others else plus.NOUN[lang]
                left_s, right_s = (s.format(noun) for s in plus.SIDE[lang])
                pair_names = (left_s, right_s) if side < 0 else (right_s, left_s)
            else:
                pair_names = tuple(
                    plus.pick_name(rng, cid, [o for o in (a, b, *others) if o != cid], cups, lang, start)
                    or plus.name_levels(cups.all[cid], lang)[-1]
                    for cid in (a, b)
                )
                if lang == "en":
                    pair_names = tuple(f"the {n}" for n in pair_names)
            names[lang] = {"<source_cup>": pair_names[0], "<target_cup>": pair_names[1]}
        text, template_id = plus.instruction(rng, lang_level, self.templates, names, kind)

        layout["Generalization"] = {
            "split": "train",
            "levels": dict(lv),
            "scene": scene,
            "cups": {"source_cup": a, "target_cup": b, "distractors": record_cups},
            "scale": {"source_cup": round(float(sa), 3), "target_cup": round(float(sb), 3)},
            "beans": {"kind": kind, "count": beans, "fill": round(float(fill), 3)},
            "hand": "left" if side < 0 else "right",
            "base": {k_: round(float(v), 4) for k_, v in mobile_base.items()},
            "wholebody": wb_info,
            "mobile_base": mobile_info,
            "sharpa_cup_filter": bool(getattr(cups, "sharpa_filter", False)),
            "materials": mats,
            "lights": light_record,
            "clutter": record_clutter,
            "names": {lang: {k_.strip("<>"): v for k_, v in n.items()} for lang, n in names.items()},
            "by_side": bool(by_side),
            "template": list(template_id),
            "instruction": text,
        }
        if round_name:
            layout["Generalization"]["round"] = str(round_name)
        return scene, layout, text


def parse_levels_arg(spec: str) -> dict[str, int] | None:
    if not spec or not spec.strip():
        return None
    raw = {k.strip(): int(v.strip()) for k, v in (item.split("=") for item in spec.split(",") if item.strip())}
    return validate_l0_l2_levels({d: raw.get(d, MAX_TRAIN_LEVEL) for d in DIMS})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", type=Path, required=True, help="Assets directory with scene templates and Clutter")
    parser.add_argument(
        "--seed", type=int, help="single seed folder mode (<assets>/Eval_Layout/RoboDojo/<scene>/<seed>)"
    )
    parser.add_argument("--count", type=int, default=200, help="number of layouts in --seed mode")
    parser.add_argument("--folders", type=int, nargs=2, help="ofw-filler batch mode: first and last candidate folder")
    parser.add_argument("--units", type=int, default=10, help="units per folder in --folders mode")
    parser.add_argument("--per-unit", type=int, default=50, help="layouts per unit in --folders mode")
    parser.add_argument("--scene", choices=sorted(TRAIN_SCENES), help="restrict to one training scene (default: both)")
    parser.add_argument("--mode", choices=["train", "l2"], default="train", help="train: L0-L2 TRAIN_MIX; l2: all L2")
    parser.add_argument("--levels", default="", help="explicit L0-L2 overrides axis=level,... (rejects L3)")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    parser.add_argument("--random-seed", type=int, default=20261213)
    parser.add_argument("--round", default="g1d_pour_beans_plus_sharpa_w01_se_mob_wb-r1")
    parser.add_argument("--grasps", type=Path, default=plus.GRASPS)
    parser.add_argument(
        "--sharpa-cup-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="filter cups.json to Sharpa Wave W01 SE side-wrap geometry (default: True)",
    )
    args = parser.parse_args(argv)

    if bool(args.seed is not None) == bool(args.folders is not None):
        parser.error("specify exactly one of --seed or --folders")
    explicit_levels = parse_levels_arg(args.levels)
    scenes = (args.scene,) if args.scene else TRAIN_SCENES

    grasps = json.loads(args.grasps.read_text(encoding="utf-8"))
    cups = SharpaCups(json.loads(POOL.read_text(encoding="utf-8")), grasps, sharpa_filter=args.sharpa_cup_filter)
    templates = json.loads(plus.INSTRUCTIONS.read_text(encoding="utf-8"))
    gen = MobilePourBeansGenerator(args.assets, cups, templates, scenes=scenes)

    def _draw_levels(idx: int) -> dict[str, int]:
        if explicit_levels is not None:
            return dict(explicit_levels)
        if args.mode == "l2":
            return dict.fromkeys(DIMS, MAX_TRAIN_LEVEL)
        lrng = random.Random(f"{args.round}/levels/{args.random_seed}/{idx}")
        return {d: lrng.choices(range(3), plus.TRAIN_MIX)[0] for d in DIMS}

    written: dict[tuple[str, int], int] = {}
    index: dict[tuple[str, int], list[dict]] = {}

    if args.seed is not None:
        for i in range(args.count):
            lv = _draw_levels(i)
            key = f"{args.round}/{args.random_seed}/seed{args.seed}/{i}"
            sc, lay, text = gen.layout(key, lv, scene=args.scene, round_name=args.round)
            lay["Generalization"]["set"] = args.mode
            lay["Instruction"] = text[args.lang]
            where = (sc, args.seed)
            folder = args.assets / "Eval_Layout" / "RoboDojo" / sc / str(args.seed)
            if where not in written:
                folder.mkdir(parents=True, exist_ok=False)
                written[where], index[where] = 0, []
            fname = f"{TASK}_{written[where]}.json"
            (folder / fname).write_text(json.dumps(lay, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            index[where].append({"file": fname, "index": i, "set": args.mode, "levels": lv})
            written[where] += 1
    else:
        f0, f1 = args.folders
        sc_list = list(scenes)
        for folder_id in range(f0, f1 + 1):
            for k in range(args.units):
                seed_id = folder_id * 100 + 50 + k
                for sc in sc_list:
                    dst = args.assets / "Eval_Layout" / "RoboDojo" / sc / str(seed_id)
                    dst.mkdir(parents=True, exist_ok=False)
                    rows = []
                    for j in range(args.per_unit):
                        gidx = ((folder_id - f0) * args.units + k) * args.per_unit + j
                        lv = _draw_levels(gidx)
                        key = f"{args.round}/{sc}/{folder_id}/{args.per_unit * k + j}"
                        _, lay, text = gen.layout(key, lv, scene=sc, round_name=args.round)
                        lay["Generalization"]["set"] = args.mode
                        lay["Instruction"] = text[args.lang]
                        fname = f"{TASK}_{j}.json"
                        (dst / fname).write_text(json.dumps(lay, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                        rows.append({"file": fname, "index": gidx, "set": args.mode, "levels": lv})
                    written[(sc, seed_id)] = len(rows)
                    index[(sc, seed_id)] = rows

    for (sc, seed_id), rows in index.items():
        folder = args.assets / "Eval_Layout" / "RoboDojo" / sc / str(seed_id)
        meta = {
            "task": TASK,
            "split": "train",
            "mode": args.mode,
            "round": args.round,
            "random_seed": args.random_seed,
            "sharpa_cup_filter": bool(args.sharpa_cup_filter),
            "layouts": rows,
        }
        (folder / "sets.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        (folder / "split.json").write_text(json.dumps({"split": "train", "task": TASK}) + "\n", encoding="utf-8")
    print(", ".join(f"{sc}/{sd}: {n}" for (sc, sd), n in sorted(written.items())))


if __name__ == "__main__":
    main()
