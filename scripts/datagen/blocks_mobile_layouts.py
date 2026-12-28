#!/usr/bin/env python3
"""5-Axis L0-L2 Mobile Whole-Body Layout Generator for OpenFlywheel-Blocks (10 core tasks).

Wraps `scripts/g1d/g1d_blocks_layouts.py` without modifying any existing 5d4l generation or ablation layouts,
strictly enforces L0-L2 (zero L3 leakage, `g1d_blocks_studio` only), and injects:
  1. Randomized distant mobile-base start pose (`start_desk` / `init_x, init_y, init_yaw`) far from the desk.
  2. Randomized reachable stop zone (`stop_desk` / `target_x, target_y, target_yaw` — NEVER a fixed point)
     respecting `g1d_blocks_studio` table front-edge clearance (`stop_y in [-0.09, -0.02] m`).
  3. Exact rigid inverse transform of `Room` / `Rigid` / `Geometry` about `ROBOT_ROOT = [0.0, -0.73]` so that
     at t=0 in Isaac Sim `base_pose == [0, 0, 0]` (zero privilege leak) while the robot sits far from the desk,
     and driving to `stop_base = [bx, by, byaw]` lands cleanly at `stop_desk`.
  4. Randomized initial wholebody `Robot.init_joint_pos` (`LZ_mt_Joint`, `LZ_it_Joint`, `Yaw_Joint`, `torso_Joint`)
     plus `Robot.init_pos` / `Robot.init_rot` recording the distant mobile start pose in desk frame.

Usage:
    python scripts/datagen/blocks_mobile_layouts.py \\
        --out /shared/tmp/$USER/blocks-mobile-layouts --folders 4600-4609 --per-folder 50
    python scripts/datagen/blocks_mobile_layouts.py \\
        --tasks g1d_pick_named_block g1d_build_block_tower --out /tmp/b --seed 4600 --count 20
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import pick_anything_layouts as pal  # noqa: E402
from scripts.g1d import g1d_blocks_layouts as bl  # noqa: E402
from scripts.objects import block_atomic as ba, block_intermediate as bi, block_patterns as bp  # noqa: E402

CORE_TASKS: tuple[str, ...] = (
    "g1d_pick_named_block",
    "g1d_place_block_on_mark",
    "g1d_put_block_in_tray",
    "g1d_rotate_block_parallel",
    "g1d_stack_block_on_block",
    "g1d_line_up_blocks",
    "g1d_sort_blocks_by_color",
    "g1d_sort_blocks_by_shape",
    "g1d_build_block_tower",
    "g1d_build_block_pattern",
)

ROBOT_ROOT = np.array([0.0, -0.73], dtype=float)
ROBOT_ROOT_Z = 0.1115

# Open studio floor (room_half_x=3.2 m, room_y_min=-3.2 m, table front y=-0.60 m, legs at x=+-0.48 m, y=-0.55 m).
# `stop_y in [-0.09, -0.02]` keeps AGV center in y_desk in [-0.82, -0.75] (>= 15 cm from table front edge).
MOBILE_BLOCKS_STUDIO: dict[str, tuple[float, float]] = {
    "start_x": (-0.38, 0.38),
    "start_y": (-0.75, -0.25),
    "start_yaw_deg": (-18.0, 18.0),
    "stop_x": (-0.12, 0.12),
    "stop_y": (-0.09, -0.02),
    "stop_yaw_deg": (-8.0, 8.0),
}

# World-axis acceptance tasks (`g1d_rotate_block_parallel` checks world yaw=0 within 6 deg;
# `g1d_line_up_blocks` checks world +X row within 10 mm Y) keep start_yaw_deg modest so world +X stays
# visually parallel to the desk edge while still driving full distant XY + diagonal turns + random stop_yaw.
TASK_START_YAW_OVERRIDES: dict[str, tuple[float, float]] = {
    "g1d_rotate_block_parallel": (-4.5, 4.5),
    "g1d_line_up_blocks": (-6.0, 6.0),
}

WHOLEBODY_BLOCKS_INIT: dict[str, Any] = {
    "init_lift": (0.004, 0.24),
    "init_waist_pitch_deg": (0.0, 10.0),
    "min_lift_delta": 0.03,
}


def validate_levels(levels: dict[str, int]) -> dict[str, int]:
    """Validate 5-axis levels are strictly in L0-L2 (zero L3 leakage)."""
    out: dict[str, int] = {}
    for d in bl.DIMS:
        lv = int(levels.get(d, 0))
        if not (0 <= lv <= 2):
            raise ValueError(f"L3 leakage or invalid level for axis {d!r}: {lv} (must be 0..2)")
        out[d] = lv
    return out


def _compose_z_quat(q_wxyz: list[float], theta_rad: float) -> list[float]:
    w0, x0, y0, z0 = [float(v) for v in q_wxyz]
    cw, cz = math.cos(theta_rad / 2.0), math.sin(theta_rad / 2.0)
    return [
        round(cw * w0 - cz * z0, 6),
        round(cw * x0 - cz * y0, 6),
        round(cw * y0 + cz * x0, 6),
        round(cw * z0 + cz * w0, 6),
    ]


def _undo_spatial_horizontal_shift(layout: dict[str, Any], sp_meta: dict[str, Any]) -> None:
    """Invert `_apply_spatial_base_and_lift`'s small horizontal shift while preserving `table_top_z`."""
    dx, dy = [float(v) for v in sp_meta.get("base_shift", (0.0, 0.0))]
    yaw_deg = float(sp_meta.get("base_yaw_deg", 0.0))
    if abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(yaw_deg) < 1e-9:
        return
    # Forward transform was: p' = pivot + R(-yaw) @ (p - pivot - [dx, dy])
    # Exact inverse:         p  = pivot + [dx, dy] + R(+yaw) @ (p' - pivot)
    th = math.radians(yaw_deg)
    c, s = math.cos(th), math.sin(th)

    def inv_xy(xy: list[float]) -> list[float]:
        vx = float(xy[0]) - float(ROBOT_ROOT[0])
        vy = float(xy[1]) - float(ROBOT_ROOT[1])
        return [
            round(float(ROBOT_ROOT[0]) + dx + c * vx - s * vy, 5),
            round(float(ROBOT_ROOT[1]) + dy + s * vx + c * vy, 5),
        ]

    rpos = layout["Room"]["default_pos"]
    rxy = inv_xy(rpos[:2])
    layout["Room"]["default_pos"] = [rxy[0], rxy[1], float(rpos[2])]
    layout["Room"]["default_ori"] = _compose_z_quat(layout["Room"]["default_ori"], th)
    for sec in ("Rigid", "Geometry", "Fluid"):
        for es in (layout.get(sec) or {}).values():
            for e in es:
                px, py, pz = e["default_pos"]
                nxy = inv_xy([px, py])
                e["default_pos"] = [nxy[0], nxy[1], float(pz)]
                e["default_ori"] = _compose_z_quat(e["default_ori"], th)


def transform_layout(layout: dict[str, Any], base: dict[str, float]) -> None:
    """Rigidly transform `Room`, `Rigid`, `Geometry`, and `Fluid` about `ROBOT_ROOT` (identical to `plus.transform`)."""
    yaw = math.radians(-float(base["yaw"]))
    rot = Rotation.from_euler("z", yaw)
    shift = -np.array([float(base["lateral"]), float(base["distance"]), 0.0], dtype=float)
    pivot = np.array([float(ROBOT_ROOT[0]), float(ROBOT_ROOT[1]), 0.0], dtype=float)

    def move(entry: dict[str, Any]) -> None:
        p = pivot + rot.apply(np.asarray(entry["default_pos"], dtype=float) - pivot) + shift
        entry["default_pos"] = [round(float(v), 5) for v in p]
        w, x, y, z = [float(v) for v in entry["default_ori"]]
        qx, qy, qz, qw = (rot * Rotation.from_quat([x, y, z, w])).as_quat()
        entry["default_ori"] = [round(float(qw), 6), round(float(qx), 6), round(float(qy), 6), round(float(qz), 6)]

    move(layout["Room"])
    for sec in ("Rigid", "Geometry", "Fluid"):
        for es in (layout.get(sec) or {}).values():
            for e in es:
                move(e)


def _task_key_points_desk(task: str, layout: dict[str, Any]) -> list[tuple[float, float]]:
    """Collect canonical desk-frame XY points of all key task blocks/targets for reachable stop-zone clamping."""
    pts: list[tuple[float, float]] = []
    for sec in ("Rigid", "Geometry"):
        for es in (layout.get(sec) or {}).values():
            for e in es:
                cat = str(e.get("category", ""))
                lbl = str(e.get("label", ""))
                if lbl.startswith("other_") or lbl.startswith("distractor_") or cat.endswith("_card"):
                    continue
                pos = e.get("default_pos")
                if pos is not None and len(pos) >= 2:
                    pts.append((float(pos[0]), float(pos[1])))
    if task == "g1d_build_block_tower":
        pts.append((float(bi.TOWER_XY[0]), float(bi.TOWER_XY[1])))
    elif task == "g1d_build_block_pattern":
        pts.append((float(bp.BUILD_XY[0]), float(bp.BUILD_XY[1])))
    elif task == "g1d_line_up_blocks":
        for sxy in ba.row_slots():
            pts.append((float(sxy[0]), float(sxy[1])))
    return pts or [(0.0, -0.42)]


def draw_mobile_base_blocks(
    rng: random.Random,
    task: str,
    key_pts_desk: list[tuple[float, float]],
    *,
    cfg_override: dict[str, tuple[float, float]] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Sample distant mobile start pose & randomized reachable stop zone for a OpenFlywheel-Blocks task."""
    spec = dict(MOBILE_BLOCKS_STUDIO)
    if task in TASK_START_YAW_OVERRIDES:
        spec["start_yaw_deg"] = TASK_START_YAW_OVERRIDES[task]
    if isinstance(cfg_override, dict):
        spec.update(cfg_override)

    focus_xy = [
        sum(p[0] for p in key_pts_desk) / max(1, len(key_pts_desk)),
        sum(p[1] for p in key_pts_desk) / max(1, len(key_pts_desk)),
    ]
    base, info = pal.draw_mobile_base(
        rng,
        "g1d_shenzhen_lab",
        focus_xy,
        obj_points_xy=key_pts_desk,
        cfg_override=spec,
    )
    sx, sy, syaw_deg = [float(v) for v in info["start_desk"]]
    tx, ty, tyaw_deg = [float(v) for v in info["stop_desk"]]
    mobile_info = {
        **info,
        "init_x": round(float(ROBOT_ROOT[0]) + sx, 5),
        "init_y": round(float(ROBOT_ROOT[1]) + sy, 5),
        "init_yaw": round(math.radians(syaw_deg), 5),
        "target_x": round(float(ROBOT_ROOT[0]) + tx, 5),
        "target_y": round(float(ROBOT_ROOT[1]) + ty, 5),
        "target_yaw": round(math.radians(tyaw_deg), 5),
        "transform_base": {k: round(float(v), 5) for k, v in base.items()},
    }
    return base, mobile_info


def make_mobile_layout(
    task: str,
    levels: dict[str, int],
    *,
    rng_seed: str,
    set_name: str = "train_mobile_wb",
    scene_ctx: dict[str, Any] | None = None,
    lang: str = "en",
    frontier: bool = False,
    mobile_cfg: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Generate one 5-axis L0-L2 mobile wholebody OpenFlywheel-Blocks layout with zero L3 leakage."""
    if task not in CORE_TASKS:
        raise ValueError(f"Unsupported core block task {task!r}; expected one of {CORE_TASKS}")
    lv = validate_levels(levels)
    ctx = bl._load_scene_context() if scene_ctx is None else scene_ctx

    layout = bl.make_layout(
        task,
        lv,
        rng_seed=rng_seed,
        set_name=set_name,
        scene_ctx=ctx,
        lang=lang,
        frontier=frontier,
    )
    gen = layout["Generalization"]
    sp_meta = dict(gen.get("spatial") or {})
    table_top_z = float(sp_meta.get("table_top_z", layout["Room"].get("table_height", bl.BASE_TABLE_Z)))

    # Undo tiny fixed-base spatial shift (preserving table_top_z / table_lift) before applying exact mobile transform.
    _undo_spatial_horizontal_shift(layout, sp_meta)
    key_pts = _task_key_points_desk(task, layout)

    mb_rng = random.Random(f"{rng_seed}/mobile_base")
    base, mobile_info = draw_mobile_base_blocks(mb_rng, task, key_pts, cfg_override=mobile_cfg)
    transform_layout(layout, base)

    # Randomized initial wholebody posture (lift + waist pitch) & informational distant start pose in Robot block.
    wb_rng = random.Random(f"{rng_seed}/wholebody")
    work_lift = float(min(max(table_top_z - 0.75 + 0.07, 0.02), 0.25))
    l_lo, l_hi = WHOLEBODY_BLOCKS_INIT["init_lift"]
    min_dl = float(WHOLEBODY_BLOCKS_INIT["min_lift_delta"])
    init_lift = wb_rng.uniform(l_lo, l_hi)
    if lv["spatial"] >= 1:
        for _ in range(20):
            if abs(init_lift - work_lift) >= min_dl:
                break
            init_lift = wb_rng.uniform(l_lo, l_hi)
    else:
        init_lift = 0.07
    p_lo, p_hi = WHOLEBODY_BLOCKS_INIT["init_waist_pitch_deg"]
    init_pitch = math.radians(wb_rng.uniform(p_lo, p_hi)) if lv["spatial"] >= 1 else 0.0

    sx_deg = float(mobile_info["start_desk"][2])
    init_rot_rad = math.radians(90.0 + sx_deg)
    layout["Robot"] = {
        "init_pos": [mobile_info["init_x"], mobile_info["init_y"], ROBOT_ROOT_Z],
        "init_rot": [round(math.cos(init_rot_rad / 2.0), 6), 0.0, 0.0, round(math.sin(init_rot_rad / 2.0), 6)],
        "init_joint_pos": {
            "LZ_mt_Joint": round(init_lift / 2.0, 5),
            "LZ_it_Joint": round(init_lift / 2.0, 5),
            "Yaw_Joint": round(init_pitch, 5),
            "torso_Joint": 0.0,
        },
    }

    gen["spatial"] = {
        **sp_meta,
        "base_shift": [round(float(base["lateral"]), 4), round(float(base["distance"]), 4)],
        "base_yaw_deg": round(float(base["yaw"]), 3),
        "table_top_z": round(table_top_z, 4),
    }
    gen["wholebody"] = {
        "table_top_z": round(table_top_z, 4),
        "init_lift": round(init_lift, 4),
        "work_lift": round(work_lift, 4),
        "init_waist_pitch": round(init_pitch, 4),
    }
    gen["mobile_base"] = mobile_info
    return layout


def generate_mobile_train(
    tasks: list[str] | tuple[str, ...],
    count_per_task: int,
    seed: int,
    *,
    lang: str = "en",
    mix: tuple[float, float, float] = bl.TRAIN_MIX,
    frontier: bool = False,
    fixed_levels: dict[str, int] | None = None,
    mobile_cfg: dict[str, tuple[float, float]] | None = None,
) -> list[tuple[str, str, dict[str, Any]]]:
    """Generate `[(scene_cfg, filename, layout_dict)]` strictly within L0-L2 for `g1d_blocks_studio`."""
    scene_ctx = bl._load_scene_context()
    mode_tag = "mobile_frontier" if frontier else "mobile_train"
    out: list[tuple[str, str, dict[str, Any]]] = []
    for task in tasks:
        if task not in CORE_TASKS:
            raise ValueError(f"Unsupported task {task!r}; expected one of {CORE_TASKS}")
        for i in range(count_per_task):
            if fixed_levels is not None:
                levels = validate_levels(fixed_levels)
            elif frontier:
                levels = dict.fromkeys(bl.DIMS, 2)
            else:
                lrng = random.Random(f"{mode_tag}/{task}/{seed}/{i}/levels")
                levels = {d: lrng.choices((0, 1, 2), weights=mix, k=1)[0] for d in bl.DIMS}
            lay = make_mobile_layout(
                task,
                levels,
                rng_seed=f"{mode_tag}/{task}/{seed}/{i}",
                set_name=mode_tag,
                scene_ctx=scene_ctx,
                lang=lang,
                frontier=frontier,
                mobile_cfg=mobile_cfg,
            )
            out.append((lay["Generalization"]["visual"]["scene_cfg"], f"{task}_{i}.json", lay))
    return out


def parse_folder_spec(tokens: list[str]) -> list[int]:
    """Parse folder/seed specs such as `['4600-4799']` or `['4600', '4602-4605']` into sorted unique ints."""
    out: list[int] = []
    for tok in tokens:
        for part in str(tok).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo > hi:
                    raise ValueError(f"Invalid descending folder range: {part!r}")
                out.extend(range(lo, hi + 1))
            else:
                out.append(int(part))
    return sorted(set(out))


def write_mobile_layouts(out_dir: Path, seed: int, items: list[tuple[str, str, dict[str, Any]]]) -> list[Path]:
    """Write layouts under `<out_dir>/Eval_Layout/RoboDojo/<scene>/<seed>/<task>_<i>.json` + `split.json`."""
    written: list[Path] = []
    by_scene: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for sc, fname, lay in items:
        by_scene.setdefault(sc, []).append((fname, lay))
    for sc, pairs in by_scene.items():
        folder = Path(out_dir) / "Eval_Layout" / "RoboDojo" / sc / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        for fname, lay in pairs:
            fp = folder / fname
            fp.write_text(json.dumps(lay, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            written.append(fp)
        (folder / "split.json").write_text(
            json.dumps({"split": "train", "seed": seed, "mobile_wb": True}, indent=2) + "\n",
            encoding="utf-8",
        )
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=list(CORE_TASKS), choices=list(CORE_TASKS))
    parser.add_argument("--out", type=Path, required=True, help="Output Assets root directory")
    parser.add_argument("--seed", type=int, default=None, help="Single seed folder (e.g. 4600)")
    parser.add_argument(
        "--folders",
        nargs="+",
        default=None,
        help="Seed/folder range(s), e.g. 4600-4799 or 4600 4601 (overrides --seed)",
    )
    parser.add_argument("--count", "--per-folder", dest="count", type=int, default=50, help="Layouts per task/folder")
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    parser.add_argument("--frontier", action="store_true", help="Sample outer L2 frontier (zero L3 leakage)")
    parser.add_argument("--levels", type=str, default=None, help="Optional JSON dict of fixed L0-L2 levels")
    args = parser.parse_args(argv)

    if args.folders:
        seeds = parse_folder_spec(args.folders)
    elif args.seed is not None:
        seeds = [int(args.seed)]
    else:
        parser.error("Provide either --seed <int> or --folders <range>")

    fixed_levels = json.loads(args.levels) if args.levels else None
    if fixed_levels is not None:
        fixed_levels = validate_levels(fixed_levels)

    total = 0
    for s in seeds:
        items = generate_mobile_train(
            args.tasks,
            args.count,
            s,
            lang=args.lang,
            frontier=args.frontier,
            fixed_levels=fixed_levels,
        )
        write_mobile_layouts(args.out, s, items)
        total += len(items)
    print(
        f"wrote {total} mobile-wb L0-L2 layouts across {len(seeds)} folder(s) "
        f"({seeds[0]}..{seeds[-1]}) under {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
