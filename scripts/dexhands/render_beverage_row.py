#!/usr/bin/env python3
"""Run and render G1-D Sharpa Wave W01 SE beverage manipulation videos (`cam_head` + `cam_third` side-by-side `.mp4`,
9-panel `_keyframes.png`, and `_metrics.json`):
  - Task 4 (`g1d_pick_beverage_row`): Dense 3-column pick -> mid-air body grasp -> standard standing hold
  - Task 5 (`g1d_place_beverage`): Clean-tabletop upright placement from Task 4's exact final standing hold

Supports `--fast` Plan B coarse preview mode (`0.6x` resolution, `render_stride=2`, lightweight RTX).

Usage (inside ofw-sim on 5090):
    PYTHONPATH=.:XPolicyLab python -u scripts/dexhands/render_beverage_row.py \
        --task g1d_pick_beverage_row --seed 8400 --layout-ids 0,1,2 \
        --out /shared/tmp/$USER/beverage-rows-sharpa/dense_bimanual --fast --device cuda:0 --device_id 0

    PYTHONPATH=.:XPolicyLab python -u scripts/dexhands/render_beverage_row.py \
        --task g1d_place_beverage --seed 8500 --layout-ids 0,1,2 \
        --out /shared/tmp/$USER/beverage-rows-sharpa/place_round1 --fast --device cuda:0 --device_id 0
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.datagen.plugins import (  # noqa: E402
    g1d_pick_beverage_row_sharpa as pick_plugin,
    g1d_place_beverage_sharpa as place_plugin,
)
from scripts.g1d import scripted_demo as sd  # noqa: E402

CFG_ENV = "OFW_BEVERAGE_ROW_RENDER_CFG"

PLUGINS = {
    "g1d_pick_beverage_row": pick_plugin,
    "g1d_place_beverage": place_plugin,
}


def configure_rtx(refraction_bounces: int, pt_spp: int, fast: bool = False) -> None:
    import carb

    settings = carb.settings.get_settings()
    settings.set_float("/rtx/translucency/worldEps", 0.0)
    settings.set_int("/rtx/translucency/maxRefractionBounces", int(refraction_bounces))
    settings.set_bool("/rtx/translucency/enabled", True)
    settings.set_bool("/rtx/reflections/enabled", True)
    if fast:
        settings.set_bool("/rtx/indirectDiffuse/enabled", False)
        settings.set_bool("/rtx/ambientOcclusion/enabled", False)
    if pt_spp > 0:
        for k, v in {
            "/rtx/rendermode": "PathTracing",
            "/rtx/pathtracing/spp": pt_spp,
            "/rtx/pathtracing/totalSpp": pt_spp,
            "/rtx/pathtracing/maxBounces": 6,
            "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 10,
            "/rtx/pathtracing/optixDenoiser/enabled": True,
        }.items():
            settings.set(k, v)


def _json_safe(obj):
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC-8259 JSON serialization."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float | np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def to_rgb(arr) -> np.ndarray | None:
    if arr is None:
        return None
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        return None
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr


def compose_frame(obs: dict, hud_line1: str, hud_line2: str = "", *, scale: float = 1.0) -> np.ndarray:
    vision = obs.get("vision") or {}
    panels = []
    for cam in ("cam_head", "cam_third"):
        entry = vision.get(cam)
        if isinstance(entry, dict) and entry.get("color") is not None:
            rgb = to_rgb(entry["color"])
            if rgb is not None:
                panels.append(rgb)
    if not panels:
        return np.zeros((360, 640, 3), dtype=np.uint8)
    h = max(p.shape[0] for p in panels)
    resized = []
    for p in panels:
        if p.shape[0] != h:
            w = int(round(p.shape[1] * h / p.shape[0]))
            p = np.asarray(Image.fromarray(p).resize((w, h), Image.BILINEAR))
        resized.append(p)
    canvas = np.concatenate(resized, axis=1)
    if scale != 1.0:
        nw = max(2, int(round(canvas.shape[1] * scale)) & ~1)
        nh = max(2, int(round(canvas.shape[0] * scale)) & ~1)
        canvas = np.asarray(Image.fromarray(canvas).resize((nw, nh), Image.BILINEAR))
    bar_h = 46 if hud_line2 else 34
    out = np.zeros((canvas.shape[0] + bar_h, canvas.shape[1], 3), dtype=np.uint8)
    out[:bar_h] = (24, 28, 36)
    out[bar_h:] = canvas
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    draw.text((12, 6), hud_line1, fill=(240, 244, 248))
    if hud_line2:
        draw.text((12, 24), hud_line2, fill=(170, 215, 255))
    return np.asarray(img)


def save_contact_sheet(frames_dir: Path, saved_count: int, out_path: Path) -> None:
    if saved_count <= 0:
        return
    idxs = np.linspace(0, saved_count - 1, min(9, saved_count), dtype=int)
    tiles = []
    for idx in idxs:
        p = frames_dir / f"f_{idx:05d}.jpg"
        if p.exists():
            im = Image.open(p).convert("RGB")
            im.thumbnail((640, 360))
            tiles.append(im)
    if not tiles:
        return
    tw, th = tiles[0].size
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 22, 28))
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * tw, (k // cols) * th))
    sheet.save(out_path, quality=90)


def save_handoff_closeup(frames_dir: Path, frame_phases: list[str], out_path: Path) -> None:
    """Save a 9-panel closeup sheet focused on the bimanual handoff phases (`carry_transfer` .. `stand_hold`)."""
    ho_phases = {"carry_transfer", "body_grasp", "bimanual_hold", "top_release", "stand_hold"}
    cand = [i for i, ph in enumerate(frame_phases) if ph in ho_phases]
    if not cand:
        return
    pick = [cand[int(k)] for k in np.linspace(0, len(cand) - 1, min(9, len(cand)))]
    tiles = []
    for idx in pick:
        p = frames_dir / f"f_{idx:05d}.jpg"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        w, h = im.size
        # Keep HUD bar (top 46 px) + center-cropped zoom of the right-hand `cam_third` panel for close inspection
        hud = im.crop((0, 0, w // 2, min(46, h)))
        cam3 = im.crop((w // 2, min(46, h), w, h))
        cw, ch = cam3.size
        zoom = cam3.crop((int(cw * 0.14), int(ch * 0.12), int(cw * 0.86), int(ch * 0.88))).resize(
            (640, 360), Image.BICUBIC
        )
        hud_r = hud.resize((640, 34), Image.BILINEAR)
        tile = Image.new("RGB", (640, 394), (20, 22, 28))
        tile.paste(hud_r, (0, 0))
        tile.paste(zoom, (0, 34))
        tiles.append(tile)
    if not tiles:
        return
    tw, th = tiles[0].size
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 22, 28))
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * tw, (k // cols) * th))
    sheet.save(out_path, quality=92)


def eval_one_episode(TASK_ENV, model_client):
    cfg = json.loads(os.environ[CFG_ENV])
    task_name = str(cfg.get("task", "g1d_pick_beverage_row"))
    plugin = PLUGINS[task_name]
    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    lid = int(TASK_ENV.current_env_seed_map[0])
    fast = bool(cfg.get("fast", False))
    render_stride = max(1, int(cfg.get("render_stride", 2 if fast else 1)))
    img_scale = float(cfg.get("img_scale", 1.0))
    jpg_quality = 84 if fast else 90
    t0 = time.time()

    TASK_ENV.end_on_success = False
    configure_rtx(cfg.get("refraction_bounces", 4 if fast else 12), cfg.get("pt_spp", 0), fast=fast)

    ep = plugin.Episode(TASK_ENV)
    bev_tag = ep.target_beverage or f"l{lid}"
    stem = f"layout_{lid}_{bev_tag}"
    fdir = out_dir / f"frames_{stem}"
    fdir.mkdir(parents=True, exist_ok=True)
    for old in fdir.glob("*.jpg"):
        old.unlink()

    sim_step_idx = 0
    saved_idx = 0
    saved_phases: list[str] = []
    last_action = None

    def record_frame(current_obs) -> None:
        nonlocal saved_idx
        h = ep.history
        default_phase = "start_hold" if task_name == "g1d_place_beverage" else "init"
        phase = ep.state.get("phase", default_phase)
        if ep.table_monitor.worst_step >= 0:
            tbl_mm = ep.table_monitor.min_clearance_m * 1000.0
        else:
            tbl_mm = ep.table_monitor.sample(0, phase, record=False) * 1000.0
        ch_str = ""
        if getattr(ep, "chair_monitor", None) is not None and ep.chair_monitor.active:
            if ep.chair_monitor.worst_step >= 0:
                ch_mm = ep.chair_monitor.min_clearance_m * 1000.0
            else:
                ch_mm = ep.chair_monitor.sample(0, phase, record=False) * 1000.0
            ch_str = f" ch={ch_mm:+.1f}mm"
        wy_max = max((abs(v) for v in h.get("waist_yaw_deg", [])), default=0.0)
        if task_name == "g1d_pick_beverage_row":
            dz = h["target_dz"][-1] if h["target_dz"] else 0.0
            tilt = h["target_tilt"][-1] if h["target_tilt"] else 0.0
            oxy_mm = (max(h["max_other_xy"]) * 1000.0) if h["max_other_xy"] else 0.0
            otilt = max(h["max_other_tilt"]) if h["max_other_tilt"] else 0.0
            pf = h["pick_contact_n"][-1] if h["pick_contact_n"] else 0.0
            bf = h["body_contact_n"][-1] if h["body_contact_n"] else 0.0
            if ep.hh_monitor.worst_step >= 0:
                hh_mm = ep.hh_monitor.min_clearance_m * 1000.0
            else:
                hh_mm = ep.hh_monitor.sample(0, phase, record=False) * 1000.0
            hud1 = (
                f"T4 L{lid} [{bev_tag} {ep.target_mass_kg * 1000:.0f}g] | "
                f"s={sim_step_idx:04d} ({sim_step_idx / 30:.1f}s) | {phase} | "
                f"dz={dz:+.3f}m t={tilt:4.1f}d | oth={oxy_mm:3.1f}mm/{otilt:3.1f}d | "
                f"F=({pf:3.1f},{bf:3.1f})N | yaw={wy_max:3.2f}d | tbl={tbl_mm:+.1f} hh={hh_mm:+.1f}{ch_str}"
            )
        else:
            if h["drink_dz"]:
                dz = h["drink_dz"][-1]
                tilt = h["drink_tilt"][-1]
            else:
                dp0, dq0 = ep.lm.get_instance_pose(0, label=ep.target_label)
                dp0, dq0 = sd.as_np(dp0), sd.as_np(dq0)
                dz = float(dp0[2] - ep.drink_table_z)
                tilt = float(np.degrees(np.arccos(np.clip(sd.from_wxyz(dq0).as_matrix()[2, 2], -1.0, 1.0))))
            hud1 = (
                f"T5-PlaceBev L{lid} [{bev_tag} {ep.target_mass_kg * 1000:.0f}g] | "
                f"s={sim_step_idx:04d} ({sim_step_idx / 30:.1f}s) | {phase} | "
                f"dz={dz:+.3f}m tilt={tilt:4.1f}d | yaw={wy_max:3.2f}d | tblClr={tbl_mm:+.1f}mm{ch_str}"
            )
        hud2 = f"Cmd: {ep.instruction}"
        comp = compose_frame(current_obs, hud1, hud2, scale=img_scale)
        Image.fromarray(comp).save(fdir / f"f_{saved_idx:05d}.jpg", quality=jpg_quality)
        saved_phases.append(str(phase))
        saved_idx += 1

    obs = TASK_ENV.get_obs()
    record_frame(obs)
    tail = int(cfg.get("tail", plugin.TAIL))
    last_rendered_step = 0
    for action in itertools.chain(ep.actions(), itertools.repeat(None, tail)):
        if action is None and last_action is None:
            break
        action = last_action = action if action is not None else last_action
        TASK_ENV.take_action(action)
        ep.step()
        sim_step_idx += 1
        if sim_step_idx % render_stride == 0:
            obs = TASK_ENV.get_obs()
            record_frame(obs)
            last_rendered_step = sim_step_idx
        if sim_step_idx >= plugin.STEP_LIM:
            break
    if last_rendered_step != sim_step_idx:
        obs = TASK_ENV.get_obs()
        record_frame(obs)

    priv = ep.privileged()
    summary = ep.summary() if hasattr(ep, "summary") else dict(priv)
    frames_n = int(priv.get("frames", 0))
    quality = {"frames": frames_n, **{k: v for k, v in summary.items() if k != "frames"}}
    audit_err = None
    audit_metrics = {}
    try:
        audit_metrics = plugin.audit(priv, quality)
        accepted = True
    except AssertionError as exc:
        audit_err = str(exc)
        accepted = False

    fps = 30.0 / render_stride
    mp4 = out_dir / f"{stem}_sidebyside.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            f"{fps:.4f}",
            "-i",
            str(fdir / "f_%05d.jpg"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "22" if fast else "20",
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        check=True,
    )
    sheet = out_dir / f"{stem}_keyframes.png"
    save_contact_sheet(fdir, saved_idx, sheet)
    closeup_path = None
    if task_name == "g1d_pick_beverage_row":
        closeup = out_dir / f"{stem}_handoff_closeup.png"
        save_handoff_closeup(fdir, saved_phases, closeup)
        if closeup.exists():
            closeup_path = str(closeup)

    wall_s = max(time.time() - t0, 1e-3)
    metrics = _json_safe(
        {
            "task": plugin.TASK,
            "layout_id": lid,
            "target_beverage": bev_tag,
            "instruction": ep.instruction,
            "seed": int(cfg["seed"]),
            "fast_preview": fast,
            "render_stride": render_stride,
            "sim_steps": sim_step_idx,
            "rendered_frames": saved_idx,
            "wall_s": round(wall_s, 1),
            "steps_per_sec": round(sim_step_idx / wall_s, 2),
            "accepted": accepted,
            "audit_error": audit_err,
            "audit": audit_metrics,
            "summary": {"frames": frames_n, **summary},
            "video": str(mp4),
            "keyframes": str(sheet),
            "handoff_closeup": closeup_path,
        }
    )
    (out_dir / f"{stem}_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    metrics_line = json.dumps(metrics, ensure_ascii=False, allow_nan=False)
    print(f"[render_beverage_row] {task_name} {stem}: {metrics_line}", flush=True)

    if not TASK_ENV.end_flag[0]:
        TASK_ENV.success[0] = bool(accepted)
        TASK_ENV.end_flag[0] = True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--task",
        choices=tuple(PLUGINS.keys()),
        default="g1d_pick_beverage_row",
        help="Task to run & render (Task 4 pick or Task 5 place)",
    )
    p.add_argument(
        "--scene",
        choices=("shenzhen_lab", "round_lounge_table"),
        default="shenzhen_lab",
        help="Scene profile (shenzhen_lab or round_lounge_table)",
    )
    p.add_argument(
        "--env-cfg",
        default=None,
        help="Env config (auto-selected from --scene and --fast if omitted)",
    )
    p.add_argument("--seed", type=int, default=8400)
    p.add_argument("--layout-ids", default="0,1,2")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tail", type=int, default=None)
    p.add_argument("--fast", action="store_true", help="Plan B fast preview (240 Hz sim, 0.6x dual-cam, stride=2)")
    p.add_argument("--render-stride", type=int, default=None)
    p.add_argument("--refraction-bounces", type=int, default=None)
    p.add_argument("--img-scale", type=float, default=None)
    p.add_argument("--pt-spp", type=int, default=0)
    args, remaining = p.parse_known_args()

    plugin = PLUGINS[args.task]
    if args.env_cfg is not None:
        env_cfg = args.env_cfg
    elif args.scene == "round_lounge_table":
        if args.task == "g1d_place_beverage":
            env_cfg = "g1d_sharpa_wave_w01_se" if args.fast else "g1d_sharpa_wave_w01_se"
        else:
            env_cfg = "g1d_sharpa_wave_w01_se" if args.fast else "g1d_sharpa_wave_w01_se"
    else:
        env_cfg = (
            "g1d_shenzhen_lab_sharpa_w01_se_beverage_wb_fast"
            if args.fast
            else "g1d_shenzhen_lab_sharpa_w01_se_beverage_wb"
        )
    tail = plugin.TAIL if args.tail is None else args.tail
    render_stride = args.render_stride if args.render_stride is not None else (2 if args.fast else 1)
    refraction_bounces = args.refraction_bounces if args.refraction_bounces is not None else (4 if args.fast else 12)
    img_scale = args.img_scale if args.img_scale is not None else 1.0

    wanted = [int(i) for i in args.layout_ids.split(",") if i.strip()]
    os.environ[CFG_ENV] = json.dumps(
        dict(
            task=args.task,
            out=str(args.out.resolve()),
            seed=args.seed,
            tail=tail,
            fast=bool(args.fast),
            render_stride=int(render_stride),
            refraction_bounces=int(refraction_bounces),
            img_scale=float(img_scale),
            pt_spp=args.pt_spp,
        )
    )
    os.environ.setdefault("OFW_NO_VIDEO", "1")
    os.environ["EVAL_NUM"] = str(len(wanted))

    sys.argv = [
        sys.argv[0],
        "--env_cfg_type",
        env_cfg,
        "--task_name",
        plugin.TASK,
        "--seed",
        str(args.seed),
        "--layout_ids",
        ",".join(map(str, wanted)),
        "--allow_train_layouts",
        *remaining,
    ]
    sd.main(policy_module="scripts.dexhands.render_beverage_row")


if __name__ == "__main__":
    main()
