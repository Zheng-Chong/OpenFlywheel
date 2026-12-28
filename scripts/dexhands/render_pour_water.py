#!/usr/bin/env python3
"""Run and render G1-D Sharpa Wave W01 SE water task videos (`cam_head` + `cam_third`):
- Task 1 (`g1d_pour_water_bottle_cup`): bimanual bottle-to-cup pour (~70% / 7 分满) + place bottle + stand holding cup
- Task 2 (`g1d_place_water_cup`): clean-tabletop placement of the ~70%-filled cup from Task 1's final standing posture

Supports `--fast` coarse preview mode (`--render-stride 2`, `--refraction-bounces 4`, coarser PBD isosurface) for
rapid ~2-4 minute turnaround to inspect motion patterns before doing full-precision rendering.

Usage (inside ofw-sim on 5090):
    PYTHONPATH=.:XPolicyLab python -u scripts/dexhands/render_pour_water.py \
        --task g1d_pour_water_bottle_cup --env-cfg g1d_shenzhen_lab_sharpa_w01_se_water_wb \
        --seed 8100 --layout-ids 0 --out /shared/tmp/$USER/pour-water/round2_fast --fast \
        --device cuda:0 --device_id 0
"""

from __future__ import annotations

import argparse
import itertools
import json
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
    g1d_place_water_cup_sharpa as place_plugin,
    g1d_pour_water_bottle_cup_sharpa as pour_plugin,
)
from scripts.g1d import scripted_demo as sd  # noqa: E402

CFG_ENV = "OFW_POUR_WATER_RENDER_CFG"

PLUGINS = {
    "g1d_pour_water_bottle_cup": pour_plugin,
    "g1d_place_water_cup": place_plugin,
}


def configure_rtx(refraction_bounces: int, pt_spp: int, fast: bool = False) -> None:
    import carb

    settings = carb.settings.get_settings()
    settings.set_float("/rtx/translucency/worldEps", 0.0)
    settings.set_int("/rtx/translucency/maxRefractionBounces", int(refraction_bounces))
    settings.set_bool("/rtx/translucency/enabled", True)
    settings.set_bool("/rtx/reflections/enabled", not fast)
    if fast:
        settings.set_int("/rtx/reflections/maxRoughness", 0)
        settings.set_bool("/rtx/indirectDiffuse/enabled", False)
        settings.set_bool("/rtx/ambientOcclusion/enabled", False)
    if pt_spp > 0:
        for k, v in {
            "/rtx/rendermode": "PathTracing",
            "/rtx/pathtracing/spp": pt_spp,
            "/rtx/pathtracing/totalSpp": pt_spp,
            "/rtx/pathtracing/maxBounces": 6,
            "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 12,
            "/rtx/pathtracing/optixDenoiser/enabled": True,
        }.items():
            settings.set(k, v)


def tune_fluid_isosurface(env, *, fast: bool = False) -> None:
    """Apply PBD isosurface (full mode) or lightweight visible blue particle spheres (Plan B fast preview)."""
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdShade

    lm = env.scene_manager.layout_manager
    fluid = lm.get_scene_object(0, lm.get_instance_name(0, "water"))
    w = (fluid.instance_config.get("physics") or {}).get("water") or {}
    ps_cfg = (fluid.instance_config.get("physics") or {}).get("particle_system") or {}
    ps = fluid.particle_system.GetPrim()
    iso_cfg = w.get("isosurface") or {}
    if not fast and iso_cfg and ps_cfg.get("isosurface", True):
        iso = PhysxSchema.PhysxParticleIsosurfaceAPI.Apply(ps)
        iso.CreateIsosurfaceEnabledAttr(True)
        iso.CreateMaxVerticesAttr(int(iso_cfg.get("max_vertices", 1024 * 1024)))
        iso.CreateMaxTrianglesAttr(int(iso_cfg.get("max_triangles", 2 * 1024 * 1024)))
        iso.CreateMaxSubgridsAttr(int(iso_cfg.get("max_subgrids", 4 * 1024)))
        iso.CreateGridSpacingAttr(float(iso_cfg["grid_spacing"]))
        iso.CreateSurfaceDistanceAttr(float(iso_cfg["surface_distance"]))
        iso.CreateGridFilteringPassesAttr(str(iso_cfg.get("filtering_passes", "GSRS")))
        iso.CreateGridSmoothingRadiusAttr(float(iso_cfg["smoothing_radius"]))
        iso.CreateNumMeshSmoothingPassesAttr(int(iso_cfg.get("mesh_smoothing_passes", 2)))
        iso.CreateNumMeshNormalSmoothingPassesAttr(int(iso_cfg.get("normal_smoothing_passes", 2)))
    elif fast:
        # Plan B fast preview: ensure particlePrototype0 spheres are visible with a clean translucent sky-blue
        # UsdPreviewSurface (no expensive marching-cubes mesh rebuild or multi-bounce MDL refraction!).
        stage = fluid.stage
        proto_path = getattr(fluid, "particle_prototype_path", None)
        if proto_path is not None:
            proto_prim = stage.GetPrimAtPath(proto_path)
            if proto_prim and proto_prim.IsValid():
                sphere = UsdGeom.Sphere(proto_prim)
                fro = float(ps_cfg.get("fluid_rest_offset", 0.0024))
                sphere.CreateRadiusAttr().Set(fro * 1.15)
                UsdGeom.Imageable(proto_prim).MakeVisible()
                proto_prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
                mat_path = f"{fluid.prim_path}/Looks/fast_water_blue"
                mat = UsdShade.Material.Define(stage, mat_path)
                shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.58, 0.92))
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25)
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.85)
                mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(proto_prim).Bind(mat)
    ani_cfg = w.get("anisotropy") or {}
    if not fast and ani_cfg:
        ani = PhysxSchema.PhysxParticleAnisotropyAPI.Apply(ps)
        ani.CreateParticleAnisotropyEnabledAttr(True)
        ani.CreateScaleAttr(float(ani_cfg.get("scale", 4.0)))
        ani.CreateMinAttr(float(ani_cfg.get("min", 0.8)))
        ani.CreateMaxAttr(float(ani_cfg.get("max", 2.0)))
    sm_cfg = w.get("smoothing") or {}
    if not fast and sm_cfg:
        sm = PhysxSchema.PhysxParticleSmoothingAPI.Apply(ps)
        sm.CreateParticleSmoothingEnabledAttr(True)
        sm.CreateStrengthAttr(float(sm_cfg.get("strength", 0.35)))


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


def compose_frame(obs: dict, hud_text: str, *, scale: float = 1.0) -> np.ndarray:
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
    bar_h = 34
    out = np.zeros((canvas.shape[0] + bar_h, canvas.shape[1], 3), dtype=np.uint8)
    out[:bar_h] = (24, 28, 36)
    out[bar_h:] = canvas
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    draw.text((12, 9), hud_text, fill=(240, 244, 248))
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


def eval_one_episode(TASK_ENV, model_client):
    cfg = json.loads(os.environ[CFG_ENV])
    task_name = cfg.get("task", "g1d_pour_water_bottle_cup")
    plugin = PLUGINS[task_name]
    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    lid = int(TASK_ENV.current_env_seed_map[0])
    fast = bool(cfg.get("fast", False))
    render_stride = max(1, int(cfg.get("render_stride", 2 if fast else 1)))
    img_scale = float(cfg.get("img_scale", 0.75 if fast else 1.0))
    jpg_quality = 82 if fast else 90
    t0 = time.time()

    TASK_ENV.end_on_success = False
    configure_rtx(cfg.get("refraction_bounces", 2 if fast else 16), cfg.get("pt_spp", 0), fast=fast)
    tune_fluid_isosurface(TASK_ENV, fast=fast)

    fdir = out_dir / f"frames_{lid}"
    fdir.mkdir(parents=True, exist_ok=True)
    for old in fdir.glob("*.jpg"):
        old.unlink()

    # For Task 2, Episode.__init__ establishes the exact standing cup hold (non-rendered) BEFORE Frame 0!
    ep = plugin.Episode(TASK_ENV)
    sim_step_idx = 0
    saved_idx = 0
    last_action = None

    def record_frame(current_obs) -> None:
        nonlocal saved_idx
        in_c = (
            ep.history["in_cup"][-1]
            if ep.history["in_cup"]
            else (0.0 if task_name == "g1d_pour_water_bottle_cup" else 1.0)
        )
        sp = ep.history["spilled"][-1] if ep.history["spilled"] else 0.0
        ct = ep.history["cup_tilt"][-1] if ep.history["cup_tilt"] else 0.0
        cdz = ep.history["cup_dz"][-1] if ep.history["cup_dz"] else 0.0
        fill = ep.history["cup_fill_ratio"][-1] if ep.history.get("cup_fill_ratio") else 0.0
        wy = ep.history["waist_yaw_deg"][-1] if ep.history.get("waist_yaw_deg") else 0.0
        clr = ep.history["arm_hand_table_clearance_mm"][-1] if ep.history.get("arm_hand_table_clearance_mm") else None
        if clr is None:
            from scripts.dexhands import sharpa_table_clearance as stc

            clr = float(
                stc.measure_articulation_table_clearance(ep.art, ep.origin, table_z=ep.table_z)["min_clearance_mm"]
            )
        phase = ep.state.get("phase", "start_hold" if task_name == "g1d_place_water_cup" else "init")
        if task_name == "g1d_pour_water_bottle_cup":
            in_b = ep.history["in_bottle"][-1] if ep.history["in_bottle"] else 1.0
            bt = ep.history["bottle_tilt"][-1] if ep.history["bottle_tilt"] else 0.0
            hud = (
                f"T1-Pour L{lid} | s={sim_step_idx:04d} ({sim_step_idx / 30:.1f}s) | {phase} | "
                f"B={in_b * 100:4.1f}% C={in_c * 100:4.1f}% fill={fill * 100:3.0f}% spill={sp * 100:4.1f}% | "
                f"yaw={wy:+4.1f}d tilt B={bt:4.1f} C={ct:3.1f} | z={cdz:+.2f}m clr={clr:+.1f}mm"
            )
        else:
            hud = (
                f"T2-Place L{lid} | s={sim_step_idx:04d} ({sim_step_idx / 30:.1f}s) | {phase} | "
                f"C={in_c * 100:4.1f}% fill={fill * 100:3.0f}% spill={sp * 100:4.1f}% | "
                f"yaw={wy:+4.1f}d tilt={ct:3.1f}d | dz={cdz:+.3f}m clr={clr:+.1f}mm"
            )
        comp = compose_frame(current_obs, hud, scale=img_scale)
        Image.fromarray(comp).save(fdir / f"f_{saved_idx:05d}.jpg", quality=jpg_quality)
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
    quality = {"frames": len(ep.history["in_cup"])}
    audit_err = None
    audit_metrics = {}
    try:
        audit_metrics = plugin.audit(priv, quality)
        accepted = True
    except AssertionError as exc:
        audit_err = str(exc)
        accepted = False

    fps = 30.0 / render_stride
    mp4 = out_dir / f"layout_{lid}_sidebyside.mp4"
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
    sheet = out_dir / f"layout_{lid}_keyframes.png"
    save_contact_sheet(fdir, saved_idx, sheet)

    wall_s = max(time.time() - t0, 1e-3)
    metrics = {
        "task": task_name,
        "layout_id": lid,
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
        "summary": ep.summary(),
        "video": str(mp4),
        "keyframes": str(sheet),
        "max_in_cup": round(float(max(ep.history["in_cup"], default=0.0)), 4),
        "min_in_cup": round(float(min(ep.history["in_cup"], default=0.0)), 4),
        "max_spilled": round(float(max(ep.history["spilled"], default=0.0)), 4),
        "min_arm_hand_table_clearance_mm": round(
            float(min(ep.history.get("arm_hand_table_clearance_mm", []), default=999.0)), 2
        ),
    }
    if "in_bottle" in ep.history:
        metrics["min_in_bottle"] = round(float(min(ep.history["in_bottle"], default=1.0)), 4)
    (out_dir / f"layout_{lid}_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[render_pour_water] {task_name} layout {lid}: {json.dumps(metrics, ensure_ascii=False)}", flush=True)

    if not TASK_ENV.end_flag[0]:
        TASK_ENV.success[0] = bool(accepted)
        TASK_ENV.end_flag[0] = True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=tuple(PLUGINS.keys()), default="g1d_pour_water_bottle_cup")
    p.add_argument(
        "--env-cfg",
        default=None,
        help="Env config (default: g1d_shenzhen_lab_sharpa_w01_se_water_wb_fast with --fast, else full-precision)",
    )
    p.add_argument("--seed", type=int, default=8100)
    p.add_argument("--layout-ids", default="0")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tail", type=int, default=None)
    p.add_argument(
        "--fast",
        action="store_true",
        help="Plan B fast preview (300 Hz sim, no isosurface, 0.6x dual-cam, stride=3, bounces=2)",
    )
    p.add_argument("--render-stride", type=int, default=None, help="Render 1 frame every N control steps")
    p.add_argument("--refraction-bounces", type=int, default=None)
    p.add_argument("--img-scale", type=float, default=None)
    p.add_argument("--pt-spp", type=int, default=0)
    args, remaining = p.parse_known_args()

    plugin = PLUGINS[args.task]
    env_cfg = (
        args.env_cfg
        if args.env_cfg is not None
        else (
            "g1d_shenzhen_lab_sharpa_w01_se_water_wb_fast" if args.fast else "g1d_shenzhen_lab_sharpa_w01_se_water_wb"
        )
    )
    tail = plugin.TAIL if args.tail is None else args.tail
    render_stride = args.render_stride if args.render_stride is not None else (3 if args.fast else 1)
    refraction_bounces = args.refraction_bounces if args.refraction_bounces is not None else (2 if args.fast else 16)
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
        args.task,
        "--seed",
        str(args.seed),
        "--layout_ids",
        ",".join(map(str, wanted)),
        "--allow_train_layouts",
        *remaining,
    ]
    sd.main(policy_module="scripts.dexhands.render_pour_water")


if __name__ == "__main__":
    main()
