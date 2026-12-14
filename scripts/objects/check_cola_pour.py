"""Pour check of the cola with its foam (Real2Sim/Fluid/cola) with RoboDojo's own object loaders.

A kinematic bottle (RigidObject, default the 550 ml Real2Sim/Clutter/plastic_bottle/00000 with its cap removed) holding
the cola (FluidObject, upgraded by env.cola.liquid) tilts about its shoulder over a glass cup (80 x 100 mm);
env.cola.stream draws the stream and the cola at rest with the asset's looks, env.cola.foam adds the foam.
Writes metrics.json (where the cola ends up, the foam, the liquid balance, timings), stills and a whole-scene video
under --out. --no-foam pours the cola alone; --no-upgrade loads it through the platform alone (no foam, its drawing).

PYTHONPATH=. python scripts/objects/check_cola_pour.py --device cpu [--cola-dir DIR] [--vessel-dir DIR] [--out DIR]
The CPU state pipeline allows particle USD readback; PBD physics still requires a GPU. A full pour (10.5 s) takes
about 15-25 min on an RTX 5090; --t-end stops earlier (quick look).
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cola-dir", default="Assets/Object/Real2Sim/Fluid/cola/00000")
parser.add_argument("--vessel-dir", default="Assets/Object/Real2Sim/Clutter/plastic_bottle/00000")
parser.add_argument("--assets-root", default=None, help="the Assets/ directory $Robodojo_ASSETS stands for "
                    "(default: the one --cola-dir is in)")  # fmt: skip
parser.add_argument(
    "--open-prims",
    nargs="*",
    default=["visual/cap", "collision/hull_90"],
    help="vessel prims deactivated so that it pours (the bottle's cap: its mesh and its collision hull)",
)
parser.add_argument(
    "--pivot",
    type=float,
    nargs=3,
    default=[0.0, 0.0, 0.0558],
    help="tilt axis point in the vessel's frame (m): the bottle's shoulder",
)
parser.add_argument("--pivot-at", type=float, nargs=3, default=[-0.054, 0.0, 0.19], help="where the pivot is (m)")
parser.add_argument(
    "--cola-at",
    type=float,
    nargs=3,
    default=[0.0, 0.0, -0.0414],
    help="centre of the cola's volume in the vessel's frame (m): standing on the bottle's floor",
)
parser.add_argument("--cup-at", type=float, nargs=2, default=[0.03, 0.0])
parser.add_argument("--tilt-deg", type=float, default=115.0)
parser.add_argument("--settle", type=float, default=0.8)
parser.add_argument("--ramp", type=float, default=4.0)
parser.add_argument("--hold", type=float, default=4.0)
parser.add_argument("--tail", type=float, default=0.7, help="time after the bottle is upright again (s)")
parser.add_argument("--t-end", type=float, default=0.0, help="stop at this time (s); 0: the whole pour")
parser.add_argument("--stills", default="2,3,4,5,6,7,8,9,10.4", help="times (s) of PNG stills")
parser.add_argument("--res", default="1440x1080")
parser.add_argument("--no-foam", action="store_true")
parser.add_argument("--no-upgrade", action="store_true")
parser.add_argument("--out", default="output/cola_pour")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
if args.device != "cpu":
    parser.error("Use --device cpu for particle USD readback; PBD physics still runs on the GPU.")
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import carb  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from isaacsim.replicator.behavior.utils.scene_utils import create_mdl_material  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
import numpy as np  # noqa: E402
from omni.physx import get_physx_interface  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt  # noqa: E402
import torch  # noqa: E402

from env.cola import liquid as cola_liquid  # noqa: E402
from env.cola.foam import ColaFoam  # noqa: E402
from env.cola.recipe import recipe  # noqa: E402
from env.cola.stream import ColaStreamRenderer  # noqa: E402
from env.scene_manager.objects.fluid import FluidObject  # noqa: E402
from env.scene_manager.objects.rigid import RigidObject  # noqa: E402

GPU_OVERRIDE = get_physx_interface().get_overwrite_gpu_setting()
CUP_R, CUP_T, CUP_H = 0.04, 0.004, 0.10


def thick_cup(r, t, h, tb, n=64, rings=20):
    """Closed thick-walled cup surface (outward normals): outer wall, outer bottom, inner bottom, inner wall, rim."""
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    pts, tris = [], []

    def add_ring(rr, z):
        pts.extend([[rr * math.cos(a), rr * math.sin(a), z] for a in th])
        return len(pts) - n

    def band(a0, b0, flip=False):
        for j in range(n):
            j1 = (j + 1) % n
            t1, t2 = [a0 + j, a0 + j1, b0 + j], [a0 + j1, b0 + j1, b0 + j]
            tris.extend([t1[::-1], t2[::-1]] if flip else [t1, t2])

    outer = [add_ring(r, h * i / rings) for i in range(rings + 1)]
    for i in range(rings):
        band(outer[i], outer[i + 1])
    inner = [add_ring(r - t, tb + (h - tb) * i / rings) for i in range(rings + 1)]
    for i in range(rings):
        band(inner[i], inner[i + 1], flip=True)
    band(inner[-1], outer[-1])
    c0 = len(pts)
    pts.append([0.0, 0.0, 0.0])
    c1 = len(pts)
    pts.append([0.0, 0.0, tb])
    bo = add_ring(r - t, 0.0)
    for j in range(n):
        j1 = (j + 1) % n
        tris += [[outer[0] + j, bo + j, outer[0] + j1], [outer[0] + j1, bo + j, bo + j1], [c0, bo + j1, bo + j]]
        tris += [[c1, inner[0] + j, inner[0] + j1]]
    for j in range(n):
        j1 = (j + 1) % n
        tris += [[bo + j, inner[0] + j1, bo + j1], [bo + j, inner[0] + j, inner[0] + j1]]
    return np.array(pts), np.array(tris)


def rot_y(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])  # column-vector: tilts +x down for theta > 0


def tilt(t):
    t1, t2 = args.settle + args.ramp, args.settle + args.ramp + args.hold
    ease = lambda u: 0.5 - 0.5 * math.cos(math.pi * min(max(u, 0.0), 1.0))  # noqa: E731
    full = math.radians(args.tilt_deg)
    if t < args.settle:
        return 0.0
    if t < t1:
        return full * ease((t - args.settle) / args.ramp)
    if t < t2:
        return full
    return full * (1 - ease((t - t2) / 1.0))


def setter(attr, vec):
    """attr.Set(vec) in the attribute's own precision (xform ops may be float or double)."""
    name = str(attr.GetTypeName())
    if name.startswith("quat"):
        Q = Gf.Quatd if name == "quatd" else Gf.Quatf
        V = Gf.Vec3d if name == "quatd" else Gf.Vec3f
        attr.Set(Q(float(vec[0]), V(*map(float, vec[1:]))))
    else:
        attr.Set((Gf.Vec3d if name == "double3" else Gf.Vec3f)(*map(float, vec)))


def main():
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cola_dir, vessel_dir = Path(args.cola_dir).resolve(), Path(args.vessel_dir).resolve()
    asset_root = Path(args.assets_root).resolve() if args.assets_root else cola_dir.parents[4]
    cfg = json.loads((cola_dir / "metadata.json").read_text())
    resolve = lambda p: p.replace("$Robodojo_ASSETS", str(asset_root))  # noqa: E731
    cfg["visual"]["visual_mdl_path"] = resolve(cfg["visual"]["visual_mdl_path"])
    rc = recipe(cfg)
    vmeta = json.loads((vessel_dir / "metadata.json").read_text())
    box = np.array(vmeta["geometry"]["aligned_bbox"]["vertices"], float)
    dt = float(rc["liquid"]["physics_dt"])
    every = int(rc["foam"]["update_every"])
    pivot_l, pivot_w = np.array(args.pivot), np.array(args.pivot_at)
    cup_c = np.array(args.cup_at)

    carb.settings.get_settings().set_float("/rtx/translucency/worldEps", 0.0)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=dt, device=args.device, use_fabric=False,
        render=sim_utils.RenderCfg(enable_translucency=True, enable_reflections=True,
                                   enable_global_illumination=True, rendering_mode="quality")))  # fmt: skip
    stage = get_current_stage()
    scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(sim.cfg.physics_prim_path))
    scene.CreateEnableGPUDynamicsAttr().Set(True)
    scene.CreateGpuMaxParticleContactsAttr().Set(1 << 22)
    get_physx_interface().overwrite_gpu_setting(1)
    settings = carb.settings.get_settings()
    settings.set_int("/rtx/translucency/maxRefractionBounces", 12)
    settings.set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)
    table = sim_utils.CuboidCfg(
        size=(1.2, 1.0, 0.02),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.5, 0.38)),
    )
    table.func("/World/table", table, translation=(0, 0, -0.01))
    sim_utils.DomeLightCfg(intensity=1000).func("/World/dome", sim_utils.DomeLightCfg(intensity=1000))
    sun = sim_utils.DistantLightCfg(intensity=2500)
    sun.func("/World/sun", sun, orientation=(0.92, 0.2, 0.3, 0.1))

    create_mdl_material("OmniGlass.mdl", "OmniGlass", "/World/Looks/cup_glass")
    cp, ct = thick_cup(CUP_R, CUP_T, CUP_H, CUP_T)
    cup = UsdGeom.Mesh.Define(stage, "/World/cup")
    cup.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((cp + [cup_c[0], cup_c[1], 0]).astype(np.float32)))
    cup.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(ct)))
    cup.CreateFaceVertexIndicesAttr(Vt.IntArray(ct.reshape(-1).tolist()))
    UsdPhysics.CollisionAPI.Apply(cup.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(cup.GetPrim()).CreateApproximationAttr("none")
    UsdShade.MaterialBindingAPI.Apply(cup.GetPrim()).Bind(
        UsdShade.Material(stage.GetPrimAtPath("/World/Looks/cup_glass"))
    )

    root = "/World/envs/env_0"
    vpath = f"{root}/Clutter/plastic_bottle/plastic_bottle_0_0"
    RigidObject(prim_path=vpath, usd_path=str(vessel_dir / "object.usdz"),
                inst_config={"physics": {"mass": vmeta["physics"]["mass"]}}, env_origin=[0, 0, 0],
                default_pos=pivot_w - pivot_l, default_ori=(1, 0, 0, 0), scale=(1, 1, 1))  # fmt: skip
    vprim = stage.GetPrimAtPath(vpath)
    UsdPhysics.RigidBodyAPI(vprim).CreateKinematicEnabledAttr().Set(True)
    for p in args.open_prims:
        assert stage.GetPrimAtPath(f"{vpath}/{p}"), f"no vessel prim {p}"
        stage.GetPrimAtPath(f"{vpath}/{p}").SetActive(False)
    translate, orient = vprim.GetAttribute("xformOp:translate"), vprim.GetAttribute("xformOp:orient")
    fluid = FluidObject(prim_path=f"{root}/Fluid/cola/cola_0_0", usd_path=str(cola_dir / "object.usdz"),
                        inst_config=copy.deepcopy(cfg), env_origin=torch.zeros(3),
                        default_pos=pivot_w - pivot_l + np.array(args.cola_at), default_ori=(1, 0, 0, 0))  # fmt: skip
    fluid.particle_system.CreateSimulationOwnerRel().SetTargets([sim.cfg.physics_prim_path])
    summary = None if args.no_upgrade else cola_liquid.upgrade(fluid, cfg)
    count = len(fluid.init_particle_positions)

    renderer = foam = None
    if summary:
        mats = {}
        for key in ("stream", "bulk", "foam"):
            mdl = resolve(rc["look"][key]["mdl"])
            mats[key] = f"/World/Looks/cola_{key}"
            create_mdl_material(mdl, Path(mdl).stem, mats[key])
        receiver = {"center": cup_c, "r_in": CUP_R - CUP_T, "z_bottom": CUP_T, "z_rim": CUP_H}
        renderer = ColaStreamRenderer(
            stage,
            fluid,
            vpath,
            (box.min(0), box.max(0)),
            receiver,
            mats["stream"],
            mats["bulk"],
            dt,
            every=every,
            particle_volume=summary["particle_volume_m3"],
        )
        if not args.no_foam:
            foam = ColaFoam(stage, fluid, dict(receiver, r_out=CUP_R), rc, material_path=mats["foam"])

    w, h = (int(v) for v in args.res.split("x"))
    camera = Camera(prim_path="/World/cam", resolution=(w, h))
    mid = (pivot_w[0] + cup_c[0]) / 2
    set_camera_view((mid, -0.62, 0.19), (mid, 0.0, 0.17), camera_prim_path=camera.prim_path)
    UsdGeom.Camera(stage.GetPrimAtPath("/World/cam")).GetFocalLengthAttr().Set(20.0)
    sim.reset()
    settings.set_bool("/physics/suppressReadback", False)
    assert sim.get_physics_context().is_gpu_dynamics_enabled(), "PBD requires GPU dynamics"
    fluid.initialize()
    camera.initialize()
    camera.set_clipping_range(0.01, 20)

    T = args.settle + args.ramp + args.hold + 1.0 + args.tail
    T = min(T, args.t_end) if args.t_end > 0 else T
    n = round(T / dt)
    draw_every = round(0.02 / dt)
    stills = {round(float(s) / dt / draw_every) * draw_every for s in args.stills.split(",") if s}
    frame, usd_on, t0 = 0, None, time.time()
    for i in range(1, n + 1):
        th = tilt(i * dt)
        setter(translate, pivot_w - rot_y(th) @ pivot_l)
        setter(orient, (math.cos(th / 2), 0.0, math.sin(th / 2), 0.0))
        # PhysX -> USD particle writeback (positions, velocities, isosurfaces) only on the steps that are read
        need = renderer is None or i % every == 0 or i % draw_every == 0 or i == n
        if need != usd_on:
            for key in ("/physics/updateToUsd", "/physics/updateParticlesToUsd", "/physics/updateVelocitiesToUsd"):
                settings.set_bool(key, need)
            usd_on = need
        sim.step(render=False)
        draw = i % draw_every == 0
        if renderer is not None:
            renderer.step(i, draw)
        if foam is not None and i % every == 0:
            row = foam.update(i * dt, renderer.prev[0], probe=renderer.probe)
            if foam.resize is not None:
                renderer.resized(*foam.resize)
            if i % (every * 100) == 0:
                print("F", json.dumps(row), flush=True)
        if draw:
            if foam is not None:
                foam.update_visuals()
            sim.render()
            rgba = camera.get_rgba()
            rgba = rgba.cpu().numpy() if hasattr(rgba, "cpu") else np.asarray(rgba)
            if rgba.ndim == 3 and rgba.size:
                img = Image.fromarray(rgba[..., :3].astype(np.uint8))
                img.save(out / "frames" / f"f_{frame:05d}.jpg", quality=92)
                frame += 1
                if i in stills:
                    img.save(out / f"still_{i * dt:.1f}s.png")
    wall = time.time() - t0

    get_physx_interface().update_transformations(False, True)
    P = np.asarray(fluid.get_particle_positions()[0], float)
    M = np.array(UsdGeom.Xformable(fluid.point_instancer.GetPrim()).ComputeLocalToWorldTransform(0))
    P = P @ M[:3, :3] + M[3, :3]
    rel = P[:, :2] - cup_c
    in_cup = (np.hypot(rel[:, 0], rel[:, 1]) < CUP_R) & (P[:, 2] < CUP_H + 0.003)
    Mv = np.array(UsdGeom.Xformable(vprim).ComputeLocalToWorldTransform(0), float)
    loc = (P - Mv[3, :3]) @ np.linalg.inv(Mv[:3, :3])
    in_vessel = np.all((loc >= box.min(0) - 0.002) & (loc <= box.max(0) + 0.002), axis=1)
    on_table = ~in_cup & ~in_vessel & (P[:, 2] < 0.012)
    foam_rep = foam.report() if foam is not None else None
    report = {
        "cola": str(cola_dir), "vessel": str(vessel_dir), "upgraded": summary, "particles_start": count,
        "particles_end": int(len(P)), "dt": dt, "sim_s": round(T, 3), "wall_s": round(wall, 1), "frames": frame,
        "cup_centre": cup_c.round(4).tolist(), "in_cup": round(float(in_cup.mean()), 3),
        "in_vessel": round(float(in_vessel.mean()), 3), "on_table": round(float(on_table.mean()), 3),
        "finite": bool(np.isfinite(P).all()), "foam": foam_rep,
        "renderer": None if renderer is None else {k: round(v, 3) for k, v in renderer.stats.items()},
    }  # fmt: skip
    if foam is not None:
        (out / "foam_metrics.json").write_text(json.dumps(foam.rows) + "\n")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "50", "-i", str(out / "frames" / "f_%05d.jpg"),
                    "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "pour.mp4")],
                   check=False)  # fmt: skip
    if (out / "pour.mp4").exists():
        shutil.rmtree(out / "frames", ignore_errors=True)
    ok = report["finite"] and (args.t_end > 0 or report["in_cup"] > 0.5)
    if foam_rep is not None:
        ok = ok and foam_rep["spawned"] > 0 and foam_rep["cons_err_max_ml"] < 1.0
    return not ok


try:
    failed = main()
except Exception:
    traceback.print_exc()
    failed = True
finally:
    get_physx_interface().overwrite_gpu_setting(GPU_OVERRIDE)
sys.stdout.flush()
sys.stderr.flush()
os._exit(1 if failed else 0)
