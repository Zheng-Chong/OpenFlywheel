"""Pour check of the pour-quality water (Real2Sim/Fluid/water) with RoboDojo's own object loaders.

A kinematic pitcher (RigidObject, default the clear Real2Sim/Rigid/water_pitcher/00001) holding the water (FluidObject,
upgraded by env.water.upgrade) tilts over a glass cup; env.water.stream draws the stream and the water at rest.
Writes metrics.json (where the water ends up, timings) and a whole-scene video under --out.
--no-upgrade loads the water through the platform alone (its defaults; particles drawn by the platform's isosurface).

PYTHONPATH=. python scripts/objects/check_water_pour.py --device cpu [--assets-root DIR] [--out output/water_pour]
The CPU state pipeline allows particle USD readback; PBD physics still requires a GPU.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--water-dir", default="Assets/Object/Real2Sim/Fluid/water/00000")
parser.add_argument("--vessel-dir", default="Assets/Object/Real2Sim/Rigid/water_pitcher/00001")
parser.add_argument(
    "--assets-root",
    default=None,
    help="the Assets/ directory $Robodojo_ASSETS stands for (default: the one --water-dir is in)",
)
parser.add_argument(
    "--spout",
    type=float,
    nargs=3,
    default=[0.0907, 0.0, 0.1113],
    help="spout lip in the vessel's frame (m): the cup goes under it at full tilt",
)
parser.add_argument(
    "--water-at",
    type=float,
    nargs=3,
    default=[0.026, 0.0, -0.068],
    help="centre of the water's volume in the vessel's frame (m)",
)
parser.add_argument(
    "--cup-dx",
    type=float,
    default=0.065,
    help="cup centre past the spout lip at full tilt (m): a "
    "wide mouth throws the water forward (metrics.json: landing)",
)
parser.add_argument("--tilt-deg", type=float, default=115.0)
parser.add_argument("--settle", type=float, default=0.8)
parser.add_argument("--ramp", type=float, default=5.0)
parser.add_argument("--hold", type=float, default=4.0)
parser.add_argument("--res", default="1920x1440")
parser.add_argument("--no-upgrade", action="store_true")
parser.add_argument("--out", default="output/water_pour")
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

from env.scene_manager.objects.fluid import FluidObject  # noqa: E402
from env.scene_manager.objects.rigid import RigidObject  # noqa: E402
from env.water import upgrade as water_upgrade  # noqa: E402
from env.water.stream import StreamRenderer  # noqa: E402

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


def main():
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    water_dir, vessel_dir = Path(args.water_dir).resolve(), Path(args.vessel_dir).resolve()
    asset_root = Path(args.assets_root).resolve() if args.assets_root else water_dir.parents[4]
    cfg = json.loads((water_dir / "metadata.json").read_text())
    cfg["visual"]["visual_mdl_path"] = cfg["visual"]["visual_mdl_path"].replace("$Robodojo_ASSETS", str(asset_root))
    vmeta = json.loads((vessel_dir / "metadata.json").read_text())
    box = np.array(vmeta["geometry"]["aligned_bbox"]["vertices"], float)
    vessel_bbox = (box.min(0), box.max(0))
    dt = float(cfg["physics"].get("water", {}).get("physics_dt", 0.0005))

    full = math.radians(args.tilt_deg)
    tip_rot = rot_y(full) @ np.array(args.spout)
    pivot = np.array([-0.06, 0.0, CUP_H + 0.06 - tip_rot[2]])
    cup_c = np.array([pivot[0] + tip_rot[0] + args.cup_dx, 0.0])

    carb.settings.get_settings().set_float("/rtx/translucency/worldEps", 0.0)
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=dt,
            device=args.device,
            use_fabric=False,
            render=sim_utils.RenderCfg(
                enable_translucency=True,
                enable_reflections=True,
                enable_global_illumination=True,
                rendering_mode="quality",
            ),
        )
    )
    stage = get_current_stage()
    PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(sim.cfg.physics_prim_path)).CreateEnableGPUDynamicsAttr().Set(True)
    get_physx_interface().overwrite_gpu_setting(1)
    carb.settings.get_settings().set_int("/rtx/translucency/maxRefractionBounces", 12)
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
    vpath = f"{root}/Rigid/water_pitcher/water_pitcher_0_0"
    RigidObject(
        prim_path=vpath,
        usd_path=str(vessel_dir / "object.usdz"),
        inst_config={"physics": {"mass": vmeta["physics"]["mass"]}},
        env_origin=[0, 0, 0],
        default_pos=pivot,
        default_ori=(1, 0, 0, 0),
        scale=(1, 1, 1),
    )
    UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(vpath)).CreateKinematicEnabledAttr().Set(True)
    orient = stage.GetPrimAtPath(vpath).GetAttribute("xformOp:orient")
    fluid = FluidObject(
        prim_path=f"{root}/Fluid/water/water_0_0",
        usd_path=str(water_dir / "object.usdz"),
        inst_config=copy.deepcopy(cfg),
        env_origin=torch.zeros(3),
        default_pos=pivot + np.array(args.water_at),
        default_ori=(1, 0, 0, 0),
    )
    fluid.particle_system.CreateSimulationOwnerRel().SetTargets([sim.cfg.physics_prim_path])
    summary = None if args.no_upgrade else water_upgrade.upgrade(fluid, cfg)
    count = len(fluid.init_particle_positions)

    renderer = None
    if summary:
        create_mdl_material(
            cfg["visual"]["visual_mdl_path"], Path(cfg["visual"]["visual_mdl_path"]).stem, "/World/Looks/water_render"
        )
        renderer = StreamRenderer(
            stage,
            fluid,
            vpath,
            vessel_bbox,
            dict(center=cup_c, r_in=CUP_R - CUP_T, z_bottom=CUP_T, z_rim=CUP_H),
            "/World/Looks/water_render",
            dt,
            every=round(0.01 / dt),
            particle_volume=summary["particle_volume_m3"],
            spacing=summary["spacing_m"],
        )

    w, h = (int(v) for v in args.res.split("x"))
    camera = Camera(prim_path="/World/cam", resolution=(w, h))
    mid = (pivot[0] + cup_c[0]) / 2
    set_camera_view((mid, -0.75, 0.22), (mid, 0.0, 0.19), camera_prim_path=camera.prim_path)
    UsdGeom.Camera(stage.GetPrimAtPath("/World/cam")).GetFocalLengthAttr().Set(20.0)
    sim.reset()
    carb.settings.get_settings().set_bool("/physics/suppressReadback", False)
    assert sim.get_physics_context().is_gpu_dynamics_enabled(), "PBD requires GPU dynamics"
    fluid.initialize()
    camera.initialize()
    camera.set_clipping_range(0.01, 20)

    T = args.settle + args.ramp + args.hold + 1.0 + 0.7
    n = round(T / dt)
    draw_every = round(0.02 / dt)
    frame, t0 = 0, time.time()
    for i in range(1, n + 1):
        th = tilt(i * dt)
        orient.Set(Gf.Quatf(math.cos(th / 2), Gf.Vec3f(0.0, math.sin(th / 2), 0.0)))
        sim.step(render=False)
        draw = i % draw_every == 0
        if renderer is not None:
            renderer.step(i, draw)
        if draw:
            sim.render()
            rgba = camera.get_rgba()
            rgba = rgba.cpu().numpy() if hasattr(rgba, "cpu") else np.asarray(rgba)
            if rgba.ndim == 3 and rgba.size:
                Image.fromarray(rgba[..., :3].astype(np.uint8)).save(out / "frames" / f"f_{frame:05d}.png")
                frame += 1
    wall = time.time() - t0

    get_physx_interface().update_transformations(False, True)
    P = np.asarray(fluid.get_particle_positions()[0], float)
    M = np.array(UsdGeom.Xformable(fluid.point_instancer.GetPrim()).ComputeLocalToWorldTransform(0))
    P = P @ M[:3, :3] + M[3, :3]
    rel = P[:, :2] - cup_c
    in_cup = (np.hypot(rel[:, 0], rel[:, 1]) < CUP_R) & (P[:, 2] < CUP_H + 0.003)
    table = ~in_cup & (P[:, 2] < 0.01)
    report = {
        "water": str(water_dir),
        "vessel": str(vessel_dir),
        "upgraded": summary,
        "particles": count,
        "dt": dt,
        "sim_s": T,
        "wall_s": round(wall, 1),
        "frames": frame,
        "cup_centre": cup_c.round(4).tolist(),
        "in_cup": round(float(in_cup.mean()), 3),
        "on_table": round(float(table.mean()), 3),
        "landing": {
            "spilled_centre": P[table, :2].mean(0).round(4).tolist() if table.any() else None,
            "exit_point": renderer.pos.round(4).tolist() if renderer is not None and renderer.pos is not None else None,
            "exit_velocity": renderer.u0.round(3).tolist()
            if renderer is not None and renderer.u0 is not None
            else None,
        },
        "finite": bool(np.isfinite(P).all()),
        "renderer_s": {k: round(v, 1) for k, v in renderer.stats.items()} if renderer else None,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "50",
            "-i",
            str(out / "frames" / "f_%05d.png"),
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            str(out / "pour.mp4"),
        ],
        check=False,
    )
    return not (report["finite"] and report["in_cup"] > 0.5)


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
