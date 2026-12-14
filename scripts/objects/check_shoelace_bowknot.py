"""Bow-knot rigid-chain smoke test: project-factory load, settle on a table, reset, previews. No pulling test.

Pass criteria are fixed before running; numbers are reported whether or not they pass.

Usage (repo root on PYTHONPATH, one Isaac process per GPU):
    OMNI_KIT_ACCEPT_EULA=YES python scripts/objects/check_shoelace_bowknot.py --asset DIR --output OUT
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--asset", type=Path, required=True, help="dir with object.usdz + metadata.json")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seconds", type=float, default=2.0)
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "fast_shutdown": True})

DT = 0.0005
LIFT = 0.0015  # m root offset above the table top; asset bounds min z is -0.6 mm
CRITERIA = {
    "finite": True,
    "min_centre_z_m_gt": -0.0005,
    "max_adjacent_distance_change_mm_lt": 1.0,
    "final_max_speed_m_s_lt": 0.05,
    "anchor_segment_displacement_mm_lt": 1.0,
    "centroid_drift_mm_lt": 5.0,
}


def arr(v):
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)


def main():
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"criteria": CRITERIA, "dt_s": DT, "seconds": args.seconds, "pull_test": "not_run"}
    import carb

    carb.settings.get_settings().set_bool("/isaaclab/render/offscreen", True)
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.prims import RigidPrim
    from isaacsim.core.utils.stage import get_current_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from omegaconf import OmegaConf
    from PIL import Image
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics
    import torch

    from env.scene_manager.scene_manager import SceneManager

    world = World(physics_dt=DT, rendering_dt=DT, backend="torch", device="cpu")
    ctx = world.get_physics_context()
    ctx.enable_gpu_dynamics(False)
    ctx.set_broadphase_type("MBP")
    ctx.set_solver_type("TGS")
    ctx.enable_ccd(True)
    stage = get_current_stage()
    scene_prim = stage.GetPrimAtPath(ctx.prim_path)
    PhysxSchema.PhysxSceneAPI.Apply(scene_prim).CreateEnableExternalForcesEveryIterationAttr(True)
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Table",
            name="table",
            position=np.array([0.0, 0.0, -0.01]),
            scale=np.array([0.6, 0.6, 0.02]),
            size=1,
            color=np.array([0.62, 0.55, 0.45]),
        )
    )
    UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(300.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(2500.0)
    sun.CreateAngleAttr(5.0)
    UsdGeom.Xformable(sun).AddOrientOp().Set(Gf.Quatf(0.9397, 0.2418, 0.2418, 0.0))

    factory = SceneManager.__new__(SceneManager)
    factory.sim = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros((1, 3))))
    root = "/World/env_0/Object/Dynamic/shoelace_00001_1"
    factory.instantiate_object_wrapper(
        obj_type="dynamic",
        primitive_type=None,
        env_id=0,
        prim_path=root,
        usd_path=str((args.asset / "object.usdz").resolve()),
        inst_cfg=OmegaConf.create({"physics": {}}),
        default_pos=(0.0, 0.0, LIFT),
        default_ori=(1, 0, 0, 0),
        scale=(1, 1, 1),
    )
    report["loader"] = "SceneManager.instantiate_object_wrapper(obj_type='dynamic') -> DynamicObject"

    bodies, kinematic = [], []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            kin = UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
            (kinematic if kin else bodies).append(str(prim.GetPath()))
    index = {p: i for i, p in enumerate(bodies)}
    pairs, anchors, joint_types = [], [], {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            b = [str(t[0]) if (t := r.GetTargets()) else None for r in (j.GetBody0Rel(), j.GetBody1Rel())]
            joint_types[prim.GetTypeName()] = joint_types.get(prim.GetTypeName(), 0) + 1
            if b[0] in index and b[1] in index:
                pairs.append((index[b[0]], index[b[1]]))
            else:
                anchors += [index[x] for x in b if x in index]
    sample = stage.GetPrimAtPath(bodies[0])
    report["structure"] = {
        "dynamic_bodies": len(bodies),
        "kinematic_bodies": kinematic,
        "segment_pairs": len(pairs),
        "anchor_segments": anchors,
        "joint_types": joint_types,
        "sample_body": bodies[0],
        "sample_body_physx": {
            a.GetName(): a.Get()
            for a in sample.GetAttributes()
            if a.GetName().startswith(("physxRigidBody:solver", "physxRigidBody:enableCCD"))
        },
        "scene": {
            "solver": ctx.get_solver_type(),
            "ccd": ctx.is_ccd_enabled(),
            "gpu_dynamics": ctx.is_gpu_dynamics_enabled(),
            "external_forces_every_iteration": PhysxSchema.PhysxSceneAPI(scene_prim)
            .GetEnableExternalForcesEveryIterationAttr()
            .Get(),
            "physics_dt": world.get_physics_dt(),
        },
    }
    print("structure", json.dumps(report["structure"], default=str), flush=True)

    view = RigidPrim(prim_paths_expr=bodies, name="rope_segments", reset_xform_properties=False)
    world.scene.add(view)

    centre = np.array([0.0026, 0.0102, 0.0102 + LIFT])
    cams = {}
    for name, eye in {
        "oblique": centre + np.array([0.82, -0.25, 0.5]) / np.linalg.norm([0.82, -0.25, 0.5]) * 0.30,
        "side": centre + np.array([0.0, -0.26, 0.05]),
    }.items():
        cam = Camera(prim_path=f"/World/camera_{name}", resolution=(960, 720))
        set_camera_view(tuple(eye), tuple(centre), camera_prim_path=cam.prim_path)
        cams[name] = cam
    world.reset()
    for cam in cams.values():
        cam.initialize()
        cam.set_clipping_range(0.001, 100.0)

    def shoot(tag):
        for _ in range(30):
            world.render()
        for name, cam in cams.items():
            path = args.output / f"{tag}_{name}.png"
            Image.fromarray(cam.get_rgba()[:, :, :3]).save(path)
            print("image", path, flush=True)

    def state():
        pos, _ = view.get_world_poses()
        return arr(pos).astype(np.float64), arr(view.get_velocities())[:, :3].astype(np.float64)

    p0, _ = state()
    shoot("01_rest_t0")
    pa, pb = np.array([i for i, _ in pairs]), np.array([j for _, j in pairs])
    d0 = np.linalg.norm(p0[pa] - p0[pb], axis=1)
    steps = int(round(args.seconds / DT))
    trace, worst_gap, min_z, finite = [p0.astype(np.float32)], 0.0, float(p0[:, 2].min()), True
    speeds = []
    t0 = time.time()
    for k in range(1, steps + 1):
        world.step(render=False)
        if k % 10 == 0:
            p, v = state()
            finite &= bool(np.isfinite(p).all() and np.isfinite(v).all())
            gap = np.abs(np.linalg.norm(p[pa] - p[pb], axis=1) - d0).max()
            worst_gap = max(worst_gap, float(gap))
            min_z = min(min_z, float(p[:, 2].min()))
            speeds.append((k * DT, float(np.linalg.norm(v, axis=1).max())))
            if k % 40 == 0:
                trace.append(p.astype(np.float32))
        if k % 400 == 0:
            print(f"t={k * DT:.2f}s wall={time.time() - t0:.1f}s maxspeed={speeds[-1][1]:.4f}", flush=True)
    wall = time.time() - t0
    p1, v1 = state()
    shoot(f"02_settle_{args.seconds:g}s")
    disp = np.linalg.norm(p1 - p0, axis=1) * 1000
    tail = [s for t, s in speeds if t >= args.seconds - 0.1]
    m = {
        "finite": finite,
        "min_centre_z_m": min_z,
        "max_adjacent_distance_change_mm": worst_gap * 1000,
        "final_max_speed_m_s": max(tail),
        "peak_max_speed_m_s": max(s for _, s in speeds),
        "anchor_segment_displacement_mm": float(disp[anchors].max()) if anchors else None,
        "centroid_drift_mm": float(np.linalg.norm(p1.mean(0) - p0.mean(0)) * 1000),
        "segment_displacement_mm": {
            "max": float(disp.max()),
            "median": float(np.median(disp)),
            "p95": float(np.percentile(disp, 95)),
        },
        "bbox_t0_mm": ((p0.max(0) - p0.min(0)) * 1000).round(2).tolist(),
        "bbox_end_mm": ((p1.max(0) - p1.min(0)) * 1000).round(2).tolist(),
        "wall_time_s": wall,
        "realtime_factor": args.seconds / wall,
    }
    checks = {
        "finite": m["finite"],
        "min_centre_z": m["min_centre_z_m"] > CRITERIA["min_centre_z_m_gt"],
        "adjacent_distance": m["max_adjacent_distance_change_mm"] < CRITERIA["max_adjacent_distance_change_mm_lt"],
        "final_speed": m["final_max_speed_m_s"] < CRITERIA["final_max_speed_m_s_lt"],
        "anchors": m["anchor_segment_displacement_mm"] is not None
        and m["anchor_segment_displacement_mm"] < CRITERIA["anchor_segment_displacement_mm_lt"],
        "centroid_drift": m["centroid_drift_mm"] < CRITERIA["centroid_drift_mm_lt"],
    }
    world.reset()
    pr, vr = state()
    m["reset_max_position_error_mm"] = float(np.abs(pr - p0).max() * 1000)
    m["reset_max_speed_m_s"] = float(np.linalg.norm(vr, axis=1).max())
    report.update(metrics=m, checks=checks, settle_passed=all(checks.values()), speed_trace=speeds[::4])
    np.savez_compressed(args.output / "trace.npz", positions=np.stack(trace), dt=DT * 40, pairs=np.array(pairs))
    (args.output / "smoke_report.json").write_text(json.dumps(report, indent=1, default=str))
    print("metrics", json.dumps(m), "\nchecks", json.dumps(checks), flush=True)


try:
    main()
    failed = False
except Exception:
    traceback.print_exc()
    failed = True
sys.stdout.flush()
sys.stderr.flush()
os._exit(1 if failed else 0)
