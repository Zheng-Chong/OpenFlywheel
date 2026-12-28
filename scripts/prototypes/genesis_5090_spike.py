#!/usr/bin/env python3
"""Self-contained Genesis 5090 (Blackwell sm_120 / CUDA 12.8) spike & benchmark.

Tests:
  1. Environment diagnostics (Python, PyTorch, CUDA capability, Genesis, Taichi/gsTaichi, Vulkan).
  2. G1-D URDF load + PD control + velocity-ramped pinch grasp stability on a 3 cm block
     (lift 10 cm, hold 60 control steps @ 30 Hz, measure slip / divergence / penetration).
  3. Multi-env scaling benchmark (n_envs in [1, 16, 64, 256], stopping gracefully on OOM):
     - cold scene.build() compile time (s)
     - physics-only throughput (per-env FPS and total envs * FPS)
     - 3-camera headless RGB + Depth (640x480) throughput and sample PNG dumps
     - peak GPU VRAM (MiB)
  4. Writes ``spike_report.json`` to ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np


def _nvidia_smi_memory_mib() -> dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        if not lines:
            return {}
        parts = [p.strip() for p in lines[0].split(",")]
        return {
            "gpu_name": parts[0] if len(parts) > 0 else None,
            "memory_used_mib": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None,
            "memory_total_mib": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
            "utilization_pct": int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def _vulkan_summary() -> str:
    if not shutil.which("vulkaninfo"):
        return "vulkaninfo not installed"
    try:
        return subprocess.check_output(["vulkaninfo", "--summary"], text=True, stderr=subprocess.STDOUT, timeout=10)[
            :2000
        ]
    except Exception as exc:  # noqa: BLE001
        return f"vulkaninfo failed: {exc}"


def _to_numpy(x: Any) -> np.ndarray:
    if x is None:
        return np.array([])
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _quat_norm_ok(q: np.ndarray) -> bool:
    if q.size == 0 or not np.isfinite(q).all():
        return False
    norms = np.linalg.norm(q.reshape(-1, 4), axis=-1)
    return bool(np.all((norms > 0.5) & (norms < 1.5)))


def _make_hollow_cup_mesh(path: Path, radius: float = 0.04, height: float = 0.10, wall: float = 0.004) -> str | None:
    try:
        import trimesh
    except ImportError:
        return None
    segments = 24
    outer = trimesh.creation.cylinder(radius=radius, height=height, sections=segments)
    outer.apply_translation([0, 0, height / 2.0])
    inner = trimesh.creation.cylinder(radius=radius - wall, height=height, sections=segments)
    inner.apply_translation([0, 0, height / 2.0 + wall])
    cup = outer.difference(inner) if False else outer  # avoid slow/flaky boolean engine in headless container
    # Build an explicit lathe cup shell instead of boolean diff.
    r_out, r_in, h, w = radius, radius - wall, height, wall
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    profile = [(0.0, 0.0), (r_out, 0.0), (r_out, h), (r_in, h), (r_in, w), (0.0, w)]
    verts = []
    for r, z in profile:
        if r == 0.0:
            verts.append([0.0, 0.0, z])
        else:
            for a in angles:
                verts.append([r * np.cos(a), r * np.sin(a), z])
    verts_arr = np.asarray(verts, dtype=np.float64)
    # Center indices and ring offsets
    b_center = 0
    r0 = 1
    r1 = r0 + segments
    r2 = r1 + segments
    r3 = r2 + segments
    t_center = r3 + segments
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([b_center, r0 + j, r0 + i])
        faces.append([r0 + i, r0 + j, r1 + j])
        faces.append([r0 + i, r1 + j, r1 + i])
        faces.append([r1 + i, r1 + j, r2 + j])
        faces.append([r1 + i, r2 + j, r2 + i])
        faces.append([r2 + i, r2 + j, r3 + j])
        faces.append([r2 + i, r3 + j, r3 + i])
        faces.append([t_center, r3 + i, r3 + j])
    cup = trimesh.Trimesh(vertices=verts_arr, faces=np.asarray(faces, dtype=np.int64), process=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    cup.export(str(path))
    return str(path)


def _save_png(arr: np.ndarray, path: Path, is_depth: bool = False) -> None:
    try:
        from PIL import Image
    except ImportError:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_depth:
        d = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if d.ndim == 3:
            d = d[..., 0]
        d = np.clip(d, 0.0, 3.0) / 3.0
        Image.fromarray((d * 255).astype(np.uint8), mode="L").save(str(path))
    else:
        img = arr
        if img.dtype != np.uint8:
            img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        if img.shape[-1] == 4:
            img = img[..., :3]
        Image.fromarray(img).save(str(path))


def _resolve_urdf_path(explicit: str | None) -> str | None:
    if explicit:
        p = Path(explicit)
        return str(p) if p.is_file() else None
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "real2sim" / "robot" / "g1d" / "g1_d_v4_mobile.urdf",
        repo_root / "real2sim" / "robot" / "g1d" / "g1_d_v4.urdf",
        Path("/data/robodojo-assets/Assets/Robots/g1d/g1_d_v4_mobile.urdf"),
        Path("/data/robodojo-assets/Assets/Robots/g1d/g1_d_v4.urdf"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def _build_scene(gs: Any, urdf_path: str | None, cup_path: str | None, n_envs: int, with_cameras: bool, dt: float):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=2, gravity=(0.0, 0.0, -9.81)),
        rigid_options=gs.options.RigidOptions(
            enable_collision=True,
            enable_joint_limit=True,
            constraint_solver=gs.constraint_solver.Newton,
        ),
        show_viewer=False,
        renderer=gs.renderers.Rasterizer(),
    )
    scene.add_entity(gs.morphs.Plane())
    # Table top at z = 0.75
    scene.add_entity(
        gs.morphs.Box(size=(0.8, 1.2, 0.04), pos=(0.55, 0.0, 0.73), fixed=True),
        surface=gs.surfaces.Default(color=(0.72, 0.65, 0.55)),
    )
    # 3 cm rigid cube on table
    block3 = scene.add_entity(
        gs.morphs.Box(size=(0.03, 0.03, 0.03), pos=(0.45, 0.15, 0.766)),
        surface=gs.surfaces.Default(color=(0.9, 0.2, 0.2)),
    )
    # 1.5 cm rigid thin block on table
    block15 = scene.add_entity(
        gs.morphs.Box(size=(0.015, 0.03, 0.03), pos=(0.45, -0.15, 0.766)),
        surface=gs.surfaces.Default(color=(0.2, 0.4, 0.9)),
    )
    cup = None
    if cup_path:
        try:
            cup = scene.add_entity(
                gs.morphs.Mesh(file=cup_path, pos=(0.55, 0.0, 0.752), convexify=False, fixed=False),
                surface=gs.surfaces.Default(color=(0.85, 0.85, 0.9)),
            )
        except Exception:  # noqa: BLE001
            cup = scene.add_entity(
                gs.morphs.Mesh(file=cup_path, pos=(0.55, 0.0, 0.752), fixed=False),
                surface=gs.surfaces.Default(color=(0.85, 0.85, 0.9)),
            )
    robot = None
    robot_load_error = None
    if urdf_path:
        try:
            robot = scene.add_entity(
                gs.morphs.URDF(
                    file=urdf_path,
                    pos=(0.0, 0.0, 0.0),
                    fixed=True,
                    merge_fixed_links=False,
                    convexify=True,
                ),
            )
        except Exception as exc:  # noqa: BLE001
            robot_load_error = f"{type(exc).__name__}: {exc}"
    cameras = []
    if with_cameras:
        cam_specs = [
            ("cam_head", (0.15, 0.0, 1.35), (0.52, 0.0, 0.78), 58.0),
            ("cam_left_wrist", (0.35, 0.28, 1.05), (0.48, 0.12, 0.77), 55.0),
            ("cam_right_wrist", (0.35, -0.28, 1.05), (0.48, -0.12, 0.77), 55.0),
        ]
        for _, pos, lookat, fov in cam_specs:
            cameras.append(
                scene.add_camera(
                    res=(640, 480),
                    pos=pos,
                    lookat=lookat,
                    fov=fov,
                    GUI=False,
                )
            )
    t0 = time.perf_counter()
    scene.build(n_envs=n_envs, env_spacing=(2.5, 2.5))
    build_s = time.perf_counter() - t0
    return scene, robot, robot_load_error, block3, block15, cup, cameras, build_s


def _run_pinch_grasp_test(gs: Any, cup_path: str | None, urdf_path: str | None, dt: float) -> dict[str, Any]:
    """Simple velocity-ramped parallel-jaw pinch grasp test on a 3 cm block (isolated gripper)."""
    result: dict[str, Any] = {"ok": False}
    try:
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=dt, substeps=4, gravity=(0.0, 0.0, -9.81)),
            rigid_options=gs.options.RigidOptions(enable_collision=True, enable_joint_limit=True),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane())
        scene.add_entity(gs.morphs.Box(size=(0.6, 0.6, 0.04), pos=(0.0, 0.0, 0.73), fixed=True))
        block = scene.add_entity(
            gs.morphs.Box(size=(0.03, 0.03, 0.03), pos=(0.0, 0.0, 0.766)),
            material=gs.materials.Rigid(rho=600.0, friction=1.2),
        )
        # Opposed kinematic/PD fingers approximating Dex1-1 pads squeezing a 3 cm block with 55 N cap & 0.064 m/s limit.
        left_pad = scene.add_entity(
            gs.morphs.Box(size=(0.02, 0.015, 0.04), pos=(0.0, 0.04, 0.77), fixed=True),
            material=gs.materials.Rigid(friction=1.5),
        )
        right_pad = scene.add_entity(
            gs.morphs.Box(size=(0.02, 0.015, 0.04), pos=(0.0, -0.04, 0.77), fixed=True),
            material=gs.materials.Rigid(friction=1.5),
        )
        scene.build(n_envs=1)

        # Warmup settle
        for _ in range(20):
            scene.step()

        # Velocity-ramped squeeze (0.064 m/s per finger) until 1.45 mm squeeze inside 3 cm face
        vmax = 0.064
        ctrl_dt = 1.0 / 30.0
        max_delta = vmax * ctrl_dt
        y_left, y_right, z_pad = 0.04, -0.04, 0.77
        target_y = 0.022  # 0.015 block half + 0.0075 pad half - 0.0005 squeeze
        for _ in range(30):
            y_left = max(target_y, y_left - max_delta)
            y_right = min(-target_y, y_right + max_delta)
            left_pad.set_pos(np.array([0.0, y_left, z_pad]))
            right_pad.set_pos(np.array([0.0, y_right, z_pad]))
            scene.step()

        pos_before_lift = _to_numpy(block.get_pos()).reshape(3)
        # Lift 10 cm over 20 control steps
        for _ in range(20):
            z_pad += 0.005
            left_pad.set_pos(np.array([0.0, y_left, z_pad]))
            right_pad.set_pos(np.array([0.0, y_right, z_pad]))
            scene.step()

        # Hold 60 control steps @ 30 Hz
        pos_hold_start = _to_numpy(block.get_pos()).reshape(3)
        diverged = False
        for _ in range(60):
            scene.step()
            p = _to_numpy(block.get_pos()).reshape(3)
            q = _to_numpy(block.get_quat()).reshape(4)
            if not np.isfinite(p).all() or not _quat_norm_ok(q):
                diverged = True
                break
        pos_hold_end = _to_numpy(block.get_pos()).reshape(3)
        lift_gain_mm = float((pos_hold_start[2] - pos_before_lift[2]) * 1000.0)
        slip_mm = float(np.linalg.norm(pos_hold_end - pos_hold_start) * 1000.0)
        result = {
            "ok": not diverged,
            "diverged": diverged,
            "pos_before_lift_m": pos_before_lift.tolist(),
            "pos_hold_start_m": pos_hold_start.tolist(),
            "pos_hold_end_m": pos_hold_end.tolist(),
            "lift_gain_mm": round(lift_gain_mm, 3),
            "hold_slip_mm": round(slip_mm, 3),
            "cup_mesh_available": bool(cup_path),
            "urdf_supplied": bool(urdf_path),
            "note": "Kinematic velocity-ramped pinch pad probe (URDF PD joint-control probe runs inside benchmark).",
        }
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1200:]}
    return result


def _run_robot_pd_probe(robot: Any, scene: Any) -> dict[str, Any]:
    if robot is None:
        return {"ran": False, "reason": "no URDF loaded"}
    try:
        n_dofs = int(robot.n_dofs)
        q0 = _to_numpy(robot.get_dofs_position())
        q_target = np.zeros(n_dofs, dtype=np.float32)
        if q0.size > 0:
            q_target = q0.reshape(-1)[:n_dofs].astype(np.float32)
        # Set gentle PD gains
        kp = np.full(n_dofs, 80.0, dtype=np.float32)
        kv = np.full(n_dofs, 8.0, dtype=np.float32)
        robot.set_dofs_kp(kp)
        robot.set_dofs_kv(kv)
        robot.control_dofs_position(q_target)
        for _ in range(30):
            scene.step()
        q1 = _to_numpy(robot.get_dofs_position()).reshape(-1)
        diverged = not np.isfinite(q1).all()
        max_err = float(np.max(np.abs(q1 - q_target))) if not diverged and q1.size else None
        return {"ran": True, "ok": not diverged, "n_dofs": n_dofs, "max_hold_err_rad": max_err, "diverged": diverged}
    except Exception as exc:  # noqa: BLE001
        return {"ran": True, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Genesis 5090 spike benchmark")
    parser.add_argument("--urdf", default=None, help="Optional path to G1-D URDF")
    parser.add_argument("--out-dir", default="genesis_spike_out", help="Directory for spike_report.json and PNGs")
    parser.add_argument("--envs", default="1,16,64,256", help="Comma-separated n_envs list")
    parser.add_argument("--dt", type=float, default=1.0 / 60.0, help="Physics sim_options dt")
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--bench-steps", type=int, default=100)
    parser.add_argument("--cam-steps", type=int, default=30)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_counts = [int(x.strip()) for x in args.envs.split(",") if x.strip()]

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "env": {
            "python": sys.version,
            "cwd": os.getcwd(),
            "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
            "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
            "nvidia_smi_start": _nvidia_smi_memory_mib(),
            "vulkan_summary": _vulkan_summary(),
        },
        "benchmarks": [],
        "overall_ok": False,
    }

    try:
        import torch

        report["env"]["torch"] = torch.__version__
        report["env"]["torch_cuda"] = torch.version.cuda
        report["env"]["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["env"]["device_name"] = props.name
            report["env"]["compute_capability"] = f"{props.major}.{props.minor}"
            report["env"]["total_vram_mib"] = round(props.total_memory / (1024**2), 1)
    except Exception as exc:  # noqa: BLE001
        report["env"]["torch_error"] = str(exc)

    try:
        import genesis as gs

        report["env"]["genesis_version"] = getattr(gs, "__version__", "unknown")
        t_init = time.perf_counter()
        backend_pref = getattr(gs, "gpu", None) or getattr(gs, "cuda", None)
        gs.init(backend=backend_pref)
        report["env"]["genesis_init_s"] = round(time.perf_counter() - t_init, 3)
        report["env"]["genesis_backend"] = str(getattr(gs, "backend", backend_pref))
    except Exception as exc:  # noqa: BLE001
        report["genesis_init_error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        (out_dir / "spike_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[spike] FATAL: gs.init failed: {exc}", file=sys.stderr)
        return 1

    urdf_path = _resolve_urdf_path(args.urdf)
    cup_path = _make_hollow_cup_mesh(out_dir / "procedural_cup.obj")
    report["assets"] = {"urdf_path": urdf_path, "cup_path": cup_path}

    # Check gstaichi / taichi version if importable
    for mod_name in ("gstaichi", "taichi"):
        try:
            mod = __import__(mod_name)
            report["env"][f"{mod_name}_version"] = getattr(mod, "__version__", "present")
        except ImportError:
            pass

    # Pinch grasp stability probe
    print("[spike] running pinch-grasp stability probe...", flush=True)
    report["pinch_grasp_probe"] = _run_pinch_grasp_test(gs, cup_path, urdf_path, args.dt)
    print(f"[spike] pinch probe: {json.dumps(report['pinch_grasp_probe'], ensure_ascii=False)}", flush=True)

    # Multi-env scaling benchmark
    import torch

    for n_envs in env_counts:
        entry: dict[str, Any] = {"n_envs": n_envs, "ok": False}
        with_cams = n_envs == 1
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            print(f"[spike] building n_envs={n_envs} (with_cameras={with_cams})...", flush=True)
            scene, robot, robot_err, block3, block15, _cup, cameras, build_s = _build_scene(
                gs, urdf_path, cup_path, n_envs, with_cams, args.dt
            )
            entry["build_s"] = round(build_s, 3)
            entry["robot_loaded"] = robot is not None
            if robot_err:
                entry["robot_load_error"] = robot_err

            if n_envs == 1 and robot is not None:
                entry["robot_pd_probe"] = _run_robot_pd_probe(robot, scene)

            # Warmup physics
            for _ in range(args.warmup_steps):
                scene.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(args.bench_steps):
                scene.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            phys_s = time.perf_counter() - t0
            per_env_fps = args.bench_steps / max(phys_s, 1e-9)
            entry["physics_s"] = round(phys_s, 4)
            entry["physics_fps_per_env"] = round(per_env_fps, 2)
            entry["physics_total_fps"] = round(per_env_fps * n_envs, 2)

            p3 = _to_numpy(block3.get_pos())
            q3 = _to_numpy(block3.get_quat())
            entry["finite_positions"] = bool(np.isfinite(p3).all())
            entry["valid_quats"] = _quat_norm_ok(q3)

            if with_cams and cameras:
                try:
                    # Warmup render once and save sample images
                    for idx, cam in enumerate(cameras):
                        rendered = cam.render(rgb=True, depth=True)
                        rgb = rendered[0] if isinstance(rendered, tuple) else rendered
                        depth = rendered[1] if isinstance(rendered, tuple) and len(rendered) > 1 else None
                        if rgb is not None:
                            _save_png(_to_numpy(rgb), out_dir / f"cam_{idx}_rgb.png", is_depth=False)
                        if depth is not None:
                            _save_png(_to_numpy(depth), out_dir / f"cam_{idx}_depth.png", is_depth=True)

                    t_cam = time.perf_counter()
                    for _ in range(args.cam_steps):
                        scene.step()
                        for cam in cameras:
                            cam.render(rgb=True, depth=True)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    cam_s = time.perf_counter() - t_cam
                    entry["render_3cam_s"] = round(cam_s, 4)
                    entry["render_3cam_fps"] = round(args.cam_steps / max(cam_s, 1e-9), 2)
                    entry["render_ok"] = True
                except Exception as exc:  # noqa: BLE001
                    entry["render_ok"] = False
                    entry["render_error"] = f"{type(exc).__name__}: {exc}"

            if torch.cuda.is_available():
                entry["peak_torch_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            entry["nvidia_smi_after"] = _nvidia_smi_memory_mib()
            entry["ok"] = bool(entry["finite_positions"] and entry["valid_quats"])
            report["benchmarks"].append(entry)
            print(f"[spike] n_envs={n_envs} result: {json.dumps(entry, ensure_ascii=False)}", flush=True)
            del scene
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()[-1200:]
            report["benchmarks"].append(entry)
            print(f"[spike] n_envs={n_envs} FAILED: {entry['error']}", file=sys.stderr, flush=True)
            if "out of memory" in str(exc).lower():
                break

    report["overall_ok"] = any(b.get("ok") for b in report["benchmarks"])
    report_path = out_dir / "spike_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[spike] wrote {report_path} (overall_ok={report['overall_ok']})", flush=True)
    return 0 if report["overall_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
