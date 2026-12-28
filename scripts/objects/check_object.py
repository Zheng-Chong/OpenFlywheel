"""Drop RoboDojo rigid objects on a floor in Isaac Sim and check that they settle upright.

Each object dir (object.usdz + metadata.json) is loaded through env RigidObject, the loader tasks use.
Fails if an object tips over, sinks into / floats above the floor, or is still moving after --seconds.

Usage:
    python scripts/objects/check_object.py DIR [DIR ...] [--image out.png] [--image-dir real2sim/objects]
    e.g. python scripts/objects/check_object.py Assets/Object/Real2Sim/Rigid/pitcher/0000{0,1,2}
--image-dir renders every object on its own, to <image-dir>/<type>/<category>/<index>/preview/sim.png (the layout the
OpenFlywheel asset registry).
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Callable

import numpy as np
from PIL import Image

DT = 0.004  # env_cfg/sim/sim_config.yml
SPACING = 0.2  # m between objects along Y
SOLO_SPACING = 0.6  # with --image-dir: neighbours stay outside each object's own view
SOLO_VIEW = np.array([0.82, -0.25, 0.5]) / np.linalg.norm([0.82, -0.25, 0.5])  # eye direction from the object

# Cold-start RTX material/texture streaming warm-up defaults for solo preview rendering.
SOLO_WARMUP_FRAMES = 30
SOLO_VIEW_SETTLE_FRAMES = 25
COLD_START_MIN_WAIT_S = 2.5
COLD_START_MAX_WAIT_S = 15.0
PER_VIEW_MAX_EXTRA_ROUNDS = 12
STABILITY_PROBE_FRAMES = 6
STABILITY_SLEEP_S = 0.1
STABILITY_DIFF_THRESHOLD = 1.5
STABILITY_CONSECUTIVE = 2


def build_parser(
    *, add_app_launcher_args: Callable[[argparse.ArgumentParser], Any] | None = None
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Drop rigid objects on a floor and check they settle upright.")
    parser.add_argument("dirs", nargs="+", help="object dirs containing object.usdz and metadata.json")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--image", help="also render the settled objects to this PNG")
    parser.add_argument("--white-background", action="store_true", help="render object previews on a white floor")
    parser.add_argument(
        "--image-dir",
        help="also render each object alone and write its check result, to <dir>/<type>/<category>/<index>/preview/",
    )
    if add_app_launcher_args is not None:
        add_app_launcher_args(parser)
    return parser


def as_np(x):
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float).reshape(-1)


def _look_at_quat_world(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return (w, x, y, z) quaternion for Camera.set_world_pose(..., camera_axes='world')."""
    fwd = np.asarray(target, dtype=float) - np.asarray(eye, dtype=float)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    left = np.cross([0.0, 0.0, 1.0], fwd)
    if float(np.linalg.norm(left)) < 1e-6:
        left = np.cross([1.0, 0.0, 0.0], fwd)
    left /= float(np.linalg.norm(left))
    up = np.cross(fwd, left)
    m = np.stack([fwd, left, up], axis=1)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def _frame_rgb(rgba) -> np.ndarray | None:
    """Return float32 `(H, W, 3)` RGB array if `rgba` is a valid 3D image buffer, else None."""
    if rgba is None:
        return None
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] < 3:
        return None
    return arr[:, :, :3].astype(np.float32, copy=False)


def _is_frame_blank(rgb: np.ndarray) -> bool:
    """Return True if an RGB frame is empty or identically all-zero black."""
    return rgb.size == 0 or float(np.max(rgb)) <= 0.0


def _frame_mean_abs_diff(prev_rgb: np.ndarray | None, curr_rgb: np.ndarray | None) -> float:
    """Return mean absolute per-channel difference in [0, 255] between two RGB frames."""
    if prev_rgb is None or curr_rgb is None or prev_rgb.shape != curr_rgb.shape:
        return float("inf")
    return float(np.mean(np.abs(curr_rgb - prev_rgb)))


def _default_stage_loading_status() -> tuple[str, int, int]:
    """Query Omniverse USD stage loading status when running inside Kit; returns idle tuple otherwise."""
    try:
        import omni.usd

        ctx = omni.usd.get_context()
        if ctx is not None:
            status = ctx.get_stage_loading_status()
            if isinstance(status, tuple) and len(status) == 3:
                return (str(status[0]), int(status[1]), int(status[2]))
    except Exception:
        pass
    return ("", 0, 0)


def _is_stage_loading(loading_status_fn: Callable[[], tuple[str, int, int]] | None) -> bool:
    """Return True if USD/Kit reports pending files still loading."""
    if loading_status_fn is None:
        return False
    try:
        _, files_loaded, files_total = loading_status_fn()
        return int(files_total) > 0 and int(files_loaded) < int(files_total)
    except Exception:
        return False


def _wait_rgba(
    sim,
    cam,
    *,
    timeout_s: float = 20.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
):
    rgba = cam.get_rgba()
    t0 = clock_fn()
    while (rgba is None or getattr(rgba, "ndim", 0) != 3) and (clock_fn() - t0) < timeout_s:
        sleep_fn(0.05)
        for _ in range(4):
            sim.render()
        rgba = cam.get_rgba()
    return rgba


def _warmup_solo_camera(
    sim,
    solo_cam,
    first_eye: np.ndarray,
    first_centre: np.ndarray,
    *,
    warmup_frames: int = SOLO_WARMUP_FRAMES,
    init_wait_timeout_s: float = 30.0,
    min_wait_s: float = COLD_START_MIN_WAIT_S,
    max_wait_s: float = COLD_START_MAX_WAIT_S,
    probe_frames: int = STABILITY_PROBE_FRAMES,
    sleep_s: float = STABILITY_SLEEP_S,
    diff_threshold: float = STABILITY_DIFF_THRESHOLD,
    required_stable: int = STABILITY_CONSECUTIVE,
    loading_status_fn: Callable[[], tuple[str, int, int]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Aim `solo_cam` at the first object and wait for cold-start RTX material/texture streaming to stabilize.

    Without pre-posing the camera onto view 0 and waiting for async material compilation + texture streaming
    to converge, the first view (`k=0`) can capture the untextured/black fallback before streaming completes.
    """
    solo_cam.set_world_pose(first_eye, _look_at_quat_world(first_eye, first_centre), camera_axes="world")
    for _ in range(max(int(warmup_frames), 0)):
        sim.render()

    t_init = clock_fn()
    rgba = _wait_rgba(sim, solo_cam, timeout_s=init_wait_timeout_s, sleep_fn=sleep_fn, clock_fn=clock_fn)
    init_wait_s = clock_fn() - t_init
    t0 = clock_fn()
    prev_rgb = _frame_rgb(rgba)
    stable_hits = 0
    probes = 0
    last_diff = float("inf")

    while (clock_fn() - t0) < max_wait_s:
        probes += 1
        sleep_fn(sleep_s)
        for _ in range(max(int(probe_frames), 1)):
            sim.render()
        curr_rgba = solo_cam.get_rgba()
        curr_rgb = _frame_rgb(curr_rgba)
        loading = _is_stage_loading(loading_status_fn)

        if curr_rgb is None or _is_frame_blank(curr_rgb) or loading:
            stable_hits = 0
            if curr_rgb is not None:
                prev_rgb = curr_rgb
            continue

        last_diff = _frame_mean_abs_diff(prev_rgb, curr_rgb)
        prev_rgb = curr_rgb
        elapsed = clock_fn() - t0
        if last_diff <= diff_threshold and elapsed >= min_wait_s:
            stable_hits += 1
            if stable_hits >= required_stable:
                break
        else:
            stable_hits = 0

    return {
        "init_wait_s": round(float(init_wait_s), 3),
        "elapsed_s": round(float(clock_fn() - t0), 3),
        "probes": probes,
        "stable": stable_hits >= required_stable,
        "last_diff": round(float(last_diff), 3) if np.isfinite(last_diff) else None,
    }


def _capture_solo_view(
    sim,
    solo_cam,
    eye: np.ndarray,
    centre: np.ndarray,
    *,
    settle_frames: int = SOLO_VIEW_SETTLE_FRAMES,
    probe_frames: int = STABILITY_PROBE_FRAMES,
    max_extra_rounds: int = PER_VIEW_MAX_EXTRA_ROUNDS,
    sleep_s: float = STABILITY_SLEEP_S,
    diff_threshold: float = STABILITY_DIFF_THRESHOLD,
    loading_status_fn: Callable[[], tuple[str, int, int]] | None = None,
    wait_timeout_s: float = 20.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
):
    """Pose `solo_cam` at `(eye, centre)`, accumulate RTX samples, and wait if textures are still streaming in."""
    solo_cam.set_world_pose(eye, _look_at_quat_world(eye, centre), camera_axes="world")
    for _ in range(max(int(settle_frames), 0)):
        sim.render()
    rgba = _wait_rgba(sim, solo_cam, timeout_s=wait_timeout_s, sleep_fn=sleep_fn, clock_fn=clock_fn)
    prev_rgb = _frame_rgb(rgba)
    if prev_rgb is None:
        return None

    for round_idx in range(max(int(max_extra_rounds), 0)):
        if round_idx > 0 or _is_stage_loading(loading_status_fn) or _is_frame_blank(prev_rgb):
            sleep_fn(sleep_s)
        for _ in range(max(int(probe_frames), 1)):
            sim.render()
        curr_rgba = solo_cam.get_rgba()
        curr_rgb = _frame_rgb(curr_rgba)
        if curr_rgb is None:
            continue
        diff = _frame_mean_abs_diff(prev_rgb, curr_rgb)
        rgba = curr_rgba
        prev_rgb = curr_rgb
        if not _is_stage_loading(loading_status_fn) and not _is_frame_blank(curr_rgb) and diff <= diff_threshold:
            break

    return rgba


def _render_solo_views(
    sim,
    solo_cam,
    solo_views: list[tuple[np.ndarray, np.ndarray, Path]],
    *,
    warmup_frames: int = SOLO_WARMUP_FRAMES,
    init_wait_timeout_s: float = 30.0,
    settle_frames: int = SOLO_VIEW_SETTLE_FRAMES,
    min_wait_s: float = COLD_START_MIN_WAIT_S,
    max_wait_s: float = COLD_START_MAX_WAIT_S,
    probe_frames: int = STABILITY_PROBE_FRAMES,
    max_extra_rounds: int = PER_VIEW_MAX_EXTRA_ROUNDS,
    sleep_s: float = STABILITY_SLEEP_S,
    diff_threshold: float = STABILITY_DIFF_THRESHOLD,
    required_stable: int = STABILITY_CONSECUTIVE,
    loading_status_fn: Callable[[], tuple[str, int, int]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Initialize `solo_cam`, run cold-start warm-up on view 0, and render all `solo_views` to PNG."""
    if not solo_views:
        return {"warmup": None, "saved": 0, "missing": 0}
    solo_cam.initialize()
    solo_cam.set_clipping_range(0.001, 100.0)  # a 6 mm bean is framed from 3 cm away
    first_eye, first_centre, _ = solo_views[0]
    warmup = _warmup_solo_camera(
        sim,
        solo_cam,
        first_eye,
        first_centre,
        warmup_frames=warmup_frames,
        init_wait_timeout_s=init_wait_timeout_s,
        min_wait_s=min_wait_s,
        max_wait_s=max_wait_s,
        probe_frames=probe_frames,
        sleep_s=sleep_s,
        diff_threshold=diff_threshold,
        required_stable=required_stable,
        loading_status_fn=loading_status_fn,
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
    )
    print(
        f"[solo_cam] cold-start warmup: init_wait={warmup['init_wait_s']}s elapsed={warmup['elapsed_s']}s "
        f"probes={warmup['probes']} stable={warmup['stable']} last_diff={warmup['last_diff']}"
    )

    saved = 0
    missing = 0
    for eye, centre, path in solo_views:
        path.parent.mkdir(parents=True, exist_ok=True)
        rgba = _capture_solo_view(
            sim,
            solo_cam,
            eye,
            centre,
            settle_frames=settle_frames,
            probe_frames=probe_frames,
            max_extra_rounds=max_extra_rounds,
            sleep_s=sleep_s,
            diff_threshold=diff_threshold,
            loading_status_fn=loading_status_fn,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
        if rgba is None or getattr(rgba, "ndim", 0) != 3:
            print(f"no image: {path}")
            missing += 1
            continue
        Image.fromarray(rgba[:, :, :3]).save(path)
        print(f"image: {path}")
        saved += 1
    return {"warmup": warmup, "saved": saved, "missing": missing}


def main(args):
    """Returns True if any object failed."""
    import carb
    import isaaclab.sim as sim_utils
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera

    from env.scene_manager.objects.rigid import RigidObject

    # Match RoboDojo's render settings: IsaacLab defaults hide transmissive glass.
    render = sim_utils.RenderCfg(
        enable_translucency=True,
        enable_reflections=True,
        enable_global_illumination=True,
        rendering_mode="quality",
    )
    carb.settings.get_settings().set_float("/rtx/translucency/worldEps", 0.0)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device, render=render))
    spacing = (3.0 if args.white_background else SOLO_SPACING) if args.image_dir else SPACING
    row = (len(args.dirs) - 1) * spacing
    floor = sim_utils.CuboidCfg(  # static box instead of GroundPlaneCfg, which fetches a USD from Nucleus
        size=(200.0, row + 200.0, 0.02)
        if args.white_background
        else (2.0, row + 2.0, 0.02),  # under the whole row of objects
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 1.0, 1.0) if args.white_background else (0.35, 0.36, 0.38),
            # An emissive backdrop lights reflective assets through GI and washes out their textures.
            emissive_color=(0.0, 0.0, 0.0),
        ),
    )
    floor.func("/World/floor", floor, translation=(0.0, row / 2, -0.01))
    dome = sim_utils.DomeLightCfg(intensity=300.0)  # brighter washes out glass
    dome.func("/World/dome", dome)
    sun = sim_utils.DistantLightCfg(intensity=2500.0, angle=5.0)
    sun.func("/World/sun", sun, orientation=(0.9397, 0.2418, 0.2418, 0.0))  # 40 deg off vertical, for shadows

    objs, solo_views = [], []
    for k, d in enumerate(map(Path, args.dirs)):
        meta = json.loads((d / "metadata.json").read_text())
        size = meta["physics"].get("size") or meta["geometry"]["aligned_bbox"]["extents"]  # official assets: bbox only
        half_h = size[2] / 2  # asset origin is the bbox centre
        category, idx = d.parent.name, int(d.name)
        obj = RigidObject(
            prim_path=f"/World/rigid/{category}/{category}_{idx}_{k}",
            usd_path=str(d / "object.usdz") if (d / "object.usdz").is_file() else str(d / "object.usd"),
            inst_config={"physics": meta["physics"]},
            env_origin=[0.0, 0.0, 0.0],
            default_pos=(0.0, k * spacing, half_h + 0.01),
            default_ori=(1.0, 0.0, 0.0, 0.0),
            scale=(1.0, 1.0, 1.0),
        )
        objs.append((d, obj, half_h, meta, size))
        if args.image_dir:
            centre = np.array([0.0, k * spacing, half_h])
            # USD default lens (50 mm on a 20.955 mm aperture) sees 18 deg vertically at 4:3; the bounding sphere fills
            # ~85% of the height
            eye = centre + SOLO_VIEW * max(3.7 * float(np.linalg.norm(size)), 0.03)
            solo_views.append(
                (eye, centre, Path(args.image_dir) / d.parent.parent.name / category / d.name / "preview" / "sim.png")
            )

    solo_cam = Camera(prim_path="/World/solo_camera", resolution=(640, 480)) if solo_views else None
    camera = None
    if args.image:
        camera = Camera(prim_path="/World/check_camera", resolution=(1280, 720))
        mid_y = (len(objs) - 1) * spacing / 2
        # pose before sim.reset(): later USD xform edits do not reach the renderer with Fabric on
        set_camera_view((1.1, mid_y - 0.9, 0.5), (0.0, mid_y, 0.11), camera_prim_path=camera.prim_path)
    sim.reset()
    for _, obj, *_ in objs:
        obj.initialize()
    for _ in range(round(args.seconds / DT)):
        sim.step(render=False)

    failed = False
    for d, obj, half_h, meta, size in objs:
        pos, quat = map(as_np, obj.get_world_pose())
        _, x, y, _ = quat
        up = 1 - 2 * (x * x + y * y)  # world-Z component of the object's Z axis
        speed = np.linalg.norm(as_np(obj.get_linear_velocity()))
        ok = up > np.cos(np.radians(5)) and abs(pos[2] - half_h) < 0.005 and speed < 0.01
        failed |= not ok
        tilt = np.degrees(np.arccos(min(up, 1.0)))
        print(
            f"{'OK  ' if ok else 'FAIL'} {d}: z={pos[2]:.4f} (expect {half_h:.4f}) "
            f"tilt={tilt:.2f} deg speed={speed:.4f} m/s"
        )
        if args.image_dir:  # read by the Real2Sim platform next to sim.png: the built asset before it is in the library
            report = {
                "settle": "pass" if ok else "fail",
                "z_m": round(float(pos[2]), 4),
                "expect_z_m": round(half_h, 4),
                "tilt_deg": round(float(tilt), 2),
                "speed_m_s": round(float(speed), 4),
                "asset_dir": str(d.resolve()),
                "mass_kg": meta["physics"].get("mass"),
                "size_m": size,
                "measurements_mm": meta.get("measurements_mm") or {},
                "variant_of": meta.get("variant_of"),  # a generalization variant: the platform shows it on that card
                "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            out = Path(args.image_dir) / d.parent.parent.name / d.parent.name / d.name / "preview" / "check.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    if camera is not None:
        camera.initialize()
        camera.set_clipping_range(0.001, 100.0)
        for _ in range(30):  # let RTX accumulate
            sim.render()
        out_img = Path(args.image)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        rgba = _wait_rgba(sim, camera)
        if rgba is None or rgba.ndim != 3:
            print(f"no image: {out_img}")
        else:
            Image.fromarray(rgba[:, :, :3]).save(out_img)
            print(f"image: {out_img}")

    if solo_cam is not None:
        _render_solo_views(sim, solo_cam, solo_views, loading_status_fn=_default_stage_loading_status)
    return failed


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = build_parser(add_app_launcher_args=AppLauncher.add_app_launcher_args)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = bool(args.image or args.image_dir)
    app = AppLauncher(args).app

    try:
        failed = main(args)
    except Exception:
        traceback.print_exc()
        failed = True
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1 if failed else 0)  # app.close() hangs once a camera render product exists, and Kit eats exit codes
