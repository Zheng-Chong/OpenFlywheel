"""Render each robot body alone at its default joint pose, for the embodiment cards of the Real2Sim platform.

Loads env/robot_manager/robot_config/<robot_name>.py (the config the env uses) on a floor and writes
<image-dir>/<robot_name>/preview/sim.png (preview/ is not in git).

Usage (GPU server, from a run dir whose Assets/Robots/ holds the robot assets):
    PYTHONPATH=. python scripts/embodiments/render_embodiments.py g1d g1d_mobile x5 franka
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Render robot bodies at their default pose.")
parser.add_argument("robots", nargs="+", help="robot_name, as in env/robot_manager/robot_config/<robot_name>.py")
parser.add_argument("--image-dir", default="real2sim/embodiments")
parser.add_argument(
    "--g1d-distance",
    type=float,
    default=6.2,
    help="Fixed camera distance (m) shared by all g1d* embodiments so cards align identically.",
)
parser.add_argument(
    "--g1d-target-z",
    type=float,
    default=0.95,
    help="Fixed camera target height (m above floor) shared by all g1d* embodiments.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

from importlib import import_module  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402

import carb  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

DT = 1 / 60
SPACING = 8.0  # m between robots along Y, so wide 16:9 cameras never see neighbours or their shadows
RESOLUTION = (1280, 720)  # native 16:9 to match .media.r169 embodiment cards without CSS top/bottom cropping
VIEW = np.array([0.82, -0.48, 0.30]) / np.linalg.norm([0.82, -0.48, 0.30])  # front-right 3/4, above; robots face +X
G1D_TARGET_X = 0.08  # slightly forward toward raised arms/hands


def is_g1d_family(name: str) -> bool:
    return name == "g1d" or name.startswith("g1d_")


def ensure_writable_usd_dir(usd_dir: str, robot_name: str) -> str:
    """Return a writable directory for URDF-to-USD conversion even when Assets/Robots is mounted read-only."""
    usd_dir = os.path.normpath(usd_dir)
    probe = usd_dir if os.path.isdir(usd_dir) else os.path.dirname(usd_dir)
    if probe and os.access(probe, os.W_OK):
        return usd_dir
    tmp_dir = Path(tempfile.gettempdir()) / f"ofw_emb_render_usd_{robot_name}_{os.getpid()}"
    if os.path.isdir(usd_dir) and not tmp_dir.exists():
        shutil.copytree(usd_dir, tmp_dir)
        for root, _, files in os.walk(tmp_dir):
            for entry in [root] + [os.path.join(root, f) for f in files]:
                os.chmod(entry, os.stat(entry).st_mode | 0o200)
    else:
        tmp_dir.mkdir(parents=True, exist_ok=True)
    return str(tmp_dir)


def look_at(eye, target):
    """(w, x, y, z) of a camera at `eye` looking at `target`, Isaac "world" camera axes (+X forward, +Z up)."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    left = np.cross([0.0, 0.0, 1.0], forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    m = np.stack([forward, left, up], axis=1)  # columns: the camera's axes in the world
    w = np.sqrt(max(1e-12, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])


def main():
    render = sim_utils.RenderCfg(enable_reflections=True, enable_global_illumination=True, rendering_mode="quality")
    carb.settings.get_settings().set_float("/rtx/translucency/worldEps", 0.0)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device, render=render))
    row = (len(args.robots) - 1) * SPACING
    floor = sim_utils.CuboidCfg(  # static box instead of GroundPlaneCfg, which fetches a USD from Nucleus
        size=(60.0, row + 60.0, 0.02),  # past the horizon of every camera
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.56, 0.58)),
    )
    floor.func("/World/floor", floor, translation=(0.0, row / 2, -0.01))
    dome = sim_utils.DomeLightCfg(intensity=600.0)
    dome.func("/World/dome", dome)
    sun = sim_utils.DistantLightCfg(intensity=2500.0, angle=5.0)
    sun.func("/World/sun", sun, orientation=(0.9397, 0.2418, 0.2418, 0.0))  # 40 deg off vertical, for shadows

    from env.robot_manager.runtime_embodiment import resolve_overlay_dir

    robots, cameras = [], []
    for k, name in enumerate(args.robots):
        overlay_dir = resolve_overlay_dir(name)
        if overlay_dir is not None:
            cfg = import_module("env.robot_manager.robot_config._g1d_dexhands").get_config(name, directory=overlay_dir)
        else:
            cfg = import_module(f"env.robot_manager.robot_config.{name}").get_robot_config()
        if getattr(getattr(cfg, "spawn", None), "usd_dir", None):
            cfg.spawn.usd_dir = ensure_writable_usd_dir(cfg.spawn.usd_dir, name)
        pose = cfg.init_state.replace(pos=(0.0, k * SPACING, 0.0), rot=(1.0, 0.0, 0.0, 0.0))
        robot = Articulation(cfg.replace(prim_path=f"/World/robot_{k}", init_state=pose))
        # stand the robot on the floor: its lowest mesh point (a fixed base, so independent of the arm pose) at z=0;
        # the init state is applied at sim.reset()
        prim = sim.stage.GetPrimAtPath(f"/World/robot_{k}")
        bottom = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim)
        z_offset = -bottom.ComputeAlignedRange().GetMin()[2]
        robot.cfg.init_state = pose.replace(pos=(0.0, k * SPACING, z_offset))
        robots.append(robot)
        cam = Camera(prim_path=f"/World/camera_{k}", resolution=RESOLUTION)
        set_camera_view((3.0, k * SPACING - 2.0, 2.0), (0.0, k * SPACING, 0.8), camera_prim_path=cam.prim_path)
        cameras.append((cam, Path(args.image_dir) / name / "preview" / "sim.png"))

    sim.reset()
    for robot in robots:
        robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7])  # reset() leaves it where it spawned
        robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    for _ in range(60):  # hold the default pose while the scene settles
        for robot in robots:
            robot.set_joint_position_target(robot.data.default_joint_pos)
            robot.write_data_to_sim()
        sim.step(render=False)
        for robot in robots:
            robot.update(DT)
    for k, (robot, (cam, _), name) in enumerate(zip(robots, cameras, args.robots)):
        links = robot.data.body_pos_w[0].cpu().numpy()
        lo, hi = links.min(axis=0) - 0.12, links.max(axis=0) + 0.12
        lo[2] = max(lo[2], 0.0)
        if is_g1d_family(name):
            # Lock identical camera framing for every G1-D embodiment so cards align pixel-for-pixel.
            target = np.array([G1D_TARGET_X, k * SPACING, float(args.g1d_target_z)], dtype=np.float64)
            eye = target + VIEW * float(args.g1d_distance)
        else:
            centre = (lo + hi) / 2
            # Leave ~10% extra headroom at the top for card overlay pills on 16:9 cards.
            target = centre + np.array([0.0, 0.0, 0.10 * float(hi[2] - lo[2])], dtype=np.float64)
            eye = target + VIEW * 3.8 * float(np.linalg.norm(hi - lo))
        cam.initialize()
        cam.set_world_pose(eye, look_at(eye, target), camera_axes="world")
        print(
            f"{name}: links span {np.round(hi - lo, 3).tolist()} m "
            f"z=[{lo[2]:.3f}, {hi[2]:.3f}] target={np.round(target, 3).tolist()} eye={np.round(eye, 3).tolist()}"
        )
    for _ in range(40):  # let RTX accumulate
        sim.render()
    for cam, path in cameras:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cam.get_rgba()[:, :, :3]).save(path)
        print(f"image: {path}")


try:
    main()
    failed = False
except Exception:
    traceback.print_exc()
    failed = True
sys.stdout.flush()
sys.stderr.flush()
os._exit(1 if failed else 0)  # app.close() hangs once a camera render product exists, and Kit eats exit codes
