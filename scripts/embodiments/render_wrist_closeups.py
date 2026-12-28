"""Render 512x512 wrist close-ups used as embodiment preview images.

One robot is spawned at its default pose. Each camera in the views JSON looks at a
point between ``{side}_wrist_yaw_link`` and the centroid of that hand's ``l_`` / ``r_``
links (Wuji-style names). Writes ``<image-dir>/<name>.png`` (``dorsal.png``,
``left.png``, ``right.png``, plus any extra views in the file).

The USD camera's default near plane is 1 m, which clips a wrist-scale view, so
every camera uses ``set_clipping_range(0.01, 100)``. ``get_rgba()`` stays empty for
the first few hundred frames; the script keeps rendering until every camera has
an image.

Usage (5090 Slurm compute node, from the repo; ``OFW_ROBOT_OVERLAY`` selects a
frozen revision, otherwise ``Assets/Robots/<robot>``):

    srun --gpus 1 python scripts/embodiments/render_wrist_closeups.py g1d_wuji_hand2_1_with_glove
    srun --gpus 1 python scripts/embodiments/render_wrist_closeups.py g1d_wuji_hand2_1 --image-dir /tmp/wrist-preview
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

_DEFAULT_VIEWS = Path(__file__).resolve().with_name("wrist_closeup_views.json")

parser = argparse.ArgumentParser(description="Render 512x512 wrist close-ups for an embodiment preview.")
parser.add_argument("robot", help="robot_name, as in env/robot_manager/robot_config/<robot_name>.py")
parser.add_argument(
    "--views",
    default=str(_DEFAULT_VIEWS),
    help="JSON list of cameras. Each item needs name, side (left|right), dir, and dist.",
)
parser.add_argument(
    "--image-dir",
    default=None,
    help="Output directory for <name>.png (default: real2sim/embodiments/<robot>/preview).",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app  # noqa: F841  # kept alive; app.close() hangs once a render product exists

from importlib import import_module  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402

import carb  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

DT = 1 / 60
RESOLUTION = (512, 512)
SETTLE_STEPS = 60
MAX_RENDER_FRAMES = 400
RGBA_READY_AFTER = 60
CLIP_NEAR = 0.01
CLIP_FAR = 100.0


def ensure_writable_usd_dir(usd_dir: str, robot_name: str) -> str:
    """Return a writable directory for URDF-to-USD conversion when Assets/Robots is read-only."""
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
    """(w, x, y, z) of a camera at ``eye`` looking at ``target`` (Isaac world axes: +X forward, +Z up)."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    left = np.cross([0.0, 0.0, 1.0], forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    rotation = np.stack([forward, left, up], axis=1)
    w = np.sqrt(max(1e-12, 1 + rotation[0, 0] + rotation[1, 1] + rotation[2, 2])) / 2
    return np.array(
        [
            w,
            (rotation[2, 1] - rotation[1, 2]) / (4 * w),
            (rotation[0, 2] - rotation[2, 0]) / (4 * w),
            (rotation[1, 0] - rotation[0, 1]) / (4 * w),
        ]
    )


def load_views(path: Path) -> list[dict]:
    views = json.loads(path.read_text())
    if not isinstance(views, list) or not views:
        raise ValueError(f"{path} must be a non-empty JSON list of camera views")
    for view in views:
        if not isinstance(view, dict):
            raise ValueError(f"view {view!r} must be an object")
        missing = [key for key in ("name", "side", "dir", "dist") if key not in view]
        if missing:
            raise ValueError(f"view {view.get('name', view)!r} missing {', '.join(missing)}")
        if view["side"] not in ("left", "right"):
            raise ValueError(f"view {view['name']!r} side must be 'left' or 'right'")
    return views


def main():
    views = load_views(Path(args.views))
    name = args.robot
    out_dir = Path(args.image_dir) if args.image_dir else Path("real2sim/embodiments") / name / "preview"
    render = sim_utils.RenderCfg(enable_reflections=True, enable_global_illumination=True, rendering_mode="quality")
    carb.settings.get_settings().set_float("/rtx/translucency/worldEps", 0.0)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device, render=render))
    floor = sim_utils.CuboidCfg(
        size=(60.0, 60.0, 0.02),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.56, 0.58)),
    )
    floor.func("/World/floor", floor, translation=(0.0, 0.0, -0.01))
    sim_utils.DomeLightCfg(intensity=600.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=600.0))
    sun = sim_utils.DistantLightCfg(intensity=2500.0, angle=5.0)
    sun.func("/World/sun", sun, orientation=(0.9397, 0.2418, 0.2418, 0.0))

    from env.robot_manager.runtime_embodiment import resolve_overlay_dir

    overlay_dir = resolve_overlay_dir(name)
    if overlay_dir is not None:
        cfg = import_module("env.robot_manager.robot_config._g1d_dexhands").get_config(name, directory=overlay_dir)
    else:
        cfg = import_module(f"env.robot_manager.robot_config.{name}").get_robot_config()
    if getattr(getattr(cfg, "spawn", None), "usd_dir", None):
        cfg.spawn.usd_dir = ensure_writable_usd_dir(cfg.spawn.usd_dir, name)
    pose = cfg.init_state.replace(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0))
    robot = Articulation(cfg.replace(prim_path="/World/robot_0", init_state=pose))
    prim = sim.stage.GetPrimAtPath("/World/robot_0")
    bottom = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim)
    robot.cfg.init_state = pose.replace(pos=(0.0, 0.0, -bottom.ComputeAlignedRange().GetMin()[2]))
    cams = [Camera(prim_path=f"/World/cam_{i}", resolution=RESOLUTION) for i, _view in enumerate(views)]
    sim.reset()
    robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    for _ in range(SETTLE_STEPS):
        robot.set_joint_position_target(robot.data.default_joint_pos)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(DT)

    names = list(robot.data.body_names)
    pos = robot.data.body_pos_w[0].cpu().numpy()
    for cam, view in zip(cams, views):
        side = view["side"]
        wrist = pos[names.index(f"{side}_wrist_yaw_link")]
        prefix = "l_" if side == "left" else "r_"
        hand_ids = [i for i, link_name in enumerate(names) if link_name.startswith(prefix)]
        if not hand_ids:
            raise RuntimeError(
                f"No {prefix}* links for the {side} close-up. These views are tuned for Wuji-style hand link names."
            )
        hand = pos[hand_ids].mean(axis=0)
        target = (
            wrist
            + float(view.get("frac", 0.3)) * (hand - wrist)
            + np.array([0.0, 0.0, float(view.get("dz", 0.0))])
            + np.asarray(view.get("off", [0.0, 0.0, 0.0]), dtype=np.float64)
        )
        direction = np.asarray(view["dir"], dtype=np.float64)
        eye = target + direction / np.linalg.norm(direction) * float(view["dist"])
        cam.initialize()
        cam.set_clipping_range(CLIP_NEAR, CLIP_FAR)
        if view.get("focal"):
            cam.set_focal_length(float(view["focal"]) / 10.0)
        cam.set_world_pose(eye, look_at(eye, target), camera_axes="world")
        print(
            f"view {view['name']}: wrist={np.round(wrist, 3).tolist()} "
            f"hand={np.round(hand, 3).tolist()} eye={np.round(eye, 3).tolist()}"
        )
    rendered = 0
    for rendered in range(1, MAX_RENDER_FRAMES + 1):
        sim.render()
        if rendered > RGBA_READY_AFTER and all(cam.get_rgba().ndim == 3 and cam.get_rgba().size for cam in cams):
            break
    print(f"rendered {rendered} frames")
    out_dir.mkdir(parents=True, exist_ok=True)
    for cam, view in zip(cams, views):
        path = out_dir / f"{view['name']}.png"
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
