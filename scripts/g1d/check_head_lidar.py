"""Check the G1-D's head lidar (robot yml `lidar: mid360`, env/lidar_manager) where every answer is known: the robot on
a ground plane with a box beside it, standing and moving, rendered at several intervals, noise off. There have to be
200,000 rays per second of physics, and each return in the direction Livox's pattern has for its ray, on the ground, the
box or the robot.

    PYTHONPATH=.:XPolicyLab ofw-sim python scripts/g1d/check_head_lidar.py --headless
"""

import argparse
import os
import sys
import traceback

from isaaclab.app import AppLauncher

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
add_zero_delay_kit_args(args)
app = AppLauncher(args).app

from isaaclab.assets import AssetBaseCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from env.environment.base_env import BaseEnv  # noqa: E402
from env.global_configs import ENV_CONFIG_PATH  # noqa: E402
from env.lidar_manager.lidar_manager import make_lidar_manager  # noqa: E402
from env.robot_manager.robot_manager import RobotManager  # noqa: E402

BOX, HALF = np.array([2.2, 0.6, 0.6]), np.array([0.3, 0.4, 0.6])  # center, half size (m)


class CheckEnv(BaseEnv):
    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        box = UsdGeom.Cube.Define(get_current_stage(), "/World/Box")  # +-1 m
        box.AddTranslateOp().Set(Gf.Vec3d(*BOX))
        box.AddScaleOp().Set(Gf.Vec3f(*HALF))
        self.lidar_manager.initialize(sim)


def build():
    sim_cfg = OmegaConf.load(os.path.join(ENV_CONFIG_PATH, "sim/g1d_sim_config.yml"))
    robot_cfg = OmegaConf.load(os.path.join(ENV_CONFIG_PATH, "robot/g1d_wuji_hand2_1_with_glove.yml"))
    sim_cfg.scene.num_envs, sim_cfg.seed, robot_cfg.robots[0].lidar = 1, 0, "mid360"
    robots = RobotManager(1, sim_cfg.scene.env_spacing, robot_cfg, sim_cfg.dt, sim_cfg.get("device", "cpu"))
    scene_cfg = robots._get_SceneCfg(num_envs=1, env_spacing=sim_cfg.scene.env_spacing)
    scene_cfg.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    env = CheckEnv(sim_cfg, app=app, interactiveSceneCfg=scene_cfg)
    lidar = env.lidar_manager = make_lidar_manager(robot_cfg, num_envs=1)
    lidar.spec = lidar.spec | {"range_noise_m": 0.0, "angle_noise_deg": 0.0}
    return env


def check(env, name, steps, move=1.0, idle=0):
    """100 renders, each after `steps` physics steps and followed by `idle` more renders without any."""
    sim, robot, lidar = env.sim.sim, env.sim.scene["robot0"], env.lidar_manager
    waist, chassis = (robot.joint_names.index(joint) for joint in ("Yaw_Joint", "base_x_joint"))
    lidar.read()
    start, first = sim.current_time, lidar.ray
    for _ in range(100):
        for _ in range(steps):
            t, target = sim.current_time - start, robot.data.default_joint_pos.clone()
            target[:, waist] = 0.8 * move * np.sin(np.pi * t)
            target[:, chassis] = 0.3 * move * np.sin(np.pi / 2 * t)
            robot.set_joint_position_target(target)
            env.sim_step(render=False)
        for _ in range(1 + idle):
            env.render()
    scans, due = lidar.read(), 200_000 * (sim.current_time - start)
    xyz = np.concatenate([scan["xyz"] for scan in scans])
    world = np.concatenate([Rotation.from_quat(np.roll(s["quat"], -1)).apply(s["xyz"]) + s["pos"] for s in scans])
    distance = np.linalg.norm(xyz, axis=1)
    hit = distance > 0
    rays = (first + np.flatnonzero(hit)) % len(lidar.azimuth)
    az, el = np.radians([lidar.azimuth[rays], lidar.elevation[rays]])
    pattern = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    off_deg = np.degrees(np.linalg.norm(xyz[hit] / distance[hit, None] - pattern, axis=1)).max()
    outside = np.abs(world[hit] - BOX) - HALF
    to_box = np.abs(np.linalg.norm(np.maximum(outside, 0), axis=1) + np.minimum(outside.max(axis=1), 0))
    to_ground = np.abs(world[hit, 2])
    off, far = np.minimum(to_box, to_ground), distance[hit] > 1.8  # nearer, it may be the robot's own body
    off_mm = 1e3 * off[far].max()
    on = [int(surface.sum()) for surface in (to_ground < 0.01, to_box < 0.01, ~far & (off > 0.01))]
    ok = abs(len(xyz) - due) < 2 and off_deg < 0.01 and off_mm < 10 and min(on) > 0
    result = f"{len(xyz)} rays for {due:.0f} due, {off_deg:.4f} deg off the pattern; {on} returns on ground, box, robot"
    print(f"[lidar] {'ok' if ok else 'WRONG'}: {name}: {result}, {off_mm:.3f} mm off", flush=True)
    return ok


def main():
    env, ok = build(), True
    for _ in range(2):
        env.reset()
        env.lidar_manager.reset()
        ok &= check(env, "standing, a render every 0.02 s", steps=6, move=0.0)
        ok &= check(env, "moving, every 1/30 s", steps=10)
        ok &= check(env, "moving, every 7/300 s, two idle renders after each", steps=7, idle=2)
    env.lidar_manager.destroy()
    print(f"[lidar] {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    os._exit(code)  # app.close() can hang
