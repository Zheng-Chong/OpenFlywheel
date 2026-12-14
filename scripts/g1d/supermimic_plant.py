"""Physics server for the SuperMimic whole-body controller on the G1-D: this repo's PhysX robot in place of the MuJoCo
one the controller was trained in, stepped by SuperMimic's own evaluator (supermimic
`src/supermimic/scripts/eval_g1d_platform.py --plant platform`), which runs the policy and scores the episodes.

`--num_envs` copies of an env cfg's robot (default the gloved Wuji Hand 2.1 G1-D), built as this repo builds it (robot
config and robot yml, sim config, BaseEnv's PhysX settings), alone on a ground plane, with the robot yml's `wbc_s0`
on: the arms get the drives the controller was trained with (g1d_spec.WBC_ARM_DRIVES). The chassis, column and waist
are main's real-robot sysid.

The controller runs at 50 Hz: an action is 0.02 s of physics (6 steps of 1/300 s). The arms and waist hold the action's
targets throughout, as the real motors hold a command until the next; before every physics step the waist, column and
chassis get the robot class's body_targets with the physics dt, as RobotManager.control_robot gives them. Two things
main does not model, as SuperMimic trains them:
- `--lift_ff` (on): the column holds its load like the real lead screw. Each slide gets its weight as an effort
  feed-forward, measured at startup from its sag on the drive alone (without it the gloved robot's column sits 5.4 mm
  low).
- `--start_speed` (on): a reset starts the chassis response at the reset state's speed, as if it had been driving at
  it; main's reset_body_state starts it at rest.

    PYTHONPATH=.:XPolicyLab ofw-sim python scripts/g1d/supermimic_plant.py --num_envs 250 --port 7311 --headless

Protocol (multiprocessing.connection on 127.0.0.1, authkey b"supermimic-plant"; arrays as float64 bytes after a JSON
header): `hello` -> joint names of the state rows; `reset` env_ids + (n, 2, J) positions and velocities; `step` +
(num_envs, 19) [16 upper targets (UPPER), vx m/s, wz rad/s, column height m] -> (2, 2, num_envs, J) positions and
velocities after the action's last two physics steps; `close`.
"""

import argparse
import collections
import json
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--env_cfg_type", default="g1d_wuji_hand2_1_with_glove")
parser.add_argument("--num_envs", type=int, required=True)
parser.add_argument("--port", type=int, default=0)
parser.add_argument("--lift_ff", type=int, default=1)
parser.add_argument("--start_speed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402
import torch  # noqa: E402

from env.environment.base_env import BaseEnv  # noqa: E402
from env.global_configs import ENV_CONFIG_PATH  # noqa: E402
from env.robot_manager.robot_manager import RobotManager  # noqa: E402

BASE = ["base_x_joint", "base_y_joint", "base_yaw_joint"]
LIFT = ["LZ_mt_Joint", "LZ_it_Joint"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
UPPER = ["Yaw_Joint", "torso_Joint"] + [f"{side}_{j}_joint" for side in ("left", "right") for j in ARM]
STATE = BASE + LIFT + UPPER  # SuperMimic's joint order
DT = 0.02  # SuperMimic's control step


class PlantEnv(BaseEnv):
    """BaseEnv with the robot's scene cfg plus a ground plane: the platform's simulation without its scene."""


def build():
    env_cfg = OmegaConf.load(os.path.join(ENV_CONFIG_PATH, f"{args.env_cfg_type}.yml"))
    sim_cfg = OmegaConf.load(os.path.join(ENV_CONFIG_PATH, "sim", f"{env_cfg.config.sim}.yml"))
    robot_cfg = OmegaConf.load(os.path.join(ENV_CONFIG_PATH, "robot", f"{env_cfg.config.robot}.yml"))
    with open_dict(sim_cfg):
        sim_cfg.scene.num_envs = args.num_envs
        sim_cfg.seed = 0
    with open_dict(robot_cfg):
        robot_cfg.robots[0].wbc_s0 = True
    rm = RobotManager(args.num_envs, sim_cfg.scene.env_spacing, robot_cfg, sim_cfg.dt, sim_cfg.get("device", "cpu"))
    from isaaclab.assets import AssetBaseCfg
    import isaaclab.sim as sim_utils

    scene_cfg = rm._get_SceneCfg(num_envs=args.num_envs, env_spacing=sim_cfg.scene.env_spacing)
    scene_cfg.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    env = PlantEnv(sim_cfg, app=app, interactiveSceneCfg=scene_cfg)
    env.reset()
    import carb

    # Writing every link pose back to USD is ~99% of a step here, and nothing reads the stage.
    settings = carb.settings.get_settings()
    for key in ("updateToUsd", "updateVelocitiesToUsd", "updateParticlesToUsd", "updateResidualsToUsd"):
        settings.set_bool(f"/physics/{key}", False)
    return env, rm


class Plant:
    def __init__(self, env, rm):
        self.env, self.robot = env, rm.robot_list[0]
        self.art = art = env.sim.scene["robot0"]
        assert self.robot.mobile and self.robot.body_sysid, (self.robot.mobile, self.robot.body_sysid)
        names = art.joint_names
        self.state = [names.index(n) for n in STATE]
        self.upper = [names.index(n) for n in UPPER]
        self.body = [names.index(n) for n in self.robot.body_joints_name]  # waist (yaw, pitch), lift, base
        self.lift = [names.index(n) for n in LIFT]
        self.hand = [i for i in range(len(names)) if i not in self.state]
        lo, hi = art.data.joint_pos_limits[0, self.hand].unbind(-1)
        self.hand_target = torch.zeros(len(self.hand), device=art.device).clamp(lo, hi)  # fingers at mechanical zero
        self.physics_dt = env.sim.cfg.sim.dt * env.sim.cfg.decimation
        self.substeps = round(DT / self.physics_dt)
        assert abs(self.substeps * self.physics_dt - DT) < 1e-9, self.physics_dt
        self.lift_ff = torch.zeros(art.num_instances, len(LIFT), device=art.device)
        self.steps, self.step_time = 0, 0.0
        self.report()
        if args.lift_ff:
            self.measure_lift_ff()

    def report(self):
        art, d = self.art, self.art.data
        print(
            f"[plant] {args.env_cfg_type}: {art.num_instances} envs, {len(art.joint_names)} joints "
            f"({len(self.hand)} hand), {self.substeps} physics steps per action, self-collisions "
            f"{art.cfg.spawn.articulation_props.enabled_self_collisions}, lift_ff {args.lift_ff}, "
            f"start_speed {args.start_speed}",
            flush=True,
        )
        for name in ("joint_stiffness", "joint_damping", "joint_effort_limits", "joint_armature", "joint_vel_limits"):
            value = getattr(d, name, None)
            if value is not None:
                row = value[0, self.state].cpu().numpy()
                print(f"[plant] {name}: " + " ".join(f"{n}={v:.4g}" for n, v in zip(STATE, row)), flush=True)
        masses = getattr(d, "default_mass", None)
        if masses is None:
            masses = art.root_physx_view.get_masses()
        print(f"[plant] total mass {float(masses[0].sum()):.3f} kg", flush=True)

    def measure_lift_ff(self):
        """Hold the start pose, column mid-stroke, on the drives alone, then with stiffness x sag as the feed-forward:
        the two sags give each slide's weight on the drive's effective stiffness (PhysX's comes out up to ~10% softer
        than the drive's stiffness). A third hold with the weight as the feed-forward checks the sag is gone."""
        art = self.art
        hold = art.data.joint_pos.clone()
        hold[:, self.hand] = self.hand_target
        hold[:, self.lift] = 0.1  # 0.2 m column, off the lower limit
        kp = art.data.joint_stiffness[:, self.lift]
        for rnd in range(3):
            art.write_joint_state_to_sim(hold, torch.zeros_like(hold))
            art.set_joint_position_target(hold)
            art.set_joint_velocity_target(torch.zeros_like(hold))
            art.set_joint_effort_target(self.lift_ff, joint_ids=self.lift)
            for _ in range(300):
                self.env.sim_step(render=False)
            sag = hold[:, self.lift] - art.data.joint_pos[:, self.lift]
            print(f"[plant] lift sag, hold {rnd} (mm, env 0): " + " ".join(f"{1e3 * float(x):.3f}" for x in sag[0]))
            if rnd == 0:
                sag0, self.lift_ff = sag, kp * sag
            elif rnd == 1:
                # weight = effective stiffness x first sag; guard zero sag when gravity is disabled
                denom = sag0 - sag
                self.lift_ff = torch.where(denom.abs() > 1e-9, self.lift_ff * sag0 / denom, self.lift_ff)
                print("[plant] lift feed-forward (N, env 0): " + " ".join(f"{float(x):.1f}" for x in self.lift_ff[0]))
        art.write_joint_state_to_sim(hold, torch.zeros_like(hold))

    def _tensor(self, x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.art.device)

    def _start_chassis(self, env_idx, speed):
        """Set the chassis response (dead-time queue, slew and lag states) as if it had been driving at `speed`
        ([vx, wz] in the chassis frame) for long; AxisResponseSim has no public way to start from a speed."""
        for sim, s in zip(self.robot._get_base_response(env_idx, self.physics_dt), speed):
            sim._queue = collections.deque([float(s) / sim.p.gain] * sim._delay_steps)
            sim.r = sim.y = float(s)

    def reset(self, env_ids, pos, vel):
        art, ids = self.art, torch.as_tensor(env_ids, device=self.art.device)
        q = art.data.joint_pos[ids].clone()
        qd = torch.zeros_like(q)
        q[:, self.state], qd[:, self.state] = self._tensor(pos), self._tensor(vel)
        q[:, self.hand] = self.hand_target
        art.write_joint_state_to_sim(q, qd, env_ids=ids)
        art.set_joint_position_target(q, env_ids=ids)  # body_targets restarts from the reset state
        art.set_joint_velocity_target(qd, env_ids=ids)
        self.robot.reset_body_state([int(e) for e in env_ids])
        if args.start_speed:
            for e, p, v in zip(env_ids, np.asarray(pos), np.asarray(vel)):
                yaw = p[2]
                self._start_chassis(int(e), (v[0] * np.cos(yaw) + v[1] * np.sin(yaw), v[2]))

    def step(self, command):
        art, robot = self.art, self.robot
        upper = self._tensor(command[:, :16])
        art.set_joint_position_target(upper, joint_ids=self.upper)
        art.set_joint_velocity_target(torch.zeros_like(upper), joint_ids=self.upper)
        body_command = [
            {"waist_joint_state": [c[1], c[0]], "lift_joint_state": [c[18]], "base_velocity": [c[16], c[17]]}
            for c in command
        ]
        out = np.zeros((2, 2, art.num_instances, len(STATE)))
        t0 = time.perf_counter()
        for k in range(self.substeps):
            # RobotManager.control_robot: body_targets from the measured body joints and their last targets
            q, target = (
                d[:, self.body].cpu().numpy().astype(np.float64)
                for d in (art.data.joint_pos, art.data.joint_pos_target)
            )
            pos, vel = zip(
                *(
                    robot.body_targets(c, target[e], q[e], self.physics_dt, env_idx=e)
                    for e, c in enumerate(body_command)
                )
            )
            art.set_joint_position_target(self._tensor(pos), joint_ids=self.body)
            art.set_joint_velocity_target(self._tensor(vel), joint_ids=self.body)
            self.env.sim_step(render=False)
            if k >= self.substeps - 2:
                out[k - self.substeps + 2, 0] = art.data.joint_pos[:, self.state].cpu().numpy()
                out[k - self.substeps + 2, 1] = art.data.joint_vel[:, self.state].cpu().numpy()
        self.steps += 1
        self.step_time += time.perf_counter() - t0
        if self.steps % 100 == 0:
            print(f"[plant] {self.steps} actions, {self.step_time / self.steps:.3f} s each", flush=True)
        return out


def serve(plant):
    from multiprocessing.connection import Listener

    with Listener(("127.0.0.1", args.port), authkey=b"supermimic-plant") as listener:
        print(f"[plant] listening on {listener.address[1]}", flush=True)
        with listener.accept() as conn:
            while True:
                head = json.loads(conn.recv_bytes())
                op = head["op"]
                if op == "hello":
                    conn.send_bytes(json.dumps({"joints": STATE, "num_envs": plant.art.num_instances}).encode())
                elif op == "reset":
                    n = len(head["env_ids"])
                    data = np.frombuffer(conn.recv_bytes(), dtype=np.float64).reshape(n, 2, len(STATE))
                    plant.reset(head["env_ids"], data[:, 0], data[:, 1])
                    conn.send_bytes(b"{}")
                elif op == "step":
                    command = np.frombuffer(conn.recv_bytes(), dtype=np.float64).reshape(-1, 19)
                    conn.send_bytes(plant.step(command).tobytes())
                elif op == "close":
                    break
                else:
                    raise ValueError(f"unknown op: {op!r}")


if __name__ == "__main__":
    env, rm = build()
    serve(Plant(env, rm))
    print("[plant] done", flush=True)
    os._exit(0)  # app.close() hangs on shutdown with nothing left to save
