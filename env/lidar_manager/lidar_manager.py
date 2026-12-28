"""A lidar on the robot, only when the robot yml has one, e.g. `lidar: mid360` (env_cfg/lidar/template.py).

Isaac Sim's RTX lidar firing the real sensor's own scan pattern. Each render fires the rays due since the one before (at
most a frame of them), all from where the robot and the scene are at that render.

    for scan in env.lidar_manager.read():  # one per render since the last read, oldest first
        scan["xyz"], scan["offset_time"], ...  # as Livox's driver: lidar frame, (0, 0, 0) without a return
        scan["time"], scan["pos"], scan["quat"]  # physics time (s), the lidar's world pose (wxyz) at that render
"""

import collections
import os

import numpy as np

from env import sim_backend
from env.camera_manager.capture.render_sync import zero_delay_active, zero_delay_kit_args
from env.global_configs import ENV_CONFIG_PATH
from env_cfg.lidar.template import MOUNTS


def make_lidar_manager(robot_config, num_envs):
    """The lidar the robot yml asks for, None without."""
    for i, robot in enumerate(robot_config.get("robots") or []):
        if robot.get("lidar"):
            key = (robot["robot_name"], robot["lidar"])
            if key not in MOUNTS or num_envs != 1 or not sim_backend.supports("rtx_lidar"):
                raise ValueError(
                    f"no lidar for {key}: it takes one of {list(MOUNTS)}, a backend supporting rtx_lidar (isaacsim) and a single env"
                )
            return LidarManager(f"/World/envs/env_0/robot{i}", MOUNTS[key])
    return None


class LidarManager:
    def __init__(self, robot_path, mount):
        self.robot_path, self.mount, self.spec = robot_path, mount, mount["lidar"]
        with np.load(os.path.join(ENV_CONFIG_PATH, "lidar", self.spec["scan"])) as scan:
            self.azimuth, self.elevation = scan["azimuth"], scan["elevation"]  # of every ray, deg
        self.scans = collections.deque(maxlen=200)  # the oldest go when nobody reads

    def initialize(self, sim):
        from isaacsim.core.utils.extensions import enable_extension
        import omni.replicator.core as rep

        if not zero_delay_active():
            raise RuntimeError(f"the lidar needs each render's data at once; launch with: {zero_delay_kit_args()}")
        enable_extension("isaacsim.sensors.rtx")
        self.sim = sim.sim  # the SimulationContext
        n, (near, far) = self.spec["points_per_frame"], self.spec["range_m"]
        attributes = {
            "scanType": "SOLID_STATE",  # every render fires the whole table of n rays
            "scanRateBaseHz": 100,
            "numberOfEmitters": n,
            "numberOfChannels": n,
            "emitterState:s001:channelId": list(range(1, n + 1)),
            "emitterState:s001:fireTimeNs": [0] * n,
            "maxReturns": 1,
            "nearRangeM": near,
            "minDistBetweenEchosM": near,  # nothing nearer than this comes back, by default 0.4 m
            "farRangeM": far,
            "skipDroppingInvalidPoints": True,  # rays without a return stay in the output
            "rangeAccuracyM": 0.0,  # no noise of its own: _scan adds it
            "azimuthErrorStd": 0.0,
        }
        self.prim = rep.functional.create.omni_lidar(
            position=self.mount["position"],
            rotation=self.mount["rotation"],
            name="lidar",
            parent=f"{self.robot_path}/{self.mount['link']}",
            **{f"omni:sensor:Core:{key}": value for key, value in attributes.items()},
        )
        self._aim(0)
        self.product = rep.create.render_product(
            str(self.prim.GetPath()), (128, 128), render_vars=["GenericModelOutput", "RtxSensorMetadata"]
        )
        self.annotator = rep.AnnotatorRegistry.get_annotator("GenericModelOutput")
        self.annotator.attach([self.product.path])

    def reset(self):
        """Start over from the present physics time; from now on every render fires the lidar."""
        self.sim.render = self._render
        self.ray = self._now()  # the next one due, counted from physics time 0
        self.rng = np.random.default_rng(0)
        self.scans.clear()

    def destroy(self):
        vars(self.sim).pop("render", None)
        self.annotator.detach()
        self.product.destroy()

    def read(self):
        """The scans since the last read (module docstring)."""
        scans = list(self.scans)
        self.scans.clear()
        return scans

    def _now(self):
        return round(self.sim.current_time * self.spec["points_per_s"])

    def _render(self, *args, **kwargs):
        """In place of the simulation's own render()."""
        now, frame = self._now(), self.spec["points_per_frame"]
        due = min(now - self.ray, frame)
        if due > 0:
            self._aim(now - due)
        type(self.sim).render(self.sim, *args, **kwargs)
        # after an env reset the sensor gives nothing for a few renders: the rays stay due
        if due > 0 and self._output().numElements == frame:
            self.scans.append(self._scan(now - due, due))
            self.ray = now

    def _aim(self, ray):
        """Fill the table for the next render: the pattern from this ray on."""
        from pxr import Vt

        rays = np.arange(ray, ray + self.spec["points_per_frame"])
        azimuth = -self.azimuth.take(rays, mode="wrap")  # Isaac Sim 5.1 fires at minus the azimuth it is given
        elevation = self.elevation.take(rays, mode="wrap")
        for key, deg in (("azimuthDeg", azimuth), ("elevationDeg", elevation)):
            attribute = self.prim.GetAttribute(f"omni:sensor:Core:emitterState:s001:{key}")
            attribute.Set(Vt.FloatArray.FromNumpy(deg))

    def _output(self):
        from isaacsim.sensors.rtx import get_gmo_data

        self.data = self.annotator.get_data()  # kept: get_gmo_data only points into it
        return get_gmo_data(self.data)

    def _scan(self, ray, n):
        """What came back for the first n rays of the last render, which began at this ray of the pattern."""
        spec, out, rays = self.spec, self._output(), np.arange(ray, ray + n)
        az, el, distance, strength = (np.array(column[:n]) for column in (out.x, out.y, out.z, out.scalar))
        noise = self.rng.normal(size=(3, n))
        az, el = np.radians([az, el] + spec["angle_noise_deg"] * noise[:2])
        distance = np.where(distance > 0, distance + spec["range_noise_m"] * noise[2], 0)
        xyz = distance * [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        return {
            "xyz": xyz.T.astype(np.float32),
            "offset_time": (rays % spec["points_per_frame"] * (10**9 // spec["points_per_s"])).astype(np.uint32),
            "reflectivity": np.clip(255 * strength, 0, 255).astype(np.uint8),
            "tag": np.zeros(n, np.uint8),
            "line": (rays % spec["lines"]).astype(np.uint8),
            "time": self.sim.current_time,
            "pos": np.array(out.frameEnd.posM),
            "quat": np.roll(out.frameEnd.orientation, 1),  # from xyzw
        }
