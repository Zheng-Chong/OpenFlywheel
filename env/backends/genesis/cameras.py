"""Camera and capture managers for the Genesis backend implementing CameraHandle."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
from omegaconf import OmegaConf

from env.camera_manager.camera_pose import (
    REAL_MAP,
    intrinsics,
    layout_offset,
    pose_matrix,
    sample_camera_pose,
    split_camera_config,
)
from env.observation_manager.vision_utils import requested_depth_cameras
from env.seeding import seed_everywhere

DEPTH_ANNOTATORS = ("depth", "distance_to_image_plane")
RGB_ANNOTATORS = ("rgb", "rgba")


def _fovy(camera_type: str) -> float:
    _width, height = REAL_MAP[camera_type]["resolution"]
    fx = intrinsics(camera_type)[0, 0]
    return math.degrees(2 * math.atan(height / 2 / fx))


class GenesisCameraView:
    def __init__(self, world, name: str, resolution, env_origin, clipping_range=(0.01, 10.0)):
        self.world = world
        self.name = self.prim_path = name
        self._resolution = tuple(int(v) for v in resolution)
        self.clipping_range = tuple(float(v) for v in clipping_range)
        self.env_origin = np.asarray(env_origin, dtype=np.float64)

    def get_local_pose(self) -> tuple[np.ndarray, np.ndarray]:
        cam = self.world.cameras[self.name]
        return np.asarray(cam["pos"], dtype=np.float64), np.asarray(cam["quat"], dtype=np.float64)

    def get_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        if hasattr(self.world, "camera_world_pose"):
            pos, quat = self.world.camera_world_pose(self.name)
            return pos + self.env_origin, quat
        pos, quat = self.get_local_pose()
        return pos + self.env_origin, quat


class GenesisCameraManager:
    def __init__(self, num_envs: int, camera_config, device, seeds_per_env: Sequence[int] | None = None):
        self.num_envs = int(num_envs)
        self.num_cams = 1
        self.camera_config = camera_config
        self.init_config = camera_config
        self.device = device
        self.sim = None
        self.cameras: list[list[GenesisCameraView]] = []
        self.cameras_xform = self.cameras
        self.camera_names: list[list[str]] = []
        self.camera_poses: list[list[tuple[np.ndarray, np.ndarray]]] = []
        self.layout_offsets = None
        self._seeds_per_env: list[int] | None = None
        self.update_env_seeds(seeds_per_env)

    def update_env_seeds(self, seeds):
        if seeds is None:
            self._seeds_per_env = None
            return
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.num_envs:
            raise ValueError(f"seed list length {len(seed_list)} does not match num_envs {self.num_envs}.")
        self._seeds_per_env = seed_list

    def _set_env_seed(self, env_id: int) -> None:
        if self._seeds_per_env is not None:
            seed_everywhere(self._seeds_per_env[env_id])

    def initialize(self, sim):
        self.sim = sim
        self.create_cameras()
        if self._seeds_per_env:
            seed_everywhere(self._seeds_per_env[0])

    def create_cameras(self):
        self.camera_config, self.random_config = split_camera_config(self.init_config)
        self.cameras.clear()
        self.camera_names.clear()
        for env_id in range(self.num_envs):
            origin = self.sim.scene.env_origins[env_id].cpu().numpy()
            self.cameras.append([])
            self.camera_names.append([])
            for camera_name, camera_config in self.camera_config.items():
                cam = camera_config.camera
                if cam.type not in REAL_MAP:
                    raise ValueError(f"Camera type {cam.type} not found in template map.")
                template = REAL_MAP[cam.type]
                if env_id == 0:
                    self.sim.world.cameras[camera_name] = {
                        "body": cam.get("mount_link"),
                        "pos": [0.0, 0.0, 1.0],
                        "quat": [1.0, 0.0, 0.0, 0.0],
                        "res": template["resolution"],
                        "fov": _fovy(cam.type),
                        "clipping": template.get("clipping_range", (0.01, 20.0)),
                    }
                clipping = template.get("clipping_range", (0.01, 10.0))
                view = GenesisCameraView(self.sim.world, camera_name, template["resolution"], origin, clipping)
                self.cameras[env_id].append(view)
                self.camera_names[env_id].append(camera_name)
            self.num_cams = len(self.camera_names[env_id])
        self.sim.compile()

    def post_init(self):
        pass

    def init_camera_pose(self, env_ids=None, use_randomization=True):
        env_id_iter = range(self.num_envs) if env_ids is None else [int(e) for e in env_ids]
        if len(self.camera_poses) != self.num_envs:
            self.camera_poses = [[] for _ in range(self.num_envs)]
        for env_id in env_id_iter:
            self._set_env_seed(env_id)
            self.camera_poses[env_id] = []
            for camera_name, camera_config in self.camera_config.items():
                offset = layout_offset(self.layout_offsets, env_id, camera_name)
                pos, quat = sample_camera_pose(
                    camera_name, camera_config, self.random_config, offset, use_randomization
                )
                pos = np.asarray(pos, dtype=np.float64)
                quat = np.asarray(quat, dtype=np.float64)
                quat = quat / max(float(np.linalg.norm(quat)), 1e-9)
                if env_id == 0:
                    self.sim.world.set_camera_pose(camera_name, pos, quat)
                self.camera_poses[env_id].append((pos, quat))

    def reset(self):
        self.init_camera_pose(env_ids=list(range(self.num_envs)))
        self.sim.sim_step(render=False)

    def get_camera_intrinsics(self, cam_id: int, env_id: int = 0):
        return intrinsics(self.camera_config[self.camera_names[env_id][cam_id]].camera.type)

    def get_camera_extrinsics(self, cam_id: int, env_id: int):
        pos, quat = self.cameras[env_id][cam_id].get_world_pose()
        return pose_matrix(pos, quat)

    def destroy(self):
        self.cameras.clear()
        self.camera_names.clear()
        self.camera_poses = []


class GenesisCaptureManager:
    """Capture manager emitting ``data[cam][annotator] = [{'data': array, 'info': {}} per env]``."""

    def __init__(self, num_envs: int, config, camera_manager: GenesisCameraManager, device):
        self.sim = None
        self.config = config
        self.camera_manager = camera_manager
        self.num_envs = int(num_envs)
        self.device = device
        self.annotator_type: list[list[str]] = []

    def initialize(self, sim):
        self.sim = sim
        self.num_cams = self.camera_manager.num_cams

    def init_cameras(self):
        annotators = OmegaConf.to_container(self.config.annotator, resolve=True) if "annotator" in self.config else None
        depth_sel = requested_depth_cameras(getattr(self, "_requested_depth_cameras", None))
        self.annotator_type = []
        names = self.camera_manager.camera_names[0]
        for camera_name in names:
            capture = (annotators or {}).get(camera_name, (annotators or {}).get("common"))
            types = []
            if capture and capture.get("enabled", False):
                for key, setting in capture.items():
                    if key == "enabled":
                        continue
                    if setting["type"] not in RGB_ANNOTATORS + DEPTH_ANNOTATORS:
                        raise NotImplementedError(f"Genesis backend: annotator {setting['type']!r} is not supported")
                    types.append(setting["type"])
            wants_depth = depth_sel is True or (isinstance(depth_sel, set) and camera_name in depth_sel)
            if wants_depth and not any(t in DEPTH_ANNOTATORS for t in types):
                types.append("distance_to_image_plane")
            self.annotator_type.append(types)

    def reset(self):
        self.init_cameras()

    def step(self, env_ids=None, cam_ids=None):
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        cam_ids = list(range(self.camera_manager.num_cams)) if cam_ids is None else list(cam_ids)
        data = []
        for cam_id in cam_ids:
            ann_list = self.annotator_type[cam_id]
            cam_data = {name: [] for name in ann_list}
            wants_rgb = any(a in RGB_ANNOTATORS for a in ann_list)
            wants_depth = any(a in DEPTH_ANNOTATORS for a in ann_list)
            cam_name = self.camera_manager.camera_names[0][cam_id]
            rgb_raw, depth_raw = self.sim.world.render_camera(cam_name, rgb=wants_rgb, depth=wants_depth)
            for _env_id in env_ids:
                for name in ann_list:
                    if name in DEPTH_ANNOTATORS:
                        d = np.asarray(depth_raw, dtype=np.float32)
                        if d.ndim == 2:
                            d = d[..., None]
                        cam_data[name].append({"data": d, "info": {}})
                    else:
                        rgb = np.asarray(rgb_raw, dtype=np.uint8)
                        if name == "rgba" and rgb.shape[-1] == 3:
                            alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
                            img = np.concatenate([rgb, alpha], axis=-1)
                        elif name == "rgb" and rgb.shape[-1] == 4:
                            img = rgb[..., :3]
                        else:
                            img = rgb
                        cam_data[name].append({"data": img, "info": {}})
            data.append(cam_data)
        return data

    def destroy(self):
        self.annotator_type = []
        self.sim = None
