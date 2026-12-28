"""Scene objects for the Genesis backend implementing SceneObjectHandle."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import torch

from env.scene_manager.layout_manager import LayoutManager

_FAR_CENTER = (100000.0, 100000.0, 100000.0)
_FAR_JITTER = 1000.0
_LOCAL_VERTS_CACHE: dict[tuple[str, tuple[float, float, float]], np.ndarray] = {}


def _quat_wxyz_to_rotmat(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _box_corners(size_xyz: tuple[float, float, float]) -> np.ndarray:
    hx, hy, hz = float(size_xyz[0]) * 0.5, float(size_xyz[1]) * 0.5, float(size_xyz[2]) * 0.5
    return np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float32,
    )


def _load_obj_vertices(path: Path) -> np.ndarray | None:
    verts = []
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.split()
                    if len(parts) >= 4:
                        verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    except OSError:
        return None
    return np.asarray(verts, dtype=np.float32) if verts else None


def _resolve_urdf_visual_mesh(urdf_path: Path) -> Path | None:
    try:
        root = ET.parse(urdf_path).getroot()
    except (OSError, ET.ParseError):
        return None
    for mesh_el in root.findall(".//visual//mesh"):
        fname = mesh_el.attrib.get("filename")
        if fname:
            p = Path(fname)
            cand = p if p.is_absolute() else (urdf_path.parent / p)
            if cand.is_file():
                return cand
    return None


def _load_local_vertices(
    asset_path: str | None,
    scale: list[float],
    physics_size: Any = None,
) -> np.ndarray:
    scale_key = (float(scale[0]), float(scale[1]), float(scale[2]))
    cache_key = (str(asset_path or ""), scale_key)
    if asset_path and cache_key in _LOCAL_VERTS_CACHE:
        return _LOCAL_VERTS_CACHE[cache_key]

    pts: np.ndarray | None = None
    if asset_path:
        ap = Path(asset_path)
        mesh_path: Path | None = None
        if ap.suffix.lower() == ".urdf" and ap.is_file():
            mesh_path = _resolve_urdf_visual_mesh(ap)
        elif ap.is_file():
            mesh_path = ap
        if mesh_path is not None:
            if mesh_path.suffix.lower() == ".obj":
                pts = _load_obj_vertices(mesh_path)
            else:
                try:
                    import trimesh

                    loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
                    if hasattr(loaded, "vertices") and len(loaded.vertices):
                        pts = np.asarray(loaded.vertices, dtype=np.float32)
                except Exception:  # noqa: BLE001
                    pts = None

    if pts is not None and len(pts):
        out = pts * np.asarray(scale_key, dtype=np.float32)
        _LOCAL_VERTS_CACHE[cache_key] = out
        return out
    if physics_size is not None and len(physics_size) == 3:
        return _box_corners((float(physics_size[0]), float(physics_size[1]), float(physics_size[2])))
    return _box_corners((scale_key[0] * 0.05, scale_key[1] * 0.05, scale_key[2] * 0.05))


def _far_pos() -> list[float]:
    return [c + random.uniform(-_FAR_JITTER, _FAR_JITTER) for c in _FAR_CENTER]


def _origin_list(env_origin: Any) -> list[float]:
    if isinstance(env_origin, torch.Tensor):
        return env_origin.detach().cpu().numpy().tolist()
    return list(env_origin)


class GenesisSceneObject:
    """One scene object registered in ``GenesisWorld`` for ``env_id``."""

    def __init__(
        self,
        world: Any,
        prim_path: str,
        asset_path: str | None,
        inst_config: Any,
        env_origin: Any,
        default_pos,
        default_ori,
        scale,
        *,
        env_id: int = 0,
        kind: str = "urdf",
        fixed: bool = False,
        size=None,
        color=None,
        friction: float | None = None,
        mass: float | None = None,
    ):
        self.world = world
        self.env_id = int(env_id)
        self._prim_path = self.usd_prim_path = self.prim_path = prim_path
        parts = prim_path.split("/")
        self.category_name, self.instance_name = parts[-2], parts[-1]
        self.name = self.instance_name
        self.asset_path = asset_path
        self.usd_path = asset_path
        self.instance_config = inst_config
        self.visual_config = inst_config.get("visual", {}) or {}
        self.physics_config = inst_config.get("physics", {}) or {}
        self.env_origin = _origin_list(env_origin)
        self.default_pos = [float(v) for v in default_pos]
        self.default_ori = [float(v) for v in default_ori]
        self.scale = [float(v) for v in scale]
        self.item = f"{self.category_name}.{self.instance_name}"
        world.add_item(
            self.item,
            kind=kind,
            asset_path=asset_path,
            size=size,
            scale=self.scale,
            fixed=fixed,
            pos=self.default_pos,
            quat=self.default_ori,
            color=color,
            friction=friction,
            mass=mass,
        )

    def initialize(self) -> None:
        pass

    def _get_object_transform(self, device=None):
        pos, quat = self.world.item_pose(self.item, env_id=self.env_id)
        dev = device or "cpu"
        return (
            torch.tensor(pos, dtype=torch.float32, device=dev),
            torch.tensor(quat, dtype=torch.float32, device=dev),
            dev,
        )

    def get_local_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.world.item_pose(self.item, env_id=self.env_id)

    def get_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pos, quat = self.get_local_pose()
        return pos + np.asarray(self.env_origin, dtype=np.float64), quat

    def get_state(self, is_relative: bool = False) -> dict[str, torch.Tensor]:
        pos, quat = self.get_local_pose() if is_relative else self.get_world_pose()
        return {"root_pose": torch.tensor(np.concatenate([pos, quat]), dtype=torch.float32)}

    def set_local_pose(self, translation=None, orientation=None) -> None:
        pos, quat = self.get_local_pose()
        self.world.set_item_pose(
            self.item,
            pos if translation is None else list(translation),
            quat if orientation is None else list(orientation),
            env_id=self.env_id,
        )

    def apply_saved_pose(self) -> None:
        self.set_local_pose(self.default_pos, self.default_ori)

    def relocate_offscreen(self) -> None:
        self.set_local_pose(_far_pos(), self.default_ori)

    def destroy(self) -> None:
        self.world.remove_item(self.item)

    def sample_mesh_vertices(self):
        pos, quat = self.get_world_pose()
        local_pts = _load_local_vertices(self.asset_path, self.scale, self.physics_config.get("size"))
        rot = _quat_wxyz_to_rotmat(quat)
        world_pts = (local_pts.astype(np.float64) @ rot.T + np.asarray(pos, dtype=np.float64)).astype(np.float32)
        return world_pts, local_pts, pos.astype(np.float32), quat.astype(np.float32)

    def sample_mesh_triangles(self) -> np.ndarray:
        world_pts, _, _, _ = self.sample_mesh_vertices()
        if len(world_pts) >= 3:
            mn = world_pts.min(axis=0)
            mx = world_pts.max(axis=0)
            corners = np.array(
                [
                    [mn[0], mn[1], mn[2]],
                    [mx[0], mn[1], mn[2]],
                    [mx[0], mx[1], mn[2]],
                    [mn[0], mx[1], mn[2]],
                    [mn[0], mn[1], mx[2]],
                    [mx[0], mn[1], mx[2]],
                    [mx[0], mx[1], mx[2]],
                    [mn[0], mx[1], mx[2]],
                ],
                dtype=np.float32,
            )
        else:
            corners = world_pts
        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
            ],
            dtype=np.int64,
        )
        return corners[faces]

    def get_bbox(self, is_relative: bool = True):
        """Return ``(pos, ori_world, [xmin, ymin, zmin, xmax, ymax, zmax])`` matching Isaac & MuJoCo."""
        _world_pts, local_pts, pos_world, ori_world = self.sample_mesh_vertices()
        if pos_world is None or len(local_pts) == 0:
            return None, None, None
        pos = np.subtract(pos_world, self.env_origin) if is_relative else pos_world
        return pos, ori_world, np.concatenate([local_pts.min(axis=0), local_pts.max(axis=0)])


class GenesisRigidObject(GenesisSceneObject):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_name, self.model_id = LayoutManager.decode_inst_name(self.instance_name)
        raw_mass = self.physics_config.get("mass", 0.5)
        self.mass = min(float(raw_mass), float(self.physics_config.get("mass_cap", 0.5)))
        if self.mass <= 0.0:
            self.mass = 0.05


class GenesisDynamicObject(GenesisSceneObject):
    pass


class GenesisGeometryObject(GenesisSceneObject):
    def __init__(self, *args, **kwargs):
        kwargs["fixed"] = True
        super().__init__(*args, **kwargs)


class GenesisArticulationObject(GenesisSceneObject):
    def get_joint_positions(self) -> np.ndarray:
        ent = self.world.item_entities.get(self.item)
        if ent is None or not hasattr(ent, "get_dofs_position"):
            return np.zeros(0, dtype=np.float32)
        raw = ent.get_dofs_position()
        return raw.detach().cpu().numpy().astype(np.float32) if hasattr(raw, "detach") else np.asarray(raw, np.float32)

    def set_joint_positions(self, q) -> None:
        ent = self.world.item_entities.get(self.item)
        if ent is not None and hasattr(ent, "set_dofs_position"):
            ent.set_dofs_position(np.asarray(q, dtype=np.float32))


class GenesisTable:
    def __init__(self, world: Any, name: str, cfg: dict[str, Any]):
        self.world = world
        self.name = name
        self.default_pos = [float(v) for v in cfg.get("default_pos", (0.0, 0.0, 0.0))]
        self.default_ori = [float(v) for v in cfg.get("default_ori", (1.0, 0.0, 0.0, 0.0))]
        size = tuple(float(v) for v in cfg.get("scale", (1.0, 1.0, 0.05)))
        world.add_item(
            name,
            kind="box",
            size=size,
            pos=self.default_pos,
            quat=self.default_ori,
            fixed=True,
            color=(0.72, 0.65, 0.55),
        )

    def apply_saved_pose(self) -> None:
        self.world.set_item_pose(self.name, self.default_pos, self.default_ori)

    def relocate_offscreen(self) -> None:
        self.world.set_item_pose(self.name, _far_pos(), self.default_ori)
