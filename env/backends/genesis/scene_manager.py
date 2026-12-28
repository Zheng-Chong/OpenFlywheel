"""SceneManager of the Genesis backend implementing BaseSceneManager (env/backends/contracts.py)."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from typing import Any

from omegaconf import DictConfig, OmegaConf
import torch

from env import sim_backend
from env.assets.resolver import AssetResolver
from env.backends.genesis.objects import (
    GenesisArticulationObject,
    GenesisDynamicObject,
    GenesisGeometryObject,
    GenesisRigidObject,
    GenesisTable,
)
from env.scene_manager.layout_manager import LayoutManager
from env.seeding import seed_everywhere
from utils.path import deep_resolve_paths

logger = logging.getLogger(__name__)

LAYOUT_METADATA = (
    "Light",
    "Room",
    "Ground",
    "Background",
    "Table",
    "Robot",
    "Instruction",
    "Camera",
    "Imaging",
    "Generalization",
)
GLOBAL_CONFIG_KEYS = (
    "common",
    "deformable_material",
    "visual_material",
    "deformable_config",
    "particle_system",
    "particle_material",
    "garment_config",
    "fem_config",
)
CAPABILITY_BY_TYPE = {
    "rigid": "rigid",
    "dynamic": "rigid",
    "geometry": "rigid",
    "articulation": "articulation",
    "garment": "cloth",
    "cloth": "cloth",
    "fluid": "fluid",
    "deformable": "deformable",
    "granular": "granular",
}


def _plain(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=True)
    return dict(cfg) if cfg is not None else {}


class GenesisSceneManager:
    """Backend-agnostic scene manager over ``GenesisWorld`` using ``AssetResolver('genesis')``."""

    def __init__(
        self,
        num_envs: int,
        device,
        env_spacing: float,
        scene_config: DictConfig,
        task_config: DictConfig,
        use_fabric: bool = False,
        seeds_per_env: Sequence[int] | None = None,
        resolver: AssetResolver | None = None,
        experimental_continuum: bool | None = None,
    ):
        self.config = DictConfig({})
        self.background_config = DictConfig({})
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.env_spacing = float(env_spacing)
        self.use_fabric = bool(use_fabric)
        self.sim = None
        self.resolver = resolver or AssetResolver(sim_backend.GENESIS)
        self._experimental_continuum = experimental_continuum
        self._continuum_adapter: Any = None
        self.layout_manager = LayoutManager(
            num_envs=self.num_envs,
            env_spacing=self.env_spacing,
            seeds_per_env=seeds_per_env,
            scene_config=scene_config,
            task_config=task_config,
        )
        self.layout_manager.scene_manager = self
        self._seeds_per_env: list[int] | None = None
        if seeds_per_env is not None:
            self.update_env_seeds(seeds_per_env)
        self.env_roots = [f"/World/envs/env_{env_id}" for env_id in range(self.num_envs)]
        self._rigid_and_dynamic_objects: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._articulation_objects: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._garment_objects: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._geometry_objects: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._fluid_objects: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._deformable_objects: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._tables: list[GenesisTable | None] = [None] * self.num_envs
        self._taken_paths: list[set[str]] = [set() for _ in range(self.num_envs)]
        self.pending_initialization: list[Any] = []
        self.setup_scene = False

    def is_path_taken(self, prim_path: str) -> bool:
        return any(prim_path in taken for taken in self._taken_paths)

    def update_env_seeds(self, seeds: Sequence[int] | None):
        if seeds is None:
            self._seeds_per_env = None
            return
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.num_envs:
            raise ValueError(f"seed list length {len(seed_list)} does not match num_envs {self.num_envs}.")
        self._seeds_per_env = seed_list
        self.layout_manager.update_env_seeds(seeds)

    def _set_env_seed(self, env_id: int) -> None:
        if self._seeds_per_env is None:
            return
        if env_id >= len(self._seeds_per_env):
            raise IndexError(f"Requested env_id {env_id} exceeds configured seeds (len={len(self._seeds_per_env)}).")
        seed_everywhere(self._seeds_per_env[env_id])

    def _world(self):
        return self.sim.world

    def _ensure_table(self, env_id: int) -> None:
        env_cfg = self.config.get(f"env{env_id}") or {}
        if table_cfg := env_cfg.get("Table"):
            self._tables[env_id] = GenesisTable(self._world(), "Table", _plain(table_cfg))
            return
        # LayoutManager.load_saved_layout() pops Room.table_height into layout_manager.table_info[env_id]["height"].
        room_cfg = env_cfg.get("Room") or {}
        th = room_cfg.get("table_height")
        if th is None and env_id < len(self.layout_manager.table_info):
            th = (self.layout_manager.table_info[env_id] or {}).get("height")
        if th is not None:
            th_f = float(th)
            thickness = 0.05
            # Keep Y-span in [-0.605, -0.005] so the tabletop clears G1-D's waist column at y = -0.73.
            synth_table = {
                "default_pos": [0.0, -0.305, th_f - thickness * 0.5],
                "default_ori": [1.0, 0.0, 0.0, 0.0],
                "scale": [1.2, 0.60, thickness],
            }
            self._tables[env_id] = GenesisTable(self._world(), "Table", synth_table)

    def initialize(self, sim):
        self.sim = sim
        self.env_origins = self.sim.scene.env_origins
        self.background_config = self.layout_manager.select_background()
        for env_idx in range(self.num_envs):
            self.config[f"env{env_idx}"] = self.layout_manager.load_saved_layout(env_idx)
        for env_idx in range(self.num_envs):
            self._set_env_seed(env_idx)
            self._ensure_table(env_idx)
            self.spawn_scene_objects(env_id=env_idx, exclude_types=["articulation"])
        self.setup_scene = True

    def post_init(self):
        for env_id in range(self.num_envs):
            for obj_dict in (
                self._rigid_and_dynamic_objects[env_id],
                self._articulation_objects[env_id],
                self._garment_objects[env_id],
                self._fluid_objects[env_id],
                self._deformable_objects[env_id],
            ):
                for obj in obj_dict.values():
                    obj.initialize()

    def reload_scene(self):
        logger.info("Resetting all Genesis environments")
        self.post_init()
        self.reload_envs(list(range(self.num_envs)))
        self.setup_scene = False

    def reload_envs(self, env_ids: Sequence[int]):
        if self.background_config is not None and not self.setup_scene:
            self.background_config = self.layout_manager.select_background()
        env_ids = [int(e) for e in env_ids]
        for env_id in env_ids:
            self._set_env_seed(env_id)
            self.reload_env_scene(env_id)
        self.sim.compile()
        for obj in self.pending_initialization:
            obj.initialize()
        self.pending_initialization.clear()
        self.sim.sim_step(render=False)

    def apply_saved_poses(self, env_idx_list: list[int]):
        for env_idx in env_idx_list:
            if self._tables[env_idx] is not None:
                self._tables[env_idx].apply_saved_pose()
            for obj_dict in self._collections(env_idx):
                for obj in obj_dict.values():
                    obj.apply_saved_pose()

    def _collections(self, env_id: int):
        return (
            self._rigid_and_dynamic_objects[env_id],
            self._articulation_objects[env_id],
            self._geometry_objects[env_id],
            self._garment_objects[env_id],
            self._fluid_objects[env_id],
            self._deformable_objects[env_id],
        )

    def reload_env_scene(self, env_id: int, object_types: list[str] | None = None):
        if not self.setup_scene:
            self.config[f"env{env_id}"] = self.layout_manager.load_saved_layout(env_id)
        self._ensure_table(env_id)
        self.clear_scene_objects(env_id)
        self.spawn_scene_objects(env_id)

    def spawn_scene_objects(self, env_id: int, exclude_types: list[str] | None = None):
        if not self.config:
            return
        objects_cfg = self.config.get(f"env{env_id}", None)
        if objects_cfg is None:
            return
        exclude_types = exclude_types or []
        for physics_type in objects_cfg:
            if physics_type in LAYOUT_METADATA:
                continue
            for cat_name in objects_cfg[physics_type]:
                if cat_name in GLOBAL_CONFIG_KEYS:
                    continue
                self.spawn_category_objects(env_id, cat_name, objects_cfg[physics_type][cat_name], exclude_types)

    def spawn_category_objects(self, env_id: int, cat_name, cat_cfg, exclude_types: list[str] | None = None):
        exclude_types = exclude_types or []
        for inst_cfg in cat_cfg:
            deep_resolve_paths(inst_cfg)
            obj_type = inst_cfg.get("physics", {}).get("type", "rigid")
            if obj_type in exclude_types:
                continue
            obj = self.create_scene_object(env_id, inst_cfg, obj_type)
            if obj is not None:
                self.register_scene_object(inst_cfg.get("inst_name"), env_id, obj, obj_type)
                self.pending_initialization.append(obj)

    def create_scene_object(self, env_id: int, inst_cfg, obj_type: str):
        cap = CAPABILITY_BY_TYPE.get(obj_type)
        if cap is None:
            raise ValueError(f"Invalid object type: {obj_type!r}")
        if cap in ("fluid", "cloth", "deformable"):
            from env.backends.genesis.continuum import GenesisContinuumAdapter, experimental_continuum_enabled
            from env.backends.protocol import ContinuumMaterialSpec

            if not experimental_continuum_enabled(self._experimental_continuum):
                sim_backend.require_capabilities([cap], sim_backend.GENESIS)
            if self._continuum_adapter is None:
                self._continuum_adapter = GenesisContinuumAdapter(
                    self._world(),
                    experimental=self._experimental_continuum,
                )
            cfg = _plain(inst_cfg)
            physics = cfg.get("physics", {}) or {}
            mat = ContinuumMaterialSpec(
                domain=cap,
                solver=physics.get("solver"),
                density=float(physics.get("density", 1000.0)),
                youngs_modulus=physics.get("youngs_modulus"),
                poissons_ratio=physics.get("poissons_ratio"),
            )
            prim_path = cfg["prim_path"]
            self._taken_paths[env_id].add(prim_path)
            if cap == "fluid":
                return self._continuum_adapter.spawn_fluid(
                    prim_path,
                    material=mat,
                    pos=cfg.get("default_pos", (0.0, 0.0, 0.0)),
                    config=cfg,
                )
            if cap == "cloth":
                return self._continuum_adapter.spawn_cloth(
                    prim_path,
                    material=mat,
                    asset_path=cfg.get("asset_path") or cfg.get("usd_path"),
                    pos=cfg.get("default_pos", (0.0, 0.0, 0.0)),
                    scale=cfg.get("scale", (1.0, 1.0, 1.0)),
                    config=cfg,
                )
            return self._continuum_adapter.spawn_deformable(
                prim_path,
                material=mat,
                asset_path=cfg.get("asset_path") or cfg.get("usd_path"),
                pos=cfg.get("default_pos", (0.0, 0.0, 0.0)),
                scale=cfg.get("scale", (1.0, 1.0, 1.0)),
                config=cfg,
            )

        sim_backend.require_capabilities([cap], sim_backend.GENESIS)

        cfg = _plain(inst_cfg)
        asset_path = cfg.get("asset_path")
        asset_dir = cfg.get("asset_dir")
        if asset_dir:
            resolved = self.resolver.resolve_object(asset_dir, allow_missing=True)
            asset_path = resolved.path or asset_path
        elif not asset_path:
            asset_path = cfg.get("usd_path")

        physics = cfg.get("physics", {}) or {}
        visual = cfg.get("visual", {}) or {}
        scale = cfg.get("scale", (1.0, 1.0, 1.0))
        color = visual.get("color")
        friction = physics.get("static_friction")
        mass = physics.get("mass")

        if obj_type == "rigid":
            cls, kind, fixed = GenesisRigidObject, "urdf", False
        elif obj_type == "dynamic":
            cls, kind, fixed = GenesisDynamicObject, "urdf", False
        elif obj_type == "geometry":
            cls, kind, fixed = GenesisGeometryObject, "mesh", True
        elif obj_type == "articulation":
            cls, kind, fixed = GenesisArticulationObject, "urdf", bool(physics.get("fixed_base", False))
        else:
            raise NotImplementedError(f"Genesis backend does not support object type {obj_type!r}")

        if asset_path and asset_path.lower().endswith((".glb", ".gltf", ".obj")):
            kind = "mesh"
        elif not asset_path:
            kind = "box"

        prim_path = cfg["prim_path"]
        self._taken_paths[env_id].add(prim_path)
        return cls(
            self._world(),
            prim_path,
            asset_path,
            DictConfig(cfg),
            self.env_origins[env_id],
            cfg.get("default_pos", (0.0, 0.0, 0.0)),
            cfg.get("default_ori", (1.0, 0.0, 0.0, 0.0)),
            scale,
            env_id=env_id,
            kind=kind,
            fixed=fixed,
            size=tuple(float(v) for v in scale) if kind == "box" else None,
            color=color,
            friction=friction,
            mass=mass,
        )

    def register_scene_object(self, obj_key, env_id: int, obj, obj_type: str):
        if obj_type in ("rigid", "dynamic"):
            self._rigid_and_dynamic_objects[env_id][obj_key] = obj
        elif obj_type == "articulation":
            self._articulation_objects[env_id][obj_key] = obj
        elif obj_type == "geometry":
            self._geometry_objects[env_id][obj_key] = obj
        elif obj_type in ("garment", "cloth"):
            self._garment_objects[env_id][obj_key] = obj
        elif obj_type == "fluid":
            self._fluid_objects[env_id][obj_key] = obj
        elif obj_type == "deformable":
            self._deformable_objects[env_id][obj_key] = obj

    def clear_scene_objects(self, env_id: int, exclude_types: list[str] | None = None):
        for obj_dict in self._collections(env_id):
            for obj in obj_dict.values():
                obj.destroy()
            obj_dict.clear()

    def relocate_stale_objects(self, env_id: int, obj_types: list[str] | None = None):
        for obj_dict in self._collections(env_id):
            for obj in obj_dict.values():
                obj.relocate_offscreen()

    def is_global_config_key(self, key: str) -> bool:
        return key in GLOBAL_CONFIG_KEYS

    def get_objects(self, env_ids=None, object_name=None, object_type=None) -> dict[str, Any]:
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        result: dict[str, Any] = {}
        for collection_type, env_dict_list in self._get_object_collections_by_type(object_type).items():
            for env_id in env_ids:
                if env_id >= len(env_dict_list):
                    continue
                for obj_key, obj in env_dict_list[env_id].items():
                    if object_name is None or obj_key == object_name:
                        result[f"env{env_id}_{collection_type}_{obj_key}"] = obj
        return result

    def _get_object_collections_by_type(self, object_type):
        all_collections = {
            "rigid": self._rigid_and_dynamic_objects,
            "dynamic": self._rigid_and_dynamic_objects,
            "articulation": self._articulation_objects,
            "garment": self._garment_objects,
            "cloth": self._garment_objects,
            "geometry": self._geometry_objects,
            "fluid": self._fluid_objects,
            "deformable": self._deformable_objects,
        }
        if object_type is None:
            return {
                "rigid": self._rigid_and_dynamic_objects,
                "articulation": self._articulation_objects,
                "garment": self._garment_objects,
                "geometry": self._geometry_objects,
                "fluid": self._fluid_objects,
                "deformable": self._deformable_objects,
            }
        if object_type in all_collections:
            return {object_type: all_collections[object_type]}
        return {}

    def close(self):
        self.layout_manager.close()
        for env_id in range(self.num_envs):
            for obj_dict in self._collections(env_id):
                obj_dict.clear()
            self._tables[env_id] = None
