from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, List

from isaacsim.core.utils.prims import delete_prim, is_prim_path_valid
from isaacsim.core.utils.stage import get_current_stage
from omegaconf import DictConfig
from pxr import Gf
import torch

from env import sim_backend
from env.environment.isaac.isaac_rl_env import IsaacRLEnv
from env.global_configs import *
from env.scene_manager.layout_manager import LayoutManager
from env.scene_manager.objects.articulation import ArticulationObject
from env.scene_manager.objects.background import Background
from env.scene_manager.objects.dynamic import DynamicObject
from env.scene_manager.objects.fluid import FluidObject
from env.scene_manager.objects.garment import GarmentObject
from env.scene_manager.objects.geometry import GeometryObject
from env.scene_manager.objects.granular import GranularObject
from env.scene_manager.objects.ground import Ground
from env.scene_manager.objects.light import Light
from env.scene_manager.objects.primitives import PRIMITIVE_MAP
from env.scene_manager.objects.rigid import RigidObject
from env.scene_manager.objects.room import Room
from env.scene_manager.objects.table import Table
from env.seeding import seed_everywhere
from utils.path import *

if TYPE_CHECKING:
    from env.backends.contracts import BaseSceneManager

LAYOUT_METADATA = (
    *("Light", "Room", "Ground", "Background", "Table"),
    *("Robot", "Instruction", "Task", "Camera", "Imaging", "Generalization"),
)


class SceneManager:
    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        env_spacing: float,
        scene_config: DictConfig,
        task_config: DictConfig,
        use_fabric: bool = False,
        seeds_per_env: Sequence[int] | None = None,
    ):
        """Initialize the SceneManager for managing multiple parallel environments and their objects.

        Args:
            num_envs: Number of parallel environments to manage
            config: Configuration dictionary containing environment and object parameters
            device: PyTorch device (CPU/GPU) for computations
            layout_manager: LayoutManager instance for position management
            use_fabric: Whether to use fabric physics engine
        """
        self.config = DictConfig({})
        self.background_config = DictConfig({})
        self.num_envs = num_envs
        self.device = torch.device(device)
        # GPU PhysX cannot add bodies to a running simulation, so rigid objects are spawned once and relocated; Newton
        # re-imports the stage on every reload, so they are respawned (as on CPU) and retired ones deleted, not hidden.
        self._newton = sim_backend.uses_newton()
        self._persistent_bodies = self.device.type == "cuda" and not self._newton
        self._delete_retired = self.device.type == "cuda" or self._newton
        self.env_spacing = env_spacing
        self.use_fabric = use_fabric
        self.stage = get_current_stage()
        self.sim: IsaacRLEnv | None = None
        self.layout_manager = LayoutManager(
            num_envs=num_envs,
            env_spacing=env_spacing,
            seeds_per_env=seeds_per_env,
            scene_config=scene_config,
            task_config=task_config,
        )
        self.layout_manager.scene_manager = self  # Provide reference to SceneManager for LayoutManager
        if seeds_per_env is not None:
            self.update_env_seeds(seeds_per_env)
        else:
            self._seeds_per_env = None

        # Environment roots and origins
        self.env_roots = [f"/World/envs/env_{env_id}" for env_id in range(num_envs)]

        # Object storage structure: [env_id][obj_key] = object
        self._rigid_and_dynamic_objects: List[Dict[str, Any]] = [{} for _ in range(num_envs)]
        self._articulation_objects: List[Dict[str, ArticulationObject]] = [{} for _ in range(num_envs)]
        self._garment_objects: List[Dict[str, GarmentObject]] = [{} for _ in range(num_envs)]
        self._geometry_objects: List[Dict[str, GeometryObject]] = [{} for _ in range(num_envs)]
        self._fluid_objects: List[Dict[str, FluidObject]] = [{} for _ in range(num_envs)]

        # Rooms and lights remain environment-specific
        self._rooms: List[Room | None] = [None] * num_envs
        self._tables: List[Any | None] = [None] * num_envs
        self._grounds: List[List[Ground]] = [[] for _ in range(num_envs)]
        self._lights: List[List[Light]] = [[] for _ in range(num_envs)]

        # Category counters managed by environment and category
        self._category_counters: Dict[int, Dict[str, int]] = {env_id: {} for env_id in range(num_envs)}
        # Background (shared across all environments)
        self._background: Background | None = None
        self.background_prim_path = "/World/background"
        self.pending_initialization = []
        self.spawnable_object_types = [
            "rigid",
            "articulation",
            "garment",
            "geometry",
            "fluid",
        ]

    def is_path_taken(self, prim_path: str) -> bool:
        return is_prim_path_valid(prim_path)

    def update_env_seeds(self, seeds: Sequence[int] | None):
        """Update per-environment seed list."""
        if seeds is None:
            self._seeds_per_env = None
            return
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.num_envs:
            raise ValueError(f"seed list length {len(seed_list)} does not match num_envs {self.num_envs}.")
        self._seeds_per_env = seed_list
        if self.layout_manager is not None:
            self.layout_manager.update_env_seeds(seeds)

    def initialize(self, sim: IsaacRLEnv):
        """Initialize the scene manager."""
        self.sim = sim
        self.env_origins = self.sim.scene.env_origins

        self._setup_background()
        for env_idx in range(self.num_envs):
            self.config[f"env{env_idx}"] = self.layout_manager.load_saved_layout(env_idx)

        for env_idx in range(self.num_envs):
            self._set_env_seed(env_idx)
            self.reload_room(env_idx)
            if self._persistent_bodies:
                # Create dynamic and articulation objects for CUDA
                self.spawn_scene_objects(
                    env_id=env_idx,
                    exclude_types=list(set(self.spawnable_object_types) - {"rigid", "articulation"}),
                )
            else:
                self.spawn_scene_objects(
                    env_id=env_idx,
                    exclude_types=list(set(self.spawnable_object_types) - {"articulation"}),
                )

        self.setup_scene = True

    def post_init(self):
        """Post-initialization logic.
        Initialize objects created in the initialize() method here.
        For CUDA devices, initialize rigid and articulation objects here.
        """
        if self._newton:  # reload_envs initializes them once the rebuilt model has their bodies
            return
        for env_id in range(self.num_envs):
            # Initialize rigid and articulation objects
            for obj_dict in [
                self._rigid_and_dynamic_objects[env_id],
                self._articulation_objects[env_id],
            ]:
                for obj in obj_dict.values():
                    obj.initialize()

    def _set_env_seed(self, env_id: int):
        if self._seeds_per_env is None:
            return
        if env_id >= len(self._seeds_per_env):
            raise IndexError(f"Requested env_id {env_id} exceeds configured seeds (len={len(self._seeds_per_env)}).")
        seed_everywhere(self._seeds_per_env[env_id])

    def reload_scene(self):
        """Reload all environments from saved eval layouts."""
        print("[INFO] Resetting all environments")
        if self.setup_scene:
            self.post_init()
        env_ids = torch.arange(self.num_envs, device=self.device)
        self.reload_envs(env_ids)
        self.setup_scene = False

    def reload_envs(self, env_ids: Sequence[int]):
        """Reload specified environments from saved eval layouts.

        Args:
            env_ids: Sequence of environment IDs to reset
        """
        if self._newton:
            from env.backends.newton import physics

            physics.begin_reload()
        if self._background and not self.setup_scene:
            self.reload_background()

        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.int32)

        for env_id in env_ids:
            env_id = int(env_id)
            self._set_env_seed(env_id)
            self.reload_env_scene(env_id)

        if self._newton:
            physics.rebuild()
        if any(getattr(obj, "fem", None) is not None for obj in self.pending_initialization):
            if hasattr(self.sim, "sim") and hasattr(self.sim.sim, "reset"):
                self.sim.sim.reset()
        # On the GPU pipeline a particle cloth's tensor view finds it only once PhysX has stepped with it
        later = [o for o in self.pending_initialization if isinstance(o, GarmentObject) and o._device != "cpu"]
        for obj in self.pending_initialization:
            if obj not in later:
                obj.initialize()
        self.pending_initialization.clear()

        self.sim.sim_step(render=False)
        for obj in later:
            obj.initialize()
        for env_idx in range(self.num_envs):
            self.relocate_stale_objects(env_idx)
            if self._tables[env_idx] is not None:
                self._tables[env_idx].relocate_offscreen()

    def apply_saved_poses(self, env_idx_list: List[int]):
        """Restore all scene objects to their saved eval-layout poses.

        Tables are applied first so support surfaces are in place, then rigid,
        articulation, garment, geometry, and fluid objects. Each phase is
        followed by unrendered physics steps so bodies can settle before the
        next group is placed.
        """
        for env_idx in env_idx_list:
            if self._tables[env_idx] is not None:
                self._tables[env_idx].apply_saved_pose()

        for _ in range(20):  # waiting for tables to settle down
            self.sim.sim_step(render=False)

        for env_idx in env_idx_list:
            for obj_dict in [
                self._rigid_and_dynamic_objects[env_idx],
                self._articulation_objects[env_idx],
                self._garment_objects[env_idx],
                self._geometry_objects[env_idx],
                self._fluid_objects[env_idx],
            ]:
                for obj in obj_dict.values():
                    obj.apply_saved_pose()

        for _ in range(20):
            self.sim.sim_step(render=False)

    def reload_env_scene(self, env_id: int, object_types: List[str] = None):
        """Reload scene objects for the specified environment.
        Resets lights, room, and recreates objects.

        Args:
            env_id: ID of the environment to reset
        """
        if not self.setup_scene:
            self.config[f"env{env_id}"] = self.layout_manager.load_saved_layout(env_id)
        self.reload_lights(env_id)
        self.reload_ground(env_id)

        self.reload_room(env_id)
        self.reload_table(env_id)

        if self._persistent_bodies:
            self._sync_persistent_object_poses(env_id, ("Rigid", "Dynamic", "Articulation"))
            self.relocate_stale_objects(env_id, ["rigid", "articulation"])
            # Clear existing objects (based on exclude_types)
            self.clear_scene_objects(env_id, exclude_types=["rigid", "articulation"])
            self.spawn_scene_objects(env_id, exclude_types=["rigid", "articulation"])
        else:
            self._sync_persistent_object_poses(env_id, ("Articulation",))
            self.relocate_stale_objects(env_id, ["articulation"])
            # Clear existing objects (based on exclude_types)
            self.clear_scene_objects(env_id, exclude_types=["articulation"])
            self.spawn_scene_objects(env_id, exclude_types=["articulation"])

    @staticmethod
    def _to_plain(val):
        from omegaconf import OmegaConf

        if OmegaConf.is_config(val):
            return OmegaConf.to_container(val, resolve=True)
        return val

    @classmethod
    def _canonical_fixture_source(cls, cfg) -> str:
        import json

        raw = cls._to_plain(cfg)
        if isinstance(raw, dict):
            raw = {k: v for k, v in raw.items() if k not in ("prim_path", "inst_name")}
        return json.dumps(raw, sort_keys=True, default=str)

    @classmethod
    def _persistent_asset_key(cls, cat: str, inst) -> str:
        import json

        raw = cls._to_plain(inst)
        if not isinstance(raw, dict):
            raw = {}
        payload = (
            str(cat),
            raw.get("type"),
            raw.get("category_idx"),
            raw.get("usd_path"),
            raw.get("scale"),
            raw.get("physics"),
            raw.get("visual"),
            raw.get("cavity"),
        )
        return json.dumps(payload, sort_keys=True, default=str)

    def _sync_persistent_object_poses(self, env_id: int, sections: tuple[str, ...]):
        """Match persistent objects to the newly loaded layout, re-keying them to new inst_names and refreshing poses.

        LayoutManager.load_saved_layout() generates a fresh monotonic inst_name on every reload, so persistent
        RigidObject/ArticulationObject instances must be matched by asset identity and re-keyed in SceneManager's
        stores; otherwise LayoutManager lookups (e.g. check_layout_stability, RewardManager) miss every object.
        """
        env_cfg = self.config.get(f"env{env_id}")
        if not env_cfg:
            return
        store_groups = []
        rigid_secs = tuple(s for s in ("Rigid", "Dynamic") if s in sections)
        if rigid_secs:
            store_groups.append((self._rigid_and_dynamic_objects[env_id], rigid_secs))
        if "Articulation" in sections:
            store_groups.append((self._articulation_objects[env_id], ("Articulation",)))

        for store, sec_names in store_groups:
            if not store:
                continue
            by_name = dict(store)
            by_asset: dict[str, list[tuple[str, Any]]] = {}
            for old_key, obj in store.items():
                asset_key = getattr(obj, "_soft_reset_asset_key", None)
                if asset_key is None:
                    cat = getattr(obj, "category_name", "")
                    asset_key = self._persistent_asset_key(cat, getattr(obj, "instance_config", None))
                    obj._soft_reset_asset_key = asset_key
                by_asset.setdefault(asset_key, []).append((old_key, obj))

            consumed: set[str] = set()
            rekeyed: dict[str, Any] = {}
            for section in sec_names:
                sec_data = env_cfg.get(section) or {}
                for cat, inst_list in sec_data.items():
                    for inst in inst_list or ():
                        inst_name = inst.get("inst_name")
                        if not inst_name:
                            continue
                        obj = None
                        if inst_name in by_name and inst_name not in consumed:
                            obj = by_name[inst_name]
                            consumed.add(inst_name)
                        else:
                            asset_key = self._persistent_asset_key(cat, inst)
                            candidates = by_asset.get(asset_key) or []
                            while candidates:
                                old_key, cand = candidates.pop(0)
                                if old_key not in consumed:
                                    obj = cand
                                    consumed.add(old_key)
                                    break
                        if obj is None:
                            continue
                        if "default_pos" in inst:
                            obj.default_pos = inst["default_pos"]
                        if "default_ori" in inst:
                            obj.default_ori = inst["default_ori"]
                        if "scale" in inst:
                            if hasattr(obj, "scale"):
                                obj.scale = inst["scale"]
                            if hasattr(obj, "init_scale"):
                                obj.init_scale = inst["scale"]
                        if hasattr(obj, "instance_config"):
                            obj.instance_config = inst
                        if hasattr(obj, "instance_name"):
                            obj.instance_name = inst_name
                        obj._soft_reset_asset_key = self._persistent_asset_key(cat, inst)
                        rekeyed[inst_name] = obj

            # Preserve any unmatched objects so relocate_stale_objects() can move them offscreen safely.
            for old_key, obj in store.items():
                if old_key not in consumed and old_key not in rekeyed:
                    rekeyed[old_key] = obj
            store.clear()
            store.update(rekeyed)

    @classmethod
    def _layout_soft_reset_signature(cls, layout, persistent_sections: tuple[str, ...]):
        """Deterministic asset signature for checking whether a soft reset can reuse existing PhysX/USD prims."""
        if layout is None:
            return None
        raw = cls._to_plain(layout)
        if not isinstance(raw, dict):
            return None
        # Conservatively require hard reset for Garment / non-granular PBD Fluid scenes.
        if raw.get("Garment"):
            return None
        for inst_list in (raw.get("Fluid") or {}).values():
            for inst in inst_list or ():
                phys = inst.get("physics") or {}
                if phys.get("type") != "granular" and phys.get("mode") != "granular":
                    return None
        room = raw.get("Room")
        if isinstance(room, dict):
            room_id = f"{room.get('default', '')} {room.get('usd_path', '')}".lower()
            # Rooms with interactive doors/free props inside the Room USD cannot be restored without hard reset.
            if "real_scene6" in room_id or "real_scene7" in room_id:
                return None
            room = {k: v for k, v in room.items() if k not in ("prim_path", "inst_name")}
        table = raw.get("Table")
        if isinstance(table, dict):
            table = {k: v for k, v in table.items() if k not in ("prim_path", "inst_name")}
        ground = raw.get("Ground")
        if isinstance(ground, dict):
            ground = {k: v for k, v in ground.items() if k not in ("prim_path", "inst_name")}
        persistent = []
        for section in persistent_sections:
            sec_data = raw.get(section) or {}
            for cat in sorted(sec_data):
                for inst in sec_data[cat] or ():
                    persistent.append(
                        (
                            section,
                            cat,
                            inst.get("type"),
                            inst.get("category_idx"),
                            inst.get("usd_path"),
                            inst.get("scale"),
                            inst.get("physics"),
                            inst.get("visual"),
                            inst.get("cavity"),
                        )
                    )
        import json

        return json.dumps(
            {"room": room, "table": table, "ground": ground, "persistent": persistent},
            sort_keys=True,
            default=str,
        )

    def can_soft_reset_layouts(self, next_layouts: Sequence[Any]) -> bool:
        """Return True iff every env's next layout has the same Room and persistent asset set as the current one."""
        cur_layouts = getattr(self.layout_manager, "saved_layouts", None)
        if not cur_layouts or len(cur_layouts) != self.num_envs or len(next_layouts) != self.num_envs:
            return False
        sections = ("Rigid", "Dynamic", "Articulation") if self._persistent_bodies else ("Articulation",)
        for env_id in range(self.num_envs):
            cur_sig = self._layout_soft_reset_signature(cur_layouts[env_id], sections)
            nxt_sig = self._layout_soft_reset_signature(next_layouts[env_id], sections)
            if cur_sig is None or nxt_sig is None or cur_sig != nxt_sig:
                return False
        return True

    def spawn_category_objects(
        self,
        env_id: int,
        cat_name: str,
        cat_cfg: List[Dict[str, Any]],
        exclude_types: List[str] | None = None,
    ):
        """Create objects for a specific category in an environment.

        Args:
            env_id: Environment ID
            cat_name: Category name
            cat_spec: Category configuration
            exclude_types: Object types to exclude from creation
        """
        exclude_types = exclude_types or []
        num_per_env = len(cat_cfg)
        for i in range(num_per_env):
            inst_cfg = cat_cfg[i]
            deep_resolve_paths(inst_cfg)
            asset_to_spawn = inst_cfg.get("usd_path", None)
            inst_name = inst_cfg.get("inst_name", None)
            prim_path = inst_cfg.get("prim_path", None)
            obj_type = inst_cfg.get("physics", {}).get("type", "rigid")

            if obj_type in exclude_types:
                continue

            default_pos = inst_cfg.get("default_pos", (0.0, 0.0, 0.0))
            default_ori = inst_cfg.get("default_ori", (1.0, 0.0, 0.0, 0.0))
            scale = inst_cfg.get("scale", (1, 1, 1))

            obj = self.create_scene_object(
                env_id,
                asset_to_spawn,
                prim_path,
                inst_cfg,
                default_pos,
                default_ori,
                scale,
            )
            if obj is not None:
                obj._soft_reset_asset_key = self._persistent_asset_key(cat_name, inst_cfg)
                self.register_scene_object(inst_name, env_id, obj)
                self.pending_initialization.append(obj)

    def create_scene_object(
        self,
        env_id: int,
        asset_to_spawn: str,
        prim_path: str,
        inst_cfg: Dict,
        default_pos: tuple,
        default_ori: tuple,
        scale: tuple,
    ) -> Any:
        """Create a single object instance.

        Args:
            env_id: Environment ID
            asset_to_spawn: Asset to spawn (USD path or primitive name)
            prim_path: Prim path for the object
            inst_cfg: Instance configuration
            default_pos: Default position for the object
            default_ori: Default orientation for the object

        Returns:
            Created object instance or None
        """
        # Get object type first to check if it should be disabled
        obj_type = inst_cfg.get("physics", {}).get("type", "rigid")
        # Check if garment is disabled due to cpu+use_fabric combination
        # Do this BEFORE creating any primitive shapes to avoid creating orphaned primitives
        if self.device.type == "cpu" and self.use_fabric:
            if obj_type in ["garment", "articulation"]:
                print(
                    f"Warning: {obj_type.capitalize()} objects are disabled when device='cpu' and use_fabric=True. "
                    f"Skipping object creation at '{prim_path}'."
                )
                return None
        if self.device.type.startswith("cuda"):
            if obj_type in ["fluid"]:
                print(
                    f"Warning: {obj_type.capitalize()} objects are disabled when using CUDA device. "
                    f"Skipping object creation at '{prim_path}'."
                )
                return None

        usd_path = None
        # Handle primitive shapes
        if asset_to_spawn in PRIMITIVE_MAP:
            self.create_primitive_shape(asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori)
        else:
            usd_path = asset_to_spawn

        primitive_type = asset_to_spawn if asset_to_spawn in PRIMITIVE_MAP else None

        return self.instantiate_object_wrapper(
            obj_type,
            prim_path,
            usd_path,
            primitive_type,
            env_id,
            default_pos,
            default_ori,
            scale,
            inst_cfg,
        )

    def register_scene_object(self, obj_key: str, env_id: int, obj: Any):
        """Assign object to appropriate collection.

        Args:
            obj_key: Object key (typically instance name)
            env_id: Environment ID
            obj: Object instance to assign
        """
        # Store in hierarchy: environment -> object key -> object
        if isinstance(obj, RigidObject):
            self._rigid_and_dynamic_objects[env_id][obj_key] = obj
        elif isinstance(obj, DynamicObject):
            self._rigid_and_dynamic_objects[env_id][obj_key] = obj
        elif isinstance(obj, ArticulationObject):
            self._articulation_objects[env_id][obj_key] = obj
        elif isinstance(obj, GarmentObject):
            self._garment_objects[env_id][obj_key] = obj
        elif isinstance(obj, GeometryObject):
            self._geometry_objects[env_id][obj_key] = obj
        elif isinstance(obj, FluidObject | GranularObject):
            self._fluid_objects[env_id][obj_key] = obj

    def _setup_background(self):
        """Set up background for all environments."""
        # Setup shared background
        self.background_config = self.layout_manager.select_background()
        if self.background_config is not None:
            self._background = Background(self.background_prim_path, self.background_config)

    def reload_background(self):
        """Reset background properties for all environments."""
        self.background_config = self.layout_manager.select_background()
        if self.background_config is not None:
            self._background.inst_config = deepcopy(self.background_config)
            self._background.reset()

    def reload_lights(self, env_id: int):
        """Reset lights for the specified environment.

        Args:
            env_id: Environment ID
        """
        # Check if light configuration exists
        env_config = self.config.get(f"env{env_id}")
        if env_config is None or env_config.get("Light") is None:
            return
        light_cfg = self.config[f"env{env_id}"].get("Light")
        if light_cfg is None:
            return

        self.delete_fixture_prims(env_id, "Light")

        # Clear light references and recreate
        self._lights[env_id].clear()
        for light in light_cfg.values():
            light_type = light["types"]
            light_prim_path = light["prim_path"]
            self._lights[env_id].append(Light(prim_path=light_prim_path, light_type=light_type, config=light))

    def reload_ground(self, env_id: int):
        """Reset ground for the specified environment.

        Args:
            env_id: Environment ID
        """
        # Check if ground configuration exists
        env_config = self.config.get(f"env{env_id}")
        if env_config is None or env_config.get("Ground") is None:
            return
        ground_cfg = self.config[f"env{env_id}"].get("Ground")
        if ground_cfg is None:
            return
        source = self._canonical_fixture_source(ground_cfg)
        if (
            self._persistent_bodies
            and self._grounds[env_id]
            and getattr(self._grounds[env_id][0], "source", None) == source
        ):
            return

        self.delete_fixture_prims(env_id, "Ground")

        self._grounds[env_id].clear()
        ground = Ground(
            prim_path=ground_cfg["prim_path"],
            config=ground_cfg,
            env_spacing=self.env_spacing,
        )
        ground.source = source
        self._grounds[env_id].append(ground)

    def reload_room(self, env_id: int):
        """Reset room for the specified environment.

        Args:
            env_id: Environment ID
        """
        env_config = self.config.get(f"env{env_id}")
        if env_config is None or env_config.get("Room") is None:
            return
        room_cfg = self.config[f"env{env_id}"].get("Room")
        if room_cfg is None:
            return
        source = self._canonical_fixture_source(room_cfg)
        # A Room may carry bodies (real_scene6: free props, doors, car doors); referencing one into the running
        # simulation aborts PhysX with CUDA error 700 even on the CPU device. initialize() loads it before the start
        # and the same Room then stays (its doors and props are not put back between episodes).
        if getattr(self._rooms[env_id], "source", None) == source:
            return

        self.delete_fixture_prims(env_id, "Room")

        self._rooms[env_id] = Room(
            prim_path=room_cfg["prim_path"],
            usd_path=room_cfg["usd_path"],
            instance_config=room_cfg,
        )
        self._rooms[env_id].source = source

    def reload_table(self, env_id: int):
        """Reset table for the specified environment.

        Args:
            env_id: Environment ID
        """
        env_config = self.config.get(f"env{env_id}")
        if env_config is None or env_config.get("Table") is None:
            return
        table_cfg = self.config[f"env{env_id}"].get("Table")
        if table_cfg is None:
            return
        source = self._canonical_fixture_source(table_cfg)
        if (
            self._persistent_bodies
            and self._tables[env_id] is not None
            and getattr(self._tables[env_id], "source", None) == source
        ):
            return

        self.delete_fixture_prims(env_id, "Table")

        self._tables[env_id] = Table(
            prim_path=table_cfg["prim_path"],
            mdl_file_path=table_cfg["mdl_path"],
            instance_config=table_cfg,
            mdl_name=table_cfg["mdl_name"],
        )
        self._tables[env_id].source = source

    def delete_fixture_prims(self, env_id: int, types: str):
        env_root = self.env_roots[env_id]
        if types not in ["Table", "Room", "Light", "Ground"]:
            return
        prim_path = f"{env_root}/{types}"
        if is_prim_path_valid(prim_path):
            delete_prim(prim_path)

    def create_primitive_shape(
        self,
        primitive_name: str,
        prim_path: str,
        inst_cfg: Dict,
        default_pos: tuple,
        default_ori: tuple,
    ):
        """Create a primitive shape on the stage.

        Args:
            primitive_name: Name of the primitive shape
            prim_path: Prim path for the primitive
            inst_cfg: Instance configuration
            default_pos: Default position for the primitive
            default_ori: Default orientation for the primitive
        """
        primitive_class = PRIMITIVE_MAP[primitive_name]
        primitive_params_cfg = inst_cfg.get(primitive_name, {})
        params = {k: v for k, v in primitive_params_cfg.items()}

        # Use position from LayoutManager
        translation = default_pos
        params["position"] = Gf.Vec3f(float(translation[0]), float(translation[1]), float(translation[2]))
        primitive_class(prim_path=prim_path, **params)

    def instantiate_object_wrapper(
        self,
        obj_type: str,
        prim_path: str,
        usd_path: str | None,
        primitive_type: str | None,
        env_id: int,
        default_pos: tuple,
        default_ori: tuple,
        scale: tuple,
        inst_cfg: Dict,
    ) -> Any:
        """Create object based on its type.

        Args:
            obj_type: Object type (rigid, dynamic, geometry, garment, fluid, granular, articulation)
            prim_path: Prim path for the object
            usd_path: USD file path (if applicable)
            primitive_type: Primitive type name (if applicable)
            env_id: Environment ID
            default_pos: Default position for the object
            default_ori: Default orientation for the object

        Returns:
            Created object instance
        """
        # Explicit per-asset backend also applies to registrations with Rigid IDs.
        # Ordinary rigid assets preserve their existing factory path.
        if obj_type in ("rigid", "dynamic", "garment") and usd_path:
            from env.scene_manager.objects.asset_defaults import with_asset_defaults

            inst_cfg = with_asset_defaults(usd_path, inst_cfg)
            if inst_cfg.get("physics", {}).get("backend") == "isaac_physx_fem":
                from env.scene_manager.objects.deformable import DeformableObject

                return DeformableObject(
                    prim_path=prim_path,
                    usd_path=usd_path,
                    inst_config=inst_cfg,
                    env_origin=self.sim.scene.env_origins[env_id],
                    default_pos=default_pos,
                    default_ori=default_ori,
                    scale=scale,
                )
        base_args = {
            "prim_path": prim_path,
            "usd_path": usd_path,
            "primitive_type": primitive_type,
            "default_pos": default_pos,
            "default_ori": default_ori,
            "scale": scale,
            "inst_config": inst_cfg,
        }
        if obj_type == "rigid":
            return RigidObject(
                env_origin=self.sim.scene.env_origins[env_id],
                **{k: v for k, v in base_args.items() if k != "primitive_type"},  # RigidObject does not use inst_config
            )
        elif obj_type == "dynamic":
            return DynamicObject(
                env_origin=self.sim.scene.env_origins[env_id],
                **{k: v for k, v in base_args.items() if k != "primitive_type"},
            )
        elif obj_type == "geometry":
            return GeometryObject(
                env_origin=self.sim.scene.env_origins[env_id],
                **{k: v for k, v in base_args.items()},
            )
        elif obj_type == "garment":
            return GarmentObject(
                env_origin=self.sim.scene.env_origins[env_id],
                **{k: v for k, v in base_args.items()},
            )
        elif obj_type == "fluid":
            return FluidObject(
                env_origin=self.sim.scene.env_origins[env_id],
                **{k: v for k, v in base_args.items() if k != "primitive_type"},
            )
        elif obj_type == "granular":
            return GranularObject(
                env_origin=self.sim.scene.env_origins[env_id],
                **{k: v for k, v in base_args.items() if k != "primitive_type"},
            )
        elif obj_type == "articulation":
            return ArticulationObject(
                env_origin=self.sim.scene.env_origins[env_id],
                **{k: v for k, v in base_args.items() if k != "primitive_type"},
            )
        else:
            raise ValueError(f"Invalid object type: {obj_type}")

    def spawn_scene_objects(self, env_id: int, exclude_types: List[str] | None = None):
        """Reset objects for the specified environment.

        Args:
            env_id: Environment ID
            exclude_types: Object types to exclude from reset
        """
        if self.config == {} or self.config is None:
            return
        objects_cfg = self.config.get(f"env{env_id}", None)
        if objects_cfg is None:
            return
        exclude_types = exclude_types or []
        # Create new objects for this environment
        for physics_type in objects_cfg:
            # Robot (its start joints), Instruction, Camera (extrinsic offsets), Imaging (image perturbation) and
            # Generalization (what a generator drew) are layout metadata, not objects
            if physics_type in LAYOUT_METADATA:
                continue
            for cat_name in objects_cfg[physics_type]:
                if self.is_global_config_key(cat_name):
                    continue
                self.spawn_category_objects(env_id, cat_name, objects_cfg[physics_type][cat_name], exclude_types)

    def close(self):
        self.layout_manager.close()
        for env_id in range(self.num_envs):
            self.clear_scene_objects(env_id)

            self._lights[env_id].clear()
            self._rooms[env_id] = None
            self._tables[env_id] = None
            self._grounds[env_id].clear()

        self._background = None

    def clear_scene_objects(self, env_id: int, exclude_types: List[str] | None = None):
        """Clear all existing objects in the specified environment.

        Args:
            env_id: Environment ID
            exclude_types: Object types to exclude from clearing
        """
        exclude_types = exclude_types or []

        # Determine which object collections to clear based on exclude_types
        all_collections = [
            (self._rigid_and_dynamic_objects[env_id], "rigid"),
            (self._articulation_objects[env_id], "articulation"),
            (self._garment_objects[env_id], "garment"),
            (self._geometry_objects[env_id], "geometry"),
            (self._fluid_objects[env_id], "fluid"),
        ]

        collections_to_clear = [obj_dict for obj_dict, obj_type in all_collections if obj_type not in exclude_types]

        for obj_dict in collections_to_clear:
            for obj_key, obj in list(obj_dict.items()):
                self.delete_scene_object(obj)
                del obj_dict[obj_key]
                if self._newton and obj in self.pending_initialization:
                    self.pending_initialization.remove(obj)

    def relocate_stale_objects(self, env_id: int, obj_types: List[str] = None):
        """Relocate stale scene objects offscreen and clear their velocities without deleting prims.

        Args:
            env_id: Environment ID
            obj_types: Object types to relocate offscreen
        """
        type_mapping = {
            "rigid": self._rigid_and_dynamic_objects,
            "articulation": self._articulation_objects,
            "geometry": self._geometry_objects,
        }
        if obj_types is None:
            obj_types = type_mapping.keys()
        for obj_type, obj_collection in type_mapping.items():
            if obj_type in obj_types and env_id < len(obj_collection):
                for obj in obj_collection[env_id].values():
                    obj.relocate_offscreen()

    def delete_scene_object(self, obj: Any):
        """Delete object based on its type using appropriate method.

        Args:
            obj: Object instance to delete
        """
        if self._delete_retired:
            if isinstance(obj, GarmentObject):
                if hasattr(obj, "usd_prim_path") and is_prim_path_valid(obj.usd_prim_path):
                    delete_prim(obj.usd_prim_path)
            elif isinstance(obj, FluidObject):
                if hasattr(obj, "usd_prim_path") and is_prim_path_valid(obj.usd_prim_path):
                    delete_prim(obj.usd_prim_path)
                # Only delete inline Fluid containers; keep config-imported containers
                if (
                    getattr(obj, "container_owned", False)
                    and hasattr(obj, "container_prim_path")
                    and obj.container_prim_path
                    and is_prim_path_valid(obj.container_prim_path)
                ):
                    delete_prim(obj.container_prim_path)
            elif isinstance(obj, ArticulationObject):
                obj.relocate_offscreen()
            elif isinstance(obj, GranularObject):
                obj.destroy()
            else:
                if hasattr(obj, "prim_path") and is_prim_path_valid(obj.prim_path):
                    delete_prim(obj.prim_path)
        else:
            if isinstance(obj, RigidObject) or isinstance(obj, GeometryObject):
                obj.destroy()
            elif isinstance(obj, GarmentObject):
                if hasattr(obj, "usd_prim_path") and is_prim_path_valid(obj.usd_prim_path):
                    delete_prim(obj.usd_prim_path)
            elif isinstance(obj, FluidObject):
                if hasattr(obj, "usd_prim_path") and is_prim_path_valid(obj.usd_prim_path):
                    delete_prim(obj.usd_prim_path)
                if (
                    getattr(obj, "container_owned", False)
                    and hasattr(obj, "container_prim_path")
                    and obj.container_prim_path
                    and is_prim_path_valid(obj.container_prim_path)
                ):
                    delete_prim(obj.container_prim_path)
            elif isinstance(obj, ArticulationObject):
                obj.relocate_offscreen()
            elif isinstance(obj, GranularObject):
                obj.destroy()
            else:
                if hasattr(obj, "prim_path") and is_prim_path_valid(obj.prim_path):
                    delete_prim(obj.prim_path)

    def is_global_config_key(self, key: str) -> bool:
        """Check if the key is a global configuration key.

        Args:
            key: Configuration key to check

        Returns:
            True if it's a global config key, False otherwise
        """
        global_keys = [
            "common",
            "deformable_material",
            "visual_material",
            "deformable_config",
            "particle_system",
            "particle_material",
            "garment_config",
            "fem_config",
        ]
        return key in global_keys

    def get_objects(
        self,
        env_ids: List[int] | None = None,
        object_name: str | None = None,
        object_type: str | None = None,
    ) -> Dict[str, Any]:
        """Get object instances by environment IDs, object name, and object type.

        Args:
            env_ids: List of environment IDs to query. If None, query all environments
            object_name: Object key to retrieve. If None, return all objects
            object_type: Type of objects to retrieve (rigid, articulation, etc.). If None, return all types

        Returns:
            Dictionary with object collections organized by composite keys (env_{id}_{type}_{object_key})
        """
        if env_ids is None:
            env_ids = list(range(self.num_envs))

        result = {}
        obj_collections = self._get_object_collections_by_type(object_type)
        for collection_type, env_dict_list in obj_collections.items():
            for env_id in env_ids:
                if env_id >= len(env_dict_list):
                    continue

                env_dict = env_dict_list[env_id]
                for obj_key, obj in env_dict.items():
                    if object_name is None or obj_key == object_name:
                        key = f"env{env_id}_{collection_type}_{obj_key}"
                        result[key] = obj

        return result

    def _get_object_collections_by_type(self, object_type: str | None) -> Dict[str, List[Dict[str, Any]]]:
        """Get object collections filtered by type.

        Args:
            object_type: Type filter for objects

        Returns:
            Dictionary of object collections
        """
        all_collections = {
            "rigid": self._rigid_and_dynamic_objects,
            "dynamic": self._rigid_and_dynamic_objects,
            "articulation": self._articulation_objects,
            "garment": self._garment_objects,
            "geometry": self._geometry_objects,
            "fluid": self._fluid_objects,
        }

        if object_type is None:
            return all_collections
        elif object_type in all_collections:
            return {object_type: all_collections[object_type]}
        else:
            return {}


if TYPE_CHECKING:
    _scene_manager_contract_check: type[BaseSceneManager] = SceneManager
