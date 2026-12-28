"""Thin protocol-conforming adapters wrapping Isaac Sim / IsaacLab runtime handles.

These adapters keep the production Isaac Sim code path untouched while giving cross-backend
tools, benchmarks, and unified callers an identical ``env.backends.protocol`` surface across
``isaacsim``, ``isaaclab_newton``, ``mujoco``, and ``genesis``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from env import sim_backend
from env.backends.protocol import (
    ClothHandle,
    ContinuumMaterialSpec,
    DeformableHandle,
    FluidHandle,
)


def _xyzw_to_wxyz(quat: Any) -> Any:
    if hasattr(quat, "shape"):
        return quat[..., [3, 0, 1, 2]]
    x, y, z, w = quat
    return (w, x, y, z)


def _wxyz_to_xyzw(quat: Any) -> Any:
    if hasattr(quat, "shape"):
        return quat[..., [1, 2, 3, 0]]
    w, x, y, z = quat
    return (x, y, z, w)


def _point_count(arr: Any) -> int:
    if arr is None:
        return 0
    ndim = getattr(arr, "ndim", None)
    if ndim == 3:
        return int(arr.shape[1])
    if ndim is not None and getattr(arr, "size", None) == 0:
        return 0
    return int(len(arr))


class IsaacRobotHandleAdapter:
    """Wraps an IsaacLab ``Articulation`` to satisfy ``env.backends.protocol.RobotHandle``."""

    def __init__(self, articulation: Any):
        self._art = articulation

    @property
    def raw(self) -> Any:
        return self._art

    @property
    def num_instances(self) -> int:
        return int(getattr(self._art, "num_instances", 1))

    @property
    def joint_names(self) -> list[str]:
        return list(getattr(self._art, "joint_names", []))

    @property
    def body_names(self) -> list[str]:
        return list(getattr(self._art, "body_names", []))

    @property
    def data(self) -> Any:
        return getattr(self._art, "data", None)

    @property
    def root_physx_view(self) -> Any:
        return getattr(self._art, "root_physx_view", None)

    def find_joints(
        self,
        name_keys: str | Sequence[str],
        joint_subset: Sequence[str] | None = None,
        preserve_order: bool = False,
    ) -> tuple[list[int], list[str]]:
        return self._art.find_joints(name_keys, joint_subset=joint_subset, preserve_order=preserve_order)

    def find_bodies(
        self,
        name_keys: str | Sequence[str],
        preserve_order: bool = False,
    ) -> tuple[list[int], list[str]]:
        return self._art.find_bodies(name_keys, preserve_order=preserve_order)

    def default_joint_pos(self) -> Any:
        attr = getattr(self._art, "default_joint_pos", None)
        if callable(attr):
            return attr()
        if attr is not None:
            return attr
        data = getattr(self._art, "data", None)
        if data is not None and hasattr(data, "default_joint_pos"):
            val = data.default_joint_pos
            return val() if callable(val) else val
        raise AttributeError("wrapped Isaac articulation exposes neither default_joint_pos nor data.default_joint_pos")

    def set_joint_position_target(self, target: Any, joint_ids: Any = None, env_ids: Any = None) -> Any:
        return self._art.set_joint_position_target(target, joint_ids=joint_ids, env_ids=env_ids)

    def set_joint_velocity_target(self, target: Any, joint_ids: Any = None, env_ids: Any = None) -> Any:
        return self._art.set_joint_velocity_target(target, joint_ids=joint_ids, env_ids=env_ids)

    def write_joint_state_to_sim(
        self,
        position: Any,
        velocity: Any,
        joint_ids: Any = None,
        env_ids: Any = None,
    ) -> Any:
        return self._art.write_joint_state_to_sim(position, velocity, joint_ids=joint_ids, env_ids=env_ids)

    def reset(self, env_ids: Any = None) -> Any:
        return self._art.reset(env_ids=env_ids)

    def write_data_to_sim(self) -> Any:
        return self._art.write_data_to_sim()

    def update(self, dt: float) -> Any:
        return self._art.update(dt)


class IsaacSceneObjectAdapter:
    """Wraps an Isaac Sim scene object (``RigidObject``, ``ArticulationObject``, etc.) to satisfy ``SceneObjectHandle``.

    ``isaacsim.core`` prim wrappers (``SingleRigidPrim``, ``SingleGeometryPrim``, etc.) use ``wxyz``
    quaternions in both Isaac Sim 5.1 (IsaacLab 2) and Isaac Sim 6.2 (IsaacLab 3 / Newton); pass
    ``quat_order="xyzw"`` only when wrapping a raw Warp/xyzw pose provider.
    """

    def __init__(self, obj: Any, *, quat_order: str = "wxyz"):
        if quat_order not in ("wxyz", "xyzw"):
            raise ValueError(f"quat_order must be 'wxyz' or 'xyzw', got {quat_order!r}")
        self._obj = obj
        self._quat_order = quat_order

    @property
    def raw(self) -> Any:
        return self._obj

    @property
    def prim_path(self) -> str:
        return str(getattr(self._obj, "prim_path", getattr(self._obj, "usd_prim_path", "")))

    def get_local_pose(self) -> tuple[Any, Any]:
        pos, quat = self._obj.get_local_pose()
        return pos, _xyzw_to_wxyz(quat) if self._quat_order == "xyzw" else quat

    def get_world_pose(self) -> tuple[Any, Any]:
        pos, quat = self._obj.get_world_pose()
        return pos, _xyzw_to_wxyz(quat) if self._quat_order == "xyzw" else quat

    def get_state(self, is_relative: bool = False) -> dict[str, Any]:
        return self._obj.get_state(is_relative=is_relative)

    def set_local_pose(self, translation: Any = None, orientation: Any = None) -> Any:
        ori = _wxyz_to_xyzw(orientation) if (orientation is not None and self._quat_order == "xyzw") else orientation
        return self._obj.set_local_pose(translation=translation, orientation=ori)

    def apply_saved_pose(self) -> Any:
        if hasattr(self._obj, "apply_saved_pose"):
            return self._obj.apply_saved_pose()
        default_pos = getattr(self._obj, "default_pos", None)
        default_ori = getattr(self._obj, "default_ori", None)
        if default_pos is not None or default_ori is not None:
            return self.set_local_pose(default_pos, default_ori)
        return None

    def relocate_offscreen(self) -> Any:
        if hasattr(self._obj, "relocate_offscreen"):
            return self._obj.relocate_offscreen()
        return self.set_local_pose(translation=(100000.0, 100000.0, 100000.0))

    def destroy(self) -> Any:
        if hasattr(self._obj, "destroy"):
            return self._obj.destroy()
        return None

    def sample_mesh_vertices(self) -> tuple[Any, Any, Any, Any]:
        return self._obj.sample_mesh_vertices()

    def get_bbox(self, is_relative: bool = True) -> Any:
        return self._obj.get_bbox(is_relative=is_relative)


class IsaacCameraHandleAdapter:
    """Wraps an Isaac Sim camera handle to satisfy ``env.backends.protocol.CameraHandle``.

    ``isaacsim.sensors.camera.Camera`` returns ``wxyz`` quaternions across Isaac Sim 5/6; pass
    ``quat_order="xyzw"`` only when wrapping a custom xyzw pose source.
    """

    def __init__(self, camera: Any, *, name: str | None = None, quat_order: str = "wxyz"):
        if quat_order not in ("wxyz", "xyzw"):
            raise ValueError(f"quat_order must be 'wxyz' or 'xyzw', got {quat_order!r}")
        self._cam = camera
        self._name = name
        self._quat_order = quat_order

    @property
    def raw(self) -> Any:
        return self._cam

    @property
    def name(self) -> str:
        return str(self._name or getattr(self._cam, "name", "camera"))

    @property
    def clipping_range(self) -> tuple[float, float]:
        cr = getattr(self._cam, "clipping_range", None)
        if cr is None and hasattr(self._cam, "get_clipping_range"):
            cr = self._cam.get_clipping_range()
        if cr is None:
            return (0.01, 100.0)
        return (float(cr[0]), float(cr[1]))

    def get_local_pose(self) -> tuple[Any, Any]:
        pos, quat = self._cam.get_local_pose()
        return pos, _xyzw_to_wxyz(quat) if self._quat_order == "xyzw" else quat

    def get_world_pose(self) -> tuple[Any, Any]:
        pos, quat = self._cam.get_world_pose()
        return pos, _xyzw_to_wxyz(quat) if self._quat_order == "xyzw" else quat


class IsaacContactSensorAdapter:
    """Wraps an IsaacLab ``ContactSensor`` to satisfy ``env.backends.protocol.ContactSensorHandle``."""

    def __init__(self, sensor: Any):
        self._sensor = sensor

    @property
    def raw(self) -> Any:
        return self._sensor

    @property
    def body_names(self) -> list[str]:
        return list(getattr(self._sensor, "body_names", []))

    @property
    def net_forces_w(self) -> Any:
        if hasattr(self._sensor, "net_forces_w"):
            return self._sensor.net_forces_w
        data = getattr(self._sensor, "data", None)
        if data is not None and hasattr(data, "net_forces_w"):
            return data.net_forces_w
        raise AttributeError("wrapped Isaac contact sensor exposes neither net_forces_w nor data.net_forces_w")


class IsaacWorldAdapter:
    """Wraps an IsaacLab ``SimulationContext`` or ``IsaacRLEnv`` to satisfy ``SimWorldHandle``."""

    def __init__(self, sim_or_env: Any):
        self._sim = sim_or_env

    @property
    def raw(self) -> Any:
        return self._sim

    @property
    def current_time(self) -> float:
        ctx = getattr(self._sim, "sim", self._sim)
        return float(getattr(ctx, "current_time", 0.0))

    def step(self) -> Any:
        if hasattr(self._sim, "sim_step"):
            return self._sim.sim_step(render=False)
        return self._sim.step()

    def compile(self) -> bool:
        """Isaac Sim PhysX builds lazily via Kit stage; Newton re-imports via SceneManager. Returns False (no-op)."""
        return False


class _IsaacFluidHandle:
    def __init__(self, prim_path: str, material: ContinuumMaterialSpec, obj: Any):
        self.prim_path = prim_path
        self.material = material
        self._obj = obj

    def get_particle_positions(self) -> Any:
        res = self._obj.get_particle_positions()
        # Real env.scene_manager.objects.fluid.FluidObject returns (positions, None, None).
        if isinstance(res, tuple):
            return res[0]
        return res

    def get_particle_velocities(self) -> Any:
        if hasattr(self._obj, "get_particle_velocities"):
            return self._obj.get_particle_velocities()
        instancer = getattr(self._obj, "point_instancer", None)
        if instancer is not None and hasattr(instancer, "GetVelocitiesAttr"):
            attr = instancer.GetVelocitiesAttr()
            if attr:
                return attr.Get()
        return None

    def set_particle_positions(self, positions: Any) -> Any:
        return self._obj.set_particle_positions(positions)

    def get_particle_count(self) -> int:
        return _point_count(self.get_particle_positions())

    def reset(self) -> Any:
        if hasattr(self._obj, "apply_saved_pose"):
            return self._obj.apply_saved_pose()
        if hasattr(self._obj, "reset"):
            return self._obj.reset()
        return None


class _IsaacClothHandle:
    def __init__(self, prim_path: str, material: ContinuumMaterialSpec, obj: Any):
        self.prim_path = prim_path
        self.material = material
        self._obj = obj

    def get_vertex_positions(self) -> Any:
        if hasattr(self._obj, "get_vertex_positions"):
            return self._obj.get_vertex_positions()
        cloth_view = getattr(self._obj, "_cloth_prim_view", None)
        if cloth_view is not None and hasattr(cloth_view, "get_world_positions"):
            return cloth_view.get_world_positions()
        if hasattr(self._obj, "get_world_positions"):
            return self._obj.get_world_positions()
        if hasattr(self._obj, "_get_points_pose"):
            return self._obj._get_points_pose()
        if hasattr(self._obj, "sample_mesh_vertices"):
            return self._obj.sample_mesh_vertices()[0]
        raise AttributeError("wrapped Isaac cloth object exposes no vertex position getter")

    def set_vertex_positions(self, positions: Any) -> Any:
        if hasattr(self._obj, "set_vertex_positions"):
            return self._obj.set_vertex_positions(positions)
        cloth_view = getattr(self._obj, "_cloth_prim_view", None)
        if cloth_view is not None and hasattr(cloth_view, "set_world_positions"):
            return cloth_view.set_world_positions(positions)
        if hasattr(self._obj, "set_world_positions"):
            return self._obj.set_world_positions(positions)
        raise AttributeError("wrapped Isaac cloth object exposes no vertex position setter")

    def get_vertex_count(self) -> int:
        return _point_count(self.get_vertex_positions())

    def pin_vertices(self, indices: Sequence[int], positions: Any = None) -> Any:
        if hasattr(self._obj, "pin_vertices"):
            return self._obj.pin_vertices(indices, positions=positions)
        raise NotImplementedError("wrapped Isaac cloth object does not implement pin_vertices")

    def reset(self) -> Any:
        if hasattr(self._obj, "apply_saved_pose"):
            return self._obj.apply_saved_pose()
        if hasattr(self._obj, "reset"):
            return self._obj.reset()
        return None


class _IsaacDeformableHandle:
    def __init__(self, prim_path: str, material: ContinuumMaterialSpec, obj: Any):
        self.prim_path = prim_path
        self.material = material
        self._obj = obj

    def get_node_positions(self) -> Any:
        if hasattr(self._obj, "get_node_positions"):
            return self._obj.get_node_positions()
        if hasattr(self._obj, "get_nodal_positions"):
            return self._obj.get_nodal_positions()
        fem = getattr(self._obj, "fem", None)
        if fem is not None and hasattr(fem, "root_physx_view"):
            return fem.root_physx_view.get_sim_nodal_positions()
        if hasattr(self._obj, "sample_mesh_vertices"):
            return self._obj.sample_mesh_vertices()[0]
        raise AttributeError("wrapped Isaac deformable object exposes no nodal position getter")

    def set_node_positions(self, positions: Any) -> Any:
        if hasattr(self._obj, "set_node_positions"):
            return self._obj.set_node_positions(positions)
        if hasattr(self._obj, "set_nodal_positions"):
            return self._obj.set_nodal_positions(positions)
        fem = getattr(self._obj, "fem", None)
        if fem is not None and hasattr(fem, "write_nodal_state_to_sim"):
            import numpy as np

            pts = np.asarray(positions, dtype=np.float32)
            if pts.ndim == 2:
                pts = pts[None, ...]
            state = np.zeros((*pts.shape[:-1], 6), dtype=np.float32)
            state[..., :3] = pts
            return fem.write_nodal_state_to_sim(state)
        raise AttributeError("wrapped Isaac deformable object exposes no nodal position setter")

    def get_node_count(self) -> int:
        return _point_count(self.get_node_positions())

    def reset(self) -> Any:
        if hasattr(self._obj, "restore_nodes"):
            return self._obj.restore_nodes()
        if hasattr(self._obj, "apply_saved_pose"):
            return self._obj.apply_saved_pose()
        if hasattr(self._obj, "reset"):
            return self._obj.reset()
        return None


class IsaacContinuumAdapter:
    """Thin vertical-domain boundary for Isaac Sim PhysX PBD/FEM continuum objects.

    Delegates spawning to an injected ``SceneManager`` via its real 7-argument
    ``create_scene_object(env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)``
    API and wraps created objects into unified protocol handles.
    """

    backend_name: str = sim_backend.ISAACSIM

    def __init__(self, scene_manager: Any = None):
        self._scene_manager = scene_manager

    def supported_domains(self) -> tuple[str, ...]:
        return tuple(
            dom
            for dom, _ in sim_backend.meta(self.backend_name).domain_solvers
            if dom in ("fluid", "cloth", "deformable", "granular")
        )

    def _require_scene_manager(self) -> Any:
        if self._scene_manager is None:
            raise RuntimeError("IsaacContinuumAdapter requires a live Isaac SceneManager attached to a Kit USD stage.")
        return self._scene_manager

    def _spawn_via_scene_manager(
        self,
        *,
        domain: str,
        prim_path: str,
        asset_to_spawn: str | None,
        physics_type: str,
        physics_overrides: dict[str, Any] | None,
        pos: Sequence[float],
        scale: Sequence[float],
        config: dict[str, Any] | None,
    ) -> Any:
        sm = self._require_scene_manager()
        base_cfg = dict(config or {})
        env_id = int(base_cfg.get("env_id", 0))
        default_ori = tuple(base_cfg.get("default_ori", (1.0, 0.0, 0.0, 0.0)))
        physics = dict(base_cfg.get("physics") or {})
        physics["type"] = physics_type
        if physics_overrides:
            physics.update(physics_overrides)
        inst_cfg = {
            **base_cfg,
            "prim_path": prim_path,
            "usd_path": asset_to_spawn,
            "default_pos": tuple(pos),
            "default_ori": default_ori,
            "scale": tuple(scale),
            "physics": physics,
        }
        obj = sm.create_scene_object(
            env_id,
            asset_to_spawn,
            prim_path,
            inst_cfg,
            tuple(pos),
            default_ori,
            tuple(scale),
        )
        if obj is None:
            raise RuntimeError(
                f"Isaac SceneManager skipped spawning {domain!r} at {prim_path!r} "
                "(check device / use_fabric constraints for fluid or garment)."
            )
        return obj

    def spawn_fluid(
        self,
        prim_path: str,
        *,
        material: ContinuumMaterialSpec,
        bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        config: dict[str, Any] | None = None,
    ) -> FluidHandle:
        cfg = dict(config or {})
        if bounds is not None:
            cfg.setdefault("bounds", bounds)
        asset_to_spawn = cfg.get("usd_path") or cfg.get("asset_path")
        obj = self._spawn_via_scene_manager(
            domain="fluid",
            prim_path=prim_path,
            asset_to_spawn=asset_to_spawn,
            physics_type="fluid",
            physics_overrides={"density": material.density},
            pos=pos,
            scale=cfg.get("scale", (1.0, 1.0, 1.0)),
            config=cfg,
        )
        return _IsaacFluidHandle(prim_path, material, obj)

    def spawn_cloth(
        self,
        prim_path: str,
        *,
        material: ContinuumMaterialSpec,
        asset_path: str | None = None,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        config: dict[str, Any] | None = None,
    ) -> ClothHandle:
        cfg = dict(config or {})
        asset_to_spawn = asset_path or cfg.get("usd_path") or "Plane"
        obj = self._spawn_via_scene_manager(
            domain="cloth",
            prim_path=prim_path,
            asset_to_spawn=asset_to_spawn,
            physics_type="garment",
            physics_overrides=None,
            pos=pos,
            scale=scale,
            config=cfg,
        )
        return _IsaacClothHandle(prim_path, material, obj)

    def spawn_deformable(
        self,
        prim_path: str,
        *,
        material: ContinuumMaterialSpec,
        asset_path: str | None = None,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        config: dict[str, Any] | None = None,
    ) -> DeformableHandle:
        cfg = dict(config or {})
        asset_to_spawn = asset_path or cfg.get("usd_path")
        # SceneManager.instantiate_object_wrapper selects DeformableObject via physics.backend="isaac_physx_fem".
        obj = self._spawn_via_scene_manager(
            domain="deformable",
            prim_path=prim_path,
            asset_to_spawn=asset_to_spawn,
            physics_type="dynamic",
            physics_overrides={"backend": "isaac_physx_fem"},
            pos=pos,
            scale=scale,
            config=cfg,
        )
        return _IsaacDeformableHandle(prim_path, material, obj)


def wrap_isaac_handle(obj: Any, kind: str) -> Any:
    """Wrap an Isaac runtime object into its unified ``env.backends.protocol`` adapter."""
    mapping = {
        "robot": IsaacRobotHandleAdapter,
        "object": IsaacSceneObjectAdapter,
        "camera": IsaacCameraHandleAdapter,
        "contact": IsaacContactSensorAdapter,
        "world": IsaacWorldAdapter,
    }
    cls = mapping.get(kind)
    if cls is None:
        raise ValueError(f"unknown Isaac handle kind {kind!r}; expected one of {', '.join(sorted(mapping))}")
    return cls(obj)
