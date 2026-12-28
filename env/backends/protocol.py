"""Backend-agnostic runtime handle Protocols for simulation engines.

Pure stdlib module (zero Isaac Sim, Omni, PyTorch, MuJoCo, or Genesis imports) so
conformance tests run cleanly on CPU-only dev/CI hosts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

PHYSICS_DOMAINS: tuple[str, ...] = (
    "rigid",
    "articulation",
    "granular",
    "fluid",
    "cloth",
    "deformable",
)

CONTINUUM_DOMAINS: tuple[str, ...] = ("fluid", "cloth", "deformable", "granular")

ROBOT_HANDLE_METHODS: tuple[str, ...] = (
    "find_joints",
    "find_bodies",
    "default_joint_pos",
    "set_joint_position_target",
    "set_joint_velocity_target",
    "write_joint_state_to_sim",
    "reset",
    "write_data_to_sim",
    "update",
)

SCENE_OBJECT_METHODS: tuple[str, ...] = (
    "get_local_pose",
    "get_world_pose",
    "get_state",
    "set_local_pose",
    "apply_saved_pose",
    "relocate_offscreen",
    "destroy",
    "sample_mesh_vertices",
    "get_bbox",
)

CAMERA_HANDLE_METHODS: tuple[str, ...] = (
    "get_local_pose",
    "get_world_pose",
)

CONTACT_SENSOR_METHODS: tuple[str, ...] = ()

SIM_WORLD_METHODS: tuple[str, ...] = (
    "step",
    "compile",
)

FLUID_HANDLE_METHODS: tuple[str, ...] = (
    "get_particle_positions",
    "get_particle_velocities",
    "set_particle_positions",
    "get_particle_count",
    "reset",
)

CLOTH_HANDLE_METHODS: tuple[str, ...] = (
    "get_vertex_positions",
    "set_vertex_positions",
    "get_vertex_count",
    "pin_vertices",
    "reset",
)

DEFORMABLE_HANDLE_METHODS: tuple[str, ...] = (
    "get_node_positions",
    "set_node_positions",
    "get_node_count",
    "reset",
)

CONTINUUM_ADAPTER_METHODS: tuple[str, ...] = (
    "supported_domains",
    "spawn_fluid",
    "spawn_cloth",
    "spawn_deformable",
)


@dataclass(frozen=True)
class ContinuumMaterialSpec:
    """Backend-neutral vertical physics domain material specification (fluid / cloth / deformable / granular)."""

    domain: str
    solver: str | None = None
    density: float = 1000.0
    youngs_modulus: float | None = None
    poissons_ratio: float | None = None
    viscosity: float | None = None
    surface_tension: float | None = None
    friction: float | None = None
    particle_size: float | None = None
    extra: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.domain not in CONTINUUM_DOMAINS:
            raise ValueError(
                f"unknown continuum domain {self.domain!r}; expected one of {', '.join(CONTINUUM_DOMAINS)}"
            )
        if self.density <= 0:
            raise ValueError(f"density must be positive, got {self.density}")
        if self.poissons_ratio is not None and not (-1.0 < self.poissons_ratio < 0.5):
            raise ValueError(f"poissons_ratio must be in (-1, 0.5), got {self.poissons_ratio}")
        if self.particle_size is not None and self.particle_size <= 0:
            raise ValueError(f"particle_size must be positive, got {self.particle_size}")

    def extra_dict(self) -> dict[str, Any]:
        return dict(self.extra)


@runtime_checkable
class RobotHandle(Protocol):
    num_instances: int
    joint_names: list[str]
    body_names: list[str]
    data: Any
    root_physx_view: Any

    def find_joints(
        self,
        name_keys: str | Sequence[str],
        joint_subset: Sequence[str] | None = None,
        preserve_order: bool = False,
    ) -> tuple[list[int], list[str]]: ...

    def find_bodies(
        self,
        name_keys: str | Sequence[str],
        preserve_order: bool = False,
    ) -> tuple[list[int], list[str]]: ...

    def default_joint_pos(self) -> Any: ...

    def set_joint_position_target(self, target: Any, joint_ids: Any = None, env_ids: Any = None) -> Any: ...

    def set_joint_velocity_target(self, target: Any, joint_ids: Any = None, env_ids: Any = None) -> Any: ...

    def write_joint_state_to_sim(
        self, position: Any, velocity: Any, joint_ids: Any = None, env_ids: Any = None
    ) -> Any: ...

    def reset(self, env_ids: Any = None) -> Any: ...

    def write_data_to_sim(self) -> Any: ...

    def update(self, dt: float) -> Any: ...


@runtime_checkable
class SceneObjectHandle(Protocol):
    prim_path: str

    def get_local_pose(self) -> tuple[Any, Any]: ...

    def get_world_pose(self) -> tuple[Any, Any]: ...

    def get_state(self, is_relative: bool = False) -> dict[str, Any]: ...

    def set_local_pose(self, translation: Any = None, orientation: Any = None) -> Any: ...

    def apply_saved_pose(self) -> Any: ...

    def relocate_offscreen(self) -> Any: ...

    def destroy(self) -> Any: ...

    def sample_mesh_vertices(self) -> tuple[Any, Any, Any, Any]: ...

    def get_bbox(self, is_relative: bool = True) -> Any: ...


@runtime_checkable
class CameraHandle(Protocol):
    name: str
    clipping_range: tuple[float, float]

    def get_local_pose(self) -> tuple[Any, Any]: ...

    def get_world_pose(self) -> tuple[Any, Any]: ...


@runtime_checkable
class ContactSensorHandle(Protocol):
    body_names: list[str]
    net_forces_w: Any


@runtime_checkable
class SimWorldHandle(Protocol):
    current_time: float

    def step(self) -> Any: ...

    def compile(self) -> Any: ...


@runtime_checkable
class FluidHandle(Protocol):
    """Runtime handle for particle/SPH/MPM/PBD fluid volumes."""

    prim_path: str
    material: ContinuumMaterialSpec

    def get_particle_positions(self) -> Any: ...

    def get_particle_velocities(self) -> Any: ...

    def set_particle_positions(self, positions: Any) -> Any: ...

    def get_particle_count(self) -> int: ...

    def reset(self) -> Any: ...


@runtime_checkable
class ClothHandle(Protocol):
    """Runtime handle for PBD/FEM cloth and garment meshes."""

    prim_path: str
    material: ContinuumMaterialSpec

    def get_vertex_positions(self) -> Any: ...

    def set_vertex_positions(self, positions: Any) -> Any: ...

    def get_vertex_count(self) -> int: ...

    def pin_vertices(self, indices: Sequence[int], positions: Any = None) -> Any: ...

    def reset(self) -> Any: ...


@runtime_checkable
class DeformableHandle(Protocol):
    """Runtime handle for volumetric FEM/MPM deformable bodies."""

    prim_path: str
    material: ContinuumMaterialSpec

    def get_node_positions(self) -> Any: ...

    def set_node_positions(self, positions: Any) -> Any: ...

    def get_node_count(self) -> int: ...

    def reset(self) -> Any: ...


@runtime_checkable
class ContinuumDomainAdapter(Protocol):
    """Boundary interface reserving vertical physics domains (fluid / cloth / deformable) per backend."""

    backend_name: str

    def supported_domains(self) -> tuple[str, ...]: ...

    def spawn_fluid(
        self,
        prim_path: str,
        *,
        material: ContinuumMaterialSpec,
        bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        config: dict[str, Any] | None = None,
    ) -> FluidHandle: ...

    def spawn_cloth(
        self,
        prim_path: str,
        *,
        material: ContinuumMaterialSpec,
        asset_path: str | None = None,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        config: dict[str, Any] | None = None,
    ) -> ClothHandle: ...

    def spawn_deformable(
        self,
        prim_path: str,
        *,
        material: ContinuumMaterialSpec,
        asset_path: str | None = None,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        config: dict[str, Any] | None = None,
    ) -> DeformableHandle: ...
