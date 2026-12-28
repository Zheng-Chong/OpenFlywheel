"""Vertical physics domain (fluid / cloth / deformable) boundary for the Genesis backend.

Production Genesis runs strictly enforce rigid + articulation capabilities by default.
Vertical continuum domains (SPH fluid, PBD cloth, FEM deformable) are reserved behind an
explicit opt-in flag (``experimental=True`` or ``OFW_GENESIS_EXPERIMENTAL_CONTINUUM=1``)
so teams can evaluate Genesis MPM/SPH/PBD/FEM tasks without weakening production gates.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from typing import Any

import numpy as np

from env import sim_backend
from env.backends.genesis.world import _load_genesis, _to_numpy
from env.backends.protocol import (
    ClothHandle,
    ContinuumMaterialSpec,
    DeformableHandle,
    FluidHandle,
)

EXPERIMENTAL_ENV_VAR = "OFW_GENESIS_EXPERIMENTAL_CONTINUUM"


def experimental_continuum_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(EXPERIMENTAL_ENV_VAR, "").strip().lower() in ("1", "true", "yes", "on")


def build_genesis_continuum_entity(gs: Any, scene: Any, spec: dict[str, Any]) -> Any:
    """Instantiate one Genesis SPH/MPM/PBD/FEM entity on an unbuilt ``gs.Scene`` from a plain spec dict."""
    domain = str(spec["domain"]).lower()
    extra = dict(spec.get("extra") or {})
    density = float(spec.get("density", 1000.0))
    pos = tuple(float(v) for v in (spec.get("pos") or (0.0, 0.0, 0.0)))
    scale = tuple(float(v) for v in (spec.get("scale") or (1.0, 1.0, 1.0)))
    asset_path = spec.get("asset_path")

    if domain == "fluid":
        solver = str(
            spec.get("solver")
            or sim_backend.domain_solver("fluid", sim_backend.GENESIS, include_experimental=True)
            or "sph"
        ).lower()
        mat_ns = gs.materials
        if solver == "mpm" and hasattr(mat_ns, "MPM"):
            gs_mat = mat_ns.MPM.Liquid(rho=density, **extra)
        else:
            gs_mat = mat_ns.SPH.Liquid(rho=density, **extra)
        bounds = spec.get("bounds")
        if bounds is not None:
            morph = gs.morphs.Box(lower=tuple(bounds[0]), upper=tuple(bounds[1]))
        else:
            size = tuple(spec.get("size") or (0.08, 0.08, 0.08))
            morph = gs.morphs.Box(pos=pos, size=size)
        return scene.add_entity(morph=morph, material=gs_mat)

    if domain == "cloth":
        gs_mat = gs.materials.PBD.Cloth(rho=density, **extra)
        if asset_path:
            morph = gs.morphs.Mesh(file=asset_path, pos=pos, scale=scale)
        else:
            size = tuple(spec.get("size") or (0.25, 0.25, 0.002))
            morph = gs.morphs.Box(pos=pos, size=size)
        return scene.add_entity(morph=morph, material=gs_mat)

    if domain == "deformable":
        fem_kwargs: dict[str, Any] = {"rho": density}
        if spec.get("youngs_modulus") is not None:
            fem_kwargs["E"] = float(spec["youngs_modulus"])
        if spec.get("poissons_ratio") is not None:
            fem_kwargs["nu"] = float(spec["poissons_ratio"])
        fem_kwargs.update(extra)
        gs_mat = gs.materials.FEM.Elastic(**fem_kwargs)
        if asset_path:
            morph = gs.morphs.Mesh(file=asset_path, pos=pos, scale=scale)
        else:
            size = tuple(spec.get("size") or (0.05, 0.05, 0.05))
            morph = gs.morphs.Box(pos=pos, size=size)
        return scene.add_entity(morph=morph, material=gs_mat)

    raise ValueError(f"unsupported Genesis continuum domain {domain!r}")


class _GenesisContinuumBase:
    """Shared deferred-entity resolution and SceneManager lifecycle hooks for Genesis continuum handles."""

    def __init__(
        self,
        prim_path: str,
        material: ContinuumMaterialSpec,
        entity: Any = None,
        *,
        world: Any = None,
        item_name: str | None = None,
    ):
        self.prim_path = prim_path
        self.material = material
        self._entity = entity
        self._world = world
        self._item_name = item_name or prim_path

    def _resolve_entity(self) -> Any:
        if self._world is not None:
            ent = getattr(self._world, "continuum_entities", {}).get(self._item_name)
            if ent is not None:
                return ent
        return self._entity

    def apply_saved_pose(self) -> None:
        self.reset()

    def relocate_offscreen(self) -> None:
        return None

    def destroy(self) -> None:
        if self._world is not None and hasattr(self._world, "remove_continuum_item"):
            self._world.remove_continuum_item(self._item_name)
        self._entity = None


class GenesisFluidObject(_GenesisContinuumBase):
    """``FluidHandle`` backed by a Genesis SPH/MPM particle entity."""

    def __init__(
        self,
        prim_path: str,
        material: ContinuumMaterialSpec,
        entity: Any = None,
        default_positions: np.ndarray | None = None,
        *,
        world: Any = None,
        item_name: str | None = None,
    ):
        super().__init__(prim_path, material, entity, world=world, item_name=item_name)
        self._default_positions = default_positions

    def initialize(self) -> None:
        if self._default_positions is None:
            pos = self.get_particle_positions()
            if pos.size:
                self._default_positions = pos.copy()

    def get_particle_positions(self) -> np.ndarray:
        ent = self._resolve_entity()
        if ent is None:
            return np.zeros((0, 3), dtype=np.float32)
        if hasattr(ent, "get_particles_pos"):
            return _to_numpy(ent.get_particles_pos(), dtype=np.float32)
        if hasattr(ent, "get_state"):
            st = ent.get_state()
            return _to_numpy(getattr(st, "pos", st), dtype=np.float32)
        return np.zeros((0, 3), dtype=np.float32)

    def get_particle_velocities(self) -> np.ndarray:
        ent = self._resolve_entity()
        if ent is None:
            return np.zeros((0, 3), dtype=np.float32)
        if hasattr(ent, "get_particles_vel"):
            return _to_numpy(ent.get_particles_vel(), dtype=np.float32)
        if hasattr(ent, "get_state"):
            st = ent.get_state()
            vel = getattr(st, "vel", None)
            if vel is not None:
                return _to_numpy(vel, dtype=np.float32)
        return np.zeros_like(self.get_particle_positions())

    def set_particle_positions(self, positions: Any) -> None:
        ent = self._resolve_entity()
        if ent is None:
            return
        arr = np.asarray(positions, dtype=np.float32)
        if hasattr(ent, "set_particles_pos"):
            ent.set_particles_pos(arr)
        elif hasattr(ent, "set_position"):
            ent.set_position(arr)

    def get_particle_count(self) -> int:
        pos = self.get_particle_positions()
        if pos.ndim == 3:
            return int(pos.shape[1])
        return int(pos.shape[0]) if pos.size else 0

    def reset(self) -> None:
        if self._default_positions is not None:
            self.set_particle_positions(self._default_positions)


class GenesisClothObject(_GenesisContinuumBase):
    """``ClothHandle`` backed by a Genesis PBD cloth entity."""

    def __init__(
        self,
        prim_path: str,
        material: ContinuumMaterialSpec,
        entity: Any = None,
        default_vertices: np.ndarray | None = None,
        *,
        world: Any = None,
        item_name: str | None = None,
    ):
        super().__init__(prim_path, material, entity, world=world, item_name=item_name)
        self._default_vertices = default_vertices
        self._pinned: dict[int, np.ndarray | None] = {}

    def initialize(self) -> None:
        if self._default_vertices is None:
            verts = self.get_vertex_positions()
            if verts.size:
                self._default_vertices = verts.copy()

    def get_vertex_positions(self) -> np.ndarray:
        ent = self._resolve_entity()
        if ent is None:
            return np.zeros((0, 3), dtype=np.float32)
        if hasattr(ent, "get_particles_pos"):
            return _to_numpy(ent.get_particles_pos(), dtype=np.float32)
        if hasattr(ent, "get_vertices"):
            return _to_numpy(ent.get_vertices(), dtype=np.float32)
        return np.zeros((0, 3), dtype=np.float32)

    def set_vertex_positions(self, positions: Any) -> None:
        ent = self._resolve_entity()
        if ent is None:
            return
        arr = np.asarray(positions, dtype=np.float32)
        if hasattr(ent, "set_particles_pos"):
            ent.set_particles_pos(arr)
        elif hasattr(ent, "set_vertices"):
            ent.set_vertices(arr)

    def get_vertex_count(self) -> int:
        verts = self.get_vertex_positions()
        if verts.ndim == 3:
            return int(verts.shape[1])
        return int(verts.shape[0]) if verts.size else 0

    def pin_vertices(self, indices: Sequence[int], positions: Any = None) -> None:
        ent = self._resolve_entity()
        idx_list = [int(i) for i in indices]
        pos_arr = None if positions is None else np.asarray(positions, dtype=np.float32)
        if ent is not None and hasattr(ent, "fix_particles"):
            ent.fix_particles(idx_list)
        for k, idx in enumerate(idx_list):
            self._pinned[idx] = pos_arr[k] if pos_arr is not None and len(pos_arr) > k else None

    def reset(self) -> None:
        if self._default_vertices is not None:
            self.set_vertex_positions(self._default_vertices)


class GenesisDeformableObject(_GenesisContinuumBase):
    """``DeformableHandle`` backed by a Genesis FEM/MPM volumetric entity."""

    def __init__(
        self,
        prim_path: str,
        material: ContinuumMaterialSpec,
        entity: Any = None,
        default_nodes: np.ndarray | None = None,
        *,
        world: Any = None,
        item_name: str | None = None,
    ):
        super().__init__(prim_path, material, entity, world=world, item_name=item_name)
        self._default_nodes = default_nodes

    def initialize(self) -> None:
        if self._default_nodes is None:
            nodes = self.get_node_positions()
            if nodes.size:
                self._default_nodes = nodes.copy()

    def get_node_positions(self) -> np.ndarray:
        ent = self._resolve_entity()
        if ent is None:
            return np.zeros((0, 3), dtype=np.float32)
        if hasattr(ent, "get_state"):
            st = ent.get_state()
            return _to_numpy(getattr(st, "pos", st), dtype=np.float32)
        if hasattr(ent, "get_particles_pos"):
            return _to_numpy(ent.get_particles_pos(), dtype=np.float32)
        return np.zeros((0, 3), dtype=np.float32)

    def set_node_positions(self, positions: Any) -> None:
        ent = self._resolve_entity()
        if ent is None:
            return
        arr = np.asarray(positions, dtype=np.float32)
        if hasattr(ent, "set_position"):
            ent.set_position(arr)
        elif hasattr(ent, "set_particles_pos"):
            ent.set_particles_pos(arr)

    def get_node_count(self) -> int:
        nodes = self.get_node_positions()
        if nodes.ndim == 3:
            return int(nodes.shape[1])
        return int(nodes.shape[0]) if nodes.size else 0

    def reset(self) -> None:
        if self._default_nodes is not None:
            self.set_node_positions(self._default_nodes)


class GenesisContinuumAdapter:
    """Opt-in Genesis continuum adapter implementing ``env.backends.protocol.ContinuumDomainAdapter``."""

    backend_name: str = sim_backend.GENESIS

    def __init__(self, world: Any = None, *, experimental: bool | None = None, gs_module: Any = None):
        self._world = world
        self._experimental = experimental
        self._gs = gs_module

    def is_enabled(self) -> bool:
        return experimental_continuum_enabled(self._experimental)

    def supported_domains(self) -> tuple[str, ...]:
        if not self.is_enabled():
            return ()
        return tuple(dom for dom, _ in sim_backend.meta(sim_backend.GENESIS).experimental_domain_solvers)

    def _guard_enabled(self, domain: str) -> None:
        if not self.is_enabled():
            raise NotImplementedError(
                f"Genesis vertical physics domain {domain!r} is disabled by default; "
                f"use --sim-backend isaacsim for production tasks or set {EXPERIMENTAL_ENV_VAR}=1 to opt in."
            )
        if self._world is None:
            raise RuntimeError("GenesisContinuumAdapter requires a GenesisWorld or active Genesis scene.")

    def _uses_deferred_world(self) -> bool:
        return hasattr(self._world, "add_continuum_item")

    def _spawn(self, prim_path: str, spec: dict[str, Any], handle_cls: type[Any], material: ContinuumMaterialSpec):
        self._guard_enabled(spec["domain"])
        if self._uses_deferred_world():
            self._world.add_continuum_item(prim_path, spec)
            return handle_cls(prim_path, material, world=self._world, item_name=prim_path)
        if getattr(self._world, "scene", None) is None:
            raise RuntimeError("GenesisContinuumAdapter requires a GenesisWorld with an active scene.")
        gs = _load_genesis(self._gs or getattr(self._world, "_gs", None))
        ent = build_genesis_continuum_entity(gs, self._world.scene, spec)
        handle = handle_cls(prim_path, material, ent)
        handle.initialize()
        return handle

    def spawn_fluid(
        self,
        prim_path: str,
        *,
        material: ContinuumMaterialSpec,
        bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        config: dict[str, Any] | None = None,
    ) -> FluidHandle:
        spec = {
            "domain": "fluid",
            "solver": material.solver
            or sim_backend.domain_solver("fluid", sim_backend.GENESIS, include_experimental=True)
            or "sph",
            "density": material.density,
            "bounds": tuple(tuple(float(v) for v in b) for b in bounds) if bounds is not None else None,
            "pos": tuple(float(v) for v in pos),
            "size": tuple(float(v) for v in (config or {}).get("size", (0.08, 0.08, 0.08))),
            "extra": material.extra_dict(),
        }
        return self._spawn(prim_path, spec, GenesisFluidObject, material)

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
        spec = {
            "domain": "cloth",
            "solver": material.solver or "pbd",
            "density": material.density,
            "asset_path": asset_path,
            "pos": tuple(float(v) for v in pos),
            "scale": tuple(float(v) for v in scale),
            "size": tuple(float(v) for v in (config or {}).get("size", (0.25, 0.25, 0.002))),
            "extra": material.extra_dict(),
        }
        return self._spawn(prim_path, spec, GenesisClothObject, material)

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
        spec = {
            "domain": "deformable",
            "solver": material.solver or "fem",
            "density": material.density,
            "youngs_modulus": material.youngs_modulus,
            "poissons_ratio": material.poissons_ratio,
            "asset_path": asset_path,
            "pos": tuple(float(v) for v in pos),
            "scale": tuple(float(v) for v in scale),
            "size": tuple(float(v) for v in (config or {}).get("size", (0.05, 0.05, 0.05))),
            "extra": material.extra_dict(),
        }
        return self._spawn(prim_path, spec, GenesisDeformableObject, material)
