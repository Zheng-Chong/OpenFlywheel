"""Structural backend contracts shared across Isaac Sim, Newton, and MuJoCo.

Pure stdlib module (zero Isaac Sim, Omni, PyTorch, or MuJoCo imports) so contract
checks can run on CPU-only dev/CI hosts.

Notes:
- ``isaacsim`` and ``isaaclab_newton`` share ``BaseEnv`` (``env/environment/base_env.py``)
  and ``SceneManager`` (``env/scene_manager/scene_manager.py``); Newton only adds
  stage-import/physics helper functions in ``env/backends/newton/physics.py``.
- ``mujoco`` implements ``MujocoBaseEnv`` (``env/backends/mujoco/base_env.py``) and
  ``MujocoSceneManager`` (``env/backends/mujoco/scene_manager.py``).
- ``create_scene_object`` and ``register_scene_object`` intentionally differ in
  signature between USD/Isaac and MuJoCo and are excluded from ``BaseSceneManager``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

SIM_BACKEND_METHODS: tuple[str, ...] = (
    "launch_sim",
    "render",
    "sim_step",
    "reset",
    "close",
    "update_seed",
    "get_env_seed",
    "_setup_scene",
    "_reset_idx",
    "_post_setup_scene",
)

SCENE_MANAGER_METHODS: tuple[str, ...] = (
    "is_path_taken",
    "update_env_seeds",
    "initialize",
    "post_init",
    "reload_scene",
    "reload_envs",
    "apply_saved_poses",
    "reload_env_scene",
    "spawn_scene_objects",
    "spawn_category_objects",
    "clear_scene_objects",
    "relocate_stale_objects",
    "is_global_config_key",
    "get_objects",
    "close",
)


@runtime_checkable
class SimBackend(Protocol):
    """Contract satisfied by ``BaseEnv`` (Isaac/Newton) and ``MujocoBaseEnv``."""

    config: Any
    device: Any
    use_fabric: bool
    sim: Any
    env_seeds: list[int] | None

    def launch_sim(self, config: Any) -> Any: ...

    def render(self) -> Any: ...

    def sim_step(self, render: bool = True) -> Any: ...

    def reset(self, seed: Any | None = None, options: dict[str, Any] | None = None) -> Any: ...

    def close(self) -> Any: ...

    def update_seed(self, seed: Any | None = None) -> Any: ...

    def get_env_seed(self, env_id: int) -> int | None: ...

    def _setup_scene(self, sim: Any) -> Any: ...

    def _reset_idx(self, env: Any, env_ids: Any = None) -> Any: ...

    def _post_setup_scene(self, sim: Any) -> Any: ...


@runtime_checkable
class BaseSceneManager(Protocol):
    """Contract satisfied by ``SceneManager`` (Isaac/Newton) and ``MujocoSceneManager``."""

    num_envs: int
    device: Any
    env_spacing: float
    use_fabric: bool
    sim: Any
    layout_manager: Any

    def is_path_taken(self, prim_path: str) -> bool: ...

    def update_env_seeds(self, seeds: Sequence[int] | None) -> Any: ...

    def initialize(self, sim: Any) -> Any: ...

    def post_init(self) -> Any: ...

    def reload_scene(self) -> Any: ...

    def reload_envs(self, env_ids: Sequence[int]) -> Any: ...

    def apply_saved_poses(self, env_idx_list: list[int]) -> Any: ...

    def reload_env_scene(self, env_id: int, object_types: list[str] | None = None) -> Any: ...

    def spawn_scene_objects(self, env_id: int, exclude_types: list[str] | None = None) -> Any: ...

    def spawn_category_objects(
        self,
        env_id: int,
        cat_name: Any,
        cat_cfg: Any,
        exclude_types: list[str] | None = None,
    ) -> Any: ...

    def clear_scene_objects(self, env_id: int, exclude_types: list[str] | None = None) -> Any: ...

    def relocate_stale_objects(self, env_id: int, obj_types: list[str] | None = None) -> Any: ...

    def is_global_config_key(self, key: str) -> bool: ...

    def get_objects(
        self,
        env_ids: Any = None,
        object_name: Any = None,
        object_type: Any = None,
    ) -> dict[str, Any]: ...

    def close(self) -> Any: ...


def missing_contract_methods(obj_or_cls: Any, required_methods: Sequence[str]) -> list[str]:
    """Return any required method names that are missing or non-callable on ``obj_or_cls``."""
    return [name for name in required_methods if not callable(getattr(obj_or_cls, name, None))]


@runtime_checkable
class AssetResolverProtocol(Protocol):
    """Backend-agnostic asset resolver mapping logical asset directories to engine-native files."""

    supported_formats: tuple[str, ...]

    def resolve_object(self, obj_dir: Any, *, allow_missing: bool = False) -> Any: ...

    def resolve_room(self, room_dir: Any) -> Any: ...


def check_backend_capabilities(backend_name: str, required: Sequence[str]) -> list[str]:
    """Return any required capability names unsupported by ``backend_name``."""
    from env import sim_backend

    meta = sim_backend.meta(backend_name)
    return sorted(set(required) - meta.capabilities)
