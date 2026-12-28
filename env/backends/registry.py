"""Lazy backend registry mapping simulation backend names to TaskEnv classes, runtime hooks, and continuum adapters."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import os
from typing import Any

from env import sim_backend

_TASK_ENV_REGISTRY: dict[str, str | type[Any]] = {
    sim_backend.ISAACSIM: "env.backends.isaacsim.task_env:IsaacTaskEnv",
    sim_backend.ISAACLAB_NEWTON: "env.backends.isaacsim.task_env:IsaacTaskEnv",
    sim_backend.MUJOCO: "env.backends.mujoco.task_env:MujocoTaskEnv",
    sim_backend.GENESIS: "env.backends.genesis.task_env:GenesisTaskEnv",
}


def _prepare_mujoco_runtime() -> str:
    from env.backends.mujoco.cameras import default_gl_backend

    return default_gl_backend()


def _prepare_genesis_runtime() -> str:
    """Default headless OpenGL platform for Genesis Rasterizer without importing MuJoCo."""
    return os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def _prepare_kit_runtime() -> None:
    return None


_RUNTIME_HOOK_REGISTRY: dict[str, Callable[[], Any]] = {
    sim_backend.ISAACSIM: _prepare_kit_runtime,
    sim_backend.ISAACLAB_NEWTON: _prepare_kit_runtime,
    sim_backend.MUJOCO: _prepare_mujoco_runtime,
    sim_backend.GENESIS: _prepare_genesis_runtime,
}

_CONTINUUM_ADAPTER_REGISTRY: dict[str, str | type[Any]] = {
    sim_backend.ISAACSIM: "env.backends.isaacsim.adapters:IsaacContinuumAdapter",
    sim_backend.GENESIS: "env.backends.genesis.continuum:GenesisContinuumAdapter",
}


def _resolve_target(target: str | Any) -> Any:
    if isinstance(target, str):
        module_name, _, attr_name = target.partition(":")
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    return target


def register_task_env(name: str, target: str | type[Any]) -> None:
    """Register or override the TaskEnv class (or ``module:attr`` import spec) for ``name``."""
    _TASK_ENV_REGISTRY[str(name)] = target


def register_runtime_hook(name: str, hook: Callable[[], Any]) -> None:
    """Register or override the per-backend process runtime setup hook."""
    _RUNTIME_HOOK_REGISTRY[str(name)] = hook


def list_registered_backends() -> tuple[str, ...]:
    return tuple(sorted(_TASK_ENV_REGISTRY.keys()))


def get_task_env_class(name: str | None = None) -> type[Any]:
    backend = sim_backend.validate(name or sim_backend.current())
    target = _TASK_ENV_REGISTRY.get(backend)
    if target is None:
        raise ValueError(f"no TaskEnv registered for simulation backend {backend!r}")
    return _resolve_target(target)


def prepare_backend_runtime(name: str | None = None) -> Any:
    """Run backend-specific headless runtime initialization (GL platform, etc.) without scattered if/else."""
    backend = sim_backend.validate(name or sim_backend.current())
    hook = _RUNTIME_HOOK_REGISTRY.get(backend)
    return hook() if hook is not None else None


def get_continuum_adapter(name: str | None = None, **kwargs: Any) -> Any:
    """Instantiate the vertical physics domain (fluid/cloth/deformable) adapter for ``name``."""
    backend = sim_backend.validate(name or sim_backend.current())
    target = _CONTINUUM_ADAPTER_REGISTRY.get(backend)
    if target is None:
        raise NotImplementedError(
            f"simulation backend {backend!r} has no vertical continuum domain adapter; use 'isaacsim' or 'genesis'."
        )
    cls = _resolve_target(target)
    return cls(**kwargs)
