"""Thin Isaac Sim / IsaacLab adapter package aligning the reference backend to ``env.backends.protocol``.

All heavy Isaac/Omni/Kit imports are lazy so CPU-only dev/CI hosts can import adapters and
conformance checks without launching Kit.
"""

from __future__ import annotations

__all__ = [
    "IsaacBaseEnv",
    "IsaacCameraHandleAdapter",
    "IsaacContactSensorAdapter",
    "IsaacContinuumAdapter",
    "IsaacRobotHandleAdapter",
    "IsaacSceneManager",
    "IsaacSceneObjectAdapter",
    "IsaacTaskEnv",
    "IsaacWorldAdapter",
    "wrap_isaac_handle",
]


def __getattr__(name: str):
    if name == "IsaacTaskEnv":
        from env.backends.isaacsim.task_env import IsaacTaskEnv

        return IsaacTaskEnv
    if name == "IsaacBaseEnv":
        from env.environment.base_env import BaseEnv

        return BaseEnv
    if name == "IsaacSceneManager":
        from env.scene_manager.scene_manager import SceneManager

        return SceneManager
    if name in (
        "IsaacCameraHandleAdapter",
        "IsaacContactSensorAdapter",
        "IsaacContinuumAdapter",
        "IsaacRobotHandleAdapter",
        "IsaacSceneObjectAdapter",
        "IsaacWorldAdapter",
        "wrap_isaac_handle",
    ):
        from env.backends.isaacsim import adapters

        return getattr(adapters, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
