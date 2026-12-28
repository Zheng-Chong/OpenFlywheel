"""Pure simulation-configuration defaults and resolution helpers.

Zero Isaac Sim, Omni, Carb, or Gymnasium imports so config resolution can be
unit-tested directly on CPU-only hosts.
"""

from __future__ import annotations

import os
from typing import Any

DEFAULT_SIM_DEVICE = "cpu"
DEFAULT_USE_FABRIC = False

DEFAULT_PHYSX_CONFIG: dict[str, Any] = {
    "solver_type": 1,
    "min_position_iteration_count": 1,
    "max_position_iteration_count": 255,
    "min_velocity_iteration_count": 0,
    "max_velocity_iteration_count": 255,
    "enable_ccd": False,
    "enable_stabilization": False,
    "enable_enhanced_determinism": False,
    "bounce_threshold_velocity": 0.5,
    "friction_offset_threshold": 0.04,
    "friction_correlation_distance": 0.025,
    "gpu_max_rigid_contact_count": 8388608,
    "gpu_max_rigid_patch_count": 163840,
    "gpu_found_lost_pairs_capacity": 2097152,
    "gpu_found_lost_aggregate_pairs_capacity": 33554432,
    "gpu_total_aggregate_pairs_capacity": 2097152,
    "gpu_collision_stack_size": 100000000,
    "gpu_heap_capacity": 67108864,
    "gpu_temp_buffer_capacity": 16777216,
    "gpu_max_num_partitions": 8,
    "gpu_max_soft_body_contacts": 1048576,
    "gpu_max_particle_contacts": 1048576,
}

DEFAULT_RENDER_CONFIG: dict[str, Any] = {
    "enable_translucency": True,
    "enable_reflections": True,
    "enable_global_illumination": True,
    "antialiasing_mode": "DLAA",
    "enable_dlssg": None,
    "enable_dl_denoiser": None,
    "dlss_mode": 2,
    "enable_direct_lighting": None,
    "samples_per_pixel": None,
    "enable_shadows": None,
    "enable_ambient_occlusion": None,
    "rendering_mode": "quality",
    "carb_settings": None,
}

DEFAULT_NEWTON_CONFIG: dict[str, Any] = {
    "num_substeps": 2,
}

# Grasping needs elliptic cones with a high impratio; mesh-heavy scenes need far more contact slots than the default.
DEFAULT_NEWTON_SOLVER_CONFIG: dict[str, Any] = {
    "integrator": "implicitfast",
    "cone": "elliptic",
    # MuJoCo-Warp has no noslip pass: soft friction lets a pinched 1.5 cm half-cylinder creep out of the pads. Stiff
    # friction (impratio 1000) and multi-point convex contacts hold it best (env/backends/README.md).
    "impratio": 1000.0,
    "enable_multiccd": True,
    "njmax": 4000,
    "nconmax": 2000,
}

DEFAULT_FREQUENCY_SETTINGS: dict[str, Any] = {
    "/app/runLoops/main/rateLimitFrequency": 125,
}

RENDER_KEYS: tuple[str, ...] = tuple(k for k in DEFAULT_RENDER_CONFIG if k != "carb_settings")


def _to_plain_dict(mapping: Any) -> dict[str, Any]:
    if mapping is None:
        return {}
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(mapping, DictConfig):
            return dict(OmegaConf.to_container(mapping, resolve=True))
    except ImportError:
        pass
    return dict(mapping)


def resolve_sim_section(defaults: dict[str, Any], overrides: Any) -> dict[str, Any]:
    """Merge ``overrides`` (dict or DictConfig) on top of a copy of ``defaults``."""
    merged = dict(defaults)
    if overrides is None:
        return merged
    merged.update(_to_plain_dict(overrides))
    return merged


def apply_physx_settings(physx_cfg: Any, config: dict[str, Any]) -> None:
    """Assign each key/value in ``config`` onto ``physx_cfg``."""
    for key, value in config.items():
        setattr(physx_cfg, key, value)


def newton_shape_defaults(dt: float, num_substeps: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute critically damped Newton contact stiffness/damping defaults for two solver steps."""
    timeconst = 2 * dt / num_substeps
    return {"ke": 1 / timeconst**2, "kd": 2 / timeconst, **(overrides or {})}


def resolve_newton_cfg_args(
    config: dict[str, Any],
    dt: float,
    solver_env_override: str | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve Newton config into ``(solver_type, solver_kwargs, shape_kwargs, newton_kwargs)``.

    Pure helper backing ``env.environment.base_env._newton_physics_cfg``.
    """
    cfg = {**DEFAULT_NEWTON_CONFIG, **config}
    cfg.pop("device", None)
    solver = cfg.pop("solver", None) or {}
    steel = cfg.pop("steel", None) or {}
    default_type = cfg.pop("solver_type", "mujoco_warp")
    env_type = solver_env_override if solver_env_override is not None else os.environ.get("ROBODOJO_NEWTON_SOLVER")
    solver_type = env_type or default_type
    if solver_type == "steel":
        solver_kwargs = dict(steel)
    else:
        solver_kwargs = {**DEFAULT_NEWTON_SOLVER_CONFIG, **solver}
    shape_kwargs = newton_shape_defaults(dt, cfg["num_substeps"], cfg.pop("shape", None))
    return solver_type, solver_kwargs, shape_kwargs, cfg
