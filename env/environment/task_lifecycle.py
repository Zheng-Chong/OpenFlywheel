"""CPU-testable episode lifecycle, camera filtering, and reset-settling helpers.

Extracted from ``env/environment/task_common.py`` without altering runtime behavior
or adding Isaac Sim / Gymnasium import dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from env.observation_manager.vision_utils import merge_camera_selections, parse_camera_selection

DEFAULT_SETTLE_MAX_STEPS = 300
DEFAULT_SETTLE_CHECK_INTERVAL = 20


def keep_only_cameras(config: Any, keep: Sequence[str] | None = None) -> None:
    """Drop cameras not listed in ``eval_cfg.observation.vision.cameras`` (all are kept when unset)."""
    from omegaconf import OmegaConf, open_dict
    from omegaconf.dictconfig import DictConfig

    if keep is None:
        keep = OmegaConf.select(config, "eval_cfg.observation.vision.cameras")
    if not keep:
        return
    cameras = [k for k, v in config.camera.items() if isinstance(v, DictConfig) and "camera" in v]
    missing = set(keep) - set(cameras)
    if missing:
        raise ValueError(f"observation.vision.cameras lists unknown cameras {sorted(missing)}; have {cameras}")
    with open_dict(config.camera):
        for name in cameras:
            if name not in keep:
                config.camera.pop(name)


def resolve_depth_camera_selection(config: Any) -> bool | set[str] | None:
    """Compute requested depth camera selection from ``eval_cfg.observation.vision``."""
    from omegaconf import OmegaConf

    vision_cfg = OmegaConf.select(config, "eval_cfg.observation.vision")
    if vision_cfg is None:
        return None
    depth_sel = parse_camera_selection(vision_cfg.get("depth", None))
    if vision_cfg.get("approximate_depth", None) is True:
        depth_sel = merge_camera_selections(depth_sel, True)
    return depth_sel


def robot_reset_settled(robot_manager: Any, pos_tol: float = 1e-3, vel_tol: float = 1e-2) -> bool:
    """Return True once every arm articulation has reached its joint targets with near-zero velocity."""
    keys = getattr(robot_manager, "robot_key", None)
    if not keys:
        return False
    robots = getattr(robot_manager, "robot_list", ()) or ()
    # Group driven joint indices per articulation so velocity-controlled wheels/passive joints do not stall check.
    driven_by_key: dict[int, set[int]] = {}
    for idx, key in enumerate(keys):
        if idx < len(robots):
            r = robots[idx]
            s = driven_by_key.setdefault(id(key), set())
            for attr in ("arm_joint_indices", "gripper_joint_indices"):
                vals = getattr(r, attr, None)
                if vals is not None:
                    s.update(int(i) for i in vals)
    seen: set[int] = set()
    checked = False
    for key in keys:
        kid = id(key)
        if kid in seen:
            continue
        seen.add(kid)
        data = getattr(key, "data", None)
        if data is None:
            return False
        q = getattr(data, "joint_pos", None)
        qd = getattr(data, "joint_vel", None)
        q_tgt = getattr(data, "joint_pos_target", None)
        if q is None or qd is None or q_tgt is None:
            return False
        j_ids = sorted(driven_by_key.get(kid) or ())
        if j_ids:
            q_chk, qd_chk, tgt_chk = q[:, j_ids], qd[:, j_ids], q_tgt[:, j_ids]
        else:
            q_chk, qd_chk, tgt_chk = q, qd, q_tgt
        checked = True
        diff = q_chk - tgt_chk
        err = float(diff.abs().max().item()) if hasattr(diff, "abs") else float(abs(diff).max())
        vel = float(qd_chk.abs().max().item()) if hasattr(qd_chk, "abs") else float(abs(qd_chk).max())
        if err > pos_tol or vel > vel_tol:
            return False
    return checked


def settle_robot_after_reset(
    sim_step: Callable[..., Any],
    is_settled: Callable[[], bool],
    max_steps: int = DEFAULT_SETTLE_MAX_STEPS,
    check_interval: int = DEFAULT_SETTLE_CHECK_INTERVAL,
) -> int:
    """Step physics without rendering until ``is_settled()`` returns True or ``max_steps`` is reached.

    Returns the number of physics steps executed.
    """
    steps_run = 0
    for step in range(max_steps):
        sim_step(render=False)
        steps_run += 1
        if step >= check_interval - 1 and (step + 1) % check_interval == 0 and is_settled():
            break
    return steps_run


def reset_episode_sensors(
    camera_manager: Any,
    capture_manager: Any,
    lidar_manager: Any = None,
    camera_offsets: Any = None,
) -> None:
    """Reset cameras (preserving layout offsets), capture manager (soft-reset friendly), and optional lidar."""
    camera_manager.layout_offsets = camera_offsets
    camera_manager.reset()
    capture_manager.reset()
    if lidar_manager:
        lidar_manager.reset()


def sync_granular_visuals(scene_manager: Any) -> None:
    """Call ``sync_fabric_visuals`` on every granular object registered on ``scene_manager``."""
    for env_objs in getattr(scene_manager, "_fluid_objects", []):
        for obj in env_objs.values():
            if hasattr(obj, "sync_fabric_visuals"):
                obj.sync_fabric_visuals()


def layout_entries(scene_manager: Any, num_envs: int, key: str) -> list[Any]:
    """Per env, its saved layout's top-level ``key`` entry, or None."""
    saved = getattr(scene_manager.layout_manager, "saved_layouts", None) or [None] * num_envs
    return [(lay or {}).get(key) for lay in saved]


def layout_init_joints(scene_manager: Any, num_envs: int) -> list[Any]:
    """Per env, the arm joints its layout starts from (``Robot.init_joint_pos``), or None."""
    return [(robot or {}).get("init_joint_pos") for robot in layout_entries(scene_manager, num_envs, "Robot")]


def propagate_env_seeds(
    env_seeds: list[int] | None,
    scene_manager: Any = None,
    robot_manager: Any = None,
    camera_manager: Any = None,
) -> None:
    """Propagate updated per-env seeds to all active scene/robot/camera managers."""
    for manager in (scene_manager, robot_manager, camera_manager):
        if manager is not None:
            manager.update_env_seeds(env_seeds)


def close_task_managers(
    robot_manager: Any,
    scene_manager: Any,
    camera_manager: Any,
    capture_manager: Any,
    lidar_manager: Any = None,
) -> None:
    """Tear down task managers in dependency-safe order."""
    if lidar_manager:
        lidar_manager.destroy()
    capture_manager.destroy()
    camera_manager.destroy()
    robot_manager.close()
    scene_manager.close()
