"""Shared pure helpers for non-Kit simulation backends (MuJoCo, Genesis, and future engines).

Contains zero simulator imports (only stdlib + numpy, plus lazy RobotManager import inside NonKitRobotManager).
"""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

import numpy as np


def resolve_matching_names(
    keys: str | Sequence[str],
    names: Sequence[str],
    preserve_order: bool = False,
) -> tuple[list[int], list[str]]:
    """Return ``(indices, matched_names)`` matching regexes in ``keys`` (same semantics as IsaacLab)."""
    key_list = [keys] if isinstance(keys, str) else list(keys)
    matches = {k: [i for i, n in enumerate(names) if re.fullmatch(k, n)] for k in key_list}
    missing = [k for k, ids in matches.items() if not ids]
    if missing:
        raise ValueError(f"no names match {missing}; available: {list(names)}")
    if preserve_order:
        ids = [i for k in key_list for i in matches[k]]
    else:
        ids = sorted({i for v in matches.values() for i in v})
    return ids, [names[i] for i in ids]


def grid_origins(num_envs: int, spacing: float) -> np.ndarray:
    """IsaacLab-compatible env grid origins (rows of ceil(sqrt(n)), centred on the world origin)."""
    rows = int(np.ceil(np.sqrt(num_envs)))
    cols = int(np.ceil(num_envs / rows))
    ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    x = -(ii.flatten()[:num_envs] - (rows - 1) / 2) * spacing
    y = (jj.flatten()[:num_envs] - (cols - 1) / 2) * spacing
    return np.stack([x, y, np.zeros(num_envs)], axis=1)


def _limit_for_joint(limit: float | dict[str, float] | None, joint_name: str) -> float | None:
    if isinstance(limit, dict):
        return limit.get(joint_name)
    return limit


def per_joint_drives(
    robot_spec: Any,
    joint_names: Sequence[str],
) -> dict[str, tuple[float, float, float | None, float | None]]:
    """Return ``{joint: (kp, kd, effort_limit, velocity_limit)}``; later actuator groups win."""
    result: dict[str, tuple[float, float, float | None, float | None]] = {}
    for group in robot_spec.actuators.values():
        for joint in joint_names:
            if any(re.fullmatch(p, joint) for p in group.joint_names_expr):
                kp = float(group.stiffness) if group.stiffness is not None else 0.0
                kd = float(group.damping) if group.damping is not None else 0.0
                eff = _limit_for_joint(group.effort_limit_sim, joint)
                vel = _limit_for_joint(group.velocity_limit_sim, joint)
                result[joint] = (
                    kp,
                    kd,
                    float(eff) if eff is not None else None,
                    float(vel) if vel is not None else None,
                )
    return result


class JointSpeedLimiter:
    """Ramps ``q_ref`` toward ``q_target`` capped by per-joint ``velocity_limit_sim`` (PhysX drive parity)."""

    def __init__(
        self,
        num_envs: int,
        joint_names: Sequence[str],
        velocity_limits: Sequence[float | None],
        effort_limits: Sequence[float | None] | None = None,
    ):
        self.num_envs = int(num_envs)
        self.joint_names = list(joint_names)
        self.n_joints = len(self.joint_names)
        self.velocity_limits = np.array(
            [np.inf if (v is None or v <= 0) else float(v) for v in velocity_limits],
            dtype=np.float64,
        )
        self.effort_limits = (
            np.array(
                [np.inf if (e is None or e <= 0) else float(e) for e in effort_limits],
                dtype=np.float64,
            )
            if effort_limits is not None
            else np.full(self.n_joints, np.inf, dtype=np.float64)
        )
        self.q_target = np.zeros((self.num_envs, self.n_joints), dtype=np.float64)
        self.qd_target = np.zeros((self.num_envs, self.n_joints), dtype=np.float64)
        self.q_ref = np.zeros((self.num_envs, self.n_joints), dtype=np.float64)

    def teleport(self, position: np.ndarray, joint_ids: Sequence[int] | None = None, env_ids=None) -> None:
        envs = list(range(self.num_envs)) if env_ids is None else [int(e) for e in env_ids]
        jids = list(range(self.n_joints)) if joint_ids is None else [int(j) for j in joint_ids]
        pos = np.asarray(position, dtype=np.float64).reshape(-1, len(jids))
        for row, e in enumerate(envs):
            vals = pos[row if len(pos) > 1 else 0]
            self.q_target[e, jids] = vals
            self.q_ref[e, jids] = vals
            self.qd_target[e, jids] = 0.0

    def set_target(self, target: np.ndarray, joint_ids: Sequence[int] | None = None, env_ids=None) -> None:
        envs = list(range(self.num_envs)) if env_ids is None else [int(e) for e in env_ids]
        jids = list(range(self.n_joints)) if joint_ids is None else [int(j) for j in joint_ids]
        vals = np.asarray(target, dtype=np.float64).reshape(-1, len(jids))
        for row, e in enumerate(envs):
            self.q_target[e, jids] = vals[row if len(vals) > 1 else 0]

    def set_velocity_target(self, target: np.ndarray, joint_ids: Sequence[int] | None = None, env_ids=None) -> None:
        envs = list(range(self.num_envs)) if env_ids is None else [int(e) for e in env_ids]
        jids = list(range(self.n_joints)) if joint_ids is None else [int(j) for j in joint_ids]
        vals = np.asarray(target, dtype=np.float64).reshape(-1, len(jids))
        for row, e in enumerate(envs):
            self.qd_target[e, jids] = vals[row if len(vals) > 1 else 0]

    def step(self, dt: float) -> np.ndarray:
        """Advance ``q_ref`` toward ``q_target`` by at most ``velocity_limits * dt`` and return a copy."""
        max_step = self.velocity_limits * float(dt)
        delta = np.clip(self.q_target - self.q_ref, -max_step, max_step)
        self.q_ref += delta
        return self.q_ref.copy()

    def clamp_torque(self, torque: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(torque, dtype=np.float64), -self.effort_limits, self.effort_limits)


def make_nonkit_robot_manager_class(spec_loader=None):
    """Build a RobotManager subclass shared by non-Kit backends (MuJoCo, Genesis, ...)."""
    from env.robot_manager.robot_config.specs import get_robot_spec as default_loader
    from env.robot_manager.robot_manager import RobotManager, merge_init_joint_pos, override_actuators

    loader = spec_loader or default_loader

    class _NonKitRobotManager(RobotManager):
        def _attach_scene_cfg(self, robot_name, robots, idx, cfg):
            if not isinstance(robots, tuple):
                robots = (robots,)
            spec = loader(robot_name)
            if cfg is not None and "enabled_self_collisions" in cfg:
                spec = spec.replace(self_collisions=cfg["enabled_self_collisions"])
            if cfg is not None and "actuators" in cfg:
                actuators = override_actuators(
                    spec.actuators, cfg["actuators"], lambda group, **kw: group.replace(**kw)
                )
                spec = spec.replace(actuators=actuators)
            spec = spec.replace(init_joint_pos=merge_init_joint_pos(spec.init_joint_pos, cfg))
            for robot in robots:
                robot.SceneCfg = None
                robot.robot_spec = spec
            return robots[0] if len(robots) == 1 else robots

        def _get_SceneCfg(self, num_envs, env_spacing, replicate_physics=False):
            entries = []
            for idx, robot in enumerate(self.robot_list):
                robot.finger_pads = robot.robot_spec.finger_pads
                robot.tactile_contact_links = None
                if self.use_scene_cfg[idx]:
                    entries.append((f"robot{idx}", robot.robot_spec, list(robot.entity_origin_pose)))
            return entries

    return _NonKitRobotManager
