"""Genesis articulation, contact sensor, and scene views implementing env/backends/protocol.py."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch

from env.backends._common import resolve_matching_names


def _ids(ids: Any, n: int) -> list[int]:
    if ids is None or (isinstance(ids, slice) and ids == slice(None)):
        return list(range(n))
    if isinstance(ids, torch.Tensor):
        return ids.long().tolist()
    return [int(i) for i in ids]


def _np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


class GenesisArticulation:
    """Backend-neutral ``RobotHandle`` + IsaacLab-compatible view over a Genesis URDF entity."""

    def __init__(self, world: Any, origins: np.ndarray, prefix: str, init_joint_pos: dict[str, float]):
        self.world = world
        self.origins = np.asarray(origins, dtype=np.float64)
        self.prefix = prefix
        self.num_instances = world.num_envs
        self._device = torch.device(world.device)
        self._init_joint_pos = dict(init_joint_pos)
        self._version = None
        self.joint_names: list[str] = []
        self.body_names: list[str] = []
        self._limits = np.zeros((0, 2), dtype=np.float64)
        self.data = _GenesisArticulationData(self)
        self.root_physx_view = _GenesisRootView(self)

    def _refresh(self) -> None:
        if self.world.version == self._version:
            return
        self._version = self.world.version
        self.joint_names = list(self.world.robot_joint_names.get(self.prefix, ()))
        self.body_names = list(self.world.robot_body_names.get(self.prefix, ()))
        self._limits = self.world.robot_joint_limits.get(
            self.prefix, np.tile(np.array([-np.pi, np.pi]), (len(self.joint_names), 1))
        )

    @property
    def num_joints(self) -> int:
        self._refresh()
        return len(self.joint_names)

    @property
    def num_bodies(self) -> int:
        self._refresh()
        return len(self.body_names)

    def find_joints(self, name_keys, joint_subset=None, preserve_order=False):
        self._refresh()
        names = self.joint_names if joint_subset is None else joint_subset
        return resolve_matching_names(name_keys, names, preserve_order)

    def find_bodies(self, name_keys, preserve_order=False):
        self._refresh()
        return resolve_matching_names(name_keys, self.body_names, preserve_order)

    def default_joint_pos(self) -> np.ndarray:
        self._refresh()
        q = np.zeros(len(self.joint_names), dtype=np.float64)
        for pattern, value in self._init_joint_pos.items():
            for i, name in enumerate(self.joint_names):
                if re.fullmatch(pattern, name):
                    q[i] = float(value)
        if len(self._limits) == len(q):
            q = np.clip(q, self._limits[:, 0], self._limits[:, 1])
        return q

    def set_joint_position_target(self, target, joint_ids=None, env_ids=None) -> None:
        self._refresh()
        self.world.drives[self.prefix].set_target(_np(target), _ids(joint_ids, len(self.joint_names)), env_ids)

    def set_joint_velocity_target(self, target, joint_ids=None, env_ids=None) -> None:
        self._refresh()
        self.world.drives[self.prefix].set_velocity_target(_np(target), _ids(joint_ids, len(self.joint_names)), env_ids)

    def write_joint_state_to_sim(self, position, velocity, joint_ids=None, env_ids=None) -> None:
        self._refresh()
        jids = _ids(joint_ids, len(self.joint_names))
        envs = _ids(env_ids, self.num_instances)
        pos = _np(position).reshape(-1, len(jids))
        vel = _np(velocity).reshape(-1, len(jids))
        ent = self.world.robot_entities.get(self.prefix)
        self.world.drives[self.prefix].teleport(pos, jids, envs)
        if ent is not None and hasattr(ent, "set_dofs_position"):
            q_full = _np(ent.get_dofs_position()).reshape(self.num_instances, -1)
            qd_full = _np(ent.get_dofs_velocity()).reshape(self.num_instances, -1)
            for row, e in enumerate(envs):
                q_full[e, jids] = pos[row if len(pos) > 1 else 0]
                qd_full[e, jids] = vel[row if len(vel) > 1 else 0]
            arg_q = q_full[0] if self.num_instances == 1 else q_full
            arg_qd = qd_full[0] if self.num_instances == 1 else qd_full
            ent.set_dofs_position(arg_q.astype(np.float32))
            if hasattr(ent, "set_dofs_velocity"):
                ent.set_dofs_velocity(arg_qd.astype(np.float32))

    def reset(self, env_ids=None) -> None:
        pass

    def write_data_to_sim(self) -> None:
        pass

    def update(self, dt: float) -> None:
        pass


class _GenesisArticulationData:
    def __init__(self, art: GenesisArticulation):
        self._art = art

    def _entity(self) -> Any:
        return self._art.world.robot_entities.get(self._art.prefix)

    @property
    def joint_names(self) -> list[str]:
        self._art._refresh()
        return self._art.joint_names

    def _to_dev(self, arr: Any, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=dtype, device=self._art._device)

    @property
    def joint_pos(self) -> torch.Tensor:
        self._art._refresh()
        ent = self._entity()
        n = self._art.num_instances
        m = len(self._art.joint_names)
        if ent is None or not hasattr(ent, "get_dofs_position"):
            return torch.zeros((n, m), dtype=torch.float32, device=self._art._device)
        arr = _np(ent.get_dofs_position()).reshape(n, -1)[:, :m]
        return self._to_dev(arr)

    @property
    def joint_vel(self) -> torch.Tensor:
        self._art._refresh()
        ent = self._entity()
        n = self._art.num_instances
        m = len(self._art.joint_names)
        if ent is None or not hasattr(ent, "get_dofs_velocity"):
            return torch.zeros((n, m), dtype=torch.float32, device=self._art._device)
        arr = _np(ent.get_dofs_velocity()).reshape(n, -1)[:, :m]
        return self._to_dev(arr)

    @property
    def joint_pos_target(self) -> torch.Tensor:
        self._art._refresh()
        return self._to_dev(self._art.world.drives[self._art.prefix].q_target)

    @property
    def joint_vel_target(self) -> torch.Tensor:
        self._art._refresh()
        return self._to_dev(self._art.world.drives[self._art.prefix].qd_target)

    @property
    def default_joint_pos(self) -> torch.Tensor:
        q = self._art.default_joint_pos()
        return self._to_dev(np.tile(q, (self._art.num_instances, 1)))

    @property
    def default_joint_vel(self) -> torch.Tensor:
        return torch.zeros_like(self.default_joint_pos)

    @property
    def soft_joint_pos_limits(self) -> torch.Tensor:
        self._art._refresh()
        lim = np.tile(self._art._limits, (self._art.num_instances, 1, 1))
        return self._to_dev(lim)

    @property
    def body_link_pose_w(self) -> torch.Tensor:
        self._art._refresh()
        ent = self._entity()
        n = self._art.num_instances
        nb = len(self._art.body_names)
        if ent is None or not hasattr(ent, "get_links_pos"):
            out = np.zeros((n, nb, 7), dtype=np.float32)
            out[..., 3] = 1.0
            return self._to_dev(out)
        pos = _np(ent.get_links_pos()).reshape(n, nb, 3) + self._art.origins[:, None, :]
        quat = _np(ent.get_links_quat()).reshape(n, nb, 4)
        return self._to_dev(np.concatenate([pos, quat], axis=-1))

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.body_link_pose_w[..., :3]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.body_link_pose_w[..., 3:]

    @property
    def body_state_w(self) -> torch.Tensor:
        pose = self.body_link_pose_w
        return torch.cat([pose, torch.zeros(*pose.shape[:-1], 6, device=pose.device, dtype=pose.dtype)], dim=-1)

    @property
    def root_pose_w(self) -> torch.Tensor:
        return self.body_link_pose_w[:, 0]

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self.root_pose_w[:, :3]

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self.root_pose_w[:, 3:]


class _GenesisRootView:
    def __init__(self, art: GenesisArticulation):
        self._art = art

    def get_jacobians(self) -> torch.Tensor:
        self._art._refresh()
        n = self._art.num_instances
        nb = max(0, len(self._art.body_names) - 1)
        nj = len(self._art.joint_names)
        out = np.zeros((n, nb, 6, nj), dtype=np.float32)
        ent = self._art.world.robot_entities.get(self._art.prefix)
        if ent is None or not hasattr(ent, "get_jacobian"):
            return torch.tensor(out, dtype=torch.float32, device=self._art._device)
        for k, bname in enumerate(self._art.body_names[1:]):
            link = ent.get_link(bname) if hasattr(ent, "get_link") else None
            if link is None:
                continue
            jac = _np(ent.get_jacobian(link))
            if jac.ndim == 2:
                out[:, k, :, :] = jac[:6, :nj][None, ...]
            elif jac.ndim == 3:
                out[:, k, :, :] = jac[:n, :6, :nj]
        return torch.tensor(out, dtype=torch.float32, device=self._art._device)


class GenesisContactSensor:
    """Backend-neutral ``ContactSensorHandle`` over Genesis link net contact forces."""

    def __init__(self, articulation: GenesisArticulation, body_names):
        self.articulation = articulation
        self.body_names = list(body_names)
        self.data = self

    @property
    def net_forces_w(self) -> torch.Tensor:
        art = self.articulation
        art._refresh()
        n = art.num_instances
        out = np.zeros((n, len(self.body_names), 3), dtype=np.float32)
        ent = art.world.robot_entities.get(art.prefix)
        if ent is None or not hasattr(ent, "get_links_net_contact_force"):
            return torch.tensor(out, dtype=torch.float32, device=art._device)
        raw = _np(ent.get_links_net_contact_force())
        if raw.ndim == 2:
            raw = raw[None, ...]
        name_to_idx = {b: i for i, b in enumerate(art.body_names)}
        for k, bname in enumerate(self.body_names):
            idx = name_to_idx.get(bname)
            if idx is not None and idx < raw.shape[1]:
                out[:, k, :] = raw[:n, idx, :3]
        return torch.tensor(out, dtype=torch.float32, device=art._device)


class GenesisScene:
    """InteractiveScene stand-in exposing articulations, sensors, and ``env_origins``."""

    def __init__(self, env_origins: np.ndarray, device: str = "cpu"):
        self.env_origins = torch.tensor(env_origins, dtype=torch.float32, device=device)
        self.num_envs = len(env_origins)
        self.articulations: dict[str, GenesisArticulation] = {}
        self.sensors: dict[str, GenesisContactSensor] = {}

    def __getitem__(self, name: str):
        if name in self.articulations:
            return self.articulations[name]
        return self.sensors[name]

    def keys(self):
        return [*self.articulations, *self.sensors]

    def write_data_to_sim(self) -> None:
        pass

    def update(self, dt: float) -> None:
        pass
