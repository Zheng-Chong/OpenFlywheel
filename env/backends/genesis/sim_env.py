"""IsaacRLEnv stand-in for the Genesis backend."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from env.backends._common import grid_origins
from env.backends.genesis.articulation import GenesisArticulation, GenesisContactSensor, GenesisScene
from env.backends.genesis.world import GenesisWorld


class GenesisSimContext:
    def __init__(self, env: GenesisSimEnv, device: str):
        self._env = env
        self.device = device
        self.is_rendering = True

    @property
    def current_time(self) -> float:
        return self._env.world.current_time

    def render(self) -> None:
        pass

    def has_gui(self) -> bool:
        return False

    def has_rtx_sensors(self) -> bool:
        return False


class GenesisSimEnv:
    def __init__(
        self,
        num_envs: int,
        env_spacing: float,
        dt: float,
        decimation: int,
        render_interval: int,
        device: str,
        robots,
        gravity=(0.0, 0.0, -9.81),
        gs_module: Any = None,
    ):
        self.num_envs = int(num_envs)
        self.env_spacing = float(env_spacing)
        self.physics_dt = float(dt)
        self.step_dt = float(dt) * int(decimation)
        self.cfg = SimpleNamespace(
            sim=SimpleNamespace(dt=dt, render_interval=render_interval, device=device),
            decimation=decimation,
        )
        origins = grid_origins(self.num_envs, self.env_spacing)
        self.world = GenesisWorld(
            self.num_envs,
            dt,
            env_spacing=self.env_spacing,
            gravity=gravity,
            device=device,
            gs_module=gs_module,
        )
        for key, spec, pose in robots:
            self.world.add_robot(f"{key}/", spec, pose[:3], pose[3:])
        self.scene = GenesisScene(origins, device=device)
        for key, spec, _ in robots:
            art = GenesisArticulation(self.world, origins, f"{key}/", spec.init_joint_pos)
            self.scene.articulations[key] = art
            if spec.finger_pads:
                self.scene.sensors[f"{key}_pads"] = GenesisContactSensor(art, spec.finger_pads.values())
        self.sim = GenesisSimContext(self, device)
        self._sim_step_counter = 0

    def setup(self, func: dict[str, Any]) -> None:
        func["_setup_scene"](self)
        func["_post_setup_scene"](self)
        self._reset_idx = func["_reset_idx"]

    def compile(self, *, force: bool = False) -> bool:
        return self.world.compile(force=force)

    def sim_step(self, render: bool = True) -> None:
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.world.step()

    def reset(self, seed=None, options=None):
        self.compile()
        self._reset_idx(self, None)
        return None, {}

    def close(self) -> None:
        self.world = None
