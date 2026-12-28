"""Genesis simulation backend (static-topology GPU/CPU physics, lazy imports)."""

__all__ = [
    "GenesisBaseEnv",
    "GenesisContinuumAdapter",
    "GenesisSceneManager",
    "GenesisSimEnv",
    "GenesisTaskEnv",
]


def __getattr__(name: str):
    if name == "GenesisBaseEnv":
        from env.backends.genesis.base_env import GenesisBaseEnv

        return GenesisBaseEnv
    if name == "GenesisContinuumAdapter":
        from env.backends.genesis.continuum import GenesisContinuumAdapter

        return GenesisContinuumAdapter
    if name == "GenesisSceneManager":
        from env.backends.genesis.scene_manager import GenesisSceneManager

        return GenesisSceneManager
    if name == "GenesisSimEnv":
        from env.backends.genesis.sim_env import GenesisSimEnv

        return GenesisSimEnv
    if name == "GenesisTaskEnv":
        from env.backends.genesis.task_env import GenesisTaskEnv

        return GenesisTaskEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
