"""TaskEnv entry point for the Genesis backend."""

from omegaconf import open_dict

from env.backends.genesis.base_env import GenesisBaseEnv
from env.environment.task_common import TaskEnvCommon


class GenesisTaskEnv(TaskEnvCommon, GenesisBaseEnv):
    def __init__(self, config, app=None, **kwargs):
        with open_dict(config.sim):
            config.sim.use_fabric = False
        super().__init__(config, app, **kwargs)

    @staticmethod
    def manager_classes():
        from env.backends.genesis.cameras import GenesisCameraManager, GenesisCaptureManager
        from env.backends.genesis.robot_manager import GenesisRobotManager
        from env.backends.genesis.scene_manager import GenesisSceneManager

        return GenesisRobotManager, GenesisSceneManager, GenesisCameraManager, GenesisCaptureManager
