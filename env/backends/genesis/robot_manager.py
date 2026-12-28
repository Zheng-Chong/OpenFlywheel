from env.backends._common import make_nonkit_robot_manager_class

_BaseNonKitRobotManager = make_nonkit_robot_manager_class()


class GenesisRobotManager(_BaseNonKitRobotManager):
    """RobotManager on the Genesis backend consuming unified specs from env.robot_manager.robot_config.specs."""
