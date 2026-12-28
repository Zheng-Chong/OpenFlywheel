from env.backends._common import make_nonkit_robot_manager_class
from env.backends.mujoco.robots import get_robot_spec

_BaseNonKitRobotManager = make_nonkit_robot_manager_class(spec_loader=get_robot_spec)


class MujocoRobotManager(_BaseNonKitRobotManager):
    """RobotManager on the MuJoCo backend: the same robot classes, control and state code over MjArticulation; each
    robot's model comes from its RobotSpec (env/backends/mujoco/robots.py) with the robot yml's overrides."""
