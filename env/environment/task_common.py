from typing import Any, List

from env.environment import task_lifecycle
from env.lidar_manager.lidar_manager import make_lidar_manager
from env.robot_manager.control_manager import ControlSeq


class TaskEnvCommon:
    """Task env flow of every simulation backend. A backend's TaskEnv inherits this, then its BaseEnv, and returns its
    RobotManager, SceneManager, CameraManager and capture manager classes from manager_classes()."""

    @staticmethod
    def manager_classes():
        raise NotImplementedError

    def __init__(self, config, app, **kwargs):
        robot_manager_cls, scene_manager_cls, camera_manager_cls, capture_manager_cls = self.manager_classes()
        self.sim_config = config.sim
        self.scene_config = config.scene
        self.num_envs = self.sim_config.scene.num_envs
        self.env_spacing = self.sim_config.scene.env_spacing
        self.device = self.sim_config.get("device", "cpu")
        self.dt = self.sim_config.dt

        # RobotManager must be created before BaseEnv.__init__ because it
        # provides the InteractiveSceneCfg used to launch the simulation.
        self.robot_config = config.robot
        self.robot_manager = robot_manager_cls(
            num_envs=self.num_envs,
            env_spacing=self.env_spacing,
            config=self.robot_config,
            dt=self.dt,
            device=self.device,
        )
        self._interactiveSceneCfg = self.robot_manager._get_SceneCfg(
            num_envs=self.num_envs, env_spacing=self.env_spacing
        )
        super().__init__(self.sim_config, app=app, interactiveSceneCfg=self._interactiveSceneCfg, **kwargs)
        self.env_seed_list = self.env_seeds

        self.scene_manager = scene_manager_cls(
            self.num_envs,
            self.device,
            self.sim_config.scene.env_spacing,
            use_fabric=self.use_fabric,
            seeds_per_env=self.env_seed_list,
            scene_config=self.scene_config,
            task_config=config.task_env,
        )

        self.robot_manager._load_camera_cfg(config.camera)
        self._keep_only_cameras(config)
        self.capture_config = config.camera
        self.camera_config = config.camera
        self.camera_manager = camera_manager_cls(
            self.num_envs,
            self.camera_config,
            self.device,
            seeds_per_env=self.env_seed_list,
        )
        self.capture_manager = capture_manager_cls(
            self.num_envs,
            self.capture_config,
            self.camera_manager,
            self.device,
        )
        self.lidar_manager = make_lidar_manager(self.robot_config, self.num_envs)  # None unless asked for
        depth_sel = task_lifecycle.resolve_depth_camera_selection(config)
        if depth_sel is not None:
            self.capture_manager._requested_depth_cameras = depth_sel

    @staticmethod
    def _keep_only_cameras(config):
        """Drop cameras not listed in eval_cfg.observation.vision.cameras (all are kept when unset)."""
        task_lifecycle.keep_only_cameras(config)

    def _setup_scene(self, sim):
        self.robot_manager.initialize(sim)
        super()._setup_scene(sim)

    def _post_setup_scene(self, sim):
        self.scene_manager.initialize(sim)
        super()._post_setup_scene(sim)
        self.camera_manager.initialize(sim)
        self.capture_manager.initialize(sim)
        self.camera_manager.post_init()
        if self.lidar_manager:
            self.lidar_manager.initialize(sim)

    def update_seed(self, seed: Any | None = None):
        super().update_seed(seed)
        task_lifecycle.propagate_env_seeds(
            self.env_seeds,
            scene_manager=getattr(self, "scene_manager", None),
            robot_manager=getattr(self, "robot_manager", None),
            camera_manager=getattr(self, "camera_manager", None),
        )

    def _robot_reset_settled(self, pos_tol: float = 1e-3, vel_tol: float = 1e-2) -> bool:
        """Return True once every arm articulation has reached its joint targets with near-zero velocity."""
        return task_lifecycle.robot_reset_settled(
            getattr(self, "robot_manager", None), pos_tol=pos_tol, vel_tol=vel_tol
        )

    def reset(self, seed: Any | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed, options=options)
        self.scene_manager.reload_scene()
        self.robot_manager.reset(init_joints=self.layout_init_joints())
        task_lifecycle.settle_robot_after_reset(self.sim_step, self._robot_reset_settled)
        task_lifecycle.reset_episode_sensors(
            self.camera_manager,
            self.capture_manager,
            lidar_manager=self.lidar_manager,
            camera_offsets=self.layout_entries("Camera"),
        )

    def sync_granular_visuals(self):
        """Have the renderer draw the granular grains (GranularObject.sync_fabric_visuals); call once the reset is
        done, after any step that reloads or re-poses the scene."""
        task_lifecycle.sync_granular_visuals(self.scene_manager)

    def layout_entries(self, key):
        """Per env, its layout's top-level `key` entry, or None."""
        return task_lifecycle.layout_entries(self.scene_manager, self.num_envs, key)

    def layout_init_joints(self):
        """Per env, the arm joints its layout starts from (Robot.init_joint_pos), or None."""
        return task_lifecycle.layout_init_joints(self.scene_manager, self.num_envs)

    def step(self, meta_control_list: List[ControlSeq]):
        self.robot_manager.control_robot(meta_control_list=meta_control_list)

    def close(self):
        task_lifecycle.close_task_managers(
            self.robot_manager,
            self.scene_manager,
            self.camera_manager,
            self.capture_manager,
            lidar_manager=self.lidar_manager,
        )
        super().close()
