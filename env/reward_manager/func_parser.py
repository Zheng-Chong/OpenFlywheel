"""Reward predicate parser composed from cohesive spatial and task-specific predicate mixins.

Backward-compatible facade preserving ``Func_Parser``, ``_towel_mesh``, and all method
names, signatures, and instance attributes.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

from env.reward_manager._geometry_ops import to_numpy_array
from env.reward_manager._spatial_predicates import SpatialPredicatesMixin
from env.reward_manager._task_predicates import TaskPredicatesMixin, _towel_mesh

if TYPE_CHECKING:
    from env.robot_manager.robot_manager import RobotManager
    from env.scene_manager.layout_manager import LayoutManager

__all__ = ["Func_Parser", "_towel_mesh"]


class Func_Parser(SpatialPredicatesMixin, TaskPredicatesMixin):
    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.pre_state = [{} for _ in range(self.num_envs)]
        self.robot_origin_endpose = [{} for _ in range(self.num_envs)]
        self.joint_ratio_transition_state = [{} for _ in range(self.num_envs)]
        self._block_max_lift = {}
        self._pose_cache = None

    def reset(self):
        self.pre_state = [{} for _ in range(self.num_envs)]
        self.robot_origin_endpose = [{} for _ in range(self.num_envs)]
        self.joint_ratio_transition_state = [{} for _ in range(self.num_envs)]
        self._block_max_lift = {}
        self._pose_cache = None

    def begin_step_cache(self):
        self._pose_cache = {}

    def clear_step_cache(self):
        self._pose_cache = None

    def _get_instance_pose(self, inst_name, env_idx):
        cache = self._pose_cache
        if cache is None:
            return self.layout_manager.get_instance_pose(inst_name=inst_name, env_idx=env_idx)
        key = (env_idx, inst_name)
        if key in cache:
            return cache[key]
        pose = self.layout_manager.get_instance_pose(inst_name=inst_name, env_idx=env_idx)
        cache[key] = pose
        return pose

    def initialize(self, env):
        self.env = env
        self.layout_manager: LayoutManager = env.scene_manager.layout_manager
        self.robot_manager: RobotManager = env.robot_manager

    def init_state(self):
        types = [
            "Rigid",
            "Articulation",
            "Garment",
        ]
        for env_idx in range(self.num_envs):
            if not self.env.success[env_idx]:
                continue
            for type in types:
                for obj in self.layout_manager.get_layout_records(env_idx, type):
                    inst_name = obj["inst_name"]
                    pos, rot = self.layout_manager.get_instance_pose(inst_name=inst_name, env_idx=env_idx)
                    pose = np.concatenate([pos, rot])
                    self.pre_state[env_idx][inst_name] = {
                        "pose": pose,
                    }
                    if type == "Articulation":
                        inst = self.layout_manager.get_scene_object(inst_name=inst_name, env_idx=env_idx)
                        all_joints_info = inst.get_all_joints_info()
                        self.pre_state[env_idx][inst_name].update(all_joints_info)

        for robot in self.robot_manager.robot_list:
            real_endpose = self.robot_manager.get_real_endpose(robot)
            for env_idx in range(self.num_envs):
                if not self.env.success[env_idx]:
                    continue
                self.robot_origin_endpose[env_idx][robot.arm_name] = deepcopy(real_endpose[env_idx])

    def _check_env_success(self, env_idx):
        return self.env.success[env_idx]

    def update_object_state(self, args):
        """Cache the current state of a labeled object for one environment.

        This updates ``self.pre_state[env_idx][inst_name]`` with:
        - ``pose``: concatenated position (xyz) and quaternion (wxyz/xyzw as provided upstream).
        - joint states: only when the instance type is ``Articulation``.

        Args:
            args: Runtime arguments containing at least ``env_idx`` and ``label``.
                ``label`` can also be a callable resolved by ``_select_label()``.

        Returns:
            1.0 if the object is found and state is updated, otherwise 0.0.
        """
        env_idx = args["env_idx"]
        label = self._select_label(args)
        inst_name = self.layout_manager.get_instance_name(label=label, env_idx=env_idx)
        inst = self.layout_manager.get_scene_object(inst_name=inst_name, env_idx=env_idx)
        if inst is None:
            print(f"Instance with label {label} not found in env {env_idx} for update_object_state.")
            return 0.0
        pos, rot = self.layout_manager.get_instance_pose(inst_name=inst_name, env_idx=env_idx)
        pose = np.concatenate(
            [
                np.asarray(pos, dtype=float).reshape(-1)[:3],
                np.asarray(rot, dtype=float).reshape(-1)[:4],
            ]
        )
        self.pre_state[env_idx][inst_name] = {"pose": pose}
        inst_type = self.layout_manager.instance_type_by_env[env_idx].get(inst_name, None)
        if inst_type == "articulation":
            all_joints_info = inst.get_all_joints_info()
            self.pre_state[env_idx][inst_name].update(all_joints_info)
        return 1.0

    def _select_label(self, args: dict):
        """Resolve the effective label from static or callable input.

        If ``args['label']`` is callable, this function calls it with a merged
        argument dictionary: ``args`` + optional ``label_args``.

        Args:
            args: Input argument dictionary that may include ``label`` and
                ``label_args``.

        Returns:
            The resolved label value (typically a string).
        """
        label = args.get("label", None)
        label_args = args.get("label_args", None)

        if callable(label):
            args = args.copy()
            args.update(label_args if label_args is not None else {})
            label = label(args)
        return label

    def select_label_by_zmin(self, args):
        env_idx = args["env_idx"]
        label_list = args["label_list"]

        min_z = float("inf")
        selected_label = None
        for label in label_list:
            inst_name = self.layout_manager.get_instance_name(label=label, env_idx=env_idx)
            if inst_name is None:
                continue
            pos, _ = self._get_instance_pose(inst_name=inst_name, env_idx=env_idx)
            z = pos[2]
            if z < min_z:
                min_z = z
                selected_label = label
        return selected_label

    def get_label_cat_index(self, labels):
        env_index = [[] for _ in range(len(labels))]
        for idx, label in enumerate(labels):
            for env_idx in range(self.num_envs):
                if label is None:
                    env_index[idx].append(None)
                    continue
                object_name = self.layout_manager.get_instance_name(label=label, env_idx=env_idx)
                if object_name is None:
                    env_index[idx].append(None)
                    continue
                data = self.layout_manager.get_instance_metadata(inst_name=object_name, env_idx=env_idx)
                if data is None:
                    cat_id = None
                else:
                    cat_id = data.get("model_id", None)
                if cat_id is None:
                    self.env.success[env_idx] = False
                    env_index[idx].append(None)
                else:
                    env_index[idx].append(cat_id)
        return env_index

    def find_relative_plane(self, label):
        plane = []
        for env_idx in range(self.num_envs):
            object_name = self.layout_manager.get_instance_name(label=label, env_idx=env_idx)
            inst_type = self.layout_manager.instance_type_by_env[env_idx].get(object_name, None)
            if inst_type is None:
                self.env.success[env_idx] = False
                plane.append(None)
                continue

            success = False
            for data in self.layout_manager.get_layout_records(env_idx, inst_type.capitalize()):
                if data.get("inst_name", None) != object_name:
                    continue
                if "relative_plane" in data:
                    plane.append(data["relative_plane"])
                    success = True
                    break
                self.env.success[env_idx] = False
                plane.append(None)
            if not success:
                self.env.success[env_idx] = False
                plane.append(None)

        return plane

    def get_label_pose(self, label):
        pos_list, rot_list = [], []
        for env_idx in range(self.num_envs):
            pos, rot = self.layout_manager.get_instance_pose(label=label, env_idx=env_idx)
            pos = to_numpy_array(pos).flatten() if hasattr(pos, "cpu") else pos
            rot = to_numpy_array(rot).flatten() if hasattr(rot, "cpu") else rot
            pos_list.append(pos)
            rot_list.append(rot)
        return pos_list, rot_list

    def get_label_by_prefix(self, prefix):
        """Collect labels that start with a given prefix for every environment.

        Args:
            prefix: Label prefix to match (e.g., "target", "block").

        Returns:
            List[List[str]]: Per-environment matched labels. The outer list is
            indexed by ``env_idx``.
        """
        label_list = []
        for env_idx in range(self.num_envs):
            labels = self.layout_manager.get_labels_by_prefix(prefix=prefix, env_idx=env_idx)
            label_list.append(labels)
        return label_list

    def get_category_by_label(self, label, env_idx):
        object_name = self.layout_manager.get_instance_name(label=label, env_idx=env_idx)
        if object_name is None:
            return None
        data = self.layout_manager.get_instance_metadata(inst_name=object_name, env_idx=env_idx)
        cat = data.get("model_name", None)
        return cat
