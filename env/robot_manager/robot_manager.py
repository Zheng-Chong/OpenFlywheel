from collections.abc import Sequence
from copy import deepcopy
from importlib import import_module
import inspect
import re
from typing import List, Literal

import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
import transforms3d as t3d

from env.environment.isaaclab_compat import isaaclab_quat, pose_wxyz, writable_usd_dir, wxyz
from env.global_configs import ENV_REGEX_NAMESPACE
from env.robot_manager.control_manager import ControlManager, MetaControl
from env.robot_manager.registry import ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY
from env.robot_manager.runtime_embodiment import resolve_overlay_dir, resolve_runtime_class_spec
from utils.ensure_usd_path import ensure_usd_path


class RobotManager:
    def __init__(
        self,
        num_envs: int,
        env_spacing: int,
        config: DictConfig,
        dt,
        device,
    ):
        self.sim = None  # IsaacRLEnv, or the MuJoCo backend's MjSimEnv
        self.control_manager = ControlManager(num_envs=num_envs, robot_manager=self)
        self.num_envs = num_envs
        self.env_spacing = env_spacing
        self.robots_cfg = config.get("robots", [])
        self.device = device
        self.dt = dt
        self._seeds_per_env: list[int] | None = None

        self.robot_list = []
        self.robot_key = []
        self.target_arm_nums = 0
        self.use_scene_cfg = []
        self.planner = dict()
        self.ik_solver = dict()
        self.robot_origin_endpose = None
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]
        self._robot_obs_name_cache: list[str] | None = None
        self._robot_index_cache: dict[int, int] = {}
        self._robot_by_arm_cache: dict[str, object] = {}
        self._robot_by_gripper_cache: dict[str, object] = {}
        self._link_idx_cache: dict[int, dict[str, int]] = {}
        self._pad_idx_cache: dict[int, list[int]] = {}
        self._tactile_idx_cache: dict[int, tuple[list[int], list[int]]] = {}
        self._last_gripper_target: dict[str, tuple[list[int], torch.Tensor]] = {}
        for idx, cfg in enumerate(self.robots_cfg):
            if not cfg.get("coupled", False):
                robot = self._get_robot(cfg, idx)
                self.robot_list.append(robot)
                self.use_scene_cfg.append(True)
                if robot.robot_name not in self.planner and cfg.get("need_planner", True):
                    self._setup_planner(robot)
                robot.type = cfg.get("type", "target")
                self.target_arm_nums += 1 if robot.type == "target" else 0
            else:
                left_robot, right_robot = self._get_robot(cfg, idx)
                self.robot_list.append(left_robot)
                self.use_scene_cfg.append(True)
                self.robot_list.append(right_robot)
                self.use_scene_cfg.append(False)
                if left_robot.robot_name not in self.planner and cfg.get("need_planner", True):
                    self._setup_planner(left_robot)
                if right_robot.robot_name not in self.planner and cfg.get("need_planner", True):
                    self._setup_planner(right_robot)
                left_robot.type = cfg.get("type", "target")
                right_robot.type = cfg.get("type", "target")
                self.target_arm_nums += 1 if left_robot.type == "target" else 0
                self.target_arm_nums += 1 if right_robot.type == "target" else 0

        self._set_robot_obs_name()
        self._rebuild_robot_caches()

    def _rebuild_robot_caches(self):
        self._robot_index_cache = {id(r): i for i, r in enumerate(self.robot_list)}
        self._robot_by_arm_cache = {r.arm_name: r for r in self.robot_list if hasattr(r, "arm_name")}
        self._robot_by_gripper_cache = {r.gripper_name: r for r in self.robot_list if hasattr(r, "gripper_name")}
        obs_list = []
        for robot in self.robot_list:
            obs_list.append(self.process_name(robot.arm_name))
            obs_list.append(self.process_name(robot.gripper_name))
            obs_list.extend(getattr(robot, "body_dims", {}))
        self._robot_obs_name_cache = obs_list

    def _robot_idx(self, robot) -> int:
        idx = self._robot_index_cache.get(id(robot))
        if idx is not None and idx < len(self.robot_list) and self.robot_list[idx] is robot:
            return idx
        idx = self.robot_list.index(robot)
        self._robot_index_cache[id(robot)] = idx
        return idx

    def update_env_seeds(self, seeds: Sequence[int] | None):
        if seeds is None:
            self._seeds_per_env = None
            return
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.num_envs:
            raise ValueError(f"seed list length {len(seed_list)} does not match num_envs {self.num_envs}.")
        self._seeds_per_env = seed_list

    def get_robot_obs_name(self):
        if self._robot_obs_name_cache is not None and len(self._robot_index_cache) == len(self.robot_list):
            return self._robot_obs_name_cache
        obs_list = []
        for robot in self.robot_list:
            obs_list.append(self.process_name(robot.arm_name))
            obs_list.append(self.process_name(robot.gripper_name))
            obs_list.extend(getattr(robot, "body_dims", {}))
        return obs_list

    def set_robot_init_pose(self, init_joints=None):
        """Drive every robot to its default joints. `init_joints` (per env: {joint name: rad} or None), e.g. a layout's
        Robot.init_joint_pos (a real episode's first frame), replaces those joints and places them there at once, so
        an arm does not sweep across the table on its way from the default pose."""
        for idx, robot in enumerate(self.robot_list):
            key = self.robot_key[idx]
            if robot.robot_type == "arm":
                target_joints = key.data.default_joint_pos.clone()
                target_vel = key.data.default_joint_vel.clone()
                placed = []
                for env_idx, joints in enumerate(init_joints or []):
                    for name, value in (joints or {}).items():
                        if name in key.joint_names:
                            target_joints[env_idx, key.joint_names.index(name)] = float(value)
                            placed.append(env_idx)
                key.set_joint_position_target(target_joints)
                key.set_joint_velocity_target(target_vel)
                if placed:
                    env_ids = sorted(set(placed))
                    ids = torch.tensor(env_ids, device=target_joints.device)
                    key.write_joint_state_to_sim(target_joints[ids], target_vel[ids], env_ids=ids)
                if hasattr(robot, "body_joint_indices"):
                    # The column (76.5 mm/s) and the chassis cannot drive back within the reset steps: place them.
                    ids = robot.body_joint_indices
                    key.write_joint_state_to_sim(target_joints[:, ids], target_vel[:, ids], joint_ids=ids)
                if hasattr(robot, "reset_body_state"):
                    robot.reset_body_state()

    def _body_arrays(self, robot):
        """Measured positions, velocities and the position targets of the robot's body joints, (num_envs, n) each."""
        key = self.robot_key[self._robot_idx(robot)]
        ids = robot.body_joint_indices
        stacked = torch.stack(
            (key.data.joint_pos[:, ids], key.data.joint_vel[:, ids], key.data.joint_pos_target[:, ids]),
            dim=0,
        )
        arr = stacked.detach().cpu().numpy().astype(np.float64)
        return [arr[0], arr[1], arr[2]]

    def _body_pos_and_target(self, robot):
        """Measured positions and position targets of the robot's body joints in one GPU->CPU sync."""
        key = self.robot_key[self._robot_idx(robot)]
        ids = robot.body_joint_indices
        stacked = torch.stack((key.data.joint_pos[:, ids], key.data.joint_pos_target[:, ids]), dim=0)
        arr = stacked.detach().cpu().numpy().astype(np.float64)
        return arr[0], arr[1]

    def get_body_state(self, robot, env_idx_list=None):
        """{env_idx: robot.body_state(...)} from the measured body joints."""
        q, qd, _ = self._body_arrays(robot)
        env_idx_list = range(self.num_envs) if env_idx_list is None else env_idx_list
        return {env_idx: robot.body_state(q[env_idx], qd[env_idx]) for env_idx in env_idx_list}

    def set_robot_init_state(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = range(self.num_envs)

        state_dict = [{} for _ in range(len(env_idx_list))]
        for idx, robot in enumerate(self.robot_list):
            if robot.robot_type == "arm":
                joint_list = self.get_joint(robot=robot)
                if robot.ee_type == "gripper":
                    gripper_scale = robot.gripper_scale
                    val = gripper_scale[1] if robot.gripper_move["sign"] == 1 else gripper_scale[0]
                    mimic = robot.gripper_move["mimic"]
                    gripper_list = [[val, val * mimic[1] + mimic[2]] for _ in range(len(joint_list))]
                elif robot.ee_type == "hand":
                    gripper_list = self.get_end_effector_real_val(robot=robot)
                if hasattr(robot, "body_dims"):
                    # Body keys a policy leaves out hold their targets (the chassis stands still).
                    _, _, target = self._body_arrays(robot)
                    zero = np.zeros(target.shape[1])
                for env_idx in env_idx_list:
                    state_dict[env_idx][self.process_name(robot.arm_name)] = {
                        "position": joint_list[env_idx],
                        "velocity": [0.0] * len(joint_list[env_idx]),
                    }
                    state_dict[env_idx][self.process_name(robot.gripper_name)] = {
                        "position": gripper_list[env_idx],
                        "velocity": [0.0] * len(gripper_list[env_idx]),
                    }
                    if hasattr(robot, "body_dims"):
                        body = robot.body_state(target[env_idx], zero)
                        for name in robot.body_dims:
                            position = [0.0, 0.0] if name == "base_velocity" else body[name]
                            state_dict[env_idx][name] = {"position": position, "velocity": [0.0] * len(position)}

        for env_idx in env_idx_list:
            self.control_manager.update_prev_control(env_idx, MetaControl(state_dict[env_idx]))

    def set_origin_endpose(self):
        for idx, robot in enumerate(self.robot_list):
            delta_endpose = self.get_delta_endpose(robot)
            for env_idx in range(self.num_envs):
                self.robot_origin_endpose[env_idx][robot.arm_name] = deepcopy(delta_endpose[env_idx])

    def get_real_endpose(self, robot, env_idx_list=None, is_relative=True):
        link_name = robot.ee_link_name
        return self.get_link_pose(
            robot,
            link_name=link_name,
            env_idx_list=env_idx_list,
            is_relative=is_relative,
        )

    def get_link_pose(self, robot, link_name, env_idx_list=None, is_relative=False):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        key = self.robot_key[self._robot_idx(robot)]
        key_id = id(key)
        link_map = self._link_idx_cache.get(key_id)
        if link_map is None:
            link_map = {name: i for i, name in enumerate(key.body_names)}
            self._link_idx_cache[key_id] = link_map
        link_idx = link_map.get(link_name)
        if link_idx is None:
            raise ValueError(f"Link name {link_name} not found in robot {robot.robot_name}")

        poses = pose_wxyz(key.data.body_link_pose_w[:, link_idx])
        if is_relative:
            poses = poses.clone()
            poses[:, :3] = poses[:, :3] - self.scene.env_origins
        poses_np = poses.detach().cpu().numpy()

        env_idx_set = set(env_idx_list)
        return {
            env_idx: (poses_np[env_idx].copy() if env_idx in env_idx_set else None) for env_idx in range(self.num_envs)
        }

    def get_joint(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        key = self.robot_key[self._robot_idx(robot)]
        arm_indices = robot.arm_joint_indices
        joints_np = key.data.joint_pos[:, arm_indices].detach().cpu().numpy()
        env_idx_set = set(env_idx_list)
        return {
            env_idx: (joints_np[env_idx].copy() if env_idx in env_idx_set else None) for env_idx in range(self.num_envs)
        }

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        key = self.robot_key[self._robot_idx(robot)]
        gripper_indices = robot.gripper_joint_indices
        joints_np = key.data.joint_pos[:, gripper_indices].detach().cpu().numpy()
        env_idx_set = set(env_idx_list)
        return {
            env_idx: (joints_np[env_idx].copy() if env_idx in env_idx_set else None) for env_idx in range(self.num_envs)
        }

    def get_last_gripper_target(self, env_idx_list=None):
        """Return {gripper_name: {env_idx: [q0, q1]}} from the last GPU-clamped gripper target (synced once on read)."""
        if not self._last_gripper_target:
            return {}
        env_idx_set = set(range(self.num_envs)) if env_idx_list is None else set(env_idx_list)
        out = {}
        synced = {}
        for gname, per_env in self._last_gripper_target.items():
            g_out = {}
            for env_idx, (tensor, row_idx) in per_env.items():
                if env_idx not in env_idx_set:
                    continue
                tid = id(tensor)
                vals = synced.get(tid)
                if vals is None:
                    vals = tensor.detach().cpu().numpy()
                    synced[tid] = vals
                g_out[env_idx] = vals[row_idx].tolist()
            if g_out:
                out[gname] = g_out
        return out

    def get_gripper_force(self, robot, env_idx_list=None):
        """{env_idx: contact force magnitude (N) on each finger pad, in gripper_joints_name order}, from the pad
        ContactSensor (net force: normal squeeze plus friction); None for robots without FINGER_PADS."""
        sensor = getattr(robot, "pad_sensor", None)
        if sensor is None:
            return None
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        cache_key = (id(sensor), id(robot))
        ids = self._pad_idx_cache.get(cache_key)
        if ids is None:
            body_map = {n: i for i, n in enumerate(sensor.body_names)}
            ids = [body_map[robot.finger_pads[name]] for name in robot.gripper_joints_name]
            self._pad_idx_cache[cache_key] = ids
        forces = sensor.data.net_forces_w[:, ids].norm(dim=-1).detach().cpu().numpy()
        return {env_idx: forces[env_idx] for env_idx in env_idx_list}

    def get_delta_endpose(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        delta_matrix = robot.delta_matrix
        real_endpose = self.get_real_endpose(robot, env_idx_list=env_idx_list, is_relative=True)
        results = {}
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                ee_pose = real_endpose[env_idx]
                endpose_arr = np.eye(4)
                endpose_arr[:3, :3] = t3d.quaternions.quat2mat(ee_pose[-4:]) @ delta_matrix
                endpose_arr[:3, 3] = ee_pose[:3]
                res = endpose_arr[:3, 3].tolist() + t3d.quaternions.mat2quat(endpose_arr[:3, :3]).tolist()
                results[env_idx] = res
            else:
                results[env_idx] = None
        return results

    def get_tactile_contact(self, robot, env_idx_list=None):
        """Auxiliary native normal-contact vectors; never hardware taxels or ADC counts."""
        sensor = getattr(robot, "tactile_contact_sensor", None)
        if sensor is None:
            return None
        env_idx_list = list(range(self.num_envs)) if env_idx_list is None else env_idx_list
        names = robot.tactile_contact_links
        key = self.robot_key[self._robot_idx(robot)]
        cache_key = (id(sensor), id(key), id(robot))
        cached = self._tactile_idx_cache.get(cache_key)
        if cached is None:
            s_map = {n: i for i, n in enumerate(sensor.body_names)}
            b_map = {n: i for i, n in enumerate(key.body_names)}
            ids = [s_map[n] for n in names]
            body_ids = [b_map[n] for n in names]
            self._tactile_idx_cache[cache_key] = (ids, body_ids)
        else:
            ids, body_ids = cached
        forces = sensor.data.net_forces_w[:, ids].detach().cpu().numpy()
        positions = key.data.body_pos_w[:, body_ids].detach().cpu().numpy()
        quats = wxyz(key.data.body_quat_w[:, body_ids]).detach().cpu().numpy()
        return {
            idx: {
                "schema": "robodojo.native_normal_contact.v1",
                "timestamp_s": self.sim.sim.current_time,
                "link_names": names,
                "normal_force_world_N": forces[idx].tolist(),
                "link_pose_wxyz": np.concatenate([positions[idx], quats[idx]], axis=-1).tolist(),
                "unit": "N",
                "scope": "aggregate normal contact, includes self-contact; not taxels or total friction force",
                "hardware_connected": False,
            }
            for idx in env_idx_list
        }

    def get_robot_by_arm_name(self, arm_name):
        robot = self._robot_by_arm_cache.get(arm_name)
        if robot is not None and robot.arm_name == arm_name:
            return robot
        for robot in self.robot_list:
            if robot.arm_name == arm_name:
                self._robot_by_arm_cache[arm_name] = robot
                return robot
        raise ValueError(f"No robot found with arm name: {arm_name}")

    def get_robot_by_gripper_name(self, gripper_name):
        robot = self._robot_by_gripper_cache.get(gripper_name)
        if robot is not None and robot.gripper_name == gripper_name:
            return robot
        for robot in self.robot_list:
            if robot.gripper_name == gripper_name:
                self._robot_by_gripper_cache[gripper_name] = robot
                return robot
        raise ValueError(f"No robot found with gripper name: {gripper_name}")

    def plan_endeffector_joint(
        self,
        env_idx: int,
        arm_tag: str,
        target_val=None,
        result=None,
        need_plan: bool = True,
        control_step_num=100,
    ):
        if not need_plan:
            robot = self.get_robot_by_arm_name(arm_tag)
            control_info_list = []
            for i in range(result["position"].shape[0]):
                control_info = dict()
                control_info[self.process_name(robot.gripper_name)] = {
                    "position": result["position"][i],
                    "velocity": [0.0] * result["position"][i].shape[0],
                }
                control_info_list.append(control_info)
            return control_info_list

        robot = self.get_robot_by_arm_name(arm_tag)
        if robot.ee_type == "gripper":
            scale = robot.gripper_scale
            target_arr = np.asarray(target_val, dtype=float).reshape(-1)
            if target_arr.size == len(robot.gripper_joint_indices):
                real_val = target_arr.tolist()
            else:
                target_scalar = float(target_arr.reshape(-1)[0])
                val = (
                    target_scalar * (scale[1] - scale[0]) + scale[0]
                    if robot.gripper_move["sign"] == 1
                    else -target_scalar * (scale[1] - scale[0]) + scale[1]
                )
                real_val = [
                    val,
                    val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                ]
        elif robot.ee_type == "hand":
            real_val = np.asarray(target_val, dtype=float).reshape(-1).tolist()

        control_info_list = []
        now_endeffector_joint = self.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx]

        now_arr = np.asarray(now_endeffector_joint, dtype=float).reshape(-1)
        target_arr = np.asarray(real_val, dtype=float).reshape(-1)
        if now_arr.size == 1 and target_arr.size > 1:
            now_arr = np.full_like(target_arr, float(now_arr.item()))
        if now_arr.size != target_arr.size:
            raise ValueError(
                f"Endeffector joint size mismatch: now={now_arr.size}, target={target_arr.size} for {robot.robot_name}"
            )

        interp_n = int(control_step_num * 0.9)
        for step in range(control_step_num):
            if interp_n <= 1:
                pos = target_arr
            elif step < interp_n:
                alpha = step / float(interp_n - 1)
                pos = now_arr + (target_arr - now_arr) * alpha
            else:
                pos = target_arr
            control_info = dict()
            control_info[self.process_name(robot.gripper_name)] = {
                "position": pos.tolist(),
                "velocity": [0.0] * len(real_val),
            }
            control_info_list.append(control_info)

        return control_info_list

    def plan_ee(
        self,
        env_idx: int,
        arm_tag: str,
        result=None,
        need_plan: bool = False,
    ):
        if result is None or result["status"] != "Success":
            return None
        robot = self.get_robot_by_arm_name(arm_tag)
        control_info_list = []
        for i in range(result["position"].shape[0]):
            control_info = dict()
            control_info[self.process_name(robot.arm_name)] = {
                "position": result["position"][i],
                "velocity": result["velocity"][i],
            }
            control_info_list.append(control_info)
        return control_info_list

    def solve_ik(
        self,
        target_pose: List[float],
        env_idx: int,
        robot,
        trans: Literal["relative", "world"] = "world",
    ):
        now_qpos = self.get_joint(robot, env_idx_list=[env_idx])[env_idx]
        trans_target_pose = deepcopy(target_pose)
        if trans == "relative":
            trans_target_pose = self._trans_from_endlink_to_gripper(target_pose, robot)
        planner = self.ik_solver[robot.robot_name]
        robot_pose = deepcopy(robot.entity_origin_pose)
        return planner.solve_ik_to_joint(now_qpos, trans_target_pose, real_robot_pose=robot_pose)

    def process_name(self, name):
        if name.endswith("_state"):
            return name
        else:
            return name + "_joint_state"

    def restore_name(self, processed_name):
        if processed_name.endswith("_joint_state"):
            name = processed_name[:-12]
            if name.startswith("ee"):
                return "arm" + name[2:]
            else:
                return name
        else:
            return processed_name

    def control_robot(
        self,
        meta_control_list=None,
    ):
        sim = self.sim.sim
        scene = self.scene
        num_envs = scene.num_envs
        plan_lst = [env_idx for env_idx in range(num_envs) if isinstance(meta_control_list[env_idx], MetaControl)]
        plan_num = len(plan_lst)
        if plan_num == 0:
            return

        obs_list = self.get_robot_obs_name()
        resolved_controls = [
            mc.control_info_dict if getattr(mc, "_resolved", False) else mc.get_raw_action(obs_list)
            for mc in (meta_control_list[env_idx] for env_idx in plan_lst)
        ]
        env_ids = torch.tensor(plan_lst, dtype=torch.int32, device=sim.device)
        env_ids_long = env_ids.long()

        for robot_idx, robot in enumerate(self.robot_list):
            if robot.robot_type != "arm":
                continue
            action_dim = len(robot.arm_joint_indices)
            arm = self.robot_key[robot_idx]
            arm_key = self.process_name(robot.arm_name)
            grip_key = self.process_name(robot.gripper_name)
            body_dims = getattr(robot, "body_dims", {})
            validator = getattr(robot, "validate_hand_position", None)

            arm_pos_rows = []
            arm_vel_rows = []
            all_zero_vel = True
            grip_pos_rows = []
            body_commands = [] if body_dims else None

            for meta_control in resolved_controls:
                if body_dims:
                    body_commands.append({name: meta_control[name]["position"] for name in body_dims})
                arm_entry = meta_control[arm_key]
                arm_pos_rows.append(arm_entry["position"])
                vel = arm_entry["velocity"]
                if isinstance(vel, (int, float, np.number)):
                    if vel != 0:
                        all_zero_vel = False
                else:
                    all_zero_vel = False
                arm_vel_rows.append(vel)
                grip_pos = meta_control[grip_key]["position"]
                if validator is not None:
                    validator(grip_pos)
                grip_pos_rows.append(grip_pos)

            arm_position = torch.as_tensor(np.asarray(arm_pos_rows, dtype=np.float32), device=sim.device)
            if all_zero_vel:
                arm_velocity = torch.zeros((plan_num, action_dim), device=sim.device, dtype=torch.float32)
            else:
                norm_vel = [([float(v)] * action_dim if np.ndim(v) == 0 else v) for v in arm_vel_rows]
                arm_velocity = torch.as_tensor(np.asarray(norm_vel, dtype=np.float32), device=sim.device)
            gripper_position = torch.as_tensor(np.asarray(grip_pos_rows, dtype=np.float32), device=sim.device)

            if robot.ee_type == "gripper":
                lo, hi = float(robot.gripper_scale[0]), float(robot.gripper_scale[1])
                max_delta = abs(hi - lo) * 0.2
                real_q0 = arm.data.joint_pos[env_ids_long, robot.gripper_joint_indices[0]]
                clamped_q0 = torch.clamp(gripper_position[:, 0], real_q0 - max_delta, real_q0 + max_delta)
                mimic_gain = float(robot.gripper_move["mimic"][1])
                mimic_off = float(robot.gripper_move["mimic"][2])
                gripper_position = torch.stack((clamped_q0, clamped_q0 * mimic_gain + mimic_off), dim=1)
                per_env = self._last_gripper_target.setdefault(robot.gripper_name, {})
                for row_idx, env_idx in enumerate(plan_lst):
                    per_env[env_idx] = (gripper_position, row_idx)

            hand_lead = getattr(robot, "hand_target_lead_rad", None)
            if hand_lead is not None:
                measured = arm.data.joint_pos[env_ids_long][:, robot.gripper_joint_indices]
                gripper_position = torch.clamp(gripper_position, measured - hand_lead, measured + hand_lead)
            coupling = getattr(robot, "finger_coupling", None)
            if coupling:  # closing (target above a finger): stay within `coupling` of the laggard
                fingers = arm.data.joint_pos[env_ids_long][:, robot.gripper_joint_indices]
                lag = fingers.min(dim=1, keepdim=True).values
                gripper_position = torch.where(
                    gripper_position > lag, torch.minimum(gripper_position, lag + coupling), gripper_position
                )
            arm.set_joint_position_target(arm_position, joint_ids=robot.arm_joint_indices, env_ids=env_ids)  # arm
            arm.set_joint_velocity_target(arm_velocity, joint_ids=robot.arm_joint_indices, env_ids=env_ids)  # arm
            arm.set_joint_position_target(
                gripper_position,
                joint_ids=robot.gripper_joint_indices,
                env_ids=env_ids,
            )  # gripper
            if body_dims:
                q, target = self._body_pos_and_target(robot)
                pos, vel = zip(
                    *(
                        robot.body_targets(command, target[env_idx], q[env_idx], self.control_dt, env_idx=env_idx)
                        for command, env_idx in zip(body_commands, plan_lst)
                    )
                )
                ids = robot.body_joint_indices
                pos = torch.as_tensor(np.asarray(pos, dtype=np.float32), device=sim.device)
                vel = torch.as_tensor(np.asarray(vel, dtype=np.float32), device=sim.device)
                arm.set_joint_position_target(pos, joint_ids=ids, env_ids=env_ids)
                arm.set_joint_velocity_target(vel, joint_ids=ids, env_ids=env_ids)

    def _trans_from_endlink_to_gripper(self, target_pose, robot):
        inv_delta_matrix = robot.inv_delta_matrix
        target_pose_arr = np.array(target_pose)
        gripper_pose_pos, gripper_pose_quat = (
            deepcopy(target_pose_arr[0:3]),
            deepcopy(target_pose_arr[-4:]),
        )
        gripper_pose_mat = t3d.quaternions.quat2mat(gripper_pose_quat)
        gripper_pose_mat = gripper_pose_mat @ inv_delta_matrix
        gripper_pose_quat = t3d.quaternions.mat2quat(gripper_pose_mat)
        return list(gripper_pose_pos) + list(gripper_pose_quat)

    def reset(self, init_joints=None):
        self.control_manager.reset()
        self._last_gripper_target.clear()
        if self.robot_key is None or len(self.robot_key) == 0:
            self._setup_robot_key()
        self.robot_origin_endpose = [dict() for _ in range(self.num_envs)]
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]
        self.set_robot_init_pose(init_joints)

    def _load_camera_cfg(self, config: DictConfig):
        was_struct = OmegaConf.is_struct(config)
        OmegaConf.set_struct(config, False)

        def _get_robot_mount_name(i: int, idx: int):
            if not self.use_scene_cfg[i]:
                return f"robot{idx - 1}", idx
            return f"robot{idx}", idx + 1

        def _apply_camera_cfg(camera_cfg: dict, target_cfg: dict, robot_mount_name: str):
            target_cfg["mount_link"] = f"{robot_mount_name}/{camera_cfg['link']}"
            pos = camera_cfg.get("pos", None)
            if pos is not None:
                target_cfg["pos"] = pos
            ori = camera_cfg.get("ori", None)
            if ori is not None:
                target_cfg["ori"] = ori
            type = camera_cfg.get("type", None)
            if type is not None:
                target_cfg["type"] = type
            mesh = camera_cfg.get("mesh", None)
            if mesh is not None:
                target_cfg["mesh"] = mesh

        try:
            # wrist camera
            idx = 0
            for i, robot in enumerate(self.robot_list):
                if robot.type != "target":
                    continue
                robot_mount_name, idx = _get_robot_mount_name(i, idx)
                camera_cfg = getattr(robot, "camera", None)
                if camera_cfg is None:
                    continue

                for camera in camera_cfg:
                    name = camera.get("name", None)
                    if name.endswith("_wrist"):
                        if self.target_arm_nums == 1:
                            camera_name = name
                        elif self.target_arm_nums == 2:
                            camera_name = (
                                name.replace("cam_", "cam_left_", 1)
                                if i == 0
                                else name.replace("cam_", "cam_right_", 1)
                            )
                        else:
                            camera_name = f"{name}{i}"
                    elif not self.use_scene_cfg[i]:
                        continue
                    else:
                        camera_name = name

                    config[camera_name] = {
                        "camera": {},
                    }
                    _apply_camera_cfg(
                        camera,
                        config[camera_name]["camera"],
                        robot_mount_name,
                    )
        finally:
            OmegaConf.set_struct(config, was_struct)

    def _setup_robot_key(self):
        idx = 0
        for i in range(len(self.robot_list)):
            if not self.use_scene_cfg[i]:
                name = f"robot{idx - 1}"
            else:
                name = f"robot{idx}"
                idx += 1
            self.robot_key.append(self.scene[name])
            self.robot_list[i].pad_sensor = self.scene.sensors.get(f"{name}_pads")
            self.robot_list[i].tactile_contact_sensor = self.scene.sensors.get(f"{name}_tactile_contacts")
        for idx, robot in enumerate(self.robot_list):
            robot.gripper_joint_indices, gripper_names = self.robot_key[idx].find_joints(
                robot.gripper_joints_name, preserve_order=getattr(robot, "preserve_joint_order", False)
            )
            robot.gripper_joints_name = gripper_names

            if robot.robot_type == "arm":
                robot.arm_joint_indices, arm_names = self.robot_key[idx].find_joints(
                    robot.arm_joints_name, preserve_order=getattr(robot, "preserve_joint_order", False)
                )
                robot.arm_joints_name = arm_names
                robot.action_dim = len(robot.arm_joint_indices)
            if hasattr(robot, "body_joints_name"):
                robot.body_joint_indices, _ = self.robot_key[idx].find_joints(
                    robot.body_joints_name, preserve_order=True
                )

            robot.base_link_origin_pose = self.get_link_pose(
                robot,
                link_name=robot.base_link,
                env_idx_list=[0],
                is_relative=True,
            )[0]

    def initialize(self, sim):
        self.sim = sim
        self.scene = sim.scene
        self.control_dt = sim.cfg.sim.dt * sim.cfg.decimation  # time between control_robot calls

    def close(self):
        self.control_manager.reset()
        self.robot_key.clear()
        self._link_idx_cache.clear()
        self._pad_idx_cache.clear()
        self._tactile_idx_cache.clear()
        self._last_gripper_target.clear()
        self.robot_origin_endpose = [dict() for _ in range(self.num_envs)]
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]

    def _get_SceneCfg(self, num_envs, env_spacing, replicate_physics=False):
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg

        scene_cfg = InteractiveSceneCfg(
            num_envs=num_envs,
            env_spacing=env_spacing,
            replicate_physics=replicate_physics,
        )
        for idx, robot in enumerate(self.robot_list):
            robot.finger_pads = getattr(self._robot_config_module(robot.robot_name), "FINGER_PADS", None)
            contacts = getattr(self._robot_config_module(robot.robot_name), "NATIVE_CONTACT_LINKS", None)
            robot.tactile_contact_links = contacts[robot.config_key] if contacts else None
            if self.use_scene_cfg[idx]:
                setattr(scene_cfg, f"robot{idx}", robot.SceneCfg)
                if robot.finger_pads:
                    pads = "|".join(robot.finger_pads.values())
                    setattr(
                        scene_cfg,
                        f"robot{idx}_pads",
                        ContactSensorCfg(prim_path=f"{ENV_REGEX_NAMESPACE}/robot{idx}/({pads})"),
                    )
                if contacts:
                    links = "|".join(n for group in contacts.values() for n in group)
                    setattr(
                        scene_cfg,
                        f"robot{idx}_tactile_contacts",
                        ContactSensorCfg(prim_path=f"{ENV_REGEX_NAMESPACE}/robot{idx}/({links})", track_pose=True),
                    )
        ensure_usd_path(scene_cfg)
        return scene_cfg

    def _setup_planner(self, robot):
        if robot.robot_type == "arm":
            from env.planner_manager.curobo_planner import CuroboPlanner

            root_pose = deepcopy(robot.entity_origin_pose)
            self.planner[robot.robot_name] = CuroboPlanner(
                robot_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                active_joints_name=robot.arm_joints_name,
                all_joints=robot.arm_joints_name,
                dt=self.dt,
                yml_path=robot.curobo_yml_path,
                table_height=0.74 - root_pose[2],
            )
            self.ik_solver[robot.robot_name] = self.planner[robot.robot_name]

    def _set_robot_obs_name(self):
        if self.target_arm_nums == 1:
            other_idx = 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    robot.arm_name = "arm"
                    robot.gripper_name = "ee"
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1
        elif self.target_arm_nums == 2:
            target_idx, other_idx = 0, 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    if target_idx == 0:
                        robot.arm_name = "left_arm"
                        robot.gripper_name = "left_ee"
                        target_idx += 1
                    elif target_idx == 1:
                        robot.arm_name = "right_arm"
                        robot.gripper_name = "right_ee"
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1
        else:
            target_idx, other_idx = 0, 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    robot.arm_name = f"arm{target_idx}"
                    robot.gripper_name = f"ee{target_idx}"
                    target_idx += 1
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1

    def _import_symbol(self, module_path: str, symbol_name: str):
        module = import_module(module_path, package=__package__)
        return getattr(module, symbol_name)

    def _attach_scene_cfg(self, robot_name: str, robots, idx: int, cfg: dict):
        """
        Attach IsaacLab SceneCfg to robot instances.

        For single robot:
            robots[0] is the robot itself.

        For dual robots:
            robots[0] is left_robot.
            The scene init pose uses left_robot.entity_origin_pose by default.
        """
        from isaaclab.assets.articulation import ArticulationCfg

        if not isinstance(robots, tuple):
            robots = (robots,)

        scene_cfg = self._get_robot_cfg(robot_name=robot_name, robot_yml_cfg=cfg, robot_idx=idx)

        # Default rule:
        # - single robot: use robot.entity_origin_pose
        # - dual robot: use left_robot.entity_origin_pose
        base_pose = robots[0].entity_origin_pose
        if cfg is not None and "enabled_self_collisions" in cfg:
            scene_cfg = scene_cfg.replace(
                spawn=scene_cfg.spawn.replace(
                    articulation_props=scene_cfg.spawn.articulation_props.replace(
                        enabled_self_collisions=cfg["enabled_self_collisions"]
                    )
                )
            )

        if cfg is not None and cfg.get("wbc_s0", False):
            # G1-D arms on the drives of the SuperMimic whole-body controller; the yml's own actuators still win.
            from env.robot_manager.robot_config.g1d_spec import WBC_ARM_DRIVES

            actuators = override_actuators(scene_cfg.actuators, WBC_ARM_DRIVES, lambda group, **kw: group.replace(**kw))
            scene_cfg = scene_cfg.replace(actuators=actuators)

        if cfg is not None and "actuators" in cfg:
            actuators = override_actuators(
                scene_cfg.actuators, cfg["actuators"], lambda group, **kw: group.replace(**kw)
            )
            scene_cfg = scene_cfg.replace(actuators=actuators)

        if cfg is not None and cfg.get("stationary_base", False):
            base_lock = {
                k: {"stiffness": 1e6, "damping": 1e4, "effort_limit_sim": 1e6, "velocity_limit_sim": 0.5}
                for k in ("base_xy", "base_yaw")
                if k in scene_cfg.actuators
            }
            if base_lock:
                actuators = override_actuators(scene_cfg.actuators, base_lock, lambda group, **kw: group.replace(**kw))
                scene_cfg = scene_cfg.replace(actuators=actuators)

        joint_pos = merge_init_joint_pos(scene_cfg.init_state.joint_pos, cfg)
        scene_cfg = scene_cfg.replace(
            prim_path=f"{ENV_REGEX_NAMESPACE}/robot{idx}",
            init_state=ArticulationCfg.InitialStateCfg(
                pos=base_pose[:3],
                rot=isaaclab_quat(base_pose[-4:]),
                joint_pos=joint_pos,
            ),
        )

        for robot in robots:
            robot.SceneCfg = scene_cfg

        return robots[0] if len(robots) == 1 else robots

    def _get_robot(self, cfg: dict, idx: int):
        robot_name = cfg.get("robot_name", None)
        if robot_name is None:
            raise ValueError("robot_name must be specified")

        robot_info = ROBOT_CLASS_REGISTRY.get(robot_name) or resolve_runtime_class_spec(robot_name)
        if robot_info is None:
            raise ValueError(f"No such robot: {robot_name}")

        module_name = robot_info["module"]
        class_names = robot_info["classes"]

        module_path = f".robot_class.{module_name}"

        robot_classes = [self._import_symbol(module_path, class_name) for class_name in class_names]

        robots = tuple(robot_class(cfg=cfg) for robot_class in robot_classes)

        return self._attach_scene_cfg(
            robot_name=robot_name,
            robots=robots,
            idx=idx,
            cfg=cfg,
        )

    def _get_robot_cfg(self, robot_name=None, *, robot_yml_cfg=None, robot_idx: int = 0):
        if robot_name is None:
            raise ValueError("robot_name must be specified")

        overlay_dir = resolve_overlay_dir(robot_name)
        if overlay_dir is not None:
            cfg = self._import_symbol(".robot_config._g1d_dexhands", "get_config")(robot_name, directory=overlay_dir)
        elif robot_name in ROBOT_CONFIG_REGISTRY:
            fn = self._robot_config_module(robot_name).get_robot_config
            params = inspect.signature(fn).parameters
            if "robot_yml_cfg" in params:
                cfg = fn(robot_yml_cfg=robot_yml_cfg, robot_idx=robot_idx)
            else:
                cfg = fn()
        else:
            raise ValueError(f"No such robot: {robot_name}")

        if getattr(getattr(cfg, "spawn", None), "usd_dir", None):
            cfg.spawn.usd_dir = writable_usd_dir(cfg.spawn.usd_dir)
        return cfg

    @staticmethod
    def _robot_config_module(robot_name):
        return import_module(f".robot_config.{ROBOT_CONFIG_REGISTRY[robot_name]}", package=__package__)


def override_actuators(actuators, groups, replace):
    """Robot yml `actuators` ({name: overrides}) applied to {name: group}: replace fields of a group; "like: <group>"
    starts a new group from another. `replace(group, **fields)` copies a group with new fields."""
    actuators = dict(actuators)
    groups = OmegaConf.to_container(groups) if isinstance(groups, DictConfig) else groups
    for name, overrides in groups.items():
        overrides = dict(overrides)
        actuators[name] = replace(actuators[overrides.pop("like", name)], **overrides)
    return actuators


def merge_init_joint_pos(joint_pos, cfg):
    """Default {joint pattern: value} with the robot yml's init_joint_pos. A default pattern (".*_shoulder_.*")
    matching an overridden joint is dropped, so an override covers every joint of that pattern."""
    joint_pos = dict(joint_pos)
    if cfg is not None and "init_joint_pos" in cfg:
        overrides = dict(cfg["init_joint_pos"])
        joint_pos = {
            k: v for k, v in joint_pos.items() if k in overrides or not any(re.fullmatch(k, j) for j in overrides)
        }
        joint_pos.update(overrides)
    return joint_pos
