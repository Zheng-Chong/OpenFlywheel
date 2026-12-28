import queue

import numpy as np


class MetaControl:  # Single control signal for one env step
    def __init__(self, control_info_dict=None, *, _resolved=False):
        self.gripper_velocity_constant = 1.0
        self.control_info_dict = control_info_dict if control_info_dict is not None else dict()
        self._resolved = bool(_resolved)

    def get_raw_action(self, obs_list):
        """Extract raw position/velocity commands for all obs keys without triggering GPU->CPU syncs."""
        info = self.control_info_dict
        res = {}
        for key in obs_list:
            entry = info.get(key)
            if entry is not None:
                res[key] = {
                    "position": entry["position"],
                    "velocity": entry["velocity"] if "velocity" in entry else 0,
                }
            else:
                res[key] = None
        return res

    def get_action(self, robot_manager, env_idx):
        def get_dict(control_info_key):
            entry = self.control_info_dict[control_info_key]
            return {
                "position": entry["position"],
                "velocity": entry["velocity"] if "velocity" in entry else 0,
            }

        def process_gripper_val(robot_manager, robot, position, gripper_eps=0.2, env_idx=None):
            real_gripper_val = robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx]
            real_gripper_val = real_gripper_val[0]
            scale = robot.gripper_scale
            span = scale[1] - scale[0]
            percentage = np.abs(position - real_gripper_val) / span
            if percentage < gripper_eps:
                val = position
            elif position > real_gripper_val:
                val = real_gripper_val + span * gripper_eps
            else:
                val = real_gripper_val - span * gripper_eps
            return [val, val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2]]

        res = dict()
        obs_list = robot_manager.get_robot_obs_name()
        for key in obs_list:
            if key in self.control_info_dict and self.control_info_dict[key] is not None:
                if key.endswith("ee_joint_state"):
                    end_effector_name = robot_manager.restore_name(key)
                    robot = robot_manager.get_robot_by_gripper_name(end_effector_name)
                    if robot.ee_type == "gripper":
                        entry = get_dict(key)
                        gripper_val = process_gripper_val(
                            robot_manager, robot, entry["position"][0], gripper_eps=0.2, env_idx=env_idx
                        )
                        res[key] = {"position": gripper_val, "velocity": entry["velocity"]}
                    else:
                        res[key] = get_dict(key)
                else:
                    res[key] = get_dict(key)
            else:
                res[key] = None
        return res


class ControlSeq:  # Control sequence for one environment
    def __init__(self):
        self.control_seq = queue.Queue()

    def push(self, control_list):  # list
        for control_info in control_list:
            self.control_seq.put(MetaControl(control_info))  # list of dict

    def pop(self):
        assert not self.is_empty(), "The Control Seq is Empty"
        return self.control_seq.get()

    def is_empty(self):
        return self.control_seq.empty()


class ControlManager:  # Control sequences for all environments
    def __init__(self, num_envs, robot_manager):
        self.num_envs = num_envs
        self.robot_manager = robot_manager
        self.control_queue = [ControlSeq() for _ in range(self.num_envs)]  # create queue
        self.prev_control = [dict() for _ in range(self.num_envs)]

    def update_prev_control(self, env_idx, new_meta_ctrl: MetaControl):
        obs_list = self.robot_manager.get_robot_obs_name()
        meta_ctrl_dict = (
            new_meta_ctrl.control_info_dict if new_meta_ctrl._resolved else new_meta_ctrl.get_raw_action(obs_list)
        )
        prev = self.prev_control[env_idx]
        for key in obs_list:
            val = meta_ctrl_dict.get(key)
            if val is not None:
                prev[key] = val

    def update_current_missing_ctrl_info(self, env_idx, new_meta_ctrl: MetaControl):
        obs_list = self.robot_manager.get_robot_obs_name()
        meta_ctrl_dict = (
            dict(new_meta_ctrl.control_info_dict) if new_meta_ctrl._resolved else new_meta_ctrl.get_raw_action(obs_list)
        )
        prev = self.prev_control[env_idx]
        for key in obs_list:
            if meta_ctrl_dict.get(key) is None:
                meta_ctrl_dict[key] = prev[key]
        return MetaControl(meta_ctrl_dict, _resolved=True)

    def get_empty(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        env_idx_set = set(env_idx_list)
        result = []
        for i in range(self.num_envs):
            if i not in env_idx_set:
                while not self.control_queue[i].is_empty():
                    self.control_queue[i].pop()
            else:
                if self.control_queue[i].is_empty():
                    result.append(i)
        return result

    def push(self, env_idx_list, control_queue_list):
        assert len(env_idx_list) == len(control_queue_list), (
            f"[ERROR] Mismatching Input List Len: {len(env_idx_list)} != {len(control_queue_list)}"
        )
        for i_th in range(len(env_idx_list)):
            idx = env_idx_list[i_th]
            self.control_queue[idx].push(control_queue_list[i_th])

    def pop(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        empty_queue_list = self.get_empty(env_idx_list)
        assert len(empty_queue_list) == 0, f"[ERROR] Empty Control Queue: {empty_queue_list}"
        obs_list = self.robot_manager.get_robot_obs_name()
        env_idx_set = set(env_idx_list)
        res = []
        for env_idx in range(self.num_envs):
            if env_idx not in env_idx_set:
                res.append([])
                continue
            meta_ctrl = self.control_queue[env_idx].pop()
            resolved = meta_ctrl.get_raw_action(obs_list)
            prev = self.prev_control[env_idx]
            for key in obs_list:
                val = resolved[key]
                if val is None:
                    resolved[key] = prev[key]
                else:
                    prev[key] = val
            res.append(MetaControl(resolved, _resolved=True))
        return res

    def reset(self):  # clean all queue
        self.control_queue = [ControlSeq() for _ in range(self.num_envs)]  # create queue
        self.prev_control = [dict() for _ in range(self.num_envs)]
