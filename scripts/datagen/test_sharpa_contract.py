"""CPU round-trip tests for the 58/61-DoF Sharpa Wave datagen & LeRobot v3 export contract (S4.1).

Covers:
- 58-DoF ([L7, L22, R7, R22]) and 61-DoF (+ waist 2D + lift 1D) HDF5 write -> read -> export schema -> verify -> card
- Sidecar quality.json metadata (`robot_model`, `grasp_type`, `state_dims`, `hand_joint_names`, `tactile`)
- Optional independent tactile storage: 10-channel PhysX elastomer forces (N) vs 10-channel official_tacmap_depth
  (m / vendor_uint8) kept strictly separate and never converted between depth and force
- Partial body configs (59-DoF lift-only, 60-DoF waist-only)
- Strict regression protection for 16-DoF Dex1-1
"""

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import collect, export  # noqa: E402

SHARPA_LEFT_JOINTS = [f"left_sharpa_j{i}" for i in range(22)]
SHARPA_RIGHT_JOINTS = [f"right_sharpa_j{i}" for i in range(22)]
STD_KEYS = list(export.STANDARD_STATE_KEYS)
WB_KEYS = [*STD_KEYS, "waist_joint_state", "lift_joint_state"]


class _Tensor(np.ndarray):
    def cpu(self):
        return np.asarray(self)


def _fake_encode_image_bit(rgb):
    """Minimal valid SOI..EOI fake JPEG encoding the mean pixel value in byte 2."""
    val = int(np.asarray(rgb, dtype=np.uint8).mean()) & 0xFF
    return b"\xff\xd8" + bytes([val]) + b"\xff\xd9"


def _fake_decode_image_bit(buf):
    val = bytes(buf)[2]
    return np.full((32, 32, 3), val, dtype=np.uint8)


def _articulation(side):
    jac = np.zeros((1, 1, 6, 7))
    jac[0, 0, :, :6] = np.eye(6)
    return SimpleNamespace(
        body_names=["base", f"{side}_hand"],
        root_physx_view=SimpleNamespace(get_jacobians=lambda: jac.view(_Tensor)),
        data=SimpleNamespace(soft_joint_pos_limits=np.tile([-2.0, 2.0], (1, 7, 1)), joint_pos=np.zeros((1, 7))),
    )


def _sharpa_arm(side, body_dims=None):
    return SimpleNamespace(
        type="target",
        robot_type="arm",
        asset_name="g1d_sharpa_wave",
        robot_name="g1d_sharpa_wave",
        arm_name=f"{side}_arm",
        gripper_name=f"{side}_ee",
        ee_type="dexhand",
        finger_coupling=None,
        gripper_joints_name=SHARPA_LEFT_JOINTS if side == "left" else SHARPA_RIGHT_JOINTS,
        arm_joints_name=[f"{side}_arm_j{i}" for i in range(7)],
        ee_link_name=f"{side}_hand",
        arm_joint_indices=range(7),
        body_dims=dict(body_dims) if (side == "left" and body_dims) else {},
    )


def _dex1_arm(side):
    return SimpleNamespace(
        type="target",
        robot_type="arm",
        asset_name="g1d",
        robot_name="g1d",
        arm_name=f"{side}_arm",
        gripper_name=f"{side}_ee",
        ee_type="gripper",
        gripper_joints_name=[f"{side}_finger_1", f"{side}_finger_2"],  # coupled 2-finger, 1D scalar state!
        arm_joints_name=[f"{side}_arm_j{i}" for i in range(7)],
        ee_link_name=f"{side}_hand",
        arm_joint_indices=range(7),
    )


class _FakeSharpaEnv:
    def __init__(
        self,
        layout_file,
        *,
        body_dims=None,
        include_physx=False,
        include_tacmap=False,
        tacmap_hw=(16, 16),
    ):
        self._body_dims = dict(body_dims or {})
        robots = [_sharpa_arm("right"), _sharpa_arm("left", self._body_dims)]
        self.num_envs, self.task_name, self.config_name, self.dt, self.eval_seed = (
            1,
            "g1d_pick_anything",
            "g1d",
            1 / 240,
            42,
        )
        self.current_env_seed_map = {0: 7}
        self.success, self.end_flag, self.task_success = [True], [False], [True]
        self.end_on_success, self.step_lim, self.t, self.actions = True, 200, 0, []
        self.robot_manager = SimpleNamespace(
            robot_list=robots,
            robot_key=[_articulation(r.arm_name.split("_")[0]) for r in robots],
            process_name=lambda n: n + "_joint_state",
        )
        self.obs_manager = SimpleNamespace(robot_cfg={"body_states": bool(self._body_dims)})
        self.scene_manager = SimpleNamespace(env_origins=np.zeros((1, 3)))
        layout = {"Rigid": {"mug": [{"label": "mug", "default_pos": [0.1, -0.2, 0.72], "default_ori": [1, 0, 0, 0]}]}}
        self.seed_manager = SimpleNamespace(
            seed_info={7: {"scene_layout": str(layout_file)}}, get_seed_scene_info=lambda _: layout
        )
        self._include_physx = include_physx
        self._include_tacmap = include_tacmap
        self._tacmap_hw = tacmap_hw

    def get_obs(self):
        t = float(self.t)
        state = {
            "left_arm_joint_state": np.full(7, 0.01 * t, dtype=np.float32),
            "left_ee_joint_state": np.linspace(0.0, 0.21, 22, dtype=np.float32) + 0.01 * t,
            "right_arm_joint_state": np.full(7, -0.01 * t, dtype=np.float32),
            "right_ee_joint_state": np.linspace(0.1, 0.31, 22, dtype=np.float32) + 0.01 * t,
        }
        if "waist_joint_state" in self._body_dims:
            state["waist_joint_state"] = np.array([0.0, 0.05 * t], dtype=np.float32)
        if "lift_joint_state" in self._body_dims:
            state["lift_joint_state"] = np.array([0.02 + 0.01 * t], dtype=np.float32)
        vision = {
            "cam_head": {"color": np.full((32, 32, 3), 40 + 10 * self.t, dtype=np.uint8)},
            "cam_head_right": {"color": np.full((32, 32, 3), 120 + 10 * self.t, dtype=np.uint8)},
        }
        obs = dict(state=state, vision=vision, instruction="pick up the mug")
        if self._include_physx:
            left_f = np.arange(15, dtype=np.float32).reshape(5, 3) * 0.1 + t * 0.25
            right_f = np.zeros((5, 3), dtype=np.float32)
            obs["tactile_contact"] = {
                "right_ee": {
                    "link_names": list(collect.SHARPA_ELASTOMER_LINKS[5:]),
                    "normal_force_world_N": right_f.tolist(),
                    "unit": "N",
                },
                "left_ee": {
                    "link_names": list(collect.SHARPA_ELASTOMER_LINKS[:5]),
                    "normal_force_world_N": left_f.tolist(),
                    "unit": "N",
                },
            }
        if self._include_tacmap:
            h, w = self._tacmap_hw
            depth_m = np.full((10, h, w), 0.0002 * (self.t + 1), dtype=np.float32)
            depth_u8 = np.full((10, h, w), min(255, 20 * (self.t + 1)), dtype=np.uint8)
            obs["official_tacmap_depth"] = {
                "link_names": list(collect.SHARPA_ELASTOMER_LINKS),
                "depth_m": depth_m,
                "depth_uint8": depth_u8,
            }
        return obs

    def take_action(self, action):
        self.actions.append(action)
        self.t += 1


class _FakeDex1Env:
    def __init__(self, layout_file):
        robots = [_dex1_arm("right"), _dex1_arm("left")]
        self.num_envs, self.task_name, self.config_name, self.dt, self.eval_seed = (
            1,
            "g1d_pick_anything",
            "g1d",
            1 / 300,
            11,
        )
        self.current_env_seed_map = {0: 2}
        self.success, self.end_flag, self.task_success = [True], [False], [True]
        self.end_on_success, self.step_lim, self.t, self.actions = True, 200, 0, []
        self.robot_manager = SimpleNamespace(
            robot_list=robots,
            robot_key=[_articulation(r.arm_name.split("_")[0]) for r in robots],
            process_name=lambda n: n + "_joint_state",
        )
        self.obs_manager = SimpleNamespace(robot_cfg={"body_states": False})
        self.scene_manager = SimpleNamespace(env_origins=np.zeros((1, 3)))
        layout = {"Rigid": {"cup": [{"label": "cup", "default_pos": [0.1, -0.2, 0.72], "default_ori": [1, 0, 0, 0]}]}}
        self.seed_manager = SimpleNamespace(
            seed_info={2: {"scene_layout": str(layout_file)}}, get_seed_scene_info=lambda _: layout
        )

    def get_obs(self):
        t = float(self.t)
        state = {k: np.full(7 if "arm" in k else 1, 0.01 * t, dtype=np.float32) for k in STD_KEYS}
        vision = {
            cam: {"color": np.full((32, 32, 3), 30 + 10 * self.t, dtype=np.uint8)}
            for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        }
        return dict(state=state, vision=vision, instruction="pick up the cup")

    def take_action(self, action):
        self.actions.append(action)
        self.t += 1


def _make_plugin(keys_and_dims, *, grasp_type=None, grasp_via_attr=False, reject=None):
    plugin = ModuleType("test_sharpa_plugin")
    plugin.TASK = "g1d_pick_anything"
    plugin.ACCEPTANCE = "pick_sharpa_v1"
    plugin.HOLD = 2
    plugin.STEP_LIM = 50
    plugin.TAIL = 3

    class Episode:
        def __init__(self, env):
            self.reject = reject
            self.steps = 0
            if grasp_via_attr:
                self.grasp_type = grasp_type

        def actions(self):
            for step in range(1, 3):
                yield {k: np.full(d, 0.02 * step, dtype=np.float32) for k, d in keys_and_dims.items()}

        def step(self):
            self.steps += 1
            return self.steps >= 3

        def privileged(self):
            return dict(steps=np.arange(self.steps, dtype=np.int32))

        def summary(self):
            out = dict(hold=plugin.HOLD)
            if grasp_type and not grasp_via_attr:
                out["grasp_type"] = grasp_type
            return out

    plugin.Episode = Episode
    return plugin


def _fake_xpl_modules(dataset_cls=None):
    fake_proc = ModuleType("XPolicyLab.utils.process_data")
    fake_proc.encode_image_bit = _fake_encode_image_bit
    fake_proc.decode_image_bit = _fake_decode_image_bit
    mods = {
        "XPolicyLab": ModuleType("XPolicyLab"),
        "XPolicyLab.utils": ModuleType("XPolicyLab.utils"),
        "XPolicyLab.utils.process_data": fake_proc,
    }
    if dataset_cls is not None:
        fake_lr_ds = ModuleType("lerobot.datasets.lerobot_dataset")
        fake_lr_ds.LeRobotDataset = dataset_cls
        mods.update(
            {
                "lerobot": ModuleType("lerobot"),
                "lerobot.datasets": ModuleType("lerobot.datasets"),
                "lerobot.datasets.lerobot_dataset": fake_lr_ds,
            }
        )
    return mods


def _fake_converter_module(native_body_dim=False):
    def _get_nested(data, *keys, default=None):
        cur = data
        for key in keys:
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur

    def _concat_state_parts(parts, _name):
        arrays = [np.asarray(v, dtype=np.float32) for _, v in parts if v is not None]
        return np.concatenate(arrays, axis=1) if arrays else None

    def _dims_from_robot_action_info(info):
        return [a + e for a, e in zip(info["arm_dim"], info["ee_dim"], strict=True)]

    def _build_motor_names_from_dims(per_arm_dims, body_dim=0):
        prefixes = ["left", "right"] if len(per_arm_dims) == 2 else [f"arm_{i}" for i in range(len(per_arm_dims))]
        return [f"{p}_joint_{j}" for p, d in zip(prefixes, per_arm_dims, strict=True) for j in range(d)]

    if native_body_dim:
        qpos_fn = lambda _data, body_dim=0: ("native_qpos", body_dim)  # noqa: E731
        act_fn = lambda _data, body_dim=0: ("native_action", body_dim)  # noqa: E731
    else:
        qpos_fn = lambda data: _concat_state_parts(  # noqa: E731
            [(f"{k}s", _get_nested(data, "state", f"{k}s")) for k in STD_KEYS], "state"
        )
        act_fn = lambda data: _concat_state_parts(  # noqa: E731
            [(f"{k}s", _get_nested(data, "action", f"{k}s")) for k in STD_KEYS], "action"
        )
    return SimpleNamespace(
        CAMERA_CANDIDATES={"cam_high": [("vision", "cam_head", "colors")]},
        _get_nested=_get_nested,
        _concat_state_parts=_concat_state_parts,
        _dims_from_robot_action_info=_dims_from_robot_action_info,
        _build_motor_names_from_dims=_build_motor_names_from_dims,
        _extract_qpos=qpos_fn,
        _extract_action=act_fn,
    )


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    @property
    def shape(self):
        return self._arr.shape

    def numpy(self):
        return self._arr


def _build_fake_lerobot_dataset_cls(hdf5_path, quality, include_tactile=False):
    h5py = pytest.importorskip("h5py")
    cam_map = export.camera_map(quality.get("cameras"))
    with h5py.File(hdf5_path, "r") as f:
        state_full = np.concatenate([f[f"state/{k}s"][()] for k in quality["state_keys"]], axis=1)
        action_full = np.concatenate([f[f"action/{k}s"][()] for k in quality["state_keys"]], axis=1)
        cam_frames = {
            lr_key: [
                _fake_decode_image_bit(b).transpose(2, 0, 1).astype(np.float32) / 255.0
                for b in f[f"vision/{raw}/colors"][()]
            ]
            for lr_key, raw in cam_map.items()
        }
        tactile_frames = {}
        if include_tactile:
            for lr_key, h5_key in (
                ("observation.tactile.physx_elastomer_force_n", f"{export.TACTILE_PHYSX_GROUP}/force_world_n"),
                ("observation.tactile.physx_elastomer_force_norm_n", f"{export.TACTILE_PHYSX_GROUP}/force_norm_n"),
                ("observation.tactile.official_tacmap_depth_m", f"{export.TACTILE_TACMAP_GROUP}/depth_m"),
                ("observation.tactile.official_tacmap_depth_uint8", f"{export.TACTILE_TACMAP_GROUP}/depth_uint8"),
            ):
                if h5_key in f:
                    tactile_frames[lr_key] = f[h5_key][()]
    n = quality["frames"]

    class _FakeLeRobotDataset:
        def __init__(self, _name, root):
            self.num_episodes = 1
            self.num_frames = n
            self.fps = quality["fps"]
            self.meta = SimpleNamespace(
                episodes=[{"dataset_from_index": 0, "dataset_to_index": n, "tasks": [quality["instruction"]]}]
            )

        def __getitem__(self, row):
            item = {
                "episode_index": 0,
                "frame_index": row,
                "observation.state": _FakeTensor(state_full[row]),
                "action": _FakeTensor(action_full[row]),
            }
            for lr_key, frames in cam_frames.items():
                item[f"observation.images.{lr_key}"] = _FakeTensor(frames[row])
            for lr_key, arr in tactile_frames.items():
                item[lr_key] = _FakeTensor(arr[row])
            return item

    return _FakeLeRobotDataset


def test_sharpa_58d_round_trip_collect_export_verify_and_card(tmp_path):
    h5py = pytest.importorskip("h5py")
    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")
    env = _FakeSharpaEnv(layout_file, body_dims=None)
    dims = {
        "left_arm_joint_state": 7,
        "left_ee_joint_state": 22,
        "right_arm_joint_state": 7,
        "right_ee_joint_state": 22,
    }
    plugin = _make_plugin(dims, grasp_type="power_cylindrical")
    cfg = dict(env_cfg="g1d_office_sharpa_wave", fps=30, revision=dict(commit="abc1234", dirty=False))

    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(env, plugin, tmp_path, cfg)

    hdf5_path = tmp_path / "episode_000007.hdf5"
    quality = json.loads((tmp_path / "episode_000007.json").read_text())
    assert quality["accepted"] is True
    assert quality["frames"] == 4
    assert quality["robot_model"] == "g1d_sharpa_wave"
    assert quality["grasp_type"] == "power_cylindrical"
    assert quality["state_keys"] == STD_KEYS
    assert quality["state_dims"] == dims
    assert sum(quality["state_dims"].values()) == 58
    assert quality["hand_joint_names"] == {
        "left_ee_joint_state": SHARPA_LEFT_JOINTS,
        "right_ee_joint_state": SHARPA_RIGHT_JOINTS,
    }
    assert "tactile" not in quality

    with h5py.File(hdf5_path, "r") as f:
        assert f["additional_info/robot_model"][()].decode() == "g1d_sharpa_wave"
        assert f["state/left_ee_joint_states"].shape == (4, 22)
        assert f["action/right_ee_joint_states"].shape == (4, 22)
        assert "tactile" not in f

    # Export validation & LeRobot v3 schema (58-DoF)
    chosen = [(hdf5_path, quality)]
    export.check_raw_episodes(chosen)
    schema = export.lerobot_feature_schema(quality, image_hw=(480, 640))
    assert schema["observation.state"]["shape"] == (58,)
    assert schema["action"]["shape"] == (58,)
    motors = schema["observation.state"]["names"][0]
    assert len(motors) == 58
    assert motors[0] == "left_joint_0" and motors[28] == "left_joint_28"
    assert motors[29] == "right_joint_0" and motors[57] == "right_joint_28"
    assert set(schema) == {
        "observation.state",
        "action",
        "observation.images.cam_high",
        "observation.images.cam_high_right",
    }

    conv = _fake_converter_module()
    export.patch_converter(conv, cameras=quality["cameras"], state_keys=quality["state_keys"])
    robot_info = json.loads((ROOT / "env_cfg/robot/_robot_info.json").read_text())["g1d_sharpa_wave"]
    assert conv._dims_from_robot_action_info(robot_info) == [29, 29]
    with h5py.File(hdf5_path, "r") as f:
        sample = {g: {f"{k}s": f[f"{g}/{k}s"][()] for k in STD_KEYS} for g in ("state", "action")}
    assert conv._extract_qpos(sample).shape == (4, 58)
    assert conv._extract_action(sample).shape == (4, 58)

    ds_cls = _build_fake_lerobot_dataset_cls(hdf5_path, quality)
    with patch.dict(sys.modules, _fake_xpl_modules(ds_cls)):
        ver = export.verify(tmp_path, "sharpa_58d", chosen)
    assert ver == dict(status="verified", episodes=1, frames=4, fps=30, max_block_diff=0.0)

    readme = export.card("sharpa_58d", cfg, chosen, ver)
    assert "Sharpa Wave 22-DoF hands" in readme
    assert "(58)" in readme
    assert "`power_cylindrical` (1)" in readme
    assert "Dex1-1" not in readme


def test_sharpa_61d_wholebody_and_independent_tactile_round_trip(tmp_path):
    h5py = pytest.importorskip("h5py")
    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")
    env = _FakeSharpaEnv(
        layout_file,
        body_dims={"waist_joint_state": 2, "lift_joint_state": 1},
        include_physx=True,
        include_tacmap=True,
        tacmap_hw=(16, 16),
    )
    dims = {
        "left_arm_joint_state": 7,
        "left_ee_joint_state": 22,
        "right_arm_joint_state": 7,
        "right_ee_joint_state": 22,
        "waist_joint_state": 2,
        "lift_joint_state": 1,
    }
    plugin = _make_plugin(dims, grasp_type="tripod_pinch", grasp_via_attr=True)
    cfg = dict(
        env_cfg="g1d_office_sharpa_x_anything_wb",
        fps=30,
        record_tactile=True,
        revision=dict(commit="def5678", dirty=False),
    )

    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(env, plugin, tmp_path, cfg)

    hdf5_path = tmp_path / "episode_000007.hdf5"
    quality = json.loads((tmp_path / "episode_000007.json").read_text())
    assert quality["accepted"] is True
    assert quality["robot_model"] == "g1d_sharpa_wave"
    assert quality["grasp_type"] == "tripod_pinch"
    assert quality["state_keys"] == WB_KEYS
    assert sum(quality["state_dims"].values()) == 61
    assert set(quality["tactile"]) == {"physx_elastomer_force", "official_tacmap_depth"}
    assert quality["tactile"]["physx_elastomer_force"]["unit"] == "N"
    assert quality["tactile"]["physx_elastomer_force"]["channels"] == 10
    assert quality["tactile"]["official_tacmap_depth"]["mode"] == "official_tacmap_depth"
    assert quality["tactile"]["official_tacmap_depth"]["force_conversion_prohibited"] is True
    assert quality["tactile"]["official_tacmap_depth"]["units"] == {"depth_m": "m", "depth_uint8": "vendor_uint8"}

    # Verify strict HDF5 separation between PhysX forces (N) and official_tacmap_depth (m / vendor_uint8)
    with h5py.File(hdf5_path, "r") as f:
        fw = f["tactile/physx_elastomer_force/force_world_n"]
        fn = f["tactile/physx_elastomer_force/force_norm_n"]
        dm = f["tactile/official_tacmap_depth/depth_m"]
        du = f["tactile/official_tacmap_depth/depth_uint8"]
        assert fw.shape == (4, 10, 3) and fw.dtype == np.float32 and fw.attrs["unit"] == "N"
        assert fn.shape == (4, 10) and fn.dtype == np.float32 and fn.attrs["unit"] == "N"
        np.testing.assert_allclose(fn[()], np.linalg.norm(fw[()], axis=-1), atol=1e-6)
        assert json.loads(fw.attrs["link_names"]) == list(collect.SHARPA_ELASTOMER_LINKS)
        assert dm.shape == (4, 10, 16, 16) and dm.dtype == np.float32 and dm.attrs["unit"] == "m"
        assert du.shape == (4, 10, 16, 16) and du.dtype == np.uint8 and du.attrs["unit"] == "vendor_uint8"
        assert bool(dm.attrs["force_conversion_prohibited"]) is True
        assert bool(du.attrs["force_conversion_prohibited"]) is True

    chosen = [(hdf5_path, quality)]
    export.check_raw_episodes(chosen)

    # LeRobot v3 feature schema: without tactile vs with independent tactile streams
    schema_no_tac = export.lerobot_feature_schema(quality, include_tactile=False)
    assert schema_no_tac["observation.state"]["shape"] == (61,)
    assert not any(k.startswith("observation.tactile.") for k in schema_no_tac)

    schema_tac = export.lerobot_feature_schema(quality, include_tactile=True)
    assert schema_tac["observation.state"]["shape"] == (61,)
    assert schema_tac["observation.state"]["names"][0][58:] == ["waist_yaw", "waist_pitch", "lift_height"]
    assert schema_tac["observation.tactile.physx_elastomer_force_n"]["shape"] == (10, 3)
    assert schema_tac["observation.tactile.physx_elastomer_force_norm_n"]["shape"] == (10,)
    assert schema_tac["observation.tactile.official_tacmap_depth_m"]["shape"] == (10, 16, 16)
    assert schema_tac["observation.tactile.official_tacmap_depth_m"]["dtype"] == "float32"
    assert schema_tac["observation.tactile.official_tacmap_depth_uint8"]["shape"] == (10, 16, 16)
    assert schema_tac["observation.tactile.official_tacmap_depth_uint8"]["dtype"] == "uint8"

    # Full converter patch + verify round-trip including tactile streams
    conv = _fake_converter_module()
    export.patch_converter(conv, cameras=quality["cameras"], state_keys=quality["state_keys"])
    assert conv._dims_from_robot_action_info({"arm_dim": [7, 7], "ee_dim": [22, 22]}) == [29, 29, 2, 1]
    with h5py.File(hdf5_path, "r") as f:
        sample = {g: {f"{k}s": f[f"{g}/{k}s"][()] for k in WB_KEYS} for g in ("state", "action")}
    assert conv._extract_qpos(sample).shape == (4, 61)
    assert conv._extract_action(sample).shape == (4, 61)

    ds_cls = _build_fake_lerobot_dataset_cls(hdf5_path, quality, include_tactile=True)
    with patch.dict(sys.modules, _fake_xpl_modules(ds_cls)):
        ver = export.verify(tmp_path, "sharpa_61d", chosen)
    assert ver == dict(status="verified", episodes=1, frames=4, fps=30, max_block_diff=0.0)

    readme = export.card("sharpa_61d", cfg, chosen, ver)
    assert "(61)" in readme
    assert "waist_joint_state" in readme and "lift_joint_state" in readme
    assert "`tripod_pinch` (1)" in readme
    assert "depth is never converted to N" in readme
    assert "Dex1-1" not in readme


def test_partial_body_keys_59d_and_60d_patch_converter_and_schema():
    for extra_key, extra_dim, expected_total, expected_tail in (
        ("lift_joint_state", 1, 59, ["lift_height"]),
        ("waist_joint_state", 2, 60, ["waist_yaw", "waist_pitch"]),
    ):
        keys = [*STD_KEYS, extra_key]
        for native_body_dim in (False, True):
            conv = _fake_converter_module(native_body_dim=native_body_dim)
            export.patch_converter(conv, cameras=["cam_head", "cam_head_right"], state_keys=keys)
            dims = conv._dims_from_robot_action_info({"arm_dim": [7, 7], "ee_dim": [22, 22]})
            assert dims == [29, 29, extra_dim]
            motors = conv._build_motor_names_from_dims(dims)
            assert len(motors) == expected_total
            assert motors[58:] == expected_tail
        quality = dict(robot_model="g1d_sharpa_wave", state_keys=keys, cameras=["cam_head", "cam_head_right"])
        schema = export.lerobot_feature_schema(quality)
        assert schema["observation.state"]["shape"] == (expected_total,)
        assert schema["observation.state"]["names"][0][58:] == expected_tail


def test_dex1_16d_regression_preserved_and_cross_robot_mix_rejected(tmp_path):
    h5py = pytest.importorskip("h5py")
    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")
    env = _FakeDex1Env(layout_file)
    dims = {
        "left_arm_joint_state": 7,
        "left_ee_joint_state": 1,
        "right_arm_joint_state": 7,
        "right_ee_joint_state": 1,
    }
    plugin = _make_plugin(dims)
    cfg = dict(env_cfg="g1d", fps=30, revision=dict(commit="1111111", dirty=False))

    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(env, plugin, tmp_path, cfg)

    hdf5_path = tmp_path / "episode_000002.hdf5"
    quality = json.loads((tmp_path / "episode_000002.json").read_text())
    assert quality["robot_model"] == "g1d"
    assert quality["state_keys"] == STD_KEYS
    assert quality["state_dims"] == dims
    assert sum(quality["state_dims"].values()) == 16
    assert "hand_joint_names" not in quality  # 2 coupled Dex1 fingers still map to scalar 1D state
    assert "tactile" not in quality
    assert "grasp_type" not in quality

    with h5py.File(hdf5_path, "r") as f:
        assert f["state/left_ee_joint_states"].shape == (4, 1)
        assert "tactile" not in f

    schema = export.lerobot_feature_schema(quality)
    assert schema["observation.state"]["shape"] == (16,)
    assert schema["observation.state"]["names"][0] == [
        *[f"left_joint_{i}" for i in range(8)],
        *[f"right_joint_{i}" for i in range(8)],
    ]
    assert set(schema) == {
        "observation.state",
        "action",
        "observation.images.cam_high",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    }

    chosen = [(hdf5_path, quality)]
    export.check_raw_episodes(chosen)
    ds_cls = _build_fake_lerobot_dataset_cls(hdf5_path, quality)
    with patch.dict(sys.modules, _fake_xpl_modules(ds_cls)):
        ver = export.verify(tmp_path, "dex1_16d", chosen)
    readme = export.card("dex1_16d", cfg, chosen, ver)
    assert "Unitree G1-D (Dex1-1 grippers)" in readme
    assert "(16)" in readme

    # export.select must refuse to mix g1d and g1d_sharpa_wave episodes
    raw = tmp_path / "mix" / "seed0"
    raw.mkdir(parents=True)
    base = dict(
        accepted=True,
        hold_frames=2,
        stable_frames=2,
        frames=4,
        task="t",
        plugin="p",
        acceptance_version="v",
        env_cfg="c",
        physics_dt=0.01,
        fps=30,
        cameras=[],
        state_keys=STD_KEYS,
    )
    (raw / "episode_000000.json").write_text(
        json.dumps(dict(base, robot_model="g1d", planned_poses={"a": [[0, 0, 0], [1, 0, 0, 0]]}))
    )
    (raw / "episode_000001.json").write_text(
        json.dumps(dict(base, robot_model="g1d_sharpa_wave", planned_poses={"a": [[0.2, 0, 0], [1, 0, 0, 0]]}))
    )
    with pytest.raises(ValueError, match="robot_model"):
        export.select([raw.parent], 2)


def test_tactile_separation_and_edge_case_guards(tmp_path):
    h5py = pytest.importorskip("h5py")

    # 1. Mixing force keys into official_tacmap_depth is forbidden
    rec = collect.TactileRecorder()
    with pytest.raises(ValueError, match="must not contain force fields"):
        rec.record({"official_tacmap_depth": {"depth_m": np.zeros((10, 4, 4), np.float32), "force_n": np.zeros(10)}})

    # 2. Mixing depth keys into physx_elastomer_force is forbidden
    with pytest.raises(ValueError, match="must not contain tacmap depth"):
        rec.record({"physx_elastomer_force": {"force_world_n": np.zeros((10, 3), np.float32), "depth_m": np.zeros(1)}})

    # 3. Negative depth_m or non-uint8 depth_uint8 or NaN PhysX force rejected
    with pytest.raises(ValueError, match="finite and >= 0"):
        rec.record({"official_tacmap_depth": {"depth_m": np.full((10, 4, 4), -0.001, np.float32)}})
    with pytest.raises(ValueError, match="must be uint8"):
        rec.record({"official_tacmap_depth": {"depth_uint8": np.zeros((10, 4, 4), np.float32)}})
    with pytest.raises(ValueError, match="Non-finite PhysX"):
        rec.record({"physx_elastomer_force": np.full((10, 3), np.nan, np.float32)})

    # 4. Action/state dimension mismatch fails fast in record_episode
    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")
    env = _FakeSharpaEnv(layout_file)
    bad_plugin = _make_plugin(
        {
            "left_arm_joint_state": 7,
            "left_ee_joint_state": 1,  # wrong: Dex1 1D action on 22D Sharpa env
            "right_arm_joint_state": 7,
            "right_ee_joint_state": 1,
        }
    )
    with patch.dict(sys.modules, _fake_xpl_modules()), pytest.raises(ValueError, match="shape mismatch"):
        collect.record_episode(env, bad_plugin, tmp_path, dict(env_cfg="g1d_office_sharpa_wave", fps=30))

    # 5. check_raw_episodes rejects tampered HDF5 where tacmap depth has unit='N'
    env_ok = _FakeSharpaEnv(layout_file, include_physx=True, include_tacmap=True, tacmap_hw=(8, 8))
    good_plugin = _make_plugin(
        {
            "left_arm_joint_state": 7,
            "left_ee_joint_state": 22,
            "right_arm_joint_state": 7,
            "right_ee_joint_state": 22,
        }
    )
    out_dir = tmp_path / "tamper"
    out_dir.mkdir()
    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(
            env_ok, good_plugin, out_dir, dict(env_cfg="g1d_office_sharpa_wave", fps=30, record_tactile=True)
        )
    h5_path = out_dir / "episode_000007.hdf5"
    quality = json.loads((out_dir / "episode_000007.json").read_text())
    with h5py.File(h5_path, "r+") as f:
        f["tactile/official_tacmap_depth/depth_m"].attrs["unit"] = "N"
    with pytest.raises(ValueError, match="invalid depth unit"):
        export.check_raw_episodes([(h5_path, quality)])


def test_single_tactile_streams_and_rejected_episode_metadata(tmp_path):
    h5py = pytest.importorskip("h5py")
    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")
    dims = {
        "left_arm_joint_state": 7,
        "left_ee_joint_state": 22,
        "right_arm_joint_state": 7,
        "right_ee_joint_state": 22,
    }

    # PhysX-only (no tacmap)
    out_physx = tmp_path / "physx_only"
    out_physx.mkdir()
    env_p = _FakeSharpaEnv(layout_file, include_physx=True, include_tacmap=False)
    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(
            env_p, _make_plugin(dims), out_physx, dict(env_cfg="g1d_office_sharpa_wave", fps=30, record_tactile=True)
        )
    q_p = json.loads((out_physx / "episode_000007.json").read_text())
    assert set(q_p["tactile"]) == {"physx_elastomer_force"}
    with h5py.File(out_physx / "episode_000007.hdf5", "r") as f:
        assert "tactile/physx_elastomer_force/force_world_n" in f
        assert "tactile/official_tacmap_depth" not in f
    export.check_raw_episodes([(out_physx / "episode_000007.hdf5", q_p)])

    # Tacmap-only (no PhysX)
    out_tm = tmp_path / "tacmap_only"
    out_tm.mkdir()
    env_t = _FakeSharpaEnv(layout_file, include_physx=False, include_tacmap=True, tacmap_hw=(8, 8))
    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(
            env_t, _make_plugin(dims), out_tm, dict(env_cfg="g1d_office_sharpa_wave", fps=30, record_tactile=True)
        )
    q_t = json.loads((out_tm / "episode_000007.json").read_text())
    assert set(q_t["tactile"]) == {"official_tacmap_depth"}
    with h5py.File(out_tm / "episode_000007.hdf5", "r") as f:
        assert "tactile/official_tacmap_depth/depth_m" in f
        assert "tactile/physx_elastomer_force" not in f
    export.check_raw_episodes([(out_tm / "episode_000007.hdf5", q_t)])

    # Rejected episode preserves robot_model and grasp_type
    out_rej = tmp_path / "rejected"
    out_rej.mkdir()
    env_r = _FakeSharpaEnv(layout_file)
    rej_plugin = _make_plugin(dims, grasp_type="handle_hook", grasp_via_attr=True, reject="unreachable")
    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(env_r, rej_plugin, out_rej, dict(env_cfg="g1d_office_sharpa_wave", fps=30))
    q_r = json.loads((out_rej / "episode_000007.json").read_text())
    assert q_r["accepted"] is False
    assert q_r["reason"] == "unreachable"
    assert q_r["robot_model"] == "g1d_sharpa_wave"
    assert q_r["grasp_type"] == "handle_hook"


def test_select_legacy_dex1_compat_and_tactile_mix_rejection(tmp_path):
    base = dict(
        accepted=True,
        hold_frames=2,
        stable_frames=2,
        frames=4,
        task="t",
        plugin="p",
        acceptance_version="v",
        env_cfg="c",
        physics_dt=0.01,
        fps=30,
        cameras=[],
        state_keys=STD_KEYS,
    )

    # 1. Legacy 16-DoF Dex1-1 (no robot_model) + post-S4.1 Dex1-1 (robot_model='g1d') merge cleanly
    compat_raw = tmp_path / "compat" / "seed0"
    compat_raw.mkdir(parents=True)
    (compat_raw / "episode_000000.json").write_text(
        json.dumps(dict(base, planned_poses={"a": [[0.0, 0, 0], [1, 0, 0, 0]]}))
    )
    (compat_raw / "episode_000001.json").write_text(
        json.dumps(dict(base, robot_model="g1d", planned_poses={"a": [[0.2, 0, 0], [1, 0, 0, 0]]}))
    )
    chosen = export.select([compat_raw.parent], 2)
    assert len(chosen) == 2

    # 2. Legacy 16-DoF Dex1-1 + Sharpa Wave still rejected
    mix_legacy = tmp_path / "mix_legacy" / "seed0"
    mix_legacy.mkdir(parents=True)
    (mix_legacy / "episode_000000.json").write_text(
        json.dumps(dict(base, planned_poses={"a": [[0.0, 0, 0], [1, 0, 0, 0]]}))
    )
    (mix_legacy / "episode_000001.json").write_text(
        json.dumps(
            dict(
                base,
                robot_model="g1d_sharpa_wave",
                planned_poses={"a": [[0.2, 0, 0], [1, 0, 0, 0]]},
            )
        )
    )
    with pytest.raises(ValueError, match="robot_model"):
        export.select([mix_legacy.parent], 2)

    # 3. Mixing tactile and non-tactile episodes rejected
    mix_tac = tmp_path / "mix_tac" / "seed0"
    mix_tac.mkdir(parents=True)
    tac_meta = {
        "physx_elastomer_force": {"channels": 10, "unit": "N", "link_names": list(collect.SHARPA_ELASTOMER_LINKS)}
    }
    (mix_tac / "episode_000000.json").write_text(
        json.dumps(
            dict(base, robot_model="g1d_sharpa_wave", tactile=tac_meta, planned_poses={"a": [[0, 0, 0], [1, 0, 0, 0]]})
        )
    )
    (mix_tac / "episode_000001.json").write_text(
        json.dumps(dict(base, robot_model="g1d_sharpa_wave", planned_poses={"a": [[0.2, 0, 0], [1, 0, 0, 0]]}))
    )
    with pytest.raises(ValueError, match="tactile"):
        export.select([mix_tac.parent], 2)


def test_tactile_hardening_dict_uint8_malformed_hdf5_and_dtype_verify(tmp_path):
    h5py = pytest.importorskip("h5py")

    # 1. Per-link dict depth_uint8 must not silently cast float32 -> uint8
    rec = collect.TactileRecorder()
    with pytest.raises(ValueError, match="must be uint8"):
        rec.record(
            {"official_tacmap_depth": {"depth_uint8": {"left_thumb_elastomer": np.full((4, 4), 0.005, np.float32)}}}
        )

    # 2. Non-empty official_tacmap_depth dict without depth_m / depth_uint8 raises
    with pytest.raises(ValueError, match="must provide 'depth_m' and/or 'depth_uint8'"):
        rec.record({"official_tacmap_depth": {"left_thumb_elastomer": np.zeros((4, 4), np.float32)}})

    # 3. Mid-episode dropped tactile frame fails frame-count check
    rec_drop = collect.TactileRecorder()
    rec_drop.record({"physx_elastomer_force": np.zeros((10, 3), np.float32)})
    rec_drop.record({})
    with pytest.raises(ValueError, match="expected 2"):
        rec_drop.payload(2)

    # 4. _write_tactile_group rejects wrong link_names length and negative force_norm_n
    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")
    states = {"left_arm_joint_state": np.zeros((2, 7), np.float32)}
    actions = {"left_arm_joint_state": np.zeros((2, 7), np.float32)}
    images = {"cam_head": [_fake_encode_image_bit(np.zeros((8, 8, 3), np.uint8))] * 2}
    with pytest.raises(ValueError, match="force_norm_n must be >= 0"):
        collect.write_trajectory(
            tmp_path / "neg.hdf5",
            "instr",
            {},
            states,
            actions,
            images,
            {},
            tactile={
                "physx_elastomer_force": {
                    "force_world_n": np.zeros((2, 10, 3), np.float32),
                    "force_norm_n": np.full((2, 10), -0.5, np.float32),
                }
            },
        )
    with pytest.raises(ValueError, match="link_names length"):
        collect.write_trajectory(
            tmp_path / "badlinks.hdf5",
            "instr",
            {},
            states,
            actions,
            images,
            {},
            tactile={
                "physx_elastomer_force": {
                    "force_world_n": np.zeros((2, 10, 3), np.float32),
                    "link_names": ["only_one"],
                }
            },
        )

    # 5. _check_tactile_hdf5 rejects injected forbidden datasets and tampered force_conversion_prohibited
    out_dir = tmp_path / "hardening"
    out_dir.mkdir()
    env = _FakeSharpaEnv(layout_file, include_physx=True, include_tacmap=True, tacmap_hw=(8, 8))
    dims = {
        "left_arm_joint_state": 7,
        "left_ee_joint_state": 22,
        "right_arm_joint_state": 7,
        "right_ee_joint_state": 22,
    }
    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(
            env, _make_plugin(dims), out_dir, dict(env_cfg="g1d_office_sharpa_wave", fps=30, record_tactile=True)
        )
    h5_path = out_dir / "episode_000007.hdf5"
    quality = json.loads((out_dir / "episode_000007.json").read_text())

    # Inject forbidden force dataset inside official_tacmap_depth
    with h5py.File(h5_path, "r+") as f:
        f.create_dataset("tactile/official_tacmap_depth/force_world_n", data=np.zeros((4, 10, 3), np.float32))
    with pytest.raises(ValueError, match="forbidden force datasets"):
        export.check_raw_episodes([(h5_path, quality)])
    with h5py.File(h5_path, "r+") as f:
        del f["tactile/official_tacmap_depth/force_world_n"]

    # Tamper force_conversion_prohibited to False
    with h5py.File(h5_path, "r+") as f:
        f["tactile/official_tacmap_depth/depth_m"].attrs["force_conversion_prohibited"] = False
    with pytest.raises(ValueError, match="force_conversion_prohibited"):
        export.check_raw_episodes([(h5_path, quality)])
    with h5py.File(h5_path, "r+") as f:
        f["tactile/official_tacmap_depth/depth_m"].attrs["force_conversion_prohibited"] = True

    # 6. export.verify rejects float-cast official_tacmap_depth_uint8
    base_ds_cls = _build_fake_lerobot_dataset_cls(h5_path, quality, include_tactile=True)

    class _FloatCastTacmapDataset(base_ds_cls):
        def __getitem__(self, row):
            item = super().__getitem__(row)
            arr = item["observation.tactile.official_tacmap_depth_uint8"].numpy().astype(np.float32)
            item["observation.tactile.official_tacmap_depth_uint8"] = _FakeTensor(arr)
            return item

    with patch.dict(sys.modules, _fake_xpl_modules(_FloatCastTacmapDataset)), pytest.raises(ValueError, match="dtype"):
        export.verify(out_dir, "bad_dtype", [(h5_path, quality)])

    # 7. trajectory=False skips tactile recording instead of buffering depth maps in RAM
    out_notraj = tmp_path / "notraj"
    out_notraj.mkdir()
    env_nt = _FakeSharpaEnv(layout_file, include_physx=True, include_tacmap=True, tacmap_hw=(8, 8))
    collect.record_episode(
        env_nt,
        _make_plugin(dims),
        out_notraj,
        dict(env_cfg="g1d_office_sharpa_wave", fps=30, trajectory=False, record_tactile=True),
    )
    q_nt = json.loads((out_notraj / "episode_000007.json").read_text())
    assert q_nt["trajectory_written"] is False
    assert "tactile" not in q_nt


def test_obs_manager_dexhand_ee_state_measured_vs_command():
    sys.modules.setdefault("env.seeding", ModuleType("env.seeding"))
    sys.modules["env.seeding"].seed_everywhere = getattr(sys.modules["env.seeding"], "seed_everywhere", lambda *a: None)
    from env.observation_manager.obs_manager import ObsManager

    for ee_type in ("hand", "dexhand"):
        cmd_left = np.linspace(0.5, 1.5, 22, dtype=np.float32).tolist()
        meas_env0 = np.linspace(0.1, 0.31, 22, dtype=np.float32)
        meas_env1 = np.linspace(0.2, 0.41, 22, dtype=np.float32)
        robot = SimpleNamespace(
            type="target",
            robot_type="arm",
            arm_name="left_arm",
            gripper_name="left_ee",
            ee_type=ee_type,
            gripper_joints_name=SHARPA_LEFT_JOINTS,
        )

        def _make_mgr(ee_state):
            mgr = ObsManager(
                obs_config={"robot": {"joint_states": True, "world_ee_state": False, "ee_state": ee_state}},
                num_envs=2,
                dt=1 / 240,
                task_name="g1d_pick_anything",
                description_cfg={},
            )
            mgr.camera_manager = mgr.capture_manager = None
            mgr.instruction = ["pick", "pick"]
            mgr.robot_manager = SimpleNamespace(
                robot_list=[robot],
                get_joint=lambda robot, env_idx_list: {e: np.zeros(7, dtype=np.float32) for e in env_idx_list},
                get_end_effector_real_val=lambda robot, env_idx_list: {
                    e: (meas_env0 if e == 0 else meas_env1) for e in env_idx_list
                },
                get_gripper_force=lambda robot, env_idx_list: None,
                restore_name=lambda key: key[: -len("_joint_state")],
                get_robot_by_gripper_name=lambda name: robot,
                control_manager=SimpleNamespace(
                    prev_control=[
                        {"left_ee_joint_state": {"position": list(cmd_left)}},
                        {"left_ee_joint_state": {"position": list(cmd_left)}},
                    ]
                ),
            )
            return mgr

        obs_meas = _make_mgr("measured").get_obs(env_idx_list=[1])[1]
        np.testing.assert_allclose(obs_meas["state"]["left_ee_joint_state"], meas_env1, atol=1e-6)
        np.testing.assert_allclose(obs_meas["action"]["left_ee_joint_state"], cmd_left, atol=1e-6)
        # Returned measured array must not alias underlying buffer
        obs_meas["state"]["left_ee_joint_state"][0] = -99.0
        assert float(meas_env1[0]) == pytest.approx(0.2)

        obs_cmd = _make_mgr("command").get_obs(env_idx_list=[1])[1]
        np.testing.assert_allclose(obs_cmd["state"]["left_ee_joint_state"], cmd_left, atol=1e-6)
        np.testing.assert_allclose(obs_cmd["action"]["left_ee_joint_state"], cmd_left, atol=1e-6)

    # Tensor-like (.detach().cpu()) and real torch.Tensor(requires_grad=True) values must convert via _as_numpy
    class _FakeCudaGradTensor:
        def __init__(self, arr):
            self._arr = np.array(arr, copy=True)

        def __array__(self, dtype=None):
            raise RuntimeError("Direct __array__ forbidden on grad/CUDA tensor; must call detach().cpu()")

        def detach(self):
            return self

        def cpu(self):
            return self._arr

    meas_tensor_like = np.linspace(0.15, 0.36, 22, dtype=np.float32)
    tensor_inputs = [_FakeCudaGradTensor(meas_tensor_like)]
    try:
        import torch

        tensor_inputs.append(torch.tensor(meas_tensor_like, dtype=torch.float32, requires_grad=True))
    except ImportError:
        pass
    for tensor_val in tensor_inputs:
        mgr_t = _make_mgr("measured")
        mgr_t.robot_manager.get_end_effector_real_val = lambda robot, env_idx_list, _v=tensor_val: {
            e: (_v if e == 1 else None) for e in env_idx_list
        }
        obs_t = mgr_t.get_obs(env_idx_list=[1])[1]
        np.testing.assert_allclose(obs_t["state"]["left_ee_joint_state"], meas_tensor_like, atol=1e-6)
        obs_t["state"]["left_ee_joint_state"][0] = -42.0
        assert float(meas_tensor_like[0]) == pytest.approx(0.15)


def test_obs_manager_measured_dexhand_feeds_collect_record_episode(tmp_path):
    """End-to-end CPU check: real ObsManager(ee_state='measured', ee_type='hand') -> collect.record_episode."""
    h5py = pytest.importorskip("h5py")
    sys.modules.setdefault("env.seeding", ModuleType("env.seeding"))
    sys.modules["env.seeding"].seed_everywhere = getattr(sys.modules["env.seeding"], "seed_everywhere", lambda *a: None)
    from env.observation_manager.obs_manager import ObsManager

    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")

    left_measured = np.linspace(0.05, 0.26, 22, dtype=np.float32)
    right_measured = np.linspace(0.08, 0.29, 22, dtype=np.float32)
    left_cmd = np.linspace(0.40, 0.61, 22, dtype=np.float32)
    right_cmd = np.linspace(0.50, 0.71, 22, dtype=np.float32)

    class _ObsBackedSharpaEnv(_FakeSharpaEnv):
        def __init__(self, lf):
            super().__init__(lf, include_physx=True, include_tacmap=False)
            for r in self.robot_manager.robot_list:
                r.robot_type = "arm"
                r.ee_type = "hand"
            self.robot_manager.get_joint = lambda robot, env_idx_list: {
                e: np.full(7, 0.1 if robot.arm_name == "left_arm" else 0.2, dtype=np.float32) for e in env_idx_list
            }
            self.robot_manager.get_end_effector_real_val = lambda robot, env_idx_list: {
                e: (left_measured if robot.gripper_name == "left_ee" else right_measured) for e in env_idx_list
            }
            self.robot_manager.get_gripper_force = lambda robot, env_idx_list: None
            self.robot_manager.restore_name = lambda key: key[: -len("_joint_state")]
            self.robot_manager.get_robot_by_gripper_name = lambda name: next(
                r for r in self.robot_manager.robot_list if r.gripper_name == name
            )
            self.robot_manager.control_manager = SimpleNamespace(
                prev_control=[
                    {
                        "left_ee_joint_state": {"position": left_cmd.tolist()},
                        "right_ee_joint_state": {"position": right_cmd.tolist()},
                    }
                ]
            )
            self._obs_mgr = ObsManager(
                obs_config={"robot": {"joint_states": True, "world_ee_state": False, "ee_state": "measured"}},
                num_envs=1,
                dt=self.dt,
                task_name=self.task_name,
                description_cfg={},
            )
            self._obs_mgr.camera_manager = self._obs_mgr.capture_manager = None
            self._obs_mgr.instruction = ["pick up the mug"]
            self._obs_mgr.robot_manager = self.robot_manager

        def get_obs(self):
            obs = self._obs_mgr.get_obs(env_idx_list=[0])[0]
            obs["vision"] = {
                c: {"color": np.full((8, 8, 3), 90, dtype=np.uint8)} for c in ("cam_head", "cam_head_right")
            }
            return obs

        def take_action(self, action):
            super().take_action(action)
            self.robot_manager.control_manager.prev_control[0]["left_ee_joint_state"]["position"] = list(
                action["left_ee_joint_state"]
            )
            self.robot_manager.control_manager.prev_control[0]["right_ee_joint_state"]["position"] = list(
                action["right_ee_joint_state"]
            )

    env = _ObsBackedSharpaEnv(layout_file)
    dims = {
        "left_arm_joint_state": 7,
        "left_ee_joint_state": 22,
        "right_arm_joint_state": 7,
        "right_ee_joint_state": 22,
    }
    plugin = _make_plugin(dims, grasp_type="power_cylindrical")
    orig_ep = plugin.Episode

    class _CmdEpisode(orig_ep):
        def actions(self):
            for _ in range(4):
                yield {
                    "left_arm_joint_state": np.full(7, 0.1, dtype=np.float32),
                    "left_ee_joint_state": left_cmd.tolist(),
                    "right_arm_joint_state": np.full(7, 0.2, dtype=np.float32),
                    "right_ee_joint_state": right_cmd.tolist(),
                }

    plugin.Episode = _CmdEpisode
    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(env, plugin, tmp_path, dict(env_cfg="g1d_office_sharpa_wave", fps=30))

    with h5py.File(tmp_path / "episode_000007.hdf5", "r") as f:
        s_l = f["state/left_ee_joint_states"][()]
        a_l = f["action/left_ee_joint_states"][()]
        s_r = f["state/right_ee_joint_states"][()]
        a_r = f["action/right_ee_joint_states"][()]
        np.testing.assert_allclose(s_l, np.tile(left_measured, (4, 1)), atol=1e-6)
        np.testing.assert_allclose(a_l, np.tile(left_cmd, (4, 1)), atol=1e-6)
        np.testing.assert_allclose(s_r, np.tile(right_measured, (4, 1)), atol=1e-6)
        np.testing.assert_allclose(a_r, np.tile(right_cmd, (4, 1)), atol=1e-6)
        assert not np.allclose(s_l, a_l)


def test_rejected_episode_with_tactile_guards_payload_with_write_hdf5(tmp_path):
    h5py = pytest.importorskip("h5py")
    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")
    dims = {
        "left_arm_joint_state": 7,
        "left_ee_joint_state": 22,
        "right_arm_joint_state": 7,
        "right_ee_joint_state": 22,
    }
    plugin = _make_plugin(dims, grasp_type="power_cylindrical")
    orig_ep = plugin.Episode

    class _NeverAcceptedEpisode(orig_ep):
        def step(self):
            self.steps += 1
            return False

    plugin.Episode = _NeverAcceptedEpisode

    # 1. Default keep_rejected_hdf5=False: tactile payload must NOT be materialized or written to sidecar
    out_rej = tmp_path / "rej_no_hdf5"
    out_rej.mkdir()
    env_r = _FakeSharpaEnv(layout_file, include_physx=True, include_tacmap=True, tacmap_hw=(8, 8))
    with (
        patch.dict(sys.modules, _fake_xpl_modules()),
        patch.object(collect.TactileRecorder, "payload", side_effect=AssertionError("should not build payload")),
    ):
        collect.record_episode(
            env_r,
            plugin,
            out_rej,
            dict(env_cfg="g1d_office_sharpa_wave", fps=30, record_tactile=True, keep_rejected_hdf5=False),
        )
    q_rej = json.loads((out_rej / "episode_000007.json").read_text())
    assert q_rej["accepted"] is False
    assert q_rej["trajectory_written"] is False
    assert "tactile" not in q_rej
    assert not (out_rej / "episode_000007.hdf5").exists()

    # 2. keep_rejected_hdf5=True: HDF5 + tactile streams ARE written
    out_keep = tmp_path / "rej_keep_hdf5"
    out_keep.mkdir()
    env_k = _FakeSharpaEnv(layout_file, include_physx=True, include_tacmap=True, tacmap_hw=(8, 8))
    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(
            env_k,
            plugin,
            out_keep,
            dict(env_cfg="g1d_office_sharpa_wave", fps=30, record_tactile=True, keep_rejected_hdf5=True),
        )
    q_keep = json.loads((out_keep / "episode_000007.json").read_text())
    assert q_keep["accepted"] is False
    assert q_keep["trajectory_written"] is True
    assert set(q_keep["tactile"]) == {"physx_elastomer_force", "official_tacmap_depth"}
    with h5py.File(out_keep / "episode_000007.hdf5", "r") as f:
        assert "tactile/physx_elastomer_force/force_world_n" in f
        assert "tactile/official_tacmap_depth/depth_m" in f


def test_run_batch_record_tactile_passthrough_and_resume(tmp_path):
    from scripts.datagen import run_batch

    out_dir = tmp_path / "batch_tactile"
    seed_dir = out_dir / "raw" / "seed100"
    spawned_cmds = []

    class _FakeProc:
        pid = 43210
        returncode = 0

        def poll(self):
            return 0

    def _fake_popen(cmd, **kwargs):
        spawned_cmds.append(list(cmd))
        (seed_dir / "episode_000001.json").write_text(json.dumps({"accepted": True}))
        return _FakeProc()

    def _fake_make_shards(_args):
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "episode_000000.json").write_text(json.dumps({"accepted": True}))
        return []

    with (
        patch.object(run_batch, "expert_version", return_value=None),
        patch.object(run_batch, "code_revision", return_value={"commit": "abc", "dirty": False}),
        patch.object(run_batch, "make_shards", side_effect=_fake_make_shards),
        patch.object(run_batch, "source_hashes", return_value={}),
        patch.object(run_batch, "asset_hashes", return_value={}),
        patch.object(run_batch, "layout_files", return_value=[Path("a_0.json"), Path("a_1.json")]),
        patch.object(
            run_batch,
            "load_yaml",
            return_value={"config_name": "g1d", "config": {"sim": "s"}, "observation": {"collect_freq": 30}},
        ),
        patch.object(run_batch.time, "sleep", lambda s: None),
        patch.object(run_batch.subprocess, "Popen", side_effect=_fake_popen),
        patch.object(
            sys,
            "argv",
            [
                "run_batch.py",
                "--output",
                str(out_dir),
                "--task",
                "g1d_pick_anything",
                "--plugin",
                "g1d_pick_anything_sharpa_wave",  # dexhand_policy refuses the dex1_1 default on a Sharpa env
                "--env-cfg",
                "g1d_office_sharpa_wave",
                "--candidates",
                "0",
                "--shards",
                "100",
                "--target",
                "2",
                "--record-tactile",
            ],
        ),
    ):
        run_batch.main()

    assert len(spawned_cmds) == 1
    assert "--record-tactile" in spawned_cmds[0]
    cfg = json.loads((out_dir / "collection_config.json").read_text())
    assert cfg["record_tactile"] is True

    # Resume without re-passing --record-tactile must preserve it in config & worker cmd
    (seed_dir / "episode_000001.json").unlink()
    spawned_cmds.clear()
    with (
        patch.object(run_batch, "code_revision", return_value={"commit": "abc", "dirty": False}),
        patch.object(run_batch, "expert_version", return_value=None),
        patch.object(run_batch, "layout_files", return_value=[Path("a_0.json"), Path("a_1.json")]),
        patch.object(run_batch.time, "sleep", lambda s: None),
        patch.object(run_batch.subprocess, "Popen", side_effect=_fake_popen),
        patch.object(sys, "argv", ["run_batch.py", "--output", str(out_dir), "--resume"]),
    ):
        run_batch.main()

    assert len(spawned_cmds) == 1
    assert "--record-tactile" in spawned_cmds[0]
    cfg_resumed = json.loads((out_dir / "collection_config.json").read_text())
    assert cfg_resumed["record_tactile"] is True


def test_sharpa_61d_combined_depth_affordance_2d_and_tactile_round_trip(tmp_path):
    h5py = pytest.importorskip("h5py")
    layout_file = tmp_path / "layout.json"
    layout_file.write_text("{}")

    class _CombinedEnv(_FakeSharpaEnv):
        def get_obs(self):
            obs = super().get_obs()
            obs["vision"]["cam_head"]["depth"] = np.full((32, 32), 0.85, dtype=np.float32)
            obs["vision"]["cam_head"]["intrinsic_matrix"] = np.eye(3, dtype=np.float64)
            obs["vision"]["cam_head"]["extrinsic_matrix"] = np.eye(4, dtype=np.float64)
            obs["vision"]["cam_head"]["affordance"] = {
                "target_label": "mug",
                "asset_id": "Rigid/mug/00001",
                "scale": 1.0,
                "gripper_types": ["sharpa_wave"],
                "object_bbox_xyxy_norm": [0.2, 0.2, 0.6, 0.6],
                "affordance_bbox_xyxy_norm": [0.3, 0.3, 0.5, 0.5],
                "keypoints": [{"u_norm": 0.4, "v_norm": 0.4, "score": 0.9}],
                "selected_grasp_2d": {"u_norm": 0.4, "v_norm": 0.4, "visible": True},
                "heatmap_uint8": np.full((16, 16), 128, dtype=np.uint8),
            }
            return obs

    env = _CombinedEnv(
        layout_file,
        body_dims={"waist_joint_state": 2, "lift_joint_state": 1},
        include_physx=True,
        include_tacmap=True,
        tacmap_hw=(8, 8),
    )
    dims = {
        "left_arm_joint_state": 7,
        "left_ee_joint_state": 22,
        "right_arm_joint_state": 7,
        "right_ee_joint_state": 22,
        "waist_joint_state": 2,
        "lift_joint_state": 1,
    }
    cfg = dict(
        env_cfg="g1d_office_sharpa_x_anything_wb",
        fps=30,
        record_depth=True,
        depth_cameras=["cam_head"],
        record_affordance_2d=True,
        affordance_2d_cameras=["cam_head"],
        affordance_2d_heatmap_hw=[16, 16],
        affordance_2d_top_k=4,
        record_tactile=True,
        revision=dict(commit="fedcba9", dirty=False),
    )
    with patch.dict(sys.modules, _fake_xpl_modules()):
        collect.record_episode(env, _make_plugin(dims, grasp_type="tripod_pinch"), tmp_path, cfg)

    hdf5_path = tmp_path / "episode_000007.hdf5"
    quality = json.loads((tmp_path / "episode_000007.json").read_text())
    assert quality["accepted"] is True
    assert quality["depth"]["cameras"] == ["cam_head"]
    assert quality["affordance_2d"]["cameras"] == ["cam_head"]
    assert set(quality["tactile"]) == {"physx_elastomer_force", "official_tacmap_depth"}

    with h5py.File(hdf5_path, "r") as f:
        assert f["vision/cam_head/depths"].attrs["encoding"] == "ffv1_mkv"
        decoded_depths = export.depth_video.read_hdf5_depth_uint16(f["vision/cam_head/depths"])
        assert decoded_depths.shape == (4, 32, 32)
        np.testing.assert_array_equal(decoded_depths, np.full((4, 32, 32), 850, dtype=np.uint16))
        assert f["affordance_2d/cam_head/heatmap_uint8"].shape == (4, 16, 16)
        assert f["tactile/physx_elastomer_force/force_world_n"].shape == (4, 10, 3)
        assert f["tactile/official_tacmap_depth/depth_m"].shape == (4, 10, 8, 8)

    chosen = [(hdf5_path, quality)]
    export.check_raw_episodes(chosen)
    readme = export.card("sharpa_61d_all", cfg, chosen, dict(episodes=1, frames=4, fps=30))
    assert "observation.depth.cam_high" in readme
    assert "raw HDF5 `vision/<cam>/depths`" in readme
    assert "2D affordance annotations" in readme
    assert "Tactile (stored independently in raw HDF5" in readme
