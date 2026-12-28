"""CPU unit tests for Sharpa official TacMap runtime integration and Sharpa SE defaults."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.observation_manager import tacmap_runtime as tr  # noqa: E402
from scripts.datagen import collect  # noqa: E402

LEFT_LINKS = [
    "left_thumb_elastomer",
    "left_index_elastomer",
    "left_middle_elastomer",
    "left_ring_elastomer",
    "left_pinky_elastomer",
]
RIGHT_LINKS = [
    "right_thumb_elastomer",
    "right_index_elastomer",
    "right_middle_elastomer",
    "right_ring_elastomer",
    "right_pinky_elastomer",
]


def _make_robot_manager(model_name="g1d_sharpa_wave_w01_se", links_pair=(RIGHT_LINKS, LEFT_LINKS)):
    right = SimpleNamespace(
        type="target",
        robot_name=model_name,
        gripper_name="right_ee",
        tactile_contact_links=list(links_pair[0]) if links_pair else None,
    )
    left = SimpleNamespace(
        type="target",
        robot_name=model_name,
        gripper_name="left_ee",
        tactile_contact_links=list(links_pair[1]) if links_pair else None,
    )
    return SimpleNamespace(num_envs=1, use_scene_cfg=[True, False], robot_list=[right, left])


def test_should_enable_tacmap_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("OFW_COLLECT_TACMAP", raising=False)
    se_rm = _make_robot_manager("g1d_sharpa_wave_w01_se")
    wave_rm = _make_robot_manager("g1d_sharpa_wave")
    dex1_rm = _make_robot_manager("g1d", links_pair=None)

    assert tr.should_enable_tacmap(se_rm, collect_tactile=True) is True
    assert tr.should_enable_tacmap(se_rm, collect_tactile=False) is False
    assert tr.should_enable_tacmap(wave_rm, collect_tactile=True) is False
    assert tr.should_enable_tacmap(dex1_rm, collect_tactile=True) is False

    monkeypatch.setenv("OFW_COLLECT_TACMAP", "0")
    assert tr.should_enable_tacmap(se_rm, collect_tactile=True) is False

    monkeypatch.setenv("OFW_COLLECT_TACMAP", "1")
    assert tr.should_enable_tacmap(wave_rm, collect_tactile=True) is True
    assert tr.should_enable_tacmap(dex1_rm, collect_tactile=True) is False


def test_ordered_elastomer_channels_sorted_by_gripper_name():
    rm = _make_robot_manager("g1d_sharpa_wave_w01_se")
    channels = tr.ordered_elastomer_channels(rm)
    assert [c["link_name"] for c in channels] == LEFT_LINKS + RIGHT_LINKS
    assert all(c["scene_name"] == "robot0" for c in channels)
    assert channels[0]["kind"] == "TH"
    assert channels[1]["kind"] == "4F"
    assert channels[5]["kind"] == "TH"
    assert channels[6]["kind"] == "4F"


def test_env_cfg_is_sharpa_se():
    assert collect._env_cfg_is_sharpa_se({"sim": {"robot": "g1d_office_sharpa_wave_w01_se"}}) is True
    assert collect._env_cfg_is_sharpa_se({"sim": {"robot": "g1d_blocks_studio_sharpa_wave_w01_se"}}) is True
    assert collect._env_cfg_is_sharpa_se({"sim": {"robot": "g1d_office_wuji_hand2_1"}}) is False
    assert collect._env_cfg_is_sharpa_se({"sim": {"robot": "g1d"}}) is False


def test_capture_zero_contact_short_circuit_and_recorder_compat():
    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def reshape(self, *shape):
            return _FakeTensor(self._arr.reshape(*shape))

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _FakeSensor:
        def __init__(self, val_m, val_u8):
            self.calls = 0
            self._val_m = val_m
            self._val_u8 = val_u8
            self.data = SimpleNamespace(output={"distance_along_normal": [_FakeTensor(val_u8)]})

        def update(self, _dt, force_recompute=True):
            self.calls += 1

        def metric_depth(self):
            return [_FakeTensor(self._val_m)]

    rm = _make_robot_manager("g1d_sharpa_wave_w01_se")
    rt = tr.SharpaTacmapRuntime.__new__(tr.SharpaTacmapRuntime)
    rt.channels = tr.ordered_elastomer_channels(rm)
    rt.link_names = [c["link_name"] for c in rt.channels]
    rt.force_all_rays = False
    rt.contact_eps_n = 0.0
    rt._zero_m = np.zeros((10, 240, 240), dtype=np.float32)
    rt._zero_u8 = np.zeros((10, 240, 240), dtype=np.uint8)
    sensors = []
    for i in range(10):
        dm = np.full((240, 240), 0.0005 if i == 1 else 0.0, dtype=np.float32)
        du = np.full((240, 240), 100 if i == 1 else 0, dtype=np.uint8)
        sensors.append(_FakeSensor(dm, du))
    rt._sensors_by_env = {0: sensors}

    left_f = np.zeros((5, 3), dtype=np.float32)
    left_f[1] = [0.0, 0.0, 1.5]  # Only left_index_elastomer is in contact
    right_f = np.zeros((5, 3), dtype=np.float32)
    obs = {
        0: {
            "tactile_contact": {
                "left_ee": {"link_names": LEFT_LINKS, "normal_force_world_N": left_f},
                "right_ee": {"link_names": RIGHT_LINKS, "normal_force_world_N": right_f},
            }
        }
    }
    rt.capture(obs, [0])

    # Only channel 1 (left_index_elastomer) should trigger raycasting
    assert [s.calls for s in sensors] == [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    tm = obs[0]["official_tacmap_depth"]
    assert tm["link_names"] == LEFT_LINKS + RIGHT_LINKS
    assert tm["depth_m"].shape == (10, 240, 240)
    assert tm["depth_m"].dtype == np.float32
    assert tm["depth_uint8"].shape == (10, 240, 240)
    assert tm["depth_uint8"].dtype == np.uint8
    assert float(tm["depth_m"][1].mean()) == pytest.approx(0.0005)
    assert int(tm["depth_uint8"][1].mean()) == 100
    assert float(tm["depth_m"][0].max()) == 0.0

    # End-to-end check with collect.TactileRecorder
    rec = collect.TactileRecorder()
    rec.record(obs[0])
    datasets, meta = rec.payload(expected_frames=1)
    assert set(datasets) == {"physx_elastomer_force", "official_tacmap_depth"}
    assert meta["official_tacmap_depth"]["force_conversion_prohibited"] is True
    assert datasets["physx_elastomer_force"]["force_world_n"].shape == (1, 10, 3)
    assert datasets["official_tacmap_depth"]["depth_m"].shape == (1, 10, 240, 240)


def test_obs_manager_initializes_and_captures_tacmap():
    class _FakeTacmapRuntime:
        def __init__(self, env, rm):
            self.reset_called = 0
            self.capture_called = 0

        def reset(self):
            self.reset_called += 1

        def capture(self, obs, env_idx_list):
            self.capture_called += 1
            for e in env_idx_list:
                obs[e]["official_tacmap_depth"] = {
                    "link_names": LEFT_LINKS + RIGHT_LINKS,
                    "depth_m": np.zeros((10, 240, 240), dtype=np.float32),
                    "depth_uint8": np.zeros((10, 240, 240), dtype=np.uint8),
                }

    fake_torch = ModuleType("torch")
    fake_torch.manual_seed = lambda *_a, **_k: None
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda *_a, **_k: None)
    stub_modules = {} if "torch" in sys.modules else {"torch": fake_torch}
    with patch.dict(sys.modules, stub_modules):
        from env.observation_manager.obs_manager import ObsManager

        rm = _make_robot_manager("g1d_sharpa_wave_w01_se")
        rm.get_gripper_force = lambda _r, _e: None
        rm.get_tactile_contact = lambda r, e: {
            i: {"link_names": r.tactile_contact_links, "normal_force_world_N": np.zeros((5, 3), dtype=np.float32)}
            for i in e
        }
        env = SimpleNamespace(robot_manager=rm, capture_manager=None, camera_manager=None)
        om = ObsManager(
            {"collect_freq": 30, "robot": {"joint_states": False, "world_ee_state": False}},
            num_envs=1,
            dt=1 / 30,
            task_name="t",
            description_cfg={},
        )
        with (
            patch.object(tr, "SharpaTacmapRuntime", _FakeTacmapRuntime),
            patch.object(om, "initialize_instruction", lambda: setattr(om, "instruction", [""])),
            patch.object(om.desc_manager, "reset", lambda: None),
            patch.object(om.desc_manager, "get_one_description", lambda: [""]),
        ):
            om.initialize(env)
            assert isinstance(om._tacmap_runtime, _FakeTacmapRuntime)
            out = om.get_obs(env_idx_list=[0], include_vision=False)
            assert om._tacmap_runtime.capture_called == 1
            assert "official_tacmap_depth" in out[0]
            assert "tactile_contact" in out[0]
            om.reset()
            assert om._tacmap_runtime.reset_called == 1
