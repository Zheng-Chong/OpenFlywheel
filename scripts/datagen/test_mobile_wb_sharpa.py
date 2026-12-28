"""CPU tests for 66D-state / 63D-action Sharpa W01 SE mobile wholebody datagen, export, audit, replay & drive."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import (  # noqa: E402
    audit,
    collect,
    dexhand_policy,
    export,
    motion,
    pick_anything_layouts as pal,
    pour_beans_plus_layouts as plus,
    replay,
    twitch,
)
from scripts.dexhands import x_anything_sharpa as xas  # noqa: E402

SHARPA_LEFT_JOINTS = [f"left_sharpa_j{i}" for i in range(22)]
SHARPA_RIGHT_JOINTS = [f"right_sharpa_j{i}" for i in range(22)]
MOBILE_STATE_KEYS = [
    *export.STANDARD_STATE_KEYS,
    "waist_joint_state",
    "lift_joint_state",
    "base_velocity",
    "base_pose",
]
MOBILE_ACTION_KEYS = [
    *export.STANDARD_STATE_KEYS,
    "waist_joint_state",
    "lift_joint_state",
    "base_velocity",
]


class _Tensor(np.ndarray):
    def cpu(self):
        return np.asarray(self)


def _fake_encode_image_bit(rgb):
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


def _w01_se_arm(side):
    body_dims = {"waist_joint_state": 2, "lift_joint_state": 1, "base_velocity": 2} if side == "left" else {}
    return SimpleNamespace(
        type="target",
        robot_type="arm",
        asset_name="g1d_sharpa_wave_w01_se",
        robot_name="g1d_sharpa_wave_w01_se",
        arm_name=f"{side}_arm",
        gripper_name=f"{side}_ee",
        ee_type="dexhand",
        finger_coupling=None,
        mobile=True,
        default_root_pos=[0.0, -0.73, 0.1115],
        gripper_joints_name=SHARPA_LEFT_JOINTS if side == "left" else SHARPA_RIGHT_JOINTS,
        arm_joints_name=[f"{side}_arm_j{i}" for i in range(7)],
        ee_link_name=f"{side}_hand",
        arm_joint_indices=range(7),
        body_dims=body_dims,
    )


class _FakeMobileSharpaEnv:
    def __init__(self, layout_file, *, mobile_base_states=True):
        robots = [_w01_se_arm("right"), _w01_se_arm("left")]
        self.num_envs, self.task_name, self.config_name, self.dt, self.eval_seed = (
            1,
            "g1d_pick_anything",
            "g1d",
            1 / 240,
            77,
        )
        self.current_env_seed_map = {0: 3}
        self.success, self.end_flag, self.task_success = [True], [False], [True]
        self.end_on_success, self.step_lim, self.t = True, 200, 0
        self.base_pose = np.zeros(3, dtype=np.float64)
        self.base_vel = np.zeros(2, dtype=np.float64)
        self.actions = []
        self.robot_manager = SimpleNamespace(
            robot_list=robots,
            robot_key=[_articulation(r.arm_name.split("_")[0]) for r in robots],
            process_name=lambda n: n + "_joint_state",
            get_body_state=lambda robot, env_idx_list=None: {
                0: {
                    "waist_joint_state": [0.0, 0.01 * self.t],
                    "lift_joint_state": [0.05 + 0.002 * self.t],
                    "base_velocity": self.base_vel.tolist(),
                    "base_pose": self.base_pose.tolist(),
                }
            },
        )
        self.obs_manager = SimpleNamespace(
            robot_cfg={"body_states": True, "mobile_base_states": bool(mobile_base_states)}
        )
        self.scene_manager = SimpleNamespace(env_origins=np.zeros((1, 3)))
        layout = {
            "Rigid": {"mug": [{"label": "target", "default_pos": [0.1, -0.35, 0.72], "default_ori": [1, 0, 0, 0]}]}
        }
        self.seed_manager = SimpleNamespace(
            seed_info={3: {"scene_layout": str(layout_file)}}, get_seed_scene_info=lambda _: layout
        )

    def get_obs(self):
        t = float(self.t)
        state = {
            "left_arm_joint_state": np.full(7, 0.01 * t, dtype=np.float32),
            "left_ee_joint_state": np.linspace(0.0, 0.21, 22, dtype=np.float32) + 0.01 * t,
            "right_arm_joint_state": np.full(7, -0.01 * t, dtype=np.float32),
            "right_ee_joint_state": np.linspace(0.1, 0.31, 22, dtype=np.float32) + 0.01 * t,
            "waist_joint_state": np.array([0.0, 0.01 * t], dtype=np.float32),
            "lift_joint_state": np.array([0.05 + 0.002 * t], dtype=np.float32),
            "base_velocity": self.base_vel.astype(np.float32),
            "base_pose": self.base_pose.astype(np.float32),
        }
        vision = {
            "cam_head": {"color": np.full((32, 32, 3), 50 + 10 * self.t, dtype=np.uint8)},
            "cam_head_right": {"color": np.full((32, 32, 3), 100 + 10 * self.t, dtype=np.uint8)},
        }
        return dict(state=state, vision=vision, instruction="pick up the mug")

    def take_action(self, action):
        self.actions.append(action)
        vx, vyaw = [float(v) for v in action.get("base_velocity", (0.0, 0.0))]
        dt = 1.0 / 30.0
        yaw = float(self.base_pose[2])
        self.base_pose[0] += vx * math.cos(yaw) * dt
        self.base_pose[1] += vx * math.sin(yaw) * dt
        self.base_pose[2] += vyaw * dt
        self.base_vel = np.array([vx, vyaw], dtype=np.float64)
        self.t += 1


def test_mobile_wb_env_cfgs_and_dexhand_policy():
    for name, cfg_name in (("g1d_blocks_studio_sharpa_w01_se_mobile_wb", "g1d_blocks_studio"),):
        doc = yaml.safe_load((ROOT / "env_cfg" / f"{name}.yml").read_text())
        assert doc["config_name"] == cfg_name
        rcfg = doc["observation"]["robot"]
        assert rcfg["body_states"] is True
        assert rcfg["mobile_base_states"] is True
        assert dexhand_policy.detect_hand(name) == "sharpa_wave"
        for task, plg in (
            ("g1d_pick_anything", "g1d_pick_anything_sharpa_wave"),
            ("g1d_place_anything", "g1d_place_anything_sharpa_wave"),
            ("g1d_put_anything_in", "g1d_put_anything_in_sharpa_wave"),
        ):
            dec = dexhand_policy.evaluate(task, plg, name)
            assert dec.ok and dec.status == "optimized" and not dec.warnings


def test_collect_export_audit_replay_66d_state_63d_action(tmp_path):
    h5py = pytest.importorskip("h5py")

    layout_file = tmp_path / "g1d_pick_anything_3.json"
    layout_file.write_text(json.dumps({"Rigid": {}}))
    env = _FakeMobileSharpaEnv(layout_file, mobile_base_states=True)
    assert collect.state_keys(env) == MOBILE_STATE_KEYS
    assert collect.action_keys(env) == MOBILE_ACTION_KEYS

    # Ensure fixed-base env cfg stays 61D / 61D (strict backward compatibility)
    fixed_env = _FakeMobileSharpaEnv(layout_file, mobile_base_states=False)
    assert collect.state_keys(fixed_env) == MOBILE_STATE_KEYS[:-2]
    assert collect.action_keys(fixed_env) == MOBILE_STATE_KEYS[:-2]

    class _DummyEp:
        def __init__(self, e):
            self.e = e
            self.reject = None

        def actions(self):
            for i in range(6):
                yield {
                    "left_arm_joint_state": np.full(7, 0.01 * i, dtype=np.float32),
                    "left_ee_joint_state": np.linspace(0.0, 0.21, 22, dtype=np.float32) + 0.01 * i,
                    "right_arm_joint_state": np.full(7, -0.01 * i, dtype=np.float32),
                    "right_ee_joint_state": np.linspace(0.1, 0.31, 22, dtype=np.float32) + 0.01 * i,
                    "waist_joint_state": np.array([0.0, 0.01 * i], dtype=np.float32),
                    "lift_joint_state": np.array([0.05 + 0.002 * i], dtype=np.float32),
                    "base_velocity": np.array([0.20 if i < 4 else 0.0, 0.15 if i < 3 else 0.0], dtype=np.float32),
                }

        def step(self):
            return True

        def privileged(self):
            return {"flag": np.ones(6, dtype=np.float32)}

        def summary(self):
            return {"final": True, "grasp_type": "power_cylindrical"}

    plugin = SimpleNamespace(
        __name__="fake_mobile_plugin",
        TASK="g1d_pick_anything",
        ACCEPTANCE="mobile_v1",
        STEP_LIM=100,
        TAIL=2,
        HOLD=4,
        RECORD_TO_END=True,
        Episode=_DummyEp,
        audit=lambda priv, qual: {"ok": True},
    )

    fake_proc = ModuleType("XPolicyLab.utils.process_data")
    fake_proc.encode_image_bit = _fake_encode_image_bit
    fake_proc.decode_image_bit = _fake_decode_image_bit
    fake_utils = ModuleType("XPolicyLab.utils")
    fake_utils.process_data = fake_proc
    fake_xpl = ModuleType("XPolicyLab")
    fake_xpl.utils = fake_utils

    out_dir = tmp_path / "raw" / "seed77"
    out_dir.mkdir(parents=True)
    cfg = {
        "env_cfg": "g1d_office_sharpa_w01_se_x_anything_mobile_wb",
        "plugin": "fake_mobile_plugin",
        "fps": 30,
        "output": str(out_dir),
        "early_abort": False,
        "trajectory": True,
    }
    with patch.dict(
        sys.modules,
        {"XPolicyLab": fake_xpl, "XPolicyLab.utils": fake_utils, "XPolicyLab.utils.process_data": fake_proc},
    ):
        collect.record_episode(env, plugin, out_dir, cfg)

    h5_path = out_dir / "episode_000003.hdf5"
    q_path = out_dir / "episode_000003.json"
    assert h5_path.is_file() and q_path.is_file()
    quality = json.loads(q_path.read_text())
    assert quality["accepted"] is True
    assert quality["state_keys"] == MOBILE_STATE_KEYS
    assert quality["action_keys"] == MOBILE_ACTION_KEYS
    assert sum(quality["state_dims"].values()) == 66
    assert sum(quality["action_dims"].values()) == 63
    assert quality["motion"]["violations"] == []
    assert quality["motion"]["body"]["base_velocity"]["cmd_vx_max"] == pytest.approx(0.20, abs=1e-4)
    assert quality["motion"]["body"]["base_pose"]["travel_xy_m"] > 0.01

    with h5py.File(h5_path, "r") as f:
        assert "state/base_poses" in f and f["state/base_poses"].shape == (8, 3)
        assert "state/base_velocitys" in f and f["state/base_velocitys"].shape == (8, 2)
        assert "action/base_velocitys" in f and f["action/base_velocitys"].shape == (8, 2)
        assert "action/base_poses" not in f

    # Export schema & card check
    schema = export.lerobot_feature_schema(quality)
    assert schema["observation.state"]["shape"] == (66,)
    assert schema["action"]["shape"] == (63,)
    assert schema["observation.state"]["names"][0][-5:] == ["base_vx", "base_vyaw", "base_x", "base_y", "base_yaw"]
    assert schema["action"]["names"][0][-2:] == ["base_vx", "base_vyaw"]

    # Twitch arm slice resolution on asymmetric 66D state / 63D action meta/info.json
    slices = twitch.resolve_lerobot_arm_slices({"features": schema}, 66)
    assert slices == {"left_arm_joint_state": slice(0, 7), "right_arm_joint_state": slice(29, 36)}

    # Audit check
    metrics, violations = audit.check_episode(h5_path, quality, plugin)
    assert metrics["ok"] is True
    assert violations == []
    assert metrics["motion_base_travel_xy_m"] > 0.01

    # Replay check
    replay_env = _FakeMobileSharpaEnv(layout_file, mobile_base_states=True)
    with patch("importlib.import_module", return_value=plugin):
        rep = replay.replay_episode(replay_env, h5_path, quality)
    assert rep["accepted"] is True
    assert max(rep["max_state_deviation"].values()) < 1e-5
    assert "base_pose" in rep["max_state_deviation"]
    assert "base_velocity" in rep["max_state_deviation"]

    # Card check
    readme = export.card(
        "test_mobile_sharpa",
        {"revision": {"commit": "deadbeef", "dirty": False}},
        [(h5_path, quality)],
        {"episodes": 1, "frames": 8, "fps": 30},
    )
    assert "`observation.state` (66) / `action` (63)" in readme
    assert "W01 SE" in readme


def test_patch_converter_asymmetric_66d_63d(tmp_path):
    """Verify export.patch_converter creates asymmetric 66D state / 63D action features and converts frames cleanly."""
    created_features = {}
    recorded_frames = []

    class _FakeDataset:
        def add_frame(self, frame):
            recorded_frames.append(frame)

        def save_episode(self):
            pass

    class _FakeLR:
        @staticmethod
        def create(**kwargs):
            created_features.update(kwargs["features"])
            return _FakeDataset()

    def _concat(parts, group):
        return np.concatenate([arr for _, arr in parts], axis=1)

    conv = SimpleNamespace(
        CAMERA_CANDIDATES={},
        DEFAULT_IMAGE_HEIGHT=32,
        DEFAULT_IMAGE_WIDTH=32,
        DEFAULT_DATASET_CONFIG=SimpleNamespace(
            use_videos=True,
            tolerance_s=1e-4,
            image_writer_processes=0,
            image_writer_threads=1,
            streaming_encoding=False,
            video_backend="pyav",
            vcodec="libsvtav1",
        ),
        HF_LEROBOT_HOME=str(tmp_path),
        LeRobotDataset=_FakeLR,
        _dims_from_robot_action_info=lambda info: [29, 29],
        _build_motor_names_from_dims=lambda dims: (
            [f"left_joint_{i}" for i in range(dims[0])] + [f"right_joint_{i}" for i in range(dims[1])]
        ),
        _get_nested=lambda data, group, key: data[group][key],
        _concat_state_parts=_concat,
        _extract_qpos=lambda data: None,
        _extract_action=lambda data: None,
        _choose_instruction=lambda data: "pick up the bottle",
        _find_camera_array=lambda data, cam, h, w: np.zeros((4, h, w, 3), dtype=np.uint8),
        load=lambda path, **kw: {
            "state": {
                "left_arm_joint_states": np.zeros((4, 7), dtype=np.float32),
                "left_ee_joint_states": np.zeros((4, 22), dtype=np.float32),
                "right_arm_joint_states": np.zeros((4, 7), dtype=np.float32),
                "right_ee_joint_states": np.zeros((4, 22), dtype=np.float32),
                "waist_joint_states": np.zeros((4, 2), dtype=np.float32),
                "lift_joint_states": np.zeros((4, 1), dtype=np.float32),
                "base_velocitys": np.full((4, 2), 0.1, dtype=np.float32),
                "base_poses": np.full((4, 3), 0.2, dtype=np.float32),
            },
            "action": {
                "left_arm_joint_states": np.zeros((4, 7), dtype=np.float32),
                "left_ee_joint_states": np.zeros((4, 22), dtype=np.float32),
                "right_arm_joint_states": np.zeros((4, 7), dtype=np.float32),
                "right_ee_joint_states": np.zeros((4, 22), dtype=np.float32),
                "waist_joint_states": np.zeros((4, 2), dtype=np.float32),
                "lift_joint_states": np.zeros((4, 1), dtype=np.float32),
                "base_velocitys": np.full((4, 2), 0.15, dtype=np.float32),
            },
        },
        create_empty_dataset=None,
        convert_one=None,
    )

    export.patch_converter(
        conv,
        cameras=["cam_head", "cam_head_right"],
        state_keys=MOBILE_STATE_KEYS,
        action_keys=MOBILE_ACTION_KEYS,
    )
    target_dims = conv._dims_from_robot_action_info({})
    assert sum(target_dims) == 66
    motors = conv._build_motor_names_from_dims(target_dims)
    assert len(motors) == 66
    ds = conv.create_empty_dataset("demo", "unified_robot", motors, 30)
    assert created_features["observation.state"]["shape"] == (66,)
    assert created_features["action"]["shape"] == (63,)
    assert created_features["observation.state"]["names"][0][-3:] == ["base_x", "base_y", "base_yaw"]
    assert created_features["action"]["names"][0][-2:] == ["base_vx", "base_vyaw"]

    conv.convert_one(tmp_path / "ep.hdf5", ds, "RoboDojo", "v1.0", target_dims, target_dims, 32, 32)
    assert len(recorded_frames) == 4
    assert recorded_frames[0]["observation.state"].shape == (66,)
    assert recorded_frames[0]["action"].shape == (63,)


def test_mobile_base_layout_transform_and_random_stop_zone():
    """Verify exact rigid-transform inverse math, office clearance, and non-fixed randomized stop zone."""
    rng = random.Random(20261210)
    stops_x, stops_y, stops_yaw = [], [], []
    pivot = np.array([plus.ROBOT_ROOT[0], plus.ROBOT_ROOT[1], 0.0], dtype=float)

    for i in range(40):
        config = "g1d" if i < 20 else "g1d_shenzhen_lab"
        tgt_desk = [rng.uniform(-0.22, 0.22), rng.uniform(-0.48, -0.26)]
        rec_desk = [rng.uniform(-0.08, 0.08), rng.uniform(-0.44, -0.30)]
        focus = [0.5 * (tgt_desk[0] + rec_desk[0]), 0.5 * (tgt_desk[1] + rec_desk[1])]
        base, info = pal.draw_mobile_base(rng, config, focus, obj_points_xy=[tgt_desk, rec_desk])

        sx, sy, syaw_deg = info["start_desk"]
        tx, ty, tyaw_deg = info["stop_desk"]
        sbx, sby, sbyaw = info["stop_base"]
        stops_x.append(tx)
        stops_y.append(ty)
        stops_yaw.append(tyaw_deg)

        # Office obstacle clearance (side_table front y=-1.57 -> robot center >= -1.18; desk_east x=0.575 -> x <= 0.18)
        if config == "g1d":
            assert -0.45 <= sy <= -0.20
            assert -0.38 <= sx <= 0.18
            assert -0.14 <= tx <= 0.12
        else:
            assert -0.85 <= sy <= -0.25

        # Apply plus.transform to a synthetic layout and verify robot at stop_base sees exact desk-relative target!
        layout = {
            "Room": {"default_pos": [0.0, 0.0, 0.0], "default_ori": [1.0, 0.0, 0.0, 0.0]},
            "Rigid": {
                "obj": [
                    {"label": "target", "default_pos": [tgt_desk[0], tgt_desk[1], 0.75], "default_ori": [1, 0, 0, 0]},
                ]
            },
        }
        plus.transform(layout, base)
        tgt_world = np.asarray(layout["Rigid"]["obj"][0]["default_pos"][:2], dtype=float)

        # Robot moved from [0, -0.73] to stop_base = (sbx, sby, sbyaw)
        base_world_xy = np.array([pivot[0] - sby, pivot[1] + sbx], dtype=float)
        local_xy = xas.world_to_robot_desk_xy(tgt_world, base_world_xy, sbyaw, ref_root_y=pivot[1])

        # Expected: target in stop_desk's frame
        d_expected = np.array([tgt_desk[0] - tx, tgt_desk[1] - (pivot[1] + ty)], dtype=float)
        r_inv = Rotation.from_euler("z", -math.radians(tyaw_deg)).as_matrix()[:2, :2]
        exp_local = r_inv @ d_expected + np.array([0.0, pivot[1]])
        np.testing.assert_allclose(local_xy, exp_local, atol=1e-3)

    # Confirm stopping zone is genuinely varied (not a fixed point!)
    assert max(stops_x) - min(stops_x) > 0.14
    assert max(stops_y) - min(stops_y) > 0.05
    assert max(stops_yaw) - min(stops_yaw) > 10.0


def test_phase0_closed_loop_drive_with_sysid_delay():
    """Verify drive_session_to_base_pose converges accurately under G1-D SysID delay & acceleration limits."""
    from env.robot_manager.robot_class.g1d_sysid import G1D_BODY_SYSID, AxisResponseSim

    class _FakeDriveSession:
        def __init__(self):
            self.pose = np.zeros(3, dtype=float)
            self.vel = np.zeros(2, dtype=float)
            self.lin = AxisResponseSim(G1D_BODY_SYSID.linear)
            self.ang = AxisResponseSim(G1D_BODY_SYSID.angular)
            self.cmds = []

        def read_base_pose(self):
            return float(self.pose[0]), float(self.pose[1]), float(self.pose[2])

        def read_base_velocity(self):
            return float(self.vel[0]), float(self.vel[1])

        def emit(self, base_vel=(0.0, 0.0)):
            vx_c, vw_c = float(base_vel[0]), float(base_vel[1])
            self.cmds.append((vx_c, vw_c))
            dt = 1.0 / 30.0
            vx = self.lin.step(vx_c, dt)
            vw = self.ang.step(vw_c, dt)
            yaw_mid = self.pose[2] + 0.5 * vw * dt
            self.pose[0] += vx * math.cos(yaw_mid) * dt
            self.pose[1] += vx * math.sin(yaw_mid) * dt
            self.pose[2] += vw * dt
            self.vel = np.array([vx, vw], dtype=float)
            yield {"base_velocity": [vx_c, vw_c]}

    for target in (
        (0.55, 0.0, 0.0),
        (0.62, 0.28, math.radians(-18.0)),
        (0.45, -0.32, math.radians(22.0)),
        (0.80, 0.15, math.radians(10.0)),
    ):
        sess = _FakeDriveSession()
        gen = xas.drive_session_to_base_pose(sess, *target)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            diag = stop.value
        assert diag["pos_err_m"] < 0.035, (target, diag)
        assert diag["yaw_err_deg"] < 3.0, (target, diag)
        assert abs(sess.vel[0]) < 0.01 and abs(sess.vel[1]) < 0.02
        # Strictly within real G1-D AgvClient limits
        assert max(abs(c[0]) for c in sess.cmds) <= motion.REAL_BASE_VX_MAX
        assert max(abs(c[1]) for c in sess.cmds) <= motion.REAL_BASE_VYAW_MAX


def test_phase0_drive_concurrent_lift_clearance_gate():
    """Verify Phase-0 drive raises lift/uprights waist concurrently and holds outside clear_dist_m until clear."""
    from env.robot_manager.robot_class.g1d_sysid import G1D_BODY_SYSID, AxisResponseSim

    class _FakeWholeBodyDriveSession:
        def __init__(self, init_lift=0.02, init_pitch=0.20):
            self.pose = np.zeros(3, dtype=float)
            self.vel = np.zeros(2, dtype=float)
            self.cur_lift = np.array([init_lift], dtype=float)
            self.cur_waist = np.array([0.0, init_pitch], dtype=float)
            self.lin = AxisResponseSim(G1D_BODY_SYSID.linear)
            self.ang = AxisResponseSim(G1D_BODY_SYSID.angular)
            self.trace = []

        def read_base_pose(self):
            return float(self.pose[0]), float(self.pose[1]), float(self.pose[2])

        def read_base_velocity(self):
            return float(self.vel[0]), float(self.vel[1])

        def read_body_posture(self):
            return self.cur_waist.copy(), float(self.cur_lift[0])

        def emit(self, base_vel=(0.0, 0.0), lift=None, waist=None):
            if lift is not None:
                dl = float(np.asarray(lift).reshape(-1)[0]) - float(self.cur_lift[0])
                assert abs(dl) <= 0.075 / 30.0 + 1e-6, f"lift step {dl} exceeds LIFT_VMAX/FPS"
                self.cur_lift = np.asarray(lift, dtype=float).reshape(1).copy()
            if waist is not None:
                dw = np.asarray(waist, dtype=float).reshape(2) - self.cur_waist
                assert float(np.max(np.abs(dw))) <= 0.35 / 30.0 + 1e-6, f"waist step {dw} exceeds WAIST_VMAX/FPS"
                self.cur_waist = np.asarray(waist, dtype=float).reshape(2).copy()
            vx_c, vw_c = float(base_vel[0]), float(base_vel[1])
            dt = 1.0 / 30.0
            vx = self.lin.step(vx_c, dt)
            vw = self.ang.step(vw_c, dt)
            yaw_mid = self.pose[2] + 0.5 * vw * dt
            self.pose[0] += vx * math.cos(yaw_mid) * dt
            self.pose[1] += vx * math.sin(yaw_mid) * dt
            self.pose[2] += vw * dt
            self.vel = np.array([vx, vw], dtype=float)
            self.trace.append(
                (float(self.pose[0]), float(self.pose[1]), float(self.cur_lift[0]), float(self.cur_waist[1]), vx_c)
            )
            yield {"base_velocity": [vx_c, vw_c]}

    # Short drive (0.30 m < clear_dist_m=0.52) with low initial lift (0.02 m) requiring high clearance (0.34 m)
    sess = _FakeWholeBodyDriveSession(init_lift=0.02, init_pitch=0.20)
    gen = xas.drive_session_to_base_pose(
        sess, 0.30, 0.0, 0.0, drive_lift=0.34, drive_waist=[0.0, 0.0], clear_dist_m=0.52
    )
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        diag = stop.value
    assert diag["pos_err_m"] < 0.035, diag
    assert diag["yaw_err_deg"] < 3.0, diag
    assert float(sess.cur_lift[0]) >= 0.335
    assert abs(float(sess.cur_waist[1])) < 0.01
    # Must NOT command forward vx while lift is still below clearance (0.32 m)
    premature = [t for t in sess.trace if t[4] > 1e-4 and t[2] < 0.319]
    assert not premature, f"base drove forward before lift cleared: {premature[:3]}"


def test_predict_shoulder_base_transform_with_base_yaw():
    """Verify predict_shoulder_base_transform pitches torso along rotated robot forward axis when base_yaw != 0."""
    from scripts.g1d import affordance_dexhand as ad

    for byaw_deg in (-25.0, 0.0, 28.0):
        byaw = math.radians(byaw_deg)
        base_xy = np.array([0.15, -0.55], dtype=float)
        base0 = np.eye(4, dtype=float)
        base0[:3, :3] = Rotation.from_euler("z", byaw).as_matrix()
        # Shoulder starts directly above waist pivot + 0.35 m Z
        base0[:3, 3] = np.array([base_xy[0], base_xy[1], 1.10], dtype=float)
        out = ad.predict_shoulder_base_transform(
            base0,
            lift_now=0.10,
            waist_now=[0.0, 0.0],
            lift_target=0.20,
            waist_target=[0.0, 0.30],
            waist_pivot_z_offset=0.35,
            base_yaw=byaw,
            waist_pivot_xy=base_xy,
        )
        # Leaning forward +0.30 rad about -robot_right moves shoulder +0.35*sin(0.30) along [-sin(byaw), cos(byaw)]
        disp_xy = out[:2, 3] - base0[:2, 3]
        fwd_xy = np.array([-math.sin(byaw), math.cos(byaw)], dtype=float)
        expected_xy = 0.35 * math.sin(0.30) * fwd_xy
        np.testing.assert_allclose(disp_xy, expected_xy, atol=1e-6)
        expected_z = 1.10 - 0.35 * (1.0 - math.cos(0.30)) + 0.10
        assert out[2, 3] == pytest.approx(expected_z, abs=1e-6)


def test_plan_grasps_yaw_jitter_and_power_spherical_deprioritization():
    """Verify yaw_jitter expands non-continuous tripod_pinch candidates and power_spherical is strongly penalized."""
    from scripts.g1d import affordance_dexhand as ad
    from scripts.objects import affordance_dexhand as dex_aff

    kin = dex_aff.get_sharpa_kinematics()
    q_pre_p, q_tgt_p = dex_aff.tripod_pinch_qpos(0.04, kin)
    q_pre_c, q_tgt_c = dex_aff.power_cylindrical_qpos(0.03, kin)

    # Build minimal affordance dict with tripod_pinch, power_spherical, and power_cylindrical
    aff = {
        "scale_ref": 1.0,
        "symmetry": {"z_axis": "none"},
        "grasps": {
            "sharpa_wave": [
                {
                    "id": "sw_tp0",
                    "grasp_type": "tripod_pinch",
                    "hand_side": "left",
                    "part_tag": "body_top",
                    "position": [0.0, 0.0, 0.05],
                    "quaternion_wxyz": [0.7071, 0.0, 0.7071, 0.0],
                    "wrist_position": [0.0, 0.0, 0.20],
                    "wrist_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "width": 0.04,
                    "preshape_qpos": q_pre_p.tolist(),
                    "target_qpos": q_tgt_p.tolist(),
                    "verified": True,
                    "sim_score": 0.75,
                },
                {
                    "id": "sw_ps0",
                    "grasp_type": "power_spherical",
                    "hand_side": "left",
                    "part_tag": "body",
                    "position": [0.0, 0.0, 0.05],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "wrist_position": [-0.12, 0.0, 0.08],
                    "wrist_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "width": 0.06,
                    "preshape_qpos": q_pre_c.tolist(),
                    "target_qpos": q_tgt_c.tolist(),
                    "verified": True,
                    "sim_score": 0.95,
                },
                {
                    "id": "sw_pc0",
                    "grasp_type": "power_cylindrical",
                    "hand_side": "left",
                    "part_tag": "body",
                    "position": [0.0, 0.0, 0.05],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "wrist_position": [-0.12, 0.0, 0.08],
                    "wrist_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "width": 0.06,
                    "preshape_qpos": q_pre_c.tolist(),
                    "target_qpos": q_tgt_c.tolist(),
                    "verified": True,
                    "sim_score": 0.72,
                },
            ]
        },
    }
    planner = ad.DexHandAffordancePlanner(kin=kin)
    cands_no_j = planner.plan_grasps(
        aff, [0.0, -0.35, 0.80], [1, 0, 0, 0], hand_side="left", allow_yaw_jitter=False, top_k=20
    )
    cands_j = planner.plan_grasps(
        aff, [0.0, -0.35, 0.80], [1, 0, 0, 0], hand_side="left", allow_yaw_jitter=True, top_k=20
    )
    tp_no_j = [c for c in cands_no_j if c.grasp_type == "tripod_pinch"]
    tp_j = [c for c in cands_j if c.grasp_type == "tripod_pinch"]
    assert len(tp_no_j) == 2
    assert len(tp_j) == 6
    # Even though power_spherical has sim_score=0.95 vs 0.72/0.75, it must rank strictly LAST
    assert cands_no_j[-1].grasp_type == "power_spherical"
    assert cands_no_j[0].grasp_type != "power_spherical"


def _make_urdf_reach_stub(side: str, base_T: np.ndarray | None = None):
    from scripts.g1d import scripted_demo as sd

    urdf = ROOT / "real2sim" / "robot" / "g1d_sharpa_wave_w01_se" / "robot.urdf"
    jnames = [
        f"{side}_{j}_joint"
        for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    ]
    chain = sd.urdf_chain(str(urdf), f"{side}_hand_flange", jnames, {})

    class _ReachStub:
        def __init__(self):
            self.chain = chain
            self.base = np.eye(4, dtype=np.float64) if base_T is None else np.asarray(base_T, dtype=np.float64).copy()

        def fk(self, q, axes=None):
            t = np.eye(4, dtype=np.float64)
            for origin, axis, v in self.chain:
                t = t @ origin
                if axis is not None:
                    angle = float(q[v]) if isinstance(v, int) else float(v)
                    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                    m = np.eye(4, dtype=np.float64)
                    m[:3, :3] += math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
                    if axes is not None and isinstance(v, int):
                        axes.append((t[:3, 3].copy(), t[:3, :3] @ axis))
                    t = t @ m
            return t

    return _ReachStub()


def test_arm_torso_self_collision_guard_on_g1d_urdf():
    """Verify exact URDF arm-torso self-collision & cross-body guard accepts normal reaches and blocks chest clashes."""
    from scripts.g1d import affordance_dexhand as ad

    for side in ("left", "right"):
        s = 1.0 if side == "left" else -1.0
        reach = _make_urdf_reach_stub(side)
        for q_ok in (
            [0.80, s * 0.65, s * 0.70, -0.30, 0.0, 0.0, 0.0],  # init_joint_pos
            [0.25, s * 0.75, s * 0.65, -0.80, 0.0, 0.0, 0.0],  # wide2 ready
            [-0.40, s * 0.15, s * 0.10, -0.70, 0.0, 0.0, 0.0],  # normal forward
            [-0.55, s * 0.05, -s * 0.25, -0.55, 0.0, 0.0, 0.0],  # normal near-center
        ):
            ok, clr, reason = ad.check_arm_torso_self_collision(reach, np.array(q_ok), side)
            assert ok, f"{side} expected clear for {q_ok}, got clr={clr:.4f} reason={reason}"
        for q_bad in (
            [-0.45, -s * 0.15, -s * 0.50, -0.70, 0.0, 0.0, 0.0],  # elbow/forearm into chest side
            [-0.30, -s * 0.35, -s * 0.70, -0.90, 0.0, 0.0, 0.0],  # severe cross-body chest clash
            [0.10, -s * 0.25, 0.0, -1.00, 0.0, 0.0, 0.0],  # elbow tucked into torso
        ):
            ok, clr, reason = ad.check_arm_torso_self_collision(reach, np.array(q_bad), side)
            assert not ok, f"{side} expected collision reject for {q_bad}, got clr={clr:.4f} reason={reason}"


def test_arm_environment_clearance_tabletop_and_obstacles():
    """Verify elbow/forearm/wrist world-frame tabletop and distractor AABB clearance guard."""
    from scripts.g1d import affordance_dexhand as ad

    # Place torso_link facing world +Y at (0, -0.68, 0.85)
    base_T = np.eye(4, dtype=np.float64)
    base_T[:3, :3] = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    base_T[:3, 3] = [0.0, -0.68, 0.85]
    reach = _make_urdf_reach_stub("left", base_T)
    q_norm = np.array([-0.40, 0.15, 0.10, -0.70, 0.0, 0.0, 0.0])

    # Clear above low table (0.715 m) with distant obstacle
    ok_clear, _, _ = ad.check_arm_environment_clearance(
        reach,
        q_norm,
        table_z=0.715,
        obstacles=[{"label": "d0", "min": [0.30, -0.30, 0.72], "max": [0.40, -0.20, 0.82]}],
    )
    assert ok_clear

    # High table (0.92 m) hits elbow (~0.935 m < 0.92 + 0.056)
    ok_tbl, _, reason_tbl = ad.check_arm_environment_clearance(reach, q_norm, table_z=0.92)
    assert not ok_tbl and "table" in reason_tbl

    # Obstacle right on the forearm path must reject
    axes: list = []
    reach.fk(q_norm, axes)
    el_w = base_T[:3, :3] @ axes[3][0] + base_T[:3, 3]
    wr_w = base_T[:3, :3] @ axes[4][0] + base_T[:3, 3]
    mid_w = 0.5 * (el_w + wr_w)
    obs_hit = [{"label": "distractor_0", "min": (mid_w - 0.03).tolist(), "max": (mid_w + 0.03).tolist()}]
    ok_obs, _, reason_obs = ad.check_arm_environment_clearance(reach, q_norm, table_z=0.715, obstacles=obs_hit)
    assert not ok_obs and "arm_obstacle" in reason_obs


def test_wholebody_desk_clearance_and_posture_clamping():
    """Verify torso-to-desk and torso-to-front-object clearance detection and posture clamping."""
    from scripts.g1d import affordance_dexhand as ad

    # Normal grasp postures where torso clears tabletop (z_w > table_z + 1.5 cm) must NOT be falsely clamped
    for tz_ok, l_ok, wp_ok in ((0.78, 0.02, 0.55), (0.87, 0.12, 0.45)):
        ok_n, _, reason_n = ad.check_wholebody_desk_clearance(
            base_xy=[0.0, -0.73], base_yaw=0.0, lift=l_ok, waist=[0.0, wp_ok], table_z=tz_ok, desk_front_fwd_m=0.15
        )
        assert ok_n, f"False clamp on valid posture tz={tz_ok} lift={l_ok} wp={wp_ok}: {reason_n}"

    # Aggressive pitch on a high desk (0.90 m) at lift=0.0 brings chest/belly past desk_front_fwd_m=0.15
    ok_bad, _, reason = ad.check_wholebody_desk_clearance(
        base_xy=[0.0, -0.73], base_yaw=0.0, lift=0.0, waist=[0.0, 0.65], table_z=0.90, desk_front_fwd_m=0.15
    )
    assert not ok_bad and reason == "torso_desk_edge"

    raw_posture = ad.WholeBodyPosture(
        waist_grasp=np.array([0.0, 0.65]),
        lift_grasp=np.array([0.0]),
        waist_lift=np.array([0.0, 0.65]),
        lift_up=np.array([0.12]),
        use_column_lift=True,
    )
    clamped = ad.clamp_posture_for_desk_clearance(
        raw_posture, base_xy=[0.0, -0.73], base_yaw=0.0, table_z=0.90, desk_front_fwd_m=0.15
    )
    assert float(clamped.waist_grasp[1]) < 0.65
    ok_clamped, _, _ = ad.check_wholebody_desk_clearance(
        base_xy=[0.0, -0.73],
        base_yaw=0.0,
        lift=float(clamped.lift_grasp[0]),
        waist=clamped.waist_grasp,
        table_z=0.90,
        desk_front_fwd_m=0.15,
    )
    assert ok_clamped


def test_conditional_arm_prelift_and_pinch_proximal_preload():
    """Verify V2-A conditional pre-lift predicate and V2-B proximal pinch preload sign safety."""
    from scripts.g1d import affordance_dexhand as ad
    from scripts.objects import affordance_dexhand as dex_aff

    # Low desk (max_obs_z=0.80, lift=0.0, wp=0.35 -> tip_z ~ 0.862 >= 0.85): no unnecessary arm swing
    assert not ad._needs_arm_prelift_for_posture(0.0, 0.35, max_obs_z=0.80)
    # High desk (max_obs_z=1.02, lift=0.10, wp=0.35 -> tip_z ~ 0.962 < 1.07): pre-lift required
    assert ad._needs_arm_prelift_for_posture(0.10, 0.35, max_obs_z=1.02)

    kin = dex_aff.get_sharpa_kinematics()
    geom = kin.tripod_pinch_geometry()
    q_pre_l, q_tgt_l = dex_aff.tripod_pinch_qpos(0.04, kin)
    for side in ("left", "right"):
        signs = dex_aff.RIGHT_JOINT_SIGNS if side == "right" else np.ones(dex_aff.SHARPA_DOF)
        q_base = kin.clip_qpos(signs * q_tgt_l, side=side, enforce_mcp_aa=True)
        q_closed = kin.clip_qpos(signs * geom.closed_qpos, side=side, enforce_mcp_aa=True)
        q_no_curl = ad._blend_pinch_toward_closed(q_base, q_closed, frac=0.5, curl=0.0, hand_side=side, kin=kin)
        q_preloaded = ad._blend_pinch_toward_closed(q_base, q_closed, frac=0.5, curl=0.10, hand_side=side, kin=kin)
        # Index & middle proximal MCP_FE (5, 9) must flex further closed with positive curl
        assert q_preloaded[5] > q_no_curl[5] + 0.03
        assert q_preloaded[9] > q_no_curl[9] + 0.03
        # Thumb IP (4) must move strictly in the closing direction (toward closed_qpos[4] < q_base[4]), never inverted!
        if abs(q_closed[4] - q_base[4]) > 1e-4:
            assert np.sign(q_preloaded[4] - q_no_curl[4]) == np.sign(q_closed[4] - q_base[4])


def test_phase0_drive_stall_backoff_recovery_and_no_spiral():
    """Verify Stage-1 5-deg alignment suppresses heading spiral and Stage-3 chassis-jam triggers smooth back-off."""
    from env.robot_manager.robot_class.g1d_sysid import G1D_BODY_SYSID, AxisResponseSim

    class _JammedDeskDriveSession:
        def __init__(self, jam_x: float):
            self.pose = np.zeros(3, dtype=float)
            self.vel = np.zeros(2, dtype=float)
            self.lin = AxisResponseSim(G1D_BODY_SYSID.linear)
            self.ang = AxisResponseSim(G1D_BODY_SYSID.angular)
            self.jam_x = float(jam_x)
            self.max_abs_yaw = 0.0
            self.cmds = []

        def read_base_pose(self):
            return float(self.pose[0]), float(self.pose[1]), float(self.pose[2])

        def read_base_velocity(self):
            return float(self.vel[0]), float(self.vel[1])

        def emit(self, base_vel=(0.0, 0.0)):
            vx_c, vw_c = float(base_vel[0]), float(base_vel[1])
            self.cmds.append((vx_c, vw_c))
            dt = 1.0 / 30.0
            vx = self.lin.step(vx_c, dt)
            vw = self.ang.step(vw_c, dt)
            # Simulate physical desk corner wedging CW rotation (vw < 0) whenever chassis x > jam_x
            if self.pose[0] > self.jam_x and vw < 0.0:
                vw = 0.0
            yaw_mid = self.pose[2] + 0.5 * vw * dt
            self.pose[0] += vx * math.cos(yaw_mid) * dt
            self.pose[1] += vx * math.sin(yaw_mid) * dt
            self.pose[2] += vw * dt
            self.max_abs_yaw = max(self.max_abs_yaw, abs(self.pose[2]))
            self.vel = np.array([vx, vw], dtype=float)
            yield {"base_velocity": [vx_c, vw_c]}

    # Exact pick_g1d layout 3 target that previously wedged at +0.30 rad (32 deg yaw error)
    sess = _JammedDeskDriveSession(jam_x=0.39)
    gen = xas.drive_session_to_base_pose(sess, 0.41897, 0.07206, -0.26095)
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        diag = stop.value
    assert diag["stall_backoffs"] >= 1, diag
    assert diag["yaw_err_deg"] < 3.0, diag
    assert max(abs(c[0]) for c in sess.cmds) <= motion.REAL_BASE_VX_MAX
    assert max(abs(c[1]) for c in sess.cmds) <= motion.REAL_BASE_VYAW_MAX


def test_collect_scene_obstacles_includes_label_and_filters_receptacle():
    """Verify _collect_scene_obstacles tags every obstacle with 'label' so carry_distractors excludes receptacle."""
    from scripts.g1d import affordance_dexhand as ad, scripted_demo as sd
    from scripts.objects import place_anything as pa

    poses = {
        "target": (np.array([0.0, -0.35, 0.80]), Rotation.identity(), np.array([0.05, 0.05, 0.05]), 0.75, 0.1),
        pa.LABEL: (np.array([0.15, -0.35, 0.78]), Rotation.identity(), np.array([0.18, 0.18, 0.06]), 0.75, 0.3),
        "distractor_0": (np.array([-0.18, -0.32, 0.81]), Rotation.identity(), np.array([0.06, 0.06, 0.12]), 0.75, 0.2),
    }
    fake_env = SimpleNamespace(
        scene_manager=SimpleNamespace(layout_manager=object()),
        entries=lambda _i: {k: {} for k in poses},
    )
    with patch.object(sd.Robot, "object", side_effect=lambda _self, lbl: poses[lbl]):
        obs = ad._collect_scene_obstacles(fake_env, exclude_label="target")
    labels = {o.get("label") for o in obs}
    assert labels == {pa.LABEL, "distractor_0"}
    carry_distractors = [o for o in obs if o.get("label") != pa.LABEL]
    assert [o["label"] for o in carry_distractors] == ["distractor_0"]


def test_wholebody_desk_clearance_accounts_for_desk_yaw_and_head_obstacles():
    """Verify desk_yaw_rad catches angled chest swing into desk edge and head sample catches tall front objects."""
    from scripts.g1d import affordance_dexhand as ad

    # At lift=0.0, wp=0.10, table_z=0.90, desk_front_fwd_m=0.175: straight (desk_yaw=0) clears desk edge,
    # while angled desk_yaw=+0.22 rad swings the right chest corner (+y_agv=-0.088 -> +1.9 cm fwd) into desk margin!
    ok_straight, clr_s, _ = ad.check_wholebody_desk_clearance(
        base_xy=[0.0, -0.73],
        base_yaw=0.0,
        lift=0.0,
        waist=[0.0, 0.10],
        table_z=0.90,
        desk_front_fwd_m=0.175,
        desk_yaw_rad=0.0,
    )
    ok_angled, clr_a, reason_a = ad.check_wholebody_desk_clearance(
        base_xy=[0.0, -0.73],
        base_yaw=0.0,
        lift=0.0,
        waist=[0.0, 0.10],
        table_z=0.90,
        desk_front_fwd_m=0.175,
        desk_yaw_rad=0.22,
    )
    assert ok_straight and clr_a < clr_s - 0.015
    assert not ok_angled and reason_a == "torso_desk_edge"

    # Tall obstacle directly in front of head visor during forward lean (z~1.24 m, world y~-0.37) must reject
    head_obs = [{"label": "tall_bottle", "min": [-0.08, -0.40, 1.15], "max": [0.08, -0.30, 1.32]}]
    ok_head, _, reason_h = ad.check_wholebody_desk_clearance(
        base_xy=[0.0, -0.73],
        base_yaw=0.0,
        lift=0.10,
        waist=[0.0, 0.50],
        table_z=0.75,
        obstacles=head_obs,
    )
    assert not ok_head and reason_h == "torso_obstacle:tall_bottle"


def test_exact_0_180_outranks_yaw_jitter_and_tall_bottle_prefers_power_cylindrical():
    """Verify exact 0/180 tripod_pinch outranks +-18 yaw jitter and tall bottles prefer verified power_cylindrical."""
    from scripts.g1d import affordance_dexhand as ad
    from scripts.objects import affordance_dexhand as dex_aff

    kin = dex_aff.get_sharpa_kinematics()
    q_pre_p, q_tgt_p = dex_aff.tripod_pinch_qpos(0.04, kin)
    q_pre_c, q_tgt_c = dex_aff.power_cylindrical_qpos(0.03, kin)
    aff = {
        "scale_ref": 1.0,
        "symmetry": {"z_axis": "none"},
        "grasps": {
            "sharpa_wave": [
                {
                    "id": "sw_tp0",
                    "grasp_type": "tripod_pinch",
                    "hand_side": "left",
                    "part_tag": "body_top",
                    "position": [0.0, 0.0, 0.18],
                    "quaternion_wxyz": [0.7071, 0.0, 0.7071, 0.0],
                    "wrist_position": [0.0, 0.0, 0.32],
                    "wrist_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "width": 0.04,
                    "preshape_qpos": q_pre_p.tolist(),
                    "target_qpos": q_tgt_p.tolist(),
                    "verified": True,
                    "sim_score": 0.78,
                },
                {
                    "id": "sw_pc0",
                    "grasp_type": "power_cylindrical",
                    "hand_side": "left",
                    "part_tag": "body",
                    "position": [0.0, 0.0, 0.10],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "wrist_position": [-0.12, 0.0, 0.12],
                    "wrist_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "width": 0.06,
                    "preshape_qpos": q_pre_c.tolist(),
                    "target_qpos": q_tgt_c.tolist(),
                    "verified": True,
                    "sim_score": 0.78,
                },
            ]
        },
    }
    planner = ad.DexHandAffordancePlanner(kin=kin)
    cands_tall = planner.plan_grasps(
        aff,
        [0.0, -0.35, 0.75],
        [1, 0, 0, 0],
        hand_side="left",
        table_z=0.75,
        allow_yaw_jitter=True,
        obj_height=0.22,
        top_k=10,
    )
    assert cands_tall[0].grasp_type == "power_cylindrical", [c.name for c in cands_tall]
    tp_cands = [c for c in cands_tall if c.grasp_type == "tripod_pinch"]
    assert "_y" not in tp_cands[0].grasp_id, [c.grasp_id for c in tp_cands]


def test_replay_long_mobile_episode_does_not_trip_step_lim_timeout(tmp_path):
    """Verify replay.py sets env.step_lim >= n + 1 so long mobile episodes never fail timeout on last frame."""
    h5py = pytest.importorskip("h5py")

    layout_file = tmp_path / "g1d_pick_anything_3.json"
    layout_file.write_text(json.dumps({"Rigid": {}}))
    n_frames = 12

    class _TimeoutEnv(_FakeMobileSharpaEnv):
        def __init__(self):
            super().__init__(layout_file, mobile_base_states=True)
            self.step_lim = 8  # strictly smaller than n_frames (mimics 622-frame mobile episode on 600-step task)

        def take_action(self, action):
            super().take_action(action)
            if self.t >= self.step_lim:
                self.end_flag[0] = True
                self.success[0] = False

    h5_path = tmp_path / "episode_000003.hdf5"
    with h5py.File(h5_path, "w") as f:
        for k, d in (
            ("left_arm_joint_state", 7),
            ("left_ee_joint_state", 22),
            ("right_arm_joint_state", 7),
            ("right_ee_joint_state", 22),
            ("waist_joint_state", 2),
            ("lift_joint_state", 1),
            ("base_velocity", 2),
        ):
            f.create_dataset(f"state/{k}s", data=np.zeros((n_frames, d), dtype=np.float32))
            f.create_dataset(f"action/{k}s", data=np.zeros((n_frames, d), dtype=np.float32))
        f.create_dataset("state/base_poses", data=np.zeros((n_frames, 3), dtype=np.float32))

    class _Ep:
        def __init__(self, _env):
            pass

        def step(self):
            return True

        def summary(self):
            return {"final": True, "final_fail": None}

    fake_plugin = SimpleNamespace(HOLD=4, Episode=_Ep)
    quality = {
        "layout_id": 3,
        "plugin": "fake_replay_plugin",
        "state_keys": MOBILE_STATE_KEYS,
        "action_keys": MOBILE_ACTION_KEYS,
        "frames": n_frames,
        "accepted": True,
        "task_success": True,
    }
    env = _TimeoutEnv()
    with patch("importlib.import_module", return_value=fake_plugin):
        rep = replay.replay_episode(env, h5_path, quality)
    assert env.step_lim >= n_frames + 1
    assert rep["stable_frames"] == n_frames
    assert rep["accepted"] is True
