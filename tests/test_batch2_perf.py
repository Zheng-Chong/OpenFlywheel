"""Unit tests for Batch 2 performance optimizations across simulation hot loop,
datagen/export throughput, gateway/cluster daemons, and Wuji analytical DLS-IK.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
from pathlib import Path
import queue
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

try:
    import torch
except ImportError:  # CPU macOS dev env without PyTorch
    torch = None


def _make_fake_omegaconf():
    """Minimal omegaconf stub for CPU-only environments without omegaconf installed."""
    from contextlib import contextmanager

    class _FakeDictConfig(dict):
        def __getattr__(self, k):
            try:
                v = self[k]
                return _FakeDictConfig(v) if isinstance(v, dict) and not isinstance(v, _FakeDictConfig) else v
            except KeyError as exc:
                raise AttributeError(k) from exc

    class _FakeOmegaConf:
        @staticmethod
        def create(d):
            return _FakeDictConfig(d) if isinstance(d, dict) else d

        @staticmethod
        def to_container(cfg, resolve=True):
            if isinstance(cfg, dict):
                return {k: _FakeOmegaConf.to_container(v, resolve=resolve) for k, v in cfg.items()}
            if isinstance(cfg, list):
                return [_FakeOmegaConf.to_container(v, resolve=resolve) for v in cfg]
            return cfg

        @staticmethod
        def is_config(v):
            return isinstance(v, _FakeDictConfig)

        @staticmethod
        def is_struct(v):
            return False

        @staticmethod
        def set_struct(v, flag):
            pass

    @contextmanager
    def _open_dict(_cfg):
        yield

    mod = ModuleType("omegaconf")
    mod.DictConfig = _FakeDictConfig
    mod.ListConfig = list
    mod.OmegaConf = _FakeOmegaConf
    mod.open_dict = _open_dict
    return mod


def _make_fake_torch():
    """Minimal NumPy-backed torch stub sufficient for testing tensor-path math on CPU-only hosts."""

    class _FakeTensor:
        def __init__(self, arr, dtype=None):
            if isinstance(arr, _FakeTensor):
                arr = arr._arr
            self._arr = np.asarray(arr, dtype=dtype if dtype is not None else np.float32)

        def clone(self):
            return _FakeTensor(self._arr.copy(), dtype=self._arr.dtype)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

        def long(self):
            return _FakeTensor(self._arr.astype(np.int64), dtype=np.int64)

        def tolist(self):
            return self._arr.tolist()

        def __getitem__(self, idx):
            if isinstance(idx, tuple):
                norm = tuple(i._arr if isinstance(i, _FakeTensor) else i for i in idx)
            elif isinstance(idx, _FakeTensor):
                norm = idx._arr
            else:
                norm = idx
            res = self._arr[norm]
            return _FakeTensor(res, dtype=self._arr.dtype) if isinstance(res, np.ndarray) else float(res)

        def __sub__(self, other):
            o = other._arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self._arr - o, dtype=self._arr.dtype)

        def __add__(self, other):
            o = other._arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self._arr + o, dtype=self._arr.dtype)

        def __mul__(self, other):
            o = other._arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self._arr * o, dtype=self._arr.dtype)

        def __setitem__(self, idx, val):
            v = val._arr if isinstance(val, _FakeTensor) else val
            self._arr[idx] = v

        def __float__(self):
            return float(self._arr)

    mod = ModuleType("torch")
    mod.device = str
    mod.float32 = np.float32
    mod.int32 = np.int32
    mod.int64 = np.int64
    mod.Tensor = _FakeTensor
    mod.tensor = lambda data, dtype=None, device=None: _FakeTensor(data, dtype=dtype)
    mod.as_tensor = lambda data, dtype=None, device=None: _FakeTensor(data, dtype=dtype)
    mod.zeros = lambda shape, dtype=None, device=None: _FakeTensor(
        np.zeros(shape, dtype=dtype or np.float32), dtype=dtype or np.float32
    )
    mod.clamp = lambda x, mn, mx: _FakeTensor(
        np.clip(
            x._arr,
            mn._arr if isinstance(mn, _FakeTensor) else mn,
            mx._arr if isinstance(mx, _FakeTensor) else mx,
        ),
        dtype=x._arr.dtype,
    )
    mod.stack = lambda seq, dim=0: _FakeTensor(np.stack([t._arr for t in seq], axis=dim), dtype=seq[0]._arr.dtype)
    return mod


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_script_module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


# =====================================================================
# Track 1: Simulation hot loop, TiledCaptureManager, Soft Reset
# =====================================================================


def test_control_manager_and_robot_manager_gpu_gripper_clamp_zero_syncs():
    tmod = torch if torch is not None else _make_fake_torch()
    stubs = {}
    if torch is None:
        stubs["torch"] = tmod
        stubs["omegaconf"] = _make_fake_omegaconf()
        stubs["transforms3d"] = ModuleType("transforms3d")
        stubs["env.environment.isaaclab_compat"] = SimpleNamespace(
            isaaclab_quat=lambda q: q,
            pose_wxyz=lambda p: p,
            writable_usd_dir=lambda *a, **k: "",
            wxyz=lambda q: q,
        )
        stubs["env.robot_manager.registry"] = SimpleNamespace(ROBOT_CLASS_REGISTRY={}, ROBOT_CONFIG_REGISTRY={})
        stubs["env.robot_manager.runtime_embodiment"] = SimpleNamespace(
            resolve_overlay_dir=lambda *a, **k: None, resolve_runtime_class_spec=lambda *a, **k: None
        )
        stubs["utils.ensure_usd_path"] = SimpleNamespace(ensure_usd_path=lambda *a, **k: None)
        sys.modules.pop("env.robot_manager.robot_manager", None)

    with patch.dict(sys.modules, stubs):
        from env.robot_manager.control_manager import ControlManager, MetaControl
        from env.robot_manager.robot_manager import RobotManager

        rm = object.__new__(RobotManager)
        rm.num_envs = 2
        rm.device = "cpu"
        rm.control_dt = 1.0 / 300.0
        rm._robot_obs_name_cache = None
        rm._robot_index_cache = {}
        rm._robot_by_arm_cache = {}
        rm._robot_by_gripper_cache = {}
        rm._link_idx_cache = {}
        rm._pad_idx_cache = {}
        rm._tactile_idx_cache = {}
        rm._last_gripper_target = {}

        robot = SimpleNamespace(
            robot_type="arm",
            robot_name="g1d_left",
            arm_name="left_arm",
            gripper_name="left_ee",
            ee_type="gripper",
            arm_joint_indices=[0, 1, 2],
            gripper_joint_indices=[3, 4],
            gripper_scale=[0.0, 0.03],
            gripper_move={"sign": 1, "mimic": ["j_r", 1.0, 0.0]},
        )
        rm.robot_list = [robot]
        rm._rebuild_robot_caches()

        # Track calls to get_end_effector_real_val to prove pop() and control_robot() never call it
        sync_calls = []
        orig_get_ee = RobotManager.get_end_effector_real_val

        def spy_get_ee(self, r, env_idx_list=None):
            sync_calls.append((r.gripper_name, env_idx_list))
            return orig_get_ee(self, r, env_idx_list=env_idx_list)

        rm.get_end_effector_real_val = spy_get_ee.__get__(rm, RobotManager)

        set_pos_calls = []
        set_vel_calls = []

        class FakeArt:
            body_names = ["base", "ee_link"]

            def __init__(self):
                # env0 finger at 0.020, env1 finger at 0.005
                self.data = SimpleNamespace(
                    joint_pos=tmod.tensor(
                        [
                            [0.1, 0.2, 0.3, 0.020, 0.020],
                            [0.4, 0.5, 0.6, 0.005, 0.005],
                        ],
                        dtype=tmod.float32,
                    ),
                    joint_vel=tmod.zeros((2, 5), dtype=tmod.float32),
                    joint_pos_target=tmod.zeros((2, 5), dtype=tmod.float32),
                    body_link_pose_w=tmod.tensor(
                        [
                            [[0, 0, 0, 1, 0, 0, 0], [1, 2, 3, 1, 0, 0, 0]],
                            [[0, 0, 0, 1, 0, 0, 0], [4, 5, 6, 1, 0, 0, 0]],
                        ],
                        dtype=tmod.float32,
                    ),
                )

            def set_joint_position_target(self, pos, joint_ids=None, env_ids=None):
                set_pos_calls.append((pos.clone(), list(joint_ids), env_ids.tolist()))

            def set_joint_velocity_target(self, vel, joint_ids=None, env_ids=None):
                set_vel_calls.append((vel.clone(), list(joint_ids), env_ids.tolist()))

        art = FakeArt()
        rm.robot_key = [art]
        rm.scene = SimpleNamespace(
            num_envs=2,
            env_origins=tmod.tensor([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=tmod.float32),
        )
        rm.sim = SimpleNamespace(sim=SimpleNamespace(device="cpu"))
        rm.control_manager = ControlManager(num_envs=2, robot_manager=rm)

        # Seed prev_control
        rm.control_manager.update_prev_control(
            0,
            MetaControl(
                {
                    "left_arm_joint_state": {"position": [0.1, 0.2, 0.3], "velocity": 0},
                    "left_ee_joint_state": {"position": [0.020, 0.020], "velocity": 0},
                }
            ),
        )
        rm.control_manager.update_prev_control(
            1,
            MetaControl(
                {
                    "left_arm_joint_state": {"position": [0.4, 0.5, 0.6], "velocity": 0},
                    "left_ee_joint_state": {"position": [0.005, 0.005], "velocity": 0},
                }
            ),
        )

        # Command env0 to 0.0 (delta -0.020 > 0.2*0.03=0.006 -> clamped to 0.014)
        # Command env1 to 0.008 (delta +0.003 < 0.006 -> unclamped 0.008)
        rm.control_manager.push(
            [0, 1],
            [
                [
                    {
                        "left_arm_joint_state": {"position": [0.15, 0.25, 0.35]},
                        "left_ee_joint_state": {"position": [0.0, 0.0]},
                    }
                ],
                [
                    {
                        "left_arm_joint_state": {"position": [0.45, 0.55, 0.65]},
                        "left_ee_joint_state": {"position": [0.008, 0.008]},
                    }
                ],
            ],
        )
        popped = rm.control_manager.pop([0, 1])
        assert len(sync_calls) == 0, "ControlManager.pop() must not trigger GPU->CPU syncs"

        rm.control_robot(popped)
        assert len(sync_calls) == 0, "RobotManager.control_robot() must clamp gripper on tensor path without CPU syncs"

        # Second call in set_pos_calls is the gripper target
        grip_target, grip_ids, grip_env_ids = set_pos_calls[1]
        assert grip_ids == [3, 4] and grip_env_ids == [0, 1]
        np.testing.assert_allclose(grip_target[0].numpy(), [0.014, 0.014], atol=1e-6)
        np.testing.assert_allclose(grip_target[1].numpy(), [0.008, 0.008], atol=1e-6)

        # On-demand read for ObsManager returns exact clamped targets
        clamped = rm.get_last_gripper_target([0, 1])
        np.testing.assert_allclose(clamped["left_ee"][0], [0.014, 0.014], atol=1e-6)
        np.testing.assert_allclose(clamped["left_ee"][1], [0.008, 0.008], atol=1e-6)

        # Verify get_link_pose / get_joint non-aliasing and relative subtraction
        poses = rm.get_link_pose(robot, "ee_link", env_idx_list=[0], is_relative=True)
        assert poses[1] is None
        np.testing.assert_allclose(poses[0][:3], [0.5, 2.0, 3.0], atol=1e-6)
        poses[0][0] = -999.0
        assert float(art.data.body_link_pose_w[0, 1, 0]) == 1.0


def test_tiled_capture_manager_idempotent_reset_and_clean_destroy():
    oc_mod = _make_fake_omegaconf()
    OmegaConf = oc_mod.OmegaConf

    destroyed_rps = []
    created_views = []

    class FakeRP:
        def __init__(self, idx):
            self.idx = idx
            self.path = f"/rp/{idx}"
            self.destroyed = False

        def destroy(self):
            destroyed_rps.append(self.idx)
            self.destroyed = True

    class FakeCameraView:
        def __init__(self, paths, camera_resolution, output_annotators):
            idx = len(created_views)
            self._render_product = FakeRP(idx)
            self._render_product_path = self._render_product.path
            self._annotators = {}
            self.paths = list(paths)
            self.res = tuple(camera_resolution)
            self.outs = list(output_annotators)
            created_views.append(self)

        def _clean_up_tiled_sensor(self):
            if self._render_product is not None:
                self._render_product.destroy()
                self._render_product = None
                self._render_product_path = None

    fake_cv_mod = ModuleType("env.camera_manager.capture.camera_view")
    fake_cv_mod.CameraView = FakeCameraView
    fake_cv_mod.ANNOTATOR_SPEC = {
        "rgb": {"name": "rgba", "channels": 4, "output_channels": 3, "dtype": "u8"},
    }
    fake_wp = ModuleType("warp")
    allocated_shapes = []
    fake_wp.zeros = lambda shape, dtype=None, device=None: allocated_shapes.append(shape) or {"shape": shape}
    fake_carb = ModuleType("carb")
    fake_carb.settings = SimpleNamespace(get_settings=lambda: SimpleNamespace(get=lambda _k: 0))

    # Stub heavy isaacsim / omni imports so TiledCaptureManager can be imported on CPU
    stubs = {
        "isaacsim": ModuleType("isaacsim"),
        "isaacsim.sensors": ModuleType("isaacsim.sensors"),
        "isaacsim.sensors.camera": SimpleNamespace(Camera=object),
        "omni": ModuleType("omni"),
        "omni.replicator": ModuleType("omni.replicator"),
        "omni.replicator.core": ModuleType("omni.replicator.core"),
        "omni.replicator.core.scripts": ModuleType("omni.replicator.core.scripts"),
        "omni.replicator.core.scripts.annotators": SimpleNamespace(Annotator=object),
        "env.camera_manager.camera_manager": SimpleNamespace(CameraManager=object),
        "env.environment.isaac.isaac_rl_env": SimpleNamespace(IsaacRLEnv=object),
        "env.camera_manager.capture.camera_view": fake_cv_mod,
        "warp": fake_wp,
        "carb": fake_carb,
        "omegaconf": oc_mod,
        "torch": _make_fake_torch() if torch is None else torch,
    }
    sys.modules.pop("env.camera_manager.capture.tiled_capture_manager", None)
    with patch.dict(sys.modules, stubs):
        from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager

        cam0 = SimpleNamespace(prim_path="/World/env0/cam_head", _resolution=(64, 48))
        cm = SimpleNamespace(cameras=[[cam0]], camera_names=[["cam_head"]])
        cfg = OmegaConf.create({"annotator": {"common": {"enabled": True, "rgb": {"type": "rgb"}}}})
        mgr = TiledCaptureManager(num_envs=1, config=cfg, camera_manager=cm, device="cpu")
        mgr.initialize(sim=None)

        # First reset builds 1 view with 3-channel RGB buffer
        mgr.reset()
        assert len(created_views) == 1
        assert allocated_shapes == [(1, 48, 64, 3)]

        # Second soft reset with unchanged camera prim paths is a no-op (zero leak!)
        mgr.reset()
        assert len(created_views) == 1
        assert destroyed_rps == []

        # If camera prim path changes, old render product is cleanly destroyed before rebuild
        cam0.prim_path = "/World/env0/cam_head_v2"
        mgr.reset()
        assert len(created_views) == 2
        assert destroyed_rps == [0]

        # destroy() releases render products and buffers; calling twice is idempotent
        mgr.destroy()
        assert destroyed_rps == [0, 1]
        assert mgr.tiled_render_products == []
        assert mgr._output_buffers == {}
        mgr.destroy()
        assert destroyed_rps == [0, 1]


def test_scene_manager_soft_reset_signature_and_layout_stability_early_stop():
    tmod = torch if torch is not None else _make_fake_torch()
    stubs = {}
    if torch is None:
        stubs["torch"] = tmod
        stubs["omegaconf"] = _make_fake_omegaconf()
        stubs["isaacsim"] = ModuleType("isaacsim")
        stubs["isaacsim.core"] = ModuleType("isaacsim.core")
        stubs["isaacsim.core.utils"] = ModuleType("isaacsim.core.utils")
        stubs["isaacsim.core.utils.prims"] = SimpleNamespace(
            delete_prim=lambda *a: None, is_prim_path_valid=lambda *a: False
        )
        stubs["isaacsim.core.utils.stage"] = SimpleNamespace(get_current_stage=lambda: None)
        stubs["isaacsim.core.utils.rotations"] = SimpleNamespace(
            euler_angles_to_quat=lambda *a, **k: np.array([1.0, 0.0, 0.0, 0.0]),
            quat_to_euler_angles=lambda *a, **k: np.zeros(3),
        )
        stubs["isaaclab"] = ModuleType("isaaclab")
        stubs["isaaclab.sim"] = ModuleType("isaaclab.sim")
        stubs["pxr"] = SimpleNamespace(Gf=SimpleNamespace(), UsdGeom=SimpleNamespace())
        stubs["omni"] = ModuleType("omni")
        stubs["omni.usd"] = SimpleNamespace()
        stubs["omni.kit"] = ModuleType("omni.kit")
        stubs["omni.kit.app"] = SimpleNamespace()
        stubs["env.scene_manager.objects"] = ModuleType("env.scene_manager.objects")
        for m in (
            "articulation",
            "background",
            "deformable",
            "dynamic",
            "fluid",
            "garment",
            "geometry",
            "granular",
            "ground",
            "light",
            "primitives",
            "rigid",
            "room",
            "table",
        ):
            stubs[f"env.scene_manager.objects.{m}"] = SimpleNamespace(
                ArticulationObject=object,
                Background=object,
                DeformableObject=object,
                DynamicObject=object,
                FluidObject=object,
                GarmentObject=object,
                GeometryObject=object,
                GranularObject=object,
                Ground=object,
                Light=object,
                RigidObject=object,
                Room=object,
                Table=object,
                PRIMITIVE_MAP={},
            )
        stubs["env.environment.isaac.isaac_rl_env"] = SimpleNamespace(IsaacRLEnv=object)
        stubs["env.utils"] = ModuleType("env.utils")
        stubs["env.utils.path_utils"] = SimpleNamespace(deep_resolve_paths=lambda x: x, resolve_path=lambda x: x)
        stubs["utils.seed"] = SimpleNamespace(seed_everywhere=lambda s: None)
        sys.modules.pop("env.scene_manager.scene_manager", None)
        sys.modules.pop("env.scene_manager.layout_manager", None)

    with patch.dict(sys.modules, stubs):
        from env.scene_manager.layout_manager import LayoutManager
        from env.scene_manager.scene_manager import SceneManager

        lay_a = {
            "Room": {"default": "real_scene1", "default_pos": [0, 0, 0]},
            "Rigid": {
                "block": [
                    {"category_idx": 0, "type": "rigid", "scale": [1, 1, 1], "default_pos": [0.1, 0.2, 0.8]},
                ]
            },
        }
        lay_b_same_assets = {
            "Room": {"default": "real_scene1", "default_pos": [0, 0, 0]},
            "Rigid": {
                "block": [
                    {"category_idx": 0, "type": "rigid", "scale": [1, 1, 1], "default_pos": [0.3, -0.1, 0.8]},
                ]
            },
        }
        lay_c_diff_asset = {
            "Room": {"default": "real_scene1", "default_pos": [0, 0, 0]},
            "Rigid": {
                "block": [
                    {"category_idx": 1, "type": "rigid", "scale": [1, 1, 1], "default_pos": [0.3, -0.1, 0.8]},
                ]
            },
        }
        lay_d_garment = {**lay_a, "Garment": {"towel": [{"category_idx": 0}]}}
        lay_e_pbd_fluid = {**lay_a, "Fluid": {"water": [{"category_idx": 0, "physics": {"type": "fluid"}}]}}
        lay_f_granular = {**lay_a, "Fluid": {"beans": [{"category_idx": 0, "physics": {"type": "granular"}}]}}

        sm = object.__new__(SceneManager)
        sm.num_envs = 1
        sm._persistent_bodies = True
        sm.layout_manager = SimpleNamespace(saved_layouts=[lay_a])

        assert sm.can_soft_reset_layouts([lay_b_same_assets]) is True
        assert sm.can_soft_reset_layouts([lay_c_diff_asset]) is False
        assert sm.can_soft_reset_layouts([lay_d_garment]) is False
        assert sm.can_soft_reset_layouts([lay_e_pbd_fluid]) is False
        sm.layout_manager.saved_layouts = [lay_f_granular]
        assert sm.can_soft_reset_layouts([lay_f_granular]) is True

        # Verify check_layout_stability early-stops when actors are stationary & catches falling actors
        lm = object.__new__(LayoutManager)
        lm.num_envs = 1
        lm.table_info = [{"height": 0.765}]
        lm.object_records_by_type = {
            "Rigid": SimpleNamespace(
                layout_records_by_env=[
                    [{"inst_name": "box_0", "relative_plane": "table/top", "physics": {"type": "rigid"}}]
                ]
            ),
            "Dynamic": SimpleNamespace(layout_records_by_env=[[]]),
            "Articulation": SimpleNamespace(layout_records_by_env=[[]]),
            "Geometry": SimpleNamespace(layout_records_by_env=[[]]),
            "Garment": SimpleNamespace(layout_records_by_env=[[]]),
            "Fluid": SimpleNamespace(layout_records_by_env=[[]]),
        }

        pose_reads = 0
        step_count = 0

        def get_pose_stable(env_idx, inst_name):
            nonlocal pose_reads
            pose_reads += 1
            return np.array([0.0, 0.0, 0.85]), np.array([1.0, 0.0, 0.0, 0.0])

        lm.get_instance_pose = get_pose_stable
        env_stub = SimpleNamespace(
            success=[True],
            end_flag=[False],
            sim_step=lambda render=False: _inc_step(),
        )

        def _inc_step():
            nonlocal step_count
            step_count += 1

        ok, bad = lm.check_layout_stability(env_stub)
        assert ok is True and bad == []
        assert step_count < 100, f"expected early stop well before 300 steps, ran {step_count}"
        assert pose_reads <= 12, f"expected strided pose reads, got {pose_reads}"

        # Unstable falling actor must still be caught
        step_count = 0

        def get_pose_falling(env_idx, inst_name):
            z = 0.85 - 0.01 * step_count
            return np.array([0.0, 0.0, z]), np.array([1.0, 0.0, 0.0, 0.0])

        lm.get_instance_pose = get_pose_falling
        env_stub2 = SimpleNamespace(success=[True], end_flag=[False], sim_step=lambda render=False: _inc_step())
        ok2, bad2 = lm.check_layout_stability(env_stub2)
        assert ok2 is False and 0 in bad2


# =====================================================================
# Track 2: Datagen Async JPEG, Probe Jacobian Cache, Bounded Blocking Export
# =====================================================================


def test_async_jpeg_encoder_order_cancel_and_errors():
    from scripts.datagen import collect

    calls = []

    def fake_enc(arr):
        val = int(arr[0, 0, 0])
        calls.append(val)
        return bytes([val])

    enc = collect._AsyncJpegEncoder(["cam_a", "cam_b"], fake_enc, max_workers=2, max_pending=4)
    for i in range(10):
        enc.submit("cam_a", np.full((2, 2, 3), i, dtype=np.uint8))
        enc.submit("cam_b", np.full((2, 2, 3), i + 100, dtype=np.uint8))
    out = enc.finish(keep=True)
    assert out["cam_a"] == [bytes([i]) for i in range(10)]
    assert out["cam_b"] == [bytes([i + 100]) for i in range(10)]

    # Rejected episode cancels without failing and returns camera keys with empty lists
    enc2 = collect._AsyncJpegEncoder(["cam_a"], fake_enc, max_workers=1, max_pending=2)
    enc2.submit("cam_a", np.zeros((2, 2, 3), dtype=np.uint8))
    out2 = enc2.finish(keep=False)
    assert out2 == {"cam_a": []}

    # Exception in encode propagates on finish(keep=True)
    def boom(_arr):
        raise ValueError("jpeg boom")

    enc3 = collect._AsyncJpegEncoder(["cam_a"], boom, max_workers=1, max_pending=2)
    enc3.submit("cam_a", np.zeros((2, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="jpeg boom"):
        enc3.finish(keep=True)


def test_probe_caches_link_jacobians_per_articulation():
    from scripts.datagen import motion

    shared_key = object()
    probe = object.__new__(motion.Probe)
    probe.arms = [
        SimpleNamespace(key=shared_key, body=1, cols=[0, 1], arm_key="left_arm_joint_state"),
        SimpleNamespace(key=shared_key, body=2, cols=[2, 3], arm_key="right_arm_joint_state"),
    ]
    probe.rows = {motion.MANIPULABILITY + a.arm_key: [] for a in probe.arms}

    jac_calls = []

    def fake_link_jacobians(k):
        jac_calls.append(k)
        return np.ones((1, 2, 6, 4), dtype=np.float32)

    with patch.object(motion, "link_jacobians", fake_link_jacobians):
        probe({"gripper_force": {}})
        probe({"gripper_force": {}})
    # 2 frames x 1 shared articulation = 2 calls (not 4)
    assert len(jac_calls) == 2
    assert len(probe.rows[motion.MANIPULABILITY + "left_arm_joint_state"]) == 2
    assert len(probe.rows[motion.MANIPULABILITY + "right_arm_joint_state"]) == 2


def test_export_bounded_blocking_queue_never_drops_frames():
    from scripts.datagen import export

    class FakeStreamingEncoder:
        def __init__(self, vcodec="libsvtav1"):
            self.vcodec = vcodec
            self.preset = 12
            self.queue_maxsize = 30
            self._queue = None

        def start_encoding(self):
            self._queue = queue.Queue(maxsize=self.queue_maxsize)

        def feed_frame(self, item):
            # Mimics LeRobot's 0.01s timeout put that drops frames on queue.Full
            self._queue.put(item, timeout=0.01)

    export.patch_streaming_encoder(FakeStreamingEncoder, av1_preset=8, queue_maxsize=2)
    try:
        enc = FakeStreamingEncoder()
        assert enc.queue_maxsize == 2
        enc.start_encoding()
        assert isinstance(enc._queue, export._BlockingPutQueue)
        assert enc._queue.maxsize == 2

        received = []

        def consumer():
            for _ in range(6):
                time.sleep(0.025)  # slower than 0.01s timeout!
                received.append(enc._queue.get())

        t = threading.Thread(target=consumer)
        t.start()
        for i in range(6):
            enc.feed_frame(i)  # must block instead of raising queue.Full
        t.join(timeout=5.0)
        assert received == [0, 1, 2, 3, 4, 5]
    finally:
        export.restore_streaming_encoder(FakeStreamingEncoder)


def test_verify_parquet_on_demand_depth_reads_only_needed_rows(tmp_path: Path):
    import h5py

    from scripts.datagen import export

    h5_path = tmp_path / "ep0.hdf5"
    n_frames = 100
    h, w = 8, 8
    depths = np.arange(n_frames * h * w, dtype=np.uint16).reshape(n_frames, h, w)
    states = np.zeros((n_frames, 16), dtype=np.float32)
    actions = np.zeros((n_frames, 16), dtype=np.float32)
    with h5py.File(h5_path, "w") as f:
        for grp in ("state", "action"):
            f.create_dataset(f"{grp}/left_arm_joint_states", data=np.zeros((n_frames, 7), dtype=np.float32))
            f.create_dataset(f"{grp}/left_ee_joint_states", data=np.zeros((n_frames, 1), dtype=np.float32))
            f.create_dataset(f"{grp}/right_arm_joint_states", data=np.zeros((n_frames, 7), dtype=np.float32))
            f.create_dataset(f"{grp}/right_ee_joint_states", data=np.zeros((n_frames, 1), dtype=np.float32))
        ds = f.create_dataset("vision/cam_head/depths", data=depths, dtype=np.uint16)
        ds.attrs["unit"] = "mm"

    png_cells = []
    for i in range(n_frames):
        buf = io.BytesIO()
        Image.fromarray(depths[i]).save(buf, format="PNG", compress_level=1)
        png_cells.append({"bytes": buf.getvalue(), "path": None})

    pq_path = tmp_path / "file-000.parquet"
    tbl = pa.table(
        {
            "index": pa.array(list(range(n_frames)), type=pa.int64()),
            "episode_index": pa.array([0] * n_frames, type=pa.int64()),
            "frame_index": pa.array(list(range(n_frames)), type=pa.int64()),
            "observation.state": pa.array(states.tolist()),
            "action": pa.array(actions.tolist()),
            "observation.depth.cam_high": pa.array(png_cells),
        }
    )
    pq.write_table(tbl, pq_path, row_group_size=100)

    # Spy on pq.ParquetFile.read_row_groups to prove depth column is NOT bulk-read
    read_rg_cols = []
    orig_read_rgs = pq.ParquetFile.read_row_groups

    def spy_read_rgs(self, row_groups, columns=None, **kw):
        read_rg_cols.append(list(columns or []))
        return orig_read_rgs(self, row_groups, columns=columns, **kw)

    quality = {"frames": n_frames, "state_keys": list(export.STANDARD_STATE_KEYS)}
    job = (tmp_path, pq_path, [(0, h5_path, quality, 0, [0, 5, 10])], {"cam_high": "cam_head"})
    with patch.object(pq.ParquetFile, "read_row_groups", spy_read_rgs):
        export._verify_parquet_file_job(job)

    assert len(read_rg_cols) == 1
    assert "observation.depth.cam_high" not in read_rg_cols[0]


# =====================================================================
# Track 3: Gateway Keep-Alive Pool + Upstream Gzip, Cluster Daemons
# =====================================================================
