"""CPU unit tests for Milestone M3 (3A func_parser split, 3B env helpers, 3C backend contracts)."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Helpers / lightweight stubs
# ---------------------------------------------------------------------------


def _ast_class_methods(path: Path, class_name: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
    raise AssertionError(f"Class {class_name} not found in {path}")


def _ast_signature(fn: ast.FunctionDef):
    return (
        [a.arg for a in fn.args.posonlyargs],
        [a.arg for a in fn.args.args],
        fn.args.vararg.arg if fn.args.vararg else None,
        [a.arg for a in fn.args.kwonlyargs],
        fn.args.kwarg.arg if fn.args.kwarg else None,
        [ast.unparse(d) for d in fn.args.defaults],
        [ast.unparse(d) if d is not None else None for d in fn.args.kw_defaults],
    )


def _make_fake_omegaconf():
    class _FakeDictConfig(dict):
        def __getattr__(self, key):
            try:
                value = self[key]
                return (
                    _FakeDictConfig(value)
                    if isinstance(value, dict) and not isinstance(value, _FakeDictConfig)
                    else value
                )
            except KeyError as exc:
                raise AttributeError(key) from exc

    class _FakeOmegaConf:
        @staticmethod
        def create(data):
            if isinstance(data, dict):
                return _FakeDictConfig({k: _FakeOmegaConf.create(v) for k, v in data.items()})
            return data

        @staticmethod
        def to_container(cfg, resolve=True):
            if isinstance(cfg, dict):
                return {k: _FakeOmegaConf.to_container(v, resolve=resolve) for k, v in cfg.items()}
            if isinstance(cfg, list):
                return [_FakeOmegaConf.to_container(v, resolve=resolve) for v in cfg]
            return cfg

        @staticmethod
        def select(cfg, dotted_key, default=None):
            cur = cfg
            for part in dotted_key.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    return default
            return cur

    @contextmanager
    def _open_dict(_cfg):
        yield

    mod = ModuleType("omegaconf")
    mod.DictConfig = _FakeDictConfig
    mod.OmegaConf = _FakeOmegaConf
    mod.open_dict = _open_dict
    dc_mod = ModuleType("omegaconf.dictconfig")
    dc_mod.DictConfig = _FakeDictConfig
    return mod, dc_mod


class _StubLayoutManager:
    def __init__(
        self,
        poses: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]],
        bboxes=None,
        metadata=None,
        objects=None,
        fpoints=None,
    ):
        self.poses = poses
        self.bboxes = bboxes or {}
        self.metadata = metadata or {}
        self.objects = objects or {}
        self.fpoints = fpoints or {}
        self.pose_calls = 0

    def get_instance_name(self, label, env_idx):
        key = (env_idx, label)
        return label if key in self.poses or key in self.objects else None

    def get_instance_pose(self, inst_name, env_idx):
        self.pose_calls += 1
        return self.poses[(env_idx, inst_name)]

    def get_instance_bbox_vertices(self, inst_name, env_idx):
        return self.bboxes.get((env_idx, inst_name))

    def get_instance_metadata(self, inst_name, env_idx):
        return self.metadata.get((env_idx, inst_name))

    def get_scene_object(self, inst_name, env_idx):
        return self.objects.get((env_idx, inst_name))

    def get_functional_points(self, tag, type, config, ret, obj_name, env_idx):
        return self.fpoints.get((env_idx, obj_name, tag), [])


def _unit_box(half=0.5):
    return np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# 3A: func_parser.py split, parity, geometry ops, spatial & task predicates
# ---------------------------------------------------------------------------


def test_func_parser_parity_and_exports(tmp_path: Path):
    import inspect

    from env.reward_manager import func_parser
    from env.reward_manager._spatial_predicates import SpatialPredicatesMixin
    from env.reward_manager._task_predicates import TaskPredicatesMixin
    from env.reward_manager.func_parser import Func_Parser, _towel_mesh

    assert issubclass(Func_Parser, SpatialPredicatesMixin)
    assert issubclass(Func_Parser, TaskPredicatesMixin)
    assert callable(_towel_mesh)
    assert func_parser._towel_mesh is _towel_mesh

    # Verify _towel_mesh loads and caches mesh.npz points as float64
    pts = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    np.savez(tmp_path / "mesh.npz", points=pts)
    loaded1 = _towel_mesh(str(tmp_path))
    loaded2 = _towel_mesh(str(tmp_path))
    assert loaded1 is loaded2
    assert loaded1.dtype == np.float64
    np.testing.assert_allclose(loaded1, pts)

    # Compare all method names and signatures against origin/main when available
    orig = subprocess.run(
        ["git", "show", "origin/main:env/reward_manager/func_parser.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if orig.returncode != 0:
        pytest.skip("origin/main ref unavailable in git repo")

    orig_tree = ast.parse(orig.stdout)
    orig_cls = next(n for n in orig_tree.body if isinstance(n, ast.ClassDef) and n.name == "Func_Parser")
    orig_methods = {n.name: _ast_signature(n) for n in orig_cls.body if isinstance(n, ast.FunctionDef)}

    cur_methods = {}
    for cls in Func_Parser.__mro__:
        if cls is object:
            continue
        file_path = Path(inspect.getsourcefile(cls))
        for name, fn in _ast_class_methods(file_path, cls.__name__).items():
            cur_methods.setdefault(name, _ast_signature(fn))

    assert set(orig_methods) <= set(cur_methods)
    for name, expected_sig in orig_methods.items():
        assert cur_methods[name] == expected_sig, f"signature mismatch on {name}"


def test_geometry_ops_helpers():
    from env.reward_manager import _geometry_ops as g

    class _TensorLike:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    np.testing.assert_allclose(g.to_numpy_array(_TensorLike([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(g.to_vec3([1, 2, 3, 4]), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(g.to_quat4([1, 0, 0, 0, 99]), [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(g.concat_pose7([1, 2, 3], [1, 0, 0, 0]), [1, 2, 3, 1, 0, 0, 0])

    # points_in_local_bbox
    bbox_info = {
        "pos": np.array([1.0, 0.0, 0.0]),
        "R": np.eye(3),
        "bbox_min": np.array([-0.5, -0.5, 0.0]),
        "bbox_max": np.array([0.5, 0.5, 1.0]),
    }
    pts = np.array([[1.0, 0.0, 0.5], [1.0, 0.0, 0.05], [3.0, 0.0, 0.5]])
    mask = g.points_in_local_bbox(pts, bbox_info, z_threshold=0.2)
    assert mask.tolist() == [True, False, False]

    # small_component_mask_xy
    empty_mask, empty_n, empty_sizes = g.small_component_mask_xy(np.zeros((0, 2)), 0.05, 3)
    assert empty_mask.size == 0 and empty_n == 0 and empty_sizes == []

    cluster = np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01], [1.0, 1.0]])
    small_mask, n_comp, sizes = g.small_component_mask_xy(cluster, connect_radius=0.02, min_component_size=3)
    assert small_mask.tolist() == [False, False, False, True]
    assert n_comp == 2 and sorted(sizes) == [1, 3]

    # axis projection
    assert g.axis_plane_indices("xy") == (0, 1)
    assert g.axis_plane_indices("invalid") is None
    np.testing.assert_allclose(g.project_vector_to_plane(np.array([3.0, 4.0, 10.0]), (0, 1)), [0.6, 0.8, 0.0])
    assert g.project_vector_to_plane(np.array([0.0, 0.0, 5.0]), (0, 1)) is None

    # quad / rect polygons
    unordered = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=float)
    poly = g.quad_polygon_from_xy(unordered)
    assert poly.is_valid and abs(poly.area - 1.0) < 1e-9

    rect_poly, err = g.rect_polygon_from_points_or_bounds(rect_bounds=[0, 0, 2, 3])
    assert err is None and abs(rect_poly.area - 6.0) < 1e-9
    bad_poly, bad_err = g.rect_polygon_from_points_or_bounds(rect_points=[[0, 0], [1, 1]])
    assert bad_poly is None and bad_err is not None
    missing_poly, missing_err = g.rect_polygon_from_points_or_bounds()
    assert missing_poly is None and missing_err is not None

    # quaternion_world_axis (90 deg around Z)
    q90z = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    np.testing.assert_allclose(g.quaternion_world_axis(q90z, "x"), [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(g.quaternion_world_axis(q90z, "y"), [-1.0, 0.0, 0.0], atol=1e-9)
    assert g.quaternion_world_axis([0.0, 0.0, 0.0, 0.0], "x") is None
    with pytest.raises(ValueError):
        g.quaternion_world_axis(q90z, "z")


def test_func_parser_spatial_and_task_predicates():
    from env.reward_manager.func_parser import Func_Parser

    fp = Func_Parser(num_envs=1)
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    q_yaw90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])

    class _FakeFluid:
        init_pos = [0.0, 0.0, 0.0]
        init_ori = [1.0, 0.0, 0.0, 0.0]

        def get_particle_positions(self):
            # 3 particles inside cup B (at x=1.0), 1 scattered outside particle at (5,5,0)
            return [np.array([[1.0, 0.0, 0.1], [1.01, 0.0, 0.1], [0.99, 0.0, 0.1], [5.0, 5.0, 0.0]])]

    class _FakeArticulation:
        def __init__(self, pos):
            self.pos = pos

        def get_joint_info(self, _name):
            return {"position": self.pos, "lower": 0.0, "upper": 1.0}

    art = _FakeArticulation(0.98)
    fluid = _FakeFluid()

    lm = _StubLayoutManager(
        poses={
            (0, "obj_a"): (np.array([0.0, 0.0, 0.12]), q_id),
            (0, "obj_b"): (np.array([0.0, 0.0, 0.0]), q_yaw90),
            (0, "cup_b"): (np.array([1.0, 0.0, 0.1]), q_id),
            (0, "fluid_a"): (np.array([0.0, 0.0, 0.0]), q_id),
            (0, "door"): (np.array([0.0, 0.0, 0.0]), q_id),
            (0, "block"): (np.array([0.2, 0.0, 0.025]), q_id),
            (0, "mark"): (np.array([0.2, 0.0, 0.0]), q_id),
        },
        bboxes={
            (0, "obj_b"): _unit_box(0.5),
            (0, "cup_b"): _unit_box(0.2),
        },
        metadata={
            (0, "obj_b"): {},
            (0, "door"): {"passive": {"functional": {"handle": {"parent_joint": "j0"}}}},
        },
        objects={
            (0, "obj_a"): object(),
            (0, "obj_b"): object(),
            (0, "fluid_a"): fluid,
            (0, "door"): art,
        },
        fpoints={
            (0, "obj_b", "rect"): [
                [-0.5, -0.5, 0.0, 1, 0, 0, 0],
                [0.5, -0.5, 0.0, 1, 0, 0, 0],
                [0.5, 0.5, 0.0, 1, 0, 0, 0],
                [-0.5, 0.5, 0.0, 1, 0, 0, 0],
            ]
        },
    )
    fp.layout_manager = lm
    fp.pre_state[0]["obj_a"] = {"pose": np.array([0.0, 0.0, 0.0, 1, 0, 0, 0])}

    # Step cache prevents duplicate pose lookups
    fp.begin_step_cache()
    assert fp.is_lift({"env_idx": 0, "label": "obj_a", "z_threshold": 0.05}) == 1.0
    assert fp.is_not_lift({"env_idx": 0, "label": "obj_a", "z_threshold": 0.05}) == 0.0
    assert lm.pose_calls == 1
    fp.clear_step_cache()

    assert fp.is_A_in_B({"env_idx": 0, "label_A": "obj_a", "label_B": "obj_b"}) == 1.0
    assert (
        fp.is_A_bbox_cover_rect_region({"env_idx": 0, "label_A": "obj_b", "rect_bounds": [-0.2, -0.2, 0.2, 0.2]}) == 1.0
    )
    assert (
        fp.is_pointA_in_B_functional_bbox(
            {"env_idx": 0, "label_A": "obj_a", "label_B": "obj_b", "B_functional_tag": "rect"}
        )
        == 1.0
    )
    assert (
        fp.is_axis_aligned(
            {
                "env_idx": 0,
                "label_A": "obj_b",
                "axis_A": [1, 0, 0],
                "world_axis": [0, 1, 0],
                "align_threshold": 1.0,
                "project_plane": "xy",
            }
        )
        == 1.0
    )
    assert fp.is_A_on_B_left({"env_idx": 0, "label_A": "obj_a", "label_B": "cup_b", "x_threshold": 0.5}) == 1.0
    assert fp.is_A_on_B_right({"env_idx": 0, "label_A": "cup_b", "label_B": "obj_a", "x_threshold": 0.5}) == 1.0

    # Fluid task predicate with scattered outlier ignored
    assert (
        fp.is_A_fluid_in_B(
            {
                "env_idx": 0,
                "label_A": "fluid_a",
                "label_B": "cup_b",
                "ignore_scattered": True,
                "scatter_connect_radius": 0.05,
                "scatter_min_component_size": 3,
                "max_ignore_ratio": 0.5,
                "percentage_threshold": 0.9,
            }
        )
        == 1.0
    )

    # Joint transition task predicate
    assert fp.is_joint_position_above_ratio({"env_idx": 0, "label": "door", "tag": "handle", "percentage": 0.9}) == 1.0
    assert (
        fp.is_joint_position_ratio_change_from_above_to_below({"env_idx": 0, "label": "door", "tag": "handle"}) == 0.0
    )
    art.pos = 0.2
    assert fp.is_joint_position_below_ratio({"env_idx": 0, "label": "door", "tag": "handle", "percentage": 0.5}) == 1.0
    assert (
        fp.is_joint_position_ratio_change_from_above_to_below({"env_idx": 0, "label": "door", "tag": "handle"}) == 1.0
    )

    # Block task predicates + sticky lift tracking
    assert (
        fp.is_block_placed_on(
            {"env_idx": 0, "label": "block", "mark": "mark", "size": [0.05, 0.05, 0.05], "table_z": 0.0, "radius": 0.02}
        )
        == 1.0
    )
    assert (
        fp.is_block_never_lifted(
            {"env_idx": 0, "label": "block", "size": [0.05, 0.05, 0.05], "table_z": 0.0, "max_lift": 0.02}
        )
        == 1.0
    )
    lm.poses[(0, "block")] = (np.array([0.2, 0.0, 0.10]), q_id)
    assert (
        fp.is_block_never_lifted(
            {"env_idx": 0, "label": "block", "size": [0.05, 0.05, 0.05], "table_z": 0.0, "max_lift": 0.02}
        )
        == 0.0
    )
    lm.poses[(0, "block")] = (np.array([0.2, 0.0, 0.025]), q_id)
    # Sticky peak remains violated even after lowering back onto the table
    assert (
        fp.is_block_never_lifted(
            {"env_idx": 0, "label": "block", "size": [0.05, 0.05, 0.05], "table_z": 0.0, "max_lift": 0.02}
        )
        == 0.0
    )
    assert fp.is_true({"env_idx": 0, "fn": lambda idx: idx == 0}) == 1.0


# ---------------------------------------------------------------------------
# 3B: env/environment/ extracted helpers (sim_config + task_lifecycle)
# ---------------------------------------------------------------------------


def test_sim_config_resolution_and_newton_defaults():
    from env.environment import sim_config

    base = {"a": 1, "b": 2}
    assert sim_config.resolve_sim_section(base, None) == {"a": 1, "b": 2}
    merged = sim_config.resolve_sim_section(base, {"b": 20, "c": 30})
    assert merged == {"a": 1, "b": 20, "c": 30}
    assert base == {"a": 1, "b": 2}  # input dict untouched

    target = SimpleNamespace()
    sim_config.apply_physx_settings(target, {"solver_type": 2, "enable_ccd": True})
    assert target.solver_type == 2 and target.enable_ccd is True

    shape = sim_config.newton_shape_defaults(dt=1 / 60, num_substeps=2, overrides={"ke": 999.0})
    timeconst = 2 * (1 / 60) / 2
    assert shape["ke"] == 999.0
    assert np.isclose(shape["kd"], 2 / timeconst)

    solver_type, solver_kw, shape_kw, newton_kw = sim_config.resolve_newton_cfg_args(
        {"device": "cuda:0", "num_substeps": 4, "solver": {"njmax": 8000}},
        dt=1 / 60,
        solver_env_override="",
    )
    assert solver_type == "mujoco_warp"
    assert solver_kw["njmax"] == 8000 and solver_kw["cone"] == "elliptic"
    assert "device" not in newton_kw and newton_kw["num_substeps"] == 4
    assert np.isclose(shape_kw["ke"], (1 / (2 * (1 / 60) / 4)) ** 2)

    steel_type, steel_kw, _, _ = sim_config.resolve_newton_cfg_args(
        {"steel": {"iters": 12}},
        dt=1 / 60,
        solver_env_override="steel",
    )
    assert steel_type == "steel" and steel_kw == {"iters": 12}


def test_task_lifecycle_helpers_and_camera_soft_reset():
    from env.environment import task_lifecycle

    fake_oc, fake_oc_dc = _make_fake_omegaconf()
    with patch.dict(sys.modules, {"omegaconf": fake_oc, "omegaconf.dictconfig": fake_oc_dc}):
        cfg = fake_oc.OmegaConf.create(
            {
                "camera": {
                    "cam_head": {"camera": {"type": "rgb"}},
                    "cam_wrist": {"camera": {"type": "rgb"}},
                    "annotator": {"common": {"enabled": True}},
                },
                "eval_cfg": {
                    "observation": {
                        "vision": {"cameras": ["cam_head"], "depth": ["cam_head"], "approximate_depth": True}
                    }
                },
            }
        )
        task_lifecycle.keep_only_cameras(cfg)
        assert "cam_head" in cfg.camera and "cam_wrist" not in cfg.camera and "annotator" in cfg.camera
        assert task_lifecycle.resolve_depth_camera_selection(cfg) is True

        with pytest.raises(ValueError, match="unknown cameras"):
            task_lifecycle.keep_only_cameras(cfg, keep=["cam_missing"])

    # robot_reset_settled checks driven joint indices only (passive wheel vel ignored)
    art = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=np.array([[0.0, 0.1, 100.0]]),
            joint_pos_target=np.array([[0.0, 0.1, 0.0]]),
            joint_vel=np.array([[0.001, 0.002, 5.0]]),
        )
    )
    rm = SimpleNamespace(
        robot_key=[art],
        robot_list=[SimpleNamespace(arm_joint_indices=[0], gripper_joint_indices=[1])],
    )
    assert task_lifecycle.robot_reset_settled(rm) is True
    art.data.joint_vel[0, 0] = 0.5
    assert task_lifecycle.robot_reset_settled(rm) is False
    assert task_lifecycle.robot_reset_settled(SimpleNamespace(robot_key=[])) is False

    # settle_robot_after_reset early-stops at check interval
    step_count = 0

    def sim_step(render=False):
        nonlocal step_count
        assert render is False
        step_count += 1

    ran = task_lifecycle.settle_robot_after_reset(sim_step, lambda: step_count >= 40, max_steps=100, check_interval=20)
    assert ran == 40

    # reset_episode_sensors preserves call order, layout_offsets, and 3-channel RGB soft-reset idempotence
    events = []
    cam_mgr = SimpleNamespace(layout_offsets=None, reset=lambda: events.append(("camera", cam_mgr.layout_offsets)))
    cap_mgr = SimpleNamespace(reset=lambda: events.append(("capture", None)))
    lidar_mgr = SimpleNamespace(reset=lambda: events.append(("lidar", None)))
    task_lifecycle.reset_episode_sensors(cam_mgr, cap_mgr, lidar_manager=lidar_mgr, camera_offsets=[{"x": 1.0}])
    assert events == [("camera", [{"x": 1.0}]), ("capture", None), ("lidar", None)]

    # Verify TiledCaptureManager 3-channel RGB soft-reset works seamlessly with reset_episode_sensors
    created_views = []
    allocated_shapes = []

    class _FakeCV:
        def __init__(self, paths, camera_resolution, output_annotators):
            self._render_product = SimpleNamespace(destroy=lambda: None)
            self._render_product_path = "/rp/0"
            created_views.append((list(paths), tuple(camera_resolution), list(output_annotators)))

        def _clean_up_tiled_sensor(self):
            self._render_product = None

    fake_cv_mod = ModuleType("env.camera_manager.capture.camera_view")
    fake_cv_mod.CameraView = _FakeCV
    fake_cv_mod.ANNOTATOR_SPEC = {"rgb": {"name": "rgba", "channels": 4, "output_channels": 3, "dtype": "u8"}}
    fake_wp = ModuleType("warp")
    fake_wp.zeros = lambda shape, dtype=None, device=None: allocated_shapes.append(shape) or {"shape": shape}
    fake_carb = ModuleType("carb")
    fake_carb.settings = SimpleNamespace(get_settings=lambda: SimpleNamespace(get=lambda _k: 0))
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
        "omegaconf": fake_oc,
        "torch": SimpleNamespace(device=str),
    }
    sys.modules.pop("env.camera_manager.capture.tiled_capture_manager", None)
    with patch.dict(sys.modules, stubs):
        from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager

        cam0 = SimpleNamespace(prim_path="/World/env0/cam_head", _resolution=(32, 24))
        cm = SimpleNamespace(cameras=[[cam0]], camera_names=[["cam_head"]], layout_offsets=None, reset=lambda: None)
        tcm = TiledCaptureManager(
            num_envs=1,
            config=fake_oc.OmegaConf.create({"annotator": {"common": {"enabled": True, "rgb": {"type": "rgb"}}}}),
            camera_manager=cm,
            device="cpu",
        )
        tcm.initialize(sim=None)
        task_lifecycle.reset_episode_sensors(cm, tcm, camera_offsets=[{"offset": [0, 0, 0]}])
        task_lifecycle.reset_episode_sensors(cm, tcm, camera_offsets=[{"offset": [0, 0, 0.1]}])
        assert len(created_views) == 1
        assert allocated_shapes == [(1, 24, 32, 3)]
        assert cm.layout_offsets == [{"offset": [0, 0, 0.1]}]

    # layout_entries, layout_init_joints, sync_granular_visuals, propagate_env_seeds, close_task_managers
    sm = SimpleNamespace(
        layout_manager=SimpleNamespace(
            saved_layouts=[{"Robot": {"init_joint_pos": [0.1, 0.2]}, "Camera": {"dx": 0.1}}]
        ),
        _fluid_objects=[{"beans": SimpleNamespace(sync_fabric_visuals=lambda: events.append(("sync_beans", None)))}],
    )
    assert task_lifecycle.layout_entries(sm, 1, "Camera") == [{"dx": 0.1}]
    assert task_lifecycle.layout_init_joints(sm, 1) == [[0.1, 0.2]]
    events.clear()
    task_lifecycle.sync_granular_visuals(sm)
    assert events == [("sync_beans", None)]

    seed_calls = []

    def mk_seed_mgr(tag):
        return SimpleNamespace(update_env_seeds=lambda s: seed_calls.append((tag, s)))

    task_lifecycle.propagate_env_seeds(
        [42],
        scene_manager=mk_seed_mgr("scene"),
        robot_manager=mk_seed_mgr("robot"),
        camera_manager=None,
    )
    assert seed_calls == [("scene", [42]), ("robot", [42])]

    close_order = []

    def mk_close(tag, method):
        return SimpleNamespace(**{method: lambda: close_order.append(tag)})

    task_lifecycle.close_task_managers(
        mk_close("robot", "close"),
        mk_close("scene", "close"),
        mk_close("camera", "destroy"),
        mk_close("capture", "destroy"),
        lidar_manager=mk_close("lidar", "destroy"),
    )
    assert close_order == ["lidar", "capture", "camera", "robot", "scene"]


# ---------------------------------------------------------------------------
# 3C: env/backends/contracts.py structural conformance & AST parity
# ---------------------------------------------------------------------------


def test_backend_contracts_protocol_and_ast_conformance():
    from env.backends.contracts import (
        SCENE_MANAGER_METHODS,
        SIM_BACKEND_METHODS,
        BaseSceneManager,
        SimBackend,
        missing_contract_methods,
    )

    class _DummyBackend:
        config = None
        device = "cpu"
        use_fabric = False
        sim = None
        env_seeds = None

        def launch_sim(self, config):
            pass

        def render(self):
            pass

        def sim_step(self, render=True):
            pass

        def reset(self, seed=None, options=None):
            pass

        def close(self):
            pass

        def update_seed(self, seed=None):
            pass

        def get_env_seed(self, env_id):
            return None

        def _setup_scene(self, sim):
            pass

        def _reset_idx(self, env, env_ids=None):
            pass

        def _post_setup_scene(self, sim):
            pass

    class _DummySceneManager:
        num_envs = 1
        device = "cpu"
        env_spacing = 2.0
        use_fabric = False
        sim = None
        layout_manager = None

        def is_path_taken(self, prim_path):
            return False

        def update_env_seeds(self, seeds):
            pass

        def initialize(self, sim):
            pass

        def post_init(self):
            pass

        def reload_scene(self):
            pass

        def reload_envs(self, env_ids):
            pass

        def apply_saved_poses(self, env_idx_list):
            pass

        def reload_env_scene(self, env_id, object_types=None):
            pass

        def spawn_scene_objects(self, env_id, exclude_types=None):
            pass

        def spawn_category_objects(self, env_id, cat_name, cat_cfg, exclude_types=None):
            pass

        def clear_scene_objects(self, env_id, exclude_types=None):
            pass

        def relocate_stale_objects(self, env_id, obj_types=None):
            pass

        def is_global_config_key(self, key):
            return False

        def get_objects(self, env_ids=None, object_name=None, object_type=None):
            return {}

        def close(self):
            pass

    assert isinstance(_DummyBackend(), SimBackend)
    assert isinstance(_DummySceneManager(), BaseSceneManager)
    assert missing_contract_methods(_DummyBackend, SIM_BACKEND_METHODS) == []
    assert missing_contract_methods(_DummySceneManager, SCENE_MANAGER_METHODS) == []
    assert not isinstance(object(), SimBackend)
    assert not isinstance(object(), BaseSceneManager)
    assert missing_contract_methods(object, SIM_BACKEND_METHODS) == list(SIM_BACKEND_METHODS)

    # AST verification across Isaac and MuJoCo backend classes (works without Isaac/MuJoCo installed)
    seed_methods = _ast_class_methods(ROOT / "env/environment/seed_config.py", "SeedConfigMixin")
    isaac_env_methods = {**seed_methods, **_ast_class_methods(ROOT / "env/environment/base_env.py", "BaseEnv")}
    mj_env_methods = {**seed_methods, **_ast_class_methods(ROOT / "env/backends/mujoco/base_env.py", "MujocoBaseEnv")}
    for name in SIM_BACKEND_METHODS:
        assert name in isaac_env_methods, f"BaseEnv missing {name}"
        assert name in mj_env_methods, f"MujocoBaseEnv missing {name}"
        assert _ast_signature(isaac_env_methods[name])[:2] == _ast_signature(mj_env_methods[name])[:2], (
            f"SimBackend signature mismatch for {name}"
        )

    isaac_sm_methods = _ast_class_methods(ROOT / "env/scene_manager/scene_manager.py", "SceneManager")
    mj_sm_methods = _ast_class_methods(ROOT / "env/backends/mujoco/scene_manager.py", "MujocoSceneManager")
    for name in SCENE_MANAGER_METHODS:
        assert name in isaac_sm_methods, f"SceneManager missing {name}"
        assert name in mj_sm_methods, f"MujocoSceneManager missing {name}"
        assert _ast_signature(isaac_sm_methods[name])[:2] == _ast_signature(mj_sm_methods[name])[:2], (
            f"BaseSceneManager signature mismatch for {name}"
        )

    # Verify live MuJoCo class conformance if optional runtime deps are installed
    try:
        from env.backends.mujoco.base_env import MujocoBaseEnv
        from env.backends.mujoco.scene_manager import MujocoSceneManager
    except ImportError:
        return

    assert missing_contract_methods(MujocoBaseEnv, SIM_BACKEND_METHODS) == []
    assert missing_contract_methods(MujocoSceneManager, SCENE_MANAGER_METHODS) == []
