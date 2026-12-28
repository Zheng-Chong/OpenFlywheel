"""CPU unit tests for Multi-Backend Phase 3:
- Cross-backend benchmark comparison suite (scripts/benchmarks/backend_compare.py)
- Thin Isaac Sim protocol adapters (env/backends/isaacsim/)
- Vertical physics domain interfaces & Genesis opt-in continuum boundary
- Registry runtime hooks & cleanup of scattered sim_backend special-cases
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import sim_backend  # noqa: E402
from env.assets.resolver import AssetResolver  # noqa: E402
from env.backends import contracts, protocol, registry  # noqa: E402
from env.backends.genesis.continuum import (  # noqa: E402
    EXPERIMENTAL_ENV_VAR,
    GenesisClothObject,
    GenesisContinuumAdapter,
    GenesisDeformableObject,
    GenesisFluidObject,
)
from env.backends.isaacsim import (  # noqa: E402
    IsaacCameraHandleAdapter,
    IsaacContactSensorAdapter,
    IsaacContinuumAdapter,
    IsaacRobotHandleAdapter,
    IsaacSceneObjectAdapter,
    IsaacWorldAdapter,
    wrap_isaac_handle,
)
from scripts.benchmarks import backend_compare as bc  # noqa: E402

# ---------------------------------------------------------------------------
# 1. sim_backend metadata helpers & vertical domain solvers
# ---------------------------------------------------------------------------


def test_sim_backend_phase3_helpers_and_domain_solvers(monkeypatch):
    monkeypatch.delenv(sim_backend.OFW_ENV_VAR, raising=False)
    monkeypatch.delenv(sim_backend.ENV_VAR, raising=False)

    assert sim_backend.uses_physx("isaacsim") is True
    assert sim_backend.uses_physx("isaaclab_newton") is False
    assert sim_backend.uses_newton("isaaclab_newton") is True
    assert sim_backend.uses_newton("isaacsim") is False
    assert sim_backend.uses_newton("genesis") is False

    assert sim_backend.default_device("mujoco") == "cpu"
    assert sim_backend.default_device("genesis") == "cuda:0"
    assert sim_backend.default_device("isaacsim") == "cuda:0"

    assert sim_backend.supports("rtx_lidar", "isaacsim") is True
    assert sim_backend.supports("rtx_lidar", "genesis") is False
    assert sim_backend.supports("physx_monitor", "isaacsim") is True
    assert sim_backend.supports("physx_monitor", "isaaclab_newton") is False
    assert sim_backend.supports("physx_monitor", "mujoco") is False
    assert sim_backend.supports("physx_monitor", "genesis") is False

    # Production vs experimental vertical physics domain solvers
    assert sim_backend.domain_solver("fluid", "isaacsim") == "physx_pbd"
    assert sim_backend.domain_solver("cloth", "isaacsim") == "physx_pbd"
    assert sim_backend.domain_solver("deformable", "isaacsim") == "physx_fem"
    assert sim_backend.domain_solver("fluid", "genesis") is None
    assert sim_backend.domain_solver("fluid", "genesis", include_experimental=True) == "sph"
    assert sim_backend.domain_solver("cloth", "genesis", include_experimental=True) == "pbd"
    assert sim_backend.domain_solver("deformable", "genesis", include_experimental=True) == "fem"
    assert sim_backend.domain_solver("granular", "genesis", include_experimental=True) == "mpm"
    assert sim_backend.domain_solver("fluid", "mujoco", include_experimental=True) is None


# ---------------------------------------------------------------------------
# 2. Thin Isaac Sim adapters & Protocol conformance
# ---------------------------------------------------------------------------


def test_isaac_thin_adapters_satisfy_unified_protocols(monkeypatch):
    from env.environment import isaaclab_compat

    # Simulate IsaacLab 2 (wxyz)
    monkeypatch.setenv(sim_backend.OFW_ENV_VAR, "isaacsim")
    monkeypatch.setenv(sim_backend.ENV_VAR, "isaacsim")
    monkeypatch.setattr(isaaclab_compat, "quats_are_xyzw", lambda: False)

    calls: list[str] = []

    raw_art = SimpleNamespace(
        num_instances=2,
        joint_names=["j0", "j1"],
        body_names=["base", "ee"],
        data=SimpleNamespace(default_joint_pos=np.array([[0.1, -0.2]])),
        root_physx_view="physx_view",
        find_joints=lambda keys, joint_subset=None, preserve_order=False: ([0], ["j0"]),
        find_bodies=lambda keys, preserve_order=False: ([1], ["ee"]),
        set_joint_position_target=lambda t, joint_ids=None, env_ids=None: calls.append("pos_tgt"),
        set_joint_velocity_target=lambda t, joint_ids=None, env_ids=None: calls.append("vel_tgt"),
        write_joint_state_to_sim=lambda p, v, joint_ids=None, env_ids=None: calls.append("write_state"),
        reset=lambda env_ids=None: calls.append("reset"),
        write_data_to_sim=lambda: calls.append("write_data"),
        update=lambda dt: calls.append(f"update:{dt}"),
    )
    robot = wrap_isaac_handle(raw_art, "robot")
    assert isinstance(robot, IsaacRobotHandleAdapter)
    assert isinstance(robot, protocol.RobotHandle)
    assert contracts.missing_contract_methods(robot, protocol.ROBOT_HANDLE_METHODS) == []
    assert robot.num_instances == 2
    np.testing.assert_allclose(robot.default_joint_pos(), [[0.1, -0.2]])
    robot.set_joint_position_target([0.0, 0.0])
    robot.set_joint_velocity_target([0.0, 0.0])
    robot.write_joint_state_to_sim([0.0], [0.0])
    robot.reset()
    robot.write_data_to_sim()
    robot.update(0.01)
    assert calls == ["pos_tgt", "vel_tgt", "write_state", "reset", "write_data", "update:0.01"]

    # Scene object adapter: real isaacsim.core SingleRigidPrim ALWAYS uses wxyz even under IsaacLab 3!
    monkeypatch.setattr(isaaclab_compat, "quats_are_xyzw", lambda: True)
    pose_store = {"t": np.array([0.4, 0.0, 0.8]), "q": np.array([1.0, 0.0, 0.0, 0.0])}  # wxyz identity

    raw_obj = SimpleNamespace(
        prim_path="/World/envs/env_0/Rigid/cup/cup_0",
        default_pos=[0.4, 0.0, 0.8],
        default_ori=[1.0, 0.0, 0.0, 0.0],
        get_local_pose=lambda: (pose_store["t"], pose_store["q"]),
        get_world_pose=lambda: (pose_store["t"] + np.array([1.0, 0.0, 0.0]), pose_store["q"]),
        get_state=lambda is_relative=False: {"root_pose": np.zeros(7)},
        set_local_pose=lambda translation=None, orientation=None: pose_store.update(
            {
                "t": np.asarray(translation) if translation is not None else pose_store["t"],
                "q": np.asarray(orientation) if orientation is not None else pose_store["q"],
            }
        ),
        sample_mesh_vertices=lambda: (np.zeros((8, 3)), np.zeros((8, 3)), np.zeros(3), np.array([1, 0, 0, 0])),
        get_bbox=lambda is_relative=True: np.zeros((2, 3)),
    )
    obj = wrap_isaac_handle(raw_obj, "object")
    assert isinstance(obj, IsaacSceneObjectAdapter)
    assert isinstance(obj, protocol.SceneObjectHandle)
    assert contracts.missing_contract_methods(obj, protocol.SCENE_OBJECT_METHODS) == []
    _, q_wxyz = obj.get_local_pose()
    np.testing.assert_allclose(q_wxyz, [1.0, 0.0, 0.0, 0.0])
    obj.relocate_offscreen()
    assert obj.get_local_pose()[0][0] >= 100000.0
    obj.apply_saved_pose()
    np.testing.assert_allclose(obj.get_local_pose()[0], [0.4, 0.0, 0.8])
    # Must NOT double-permute wxyz -> xyzw on real isaacsim.core SingleRigidPrim!
    np.testing.assert_allclose(pose_store["q"], [1.0, 0.0, 0.0, 0.0])

    # Explicit quat_order="xyzw" still converts raw Warp/xyzw pose providers cleanly
    xyzw_store = {"t": np.zeros(3), "q": np.array([0.0, 0.0, 0.0, 1.0])}
    raw_xyzw = SimpleNamespace(
        prim_path="/World/envs/env_0/Rigid/raw_xyzw",
        get_local_pose=lambda: (xyzw_store["t"], xyzw_store["q"]),
        get_world_pose=lambda: (xyzw_store["t"], xyzw_store["q"]),
        set_local_pose=lambda translation=None, orientation=None: xyzw_store.update(
            {"q": np.asarray(orientation) if orientation is not None else xyzw_store["q"]}
        ),
    )
    xyzw_obj = IsaacSceneObjectAdapter(raw_xyzw, quat_order="xyzw")
    np.testing.assert_allclose(xyzw_obj.get_local_pose()[1], [1.0, 0.0, 0.0, 0.0])
    xyzw_obj.set_local_pose(orientation=np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(xyzw_store["q"], [0.0, 0.0, 0.0, 1.0])

    # Camera adapter (real isaacsim.sensors.camera.Camera returns wxyz)
    raw_cam = SimpleNamespace(
        name="cam_head",
        get_clipping_range=lambda: (0.05, 50.0),
        get_local_pose=lambda: (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])),
        get_world_pose=lambda: (np.ones(3), np.array([1.0, 0.0, 0.0, 0.0])),
    )
    cam = wrap_isaac_handle(raw_cam, "camera")
    assert isinstance(cam, IsaacCameraHandleAdapter)
    assert isinstance(cam, protocol.CameraHandle)
    assert cam.clipping_range == (0.05, 50.0)
    np.testing.assert_allclose(cam.get_world_pose()[1], [1.0, 0.0, 0.0, 0.0])

    # Contact sensor adapter bridges sensor.data.net_forces_w
    raw_sensor = SimpleNamespace(
        body_names=["pad_l", "pad_r"],
        data=SimpleNamespace(net_forces_w=np.array([[[0.0, 0.0, 9.8]]])),
    )
    sensor = wrap_isaac_handle(raw_sensor, "contact")
    assert isinstance(sensor, IsaacContactSensorAdapter)
    assert isinstance(sensor, protocol.ContactSensorHandle)
    assert float(sensor.net_forces_w[0, 0, 2]) == pytest.approx(9.8)

    # World adapter
    stepped = {"n": 0}
    raw_sim = SimpleNamespace(
        sim=SimpleNamespace(current_time=1.25),
        sim_step=lambda render=False: stepped.__setitem__("n", stepped["n"] + 1),
    )
    world = wrap_isaac_handle(raw_sim, "world")
    assert isinstance(world, IsaacWorldAdapter)
    assert isinstance(world, protocol.SimWorldHandle)
    assert world.current_time == pytest.approx(1.25)
    assert world.compile() is False
    world.step()
    assert stepped["n"] == 1

    with pytest.raises(ValueError, match="unknown Isaac handle kind"):
        wrap_isaac_handle(raw_sim, "invalid")


def test_registry_runtime_hooks_and_continuum_dispatch(monkeypatch):
    # Registry routes isaacsim through thin env.backends.isaacsim.task_env
    assert registry._TASK_ENV_REGISTRY[sim_backend.ISAACSIM] == "env.backends.isaacsim.task_env:IsaacTaskEnv"
    assert set(registry.list_registered_backends()) == set(sim_backend.BACKENDS)

    # Genesis runtime hook sets PYOPENGL_PLATFORM without importing mujoco
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    assert registry.prepare_backend_runtime("genesis") == "egl"
    assert registry.prepare_backend_runtime("isaacsim") is None

    # Continuum adapter registry
    isaac_cont = registry.get_continuum_adapter("isaacsim")
    assert isinstance(isaac_cont, IsaacContinuumAdapter)
    assert isinstance(isaac_cont, protocol.ContinuumDomainAdapter)
    assert {"fluid", "cloth", "deformable"} <= set(isaac_cont.supported_domains())

    gen_cont = registry.get_continuum_adapter("genesis")
    assert isinstance(gen_cont, GenesisContinuumAdapter)
    assert isinstance(gen_cont, protocol.ContinuumDomainAdapter)
    assert gen_cont.supported_domains() == ()

    with pytest.raises(NotImplementedError, match="no vertical continuum domain adapter"):
        registry.get_continuum_adapter("mujoco")


# ---------------------------------------------------------------------------
# 3. Vertical physics domain specs & Genesis opt-in continuum boundary
# ---------------------------------------------------------------------------


def test_continuum_material_spec_validation():
    spec = protocol.ContinuumMaterialSpec(
        domain="deformable",
        solver="fem",
        density=1100.0,
        youngs_modulus=5e4,
        poissons_ratio=0.35,
        extra=(("damping", 0.05),),
    )
    assert spec.extra_dict() == {"damping": 0.05}

    with pytest.raises(ValueError, match="unknown continuum domain"):
        protocol.ContinuumMaterialSpec(domain="rigid")
    with pytest.raises(ValueError, match="density must be positive"):
        protocol.ContinuumMaterialSpec(domain="fluid", density=0.0)
    with pytest.raises(ValueError, match="poissons_ratio"):
        protocol.ContinuumMaterialSpec(domain="deformable", poissons_ratio=0.5)
    with pytest.raises(ValueError, match="particle_size"):
        protocol.ContinuumMaterialSpec(domain="fluid", particle_size=-0.01)


def test_genesis_continuum_adapter_opt_in_and_mock_handles(monkeypatch):
    monkeypatch.delenv(EXPERIMENTAL_ENV_VAR, raising=False)

    class _FakeContinuumEnt:
        def __init__(self, pts):
            self._pts = np.asarray(pts, dtype=np.float32)
            self._vel = np.zeros_like(self._pts)
            self.fixed = []

        def get_particles_pos(self):
            return self._pts

        def get_particles_vel(self):
            return self._vel

        def set_particles_pos(self, arr):
            self._pts = np.asarray(arr, dtype=np.float32)

        def fix_particles(self, indices):
            self.fixed = list(indices)

        def get_state(self):
            return SimpleNamespace(pos=self._pts, vel=self._vel)

        def set_position(self, arr):
            self._pts = np.asarray(arr, dtype=np.float32)

    class _FakeScene:
        def __init__(self):
            self.calls = []

        def add_entity(self, morph=None, material=None):
            self.calls.append((morph, material))
            return _FakeContinuumEnt(np.ones((12, 3), dtype=np.float32))

    fake_gs = SimpleNamespace(
        materials=SimpleNamespace(
            SPH=SimpleNamespace(Liquid=lambda **kw: ("sph", kw)),
            MPM=SimpleNamespace(Liquid=lambda **kw: ("mpm", kw)),
            PBD=SimpleNamespace(Cloth=lambda **kw: ("pbd", kw)),
            FEM=SimpleNamespace(Elastic=lambda **kw: ("fem", kw)),
        ),
        morphs=SimpleNamespace(
            Box=lambda **kw: ("box", kw),
            Mesh=lambda **kw: ("mesh", kw),
        ),
    )
    fake_world = SimpleNamespace(scene=_FakeScene(), _gs=fake_gs)

    # Disabled by default -> raises NotImplementedError
    adapter_off = GenesisContinuumAdapter(fake_world)
    assert adapter_off.is_enabled() is False
    fluid_mat = protocol.ContinuumMaterialSpec(domain="fluid", density=1000.0)
    with pytest.raises(NotImplementedError, match=EXPERIMENTAL_ENV_VAR):
        adapter_off.spawn_fluid("/World/envs/env_0/Fluid/water", material=fluid_mat)

    # Opt-in enabled -> returns protocol-conforming Fluid / Cloth / Deformable handles
    adapter_on = GenesisContinuumAdapter(fake_world, experimental=True)
    assert adapter_on.is_enabled() is True
    assert set(adapter_on.supported_domains()) == {"fluid", "cloth", "deformable", "granular"}

    fh = adapter_on.spawn_fluid("/World/envs/env_0/Fluid/water", material=fluid_mat, pos=(0.4, 0.0, 0.8))
    assert isinstance(fh, GenesisFluidObject) and isinstance(fh, protocol.FluidHandle)
    assert contracts.missing_contract_methods(fh, protocol.FLUID_HANDLE_METHODS) == []
    assert fh.get_particle_count() == 12
    assert fh.get_particle_velocities().shape == (12, 3)

    cloth_mat = protocol.ContinuumMaterialSpec(domain="cloth", density=200.0)
    ch = adapter_on.spawn_cloth("/World/envs/env_0/Cloth/towel", material=cloth_mat)
    assert isinstance(ch, GenesisClothObject) and isinstance(ch, protocol.ClothHandle)
    assert contracts.missing_contract_methods(ch, protocol.CLOTH_HANDLE_METHODS) == []
    ch.pin_vertices([0, 3])
    assert ch.get_vertex_count() == 12

    def_mat = protocol.ContinuumMaterialSpec(
        domain="deformable", density=1200.0, youngs_modulus=1e5, poissons_ratio=0.3
    )
    dh = adapter_on.spawn_deformable("/World/envs/env_0/Deformable/sponge", material=def_mat)
    assert isinstance(dh, GenesisDeformableObject) and isinstance(dh, protocol.DeformableHandle)
    assert contracts.missing_contract_methods(dh, protocol.DEFORMABLE_HANDLE_METHODS) == []
    assert dh.get_node_count() == 12


def test_scattered_sim_backend_special_cases_cleaned():
    # Verify key files no longer hardcode backend name string equality for capability/runtime dispatch
    lidar_src = (ROOT / "env" / "lidar_manager" / "lidar_manager.py").read_text(encoding="utf-8")
    assert 'supports("rtx_lidar")' in lidar_src
    assert "sim_backend.current() != sim_backend.ISAACSIM" not in lidar_src

    main_src = (ROOT / "src" / "eval_client" / "main.py").read_text(encoding="utf-8")
    assert 'supports("physx_monitor"' in main_src
    assert "prepare_backend_runtime" in main_src
    assert "from env.backends.mujoco.cameras import default_gl_backend" not in main_src

    eval_env_src = (ROOT / "src" / "eval_client" / "eval_env.py").read_text(encoding="utf-8")
    assert 'supports("physx_monitor")' in eval_env_src
    assert "sim_backend.current() != sim_backend.ISAACSIM" not in eval_env_src

    resolver_src = (ROOT / "env" / "assets" / "resolver.py").read_text(encoding="utf-8")
    assert "self.backend == sim_backend.GENESIS" not in resolver_src
    assert '"usd" not in self.supported_formats' in resolver_src

    # Verify AST of Isaac files uses uses_newton() rather than repeated == ISAACLAB_NEWTON
    for rel in (
        "env/environment/base_env.py",
        "env/environment/isaac/isaac_rl_env.py",
        "env/scene_manager/scene_manager.py",
        "env/scene_manager/objects/granular.py",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "sim_backend.uses_newton()" in txt
        assert "sim_backend.current() == sim_backend.ISAACLAB_NEWTON" not in txt
        ast.parse(txt)

    # Also verify AssetResolver still auto-compiles for genesis (since "usd" not in genesis formats)
    assert "usd" not in AssetResolver("genesis").supported_formats
    assert "usd" in AssetResolver("mujoco").supported_formats


# ---------------------------------------------------------------------------
# 4. Cross-backend benchmark comparison suite (scripts/benchmarks/backend_compare.py)
# ---------------------------------------------------------------------------


def test_visual_diff_and_depth_diff_edge_cases():
    # Identical uint8 RGB -> MAE 0, RMSE 0, PSNR inf, SSIM 1.0
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    same = bc.compute_image_diff(img, img.copy())
    assert same["mae"] == 0.0
    assert same["rmse"] == 0.0
    assert math.isinf(same["psnr_db"])
    assert same["ssim"] == pytest.approx(1.0, abs=1e-5)

    # Float [0, 1] RGBA compared against uint8 RGB
    rgba_f = np.concatenate([img.astype(np.float32) / 255.0, np.ones((32, 32, 1), dtype=np.float32)], axis=-1)
    same_f = bc.compute_image_diff(img, rgba_f)
    assert same_f["mae"] < 1e-3 and same_f["ssim"] == pytest.approx(1.0, abs=1e-4)

    # Constant-color images should not divide by zero
    flat = np.full((16, 16, 3), 128, dtype=np.uint8)
    flat_diff = bc.compute_image_diff(flat, flat)
    assert flat_diff["ssim"] == pytest.approx(1.0, abs=1e-5)

    # Noisy image -> finite PSNR and SSIM < 1
    noisy = np.clip(img.astype(np.int32) + 25, 0, 255).astype(np.uint8)
    d = bc.compute_image_diff(img, noisy)
    assert d["mae"] > 10.0 and 0.0 < d["psnr_db"] < 40.0 and d["ssim"] < 1.0

    # Shape mismatch raises unless allow_resize=True
    small = img[:16, :16, :]
    with pytest.raises(ValueError, match="shape mismatch"):
        bc.compute_image_diff(img, small)
    resized = bc.compute_image_diff(img, small, allow_resize=True)
    assert "psnr_db" in resized

    # Empty image raises
    with pytest.raises(ValueError, match="empty"):
        bc.compute_image_diff(np.zeros((0, 0, 3)), img)

    # Depth diff with NaN / inf / out-of-range masking
    d_ref = np.array([[1.0, 2.0], [np.nan, 10.0]], dtype=np.float32)
    d_cand = np.array([[1.1, 2.2], [1.5, 0.0]], dtype=np.float32)
    dd = bc.compute_depth_diff(d_ref, d_cand, max_depth_m=5.0)
    assert dd["mae_m"] == pytest.approx(0.15, abs=1e-4)
    assert dd["valid_overlap"] == pytest.approx(2.0 / 3.0, abs=1e-3)

    # Zero valid overlap returns None MAE/RMSE (never NaN)
    dd_zero = bc.compute_depth_diff(np.full((4, 4), np.nan), np.ones((4, 4)))
    assert dd_zero["mae_m"] is None and dd_zero["rmse_m"] is None and dd_zero["valid_overlap"] == 0.0


def test_episode_summary_wilson_ci_and_slip_metrics():
    assert bc.wilson_interval_95(0, 0) == (0.0, 0.0)
    lo0, hi0 = bc.wilson_interval_95(0, 10)
    assert lo0 == 0.0 and 0.2 < hi0 < 0.4
    lo1, hi1 = bc.wilson_interval_95(10, 10)
    assert 0.6 < lo1 < 0.8 and hi1 == 1.0

    ep_stats = bc.summarize_episodes(
        [
            {"success": True, "steps": 120},
            {"success": False, "steps": 200},
            {"success": True, "steps": 100},
            {"success": False, "unstable": True, "steps": 15},
        ]
    )
    assert ep_stats["episodes_run"] == 4
    assert ep_stats["episodes_passed"] == 2
    assert ep_stats["unstable_episodes"] == 1
    assert ep_stats["expert_success_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert ep_stats["mean_episode_steps"] == pytest.approx(140.0, abs=1e-2)

    assert bc.compute_slip_metrics([])["slip_rate"] is None
    slip = bc.compute_slip_metrics(
        [
            {"hold_slip_mm": 1.2, "dropped": False},
            {"hold_slip_mm": 8.4, "dropped": False},
            {"hold_slip_mm": 2.0, "dropped": True},
        ],
        slip_threshold_mm=5.0,
    )
    assert slip["grasp_attempts"] == 3
    assert slip["slipped_grasps"] == 2
    assert slip["dropped_grasps"] == 1
    assert slip["slip_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert slip["max_hold_slip_mm"] == pytest.approx(8.4)

    with pytest.raises(ValueError, match="invalid hold_slip_mm"):
        bc.compute_slip_metrics([{"hold_slip_mm": -1.0}])


def test_backend_compare_ingest_matrix_frames_and_cli(tmp_path):
    # 1. Spike report JSON ingestion
    spike_json = tmp_path / "spike_report.json"
    spike_json.write_text(
        json.dumps(
            {
                "pinch_grasp_probe": {"ok": True, "diverged": False, "lift_gain_mm": 98.5, "hold_slip_mm": 1.5},
                "benchmarks": [
                    {
                        "n_envs": 1,
                        "ok": True,
                        "build_s": 135.0,
                        "physics_fps_per_env": 592.36,
                        "physics_total_fps": 592.36,
                        "render_3cam_fps": 111.11,
                        "peak_torch_vram_mib": 3.4,
                        "nvidia_smi_after": {"memory_used_mib": 2564},
                        "robot_pd_probe": {"ran": True, "max_hold_err_rad": 0.0028},
                    },
                    {
                        "n_envs": 64,
                        "ok": True,
                        "build_s": 1.36,
                        "physics_fps_per_env": 533.9,
                        "physics_total_fps": 34169.45,
                        "nvidia_smi_after": {"memory_used_mib": 4619},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 2. Baseline Isaac Sim native run JSON
    isaac_json = tmp_path / "isaac_run.json"
    isaac_json.write_text(
        json.dumps(
            {
                "backend": "isaacsim",
                "solver": "physx",
                "task": "g1d_spike",
                "n_envs": 1,
                "build_s": 42.0,
                "physics_fps_per_env": 120.0,
                "physics_total_fps": 120.0,
                "render_fps": 35.0,
                "nvidia_smi_used_mib": 6500,
                "episodes_run": 10,
                "episodes_passed": 9,
                "expert_success_rate": 0.9,
                "wilson_ci_95": [0.5958, 0.9821],
                "grasp_attempts": 10,
                "slipped_grasps": 1,
                "slip_rate": 0.1,
                "mean_hold_slip_mm": 0.9,
            }
        ),
        encoding="utf-8",
    )

    # 3. Eval result JSON ingestion
    eval_json = tmp_path / "mujoco_eval.json"
    eval_json.write_text(
        json.dumps(
            {
                "sim_backend": "mujoco",
                "task": "g1d_sort_blocks_by_color",
                "total": 5,
                "passed": 4,
                "unstable_nums": 1,
            }
        ),
        encoding="utf-8",
    )

    # 4. Frame directories (.npy RGB & depth) for visual diff
    f_isaac = tmp_path / "frames_isaac"
    f_gen = tmp_path / "frames_genesis"
    f_isaac.mkdir()
    f_gen.mkdir()
    rgb_ref = np.full((16, 16, 3), 100, dtype=np.uint8)
    rgb_cand = np.full((16, 16, 3), 110, dtype=np.uint8)
    np.save(f_isaac / "cam_0_rgb.npy", rgb_ref)
    np.save(f_gen / "cam_0_rgb.npy", rgb_cand)
    np.save(f_isaac / "cam_0_depth.npy", np.full((16, 16), 1.0, dtype=np.float32))
    np.save(f_gen / "cam_0_depth.npy", np.full((16, 16), 1.05, dtype=np.float32))

    out_dir = tmp_path / "compare_out"
    rc = bc.main(
        [
            "--from-reports",
            str(isaac_json),
            str(spike_json),
            str(eval_json),
            "--frames-dir",
            f"isaacsim={f_isaac}",
            "--frames-dir",
            f"genesis={f_gen}",
            "--baseline",
            "isaacsim",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    matrix = json.loads((out_dir / "matrix.json").read_text(encoding="utf-8"))
    md = (out_dir / "matrix.md").read_text(encoding="utf-8")
    assert matrix["schema"] == bc.SCHEMA_VERSION
    assert len(matrix["runs"]) == 4  # isaac@1 + genesis@1 + genesis@64 + mujoco@1
    gen_cmp = [c for c in matrix["comparisons"] if c["candidate_key"] == "genesis@n1"][0]
    assert gen_cmp["physics_speedup"] == pytest.approx(592.36 / 120.0, rel=1e-2)
    assert gen_cmp["render_speedup"] == pytest.approx(111.11 / 35.0, rel=1e-2)
    assert gen_cmp["vram_ratio"] == pytest.approx(2564 / 6500, rel=1e-2)
    assert gen_cmp["visual_diff"]["rgb_mae"] == pytest.approx(10.0)
    assert gen_cmp["visual_diff"]["depth_mae_m"] == pytest.approx(0.05, abs=1e-3)
    assert "Cross-Backend Benchmark Comparison Matrix" in md
    assert "genesis@n64" in md

    # 5. Dry-run CLI planning
    plan_dir = tmp_path / "plan_out"
    rc_plan = bc.main(
        [
            "--run",
            "--dry-run",
            "--backends",
            "isaacsim,genesis,mujoco",
            "--task",
            "g1d_sort_blocks_by_color",
            "--use-ofw-sim",
            "--out-dir",
            str(plan_dir),
        ]
    )
    assert rc_plan == 0
    plans = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    by_b = {p["backend"]: p for p in plans}
    assert by_b["genesis"]["env"]["OFW_NO_KIT"] == "1"
    assert by_b["genesis"]["env"]["SIM_SIF"] == "/shared/images/common/ofw-genesis-v1.sif"
    assert "OFW_NO_KIT" not in by_b["isaacsim"]["env"]
    assert by_b["isaacsim"]["cmd"][:3] == ["ofw-sim", "python", "scripts/datagen/collect.py"]
    assert "--output" in by_b["isaacsim"]["cmd"]
    assert "--layout-ids" in by_b["isaacsim"]["cmd"]
    assert "--out-dir" not in by_b["isaacsim"]["cmd"]
    assert "--num-episodes" not in by_b["isaacsim"]["cmd"]

    # 6. Unlifted pinch probe (lift_gain_mm=0.0) must NOT report misleading 0% slip
    unlifted_spike = tmp_path / "unlifted_spike.json"
    unlifted_spike.write_text(
        json.dumps(
            {
                "pinch_grasp_probe": {"ok": True, "diverged": False, "lift_gain_mm": 0.0, "hold_slip_mm": 0.0},
                "benchmarks": [{"n_envs": 1, "ok": True, "physics_fps_per_env": 500.0}],
            }
        ),
        encoding="utf-8",
    )
    unlifted_runs = bc.load_reports_from_json(unlifted_spike)
    assert unlifted_runs[0].slip_rate is None
    assert any("did not lift block" in note for note in unlifted_runs[0].notes)


def test_isaac_continuum_adapter_matches_real_scene_manager_and_handles():
    calls: list[tuple] = []
    restored = {"count": 0}

    class _FakeRealFluid:
        def get_particle_positions(self):
            return (np.zeros((128, 3), dtype=np.float32), None, None)

        def set_particle_positions(self, pos):
            self.last = pos

    class _FakeRealGarment:
        def __init__(self):
            self.pts = np.ones((1, 64, 3), dtype=np.float32)
            self._cloth_prim_view = SimpleNamespace(
                get_world_positions=lambda: self.pts,
                set_world_positions=lambda arr: setattr(self, "pts", arr),
            )

    class _FakeRealDeformable:
        def __init__(self):
            self.written = None
            self.fem = SimpleNamespace(
                root_physx_view=SimpleNamespace(get_sim_nodal_positions=lambda: np.ones((1, 48, 3), dtype=np.float32)),
                write_nodal_state_to_sim=lambda state: setattr(self, "written", state),
            )

        def restore_nodes(self):
            restored["count"] += 1

    class _FakeRealIsaacSM:
        def create_scene_object(self, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
            calls.append((env_id, asset_to_spawn, prim_path, inst_cfg["physics"], default_pos, default_ori, scale))
            ptype = inst_cfg["physics"]["type"]
            if ptype == "fluid":
                return _FakeRealFluid()
            if ptype == "garment":
                return _FakeRealGarment()
            if ptype == "dynamic" and inst_cfg["physics"].get("backend") == "isaac_physx_fem":
                return _FakeRealDeformable()
            return None

    adapter = IsaacContinuumAdapter(_FakeRealIsaacSM())

    fh = adapter.spawn_fluid(
        "/World/envs/env_0/Fluid/water/w0",
        material=protocol.ContinuumMaterialSpec(domain="fluid", density=1000.0),
        config={"usd_path": "/assets/water.usd"},
    )
    assert fh.get_particle_count() == 128
    assert fh.get_particle_positions().shape == (128, 3)

    ch = adapter.spawn_cloth(
        "/World/envs/env_0/Garment/towel/t0",
        material=protocol.ContinuumMaterialSpec(domain="cloth", density=200.0),
        asset_path="/assets/towel.usd",
    )
    assert ch.get_vertex_count() == 64
    ch.set_vertex_positions(np.zeros((1, 64, 3), dtype=np.float32))
    assert float(ch.get_vertex_positions().max()) == 0.0

    dh = adapter.spawn_deformable(
        "/World/envs/env_0/Dynamic/sponge/s0",
        material=protocol.ContinuumMaterialSpec(domain="deformable", density=1200.0),
        asset_path="/assets/sponge.usd",
    )
    assert dh.get_node_count() == 48
    dh.set_node_positions(np.zeros((48, 3), dtype=np.float32))
    dh.reset()
    assert restored["count"] == 1
    assert calls[2][3]["type"] == "dynamic" and calls[2][3]["backend"] == "isaac_physx_fem"

    # Skipped object (None from SceneManager, e.g. fluid on CUDA) must raise clearly instead of wrapping None
    skip_sm = SimpleNamespace(create_scene_object=lambda *a: None)
    with pytest.raises(RuntimeError, match="skipped spawning"):
        IsaacContinuumAdapter(skip_sm).spawn_fluid(
            "/World/envs/env_0/Fluid/water/w1",
            material=protocol.ContinuumMaterialSpec(domain="fluid"),
        )


def test_genesis_deferred_continuum_world_lifecycle():
    from env.backends.genesis.world import GenesisWorld

    class _FakeEnt:
        def __init__(self, pts):
            self._pts = np.asarray(pts, dtype=np.float32)

        def get_particles_pos(self):
            return self._pts

        def set_particles_pos(self, arr):
            self._pts = np.asarray(arr, dtype=np.float32)

        def get_state(self):
            return SimpleNamespace(pos=self._pts, vel=np.zeros_like(self._pts))

        def set_position(self, arr):
            self._pts = np.asarray(arr, dtype=np.float32)

    class _FakeScene:
        def __init__(self, **_kw):
            self.added = []

        def add_entity(self, morph=None, material=None, **_kw):
            self.added.append((morph, material))
            return _FakeEnt(np.full((10, 3), 0.5, dtype=np.float32))

        def build(self, **_kw):
            pass

    fake_gs = SimpleNamespace(
        gpu="gpu",
        cpu="cpu",
        init=lambda **_kw: None,
        Scene=_FakeScene,
        options=SimpleNamespace(SimOptions=lambda **kw: kw, RigidOptions=lambda **kw: kw),
        morphs=SimpleNamespace(Plane=lambda **kw: ("plane", kw), Box=lambda **kw: ("box", kw), Mesh=lambda **kw: kw),
        materials=SimpleNamespace(
            SPH=SimpleNamespace(Liquid=lambda **kw: ("sph", kw)),
            PBD=SimpleNamespace(Cloth=lambda **kw: ("pbd", kw)),
            FEM=SimpleNamespace(Elastic=lambda **kw: ("fem", kw)),
        ),
    )

    world = GenesisWorld(1, 0.05, device="cpu", gs_module=fake_gs)
    sig_before = world.topology_signature()
    adapter = GenesisContinuumAdapter(world, experimental=True)

    # Spawn BEFORE world.compile() (matching GenesisSceneManager.reload_env_scene order!)
    fh = adapter.spawn_fluid(
        "/World/envs/env_0/Fluid/water/w0",
        material=protocol.ContinuumMaterialSpec(domain="fluid", density=1000.0),
    )
    assert world.topology_signature() != sig_before
    assert world.compile() is True

    # Initialize captures initial particle state; mutate -> reset / apply_saved_pose restores it
    fh.initialize()
    assert fh.get_particle_count() == 10
    fh.set_particle_positions(np.zeros((10, 3), dtype=np.float32))
    assert float(fh.get_particle_positions().max()) == 0.0
    fh.apply_saved_pose()
    np.testing.assert_allclose(fh.get_particle_positions(), 0.5)

    # Destroy removes continuum item from world
    fh.destroy()
    assert "/World/envs/env_0/Fluid/water/w0" not in world.continuum_items


def test_backend_compare_real_eval_run_collect_sidecars_uint16_depth_and_task_isolation(tmp_path):
    from PIL import Image

    # 1. Real scripts/platform/eval_run.py result.json (has top-level "runs" + "sim_backend" + "performance")
    eval_res = tmp_path / "result.json"
    eval_res.write_text(
        json.dumps(
            {
                "evaluated_at": "2026-12-21 12:00",
                "acceptance_mode": "datagen_plugin",
                "episodes": 20,
                "success_rate": 0.85,
                "ci95": [0.6396, 0.9476],
                "sim_backend": "genesis",
                "sim_solver": "genesis_rigid",
                "runs": [
                    {
                        "task": "g1d_sort_blocks_by_color",
                        "env_cfg": "g1d",
                        "seed": 0,
                        "episodes": 20,
                        "accepted": 17,
                        "task_success": 18,
                        "success_rate": 0.85,
                        "ci95": [0.6396, 0.9476],
                        "rejected_at_start": 2,
                    }
                ],
                "performance": {"mean_sim_step_ms": 2.0, "mean_render_obs_ms": 10.0},
            }
        ),
        encoding="utf-8",
    )
    eval_runs = bc.load_reports_from_json(eval_res)
    assert len(eval_runs) == 1
    assert eval_runs[0].backend == "genesis"
    assert eval_runs[0].solver == "genesis_rigid"
    assert eval_runs[0].episodes_run == 22
    assert eval_runs[0].episodes_passed == 17
    assert eval_runs[0].unstable_episodes == 2
    assert eval_runs[0].expert_success_rate == pytest.approx(0.85)
    assert eval_runs[0].wilson_ci_95 == (0.6396, 0.9476)
    assert eval_runs[0].physics_fps_per_env == pytest.approx(500.0)
    assert eval_runs[0].render_fps == pytest.approx(100.0)

    # 2. Real collect.py output directory + execute_benchmark_plans end-to-end
    plans = bc.plan_benchmark_commands(
        ["isaacsim", "genesis"],
        task="g1d_sort_blocks_by_color",
        env_cfg="g1d",
        n_envs=1,
        episodes=3,
        seed=0,
        out_dir=tmp_path / "exec_out",
        use_ofw_sim=False,
    )

    def _fake_runner(cmd: list[str], env: dict[str, str]) -> int:
        out_idx = cmd.index("--output") + 1
        out_d = Path(cmd[out_idx])
        bname = env[sim_backend.OFW_ENV_VAR]
        (out_d / "episode_000000.json").write_text(
            json.dumps(
                {
                    "task": "g1d_sort_blocks_by_color",
                    "sim_backend": bname,
                    "layout_id": 0,
                    "accepted": True,
                    "frames": 120,
                }
            ),
            encoding="utf-8",
        )
        (out_d / "episode_000001.json").write_text(
            json.dumps(
                {
                    "task": "g1d_sort_blocks_by_color",
                    "sim_backend": bname,
                    "layout_id": 1,
                    "accepted": False,
                    "frames": 180,
                }
            ),
            encoding="utf-8",
        )
        (out_d / "episode_000002.json").write_text(
            json.dumps(
                {
                    "task": "g1d_sort_blocks_by_color",
                    "sim_backend": bname,
                    "layout_id": 2,
                    "accepted": False,
                    "reason": "unstable_start",
                }
            ),
            encoding="utf-8",
        )
        return 0

    exec_runs = bc.execute_benchmark_plans(plans, runner=_fake_runner)
    assert len(exec_runs) == 2
    for r in exec_runs:
        assert r.episodes_run == 3
        assert r.episodes_passed == 1
        assert r.unstable_episodes == 1
        assert r.expert_success_rate == pytest.approx(0.5)
        assert r.mean_episode_steps == pytest.approx(150.0)

    # 3. 16-bit millimeter depth PNG decoding (OpenFlywheel canonical depth PNG format)
    d_ref, d_cand = tmp_path / "depth_ref", tmp_path / "depth_cand"
    d_ref.mkdir()
    d_cand.mkdir()
    Image.fromarray(np.full((16, 16), 850, dtype=np.uint16)).save(d_ref / "cam_head_depth.png")
    Image.fromarray(np.full((16, 16), 900, dtype=np.uint16)).save(d_cand / "cam_head_depth.png")
    vd = bc.compare_frame_directories(d_ref, d_cand, reference_backend="isaacsim", candidate_backend="genesis")
    assert vd.depth_mae_m == pytest.approx(0.05, abs=1e-4)
    assert vd.depth_valid_overlap == pytest.approx(1.0)

    # 4. Strict same-task pairing: unrelated tasks must NOT be cross-paired
    r_isaac = bc.BackendRunMetrics(backend="isaacsim", solver="physx", task="task_a", n_envs=1, expert_success_rate=0.9)
    r_gen_a64 = bc.BackendRunMetrics(
        backend="genesis", solver="genesis_rigid", task="task_a", n_envs=64, physics_total_fps=10000.0
    )
    r_mj_b = bc.BackendRunMetrics(
        backend="mujoco", solver="mujoco_cpu", task="task_b", n_envs=1, expert_success_rate=1.0
    )
    report = bc.compare_backend_runs(
        [r_isaac, r_gen_a64, r_mj_b],
        baseline_backend="isaacsim",
        visual_diffs={("isaacsim", "genesis"): vd},
    )
    assert len(report.comparisons) == 1
    assert report.comparisons[0].candidate_key == "genesis@n64"
    assert report.comparisons[0].baseline_n_envs == 1
    # Visual diff must NOT be duplicated onto n_envs=64 when baseline is n_envs=1
    assert report.comparisons[0].visual_diff is None
    assert any("task 'task_b'" in w for w in report.warnings)
    assert any("n_envs=64" in w for w in report.warnings)
