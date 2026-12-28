"""CPU unit tests for Multi-Backend Phase 2 (unified protocol, registry, Genesis backend with mock engine).

Pure stdlib/numpy tests (protocol/AST conformance, registry, JointSpeedLimiter, GenesisWorld
static-topology soft reuse) always run on bare CPU hosts; runtime tests requiring ``torch`` or
``omegaconf`` skip cleanly when those packages are absent (same convention as ``test_mujoco_backend.py``).
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import sim_backend  # noqa: E402
from env.backends import _common, contracts, protocol, registry  # noqa: E402
from env.backends.genesis.world import GenesisWorld  # noqa: E402
from env.robot_manager.robot_spec import ActuatorGroup, RobotSpec  # noqa: E402


def _ast_class_methods(path: Path, class_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
    raise AssertionError(f"class {class_name!r} not found in {path}")


class _FakeEntity:
    def __init__(self, morph):
        self.morph = morph
        self.joint_names = ["j0", "j1"]
        self.link_names = ["base", "link1", "link2"]
        self.dof_limits = np.array([[-1.0, 1.0], [-2.0, 2.0]], dtype=np.float32)
        self._q = np.zeros((1, 2), dtype=np.float32)
        self._qd = np.zeros((1, 2), dtype=np.float32)
        self._pos = np.array(getattr(morph, "pos", (0.0, 0.0, 0.0)), dtype=np.float32)
        self._quat = np.array(getattr(morph, "quat", (1.0, 0.0, 0.0, 0.0)), dtype=np.float32)
        self.kp = None
        self.kv = None
        self.force_range = None
        self.last_pos_cmd = None

    def set_dofs_kp(self, kp):
        self.kp = np.asarray(kp)

    def set_dofs_kv(self, kv):
        self.kv = np.asarray(kv)

    def set_dofs_force_range(self, lo, hi):
        self.force_range = (np.asarray(lo), np.asarray(hi))

    def control_dofs_position(self, target):
        self.last_pos_cmd = np.asarray(target)

    def set_dofs_position(self, q):
        self._q = np.asarray(q, dtype=np.float32).reshape(1, -1)

    def set_dofs_velocity(self, qd):
        self._qd = np.asarray(qd, dtype=np.float32).reshape(1, -1)

    def get_dofs_position(self):
        return self._q

    def get_dofs_velocity(self):
        return self._qd

    def get_links_pos(self):
        return np.zeros((1, len(self.link_names), 3), dtype=np.float32)

    def get_links_quat(self):
        q = np.zeros((1, len(self.link_names), 4), dtype=np.float32)
        q[..., 0] = 1.0
        return q

    def get_link(self, name):
        return name

    def get_jacobian(self, link):
        return np.ones((1, 6, 2), dtype=np.float32)

    def get_links_net_contact_force(self):
        out = np.zeros((1, len(self.link_names), 3), dtype=np.float32)
        out[0, 1, 2] = 12.5
        return out

    def get_pos(self):
        return self._pos.reshape(1, 3)

    def get_quat(self):
        return self._quat.reshape(1, 4)

    def set_pos(self, pos, envs_idx=None):
        self._pos = np.asarray(pos, dtype=np.float32).reshape(3)

    def set_quat(self, quat, envs_idx=None):
        self._quat = np.asarray(quat, dtype=np.float32).reshape(4)

    def zero_all_dofs_velocity(self):
        self._qd[:] = 0.0


class _FakeCamera:
    def __init__(self, res):
        self.res = res
        self.pos = None

    def set_pose(self, pos=None):
        self.pos = pos

    def render(self, rgb=True, depth=False):
        w, h = self.res
        r = np.full((h, w, 3), 127, dtype=np.uint8) if rgb else None
        d = np.full((h, w), 0.85, dtype=np.float32) if depth else None
        return r, d


class _FakeScene:
    def __init__(self, **_kwargs):
        self.entities = []
        self.cameras = []
        self.built = False
        self.step_count = 0

    def add_entity(self, morph, **_kwargs):
        ent = _FakeEntity(morph)
        self.entities.append(ent)
        return ent

    def add_camera(self, res=(640, 480), **_kwargs):
        cam = _FakeCamera(res)
        self.cameras.append(cam)
        return cam

    def build(self, n_envs=1, env_spacing=(2.5, 2.5)):
        self.built = True

    def step(self):
        self.step_count += 1


def _fake_gs():
    def _ns(**kw):
        return SimpleNamespace(**kw)

    return SimpleNamespace(
        gpu="gpu",
        cpu="cpu",
        init=lambda backend=None: None,
        Scene=_FakeScene,
        options=SimpleNamespace(SimOptions=_ns, RigidOptions=_ns),
        morphs=SimpleNamespace(Plane=_ns, Box=_ns, URDF=_ns, Mesh=_ns),
        surfaces=SimpleNamespace(Default=_ns),
        materials=SimpleNamespace(Rigid=_ns),
    )


def _dummy_spec():
    return RobotSpec(
        urdf_path="/tmp/fake_g1d.urdf",
        actuators={
            "arm": ActuatorGroup(
                joint_names_expr=["j0", "j1"],
                stiffness=80.0,
                damping=8.0,
                effort_limit_sim={"j0": 25.0, "j1": 5.0},
                velocity_limit_sim=0.5,
            )
        },
        init_joint_pos={"j0": 0.2, "j1": -0.3},
        finger_pads={"j0": "link1"},
    )


def test_ast_protocol_and_contract_conformance():
    # GenesisBaseEnv satisfies SIM_BACKEND_METHODS (with update_seed/get_env_seed from SeedConfigMixin)
    gen_base = _ast_class_methods(ROOT / "env" / "backends" / "genesis" / "base_env.py", "GenesisBaseEnv")
    seed_mixin = _ast_class_methods(ROOT / "env" / "environment" / "seed_config.py", "SeedConfigMixin")
    assert set(contracts.SIM_BACKEND_METHODS) <= (gen_base | seed_mixin)

    mj_base = _ast_class_methods(ROOT / "env" / "backends" / "mujoco" / "base_env.py", "MujocoBaseEnv")
    assert set(contracts.SIM_BACKEND_METHODS) <= (mj_base | seed_mixin)

    gen_sm = _ast_class_methods(ROOT / "env" / "backends" / "genesis" / "scene_manager.py", "GenesisSceneManager")
    mj_sm = _ast_class_methods(ROOT / "env" / "backends" / "mujoco" / "scene_manager.py", "MujocoSceneManager")
    assert set(contracts.SCENE_MANAGER_METHODS) <= gen_sm
    assert set(contracts.SCENE_MANAGER_METHODS) <= mj_sm

    gen_art = _ast_class_methods(ROOT / "env" / "backends" / "genesis" / "articulation.py", "GenesisArticulation")
    mj_art = _ast_class_methods(ROOT / "env" / "backends" / "mujoco" / "articulation.py", "MjArticulation")
    assert set(protocol.ROBOT_HANDLE_METHODS) <= gen_art
    assert set(protocol.ROBOT_HANDLE_METHODS) <= mj_art

    gen_obj = _ast_class_methods(ROOT / "env" / "backends" / "genesis" / "objects.py", "GenesisSceneObject")
    mj_obj = _ast_class_methods(ROOT / "env" / "backends" / "mujoco" / "objects.py", "MjSceneObject")
    assert set(protocol.SCENE_OBJECT_METHODS) <= gen_obj
    assert set(protocol.SCENE_OBJECT_METHODS) <= mj_obj

    gen_cam = _ast_class_methods(ROOT / "env" / "backends" / "genesis" / "cameras.py", "GenesisCameraView")
    mj_cam = _ast_class_methods(ROOT / "env" / "backends" / "mujoco" / "cameras.py", "MjCameraView")
    assert set(protocol.CAMERA_HANDLE_METHODS) <= gen_cam
    assert set(protocol.CAMERA_HANDLE_METHODS) <= mj_cam

    assert contracts.missing_contract_methods(GenesisWorld, protocol.SIM_WORLD_METHODS) == []


def test_registry_and_isaaclab_compat(monkeypatch):
    from env.environment import isaaclab_compat

    assert set(registry.list_registered_backends()) == set(sim_backend.BACKENDS)

    class _DummyTaskEnv:
        pass

    registry.register_task_env("genesis", _DummyTaskEnv)
    try:
        assert registry.get_task_env_class("genesis") is _DummyTaskEnv
    finally:
        registry.register_task_env("genesis", "env.backends.genesis.task_env:GenesisTaskEnv")

    monkeypatch.setenv(sim_backend.OFW_ENV_VAR, "genesis")
    monkeypatch.setenv(sim_backend.ENV_VAR, "genesis")
    isaaclab_compat.quats_are_xyzw.cache_clear()
    assert isaaclab_compat.quats_are_xyzw() is False


def test_common_helpers_and_joint_speed_limiter():
    ids, names = _common.resolve_matching_names(["j.*"], ["a", "j0", "j1"])
    assert ids == [1, 2] and names == ["j0", "j1"]
    assert _common.grid_origins(4, 2.0).shape == (4, 3)

    drives = _common.per_joint_drives(_dummy_spec(), ["j0", "j1"])
    assert drives["j0"] == (80.0, 8.0, 25.0, 0.5)
    assert drives["j1"] == (80.0, 8.0, 5.0, 0.5)

    lim = _common.JointSpeedLimiter(1, ["j0", "j1"], [1.0, 0.5], [20.0, 5.0])
    lim.teleport(np.array([0.0, 0.0]))
    lim.set_target(np.array([1.0, 1.0]))
    q_ref = lim.step(0.1)
    np.testing.assert_allclose(q_ref[0], [0.1, 0.05])
    np.testing.assert_allclose(lim.clamp_torque(np.array([30.0, -8.0])), [20.0, -5.0])


def test_genesis_world_soft_reuse_and_speed_limited_step():
    world = GenesisWorld(1, 0.1, env_spacing=2.0, device="cpu", gs_module=_fake_gs())
    world.add_robot("robot0/", _dummy_spec(), [0, 0, 0], [1, 0, 0, 0])
    world.add_item("cup.cup_0", kind="urdf", asset_path="/tmp/cup.urdf", pos=(0.4, 0.0, 0.8), quat=(1, 0, 0, 0))
    assert world.compile() is True
    assert world.compile_count == 1 and world.soft_reuse_count == 0

    # Pose-only change must reuse compiled static scene without rebuilding
    world.set_item_pose("cup.cup_0", (0.5, 0.1, 0.8), (1, 0, 0, 0))
    assert world.compile() is False
    assert world.compile_count == 1 and world.soft_reuse_count == 1
    pos, _ = world.item_pose("cup.cup_0")
    np.testing.assert_allclose(pos, [0.5, 0.1, 0.8], atol=1e-5)

    # Adding a new object forces a topology rebuild
    world.add_item("block.b0", kind="box", size=(0.03, 0.03, 0.03), pos=(0.3, 0.0, 0.8))
    assert world.compile() is True
    assert world.compile_count == 2

    # Speed-limited PD control target sent on step()
    world.drives["robot0/"].set_target(np.array([[1.0, 1.0]]))
    world.step()
    ent = world.robot_entities["robot0/"]
    np.testing.assert_allclose(ent.last_pos_cmd, [0.05, 0.05], atol=1e-5)
    assert world.current_time == pytest.approx(0.1)


def test_genesis_world_without_package_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "genesis", None)
    world = GenesisWorld(1, 1 / 60, device="cpu")
    world.add_item("box.b0", kind="box", size=(0.1, 0.1, 0.1))
    with pytest.raises(RuntimeError, match="genesis-world"):
        world.compile()


def test_genesis_runtime_sim_scene_and_cameras(tmp_path):
    pytest.importorskip("torch")
    omegaconf = pytest.importorskip("omegaconf")
    OmegaConf = omegaconf.OmegaConf

    from env.assets import AssetResolver
    from env.backends.genesis import GenesisSceneManager, GenesisSimEnv
    from env.backends.genesis.cameras import GenesisCameraManager, GenesisCaptureManager

    cup_dir = tmp_path / "Rigid" / "cup" / "00001"
    cup_dir.mkdir(parents=True)
    (cup_dir / "object.urdf").write_text("<robot name='cup'/>", encoding="utf-8")

    sim = GenesisSimEnv(
        num_envs=1,
        env_spacing=2.0,
        dt=0.05,
        decimation=1,
        render_interval=1,
        device="cpu",
        robots=[("robot0", _dummy_spec(), [0, 0, 0, 1, 0, 0, 0])],
        gs_module=_fake_gs(),
    )
    mgr = GenesisSceneManager(
        num_envs=1,
        device="cpu",
        env_spacing=2.0,
        scene_config=OmegaConf.create({}),
        task_config=OmegaConf.create({}),
        resolver=AssetResolver("genesis", auto_compile=False),
    )
    mgr.sim = sim
    mgr.env_origins = sim.scene.env_origins

    with pytest.raises(NotImplementedError, match="fluid"):
        mgr.create_scene_object(0, {"prim_path": "/World/envs/env_0/Fluid/f/f_0"}, "fluid")

    obj = mgr.create_scene_object(
        0,
        {
            "prim_path": "/World/envs/env_0/Rigid/cup/cup_0_1",
            "inst_name": "cup_0_1",
            "asset_dir": str(cup_dir),
            "default_pos": [0.4, 0.1, 0.8],
            "default_ori": [1.0, 0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "physics": {"type": "rigid", "mass": 0.2},
        },
        "rigid",
    )
    assert isinstance(obj, protocol.SceneObjectHandle)
    sim.compile()
    assert sim.scene["robot0"].root_physx_view.get_jacobians().shape == (1, 2, 6, 2)
    assert float(sim.scene["robot0_pads"].net_forces_w[0, 0, 2]) == pytest.approx(12.5)
    obj.relocate_offscreen()
    assert obj.get_local_pose()[0][0] > 1000.0
    obj.apply_saved_pose()
    np.testing.assert_allclose(obj.get_local_pose()[0], [0.4, 0.1, 0.8], atol=1e-5)

    cam_cfg = OmegaConf.create(
        {
            "cam_head": {"camera": {"type": "g1d_head"}},
            "annotator": {
                "common": {
                    "enabled": True,
                    "rgb": {"type": "rgba"},
                    "depth": {"type": "distance_to_image_plane"},
                }
            },
        }
    )
    cm = GenesisCameraManager(1, cam_cfg, "cpu")
    cm.initialize(sim)
    cap = GenesisCaptureManager(1, cam_cfg, cm, "cpu")
    cap.initialize(sim)
    cap.init_cameras()
    data = cap.step()
    rgba = data[0]["rgba"][0]["data"]
    depth = data[0]["distance_to_image_plane"][0]["data"]
    assert rgba.ndim == 3 and rgba.shape[-1] == 4 and rgba.dtype == np.uint8
    assert depth.ndim == 3 and depth.shape[-1] == 1 and depth.dtype == np.float32
