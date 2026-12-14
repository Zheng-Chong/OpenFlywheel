"""Pure-CPU tests for scripts/dexhands/block_pattern_demo.py (Sharpa 30mm pinch + Wuji yaw slip)."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.datagen import stage_attribution as sa
from scripts.dexhands import block_pattern_demo as bpd, hand_registry as hr
from scripts.objects.affordance_dexhand import DexHandKinematics


def test_block_pattern_pure_cpu_import_hygiene():
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "import scripts.dexhands.block_pattern_demo as bpd; "
        "assert bpd.CLOSED_LOOP_ENABLED is True; "
        "banned = ('isaacsim', 'omni', 'pxr', 'mujoco', 'open3d', 'trimesh'); "
        "assert not any(m == b or m.startswith(b + '.') for m in sys.modules for b in banned)"
    )
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_expert_mode_cli_and_env_parsing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(bpd.EXPERT_MODE_ENV, raising=False)
    assert bpd.resolve_expert_mode() == "optimized"

    mode, rem = bpd.parse_expert_mode_argv(
        ["--expert-mode", "baseline", "--task_name", "g1d_build_block_pattern", "--seed", "70"]
    )
    assert mode == "baseline"
    assert rem == ["--task_name", "g1d_build_block_pattern", "--seed", "70"]

    monkeypatch.setenv(bpd.EXPERT_MODE_ENV, "baseline")
    assert bpd.resolve_expert_mode() == "baseline"
    assert bpd.get_pinch_config("g1d_sharpa_wave", expert_mode="baseline") == bpd.BASELINE_PINCHES["g1d_sharpa_wave"]
    assert bpd.get_pinch_config("g1d_sharpa_wave", expert_mode="optimized") == bpd.PINCHES["g1d_sharpa_wave"]

    with pytest.raises(ValueError, match="Unsupported expert mode"):
        bpd.resolve_expert_mode("invalid")


def test_sharpa_30mm_cube_pinch_pad_clearance_mcp_aa_and_lr_geometry():
    pinch = bpd.PINCHES["g1d_sharpa_wave"]
    spec = hr.SHARPA_WAVE_SPEC
    kin = DexHandKinematics(spec)

    # 1. Open elastomer pad clearance >= 75 mm and |mcp_aa| <= 0.04
    pads_open = kin.elastomer_pads(pinch.open, side="left")
    th_ix = float(np.linalg.norm(pads_open["thumb"][0] - pads_open["index"][0]))
    th_mi = float(np.linalg.norm(pads_open["thumb"][0] - pads_open["middle"][0]))
    assert min(th_ix, th_mi) >= 0.075
    for idx in spec.mcp_aa_indices:
        assert abs(pinch.open[idx]) <= spec.mcp_aa_safe_limit + 1e-9

    # 2. MP corridor clearance avoids index_MP overhang over 30 mm cube
    tg = kin.tripod_pinch_geometry()
    assert tg.open_pad_clearance_m >= 0.075
    assert tg.mp_corridor_clearance_m >= 0.055

    # 3. PinchRobot geometry() L/R mirror consistency & opening/closing in (0, 1) for 30 mm cube
    _, lo, hi = spec.load_joint_limits("left")
    lim = np.column_stack([lo, hi])
    geo_l = bpd.geometry(
        SimpleNamespace(
            robot_file=str(spec.robot_dir),
            config_key="left",
            asset_name="g1d_sharpa_wave",
            hand_limits=lambda: lim,
        ),
        pinch,
    )
    geo_r = bpd.geometry(
        SimpleNamespace(
            robot_file=str(spec.robot_dir),
            config_key="right",
            asset_name="g1d_sharpa_wave",
            hand_limits=lambda: lim,
        ),
        pinch,
    )
    assert np.isclose(np.linalg.det(geo_l.frame.as_matrix()), 1.0)
    assert np.isclose(np.linalg.det(geo_r.frame.as_matrix()), 1.0)
    assert np.allclose(geo_r.point, bpd.MIRROR @ geo_l.point, atol=1e-5)

    g_open = float(np.interp(bpd.WIDTH + pinch.pad + bpd.sd.GRASP_CLEAR, geo_l.aperture, geo_l.g))
    g_close = float(np.interp(max(bpd.WIDTH - bpd.SQUEEZE, 0.0), geo_l.aperture, geo_l.g))
    assert 0.35 < g_open < 0.90
    assert 0.05 < g_close < 0.45
    assert geo_l.aperture.max() >= 0.075


@pytest.mark.parametrize(
    "hand_name",
    ["g1d_wuji_hand2_2", "g1d_sharpa_wave", "g1d_wuji_hand2_1", "g1d_inspire_rh56dftp"],
)
def test_run_closed_loop_pinch_all_hands_and_yaw_slip_control(hand_name: str):
    res_10 = bpd.run_closed_loop_pinch(hand_name, block_size_m=0.030, yaw_perturbation_deg=10.0)
    assert res_10.ok is True
    assert res_10.code == "E_OK"
    assert res_10.metrics["yaw_slip_deg"] <= 15.0
    assert res_10.metrics["open_pad_clearance_m"] >= 0.075

    # 25 deg yaw disturbance (historical Wuji 21-27 deg slip): optimized repairs <= 15 deg, baseline fails E_PLACE_TILT
    res_25_opt = bpd.run_closed_loop_pinch(
        hand_name, block_size_m=0.030, yaw_perturbation_deg=25.0, expert_mode="optimized"
    )
    assert res_25_opt.ok is True
    assert res_25_opt.metrics["yaw_slip_deg"] <= 15.0
    assert res_25_opt.metrics["retries"] >= 1

    res_25_base = bpd.run_closed_loop_pinch(
        hand_name, block_size_m=0.030, yaw_perturbation_deg=25.0, expert_mode="baseline"
    )
    assert res_25_base.ok is False
    if hand_name == "g1d_sharpa_wave":
        # Legacy Sharpa pinch collides at pregrasp on 30 mm cube before placement
        assert res_25_base.code == "E_PREGRASP_COLLISION"
    else:
        assert res_25_base.code == "E_PLACE_TILT"


def test_extensible_custom_dexhand_pinch():
    custom_spec = replace(hr.SHARPA_WAVE_SPEC, name="custom_pinch_hand_test", aliases=())
    hr.register_dexhand_spec(custom_spec)
    try:
        res = bpd.run_closed_loop_pinch(custom_spec.name, block_size_m=0.030, yaw_perturbation_deg=12.0)
        assert res.ok is True
        assert res.code == "E_OK"
        assert res.metrics["yaw_slip_deg"] <= 15.0
    finally:
        hr.DEXHAND_REGISTRY.pop(custom_spec.name, None)


def test_pinch_failure_codes_repair_and_stage_attribution(tmp_path: Path):
    assert bpd.run_closed_loop_pinch("g1d_wuji_hand2_2", unreachable=True).code == "E_IK_UNREACHABLE"
    assert bpd.run_closed_loop_pinch("g1d_wuji_hand2_2", dropped=True).code == "E_SLIP_OR_DROP"
    assert bpd.run_closed_loop_pinch("g1d_wuji_hand2_2", toppled=True).code == "E_OBJECT_TOPPLED"

    for kw, code in (
        ({"pregrasp_collision": True}, "E_PREGRASP_COLLISION"),
        ({"early_collision": True}, "E_ONSET_EARLY_COLLISION"),
        ({"no_contact": True}, "E_NO_CONTACT"),
    ):
        r_base = bpd.run_closed_loop_pinch("g1d_wuji_hand2_2", expert_mode="baseline", **kw)
        assert r_base.ok is False and r_base.code == code
        r_opt = bpd.run_closed_loop_pinch("g1d_wuji_hand2_2", expert_mode="optimized", **kw)
        assert r_opt.ok is True and r_opt.metrics["retries"] >= 1

    sidecar = tmp_path / "pinch_stage.json"
    bpd.run_closed_loop_pinch("g1d_wuji_hand2_2", yaw_perturbation_deg=22.0, stage_log_path=sidecar)
    rec = sa.episode_record_from_sidecar(sidecar)
    assert rec.accepted is True
    assert rec.task == "g1d_build_block_pattern"
    funnel = sa.analyze_stage_funnel([rec])
    assert funnel.overall_sr == pytest.approx(1.0)


def test_pinch_robot_closed_loop_holding_and_hover_yaw_correction(monkeypatch: pytest.MonkeyPatch):
    spec = hr.WUJI_HAND2_2_SPEC
    _, lo, hi = spec.load_joint_limits("left")
    limits = np.column_stack([lo, hi])
    lmap = spec.contact_link_map("left")
    contact_names = [lmap[f] for f in spec.fingers if f in lmap]

    # Mutable state representing live block pose during place()
    block_state = {
        "pos": np.array([0.0, -0.42, 0.80]),
        "rot": Rotation.from_euler("z", np.radians(24.0)),
    }
    tactile_mode = {"active": True}

    class _FakeRobot:
        def __init__(self, side: str):
            self.type = "target"
            self.asset_name = "g1d_wuji_hand2_2"
            self.config_key = side
            self.arm_name = f"{side}_arm"
            self.gripper_name = f"{side}_gripper"
            self.ee_link_name = spec.ee_frame(side)
            self.robot_file = str(spec.robot_dir)
            self.arm_joint_indices = list(range(7))
            self.gripper_joint_indices = list(range(spec.dof))

        def hand_limits(self):
            return limits

    class _FakeArm:
        def __init__(self, env, robot, geo, *, pinch=None):
            self.env = env
            self.robot = robot
            self.geo = geo
            self.pinch = pinch or bpd.PINCHES["g1d_wuji_hand2_2"]
            self.arm_key = robot.arm_name
            self.grip_key = robot.gripper_name
            self._p = np.array([-0.15 if robot.config_key == "left" else 0.15, -0.40, 0.85])
            self._r = Rotation.identity()

        def q(self):
            return np.zeros(7, dtype=float)

        def grasp_point(self):
            return self._p.copy()

        def pose(self):
            return self._p.copy(), self._r

        def reach_error(self, _point, _rot):
            return 0.1

        def ik(self, point, rot):
            # When rotating at hover over the block, update simulated in-hand block yaw by delta rotation!
            d_yaw = (rot * self._r.inv()).as_euler("zyx")[0]
            if abs(d_yaw) > 1e-4:
                block_state["rot"] = Rotation.from_euler("z", d_yaw) * block_state["rot"]
            self._p = np.asarray(point, dtype=float).copy()
            self._r = rot
            return np.zeros(7, dtype=float)

    q_cmd_ref = {"q": np.asarray(bpd.WUJI.closed, dtype=float)}

    class _RM:
        robot_list = [_FakeRobot("left"), _FakeRobot("right")]

        @staticmethod
        def process_name(name):
            return name

        @staticmethod
        def get_end_effector_real_val(robot=None, env_idx_list=None):
            if tactile_mode["active"]:
                return {0: np.asarray(bpd.WUJI.closed, dtype=float)}
            return {0: q_cmd_ref["q"]}

        @staticmethod
        def get_tactile_contact(_rb, env_idx_list=None):
            if not tactile_mode["active"]:
                forces = [[0.0, 0.0, 0.0]] * len(contact_names)
            else:
                forces = [[0.0, 2.0, 0.0], [0.0, -2.0, 0.0]] + [[0.0, 0.0, 0.0]] * max(0, len(contact_names) - 2)
            return {
                0: {
                    "schema": "robodojo.native_normal_contact.v1",
                    "link_names": contact_names,
                    "normal_force_world_N": forces[: len(contact_names)],
                }
            }

    class _FakeKeyData:
        joint_pos = np.zeros((1, 20), dtype=float)
        body_link_pose_w = np.zeros((1, 2, 7), dtype=float)
        body_link_pose_w[0, :, 3] = 1.0

    _RM_key = SimpleNamespace(body_names=[spec.ee_frame("left"), spec.ee_frame("right")], data=_FakeKeyData())

    class _LM:
        @staticmethod
        def get_instance_pose(_env_idx, label="block_0"):
            xyzw = block_state["rot"].as_quat()
            return block_state["pos"].copy(), np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])

        @staticmethod
        def get_instance_name(_env_idx, label="block_0"):
            return label

        @staticmethod
        def get_instance_bbox_vertices(_name, _env_idx):
            return np.array([[-0.015, -0.015, -0.015], [0.015, 0.015, 0.015]], dtype=float)

    monkeypatch.setattr(bpd, "PinchArm", _FakeArm)
    monkeypatch.setattr(bpd.sd.Arm, "__init__", lambda self, e, r: None)
    monkeypatch.setattr(bpd.sd.Arm, "pose", lambda self: (np.zeros(3), Rotation.identity()))

    env = SimpleNamespace(
        robot_manager=_RM(),
        scene_manager=SimpleNamespace(layout_manager=_LM(), env_origins=np.zeros((1, 3), dtype=float)),
    )
    # Bypass sd.Arm.__init__ inside Robot.__init__ via PinchRobot.make_arm -> _FakeArm
    robot = bpd.PinchRobot(env, expert_mode="optimized")
    robot._block_period["block_0"] = np.pi / 2.0
    arm = robot.arms[0]

    # 1. holding() returns standard close when opposing tactile active, and cinches tighter when empty
    g_nom = robot.holding(arm, bpd.WIDTH)
    assert np.isclose(g_nom, robot.closing(bpd.WIDTH))

    q_cmd_ref["q"] = robot._scalar_to_joints(arm, g_nom)
    tactile_mode["active"] = False
    g_cinch = robot.holding(arm, bpd.WIDTH)
    assert g_cinch < g_nom
    assert robot.closed_loop_contexts[arm.arm_key].held is False

    # Restore opposing tactile before place() (simulates recovered grip after cinch)
    tactile_mode["active"] = True
    robot.holding(arm, bpd.WIDTH)
    assert robot.closed_loop_contexts[arm.arm_key].held is True

    # 2. place() detects 24 deg hover yaw slip and compensates down to <= 2 deg before release
    hand0 = Rotation.from_euler("z", -np.pi / 2.0) * bpd.sd.TOP_ROT
    arm._r = hand0
    cmds = list(
        robot.place(
            arm,
            hand0,
            np.zeros(3),
            0.015,
            robot.opening(bpd.WIDTH),
            g_nom,
            np.array([0.0, -0.42]),
            0.715,
            carry=10,
            label="block_0",
        )
    )
    assert len(cmds) > 40
    assert robot.stage_attribution_records
    rec = robot.stage_attribution_records[-1]
    assert rec["accepted"] is True
    assert rec["yaw_slip_deg"] <= 15.0


def test_pinch_robot_pick_failed_holding_records_failed_verify_hold_and_lift(monkeypatch: pytest.MonkeyPatch):
    spec = hr.WUJI_HAND2_2_SPEC
    _, lo, hi = spec.load_joint_limits("left")
    limits = np.column_stack([lo, hi])
    lmap = spec.contact_link_map("left")
    contact_names = [lmap[f] for f in spec.fingers if f in lmap]

    block_state = {
        "pos": np.array([0.0, -0.42, 0.80]),
        "rot": Rotation.identity(),
    }

    class _FakeRobot:
        def __init__(self, side: str):
            self.type = "target"
            self.asset_name = "g1d_wuji_hand2_2"
            self.config_key = side
            self.arm_name = f"{side}_arm"
            self.gripper_name = f"{side}_gripper"
            self.ee_link_name = spec.ee_frame(side)
            self.robot_file = str(spec.robot_dir)
            self.arm_joint_indices = list(range(7))
            self.gripper_joint_indices = list(range(spec.dof))

        def hand_limits(self):
            return limits

    class _FakeArm:
        def __init__(self, env, robot, geo, *, pinch=None):
            self.env = env
            self.robot = robot
            self.geo = geo
            self.pinch = pinch or bpd.PINCHES["g1d_wuji_hand2_2"]
            self.arm_key = robot.arm_name
            self.grip_key = robot.gripper_name
            self._p = np.array([-0.15 if robot.config_key == "left" else 0.15, -0.40, 0.85])
            self._r = Rotation.identity()

        def q(self):
            return np.zeros(7, dtype=float)

        def grasp_point(self):
            return self._p.copy()

        def pose(self):
            return self._p.copy(), self._r

        def reach_error(self, _point, _rot):
            return 0.1

        def ik(self, point, rot):
            self._p = np.asarray(point, dtype=float).copy()
            self._r = rot
            return np.zeros(7, dtype=float)

    class _RM:
        robot_list = [_FakeRobot("left"), _FakeRobot("right")]

        @staticmethod
        def process_name(name):
            return name

        @staticmethod
        def get_end_effector_real_val(robot=None, env_idx_list=None):
            q_closed = bpd.get_pinch_config("g1d_wuji_hand2_2", expert_mode="optimized").closed
            return {0: np.asarray(q_closed, dtype=float)}

        @staticmethod
        def get_tactile_contact(_rb, env_idx_list=None):
            return {
                0: {
                    "schema": "robodojo.native_normal_contact.v1",
                    "link_names": contact_names,
                    "normal_force_world_N": [[0.0, 0.0, 0.0]] * len(contact_names),
                }
            }

    class _LM:
        @staticmethod
        def get_instance_pose(_env_idx, label="block_0"):
            xyzw = block_state["rot"].as_quat()
            return block_state["pos"].copy(), np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])

        @staticmethod
        def get_instance_name(_env_idx, label="block_0"):
            return label

        @staticmethod
        def get_instance_bbox_vertices(_name, _env_idx):
            return np.array([[-0.015, -0.015, -0.015], [0.015, 0.015, 0.015]], dtype=float)

    monkeypatch.setattr(bpd, "PinchArm", _FakeArm)
    monkeypatch.setattr(bpd.sd.Arm, "__init__", lambda self, e, r: None)
    monkeypatch.setattr(bpd.sd.Arm, "pose", lambda self: (np.zeros(3), Rotation.identity()))

    def _fake_super_pick(self, label, lift=bpd.sd.LIFT, close=False, across=None, prefer=None, period=np.pi, arm=None):
        arm = arm or self.arms[0]
        self.holding(arm, 0.03)
        # Simulate block staying on table (dz == 0.0) without cinch contact recovery
        yield {arm.arm_key: [0.0] * 7, arm.grip_key: [self.closing(0.03)]}
        return arm, Rotation.identity(), np.zeros(3), 0.015, self.opening(0.03), self.closing(0.03)

    monkeypatch.setattr(bpd.sd.Robot, "pick", _fake_super_pick)

    env = SimpleNamespace(
        robot_manager=_RM(),
        scene_manager=SimpleNamespace(layout_manager=_LM(), env_origins=np.zeros((1, 3), dtype=float)),
        pattern=[{"pieces": [(0.0, 0.0, 0.0)]}],
    )
    robot = bpd.PinchRobot(env, expert_mode="optimized")
    arm = robot.arms[0]
    gen = robot.pick("block_0", arm=arm)
    try:
        while True:
            next(gen)
    except StopIteration:
        pass

    ctx = robot.closed_loop_contexts[arm.arm_key]
    assert ctx.held is False
    assert ctx.last_outcomes["close_contact"].ok is False
    assert ctx.last_outcomes["verify_hold"].ok is False
    assert ctx.last_outcomes["lift"].ok is False
    assert robot._pending_attribution is not None


def test_eval_one_episode_mid_pick_abort_emits_stage_attribution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    spec = hr.WUJI_HAND2_2_SPEC
    _, lo, hi = spec.load_joint_limits("left")
    limits = np.column_stack([lo, hi])
    lmap = spec.contact_link_map("left")
    contact_names = [lmap[f] for f in spec.fingers if f in lmap]

    class _FakeRobot:
        def __init__(self, side: str):
            self.type = "target"
            self.asset_name = "g1d_wuji_hand2_2"
            self.config_key = side
            self.arm_name = f"{side}_arm"
            self.gripper_name = f"{side}_gripper"
            self.ee_link_name = spec.ee_frame(side)
            self.robot_file = str(spec.robot_dir)
            self.arm_joint_indices = list(range(7))
            self.gripper_joint_indices = list(range(spec.dof))

        def hand_limits(self):
            return limits

    class _FakeArm:
        def __init__(self, env, robot, geo, *, pinch=None):
            self.env = env
            self.robot = robot
            self.geo = geo
            self.pinch = pinch or bpd.PINCHES["g1d_wuji_hand2_2"]
            self.arm_key = robot.arm_name
            self.grip_key = robot.gripper_name
            self._p = np.array([-0.15 if robot.config_key == "left" else 0.15, -0.40, 0.85])
            self._r = Rotation.identity()

        def q(self):
            return np.zeros(7, dtype=float)

        def grasp_point(self):
            return self._p.copy()

        def pose(self):
            return self._p.copy(), self._r

        def reach_error(self, _point, _rot):
            return 0.1

        def ik(self, point, rot):
            return np.zeros(7, dtype=float)

    class _RM:
        robot_list = [_FakeRobot("left"), _FakeRobot("right")]

        @staticmethod
        def process_name(name):
            return name

        @staticmethod
        def get_end_effector_real_val(robot=None, env_idx_list=None):
            q_closed = bpd.get_pinch_config("g1d_wuji_hand2_2", expert_mode="optimized").closed
            return {0: np.asarray(q_closed, dtype=float)}

        @staticmethod
        def get_tactile_contact(_rb, env_idx_list=None):
            return {
                0: {
                    "schema": "robodojo.native_normal_contact.v1",
                    "link_names": contact_names,
                    "normal_force_world_N": [[0.0, 0.0, 0.0]] * len(contact_names),
                }
            }

    class _LM:
        @staticmethod
        def get_instance_pose(_env_idx, label="block_0"):
            return np.array([0.0, -0.42, 0.80]), np.array([1.0, 0.0, 0.0, 0.0])

        @staticmethod
        def get_instance_name(_env_idx, label="block_0"):
            return label

        @staticmethod
        def get_instance_bbox_vertices(_name, _env_idx):
            return np.array([[-0.015, -0.015, -0.015], [0.015, 0.015, 0.015]], dtype=float)

    monkeypatch.setattr(bpd, "PinchArm", _FakeArm)
    monkeypatch.setattr(bpd.sd.Arm, "__init__", lambda self, e, r: None)
    monkeypatch.setattr(bpd.sd.Arm, "pose", lambda self: (np.zeros(3), Rotation.identity()))

    def _fake_super_pick(self, label, lift=bpd.sd.LIFT, close=False, across=None, prefer=None, period=np.pi, arm=None):
        arm = arm or self.arms[0]
        self.holding(arm, 0.03)
        yield {arm.arm_key: [0.0] * 7, arm.grip_key: [0.5]}
        yield {arm.arm_key: [0.0] * 7, arm.grip_key: [0.5]}
        return arm, Rotation.identity(), np.zeros(3), 0.015, 0.8, 0.3

    monkeypatch.setattr(bpd.sd.Robot, "pick", _fake_super_pick)
    monkeypatch.setattr(bpd.sd, "block_pattern_actions", lambda _env, robot: robot.pick("block_0", arm=robot.arms[0]))
    monkeypatch.setattr(bpd.sd, "Limiter", lambda _env: lambda act: act)

    class _FakeEpisode:
        last = (0.01, 0.01, 0.0, 0.0)

        def __init__(self, _env):
            pass

        def step(self):
            return False

    monkeypatch.setattr(bpd.plugin, "Episode", _FakeEpisode)
    monkeypatch.setattr(bpd.plugin, "gripper_openness", lambda _env: [0.5, 0.5])

    env = SimpleNamespace(
        robot_manager=_RM(),
        scene_manager=SimpleNamespace(layout_manager=_LM(), env_origins=np.zeros((1, 3), dtype=float)),
        pattern=[{"pieces": [(0.0, 0.0, 0.0)]}],
        seed=70,
        success=[False],
        end_flag=[False],
        get_obs=lambda: None,
        take_action=lambda _act: None,
        is_episode_end=lambda: True,
    )
    monkeypatch.setenv(bpd.STAGE_LOG_DIR_ENV, str(tmp_path))
    bpd.eval_one_episode(env, None, expert_mode="optimized")

    assert hasattr(env, "dexhand_stage_attribution")
    assert len(env.dexhand_stage_attribution) == 1
    rec = env.dexhand_stage_attribution[0]
    assert rec["episode_id"] == "block_block_0"
    assert rec["accepted"] is False
    assert rec["abort_reason"] == "close_contact:E_NO_CONTACT"
    assert (tmp_path / "block_pattern_70.json").is_file()
