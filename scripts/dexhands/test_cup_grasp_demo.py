"""Pure-CPU tests for scripts/dexhands/cup_grasp_demo.py (M1-M3 closed-loop + baseline)."""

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
from scripts.dexhands import cpu_geometry as cg, cup_grasp_demo as cgd, hand_registry as hr


def test_cup_grasp_pure_cpu_import_hygiene():
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "import scripts.dexhands.cup_grasp_demo as cgd; "
        "assert cgd.CLOSED_LOOP_ENABLED is True; "
        "banned = ('isaacsim', 'omni', 'pxr', 'mujoco', 'open3d', 'trimesh'); "
        "assert not any(m == b or m.startswith(b + '.') for m in sys.modules for b in banned)"
    )
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_expert_mode_cli_and_env_parsing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(cgd.EXPERT_MODE_ENV, raising=False)
    assert cgd.resolve_expert_mode() == "optimized"

    mode, rem = cgd.parse_expert_mode_argv(
        ["--expert-mode", "baseline", "--task_name", "g1d_general_pickup", "--seed", "50"]
    )
    assert mode == "baseline"
    assert rem == ["--task_name", "g1d_general_pickup", "--seed", "50"]

    monkeypatch.setenv(cgd.EXPERT_MODE_ENV, "baseline")
    mode_env, rem_env = cgd.parse_expert_mode_argv(["--task_name", "g1d_general_pickup"])
    assert mode_env == "baseline"
    assert rem_env == ["--task_name", "g1d_general_pickup"]

    mode_override, _ = cgd.parse_expert_mode_argv(["--expert-mode", "optimized", "--seed", "1"])
    assert mode_override == "optimized"

    with pytest.raises(ValueError, match="Unsupported expert mode"):
        cgd.resolve_expert_mode("unknown_mode")


@pytest.mark.parametrize(
    "hand_name",
    ["g1d_sharpa_wave", "g1d_wuji_hand2_2", "g1d_wuji_hand2_1", "g1d_inspire_rh56dftp"],
)
def test_run_closed_loop_cup_grasp_all_builtin_hands_and_obj_mesh(hand_name: str, tmp_path: Path):
    res_default = cgd.run_closed_loop_cup_grasp(None, hand=hand_name)
    assert res_default.ok is True
    assert res_default.code == "E_OK"
    assert res_default.stage == "lift"

    obj_path = tmp_path / "cup.obj"
    obj_path.write_text(
        "v -0.04 -0.04 -0.055\nv 0.04 0.04 0.055\n",
        encoding="utf-8",
    )
    res_obj = cgd.run_closed_loop_cup_grasp(obj_path, hand=hand_name)
    assert res_obj.ok is True
    assert res_obj.code == "E_OK"

    geom_cup = cg.CylinderGeom(radius=0.038, half_length=0.055)
    res_geom = cgd.run_closed_loop_cup_grasp(geom_cup, hand=hand_name)
    assert res_geom.ok is True


def test_extensible_custom_dexhand_spec_registration():
    custom_spec = replace(hr.SHARPA_WAVE_SPEC, name="custom_cup_hand_test", aliases=())
    hr.register_dexhand_spec(custom_spec)
    try:
        cfg = cgd.get_cup_hand_config(custom_spec.name)
        assert len(cfg.preshape) == custom_spec.dof
        res = cgd.run_closed_loop_cup_grasp(None, hand=custom_spec.name)
        assert res.ok is True
        assert res.code == "E_OK"
    finally:
        hr.DEXHAND_REGISTRY.pop(custom_spec.name, None)


def test_cup_grasp_failure_codes_repair_and_baseline_ab(tmp_path: Path):
    # Unreachable target returns E_IK_UNREACHABLE
    r_unreach = cgd.run_closed_loop_cup_grasp(SimpleNamespace(unreachable=True), hand="g1d_sharpa_wave")
    assert r_unreach.ok is False
    assert r_unreach.code == "E_IK_UNREACHABLE"
    assert r_unreach.stage == "approach"

    # Recoverable pregrasp collision, early collision, and no-contact: baseline fails, optimized repairs
    for flag, expected_code in (
        ("pregrasp_collision", "E_PREGRASP_COLLISION"),
        ("early_collision", "E_ONSET_EARLY_COLLISION"),
        ("no_contact", "E_NO_CONTACT"),
    ):
        target_fault = SimpleNamespace(**{flag: True})
        r_base = cgd.run_closed_loop_cup_grasp(target_fault, hand="g1d_wuji_hand2_2", expert_mode="baseline")
        assert r_base.ok is False
        assert r_base.code == expected_code

        r_opt = cgd.run_closed_loop_cup_grasp(target_fault, hand="g1d_wuji_hand2_2", expert_mode="optimized")
        assert r_opt.ok is True
        assert r_opt.code == "E_OK"
        assert r_opt.metrics["retries"] >= 1

    # Empty-air closure must fail closed even in optimized mode
    r_air = cgd.run_closed_loop_cup_grasp(SimpleNamespace(empty_air=True), hand="g1d_wuji_hand2_2")
    assert r_air.ok is False
    assert r_air.code == "E_NO_CONTACT"

    # Topple and drop terminal failure codes
    r_top = cgd.run_closed_loop_cup_grasp(SimpleNamespace(toppled=True), hand="g1d_sharpa_wave")
    assert r_top.ok is False and r_top.code == "E_OBJECT_TOPPLED"

    r_drop = cgd.run_closed_loop_cup_grasp(SimpleNamespace(dropped=True), hand="g1d_sharpa_wave")
    assert r_drop.ok is False and r_drop.code == "E_SLIP_OR_DROP"

    # Stage attribution sidecar compatibility with stage_attribution.py
    sidecar = tmp_path / "cup_stage.json"
    cgd.run_closed_loop_cup_grasp(
        SimpleNamespace(pregrasp_collision=True), hand="g1d_sharpa_wave", stage_log_path=sidecar
    )
    rec = sa.episode_record_from_sidecar(sidecar)
    assert rec.accepted is True
    assert rec.task == "g1d_general_pickup"
    assert rec.retries >= 1
    funnel = sa.analyze_stage_funnel([rec])
    assert funnel.overall_sr == pytest.approx(1.0)


def _make_mock_cup_env(hand_name: str):
    spec = cgd._resolve_dexhand_spec(hand_name)
    joints_l, lo_l, hi_l = spec.load_joint_limits("left")
    joints_r, _, _ = spec.load_joint_limits("right")
    limits = np.column_stack([lo_l, hi_l])

    class _FakeKeyData:
        def __init__(self, pos_offset):
            self.joint_pos = np.zeros((1, 20), dtype=float)
            self.soft_joint_pos_limits = np.tile(np.array([[-2.5, 2.5]], dtype=float), (1, 20, 1))
            self.body_link_pose_w = np.zeros((1, 4, 7), dtype=float)
            self.body_link_pose_w[0, :, :3] = pos_offset
            self.body_link_pose_w[0, :, 3] = 1.0
            self.root_pos_w = np.array([[0.0, -0.73, 0.11, 1.0, 0.0, 0.0, 0.0]], dtype=float)
            self.root_quat_w = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=float)

    class _FakeRobot:
        def __init__(self, side: str, key_obj):
            self.type = "target"
            self.asset_name = hand_name
            self.config_key = side
            self.arm_name = f"{side}_arm"
            self.gripper_name = f"{side}_gripper"
            self.ee_link_name = spec.ee_frame(side)
            self.arm_joint_indices = list(range(7))
            self.gripper_joint_indices = list(range(len(joints_l)))
            self.body_dims = {"waist_joint_state": 2, "lift_joint_state": 1}
            self.key_obj = key_obj

        def hand_limits(self):
            return limits

    left_key = SimpleNamespace(
        body_names=[spec.ee_frame("left"), "a", "b", "c"],
        data=_FakeKeyData(np.array([-0.25, -0.40, 0.85])),
    )
    right_key = SimpleNamespace(
        body_names=[spec.ee_frame("right"), "a", "b", "c"],
        data=_FakeKeyData(np.array([0.25, -0.40, 0.85])),
    )
    left = _FakeRobot("left", left_key)
    right = _FakeRobot("right", right_key)
    lmap = spec.contact_link_map("left")
    contact_names = [lmap[f] for f in spec.fingers if f in lmap]

    class _RM:
        robot_list = [left, right]
        robot_key = [left_key, right_key]

        @staticmethod
        def process_name(name):
            return name

        @staticmethod
        def get_body_state(_rb, env_idx_list=None):
            return {0: {"waist_joint_state": np.array([0.0, 0.0]), "lift_joint_state": np.array([0.05])}}

        @staticmethod
        def get_end_effector_real_val(robot=None, env_idx_list=None):
            return {0: np.asarray(cgd.get_cup_hand_config(hand_name).closed, dtype=float)}

        @staticmethod
        def get_tactile_contact(_rb, env_idx_list=None):
            forces = [[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * max(0, len(contact_names) - 2)
            return {
                0: {
                    "schema": "robodojo.native_normal_contact.v1",
                    "link_names": contact_names,
                    "normal_force_world_N": forces[: len(contact_names)],
                }
            }

    class _LM:
        @staticmethod
        def get_instance_pose(_env_idx, label="target"):
            return np.array([-0.10, -0.40, 0.805]), np.array([1.0, 0.0, 0.0, 0.0])

        @staticmethod
        def get_instance_name(_env_idx, label="target"):
            return "cup_0"

        @staticmethod
        def get_instance_bbox_vertices(_name, _env_idx):
            return np.array([[-0.04, -0.04, -0.055], [0.04, 0.04, 0.055]], dtype=float)

    class _FakeHandArm:
        def __init__(self, env, robot, reach):
            self.env = env
            self.robot = robot
            self.REACH = np.asarray(reach, dtype=float)
            self.arm_key = robot.arm_name
            self.grip_key = robot.gripper_name
            self._p = np.array([-0.25 if robot.config_key == "left" else 0.25, -0.40, 0.85])
            self._r = Rotation.identity()

        def q(self):
            return np.zeros(7, dtype=float)

        def grasp_point(self):
            return self._p.copy()

        def pose(self):
            return self._p.copy(), self._r

        def ik(self, point, rot):
            self._p = np.asarray(point, dtype=float).copy()
            self._r = rot
            return np.zeros(7, dtype=float)

    env = SimpleNamespace(
        robot_manager=_RM(),
        scene_manager=SimpleNamespace(layout_manager=_LM(), env_origins=np.zeros((1, 3), dtype=float)),
        success=[True],
        end_flag=[False],
        task_name="g1d_general_pickup",
        seed=50,
    )
    return env, _FakeHandArm, _joints_len(joints_l, joints_r)


def _joints_len(jl, jr):
    return len(jl), len(jr)


@pytest.mark.parametrize("hand_name", ["g1d_sharpa_wave", "g1d_wuji_hand2_2"])
def test_cup_actions_baseline_and_optimized_mock_rollout(hand_name: str, monkeypatch: pytest.MonkeyPatch):
    env, fake_arm_cls, (dof_l, _) = _make_mock_cup_env(hand_name)
    monkeypatch.setattr(cgd, "HandArm", fake_arm_cls)
    monkeypatch.setattr(
        cgd.sd,
        "Arm",
        lambda e, r: fake_arm_cls(e, r, np.zeros(3)),
    )

    base_actions = list(cgd.cup_actions(env, expert_mode="baseline"))
    opt_actions = list(cgd.cup_actions(env, expert_mode="optimized"))
    assert len(base_actions) >= 180
    assert len(opt_actions) >= 180
    for act in (base_actions[-1], opt_actions[-1]):
        assert len(act["left_gripper"]) == dof_l
        assert "lift_joint_state" in act
        assert "waist_joint_state" in act

    assert hasattr(env, "dexhand_stage_attribution")
    rec = sa.episode_record_from_sidecar(env.dexhand_stage_attribution)
    assert rec.hand_name == cgd._resolve_dexhand_spec(hand_name).robot_model
    assert set(rec.outcomes) >= {"pre_shape", "approach", "descend", "close_contact", "verify_hold", "lift"}


def test_cup_actions_pretilted_25deg_cup_does_not_abort_in_descend(monkeypatch: pytest.MonkeyPatch):
    # 1. Pre-tilted 25 deg cup must NOT false-abort during descend (relative tilt == 0 <= 45 deg).
    env, fake_arm_cls, _ = _make_mock_cup_env("g1d_sharpa_wave")
    monkeypatch.setattr(cgd, "HandArm", fake_arm_cls)
    monkeypatch.setattr(cgd.sd, "Arm", lambda e, r: fake_arm_cls(e, r, np.zeros(3)))

    xyzw_25 = Rotation.from_euler("x", 25.0, degrees=True).as_quat()
    wxyz_25 = np.array([xyzw_25[3], xyzw_25[0], xyzw_25[1], xyzw_25[2]], dtype=float)
    env.scene_manager.layout_manager.get_instance_pose = lambda _env_idx, label="target": (
        np.array([-0.10, -0.40, 0.805]),
        wxyz_25.copy(),
    )

    actions_25 = list(cgd.optimized_cup_actions(env))
    assert len(actions_25) >= 180
    attr_25 = env.dexhand_stage_attribution
    assert attr_25["abort_reason"] is None
    assert attr_25["last_outcomes"]["descend"]["ok"] is True

    # 2. Additional +50 deg relative tilt during descend (25 -> 75 deg) MUST trigger descend:E_OBJECT_TOPPLED.
    env_topple, fake_arm_cls2, _ = _make_mock_cup_env("g1d_sharpa_wave")
    monkeypatch.setattr(cgd, "HandArm", fake_arm_cls2)
    monkeypatch.setattr(cgd.sd, "Arm", lambda e, r: fake_arm_cls2(e, r, np.zeros(3)))

    xyzw_75 = Rotation.from_euler("x", 75.0, degrees=True).as_quat()
    wxyz_75 = np.array([xyzw_75[3], xyzw_75[0], xyzw_75[1], xyzw_75[2]], dtype=float)
    calls = {"n": 0}

    def _pose_that_topples_in_descend(_env_idx, label="target"):
        calls["n"] += 1
        # Initial calls (pre-shape/init) see 25 deg; during descend calls see 75 deg (+50 deg relative)
        q = wxyz_25 if calls["n"] <= 3 else wxyz_75
        return np.array([-0.10, -0.40, 0.805]), q.copy()

    env_topple.scene_manager.layout_manager.get_instance_pose = _pose_that_topples_in_descend
    list(cgd.optimized_cup_actions(env_topple))
    attr_topple = env_topple.dexhand_stage_attribution
    assert attr_topple["abort_reason"] == "descend:E_OBJECT_TOPPLED"
    assert attr_topple["last_outcomes"]["descend"]["ok"] is False
    assert attr_topple["last_outcomes"]["descend"]["code"] == "E_OBJECT_TOPPLED"


def test_optimized_cup_actions_calibrated_closure_and_zero_drift(monkeypatch: pytest.MonkeyPatch):
    from scripts.dexhands import dexagent_tools as dt

    # 1. Sharpa (ideal_pd) preserves side_grasp thumb anchor [:k] and moderates 4-finger curl [k:] to reduce -Y drag
    spec = hr.SHARPA_WAVE_SPEC
    hand_sw = cgd.HANDS["g1d_sharpa_wave"]
    q_cal = cgd._calibrated_cup_closed(spec, hand_sw, 0.036, hand_name="g1d_sharpa_wave")
    k_thumb = int(hand_sw.thumb_first)
    np.testing.assert_allclose(q_cal[:k_thumb], hand_sw.closed[:k_thumb], atol=1e-12)
    expected_fingers = hand_sw.preshape[k_thumb:] + 0.85 * (hand_sw.closed[k_thumb:] - hand_sw.preshape[k_thumb:])
    np.testing.assert_allclose(q_cal[k_thumb:], expected_fingers, atol=1e-12)

    rig = dt.HandRig.from_spec(spec, "left")
    rot_t, reach = cgd.side_grasp(hand_sw, -1.0, 0.036)
    T_grip = cgd._wrist_T_from_grasp_point([0.0, 0.0, 0.0], rot_t, reach)
    tips_base = rig.tip_positions(hand_sw.closed, T_wrist=T_grip)
    tips_cal = rig.tip_positions(q_cal, T_wrist=T_grip)
    thumb_tip = tips_cal["thumb"]
    assert float(np.hypot(thumb_tip[0], thumb_tip[1])) >= 0.028
    assert float(thumb_tip[1]) <= -0.028
    for finger in ("index", "middle", "ring", "pinky"):
        y_tip = float(tips_cal[finger][1])
        assert -0.036 <= y_tip <= -0.015
        assert y_tip >= float(tips_base[finger][1]) + 0.010

    # 1b. Generic/custom DexHandSpec (not in HANDS) still uses power_cylindrical calibration
    custom_cal_spec = replace(hr.SHARPA_WAVE_SPEC, name="custom_power_cyl_hand", aliases=())
    q_custom_cal = cgd._calibrated_cup_closed(custom_cal_spec, hand_sw, 0.036, hand_name="custom_power_cyl_hand")
    syn = custom_cal_spec.power_cylindrical
    expected_custom = np.asarray(syn.target_t0_q, dtype=float) + 0.50 * (
        np.asarray(syn.target_t1_q, dtype=float) - np.asarray(syn.target_t0_q, dtype=float)
    )
    np.testing.assert_allclose(q_custom_cal, expected_custom, atol=1e-12)

    # 2. _scale_closed with q_closed_base cinches forward from q_cal instead of reverting to HANDS[...].closed
    q_cinch = cgd._scale_closed(hand_sw, cinch_delta_rad=0.15, q_closed_base=q_cal)
    assert q_cinch[0] == pytest.approx(q_cal[0] + 0.15)  # thumb CMC cinches forward from anchored thumb
    assert q_cinch[5] == pytest.approx(q_cal[5] + 0.15)  # index MCP_FE cinches forward from q_cal (1.17 vs 1.35)

    # 3. Wuji (implicit) matches baseline_cup_actions to exact 0.0 across approach+descend+close (no 2.22e-16 drift)
    env_wb, fake_arm_wb, _ = _make_mock_cup_env("g1d_wuji_hand2_2")
    env_wo, fake_arm_wo, _ = _make_mock_cup_env("g1d_wuji_hand2_2")
    monkeypatch.setattr(cgd, "HandArm", fake_arm_wb)
    monkeypatch.setattr(cgd.sd, "Arm", lambda e, r: fake_arm_wb(e, r, np.zeros(3)))
    wuji_base = list(cgd.baseline_cup_actions(env_wb))
    monkeypatch.setattr(cgd, "HandArm", fake_arm_wo)
    monkeypatch.setattr(cgd.sd, "Arm", lambda e, r: fake_arm_wo(e, r, np.zeros(3)))
    wuji_opt = list(cgd.optimized_cup_actions(env_wo))
    for step_idx in range(160):
        for k in ("left_arm", "right_arm", "left_gripper", "right_gripper", "lift_joint_state", "waist_joint_state"):
            assert np.max(np.abs(np.asarray(wuji_base[step_idx][k]) - np.asarray(wuji_opt[step_idx][k]))) == 0.0

    # 4. Sharpa baseline stays untouched (uses HANDS["g1d_sharpa_wave"].closed) while optimized uses calibrated closure
    env_sb, fake_arm_sb, _ = _make_mock_cup_env("g1d_sharpa_wave")
    env_so, fake_arm_so, _ = _make_mock_cup_env("g1d_sharpa_wave")
    monkeypatch.setattr(cgd, "HandArm", fake_arm_sb)
    monkeypatch.setattr(cgd.sd, "Arm", lambda e, r: fake_arm_sb(e, r, np.zeros(3)))
    sharpa_base = list(cgd.baseline_cup_actions(env_sb))
    monkeypatch.setattr(cgd, "HandArm", fake_arm_so)
    monkeypatch.setattr(cgd.sd, "Arm", lambda e, r: fake_arm_so(e, r, np.zeros(3)))
    sharpa_opt = list(cgd.optimized_cup_actions(env_so))
    np.testing.assert_allclose(sharpa_base[-1]["left_gripper"], hand_sw.closed, atol=1e-12)
    q_cal_r040 = cgd._calibrated_cup_closed(spec, hand_sw, 0.040, hand_name="g1d_sharpa_wave")
    assert not np.allclose(sharpa_opt[170]["left_gripper"], hand_sw.closed)
    np.testing.assert_allclose(sharpa_opt[170]["left_gripper"], q_cal_r040, atol=1e-12)

    # 5. Custom registered DexHandSpec succeeds cleanly in optimized_cup_actions
    custom_spec = replace(hr.SHARPA_WAVE_SPEC, name="custom_cup_opt_test", aliases=())
    hr.register_dexhand_spec(custom_spec)
    try:
        env_c, fake_arm_c, _ = _make_mock_cup_env(custom_spec.name)
        monkeypatch.setattr(cgd, "HandArm", fake_arm_c)
        monkeypatch.setattr(cgd.sd, "Arm", lambda e, r: fake_arm_c(e, r, np.zeros(3)))
        acts_c = list(cgd.optimized_cup_actions(env_c))
        assert len(acts_c) >= 180
        assert env_c.dexhand_stage_attribution["abort_reason"] is None
    finally:
        hr.DEXHAND_REGISTRY.pop(custom_spec.name, None)
