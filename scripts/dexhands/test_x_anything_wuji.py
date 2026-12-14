"""CPU unit tests for G1-D Wuji Hand 2.1 (57D wholebody) X-Anything experts, plugins, and contracts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from env.observation_manager import vision_utils
from scripts.datagen import early_abort, export
from scripts.datagen.plugins import (
    g1d_handover_anything_wuji_hand2_1 as pl_ho,
    g1d_pick_anything_wuji_hand2_1 as pl_pick,
    g1d_place_anything_wuji_hand2_1 as pl_place,
    g1d_put_anything_in_wuji_hand2_1 as pl_put,
)
from scripts.dexhands import kinematics as dex_kin, pour_beans_sharpa as pbs, x_anything_wuji as xaw
from scripts.objects import affordance as aff

ROOT = Path(__file__).resolve().parents[2]
WUJI_DIR = ROOT / "real2sim" / "robot" / "g1d_wuji_hand2_1"


def test_wuji_urdf_mirror_symmetry_and_contract_limits():
    contract = json.loads((WUJI_DIR / "model_contract.json").read_text(encoding="utf-8"))
    root = ET.parse(WUJI_DIR / "robot.urdf").getroot()
    l_joints = contract["hands"]["left"]["joints"]
    r_joints = contract["hands"]["right"]["joints"]
    assert len(l_joints) == xaw.HAND_DIM == 20
    assert len(r_joints) == xaw.HAND_DIM == 20

    q_test = np.array([0.2, -1.0, 0.8, 0.7] + [0.6, 0.1, 0.8, 0.5] * 4, dtype=np.float64)
    q_map = {lj: float(q_test[i]) for i, lj in enumerate(l_joints)}
    q_map.update({rj: float(q_test[i] * xaw.RIGHT_JOINT_SIGNS[i]) for i, rj in enumerate(r_joints)})
    tf = dex_kin.fk(root, q_map)
    tl = np.linalg.inv(tf["l_mount"])
    tr = np.linalg.inv(tf["r_mount"])
    mirror = np.diag([1.0, -1.0, 1.0])
    for finger in ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky"):
        pl = (tl @ tf[f"l_{finger}_distal"])[:3, 3]
        pr = (tr @ tf[f"r_{finger}_distal"])[:3, 3]
        assert np.linalg.norm(mirror @ pl - pr) < 1e-6


@pytest.mark.parametrize("primitive", ["power_wrap", "tripod_pinch", "lateral"])
@pytest.mark.parametrize("half_width", [0.012, 0.025, 0.036, 0.045])
def test_primitive_hand_poses_within_contract_limits(primitive, half_width):
    lim = xaw.default_wuji_limits("left")
    open_q, pre_q, thumb_q, closed_q = xaw.primitive_hand_poses(primitive, half_width, lim)
    for arr in (open_q, pre_q, thumb_q, closed_q):
        assert arr.shape == (20,)
        assert np.all(np.isfinite(arr))
        assert np.all(arr >= lim[:, 0] - 1e-7)
        assert np.all(arr <= lim[:, 1] + 1e-7)
        # Inter-finger abduction stays strictly zero
        assert np.allclose(arr[list(xaw.MCP_ABD_INDICES)], 0.0)
    # Thumb-first stage keeps fingers at preshape
    assert np.allclose(thumb_q[xaw.THUMB_COUNT :], pre_q[xaw.THUMB_COUNT :])
    assert np.allclose(thumb_q[: xaw.THUMB_COUNT], closed_q[: xaw.THUMB_COUNT])
    # Narrower objects close tighter than wider objects
    if primitive == "power_wrap":
        _, _, _, q_narrow = xaw.primitive_hand_poses(primitive, 0.015, lim)
        _, _, _, q_wide = xaw.primitive_hand_poses(primitive, 0.044, lim)
        assert q_narrow[4] > q_wide[4]  # index mcp_flex


def test_primitive_hand_poses_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown Wuji"):
        xaw.primitive_hand_poses("invalid_prim", 0.025)


@pytest.mark.parametrize("primitive", ["power_wrap", "tripod_pinch", "lateral"])
def test_primitive_grasp_frame_left_right_mirror(primitive):
    rot_l, reach_l, grip_l = xaw.primitive_grasp_frame(primitive, -1.0, 0.028, 0.10)
    rot_r, reach_r, grip_r = xaw.primitive_grasp_frame(primitive, 1.0, 0.028, 0.10)
    assert grip_l == pytest.approx(grip_r)
    assert reach_l[0] == pytest.approx(reach_r[0])
    assert reach_l[1] == pytest.approx(-reach_r[1])
    assert reach_l[2] == pytest.approx(reach_r[2])
    assert np.isfinite(rot_l.as_quat()).all() and np.isfinite(rot_r.as_quat()).all()


def test_tactile_closure_gate_opposing_contact_and_force_cap():
    lim = xaw.default_wuji_limits("left")
    q0 = xaw.PRESHAPE_POSE.copy()
    gate = xaw.WujiTactileClosureGate("tripod_pinch", limits=lim)
    assert gate.update(None, q0) is None
    # Ring/pinky contact alone should NOT trigger tripod_pinch
    assert gate.update(np.array([0.8, 0.0, 0.0, 1.5, 1.5]), q0) is None
    # Thumb + index triggers after hold_steps=2
    assert gate.update(np.array([0.5, 0.6, 0.0, 0.0, 0.0]), q0) is None
    locked = gate.update(np.array([0.5, 0.6, 0.0, 0.0, 0.0]), q0)
    assert locked is not None
    assert gate.trigger_reason == "opposing_contact"
    assert locked.shape == (20,)
    # Abduction joints & thumb_cmc_abd must NOT be modified by preload
    assert locked[1] == pytest.approx(q0[1])
    for idx in xaw.MCP_ABD_INDICES:
        assert locked[idx] == pytest.approx(q0[idx])
    # Flexion joints increased by preload_delta (clipped to limits)
    assert locked[2] > q0[2]
    assert locked[4] > q0[4]

    # Force cap locks immediately without adding extra preload
    cap_gate = xaw.WujiTactileClosureGate("power_wrap", limits=lim)
    capped = cap_gate.update(np.array([6.5, 0.0, 0.0, 0.0, 0.0]), q0)
    assert capped is not None
    assert cap_gate.trigger_reason == "force_cap"
    assert np.allclose(capped, xaw.clip_wuji_hand(q0, lim))


def test_wholebody_limiter_57d_rate_limits():
    lim = xaw.default_wuji_limits("left")
    arms = [
        SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state", hand_limits=lim),
        SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state", hand_limits=lim),
    ]
    q0 = {a.arm_key: np.zeros(7) for a in arms}
    h0 = {a.grip_key: np.zeros(20) for a in arms}
    arm_lim = {a.arm_key: np.tile([-2.5, 2.5], (7, 1)) for a in arms}
    limiter = pbs.WholeBodyLimiter(arms, q0, h0, np.zeros(2), np.array([0.05]), arm_lim)

    cmd = {
        "left_arm_joint_state": np.full(7, 0.5),
        "left_ee_joint_state": xaw.adapted_closed_pose(0.025, lim),
        "right_arm_joint_state": np.zeros(7),
        "right_ee_joint_state": np.zeros(20),
        "waist_joint_state": [0.1, 0.25],
        "lift_joint_state": [0.20],
    }
    steps = list(limiter.step(cmd, loaded={"left_arm_joint_state": True}))
    assert len(steps) >= 20
    prev = {
        "left_arm_joint_state": np.zeros(7),
        "left_ee_joint_state": np.zeros(20),
        "waist_joint_state": np.zeros(2),
        "lift_joint_state": np.array([0.05]),
    }
    for s in steps:
        assert len(s["left_ee_joint_state"]) == 20
        assert len(s["right_ee_joint_state"]) == 20
        arm_d = np.max(np.abs(s["left_arm_joint_state"] - prev["left_arm_joint_state"]))
        waist_d = np.max(np.abs(np.asarray(s["waist_joint_state"]) - prev["waist_joint_state"]))
        lift_d = np.max(np.abs(np.asarray(s["lift_joint_state"]) - prev["lift_joint_state"]))
        assert arm_d <= pbs.ARM_VMAX_LOADED / 30 + 1e-9
        assert waist_d <= pbs.WAIST_VMAX / 30 + 1e-9
        assert lift_d <= pbs.LIFT_VMAX / 30 + 1e-9
        prev = {k: np.asarray(s[k], dtype=float) for k in prev}


def test_env_and_robot_configs_and_robot_info():
    robot_info = json.loads((ROOT / "env_cfg/robot/_robot_info.json").read_text(encoding="utf-8"))
    for scene, cfg_name, robot_name, expected_robot_name in (
        ("g1d_wuji_hand2_1.yml", "g1d_wuji_hand2_1", "g1d_wuji_hand2_1", "g1d_wuji_hand2_1"),
        (
            "g1d_wuji_hand2_1_with_glove.yml",
            "g1d_wuji_hand2_1_with_glove",
            "g1d_wuji_hand2_1_with_glove",
            "g1d_wuji_hand2_1_with_glove",
        ),
    ):
        env_cfg = yaml.safe_load((ROOT / "env_cfg" / scene).read_text(encoding="utf-8"))
        assert env_cfg["config_name"] == cfg_name
        assert env_cfg["config"]["robot"] == robot_name
        assert env_cfg["observation"]["robot"]["ee_state"] == "measured"
        rob_cfg = yaml.safe_load((ROOT / "env_cfg/robot" / f"{robot_name}.yml").read_text(encoding="utf-8"))
        assert rob_cfg["robots"][0]["robot_name"] == expected_robot_name
        if "init_joint_pos" in rob_cfg["robots"][0]:
            assert "left_shoulder_pitch_joint" in rob_cfg["robots"][0]["init_joint_pos"]
        assert robot_info[robot_name] == {"arm_dim": [7, 7], "ee_dim": [20, 20]}


def test_plugins_early_abort_and_handover_link_names():
    root = ET.parse(WUJI_DIR / "robot.urdf").getroot()
    urdf_links = {el.get("name") for el in root.findall("link")}
    for side, prefix in (("left", "l_"), ("right", "r_")):
        for name in pl_ho.WUJI_ARM_LINKS:
            assert f"{side}_{name}" in urdf_links
        for name in pl_ho.WUJI_HAND_LINKS:
            assert f"{prefix}{name}" in urdf_links

    assert pl_pick.TASK == "g1d_pick_anything"
    assert pl_place.TASK == "g1d_place_anything"
    assert pl_put.TASK == "g1d_put_anything_in"
    assert pl_ho.TASK == "g1d_handover_anything"
    assert "scripts.datagen.plugins.g1d_pick_anything_wuji_hand2_1" in early_abort.PICK
    assert "scripts.datagen.plugins.g1d_place_anything_wuji_hand2_1" in early_abort.PLACE
    assert "scripts.datagen.plugins.g1d_put_anything_in_wuji_hand2_1" in early_abort.PLACE
    assert "scripts.datagen.plugins.g1d_handover_anything_wuji_hand2_1" in early_abort.HANDOVER


def test_export_57d_schema_card_and_non_mixing_guard():
    contract = json.loads((WUJI_DIR / "model_contract.json").read_text(encoding="utf-8"))
    q = {
        "accepted": True,
        "task": "g1d_pick_anything",
        "plugin": "g1d_pick_anything_wuji_hand2_1",
        "hold_frames": 30,
        "acceptance_version": "pick_anything_wuji_hand2_1_v1",
        "robot_model": "g1d_wuji_hand2_1",
        "env_cfg": "g1d_office_wuji_hand2_1_x_anything_wb",
        "config_name": "g1d",
        "physics_dt": 1.0 / 300.0,
        "layout_seed": 3000,
        "layout_id": 0,
        "instruction": "Pick up the mug.",
        "cameras": ["cam_head", "cam_head_right"],
        "state_keys": [
            "left_arm_joint_state",
            "left_ee_joint_state",
            "right_arm_joint_state",
            "right_ee_joint_state",
            "waist_joint_state",
            "lift_joint_state",
        ],
        "state_dims": {
            "left_arm_joint_state": 7,
            "left_ee_joint_state": 20,
            "right_arm_joint_state": 7,
            "right_ee_joint_state": 20,
            "waist_joint_state": 2,
            "lift_joint_state": 1,
        },
        "hand_joint_names": {
            "left_ee_joint_state": contract["hands"]["left"]["joints"],
            "right_ee_joint_state": contract["hands"]["right"]["joints"],
        },
        "tactile": {
            "physx_elastomer_force": {
                "channels": 10,
                "link_names": [
                    f"{p}{f}_distal"
                    for p in ("l_", "r_")
                    for f in ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
                ],
                "unit": "N",
            }
        },
    }
    motors = export.state_motor_names(q)
    assert len(motors) == 57
    assert motors[0] == "left_joint_0" and motors[26] == "left_joint_26"
    assert motors[27] == "right_joint_0" and motors[53] == "right_joint_26"
    assert motors[54:] == ["waist_yaw", "waist_pitch", "lift_height"]

    schema = export.lerobot_feature_schema(q, include_tactile=True)
    assert schema["observation.state"]["shape"] == (57,)
    assert schema["action"]["shape"] == (57,)
    assert schema["observation.tactile.physx_elastomer_force_n"]["shape"] == (10, 3)

    md = export.card(
        "g1d_pick_anything_wuji_r1",
        {"task": "g1d_pick_anything"},
        [(Path("ep.hdf5"), q)],
        {"episodes": 1, "frames": 100, "fps": 30},
    )
    assert "Wuji Hand 2.1 20-DoF hands" in md
    assert "(57): `[L7, L20, R7, R20]`" in md
    assert export._effective_robot_model(q) == "g1d_wuji_hand2_1"


def test_vision_utils_and_affordance_schema_for_wuji_hand2_1():
    fake_env = SimpleNamespace(
        robot_manager=SimpleNamespace(robot_list=[SimpleNamespace(type="target", asset_name="g1d_wuji_hand2_1")])
    )
    assert vision_utils.detect_gripper_types(fake_env, {"wuji_hand2_1": [{}], "sharpa_wave": [{}]}) == ("wuji_hand2_1",)
    assert vision_utils.detect_gripper_types(fake_env, {"sharpa_wave": [{}], "dex1_1": [{}]}) == ("sharpa_wave",)
    assert vision_utils.detect_gripper_types(fake_env, {"dex1_1": [{}]}) == ("dex1_1",)

    joints, lo, hi = aff.load_wuji_hand2_1_joint_limits("left")
    assert len(joints) == 20 and len(lo) == 20 and len(hi) == 20
    payload = {
        "schema_version": 1,
        "asset_id": "test/obj/00000",
        "mesh_hash": "sha256:" + "a" * 64,
        "scale_ref": 1.0,
        "bounds": {"min": [-0.03, -0.03, 0.0], "max": [0.03, 0.03, 0.10], "extents": [0.06, 0.06, 0.10]},
        "symmetry": {"z_axis": "continuous"},
        "functional_frame": {"origin": [0.0, 0.0, 0.05], "up": [0.0, 0.0, 1.0], "front": [1.0, 0.0, 0.0]},
        "grasps": {
            "wuji_hand2_1": [
                {
                    "id": "w000",
                    "position": [0.0, 0.0, 0.05],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "width": 0.06,
                    "score": 0.9,
                    "part_tag": "body",
                    "tag_source": "geometry",
                    "verified": False,
                    "hand_side": "left",
                    "ee_frame": "l_mount",
                    "grasp_type": "power_cylindrical",
                    "wrist_position": [0.0, 0.04, 0.15],
                    "wrist_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "preshape_qpos": xaw.PRESHAPE_POSE.tolist(),
                    "target_qpos": xaw.adapted_closed_pose(0.03).tolist(),
                    "close_schedule": {"thumb_first_joints": 4, "thumb_lead_ratio": 0.35},
                    "contact_fingers": ["thumb", "index", "middle", "ring", "pinky"],
                }
            ]
        },
    }
    errors, _ = aff.validate_affordance(payload)
    assert errors == []

    # Invalid DoF must be caught
    payload["grasps"]["wuji_hand2_1"][0]["target_qpos"] = [0.0] * 22
    bad_errors, _ = aff.validate_affordance(payload)
    assert any("must be 20 finite numbers" in e for e in bad_errors)


def test_resolve_primitive_intercepts_lateral_and_limiter_clips_init_waist():
    # Flat elongated bar that Sharpa/base heuristic maps to 'lateral' must route to 'tripod_pinch' automatically,
    # while explicit override='lateral' remains honored.
    flat_bar = np.array([0.16, 0.04, 0.025], dtype=np.float64)
    assert xaw.resolve_primitive(flat_bar) == "tripod_pinch"
    assert xaw.resolve_primitive(flat_bar, override="lateral") == "lateral"

    # Out-of-limit physics-settled init_waist (-0.055 < -0.04) must be clipped inside WAIST_LIMITS at every step.
    lim = xaw.default_wuji_limits("left")
    arms = [
        SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state", hand_limits=lim),
        SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state", hand_limits=lim),
    ]
    q0 = {a.arm_key: np.zeros(7) for a in arms}
    h0 = {a.grip_key: np.zeros(20) for a in arms}
    arm_lim = {a.arm_key: np.tile([-2.5, 2.5], (7, 1)) for a in arms}
    limiter = pbs.WholeBodyLimiter(arms, q0, h0, np.array([0.0, -0.055]), np.array([-0.005]), arm_lim)
    steps = list(
        limiter.step(
            {
                "left_arm_joint_state": np.full(7, 0.4),
                "waist_joint_state": [0.0, 0.15],
                "lift_joint_state": [0.10],
            }
        )
    )
    assert len(steps) >= 10
    for s in steps:
        w = np.asarray(s["waist_joint_state"], dtype=float)
        lf = np.asarray(s["lift_joint_state"], dtype=float)
        assert np.all(w >= pbs.WAIST_LIMITS[:, 0] - 1e-9)
        assert np.all(w <= pbs.WAIST_LIMITS[:, 1] + 1e-9)
        assert np.all(lf >= pbs.LIFT_LIMITS[:, 0] - 1e-9)
        assert np.all(lf <= pbs.LIFT_LIMITS[:, 1] + 1e-9)


def test_lift_with_ceiling_protection_recovers_from_jammed_column():
    # Simulate a physically jammed lift column (grasp_point z stays fixed at 0.90 during hold_steps)
    # and verify _lift_with_ceiling_protection triggers arm-IK fallback for the full remaining lift_delta.
    moved: list[tuple[int, np.ndarray]] = []

    class _FakeArm:
        arm_key = "right_arm_joint_state"

        def grasp_point(self):
            return np.array([0.10, -0.40, 0.90], dtype=np.float64)

    class _FakeSess:
        def __init__(self):
            self.arms = [_FakeArm()]
            self.cur_lift = np.array([0.05], dtype=np.float64)

        def hold_steps(self, n, waist=None, lift=None, loaded=None):
            yield {"phase": "hold", "n": n, "lift": lift}

        def move_arm(self, idx, target_pos, target_rot, steps=None, loaded=False):
            moved.append((idx, np.asarray(target_pos, dtype=np.float64).copy()))
            yield {"phase": "arm_fallback", "target_z": float(target_pos[2])}

    sess = _FakeSess()
    out = list(
        xaw._lift_with_ceiling_protection(
            sess,
            0,
            Rotation.identity(),
            np.array([0.0, 0.05]),
            np.array([0.05]),
            lift_delta=0.12,
            hold_n=20,
        )
    )
    assert any(x["phase"] == "arm_fallback" for x in out), "jammed lift column must trigger arm-IK fallback"
    assert len(moved) == 1
    assert np.isclose(moved[0][1][2], 0.90 + 0.12, atol=1e-6)


def test_idle_arm_park_q_mirrors_and_clips():
    q_l = xaw.idle_arm_park_q("left")
    q_r = xaw.idle_arm_park_q("right")
    assert q_l.shape == (7,) and q_r.shape == (7,)
    assert q_l[0] == q_r[0] and q_l[3] == q_r[3]
    assert q_l[1] == -q_r[1] and q_l[2] == -q_r[2]
    tight = np.tile([-0.5, 0.5], (7, 1))
    clipped = xaw.idle_arm_park_q("left", arm_limits=tight)
    assert np.all(clipped >= -0.5 + xaw.pbs.JOINT_MARGIN - 1e-9)
    assert np.all(clipped <= 0.5 - xaw.pbs.JOINT_MARGIN + 1e-9)


def test_preposition_torso_and_park_arm_tuck_idle_arm():
    class _FakeArm:
        def __init__(self, arm_key, grip_key):
            self.arm_key = arm_key
            self.grip_key = grip_key

    class _FakeSess:
        def __init__(self):
            self.arms = [_FakeArm("left_arm", "left_hand"), _FakeArm("right_arm", "right_hand")]
            self.cur_waist = np.array([0.0, 0.0], dtype=np.float64)
            self.cur_lift = np.array([0.02], dtype=np.float64)
            self.q = {
                "left_arm": np.array([0.80, 0.65, 0.70, -0.30, 0.0, 0.0, 0.0], dtype=np.float64),
                "right_arm": np.array([0.80, -0.65, -0.70, -0.30, 0.0, 0.0, 0.0], dtype=np.float64),
            }
            self.h = {"left_hand": np.zeros(20), "right_hand": np.zeros(20)}
            self.arm_limits = {}

        def emit(self, q_map=None, h_map=None, waist=None, lift=None, loaded=None):
            if q_map:
                for k, v in q_map.items():
                    self.q[k] = np.asarray(v, dtype=np.float64).copy()
            if h_map:
                for k, v in h_map.items():
                    self.h[k] = np.asarray(v, dtype=np.float64).copy()
            if waist is not None:
                self.cur_waist = np.asarray(waist, dtype=np.float64).copy()
            if lift is not None:
                self.cur_lift = np.asarray(lift, dtype=np.float64).reshape(1).copy()
            yield {"q": dict(self.q)}

    sess = _FakeSess()
    steps = list(xaw._preposition_torso(sess, np.array([0.0, 0.15]), np.array([0.05]), idle_idx=0))
    assert len(steps) >= 20
    np.testing.assert_allclose(sess.q["left_arm"], xaw.idle_arm_park_q("left"), atol=1e-6)
    # Calling park_arm again when already parked is a no-op (0 steps)
    assert list(xaw._WujiWholeBodySession.park_arm(sess, 0)) == []
    # Parking the right arm moves it to the mirrored FOV-clear posture
    r_steps = list(xaw._WujiWholeBodySession.park_arm(sess, 1, steps=16))
    assert len(r_steps) >= 16
    np.testing.assert_allclose(sess.q["right_arm"], xaw.idle_arm_park_q("right"), atol=1e-6)
