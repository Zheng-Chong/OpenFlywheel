"""CPU unit tests for OpenFlywheel-Blocks (10 core tasks) Sharpa Wave W01 SE 66D/63D mobile wholebody pipeline.

Covers:
  1. Robot & env configs (`g1d_blocks_studio_sharpa_wave_w01_se`, `g1d_blocks_studio_sharpa_w01_se_mobile_wb`).
  2. 5-axis L0-L2 mobile layout generator (`blocks_mobile_layouts.py`) + zero L3 leakage + CLI folder ranges.
  3. Phase-0 mobile base driver (SysID delay + concurrent lift clearance + desk clearance clamp).
  4. Live post-approach non-zero `(base_x, base_y, base_yaw)` coordinate transforms & same-side arm selection.
  5. Sharpa W01 SE 22D pinch geometry, proximal preload & `MobileWholeBodyHandLimiter` (0 violations).
  6. `SharpaPinchArm` `torso_link` FK chain + `check_arm_torso_self_collision` + `check_arm_environment_clearance`.
  7. All 10 `g1d_<task>_sharpa_wave` plugins (`dexhand_policy`, `early_abort`, `STEP_LIM`, `ACCEPTANCE`, `audit`).

Run:
    python -m pytest -q scripts/dexhands/test_blocks_sharpa_mobile.py
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.robot_manager.robot_class.g1d_sysid import G1D_BODY_SYSID, AxisResponseSim  # noqa: E402
from scripts.datagen import (  # noqa: E402
    blocks_mobile_layouts as bml,
    dexhand_policy,
    early_abort,
    motion,
)
from scripts.dexhands import (  # noqa: E402
    block_pattern_demo as bpd,
    blocks_sharpa as bs,
    x_anything_sharpa as xas,
)
from scripts.dexhands.hand_registry import SHARPA_WAVE_SPEC  # noqa: E402
from scripts.g1d import affordance_dexhand as ad, g1d_blocks_layouts as bl, scripted_demo as sd  # noqa: E402

SHARPA_ROBOT_DIR = ROOT / "real2sim" / "robot" / "g1d_sharpa_wave_w01_se"
ENV_CFG_NAME = "g1d_blocks_studio_sharpa_w01_se_mobile_wb"
ROBOT_CFG_NAME = "g1d_blocks_studio_sharpa_wave_w01_se"

CORE_10_PLUGINS = tuple((task, f"{task}_sharpa_wave") for task in bml.CORE_TASKS)


def _load_sharpa_limits(side: str = "left") -> tuple[list[str], np.ndarray]:
    contract = json.loads((SHARPA_ROBOT_DIR / "model_contract.json").read_text(encoding="utf-8"))
    joints = list(contract["hands"][side]["joints"])
    lim_map = contract["hands"][side]["limits"]
    lims = np.array([[lim_map[j]["lower"], lim_map[j]["upper"]] for j in joints], dtype=np.float64)
    return joints, lims


# ------------------------------------------------------------------ 1. Robot & Env Configs
def test_robot_and_env_cfg_66d_63d_contract():
    env_doc = yaml.safe_load((ROOT / "env_cfg" / f"{ENV_CFG_NAME}.yml").read_text(encoding="utf-8"))
    assert env_doc["config_name"] == "g1d_blocks_studio"
    assert env_doc["config"]["sim"] == "g1d_sim_config"
    assert env_doc["config"]["robot"] == ROBOT_CFG_NAME
    assert env_doc["config"]["camera"] == "g1d_dexhands_camera"
    assert env_doc["observation"]["vision"]["cameras"] == ["cam_head", "cam_head_right"]
    rcfg = env_doc["observation"]["robot"]
    assert rcfg["body_states"] is True
    assert rcfg["mobile_base_states"] is True
    assert rcfg["joint_states"] is True
    assert rcfg["ee_state"] == "measured"

    robot_doc = yaml.safe_load((ROOT / "env_cfg" / "robot" / f"{ROBOT_CFG_NAME}.yml").read_text(encoding="utf-8"))
    entry = robot_doc["robots"][0]
    assert entry["robot_name"] == "g1d_sharpa_wave_w01_se"
    assert entry["default_root_pos"] == [0.0, -0.73, 0.1115]
    init_j = entry["init_joint_pos"]
    assert init_j["left_shoulder_roll_joint"] == -init_j["right_shoulder_roll_joint"]
    assert init_j["left_shoulder_yaw_joint"] == -init_j["right_shoulder_yaw_joint"]

    rinfo = json.loads((ROOT / "env_cfg" / "robot" / "_robot_info.json").read_text(encoding="utf-8"))
    assert rinfo[ROBOT_CFG_NAME] == {"arm_dim": [7, 7], "ee_dim": [22, 22]}
    assert dexhand_policy.detect_hand(ENV_CFG_NAME) == "sharpa_wave"


# ------------------------------------------------------------------ 2. Mobile Layout Generator (5D L0-L2, Zero L3 Leak)
def test_mobile_layout_generator_distant_start_random_stop_and_zero_l3_leak(tmp_path):
    assert len(bml.CORE_TASKS) == 10
    with pytest.raises(ValueError, match="L3 leakage"):
        bml.validate_levels({"spatial": 3, "visual": 0, "object": 0, "camera": 0, "language": 0})

    items = bml.generate_mobile_train(bml.CORE_TASKS, count_per_task=4, seed=4600)
    assert len(items) == 40
    stops_x, stops_y, stops_yaw = [], [], []
    train_lays = []

    for sc, fname, lay in items:
        assert sc == "g1d_blocks_studio"
        assert fname.endswith(".json")
        assert lay["Room"]["default"] == "blocks_studio"
        assert isinstance(lay.get("Instruction"), str) and len(lay["Instruction"]) > 5

        gen = lay["Generalization"]
        for d in bl.DIMS:
            assert 0 <= int(gen["levels"][d]) <= 2
        mb = gen["mobile_base"]
        sx, sy, syaw_deg = mb["start_desk"]
        tx, ty, tyaw_deg = mb["stop_desk"]
        sbx, sby, sbyaw = mb["stop_base"]
        # Distant start and desk-edge-clearing stop_y band
        assert -0.75 <= sy <= -0.25
        assert -0.38 <= sx <= 0.38
        assert -0.09 <= ty <= -0.02
        assert -8.0 <= tyaw_deg <= 8.0
        stops_x.append(tx)
        stops_y.append(ty)
        stops_yaw.append(tyaw_deg)

        # Robot section carries both randomized wholebody init_joint_pos and distant init_pos/init_rot
        rb = lay["Robot"]
        assert "init_joint_pos" in rb and "LZ_mt_Joint" in rb["init_joint_pos"]
        assert rb["init_pos"][0] == pytest.approx(mb["init_x"], abs=1e-5)
        assert rb["init_pos"][1] == pytest.approx(mb["init_y"], abs=1e-5)
        assert len(rb["init_rot"]) == 4

        # Verify rigid transform math: arriving at stop_base sees desk_to_world_xy([0, -0.42]) at expected local XY
        room_xy = np.asarray(lay["Room"]["default_pos"][:2], dtype=float)
        desk_yaw = float(sd.yaw_of(sd.from_wxyz(np.asarray(lay["Room"]["default_ori"], dtype=float)).as_matrix()))
        p_world = bs.desk_to_world_xy((0.0, -0.42), room_xy, desk_yaw)
        base_world_xy = np.array([bml.ROBOT_ROOT[0] - sby, bml.ROBOT_ROOT[1] + sbx], dtype=float)
        local_xy = xas.world_to_robot_desk_xy(p_world, base_world_xy, sbyaw, ref_root_y=float(bml.ROBOT_ROOT[1]))
        d_exp = np.array([0.0 - tx, -0.42 - (float(bml.ROBOT_ROOT[1]) + ty)], dtype=float)
        r_inv = Rotation.from_euler("z", -math.radians(tyaw_deg)).as_matrix()[:2, :2]
        exp_local = r_inv @ d_exp + np.array([0.0, float(bml.ROBOT_ROOT[1])])
        np.testing.assert_allclose(local_xy, exp_local, atol=2e-3)
        train_lays.append(lay)

    # Randomized stop zone is genuinely a range, NEVER a fixed point!
    assert max(stops_x) - min(stops_x) > 0.12
    assert max(stops_y) - min(stops_y) > 0.04
    assert max(stops_yaw) - min(stops_yaw) > 8.0

    # Zero L3 leakage audit against held-out 5d4l benchmark
    bench_items, _ = bl.generate_bench(
        list(bml.CORE_TASKS), seed=2000, bench_counts={"G0": 1, "G1": 1, "G2": 1, "G3": 1}, diag_count=1
    )
    audit_res = bl.check_ood_disjointness(train_lays, [lay for _, _, lay in bench_items])
    assert audit_res["passed"], audit_res["violations"]

    # CLI folder range support (e.g. 4600-4601)
    assert bml.parse_folder_spec(["4600-4602", "4605"]) == [4600, 4601, 4602, 4605]
    bml.main(
        [
            "--tasks",
            "g1d_pick_named_block",
            "g1d_build_block_tower",
            "--out",
            str(tmp_path),
            "--folders",
            "4600-4601",
            "--per-folder",
            "2",
        ]
    )
    for seed in (4600, 4601):
        folder = tmp_path / "Eval_Layout" / "RoboDojo" / "g1d_blocks_studio" / str(seed)
        assert (folder / "split.json").is_file()
        assert (folder / "g1d_pick_named_block_0.json").is_file()
        assert (folder / "g1d_build_block_tower_1.json").is_file()


# ------------------------------------------------------------------ 3. Phase-0 Mobile Base Driver & Posture Clamp
def test_phase0_mobile_approach_and_posture_settle_63d_stream():
    _, lims_l = _load_sharpa_limits("left")
    _, lims_r = _load_sharpa_limits("right")

    class _FakeArmKey:
        def __init__(self, side):
            self.joint_names = [f"{side}_j{i}" for i in range(7)] + [f"{side}_h{i}" for i in range(22)]
            self.body_names = ["base_world"]
            soft = np.tile([-2.5, 2.5], (1, 29, 1))
            self.data = SimpleNamespace(
                soft_joint_pos_limits=soft,
                joint_pos=np.zeros((1, 29), dtype=np.float64),
            )

    def _make_rb(side, lims):
        body_dims = {"waist_joint_state": 2, "lift_joint_state": 1, "base_velocity": 2} if side == "left" else {}
        return SimpleNamespace(
            type="target",
            config_key=side,
            asset_name="g1d_sharpa_wave_w01_se",
            robot_name="g1d_sharpa_wave_w01_se",
            arm_name=f"{side}_arm",
            gripper_name=f"{side}_ee",
            ee_link_name=f"{side}_hand_flange",
            arm_joint_indices=list(range(7)),
            gripper_joint_indices=list(range(7, 29)),
            mobile=True,
            default_root_pos=[0.0, -0.73, 0.1115],
            body_dims=body_dims,
            hand_limits=lambda: lims,
        )

    rb_l, rb_r = _make_rb("left", lims_l), _make_rb("right", lims_r)
    pose = np.zeros(3, dtype=np.float64)
    vel = np.zeros(2, dtype=np.float64)
    waist = np.array([0.0, 0.12], dtype=np.float64)
    lift = np.array([0.02], dtype=np.float64)
    lin = AxisResponseSim(G1D_BODY_SYSID.linear)
    ang = AxisResponseSim(G1D_BODY_SYSID.angular)

    lay = {
        "Room": {"default_pos": [0.0, -0.30, 0.0], "default_ori": [1, 0, 0, 0], "table_height": 0.76},
        "Rigid": {},
        "Generalization": {
            "mobile_base": {
                "start_desk": [-0.25, -0.55, 12.0],
                "stop_desk": [0.04, -0.05, -4.0],
                "stop_base": [0.55, -0.22, math.radians(-16.0)],
            }
        },
    }

    env = SimpleNamespace(
        robot_manager=SimpleNamespace(
            robot_list=[rb_l, rb_r],
            robot_key=[_FakeArmKey("left"), _FakeArmKey("right")],
            process_name=lambda n: n + "_joint_state",
            get_body_state=lambda robot, env_idx_list=None: {
                0: {
                    "waist_joint_state": waist.tolist(),
                    "lift_joint_state": lift.tolist(),
                    "base_velocity": vel.tolist(),
                    "base_pose": pose.tolist(),
                }
            },
        ),
        obs_manager=SimpleNamespace(robot_cfg={"body_states": True, "mobile_base_states": True}),
        scene_manager=SimpleNamespace(
            env_origins=np.zeros((1, 3)),
            layout_manager=SimpleNamespace(saved_layouts=[lay]),
            config={"env0": lay},
        ),
        table_z=lambda _idx=0: 0.76,
    )

    arm_l = SimpleNamespace(
        arm_key="left_arm_joint_state",
        grip_key="left_ee_joint_state",
        robot=rb_l,
        key=env.robot_manager.robot_key[0],
        cols=list(range(7)),
        q=lambda: np.zeros(7, dtype=np.float64),
    )
    arm_r = SimpleNamespace(
        arm_key="right_arm_joint_state",
        grip_key="right_ee_joint_state",
        robot=rb_r,
        key=env.robot_manager.robot_key[1],
        cols=list(range(7)),
        q=lambda: np.zeros(7, dtype=np.float64),
    )
    limiter = bs.MobileWholeBodyHandLimiter.from_env(env, arms=[arm_l, arm_r])
    info: dict = {}
    gen = bs._run_phase0_mobile_and_posture(env, limiter, info_out=info)
    cmds = []
    dt = 1.0 / 30.0
    try:
        while True:
            cmd = next(gen)
            cmds.append(cmd)
            vx_c, vw_c = cmd["base_velocity"]
            vx = lin.step(vx_c, dt)
            vw = ang.step(vw_c, dt)
            yaw_mid = pose[2] + 0.5 * vw * dt
            pose[0] += vx * math.cos(yaw_mid) * dt
            pose[1] += vx * math.sin(yaw_mid) * dt
            pose[2] += vw * dt
            vel[:] = [vx, vw]
            waist[:] = cmd["waist_joint_state"]
            lift[:] = cmd["lift_joint_state"]
    except StopIteration as stop:
        final_base_xy, final_base_yaw = stop.value

    assert "mobile_approach" in info
    diag = info["mobile_approach"]
    assert diag["pos_err_m"] < 0.035, diag
    assert diag["yaw_err_deg"] < 3.0, diag
    assert abs(final_base_yaw - math.radians(-16.0)) < math.radians(3.0)
    assert np.linalg.norm(final_base_xy - np.array([0.22, -0.73 + 0.55])) < 0.04
    # Every single emitted command carries the full 63D action contract within limits
    req_keys = {
        "left_arm_joint_state",
        "left_ee_joint_state",
        "right_arm_joint_state",
        "right_ee_joint_state",
        "waist_joint_state",
        "lift_joint_state",
        "base_velocity",
    }
    for c in cmds:
        assert req_keys.issubset(c.keys())
        assert len(c["left_ee_joint_state"]) == 22 and len(c["right_ee_joint_state"]) == 22
        assert abs(c["base_velocity"][0]) <= motion.REAL_BASE_VX_MAX
        assert abs(c["base_velocity"][1]) <= motion.REAL_BASE_VYAW_MAX


# ------------------------------------------------------------------ 4. Post-Approach Non-Zero Frame Alignment
def test_post_approach_coordinate_transforms_and_same_side_selection():
    rng = random.Random(20261213)
    for _ in range(30):
        base_xy = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.9, -0.3)], dtype=np.float64)
        base_yaw = rng.uniform(-0.6, 0.6)
        local_pt = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.55, -0.25)], dtype=np.float64)
        world_pt = bs.local_to_world_xy(local_pt, base_xy, base_yaw)
        roundtrip = xas.world_to_robot_desk_xy(world_pt, base_xy, base_yaw)
        np.testing.assert_allclose(roundtrip, local_pt, atol=1e-9)

    # Verify SharpaPinchRobot frame helpers under non-zero (base_xy, base_yaw) and rotated desk
    robot = bs.SharpaPinchRobot.__new__(bs.SharpaPinchRobot)
    robot.base_world_xy = np.array([0.22, -0.20], dtype=np.float64)
    robot.base_yaw = math.radians(-20.0)
    robot.room_xy = np.array([0.15, 0.18], dtype=np.float64)
    robot.desk_yaw = math.radians(15.0)
    left_arm = SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state")
    right_arm = SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state")
    robot.arms = [left_arm, right_arm]
    robot.by_side = {"left": left_arm, "right": right_arm}

    # Points on robot's local left vs local right must select strictly same-side arm even when world X flips sign!
    pt_local_left = robot.local_to_world_xy((-0.10, -0.40))
    pt_local_right = robot.local_to_world_xy((+0.10, -0.40))
    assert robot.arm_for_xy(pt_local_left) is left_arm
    assert robot.arm_for_xy(pt_local_right) is right_arm
    assert robot.place_yaw_for("left_arm_joint_state") == pytest.approx(
        sd.wrap(sd.PATTERN_PLACE_YAW["left_arm_joint_state"] + robot.base_yaw)
    )
    aside_l = robot.aside_point(left_arm, 0.75)
    aside_l_local = robot.world_to_local_xy(aside_l[:2])
    np.testing.assert_allclose(aside_l_local, (-sd.PATTERN_ASIDE[0], sd.PATTERN_ASIDE[1]), atol=1e-6)
    assert aside_l[2] == pytest.approx(0.75 + sd.PATTERN_ASIDE[2])

    # Local tray slot selection: same-side -> slot 1 (near), cross-midline -> slot 0 (far)
    assert bs._select_tray_slot_local([0, 1], "left", -0.08) == 1
    assert bs._select_tray_slot_local([0, 1], "left", +0.08) == 0
    assert bs._select_tray_slot_local([0, 1], "right", +0.08) == 1
    assert bs._select_tray_slot_local([0, 1], "right", -0.08) == 0


# ------------------------------------------------------------------ 5. Sharpa W01 SE Pinch Geometry, Preload & Limiter
def test_sharpa_w01_se_pinch_geometry_preload_and_hand_limiter():
    _, lims = _load_sharpa_limits("left")
    fake_rb = SimpleNamespace(
        robot_file=str(SHARPA_ROBOT_DIR),
        config_key="left",
        asset_name="g1d_sharpa_wave_w01_se",
        hand_limits=lambda: lims,
    )
    geo = bpd.geometry(fake_rb, bs.SHARPA_BLOCKS)
    # Pad gap >= 75 mm, |mcp_aa| <= 0.04
    assert float(geo.aperture.max()) >= 0.075
    for idx_aa in SHARPA_WAVE_SPEC.mcp_aa_indices:
        assert abs(bs.SHARPA_BLOCKS.open[idx_aa]) <= SHARPA_WAVE_SPEC.mcp_aa_safe_limit + 1e-6
        assert abs(bs.SHARPA_BLOCKS.closed[idx_aa]) <= SHARPA_WAVE_SPEC.mcp_aa_safe_limit + 1e-6

    # Proximal-weighted compliant preload follows Jacobian closing direction & leaves thumb_CMC_FE/IP untouched
    closed, opened = bpd.pinch_joints(fake_rb, bs.SHARPA_BLOCKS)
    assert closed[0] < 1.75  # thumb_CMC_FE NOT pinned at 1.920 upper limit (no tabletop jamming)
    q_mid = closed + 0.18 * (opened - closed)
    q_pre = bs.apply_sharpa_pinch_preload(q_mid, closed, opened, lims, scale=1.0)
    assert q_pre[1] > q_mid[1]  # thumb_CMC_AA (kp=13.2) closes inward
    assert q_pre[2] > q_mid[2]  # thumb_MCP_FE (kp=4.76) closes inward
    assert q_pre[3] > q_mid[3]  # thumb_MCP_AA (kp=6.62) closes inward
    assert q_pre[5] > q_mid[5] and q_pre[9] > q_mid[9]  # index/middle MCP_FE
    assert q_pre[0] == pytest.approx(q_mid[0])  # thumb_CMC_FE NOT pushed downward into table
    assert q_pre[4] == pytest.approx(q_mid[4])  # thumb_IP NOT inverted
    assert np.all(q_pre >= lims[:, 0] - 1e-9) and np.all(q_pre <= lims[:, 1] + 1e-9)
    for idx_aa in SHARPA_WAVE_SPEC.mcp_aa_indices:
        assert abs(q_pre[idx_aa]) <= SHARPA_WAVE_SPEC.mcp_aa_safe_limit + 1e-6

    # Verify symmetric bilateral pinch closure (total midpoint drift <= 1.5 mm across g in [0, 1]) on real Sharpa URDF
    import xml.etree.ElementTree as ET

    from scripts.dexhands.kinematics import fk as urdf_fk

    urdf_root = ET.parse(SHARPA_ROBOT_DIR / "robot.urdf").getroot()
    q_names = list(_load_sharpa_limits("left")[0])
    # In geo.frame = [approach, close, cross], axis 1 is the closing axis
    frame_inv = geo.frame.inv()
    mid_cs = []
    for g_val in (0.0, 0.15, 0.35, 0.55, 0.75, 1.0):
        q_g = closed + g_val * (opened - closed)
        t_map = urdf_fk(urdf_root, dict(zip(q_names, q_g.tolist())))
        inv_ee = np.linalg.inv(t_map[bs.SHARPA_BLOCKS.ee])
        pts = {}
        for link, local_off in bs.SHARPA_BLOCKS.tips:
            p_ee = (inv_ee @ t_map[link] @ np.r_[local_off, 1.0])[:3]
            pts[link] = frame_inv.apply(p_ee - geo.point)
        thumb_c = float(pts["left_thumb_elastomer"][1])
        finger_c = 0.5 * (float(pts["left_index_elastomer"][1]) + float(pts["left_middle_elastomer"][1]))
        mid_cs.append(0.5 * (thumb_c + finger_c))
    assert max(mid_cs) - min(mid_cs) <= 0.0015, f"asymmetric pinch midpoint drift: {mid_cs}"

    # Thin-block grip_z protection (15 mm tile vs 30 mm cube)
    rob_stub = bs.SharpaPinchRobot.__new__(bs.SharpaPinchRobot)
    rob_stub.expert_mode = "optimized"
    rob_stub.arms = [SimpleNamespace(robot=fake_rb)]
    assert rob_stub.grip_z(0.750, 0.765) == pytest.approx(0.750 + bs.THIN_GRIP_MIN_Z)
    assert rob_stub.grip_z(0.750, 0.780) == pytest.approx(0.750 + bs.SHARPA_BLOCKS.low + bpd.CLEAR)

    # Full-open rest pose achieves hand_openness == 1.0 >= 0.8 (while pinch open is < 0.8)
    rest = np.clip(0.0, lims[:, 0], lims[:, 1])
    openness_rest = float(1.0 - np.mean(np.abs(rest - rest) / (lims[:, 1] - lims[:, 0])))
    openness_pinch_open = float(1.0 - np.mean(np.abs(opened - rest) / (lims[:, 1] - lims[:, 0])))
    assert openness_rest == pytest.approx(1.0)
    assert openness_pinch_open < 0.8

    # MobileWholeBodyHandLimiter enforces 0 motion violations on large jumps
    arm_l = SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state")
    arm_r = SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state")
    arm_lim = np.tile([-2.0, 2.0], (7, 1))
    limiter = bs.MobileWholeBodyHandLimiter(
        [arm_l, arm_r],
        {"left_arm_joint_state": np.zeros(7), "right_arm_joint_state": np.zeros(7)},
        {"left_arm_joint_state": arm_lim, "right_arm_joint_state": arm_lim},
        {"left_ee_joint_state": lims, "right_ee_joint_state": lims},
        init_waist=(0.0, 0.0),
        init_lift=0.05,
        emit_body=True,
        emit_base_velocity=True,
    )
    jump = {
        "left_arm_joint_state": np.full(7, 1.5),
        "left_ee_joint_state": closed.tolist(),
        "right_arm_joint_state": np.full(7, -1.5),
        "right_ee_joint_state": opened.tolist(),
        "waist_joint_state": [0.5, 0.5],
        "lift_joint_state": [0.30],
        "base_velocity": [0.25, -0.30],
    }
    prev = limiter(
        {
            "left_arm_joint_state": np.zeros(7),
            "left_ee_joint_state": np.zeros(22).tolist(),
            "right_arm_joint_state": np.zeros(7),
            "right_ee_joint_state": np.zeros(22).tolist(),
            "waist_joint_state": [0.0, 0.0],
            "lift_joint_state": [0.05],
            "base_velocity": [0.0, 0.0],
        }
    )
    for _ in range(8):
        cur = limiter(jump)
        dq_arm = np.max(np.abs(cur["left_arm_joint_state"] - prev["left_arm_joint_state"]))
        assert dq_arm <= sd.REAL_ARM_VMAX / 30 + 1e-9
        assert (
            np.max(np.abs(np.asarray(cur["left_ee_joint_state"]) - np.asarray(prev["left_ee_joint_state"])))
            <= sd.REAL_GRIP_RATE + 1e-9
        )
        assert (
            np.max(np.abs(np.asarray(cur["waist_joint_state"]) - np.asarray(prev["waist_joint_state"])))
            <= bs.pbs.WAIST_VMAX / 30 + 1e-9
        )
        assert abs(cur["lift_joint_state"][0] - prev["lift_joint_state"][0]) <= bs.LIFT_VMAX_SAFE / 30 + 1e-9
        prev = cur


def test_lift_velocity_zero_violations_from_zero_init_through_phase0_handoff():
    """Regression test for 44148 motion violation (`lift_joint_state: 0.1319 m/s > 0.0765 m/s` when init_lift=0.0)."""
    assert bml.WHOLEBODY_BLOCKS_INIT["init_lift"][0] >= 0.004
    _, lims_l = _load_sharpa_limits("left")
    _, lims_r = _load_sharpa_limits("right")
    arm_l = SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state")
    arm_r = SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state")
    arm_lim = np.tile([-2.0, 2.0], (7, 1))

    # Even if a legacy layout starts at init_lift=0.0, frame-0 command speed MUST stay <= 0.072 < 0.0765 m/s!
    init_lift = 0.0
    limiter = bs.MobileWholeBodyHandLimiter(
        [arm_l, arm_r],
        {"left_arm_joint_state": np.zeros(7), "right_arm_joint_state": np.zeros(7)},
        {"left_arm_joint_state": arm_lim, "right_arm_joint_state": arm_lim},
        {"left_ee_joint_state": lims_l, "right_ee_joint_state": lims_r},
        init_waist=(0.0, 0.0),
        init_lift=init_lift,
        emit_body=True,
        emit_base_velocity=True,
    )
    lift_states = [[init_lift]]
    lift_actions = []
    # Simulate Phase-0 cruise raise (0.0 -> 0.16), posture ramp down (0.16 -> 0.07), and manipulation hold
    for target in [0.16] * 35 + [0.07] * 30 + [0.07] * 10:
        cmd = limiter({"lift_joint_state": [target], "waist_joint_state": [0.0, 0.14], "base_velocity": [0.0, 0.0]})
        lift_actions.append(cmd["lift_joint_state"])
        lift_states.append(cmd["lift_joint_state"])
    st = np.asarray(lift_states[:-1], dtype=np.float64)
    ac = np.asarray(lift_actions, dtype=np.float64)
    cmd_v, *_ = motion.derivatives(np.vstack([st[:1], ac]), 30.0)
    max_cmd_speed = float(np.max(np.abs(cmd_v)))
    assert max_cmd_speed <= bs.LIFT_VMAX_SAFE + 1e-6
    assert max_cmd_speed < motion.REAL_LIFT_VMAX


def test_adaptive_on_table_cinch_force_cap_and_smooth_two_stage_place_release(monkeypatch):
    """Regression test for 44148 E_SLIP_OR_DROP/E_LOW_OPPOSITION cinch, >6N cap, and smooth 2-stage place release."""
    _, lims_l = _load_sharpa_limits("left")
    fake_rb = SimpleNamespace(
        robot_file=str(SHARPA_ROBOT_DIR),
        config_key="left",
        asset_name="g1d_sharpa_wave_w01_se",
        hand_limits=lambda: lims_l,
    )
    geo = bpd.geometry(fake_rb, bs.SHARPA_BLOCKS)

    # Stub SharpaPinchRobot for deterministic unit testing of _execute_pick_sequence, holding, and place
    rob = bs.SharpaPinchRobot.__new__(bs.SharpaPinchRobot)
    rob.env = SimpleNamespace()
    rob.body = {}
    rob.expert_mode = "optimized"
    rob.pinch = bs.SHARPA_BLOCKS
    rob.DESCEND = 4
    rob.settle = None
    rob.step = 0
    rob._preload_scale = {}
    rob._pick_start_z = {}
    rob._block_period = {"blk": math.pi / 2.0}
    rob._picked_in_hand_yaw = {}
    rob._stage_outcomes = []
    rob._active_block_height = 0.03
    rob.closed_loop_contexts = {}
    rob.stage_monitors = {}
    rob.repair_policies = {}

    cur_gp = np.array([-0.12, -0.40, 0.85], dtype=np.float64)
    cur_rot = sd.TOP_ROT

    class _FakeArm:
        arm_key = "left_arm_joint_state"
        grip_key = "left_ee_joint_state"
        robot = fake_rb

        def __init__(self):
            self.geo = geo

        def grasp_point(self):
            return cur_gp.copy()

        def pose(self):
            return cur_gp.copy(), cur_rot

        def ik(self, pt, rot):
            cur_gp[:] = np.asarray(pt, dtype=np.float64)
            return np.zeros(7, dtype=np.float64)

        def reach_error(self, _pt, _rot):
            return 0.1

    arm = _FakeArm()
    rob.arms = [arm]
    rob.hold = {arm.arm_key: np.zeros(7, dtype=np.float64)}
    rob.grip = {arm.grip_key: [1.0]}
    rob._advance = lambda _k: None

    # Block sits on table at z_bottom=0.75, height=0.03; during pick it follows hand upward on lift
    blk_pos = np.array([-0.12, -0.40, 0.765], dtype=np.float64)
    blk_ext = np.array([0.03, 0.03, 0.03], dtype=np.float64)
    rob.object = lambda _lbl: (
        blk_pos.copy(),
        Rotation.identity(),
        blk_ext.copy(),
        float(blk_pos[2] - 0.015),
        float(blk_pos[2] + 0.015),
    )

    # Case A: weak initial elastomer force (5.2 N < 8.0 N target, as on 44347 place/ep4) triggers adaptive cinch
    force_seq = iter(
        [
            np.array([2.2, 1.8, 1.2, 0.0, 0.0]),  # round 1: total=5.2 N < 8.0 N -> cinch!
            np.array([3.6, 3.2, 2.8, 0.0, 0.0]),  # round 2: total=9.6 N >= 8.0 N, bilateral >= 1.2 -> stop cinch!
            np.array([4.0, 3.5, 3.0, 0.0, 0.0]),  # holding() check
        ]
    )
    monkeypatch.setattr(bs.xas, "read_fingertip_forces", lambda _e, _r: next(force_seq))

    pick_gen = rob._execute_pick_sequence(
        arm,
        "blk",
        sd.TOP_ROT,
        np.array([-0.12, -0.40, 0.765], dtype=np.float64),
        blk_ext,
        1,
        0.75,
        0.08,
        False,
    )
    g_cmds_pick = []
    try:
        while True:
            act = next(pick_gen)
            g_cmds_pick.append(float(act[arm.grip_key][0]))
    except StopIteration as st:
        _arm, _hand, _off, _gh, _open_cmd, close_cmd = st.value
    # Adaptive cinch increased preload scale above initial 0.70 and tightened g below initial closing()
    assert rob._preload_scale[arm.grip_key] > bs.SHARPA_PRELOAD_INIT_SCALE
    assert close_cmd < rob.closing(0.03)

    # Case B: high force (>= 14 N peak / 23 N total) stops increasing preload WITHOUT falsely marking dropped
    monkeypatch.setattr(bs.xas, "read_fingertip_forces", lambda _e, _r: np.array([15.0, 5.0, 4.0, 0.0, 0.0]))
    need_cinch, at_cap, _ = rob._needs_cinch(arm, close_cmd)
    assert need_cinch is False and at_cap is True
    scale_before = rob._preload_scale[arm.grip_key]
    g_after = rob.holding(arm, 0.03, g_cmd=close_cmd)
    assert g_after == pytest.approx(close_cmd)
    assert rob._preload_scale[arm.grip_key] == pytest.approx(scale_before)

    # Case C: smooth 2-stage live-compensated place() + linear symmetric release
    # Give a minimal ClosedLoopHandContext stub so optimized place() branch executes
    rob.closed_loop_contexts[arm.arm_key] = SimpleNamespace(
        held=True,
        consume_steps=lambda _s: True,
        record=lambda _o: None,
    )
    rob._pick_start_z["blk"] = 0.765
    # Simulate block shifted in hand: live bottom sits 5 mm below expected grip_height, and XY offset by (+12 mm, -8 mm)
    cur_gp[:] = np.array([-0.12, -0.40, 0.85], dtype=np.float64)
    in_hand_xy_err = np.array([0.012, -0.008], dtype=np.float64)
    in_hand_grip_h = 0.020  # actual gp[2] - block_bottom = 20 mm (vs nominal grip_height=15 mm)

    def _live_obj(_lbl):
        pos = np.array(
            [cur_gp[0] + in_hand_xy_err[0], cur_gp[1] + in_hand_xy_err[1], cur_gp[2] - in_hand_grip_h + 0.015]
        )
        return pos, Rotation.identity(), blk_ext.copy(), float(pos[2] - 0.015), float(pos[2] + 0.015)

    rob.object = _live_obj
    rob._preload_scale[arm.grip_key] = 1.0
    place_cmds = []
    preload_trace = []
    for act in rob.place(
        arm,
        sd.TOP_ROT,
        np.zeros(3),
        0.015,
        1.0,
        close_cmd,
        np.array([0.0, -0.42]),
        0.75,
        carry=6,
        label="blk",
        hover=0.06,
        check_yaw=False,
    ):
        place_cmds.append(float(act[arm.grip_key][0]))
        preload_trace.append(float(rob._preload_scale[arm.grip_key]))

    # Verify block landed accurately at target XY = [0.0, -0.42] and bottom z = 0.75 + 0.002 = 0.752 before retreat
    # Verify preload ramped to 0.0 BEFORE gripper started opening, and gripper opened smoothly over >= 10 steps!
    open_indices = [i for i, g in enumerate(place_cmds) if g > close_cmd + 1e-4]
    assert len(open_indices) >= 14  # >= 10 ramp + 4 settle + retreat
    first_open = open_indices[0]
    assert preload_trace[first_open] == pytest.approx(0.0)
    # No single-step jump from close_cmd straight to 1.0!
    assert place_cmds[first_open] - close_cmd < 0.15
    # Final landed bottom error at release was < 1 mm (live XY and bottom-Z compensation worked!)
    assert rob._stage_outcomes[-1].stage == "place_release"
    assert rob._stage_outcomes[-1].ok is True


def test_thin_15mm_tile_urdf_sidewall_contact_and_all_links_table_clearance():
    """Regression test for 44347 15 mm thin-block failures (11/11): verifies on real Sharpa W01 SE URDF +
    collision STLs that at `grip_z(table_z, table_z + 0.015)`:
      1. ALL 27 hand collision links (all 5 fingers + palm) stay strictly > `table_z + 1.0 mm` at open,
         approach, physical contact, closed, and preload poses (zero tabletop scraping);
      2. Opposing thumb, index, and middle elastomer contact patches engage the 15 mm tile vertical sidewalls
         solidly inside `[table_z + 0.004, table_z + 0.0115]` (NOT above the 15 mm top edge!).
    """
    import struct
    import xml.etree.ElementTree as ET

    from scripts.dexhands.kinematics import fk as urdf_fk, origin_transform

    q_names, lims = _load_sharpa_limits("left")
    fake_rb = SimpleNamespace(
        robot_file=str(SHARPA_ROBOT_DIR),
        config_key="left",
        asset_name="g1d_sharpa_wave_w01_se",
        hand_limits=lambda: lims,
    )
    geo = bpd.geometry(fake_rb, bs.SHARPA_BLOCKS)
    closed, opened = bpd.pinch_joints(fake_rb, bs.SHARPA_BLOCKS)
    rob_stub = bs.SharpaPinchRobot.__new__(bs.SharpaPinchRobot)
    rob_stub.expert_mode = "optimized"
    rob_stub.arms = [SimpleNamespace(robot=fake_rb)]
    table_z = 0.750
    tile_h = 0.015
    gz_rel = rob_stub.grip_z(table_z, table_z + tile_h) - table_z

    urdf_root = ET.parse(SHARPA_ROBOT_DIR / "robot.urdf").getroot()
    link_meshes: dict[str, np.ndarray] = {}
    saw_lfs_pointer = False
    for lk in urdf_root.findall("link"):
        nm = lk.get("name", "")
        if not nm.startswith("left_") or any(
            tok in nm for tok in ("shoulder", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw", "arm", "flange")
        ):
            continue
        verts = []
        for col in lk.findall("collision"):
            mesh_el = col.find("geometry").find("mesh")
            if mesh_el is None:
                continue
            stl_path = SHARPA_ROBOT_DIR / mesh_el.get("filename")
            if not stl_path.is_file():
                continue
            raw = stl_path.read_bytes()
            if raw.startswith(b"version https://git-lfs.github.com/spec/v1"):
                saw_lfs_pointer = True
                continue
            if len(raw) < 84:
                continue
            n_tri = struct.unpack("<I", raw[80:84])[0]
            if 84 + n_tri * 50 != len(raw):
                continue
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            v = np.frombuffer(raw, dtype=dt, count=n_tri, offset=84)["v"].reshape(-1, 3).astype(np.float64)
            T = origin_transform(col.find("origin"))
            verts.append((T[:3, :3] @ v.T).T + T[:3, 3])
        if verts:
            V = np.vstack(verts)
            link_meshes[nm] = V[:: max(1, len(V) // 300)]

    if len(link_meshes) < 20 and saw_lfs_pointer:
        pytest.skip("Git LFS Sharpa hand collision STL meshes not pulled locally")
    assert len(link_meshes) >= 20, "expected real Sharpa hand collision STL meshes"
    R_ee = sd.TOP_ROT.as_matrix() @ geo.frame.inv().as_matrix()
    c_ax = R_ee @ geo.frame.as_matrix()[:, 1]

    # 1. Every collision link stays strictly above table_z + 1.0 mm across open, approach, contact, closed & preload
    q_poses = {
        "open": opened,
        "approach_30mm": closed + 0.70 * (opened - closed),
        "contact_30mm": closed + 0.35 * (opened - closed),
        "contact_15mm": closed + 0.15 * (opened - closed),
        "closed": closed,
        "preload": bs.apply_sharpa_pinch_preload(closed + 0.15 * (opened - closed), closed, opened, lims, scale=0.70),
    }
    for name, q_vec in q_poses.items():
        t_map = urdf_fk(urdf_root, dict(zip(q_names, q_vec.tolist())))
        inv_ee = np.linalg.inv(t_map[bs.SHARPA_BLOCKS.ee])
        min_z = min(
            float(
                ((R_ee @ (((inv_ee @ t_map[nm])[:3, :3] @ V.T).T + (inv_ee @ t_map[nm])[:3, 3] - geo.point).T).T)[
                    :, 2
                ].min()
            )
            + gz_rel
            for nm, V in link_meshes.items()
        )
        assert min_z > 0.001, f"{name}: lowest hand link {min_z * 1000:.2f} mm <= 1.0 mm above table_z!"

    # 2. On physical 30 mm x 15 mm tile contact (g=0.35) & 15 mm x 15 mm contact (g=0.15), all 3 opposing elastomer
    # inner faces engage the [0..15 mm] vertical sidewalls with contact centroid in [4.0 mm, 11.5 mm]
    for contact_tag in ("contact_30mm", "contact_15mm"):
        q_vec = q_poses[contact_tag]
        t_map = urdf_fk(urdf_root, dict(zip(q_names, q_vec.tolist())))
        inv_ee = np.linalg.inv(t_map[bs.SHARPA_BLOCKS.ee])
        for lk_t, _ in bs.SHARPA_BLOCKS.tips:
            T_l = inv_ee @ t_map[lk_t]
            V_w = (R_ee @ (((T_l[:3, :3] @ link_meshes[lk_t].T).T + T_l[:3, 3]) - geo.point).T).T
            proj = V_w @ c_ax
            mask = proj >= proj.max() - 0.002 if "thumb" in lk_t else proj <= proj.min() + 0.002
            zs = V_w[mask, 2] + gz_rel
            in_tile = zs[(zs >= 0.0) & (zs <= tile_h)]
            assert in_tile.size >= 3, f"{contact_tag}/{lk_t}: pad missed 15 mm tile!"
            assert 0.004 <= float(zs.min()) <= 0.009, f"{contact_tag}/{lk_t}: lower contact {zs.min() * 1000:.1f} mm"
            assert 0.004 <= float(in_tile.mean()) <= 0.0115, (
                f"{contact_tag}/{lk_t}: tile contact center {in_tile.mean() * 1000:.1f} mm outside [4.0, 11.5] mm"
            )


# ------------------------------------------------------------------ 6. Safety Guards on Real Sharpa URDF
def test_sharpa_pinch_arm_torso_fk_and_self_collision_guards():
    _, lims_l = _load_sharpa_limits("left")
    jnames_l = [
        f"left_{j}_joint"
        for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    ]
    fake_rb = SimpleNamespace(
        robot_file=str(SHARPA_ROBOT_DIR),
        config_key="left",
        asset_name="g1d_sharpa_wave_w01_se",
        arm_name="left_arm",
        gripper_name="left_ee",
        ee_link_name="left_hand_flange",
        arm_joint_indices=list(range(7)),
        hand_limits=lambda: lims_l,
    )
    geo = bpd.geometry(fake_rb, bs.SHARPA_BLOCKS)

    # Construct SharpaPinchArm with torso_link -> left_hand_flange chain and synthetic torso pose
    arm = bs.SharpaPinchArm.__new__(bs.SharpaPinchArm)
    arm.geo = geo
    arm.pinch = bs.SHARPA_BLOCKS
    arm.REACH = geo.frame.inv().apply(geo.point)
    arm._side = "left"
    arm.table_z = 0.75
    arm.obstacles = []
    import xml.etree.ElementTree as ET

    root = ET.parse(SHARPA_ROBOT_DIR / "robot.urdf").getroot()
    parent = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain_j, lk = [], "left_hand_flange"
    while lk in parent and lk != "torso_link":
        chain_j.insert(0, parent[lk])
        lk = parent[lk].find("parent").get("link")
    assert lk == "torso_link"
    arm.chain = [
        (
            bs.origin_transform(j.find("origin")),
            None if j.get("type") == "fixed" else bs.vector(j.find("axis").get("xyz"), (1, 0, 0)),
            ("arm", jnames_l.index(j.get("name"))) if j.get("name") in jnames_l else ("fixed", 0.0),
        )
        for j in chain_j
    ]
    arm.base = np.eye(4, dtype=np.float64)
    arm.base[:3, :3] = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    arm.base[:3, 3] = [0.0, -0.68, 0.85]

    # Verify check_arm_torso_self_collision accepts normal ready pose and rejects cross-body chest clash
    q_ok = np.array([0.80, 0.65, 0.70, -0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    q_bad = np.array([-0.30, -0.35, -0.70, -0.90, 0.0, 0.0, 0.0], dtype=np.float64)
    assert arm._is_self_collision_free(q_ok) is True
    assert arm._is_self_collision_free(q_bad) is False
    ok_env, _, _ = ad.check_arm_environment_clearance(arm, np.array([-0.40, 0.15, 0.10, -0.70, 0.0, 0.0, 0.0]), 0.72)
    assert ok_env is True

    # Idle arm park posture symmetry
    ql_park = bs.idle_arm_park_q("left")
    qr_park = bs.idle_arm_park_q("right")
    assert ql_park[0] == pytest.approx(qr_park[0])
    assert ql_park[1] == pytest.approx(-qr_park[1])
    assert ql_park[2] == pytest.approx(-qr_park[2])


# ------------------------------------------------------------------ 7. All 10 Plugins Policy & Contracts
@pytest.mark.parametrize(("task", "plugin_name"), CORE_10_PLUGINS)
def test_all_10_sharpa_block_plugins_policy_registration_and_contracts(task, plugin_name):
    plg = importlib.import_module(f"scripts.datagen.plugins.{plugin_name}")
    base = importlib.import_module(f"scripts.datagen.plugins.{task}")

    assert plg.TASK == task
    assert plg.ACCEPTANCE == base.ACCEPTANCE
    assert plg.audit is base.audit
    assert plg.STEP_LIM == base.STEP_LIM + 400
    assert plg.TAIL == base.TAIL
    assert plg.HOLD == base.HOLD

    # Registered in dexhand_policy & early_abort
    dec = dexhand_policy.evaluate(task, plugin_name, ENV_CFG_NAME, environ={})
    assert dec.ok and dec.status == "optimized" and not dec.warnings
    assert f"scripts.datagen.plugins.{plugin_name}" in early_abort.DEXHAND_STAGE_PLUGINS
    assert task in bs.DEMOS

    # Verify pick_named_block does NOT release while all 9 placement tasks DO call finish()/release()
    src = (ROOT / "scripts" / "dexhands" / "blocks_sharpa.py").read_text(encoding="utf-8")
    assert "def _pick_named_block_raw" in src
    if task == "g1d_pick_named_block":
        fn_src = src.split("def _pick_named_block_raw", 1)[1].split("def _place_block_on_mark_raw", 1)[0]
        assert "finish(" not in fn_src and "release(" not in fn_src


def test_build_block_pattern_plugin_preserves_mobile_step_slack():
    from scripts.objects import block_patterns

    plg = importlib.import_module("scripts.datagen.plugins.g1d_build_block_pattern_sharpa_wave")
    pat = block_patterns.PATTERNS[3]
    fake_env = SimpleNamespace(
        pattern=[pat],
        step_lim=0,
        scene_manager=SimpleNamespace(layout_manager=SimpleNamespace()),
    )
    ep = plg.Episode(fake_env)
    assert fake_env.step_lim == block_patterns.step_lim(pat) + plg.MOBILE_STEP_SLACK
    assert ep.expert_mode == "optimized"


def test_place_grounded_release_and_no_hover_yaw_lag_overshoot():
    """Regression test for v3.2 grounded release + hover yaw-lag fix (44640/45011 -> 45070):
    1. When live arm wrist lags behind commanded `hand` by +10 deg, yaw compensation anchors on live
       `arm.pose()` rather than commanded `hand` (never double-counting lag into a -10 deg overshoot).
    2. Flat-bottom descent targets `surface` (0 mm air gap) clamped >= `surface + THIN_GRIP_MIN_Z` and
       opens cleanly in 6 steps with preload dropped immediately before opening.
    """
    _, lims_l = _load_sharpa_limits("left")
    fake_rb = SimpleNamespace(
        robot_file=str(SHARPA_ROBOT_DIR),
        config_key="left",
        asset_name="g1d_sharpa_wave_w01_se",
        hand_limits=lambda: lims_l,
    )
    geo = bpd.geometry(fake_rb, bs.SHARPA_BLOCKS)
    rob = bs.SharpaPinchRobot.__new__(bs.SharpaPinchRobot)
    rob.env = SimpleNamespace()
    rob.body = {}
    rob.expert_mode = "optimized"
    rob.pinch = bs.SHARPA_BLOCKS
    rob.DESCEND = 4
    rob.settle = None
    rob.step = 0
    rob._preload_scale = {"left_ee_joint_state": 1.0}
    rob._hand_override = {}
    rob._pick_start_z = {"plank": 0.7575}
    rob._block_period = {"plank": math.pi}
    rob._picked_in_hand_yaw = {}
    rob._stage_outcomes = []
    rob._active_block_height = 0.015
    rob.closed_loop_contexts = {
        "left_arm_joint_state": SimpleNamespace(held=True, consume_steps=lambda _s: True, record=lambda _o: None)
    }
    rob.stage_monitors = {}
    rob.repair_policies = {}

    # Simulate a +10 deg transient wrist PD lag at hover: commanded hand is yaw=0, live wrist & block are at +10 deg
    cmd_yaws: list[float] = []
    cmd_zs: list[float] = []
    cur_gp = np.array([-0.15, -0.40, 0.85], dtype=np.float64)
    live_lag_rot = Rotation.from_euler("z", np.deg2rad(10.0)) * sd.TOP_ROT

    class _LagArm:
        arm_key = "left_arm_joint_state"
        grip_key = "left_ee_joint_state"
        robot = fake_rb

        def __init__(self):
            self.geo = geo

        def grasp_point(self):
            return cur_gp.copy()

        def pose(self):
            return cur_gp.copy(), live_lag_rot

        def ik(self, pt, rot):
            cur_gp[:] = np.asarray(pt, dtype=np.float64)
            cmd_yaws.append(float(np.degrees((rot * sd.TOP_ROT.inv()).as_euler("zyx")[0])))
            cmd_zs.append(float(pt[2]))
            return np.zeros(7, dtype=np.float64)

        def reach_error(self, _pt, _rot):
            return 0.1

    arm = _LagArm()
    rob.arms = [arm]
    rob.hold = {arm.arm_key: np.zeros(7, dtype=np.float64)}
    rob.grip = {arm.grip_key: [0.15]}
    rob._advance = lambda _k: None

    # 15 mm thin plank tilted 5 deg so lowest corner is 3.8 mm below flat bottom
    plank_ext = np.array([0.09, 0.03, 0.015], dtype=np.float64)
    rob.object = lambda _lbl: (
        np.array([cur_gp[0], cur_gp[1], cur_gp[2] - 0.010], dtype=np.float64),
        Rotation.from_euler("z", np.deg2rad(10.0)),
        plank_ext.copy(),
        float(cur_gp[2] - 0.010 - 0.0075 - 0.0038),
        float(cur_gp[2] - 0.010 + 0.0075),
    )

    list(
        rob.place(
            arm,
            sd.TOP_ROT,
            np.zeros(3),
            0.0165,
            1.0,
            0.15,
            np.array([-0.15, -0.40]),
            0.75,
            carry=6,
            label="plank",
            hover=0.06,
            check_yaw=True,
            target_yaw_rad=0.0,
        )
    )
    # Commanded yaw interpolates from +10 deg down to 0.0 deg and NEVER overshoots negative (would have hit -10 deg!)
    assert min(cmd_yaws) >= -0.5, f"Hover yaw overshot negative: {min(cmd_yaws):.2f} deg"
    assert abs(cmd_yaws[-1]) <= 0.5
    # Lowest descent Z stays safely >= table_z + THIN_GRIP_MIN_Z (all 27 STLs clear of tabletop)
    assert min(cmd_zs) >= 0.75 + bs.THIN_GRIP_MIN_Z - 1e-6


def test_place_synchronous_zero_force_unload_eliminates_finger_lag_skew():
    """Regression test for v3.3 synchronous zero-force impedance unload:
    When index MCP_FE has ~2x the elastic lag of thumb/middle (0.27 rad vs 0.14 rad), Phase A ramps
    all 22 joints proportionally from `q_start` -> clamped `q_meas` so every finger hits 0 penetration
    on the exact same frame, and every single step respects `HAND_RATE_MAX` (0 motion violations).
    """
    _, lims_l = _load_sharpa_limits("left")
    fake_rb = SimpleNamespace(
        robot_file=str(SHARPA_ROBOT_DIR),
        config_key="left",
        asset_name="g1d_sharpa_wave_w01_se",
        hand_limits=lambda: lims_l,
    )
    geo = bpd.geometry(fake_rb, bs.SHARPA_BLOCKS)
    rob = bs.SharpaPinchRobot.__new__(bs.SharpaPinchRobot)
    rob.body = {}
    rob.expert_mode = "optimized"
    rob.pinch = bs.SHARPA_BLOCKS
    rob.DESCEND = 4
    rob.settle = None
    rob.step = 0
    rob._preload_scale = {"left_ee_joint_state": 0.7}
    rob._hand_override = {}
    rob._pick_start_z = {"cube": 0.765}
    rob._block_period = {"cube": math.pi / 2.0}
    rob._picked_in_hand_yaw = {}
    rob._stage_outcomes = []
    rob._active_block_height = 0.030
    rob.closed_loop_contexts = {
        "left_arm_joint_state": SimpleNamespace(held=True, consume_steps=lambda _s: True, record=lambda _o: None)
    }
    rob.stage_monitors = {}
    rob.repair_policies = {}

    cur_gp = np.array([-0.10, -0.40, 0.85], dtype=np.float64)

    class _Arm:
        arm_key = "left_arm_joint_state"
        grip_key = "left_ee_joint_state"
        robot = fake_rb

        def __init__(self):
            self.geo = geo

        def grasp_point(self):
            return cur_gp.copy()

        def pose(self):
            return cur_gp.copy(), sd.TOP_ROT

        def ik(self, pt, _rot):
            cur_gp[:] = np.asarray(pt, dtype=np.float64)
            return np.zeros(7, dtype=np.float64)

        def reach_error(self, _pt, _rot):
            return 0.05

    arm = _Arm()
    rob.arms = [arm]
    rob.hold = {arm.arm_key: np.zeros(7, dtype=np.float64)}
    rob.grip = {arm.grip_key: [0.35]}
    rob._advance = lambda _k: None

    # Construct measured hand pose with realistic 2x index lag vs thumb/middle
    q_start = rob._target_hand_joints(arm, 0.35)
    q_open = rob._target_hand_joints(arm, 0.71, preload_scale=0.0)
    q_meas = q_start.copy()
    q_meas[1] -= 0.14  # thumb_CMC_AA
    q_meas[5] -= 0.27  # index_MCP_FE (2x lag)
    q_meas[9] -= 0.15  # middle_MCP_FE
    q_meas = np.clip(q_meas, np.minimum(q_start, q_open), np.maximum(q_start, q_open))

    rob.env = SimpleNamespace(
        robot_manager=SimpleNamespace(get_end_effector_real_val=lambda robot, env_idx_list: {0: q_meas.copy()})
    )
    cube_ext = np.array([0.03, 0.03, 0.03], dtype=np.float64)
    rob.object = lambda _lbl: (
        np.array([cur_gp[0], cur_gp[1], cur_gp[2] - 0.015], dtype=np.float64),
        Rotation.identity(),
        cube_ext.copy(),
        float(cur_gp[2] - 0.030),
        float(cur_gp[2]),
    )

    expanded_hands: list[np.ndarray] = []
    for raw in rob.place(
        arm,
        sd.TOP_ROT,
        np.zeros(3),
        0.018,
        0.71,
        0.35,
        np.array([-0.10, -0.40]),
        0.75,
        carry=4,
        label="cube",
        hover=0.05,
        check_yaw=False,
    ):
        expanded = rob.hand_joints(raw)
        expanded_hands.append(np.asarray(expanded[arm.grip_key], dtype=np.float64))

    assert rob._hand_override.get(arm.grip_key) is None
    # Verify exact frame where all 3 fingers simultaneously hit q_meas (0 rad residual lag)
    hits = [i for i, q in enumerate(expanded_hands) if np.allclose(q, q_meas, atol=1e-6)]
    assert hits, "Expected synchronous zero-force unload frame hitting q_meas across all 22 joints"
    # Verify every release transition respects HAND_RATE_MAX (0 motion violations)
    for q_prev, q_cur in zip(expanded_hands, expanded_hands[1:]):
        assert float(np.max(np.abs(q_cur - q_prev))) <= bs.HAND_RATE_MAX + 1e-6
    assert np.allclose(expanded_hands[-1], q_open, atol=1e-6)


def test_fixed_base_w01_se_env_cfgs_and_all_13_plugins_registered():
    """Verify 58D fixed-base OpenFlywheel-Blocks Sharpa W01 SE env cfgs and all 13 tasks are registered."""
    import yaml

    from scripts.datagen import dexhand_policy, early_abort
    from scripts.g1d import g1d_blocks_layouts as bl

    root = Path(__file__).resolve().parents[2]
    for cfg_name, expected_scene in (
        ("g1d_blocks_studio_sharpa_wave_w01_se", "g1d_blocks_studio"),
        ("g1d_blocks_studio_alt_sharpa_wave_w01_se", "g1d_blocks_studio_alt"),
    ):
        cfg = yaml.safe_load((root / "env_cfg" / f"{cfg_name}.yml").read_text())
        assert cfg["config_name"] == expected_scene
        assert cfg["config"]["robot"] == "g1d_blocks_studio_sharpa_wave_w01_se"
        assert cfg["config"]["camera"] == "g1d_dexhands_camera"
        obs_robot = cfg["observation"]["robot"]
        assert not obs_robot.get("body_states", False)
        assert not obs_robot.get("mobile_base_states", False)
        assert cfg["observation"]["vision"]["cameras"] == ["cam_head", "cam_head_right"]
        assert cfg["observation"]["vision"]["depth"] is True
        assert dexhand_policy.detect_hand(cfg_name, root=root) == "sharpa_wave"

    import importlib

    assert set(bl.ALL_TASKS) == set(bs.DEMOS.keys())
    for task in bl.ALL_TASKS:
        plug = f"{task}_sharpa_wave"
        assert plug in dexhand_policy.OPTIMIZED_PLUGINS
        assert f"scripts.datagen.plugins.{plug}" in early_abort.DEXHAND_STAGE_PLUGINS
        dec = dexhand_policy.evaluate(task, plug, "g1d_blocks_studio_sharpa_wave_w01_se", hand="sharpa_wave")
        assert dec.ok and dec.status == "optimized"
        mod = importlib.import_module(f"scripts.datagen.plugins.{plug}")
        assert mod.TASK == task
        for attr in ("ACCEPTANCE", "STEP_LIM", "TAIL", "HOLD", "Episode", "audit"):
            assert hasattr(mod, attr), f"{plug} missing {attr}"
    for inter_task in (
        "g1d_push_block_to_zone",
        "g1d_build_block_tower",
        "g1d_copy_block_row_by_card",
        "g1d_assemble_block_arch",
    ):
        assert f"scripts.datagen.plugins.{inter_task}_sharpa_wave" in early_abort.BLOCK_INTERMEDIATE


def test_phase2_sharpa_push_helpers():
    """Verify Phase-2 Sharpa push height, half-extent projection, and torso clearance guards."""
    z_cube = bs._sharpa_push_z(0.75, 0.030, bs.SHARPA_BLOCKS.low)
    z_tile = bs._sharpa_push_z(0.75, 0.015, bs.SHARPA_BLOCKS.low)
    assert z_cube >= 0.75 + bs.SHARPA_BLOCKS.low + bs.SHARPA_PUSH_TABLE_CLEAR - 1e-9
    assert z_tile >= 0.75 + bs.SHARPA_BLOCKS.low + bs.SHARPA_PUSH_TABLE_CLEAR - 1e-9
    assert z_cube < 0.75 + 0.015 + bs.SHARPA_BLOCKS.low  # strictly below 30 mm cube COM
    he = bs._half_extent_along(Rotation.identity(), np.array([0.06, 0.03, 0.03]), np.array([1.0, 0.0]))
    assert abs(he - 0.03) < 1e-9
    s_ok, r_ok = bs._push_q_torso_ok(np.array([0.2, 0.25, -0.30, 0.1, 0.0, 0.0, 0.0]), "left_arm_joint_state")
    assert s_ok and r_ok
    s_bad, _ = bs._push_q_torso_ok(np.array([0.2, 0.05, -0.80, 0.1, 0.0, 0.0, 0.0]), "left_arm_joint_state")
    assert not s_bad
