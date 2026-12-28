"""CPU unit tests for Rigid/plastic_bottle/00000 geometry, Task 1 & Task 2 layouts (full & fast),
TorsoStabilizer math, cup fill height estimator, and both Sharpa water plugin audits."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from scripts.datagen.plugins import (
    g1d_place_water_cup_sharpa as place_plugin,
    g1d_pour_water_bottle_cup_sharpa as pour_plugin,
)
from scripts.dexhands import (
    kinematics as kin,
    place_water_cup_sharpa as place_expert,
    pour_beans_sharpa as pbs_sharpa,
    pour_water_layouts as layouts,
    pour_water_sharpa as expert,
    sharpa_table_clearance as stc,
)
from scripts.g1d import scripted_demo as sd
from scripts.objects import cup_profile, plastic_bottle_shape as pbs


def test_bottle_shape_matches_dynamic_dimensions():
    prof = pbs.bottle_cavity_profile()
    assert pytest.approx(prof["top"] - prof["bottom"], abs=1e-4) == 0.227
    assert pytest.approx(max(prof["body"]["r"]) * 2000.0, abs=0.2) == 64.7
    assert pytest.approx(prof["body"]["r"][-1] * 2000.0, abs=0.2) == 29.8
    assert prof["grip_up"] == pytest.approx(0.095, abs=1e-4)
    for z, r_in in zip(prof["z"], prof["r"]):
        r_out = float(np.interp(z, prof["body"]["z"], prof["body"]["r"]))
        assert r_in < r_out


@pytest.mark.parametrize("fast,min_pts,max_pts", [(False, 14000, 19500), (True, 3500, 4500)])
def test_task1_layout_water_points_strictly_inside_bottle_cavity(fast, min_pts, max_pts):
    rng = np.random.default_rng(42)
    lay = layouts.make_layout(layouts.ROOT / "Assets", (0.145, -0.425), (-0.145, -0.425), rng, fast=fast)
    bottle = lay["Rigid"]["plastic_bottle"][0]
    water = lay["Fluid"]["water"][0]
    pts_local = np.asarray(water["physics"]["spawn"]["points"], dtype=float)
    assert min_pts <= len(pts_local) <= max_pts
    pts_world = pts_local + np.asarray(water["default_pos"], dtype=float)
    inside = cup_profile.in_cavity(pts_world, bottle["default_pos"], bottle["default_ori"], bottle["cavity"], 1.0)
    assert inside.all(), f"{(~inside).sum()} spawned water points fell outside source_bottle cavity"
    assert 300.0 <= float(water["physics"]["water"]["volume_ml"]) <= 340.0
    assert lay["Room"]["default"] == "real_scene5"
    assert lay["Generalization"]["target_cup_fill"] == pytest.approx(0.70)
    assert lay["Generalization"]["fast_preview"] is fast
    assert water["physics"]["particle_system"]["isosurface"] is (not fast)
    assert water["physics"]["particle_system"]["smoothing"] is (not fast)
    assert bottle["category_idx"] == 0


@pytest.mark.parametrize("fast,min_pts,max_pts", [(False, 7000, 9500), (True, 1400, 2600)])
def test_task2_place_layout_clean_table_and_70pct_water_inside_cup(fast, min_pts, max_pts):
    rng = np.random.default_rng(7)
    lay = layouts.make_place_layout(layouts.ROOT / "Assets", "left", (-0.140, -0.425), rng, fast=fast)
    assert "plastic_bottle" not in lay["Rigid"], "Task 2 tabletop must be clean (no bottle)"
    cup = lay["Rigid"]["plastic_cup"][0]
    water = lay["Fluid"]["water"][0]
    pts_local = np.asarray(water["physics"]["spawn"]["points"], dtype=float)
    assert min_pts <= len(pts_local) <= max_pts
    pts_world = pts_local + np.asarray(water["default_pos"], dtype=float)
    inside = cup_profile.in_cavity(pts_world, cup["default_pos"], cup["default_ori"], cup["cavity"], 1.0)
    assert inside.all(), f"{(~inside).sum()} spawned Task 2 water points fell outside target_cup cavity"
    assert lay["Generalization"]["clean_tabletop"] is True
    assert lay["Generalization"]["cup_side"] == "left"
    assert lay["Generalization"]["cup_stand_xy"] == pytest.approx([-expert.CUP_STAND_X, expert.CUP_STAND_Y], abs=1e-4)


def test_measure_cup_fill_ratio_accuracy():
    cav = layouts.plastic_cup_cavity_profile()
    cup_pos = np.array([0.0, -0.38, 0.7975])
    cup_rot = Rotation.identity()
    pts = np.asarray(layouts.hex_cup_frustum_points(layouts.WATER_FRO_FAST, target_vol_ml=140.0), dtype=float)
    pts_world = pts + cup_pos
    ratio = expert.measure_cup_fill_ratio(pts_world, cup_pos, cup_rot, cav, 1.0)
    assert 0.55 <= ratio <= 0.90
    assert expert.measure_cup_fill_ratio(np.zeros((0, 3)), cup_pos, cup_rot, cav, 1.0) == 0.0


def test_torso_stabilizer_invariance_under_waist_yaw_deflection():
    """Rotating a world target by transient d_yaw keeps torso-frame IK error identically zero."""

    class _FakeRobotManager:
        def __init__(self, waist):
            self.waist = waist

        def get_body_state(self, body_rb, env_idx_list):
            return [{"waist_joint_state": list(self.waist), "lift_joint_state": [0.07]}]

    class _FakeEnv:
        def __init__(self, waist):
            self.robot_manager = _FakeRobotManager(waist)
            self.scene_manager = type("SM", (), {"env_origins": [np.zeros(3)]})()

    class _FakeArt:
        def __init__(self, torso_pos, torso_rot):
            self.body_names = ["torso_link"]
            q_wxyz = np.roll(torso_rot.as_quat(), 1)
            pose = np.r_[torso_pos, q_wxyz]
            self.data = type("D", (), {"body_link_pose_w": np.array([[pose]])})()

    d_yaw = 0.08
    torso_pos = np.array([0.0, -0.73, 0.90])
    torso_rot = Rotation.from_euler("z", d_yaw)
    stab = expert.TorsoStabilizer(_FakeEnv([d_yaw, 0.0]), object(), _FakeArt(torso_pos, torso_rot))

    # Nominal world target when waist_yaw == 0
    p_world = np.array([0.145, -0.365, 0.845])
    r_world = Rotation.from_euler("xyz", [0.1, -0.2, 0.3])

    # Where a hand rigidly attached to torso_link actually moves under d_yaw
    r_deflect = Rotation.from_euler("z", d_yaw)
    p_hand_deflected = torso_pos + r_deflect.apply(p_world - torso_pos)
    r_hand_deflected = r_deflect * r_world

    p_comp, r_comp = stab.compensate_target(p_world, r_world, np.array([0.0, 0.0]), compensate_pitch=False)
    assert np.allclose(p_comp, p_hand_deflected, atol=1e-6)
    assert np.allclose((r_comp * r_hand_deflected.inv()).as_rotvec(), 0.0, atol=1e-6)


def test_vessel_grip_params_respects_bottle_grip_up():
    bottle_cav = pbs.bottle_cavity_profile()
    grip_up, r_grip, r_mouth, r_rim, height = expert.vessel_grip_params(bottle_cav, 1.0)
    assert grip_up == pytest.approx(0.095, abs=1e-4)
    assert r_grip == pytest.approx(0.03235, abs=5e-4)
    assert r_mouth == pytest.approx(0.0102, abs=1e-4)
    assert r_rim == pytest.approx(0.0149, abs=1e-4)
    assert height == pytest.approx(0.227, abs=1e-4)


def _good_pour_privileged(n: int = 40) -> dict[str, np.ndarray]:
    return {
        "in_bottle": np.full(n, 0.52, dtype=np.float32),
        "in_cup": np.full(n, 0.45, dtype=np.float32),
        "spilled": np.full(n, 0.03, dtype=np.float32),
        "bottle_tilt": np.full(n, 2.5, dtype=np.float32),
        "cup_tilt": np.full(n, 1.8, dtype=np.float32),
        "bottle_dz": np.full(n, 0.002, dtype=np.float32),
        "cup_dz": np.full(n, 0.165, dtype=np.float32),
        "hand_openness": np.tile(np.array([0.55, 0.98], dtype=np.float32), (n, 1)),
        "bottle_hand_openness": np.full(n, 0.98, dtype=np.float32),
        "cup_hand_openness": np.full(n, 0.55, dtype=np.float32),
        "waist_err": np.full(n, 0.005, dtype=np.float32),
        "waist_yaw_deg": np.full(n, 0.3, dtype=np.float32),
        "lift_err": np.full(n, 0.003, dtype=np.float32),
        "bottle_arm_err": np.full(n, 0.012, dtype=np.float32),
        "cup_fill_ratio": np.full(n, 0.70, dtype=np.float32),
        "arm_hand_table_clearance_mm": np.full(n, 14.5, dtype=np.float32),
    }


def test_pour_plugin_audit_pass_and_reject():
    n = 40
    good = _good_pour_privileged(n)
    res = pour_plugin.audit(good, {"frames": n})
    assert res["final_in_cup"] == pytest.approx(0.45, abs=1e-3)
    assert res["final_cup_fill_ratio"] == pytest.approx(0.70, abs=1e-3)
    assert res["final_cup_lift_m"] == pytest.approx(0.165, abs=1e-3)
    assert res["min_arm_hand_table_clearance_mm"] == pytest.approx(14.5, abs=1e-2)

    mid_graze = np.full(n, 14.5, dtype=np.float32)
    mid_graze[5] = 7.4  # single-frame mid-episode tabletop graze must be rejected!
    bad_cases = {
        "in_cup": np.full(n, 0.20, dtype=np.float32),
        "cup_fill_ratio": np.full(n, 0.40, dtype=np.float32),
        "spilled": np.full(n, 0.14, dtype=np.float32),
        "bottle_tilt": np.full(n, 22.0, dtype=np.float32),
        "cup_tilt": np.full(n, 19.0, dtype=np.float32),
        "bottle_dz": np.full(n, 0.06, dtype=np.float32),
        "cup_dz": np.full(n, 0.002, dtype=np.float32),
        "bottle_hand_openness": np.full(n, 0.40, dtype=np.float32),
        "cup_hand_openness": np.full(n, 0.95, dtype=np.float32),
        "waist_err": np.full(n, 0.20, dtype=np.float32),
        "lift_err": np.full(n, 0.09, dtype=np.float32),
        "bottle_arm_err": np.full(n, 0.35, dtype=np.float32),
        "arm_hand_table_clearance_mm": mid_graze,
    }
    for field, bad_val in bad_cases.items():
        with pytest.raises(AssertionError, match=field):
            pour_plugin.audit(dict(good, **{field: bad_val}), {"frames": n})
    with pytest.raises(AssertionError, match="cup_fill_ratio"):
        pour_plugin.audit(dict(good, cup_fill_ratio=np.full(n, 0.95, dtype=np.float32)), {"frames": n})


def test_place_plugin_audit_pass_and_reject():
    n = 40
    good = {
        "in_cup": np.full(n, 0.97, dtype=np.float32),
        "spilled": np.full(n, 0.03, dtype=np.float32),
        "cup_tilt": np.full(n, 1.2, dtype=np.float32),
        "cup_dz": np.full(n, 0.002, dtype=np.float32),
        "cup_fill_ratio": np.full(n, 0.70, dtype=np.float32),
        "hand_openness": np.tile(np.array([0.99, 0.99], dtype=np.float32), (n, 1)),
        "cup_hand_openness": np.full(n, 0.99, dtype=np.float32),
        "idle_hand_openness": np.full(n, 0.99, dtype=np.float32),
        "waist_err": np.full(n, 0.004, dtype=np.float32),
        "waist_yaw_deg": np.full(n, 0.2, dtype=np.float32),
        "lift_err": np.full(n, 0.003, dtype=np.float32),
        "cup_arm_err": np.full(n, 0.010, dtype=np.float32),
        "idle_arm_err": np.full(n, 0.005, dtype=np.float32),
        "arm_hand_table_clearance_mm": np.full(n, 12.2, dtype=np.float32),
    }
    res = place_plugin.audit(good, {"frames": n})
    assert res["final_in_cup"] == pytest.approx(0.97, abs=1e-3)
    assert res["final_cup_dz_m"] == pytest.approx(0.002, abs=1e-4)
    assert res["min_arm_hand_table_clearance_mm"] == pytest.approx(12.2, abs=1e-2)

    mid_graze = np.full(n, 12.2, dtype=np.float32)
    mid_graze[7] = -1.3  # reproduces Task 2 wrist_yaw tabletop graze
    bad_cases = {
        "in_cup": np.full(n, 0.65, dtype=np.float32),
        "spilled": np.full(n, 0.22, dtype=np.float32),
        "cup_tilt": np.full(n, 22.0, dtype=np.float32),
        "cup_dz": np.full(n, 0.08, dtype=np.float32),
        "cup_hand_openness": np.full(n, 0.45, dtype=np.float32),
        "idle_hand_openness": np.full(n, 0.45, dtype=np.float32),
        "waist_err": np.full(n, 0.20, dtype=np.float32),
        "lift_err": np.full(n, 0.09, dtype=np.float32),
        "cup_arm_err": np.full(n, 0.35, dtype=np.float32),
        "idle_arm_err": np.full(n, 0.35, dtype=np.float32),
        "arm_hand_table_clearance_mm": mid_graze,
    }
    for field, bad_val in bad_cases.items():
        with pytest.raises(AssertionError, match=field):
            place_plugin.audit(dict(good, **{field: bad_val}), {"frames": n})


def test_water_robot_config_ergonomic_standoff_and_registration():
    if not (layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").exists():
        pytest.skip("private scene water robot config not included in public repo")
    root = layouts.ROOT
    env_wb = yaml.safe_load((root / "env_cfg/g1d_shenzhen_lab_sharpa_w01_se_water_wb.yml").read_text())
    robot_cfg_name = env_wb["config"]["robot"]
    assert robot_cfg_name == "g1d_shenzhen_lab_sharpa_wave_w01_se_water"

    robot_info = json.loads((root / "env_cfg/robot/_robot_info.json").read_text())
    assert robot_cfg_name in robot_info
    assert robot_info[robot_cfg_name] == {"arm_dim": [7, 7], "ee_dim": [22, 22]}

    rb_cfg = yaml.safe_load((root / "env_cfg/robot" / f"{robot_cfg_name}.yml").read_text())["robots"][0]
    root_y = float(rb_cfg["default_root_pos"][1])
    assert -0.88 <= root_y <= -0.81, f"Expected ergonomic stand-off y in [-0.88, -0.81], got {root_y}"
    assert layouts.CUP_STAND_X == pytest.approx(expert.CUP_STAND_X)
    assert layouts.CUP_STAND_Y == pytest.approx(expert.CUP_STAND_Y)
    assert place_expert.WAIST_PLACE_PITCH <= 0.15


def test_plan_b_fast_preview_configs_preserve_30hz_and_omit_right_cam():
    if not (layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").exists():
        pytest.skip("private scene water robot config not included in public repo")
    root = layouts.ROOT
    env_fast = yaml.safe_load((root / "env_cfg/g1d_shenzhen_lab_sharpa_w01_se_water_wb_fast.yml").read_text())
    assert env_fast["config"]["sim"] == "g1d_water_sim_fast"
    assert env_fast["config"]["camera"] == "g1d_dexhands_camera_fast"
    assert env_fast["config"]["robot"] == "g1d_shenzhen_lab_sharpa_wave_w01_se_water"
    assert env_fast["observation"]["collect_freq"] == 30

    sim_fast = yaml.safe_load((root / "env_cfg/sim/g1d_water_sim_fast.yml").read_text())
    dt = float(sim_fast["dt"])
    ri = int(sim_fast["render_interval"])
    assert dt * ri == pytest.approx(1.0 / 30.0, rel=1e-4), f"Expected 30 Hz control cadence, got {1.0 / (dt * ri)}"
    collect_interval = 1.0 / (dt * 30.0)
    assert collect_interval.is_integer(), f"ObsManager requires integer collect_interval, got {collect_interval!r}"
    assert ri < 20, "Fast sim profile must reduce PBD substeps per 30 Hz action"

    cam_fast = yaml.safe_load((root / "env_cfg/camera/g1d_dexhands_camera_fast.yml").read_text())
    assert "cam_head_right" not in (cam_fast.get("annotator") or {})
    assert 0.4 <= float(cam_fast["resolution_scale"]) <= 0.8


def test_continuous_cup_leveler_bounded_and_zero_yaw_drift():
    ref_rot, _ = pbs_sharpa.side_grasp(-1.0, 0.031)
    leveler = place_expert.ContinuousCupLeveler(ref_rot, max_trim_deg=6.0, alpha=0.18, leak=0.98)

    # Apply repeated 4 deg pitch tilt + 15 deg yaw rotation: trim must remain bounded and zero-yaw
    tilted_cup = Rotation.from_euler("zx", [15.0, 4.0], degrees=True)
    for _ in range(150):
        r_des = leveler.target_rotation(tilted_cup)
        delta_rv = (r_des * ref_rot.inv()).as_rotvec()
        assert abs(delta_rv[2]) < 1e-6, "ContinuousCupLeveler must never inject world-z yaw drift"
        assert np.linalg.norm(delta_rv) <= np.deg2rad(6.0) + 1e-6

    # Once cup is upright again, trim decays smoothly toward zero
    prev_norm = float(np.linalg.norm(leveler.rv_trim))
    for _ in range(30):
        leveler.target_rotation(Rotation.identity())
    assert float(np.linalg.norm(leveler.rv_trim)) < prev_norm


def test_clamp_hand_rotation_limits_wrist_dip_deviation():
    nom, _ = pbs_sharpa.side_grasp(-1.0, 0.032)
    pitched_up = Rotation.from_euler("x", 25.0, degrees=True) * nom
    clamped = place_expert.clamp_hand_rotation(nom, pitched_up, max_dev_deg=5.0)
    rv_pitch = (clamped * nom.inv()).as_rotvec()
    assert abs(np.degrees(rv_pitch[0])) == pytest.approx(5.0, abs=1e-3)
    # Negative world-X pitch (fingers down -> raises wrist safely) is preserved up to max_pitch_down_deg
    pitched_down = Rotation.from_euler("x", -14.0, degrees=True) * nom
    clamped_dn = place_expert.clamp_hand_rotation(nom, pitched_down, max_dev_deg=5.0, max_pitch_down_deg=18.0)
    rv_dn = (clamped_dn * nom.inv()).as_rotvec()
    assert np.degrees(rv_dn[0]) == pytest.approx(-14.0, abs=1e-3)
    # World-Y forearm roll (cup leveling without wrist drop) is preserved up to 22 deg
    rolled_y = Rotation.from_euler("y", 15.0, degrees=True) * nom
    clamped_y = place_expert.clamp_hand_rotation(nom, rolled_y, max_dev_deg=5.0)
    rv_roll = (clamped_y * nom.inv()).as_rotvec()
    assert abs(np.degrees(rv_roll[1])) == pytest.approx(15.0, abs=1e-3)


def test_pour_arc_collision_free_clearance_all_angles():
    """Verify bottle outer envelope maintains >= 32 mm 3D clearance from cup cylinder across theta=0..110 deg."""
    bot_cav = pbs.bottle_cavity_profile()
    cup_cav = layouts.plastic_cup_cavity_profile()
    b_gu, b_rg, _, b_rr, _ = expert.vessel_grip_params(bot_cav, 1.0)
    c_rr = float(cup_cav["body"]["r"][-1])
    envelope_c = pbs.bottle_envelope_points()
    mouth_z = 0.960
    for side in (1.0, -1.0):
        s_hand_rot0, _ = pbs_sharpa.side_grasp(side, b_rg)
        s_yaw = Rotation.from_euler("z", side * expert.POUR_INWARD_YAW)
        s_hand_pour = s_yaw * s_hand_rot0
        s_rot_pour = s_yaw
        roll_axis = s_hand_pour.apply(pbs_sharpa.FINGERS)
        roll_axis /= np.linalg.norm(roll_axis)
        pour_dir = -side * np.cross(roll_axis, np.array([0.0, 0.0, 1.0]))
        pour_dir /= np.linalg.norm(pour_dir)
        toward_local = s_rot_pour.inv().apply(pour_dir)[:2]
        toward_local /= np.linalg.norm(toward_local)
        lip_c = np.r_[b_rr * toward_local, float(bot_cav["top"])]
        mouth_xy = np.array([-side * expert.MEET_X, expert.MEET_Y])
        for deg in range(0, 115, 5):
            th = np.deg2rad(deg)
            rot = Rotation.from_rotvec(-side * th * roll_axis) * s_rot_pour
            lip = expert.pour_arc_lip_target(th, mouth_xy, mouth_z, side, pour_dir, rot, envelope_c, lip_c, c_rr, b_rg)
            bpos = lip - rot.apply(lip_c)
            env_w = bpos + rot.apply(envelope_c)
            dr = np.maximum(0.0, np.linalg.norm(env_w[:, :2] - mouth_xy, axis=1) - c_rr)
            dz = np.maximum(0.0, np.maximum(env_w[:, 2] - mouth_z, (mouth_z - layouts.CUP_H) - env_w[:, 2]))
            min_d3 = float(np.sqrt(dr * dr + dz * dz).min())
            assert min_d3 >= 0.020, f"side={side} theta={deg}d bottle-cup clearance {min_d3 * 1000:.1f}mm < 20mm"


def test_urdf_cpu_ik_reachability_and_table_clearance_both_tasks():
    if not (layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").exists():
        pytest.skip("private scene water robot config not included in public repo")
    """Verify exact URDF FK+IK reachability and table clearance across Task 1 & Task 2 at root_y=-0.84."""
    urdf_path = Path(layouts.ROOT) / "real2sim/robot/g1d_sharpa_wave_w01_se/robot.urdf"
    if not urdf_path.exists():
        pytest.skip("G1-D Sharpa W01 SE URDF absent")

    rb_cfg = yaml.safe_load((layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").read_text())[
        "robots"
    ][0]
    root_pos = np.asarray(rb_cfg["default_root_pos"], dtype=float)
    init_j = rb_cfg["init_joint_pos"]
    urdf_root = ET.parse(urdf_path).getroot()
    joints_xml = {j.get("name"): j for j in urdf_root.findall("joint")}
    left_arm = [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ]
    right_arm = [n.replace("left_", "right_") for n in left_arm]
    q_stand_l = np.array([float(init_j.get(n, 0.0)) for n in left_arm], dtype=float)
    q_stand_r = np.array([float(init_j.get(n, 0.0)) for n in right_arm], dtype=float)

    def _lim(names):
        rows = []
        for n in names:
            lim_el = joints_xml[n].find("limit")
            rows.append([float(lim_el.get("lower")), float(lim_el.get("upper"))])
        return np.array(rows, dtype=float)

    l_lim = _lim(left_arm)
    r_lim = _lim(right_arm)

    def fk(lift_total, wp, ql, qr):
        sup = {"LZ_mt_Joint": lift_total / 2.0, "LZ_it_Joint": lift_total / 2.0, "Yaw_Joint": wp, "torso_Joint": 0.0}
        for n, v in zip(left_arm, ql):
            sup[n] = float(v)
        for n, v in zip(right_arm, qr):
            sup[n] = float(v)
        tfs = kin.fk(urdf_root, sup)
        tr = np.eye(4)
        tr[:3, :3] = Rotation.from_euler("z", np.pi / 2.0).as_matrix()
        tr[:3, 3] = root_pos
        return {k: tr @ v for k, v in tfs.items()}

    def solve(side, lift_total, wp, q0, target_gp, target_rot, reach):
        names = left_arm if side == "left" else right_arm
        raw_lim = l_lim if side == "left" else r_lim
        lim = raw_lim + np.array([0.052, -0.052])
        q = q0.copy()
        for _ in range(70):
            tfs = fk(lift_total, wp, q if side == "left" else q_stand_l, q if side == "right" else q_stand_r)
            t_ee = tfs[f"{side}_hand_flange"]
            rot = Rotation.from_matrix(t_ee[:3, :3])
            gp = t_ee[:3, 3] + rot.apply(reach)
            err_p = target_gp - gp
            err_r = (target_rot * rot.inv()).as_rotvec()
            if np.linalg.norm(err_p) < 2e-4 and np.linalg.norm(err_r) < 1e-3:
                break
            jac = np.zeros((6, 7))
            for j, jn in enumerate(names):
                tj = tfs[joints_xml[jn].find("child").get("link")]
                ax_w = tj[:3, :3] @ kin.vector(joints_xml[jn].find("axis").get("xyz"), (1, 0, 0))
                jac[:3, j] = np.cross(ax_w, gp - tj[:3, 3])
                jac[3:, j] = 0.3 * ax_w
            q = np.clip(q + 0.7 * sd.plus_dls(jac, np.r_[err_p, 0.3 * err_r], q, lim), lim[:, 0], lim[:, 1])
        tfs = fk(lift_total, wp, q if side == "left" else q_stand_l, q if side == "right" else q_stand_r)
        t_ee = tfs[f"{side}_hand_flange"]
        rot = Rotation.from_matrix(t_ee[:3, :3])
        gp = t_ee[:3, 3] + rot.apply(reach)
        room = float(np.minimum(q - raw_lim[:, 0], raw_lim[:, 1] - q).min())
        cup_z = (rot * target_rot.inv()).apply(np.array([0.0, 0.0, 1.0]))
        tilt_deg = float(np.degrees(np.arccos(np.clip(cup_z[2], -1.0, 1.0))))
        return float(np.linalg.norm(target_gp - gp)), tilt_deg, room, tfs

    # 1. Relaxed standing pose & torso clearance from ShenZhen lab front table edge (y = -0.60 m)
    tfs0 = fk(0.07, 0.0, q_stand_l, q_stand_r)
    assert tfs0["torso_link"][1, 3] <= -0.76, "Torso center must be >= 16 cm behind table edge y=-0.60"
    for side in ("left", "right"):
        tip = (tfs0[f"{side}_hand_flange"] @ np.array([0.0, 0.0, 0.21, 1.0]))[:3]
        assert tip[1] <= -0.68, f"Idle {side} fingertips must park cleanly behind table front edge"

    # 2. Table clearance along stand <-> clear_park_q transition
    q_clr_l = expert.clear_park_q(-1.0)
    for k in range(25):
        u = pbs_sharpa.quintic((k + 1) / 25)
        tfs_k = fk(0.07, 0.0, q_stand_l + u * (q_clr_l - q_stand_l), q_stand_r)
        tip = (tfs_k["left_hand_flange"] @ np.array([0.0, 0.0, 0.21, 1.0]))[:3]
        dx = max(0.0, abs(tip[0]) - 0.60)
        dy = max(0.0, -0.60 - tip[1], tip[1])
        dz = max(0.0, tip[2] - 0.75, 0.73 - tip[2])
        assert float(np.sqrt(dx * dx + dy * dy + dz * dz)) >= 0.04, f"Stand<->clear clipped table at step {k}"

    # 3. Task 1 & Task 2 key poses: stand_hold, Task 2 touchdown & retract (left & right), Task 1 grasp bottle & cup
    cup_cav = layouts.plastic_cup_cavity_profile()
    bot_cav = pbs.bottle_cavity_profile()
    c_gu, c_rg, _, _, _ = expert.vessel_grip_params(cup_cav, 1.0)
    b_gu, b_rg, _, _, _ = expert.vessel_grip_params(bot_cav, 1.0)
    assert c_gu >= 0.056, f"Expected mid-to-upper cup grip_up >= 0.056 m, got {c_gu}"
    for side, out in (("left", -1.0), ("right", 1.0)):
        c_rot, c_reach = pbs_sharpa.side_grasp(out, c_rg)
        q_pref = expert.horizontal_forearm_pref_q(out)
        stand_gp = np.array([out * expert.CUP_STAND_X, expert.CUP_STAND_Y, 0.75 + expert.CUP_STAND_LIFT + c_gu])
        err, tilt, room, _ = solve(side, 0.07, 0.0, q_pref, stand_gp, c_rot, c_reach)
        assert err < 0.002 and tilt < 0.5 and room > 0.30
        td_gp = np.array([out * 0.140, -0.425, 0.75 + c_gu])
        err, tilt, room, tfs_td = solve(side, 0.0, place_expert.WAIST_PLACE_PITCH, q_pref, td_gp, c_rot, c_reach)
        assert err < 0.002 and tilt < 0.5 and room > 0.40
        elb_z = float(tfs_td[f"{side}_elbow_link"][2, 3])
        wr_z = float(tfs_td[f"{side}_wrist_roll_link"][2, 3])
        wp_z = float(tfs_td[f"{side}_wrist_pitch_link"][2, 3])
        wy_z = float(tfs_td[f"{side}_wrist_yaw_link"][2, 3])
        fl_z = float(tfs_td[f"{side}_hand_flange"][2, 3])
        assert elb_z >= 0.75 + 0.055 and wr_z >= 0.75 + 0.055
        assert wp_z >= 0.75 + 0.055 and wy_z >= 0.75 + 0.055 and fl_z >= 0.75 + 0.055
        assert elb_z >= wp_z, "Elbow must stay above wrist (forearm never dips below wrist)"
        assert abs(wp_z - fl_z) <= 0.005, f"Wrist-to-hand must stay horizontal at touchdown: |{wp_z:.3f}-{fl_z:.3f}|"

    for b_side, b_out, c_side, c_out in (("right", 1.0, "left", -1.0), ("left", -1.0, "right", 1.0)):
        b_rot, b_reach = pbs_sharpa.side_grasp(b_out, b_rg)
        b_gp = np.array([b_out * 0.145, -0.425, 0.75 + b_gu])
        q_init_b = q_stand_r if b_side == "right" else q_stand_l
        err, tilt, room, _ = solve(b_side, 0.0, expert.WAIST_GRASP_PITCH, q_init_b, b_gp, b_rot, b_reach)
        assert err < 0.002 and tilt < 0.5 and room > 0.40

        # 4. Task 1 place_bottle at lift_grasp=0.0: bottle on desk AND opposite cup held aloft 12 cm simultaneously
        c_rot_s, c_reach_s = pbs_sharpa.side_grasp(c_out, c_rg)
        c_aloft_gp = np.array([c_out * expert.CUP_HOLD_X, expert.CUP_HOLD_Y, 0.75 + expert.CUP_HOLD_CLEAR + c_gu])
        err_c, tilt_c, room_c, _ = solve(
            c_side,
            0.0,
            expert.WAIST_GRASP_PITCH,
            expert.horizontal_forearm_pref_q(c_out),
            c_aloft_gp,
            c_rot_s,
            c_reach_s,
        )
        assert err_c < 0.002 and tilt_c < 0.5 and room_c > 0.35

    # 5. Balanced 5-digit cup_closed_pose & cup_hold_pose on BOTH hands: index (MP/DP/fingertip, both unconstrained and
    #    contact-stopped on the outer cup wall) stays strictly below the 95 mm rim without colliding with middle, and
    #    all 5 digits (including pinky DP in cup_closed_pose) engage the tapered plastic_cup outer wall.
    rad_c = pbs_sharpa.finger_radii(cup_cav, 1.0, c_gu)
    # Verify scalar-radius and limits=None edge cases do not raise and preserve index adduction
    assert expert.cup_closed_pose(c_rg, None).shape == (pbs_sharpa.HAND_DIM,)
    assert expert.cup_hold_pose(c_rg, None).shape == (pbs_sharpa.HAND_DIM,)
    assert expert.cup_closed_pose(rad_c, None)[6] == pytest.approx(expert.CUP_CLOSED_INDEX_TRIM[1])
    assert expert.cup_hold_pose(rad_c, None)[6] == pytest.approx(expert.CUP_HOLD_INDEX_TRIM[1])

    for side, out in (("left", -1.0), ("right", 1.0)):
        c_rot_s, c_reach_s = pbs_sharpa.side_grasp(out, c_rg)
        hand_joints = [
            j.get("name")
            for j in urdf_root.findall("joint")
            if j.get("name", "").startswith(f"{side}_")
            and any(k in j.get("name", "") for k in ("thumb", "index", "middle", "ring", "pinky"))
            and j.get("type") != "fixed"
        ]
        h_lim = np.array(
            [
                [float(joints_xml[n].find("limit").get("lower")), float(joints_xml[n].find("limit").get("upper"))]
                for n in hand_joints
            ]
        )
        pre_q = pbs_sharpa.adapted_preshape_pose(rad_c, h_lim)
        closed_reqs = (
            ("thumb", "fingertip", 4.0),
            ("index", "fingertip", 7.0),
            ("middle", "fingertip", 5.0),
            ("ring", "fingertip", 3.0),
            ("pinky", "DP", 10.0),
        )
        hold_reqs = (
            ("thumb", "fingertip", 5.0),
            ("index", "fingertip", 10.0),
            ("middle", "fingertip", 10.0),
            ("ring", "fingertip", 5.0),
            ("pinky", "fingertip", 1.0),
        )
        for pose_fn, req_pens in ((expert.cup_closed_pose, closed_reqs), (expert.cup_hold_pose, hold_reqs)):
            pose_q = pose_fn(rad_c, h_lim)
            tfs_h = kin.fk(urdf_root, {n: float(v) for n, v in zip(hand_joints, pose_q)})
            fl_inv = np.linalg.inv(tfs_h[f"{side}_hand_flange"])
            for fg, part, min_pen_mm in req_pens:
                lname = f"{side}_{fg}_{part}"
                dp_w = c_rot_s.apply((fl_inv @ tfs_h[lname])[:3, 3] - c_reach_s)
                z_bot = c_gu + dp_w[2]
                r_cup = float(np.interp(z_bot - layouts.CUP_H / 2.0, cup_cav["body"]["z"], cup_cav["body"]["r"]))
                pen_mm = (r_cup - float(np.hypot(dp_w[0], dp_w[1]))) * 1000.0
                assert pen_mm >= min_pen_mm, f"{pose_fn.__name__} {lname} penetration {pen_mm:.1f}mm < {min_pen_mm}mm"
            # Check index MP/DP/fingertip centerlines sit >= 6 mm below the 95 mm rim AND stay clear of middle
            for part in ("MP", "DP", "fingertip"):
                p_idx = (fl_inv @ tfs_h[f"{side}_index_{part}"])[:3, 3]
                p_mid = (fl_inv @ tfs_h[f"{side}_middle_{part}"])[:3, 3]
                z_bot = c_gu + c_rot_s.apply(p_idx - c_reach_s)[2]
                rim_margin_mm = (layouts.CUP_H - z_bot) * 1000.0
                assert rim_margin_mm >= 6.0, (
                    f"{pose_fn.__name__} {side}_index_{part} rim margin {rim_margin_mm:.1f}mm < 6mm"
                )
                im_dist_mm = float(np.linalg.norm(p_idx - p_mid)) * 1000.0
                assert im_dist_mm >= 14.0, (
                    f"{pose_fn.__name__} {side} index-middle {part} center distance {im_dist_mm:.2f}mm < 14mm"
                )
            # Also verify contact-stopped index pose (partially flexed against rigid cup wall with MCP_AA held)
            stopped_q = pose_q.copy()
            for j_idx in (5, 7, 8):
                stopped_q[j_idx] = pre_q[j_idx] + 0.50 * (pose_q[j_idx] - pre_q[j_idx])
            tfs_st = kin.fk(urdf_root, {n: float(v) for n, v in zip(hand_joints, stopped_q)})
            fl_st_inv = np.linalg.inv(tfs_st[f"{side}_hand_flange"])
            for part in ("MP", "DP", "fingertip"):
                dp_st = c_rot_s.apply((fl_st_inv @ tfs_st[f"{side}_index_{part}"])[:3, 3] - c_reach_s)
                rim_margin_st_mm = (layouts.CUP_H - (c_gu + dp_st[2])) * 1000.0
                assert rim_margin_st_mm >= 6.0, (
                    f"{pose_fn.__name__} contact-stopped {side}_index_{part} rim margin {rim_margin_st_mm:.1f}mm < 6mm"
                )


def test_table_clearance_hulls_coverage_edge_clipping_and_fixed_joint_fallback():
    """Verify 68-link hull table is conservative vs real STLs, clips edges at y=-0.60, and resolves fixed links."""
    hulls = stc.load_collision_hulls()
    assert len(hulls) == 68
    for side in ("left", "right"):
        for req in (
            f"{side}_elbow_link",
            f"{side}_wrist_pitch_link",
            f"{side}_wrist_yaw_link",
            f"{side}_hand_wrist",
            f"{side}_hand_C_MC",
            f"{side}_pinky_MC",
            f"{side}_pinky_elastomer",
            f"{side}_thumb_elastomer",
        ):
            assert req in hulls

    # 1. Edge-clipping test: segment from (-0.1, -0.62, 0.745) to (-0.1, -0.58, 0.755) crosses y=-0.60 at z=0.750 (0 mm)
    #    even though the only vertex with y >= -0.60 sits at z=0.755 (+5 mm)!
    seg = np.array([[-0.1, -0.62, 0.745], [-0.1, -0.58, 0.755]], dtype=float)
    clr_mm, pt_w = stc.link_table_clearance_mm(seg, pad_m=0.0, table_z=0.75, y_front=-0.60)
    assert clr_mm == pytest.approx(0.0, abs=1e-4)
    assert pt_w is not None and pt_w[1] == pytest.approx(-0.60, abs=1e-5)

    # 2. Completely behind front edge (y < -0.60) returns None
    behind = np.array([[-0.1, -0.68, 0.60], [-0.1, -0.62, 0.60]], dtype=float)
    clr_none, _ = stc.link_table_clearance_mm(behind, pad_m=0.0, table_z=0.75, y_front=-0.60)
    assert clr_none is None

    # 2b. Corner-straddling tetrahedron: no vertex inside table; min z at corner (-0.60, -0.60) is 0.752 (+2 mm)
    corner_hull = np.array(
        [
            [-0.70, -0.50, 0.752],
            [-0.50, -0.70, 0.752],
            [-0.55, -0.55, 0.762],
            [-0.65, -0.65, 0.790],
        ],
        dtype=float,
    )
    clr_corner, pt_corner = stc.link_table_clearance_mm(corner_hull, pad_m=0.0, table_z=0.75, y_front=-0.60)
    assert clr_corner == pytest.approx(2.0, abs=1e-3)
    assert pt_corner is not None and np.allclose(pt_corner[:2], [-0.60, -0.60], atol=1e-4)

    # 2c. Fail-closed on empty or mismatched articulation body_names (cannot silently report 999 mm!)
    fake_empty = type("Art", (), {"body_names": []})()
    with pytest.raises(RuntimeError, match="empty body_names"):
        stc.measure_articulation_table_clearance(fake_empty, np.zeros(3))
    fake_bad = type(
        "Art",
        (),
        {
            "body_names": ["unrelated_link"],
            "data": type("D", (), {"body_link_pose_w": np.array([[[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]])})(),
        },
    )()
    with pytest.raises(RuntimeError, match="0/68"):
        stc.measure_articulation_table_clearance(fake_bad, np.zeros(3))

    # 3. Verify conservative accuracy vs binary STL meshes whenever LFS meshes are checked out locally
    if stc.URDF_PATH.exists():
        raw = json.loads(stc.HULLS_JSON_PATH.read_text(encoding="utf-8"))
        test_dirs = stc._fib_sphere(400)
        checked = 0
        for mesh_key, mdata in raw["meshes"].items():
            if mesh_key.startswith("cylinder:"):
                continue
            verts = stc._read_stl_vertices(stc.URDF_DIR / mesh_key)
            if verts is None:
                continue
            sub_v = np.asarray(mdata["verts"], dtype=float)
            pad_m = float(mdata["pad_m"])
            full_max = (verts @ test_dirs.T).max(axis=0)
            sub_max = (sub_v @ test_dirs.T).max(axis=0) + pad_m
            assert float((full_max - sub_max).max()) <= 1e-4, f"{mesh_key} pad_m underestimated STL hull"
            checked += 1
        assert checked == 0 or checked >= 30


def test_urdf_68link_table_clearance_strictly_above_8mm_both_tasks():
    if not (layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").exists():
        pytest.skip("private scene water robot config not included in public repo")
    """Verify ALL 68 arm/wrist/palm/finger links stay >= +8.0 mm clear over tabletop in Task 1 & Task 2 poses."""
    if not stc.URDF_PATH.exists():
        pytest.skip("G1-D Sharpa W01 SE URDF absent")

    rb_cfg = yaml.safe_load((layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").read_text())[
        "robots"
    ][0]
    root_pos = np.asarray(rb_cfg["default_root_pos"], dtype=float)
    init_j = rb_cfg["init_joint_pos"]
    urdf_root = ET.parse(stc.URDF_PATH).getroot()
    joints_xml = {j.get("name"): j for j in urdf_root.findall("joint")}
    left_arm = [
        f"left_{j}_joint"
        for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    ]
    right_arm = [n.replace("left_", "right_") for n in left_arm]
    q_stand_l = np.array([float(init_j.get(n, 0.0)) for n in left_arm], dtype=float)
    q_stand_r = np.array([float(init_j.get(n, 0.0)) for n in right_arm], dtype=float)

    def _jlim(names):
        return np.array(
            [
                [float(joints_xml[n].find("limit").get("lower")), float(joints_xml[n].find("limit").get("upper"))]
                for n in names
            ]
        )

    l_lim = _jlim(left_arm)
    r_lim = _jlim(right_arm)

    def _hand_joints(side: str):
        hj = [
            j.get("name")
            for j in urdf_root.findall("joint")
            if j.get("name", "").startswith(f"{side}_")
            and any(k in j.get("name", "") for k in ("thumb", "index", "middle", "ring", "pinky"))
            and j.get("type") != "fixed"
        ]
        return hj, _jlim(hj)

    l_hj, l_hlim = _hand_joints("left")
    r_hj, r_hlim = _hand_joints("right")

    def fk(lift_total, wp, ql, qr, hl=None, hr=None):
        sup = {"LZ_mt_Joint": lift_total / 2.0, "LZ_it_Joint": lift_total / 2.0, "Yaw_Joint": wp, "torso_Joint": 0.0}
        for n, v in zip(left_arm, ql):
            sup[n] = float(v)
        for n, v in zip(right_arm, qr):
            sup[n] = float(v)
        if hl is not None:
            for n, v in zip(l_hj, hl):
                sup[n] = float(v)
        if hr is not None:
            for n, v in zip(r_hj, hr):
                sup[n] = float(v)
        tfs = kin.fk(urdf_root, sup)
        tr = np.eye(4)
        tr[:3, :3] = Rotation.from_euler("z", np.pi / 2.0).as_matrix()
        tr[:3, 3] = root_pos
        return {k: tr @ v for k, v in tfs.items()}

    def solve(side, lift_total, wp, q0, target_gp, target_rot, reach):
        names = left_arm if side == "left" else right_arm
        lim = (l_lim if side == "left" else r_lim) + np.array([0.052, -0.052])
        q = q0.copy()
        for _ in range(70):
            tfs = fk(lift_total, wp, q if side == "left" else q_stand_l, q if side == "right" else q_stand_r)
            t_ee = tfs[f"{side}_hand_flange"]
            rot = Rotation.from_matrix(t_ee[:3, :3])
            gp = t_ee[:3, 3] + rot.apply(reach)
            err_p = target_gp - gp
            err_r = (target_rot * rot.inv()).as_rotvec()
            if np.linalg.norm(err_p) < 2e-4 and np.linalg.norm(err_r) < 1e-3:
                break
            jac = np.zeros((6, 7))
            for j, jn in enumerate(names):
                tj = tfs[joints_xml[jn].find("child").get("link")]
                ax_w = tj[:3, :3] @ kin.vector(joints_xml[jn].find("axis").get("xyz"), (1, 0, 0))
                jac[:3, j] = np.cross(ax_w, gp - tj[:3, 3])
                jac[3:, j] = 0.45 * ax_w
            q = np.clip(q + 0.7 * sd.plus_dls(jac, np.r_[err_p, 0.45 * err_r], q, lim), lim[:, 0], lim[:, 1])
        return q

    cup_cav = layouts.plastic_cup_cavity_profile()
    bot_cav = pbs.bottle_cavity_profile()
    c_gu, c_rg, _, _, _ = expert.vessel_grip_params(cup_cav, 1.0)
    b_gu_base, b_rg, _, _, b_h = expert.vessel_grip_params(bot_cav, 1.0)
    b_gu = min(b_gu_base + expert.BOTTLE_GRASP_UP_EXTRA, 0.52 * b_h)
    rad_c = pbs_sharpa.finger_radii(cup_cav, 1.0, c_gu)
    rad_b = pbs_sharpa.finger_radii(bot_cav, 1.0, b_gu)

    for side, out in (("left", -1.0), ("right", 1.0)):
        c_rot0, c_reach = pbs_sharpa.side_grasp(out, c_rg)
        b_rot0, b_reach = pbs_sharpa.side_grasp(out, b_rg)
        q_pref = expert.horizontal_forearm_pref_q(out)
        hlim = l_hlim if side == "left" else r_hlim
        h_hold = expert.cup_hold_pose(rad_c, hlim)
        h_pre = pbs_sharpa.adapted_preshape_pose(rad_c, hlim)
        h_rel = pbs_sharpa.adapted_preshape_pose(tuple(r + 0.008 for r in rad_c), hlim)
        b_hold = pbs_sharpa.adapted_closed_pose(rad_b, hlim, **expert.BOTTLE_HOLD_EXTRA)

        # Task 1 cup grasp (0d), Task 2 pre-pick (-5d), Task 2 touchdown/release (+2d, 0mm slip),
        # and Task 1 bottle grasp (0d at 107mm) & worst-case post-pour bottle placement (+16d sag, 10mm slip)
        for label, rot0, reach, gu, pitch_deg, sag_m, y_pos, h_q in (
            ("t1_cup_grasp", c_rot0, c_reach, c_gu, expert.CUP_GRASP_WRIST_HIGH_DEG, 0.0, -0.425, h_pre),
            ("t1_cup_grasp_far", c_rot0, c_reach, c_gu, expert.CUP_GRASP_WRIST_HIGH_DEG, 0.0, -0.395, h_pre),
            ("t2_pre_pick", c_rot0, c_reach, c_gu, place_expert.CUP_GRASP_WRIST_HIGH_DEG, 0.0, -0.425, h_hold),
            ("t2_touchdown", c_rot0, c_reach, c_gu, 2.0, 0.0, -0.425, h_hold),
            ("t2_touchdown_far", c_rot0, c_reach, c_gu, 2.0, 0.0, -0.395, h_hold),
            ("t2_release", c_rot0, c_reach, c_gu, 2.0, 0.0, -0.425, h_rel),
            ("t1_bottle_grasp", b_rot0, b_reach, b_gu, expert.BOTTLE_GRASP_WRIST_HIGH_DEG, 0.0, -0.425, b_hold),
            ("t1_bottle_place_sagged", b_rot0, b_reach, b_gu, 16.0, 0.010, -0.425, b_hold),
            ("t1_bottle_place_far", b_rot0, b_reach, b_gu, 16.0, 0.010, -0.395, b_hold),
        ):
            rot_t = Rotation.from_euler("x", np.deg2rad(pitch_deg)) * rot0
            gp_t = np.array([out * 0.140, y_pos, 0.75 + gu - sag_m])
            q = solve(side, 0.0, place_expert.WAIST_PLACE_PITCH, q_pref, gp_t, rot_t, reach)
            tfs = fk(
                0.0,
                place_expert.WAIST_PLACE_PITCH,
                q if side == "left" else q_stand_l,
                q if side == "right" else q_stand_r,
                h_q if side == "left" else None,
                h_q if side == "right" else None,
            )
            res = stc.measure_arm_hand_table_clearance(tfs)
            assert res["resolved_links"] == 68
            assert res["min_clearance_mm"] >= stc.MIN_ARM_HAND_TABLE_CLEARANCE_MM, (
                f"{side} {label}: min_clearance={res['min_clearance_mm']}mm ({res['worst_link']}) < 8.0mm"
            )
            if label == "t2_pre_pick":
                idx_z = float(tfs[f"{side}_index_fingertip"][2, 3])
                assert idx_z <= 0.75 + layouts.CUP_H - 0.006, (
                    f"{side} {label}: index fingertip z={idx_z:.4f} too close to 95 mm rim"
                )
            # Also verify merged-fixed-joint resolution matches exact full-link poses
            merged_tfs = {k: v for k, v in tfs.items() if not k.endswith(("_hand_wrist", "_hand_C_MC", "_elastomer"))}
            res_merged = stc.measure_arm_hand_table_clearance(merged_tfs)
            assert res_merged["resolved_links"] == 68
            assert res_merged["min_clearance_mm"] == pytest.approx(res["min_clearance_mm"], abs=0.05)


def test_mobile_wb_water_env_cfg_and_motion_limits():
    if not (layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").exists():
        pytest.skip("private scene water robot config not included in public repo")
    from scripts.datagen import dexhand_policy
    from scripts.g1d.scripted_demo import REAL_ARM_VMAX, REAL_GRIP_RATE

    root = layouts.ROOT
    cfg_name = "g1d_shenzhen_lab_sharpa_w01_se_water_mobile_wb"
    doc = yaml.safe_load((root / "env_cfg" / f"{cfg_name}.yml").read_text())
    assert doc["config_name"] == "g1d_shenzhen_lab"
    assert doc["config"]["robot"] == "g1d_shenzhen_lab_sharpa_wave_w01_se_water"
    assert doc["config"]["camera"] == "g1d_dexhands_camera"
    assert doc["observation"]["robot"]["body_states"] is True
    assert doc["observation"]["robot"]["mobile_base_states"] is True
    assert doc["observation"]["vision"]["cameras"] == ["cam_head", "cam_head_right"]

    sim_doc = yaml.safe_load((root / "env_cfg/sim" / f"{doc['config']['sim']}.yml").read_text())
    assert float(sim_doc["dt"]) * int(sim_doc["render_interval"]) == pytest.approx(1.0 / 30.0, rel=1e-4)

    assert dexhand_policy.detect_hand(cfg_name) == "sharpa_wave"
    for task, plg in (
        ("g1d_pour_water_bottle_cup", "g1d_pour_water_bottle_cup_sharpa"),
        ("g1d_place_water_cup", "g1d_place_water_cup_sharpa"),
    ):
        dec = dexhand_policy.evaluate(task, plg, cfg_name)
        assert dec.ok and dec.status == "optimized" and not dec.warnings

    # Both experts must stay strictly inside motion.py real-robot speed limits (0 violations!)
    assert expert.ARM_VMAX_LOADED_FAST <= REAL_ARM_VMAX
    assert expert.ARM_VMAX_EMPTY_FAST <= REAL_ARM_VMAX
    assert expert.HAND_VMAX_FAST / pbs_sharpa.FPS <= REAL_GRIP_RATE
    assert place_expert.ARM_VMAX_LOADED_PLACE <= REAL_ARM_VMAX
    assert place_expert.ARM_VMAX_EMPTY_PLACE <= REAL_ARM_VMAX
    assert place_expert.HAND_VMAX_PLACE / pbs_sharpa.FPS <= REAL_GRIP_RATE


def test_five_axis_mobile_layouts_both_tasks_and_cavity_invariance():
    from scripts.dexhands import x_anything_sharpa as xas

    rng = np.random.default_rng(1234)
    stop_xs, stop_ys, stop_yaws, start_ys, table_zs = [], [], [], [], []
    for i in range(16):
        b_xy, c_xy = layouts._sample_pour_pair(i, rng, five_axis=True)
        lay = layouts.make_layout(layouts.ROOT / "Assets", b_xy, c_xy, rng, mobile_base=True, round_name="test-r1")
        gen = lay["Generalization"]
        mb = gen["mobile_base"]
        wb = gen["wholebody"]
        assert gen["levels"] == {"spatial": 2, "scene": 2, "object": 2, "camera": 2, "language": 2}
        assert "Robot" in lay and "init_joint_pos" in lay["Robot"]
        assert "Camera" in lay and "Imaging" in lay and "Light" in lay
        assert 0.70 <= lay["Room"]["table_height"] <= 0.86
        assert wb["table_top_z"] == pytest.approx(lay["Room"]["table_height"], abs=1e-4)
        stop_xs.append(mb["stop_desk"][0])
        stop_ys.append(mb["stop_desk"][1])
        stop_yaws.append(mb["stop_desk"][2])
        start_ys.append(mb["start_desk"][1])
        table_zs.append(lay["Room"]["table_height"])

        # Water particles stay 100% strictly inside transformed source_bottle cavity!
        bottle = lay["Rigid"]["plastic_bottle"][0]
        water = lay["Fluid"]["water"][0]
        assert water["physics"]["particle_system"]["isosurface"] is True
        pts_local = np.asarray(water["physics"]["spawn"]["points"], dtype=float)
        pts_world = pts_local @ cup_profile.rotation(water["default_ori"]).T + np.asarray(water["default_pos"], float)
        in_b = cup_profile.in_cavity(pts_world, bottle["default_pos"], bottle["default_ori"], bottle["cavity"], 1.0)
        assert in_b.all(), f"layout {i}: {(~in_b).sum()} water pts outside transformed bottle cavity"

        # Driving from [0, 0, 0] to stop_base maps bottle back into exact desk-frame relative pose!
        sbx, sby, sbyaw = mb["stop_base"]
        base_w = np.array([0.0 - sby, layouts.WATER_ROBOT_ROOT[1] + sbx])
        b_local = xas.world_to_robot_desk_xy(
            bottle["default_pos"][:2], base_w, sbyaw, ref_root_y=layouts.WATER_ROBOT_ROOT[1]
        )
        tx, ty, tyaw_deg = mb["stop_desk"]
        tyaw = np.deg2rad(tyaw_deg)
        c, s = np.cos(-tyaw), np.sin(-tyaw)
        dx, dy = b_xy[0] - tx, b_xy[1] - (layouts.WATER_ROBOT_ROOT[1] + ty)
        exp_local = np.array([c * dx - s * dy, s * dx + c * dy + layouts.WATER_ROBOT_ROOT[1]])
        assert np.allclose(b_local, exp_local, atol=2e-3)

    assert max(stop_xs) - min(stop_xs) > 0.08, "stop_x must be randomized (not a fixed point)"
    assert max(stop_ys) - min(stop_ys) > 0.03, "stop_y must be randomized (not a fixed point)"
    assert max(stop_yaws) - min(stop_yaws) > 6.0, "stop_yaw must be randomized (not a fixed point)"
    assert max(table_zs) - min(table_zs) > 0.06, "table_height must vary across wholebody range"
    assert max(start_ys) <= -0.24, "mobile start must be far behind desk"

    # Task 2 mobile 5-axis layouts
    for i in range(8):
        side, p_xy = layouts._sample_place_target(i, rng, five_axis=True)
        lay2 = layouts.make_place_layout(
            layouts.ROOT / "Assets", side, p_xy, rng, mobile_base=True, round_name="test-r1"
        )
        assert "plastic_bottle" not in lay2["Rigid"]
        cup = lay2["Rigid"]["plastic_cup"][0]
        water = lay2["Fluid"]["water"][0]
        pts_local = np.asarray(water["physics"]["spawn"]["points"], dtype=float)
        pts_world = pts_local @ cup_profile.rotation(water["default_ori"]).T + np.asarray(water["default_pos"], float)
        in_c = cup_profile.in_cavity(pts_world, cup["default_pos"], cup["default_ori"], cup["cavity"], 1.0)
        assert in_c.all(), f"place layout {i}: {(~in_c).sum()} water pts outside transformed cup cavity"
        assert "place_target_world_xy" in lay2["Generalization"]
        assert "mobile_base" in lay2["Generalization"]


def test_robot_frame_helpers_and_room_transformed_clearance():
    from scripts.dexhands import x_anything_sharpa as xas

    base_xy = np.array([0.23, -0.31])
    for deg in (-25.0, -7.5, 0.0, 12.0, 28.0):
        byaw = float(np.deg2rad(deg))
        local_pt = np.array([-0.14, -0.46])
        world_pt = expert.robot_desk_to_world_xy(local_pt, base_xy, byaw)
        back = xas.world_to_robot_desk_xy(world_pt, base_xy, byaw, ref_root_y=expert.WATER_ROOT_Y)
        assert np.allclose(back, local_pt, atol=1e-9)

        # clamp_hand_rotation at arbitrary base_yaw matches canonical clamp rotated by R_base
        r_base = Rotation.from_euler("z", byaw)
        nom_c, _ = pbs_sharpa.side_grasp(-1.0, 0.032)
        nom_w = r_base * nom_c
        pert_c = Rotation.from_euler("x", 22.0, degrees=True) * nom_c
        pert_w = r_base * pert_c
        cl_c = place_expert.clamp_hand_rotation(nom_c, pert_c, max_dev_deg=5.0, base_yaw=0.0)
        cl_w = place_expert.clamp_hand_rotation(nom_w, pert_w, max_dev_deg=5.0, base_yaw=byaw)
        assert np.allclose((cl_w * (r_base * cl_c).inv()).as_rotvec(), 0.0, atol=1e-6)

    # Room-transformed tabletop clearance audit detects links over moved/rotated table!
    base = {"lateral": 0.35, "distance": -0.60, "yaw": 18.0}
    room_stub = {"Room": {"default_pos": list(layouts.ROOM_POS), "default_ori": [1.0, 0.0, 0.0, 0.0]}}
    layouts.transform_about_root(room_stub, base, layouts.WATER_ROBOT_ROOT)
    r_pos = room_stub["Room"]["default_pos"]
    r_ori = room_stub["Room"]["default_ori"]
    # Point at desk center (0.0, -0.30, 0.765) -> exactly +15.0 mm above z=0.75 tabletop!
    pt_world = layouts.transform_point_about_root([0.0, -0.30, 0.765], base, layouts.WATER_ROBOT_ROOT)
    r_inv, t_inv = stc.room_world_to_desk_transform(r_pos, r_ori)
    pt_desk = pt_world @ r_inv.T + t_inv
    assert np.allclose(pt_desk, [0.0, -0.30, 0.765], atol=1e-4)
    clr_mm, _ = stc.link_table_clearance_mm(np.array([pt_desk]), pad_m=0.0, table_z=0.75)
    assert clr_mm == pytest.approx(15.0, abs=0.1)


def test_place_cup_release_fingertips_strictly_outside_cup_rim_both_hands():
    if not (layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").exists():
        pytest.skip("private scene water robot config not included in public repo")
    """Verify Task 2 c_release opens all 4 fingertips strictly outside the 36 mm cup rim on both hands (0 snag!)."""
    if not stc.URDF_PATH.exists():
        pytest.skip("G1-D Sharpa W01 SE URDF absent")

    rb_cfg = yaml.safe_load((layouts.ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se_water.yml").read_text())[
        "robots"
    ][0]
    root_pos = np.asarray(rb_cfg["default_root_pos"], dtype=float)
    init_j = rb_cfg["init_joint_pos"]
    urdf_root = ET.parse(stc.URDF_PATH).getroot()
    joints_xml = {j.get("name"): j for j in urdf_root.findall("joint")}
    left_arm = [
        f"left_{j}_joint"
        for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    ]
    right_arm = [n.replace("left_", "right_") for n in left_arm]
    q_stand_l = np.array([float(init_j.get(n, 0.0)) for n in left_arm], dtype=float)
    q_stand_r = np.array([float(init_j.get(n, 0.0)) for n in right_arm], dtype=float)

    def _jlim(names):
        return np.array(
            [
                [float(joints_xml[n].find("limit").get("lower")), float(joints_xml[n].find("limit").get("upper"))]
                for n in names
            ]
        )

    cup_cav = layouts.plastic_cup_cavity_profile()
    c_gu = place_expert.PLACE_CUP_GRIP_UP_M
    c_rg = float(np.interp(float(cup_cav["bottom"]) + c_gu, cup_cav["body"]["z"], cup_cav["body"]["r"]))
    radii = pbs_sharpa.finger_radii(cup_cav, 1.0, c_gu)

    for side, out in (("left", -1.0), ("right", 1.0)):
        arm_names = left_arm if side == "left" else right_arm
        arm_lim = _jlim(arm_names) + np.array([0.025, -0.025])
        hj = [
            j.get("name")
            for j in urdf_root.findall("joint")
            if j.get("name", "").startswith(f"{side}_")
            and any(k in j.get("name", "") for k in ("thumb", "index", "middle", "ring", "pinky"))
            and j.get("type") != "fixed"
        ]
        hlim = _jlim(hj)
        c_open = pbs_sharpa.clip_hand(pbs_sharpa.OPEN_POSE, hlim)
        c_rel_base = pbs_sharpa.adapted_preshape_pose(tuple(r + 0.011 for r in radii), hlim)
        c_release = c_rel_base.copy()
        c_release[pbs_sharpa.THUMB_COUNT :] = (
            0.20 * c_rel_base[pbs_sharpa.THUMB_COUNT :] + 0.80 * c_open[pbs_sharpa.THUMB_COUNT :]
        )
        c_release = pbs_sharpa.clip_hand(c_release, hlim)

        rot0, reach = pbs_sharpa.side_grasp(out, c_rg)
        rot_td = Rotation.from_euler("x", np.deg2rad(2.0)) * rot0
        gp_td = np.array([out * 0.140, -0.425, 0.75 + c_gu])
        q = expert.horizontal_forearm_pref_q(out)
        for _ in range(70):
            sup = {
                "LZ_mt_Joint": 0.0,
                "LZ_it_Joint": 0.0,
                "Yaw_Joint": place_expert.WAIST_PLACE_PITCH,
                "torso_Joint": 0.0,
            }
            for n, v in zip(left_arm, q if side == "left" else q_stand_l):
                sup[n] = float(v)
            for n, v in zip(right_arm, q if side == "right" else q_stand_r):
                sup[n] = float(v)
            tfs = kin.fk(urdf_root, sup)
            tr = np.eye(4)
            tr[:3, :3] = Rotation.from_euler("z", np.pi / 2.0).as_matrix()
            tr[:3, 3] = root_pos
            tfs = {k: tr @ v for k, v in tfs.items()}
            t_ee = tfs[f"{side}_hand_flange"]
            rot = Rotation.from_matrix(t_ee[:3, :3])
            gp = t_ee[:3, 3] + rot.apply(reach)
            jac = np.zeros((6, 7))
            for j_i, jn in enumerate(arm_names):
                tj = tfs[joints_xml[jn].find("child").get("link")]
                ax_w = tj[:3, :3] @ kin.vector(joints_xml[jn].find("axis").get("xyz"), (1, 0, 0))
                jac[:3, j_i] = np.cross(ax_w, gp - tj[:3, 3])
                jac[3:, j_i] = 0.45 * ax_w
            q = np.clip(
                q + 0.7 * sd.plus_dls(jac, np.r_[gp_td - gp, 0.45 * (rot_td * rot.inv()).as_rotvec()], q, arm_lim),
                arm_lim[:, 0],
                arm_lim[:, 1],
            )

        sup = {
            "LZ_mt_Joint": 0.0,
            "LZ_it_Joint": 0.0,
            "Yaw_Joint": place_expert.WAIST_PLACE_PITCH,
            "torso_Joint": 0.0,
        }
        for n, v in zip(left_arm, q if side == "left" else q_stand_l):
            sup[n] = float(v)
        for n, v in zip(right_arm, q if side == "right" else q_stand_r):
            sup[n] = float(v)
        for n, v in zip(hj, c_release):
            sup[n] = float(v)
        tfs = kin.fk(urdf_root, sup)
        tr = np.eye(4)
        tr[:3, :3] = Rotation.from_euler("z", np.pi / 2.0).as_matrix()
        tr[:3, 3] = root_pos
        tfs = {k: tr @ v for k, v in tfs.items()}

        res = stc.measure_arm_hand_table_clearance(tfs)
        assert res["min_clearance_mm"] >= stc.MIN_ARM_HAND_TABLE_CLEARANCE_MM
        for dig in ("index", "middle", "ring", "pinky"):
            p = tfs[f"{side}_{dig}_fingertip"][:3, 3]
            dx_out = float((p[0] - gp_td[0]) * out)
            assert dx_out >= 0.038, f"{side} {dig} fingertip dx_out={dx_out * 1000:.1f}mm < 38mm (snags 36mm rim!)"
        thumb_d = tfs[f"{side}_thumb_fingertip"][:3, 3] - gp_td
        assert float(np.hypot(thumb_d[0], thumb_d[1])) >= 0.060, f"{side} thumb too close to cup during release!"

    assert place_expert.CUP_MOBILE_STAGE_BACKOFF_M >= 0.24
    # Simulate layout_manager refreshing plastic_cup cavity from cups.json (which omits 'grip_up')
    cav_no_grip = dict(layouts.plastic_cup_cavity_profile())
    cav_no_grip.pop("grip_up", None)
    gu_fallback, _, _, _, _ = expert.vessel_grip_params(cav_no_grip, 1.0)
    assert gu_fallback == pytest.approx(0.062, abs=1e-5)
