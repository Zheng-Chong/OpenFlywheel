"""CPU unit tests for `g1d_pick_pyramid_bottle` (silver-capped full water bottle, 1+2+3 pyramid layout,
full 5-axis + mobile whole-body layout generation, live robot-frame alignment, CPU-FK top-cap grasp neighbor
clearances, dexhand_policy compliance, HDF5-safe privileged arrays, and strict zero-disturbance audit)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from scripts.datagen import dexhand_policy, early_abort, needed_assets, pour_beans_plus_layouts as plus
from scripts.datagen.plugins import g1d_pick_pyramid_bottle_sharpa as plugin
from scripts.dexhands import (
    hand_registry as hr,
    kinematics as kin,
    pour_beans_sharpa as pbs_beans,
    pyramid_bottle_layouts as pbl,
    pyramid_bottle_sharpa as pbs_pyr,
)
from scripts.objects import plastic_bottle_shape as pbs

ROOT = Path(__file__).resolve().parents[2]


def test_silver_capped_bottle_profile_and_dimensions():
    assert abs(pbs.H - 0.227) < 1e-6
    assert abs(pbs.H_CAPPED - 0.230) < 1e-6
    assert abs(2.0 * pbs.R - 0.0647) < 1e-5
    assert abs(2.0 * pbs.CAP_R - 0.0334) < 1e-5
    assert pbs.CAP_Z0 > pbs.Z_RING1
    assert pbs.FULL_WATER_Z < pbs.Z_NECK
    assert pbs.FULL_MASS_KG >= 0.50

    cav = pbs.bottle_cavity_profile(with_cap=True)
    assert "cap" in cav
    assert cav["cap"]["z1_above_bottom"] == pytest.approx(pbs.H_CAPPED, abs=1e-5)
    assert cav["top"] - cav["bottom"] == pytest.approx(pbs.H_CAPPED, abs=1e-4)
    assert pbs.outer_radius(pbs.CAP_CENTER_Z, with_cap=True) == pytest.approx(pbs.CAP_R, abs=1e-6)
    assert pbs.outer_radius(pbs.Z_NECK - 0.0001, with_cap=True) < pbs.CAP_R  # neck undercut exists


def test_pyramid_1_2_3_layout_geometry(tmp_path: Path):
    out_dir = pbl.generate_seed(tmp_path, seed=8300, count=6)
    seen_targets = []
    for lid in range(6):
        data = json.loads((out_dir / f"g1d_pick_pyramid_bottle_{lid}.json").read_text(encoding="utf-8"))
        entries = data["Rigid"]["plastic_bottle_silver_cap"]
        assert len(entries) == 6
        labels = [e["label"] for e in entries]
        assert labels.count("target_bottle") == 1
        assert sorted(labels) == ["bottle_1", "bottle_2", "bottle_3", "bottle_4", "bottle_5", "target_bottle"]
        seen_targets.append(data["Generalization"]["target_slot"])

        # Verify 1+2+3 row structure by grouping y coordinates
        ys = sorted(round(e["default_pos"][1], 4) for e in entries)
        unique_rows = []
        for y in ys:
            if not unique_rows or abs(y - unique_rows[-1][0]) > 0.01:
                unique_rows.append([y])
            else:
                unique_rows[-1].append(y)
        assert [len(r) for r in unique_rows] == [1, 2, 3], f"Expected 1+2+3 rows, got {[len(r) for r in unique_rows]}"

        # Verify zero body overlap and generous cap-to-cap gap
        pts = np.array([e["default_pos"][:2] for e in entries])
        for i in range(6):
            for j in range(i + 1, 6):
                d = float(np.linalg.norm(pts[i] - pts[j]))
                assert d >= pbl.DEFAULT_PITCH - 1e-4
                assert d - 2.0 * pbs.R > 0.014  # > 14 mm body air gap
                assert d - 2.0 * pbs.CAP_R > 0.044  # > 44 mm cap air gap
    assert sorted(seen_targets) == [0, 1, 2, 3, 4, 5]


def test_five_axis_mobile_layouts_all_axes_and_randomized_stop_zone(tmp_path: Path):
    if not (ROOT / "env_cfg/g1d_shenzhen_lab_sharpa_w01_se_pyramid_mobile_wb.yml").exists():
        pytest.skip("private scene pyramid config not included in public repo")
    """Verify full 5-axis + mobile-base layout generator produces valid, diverse, non-fixed-stop layouts."""
    gen = pbl.FiveAxisGenerator(tmp_path, round_="test-mob-5axis", wholebody=True, mobile_base=True)
    unit_dir = gen.write_unit(4320, 0, per=50)
    files = sorted(unit_dir.glob("g1d_pick_pyramid_bottle_*.json"))
    assert len(files) == 50

    stop_xs, stop_ys, stop_yaws, start_ys = [], [], [], []
    table_zs, init_lifts, init_pitches = [], [], []
    pitches, pyaws, seen_slots = [], [], set()
    has_mat, has_light, has_cam, has_img = 0, 0, 0, 0

    for fp in files:
        doc = json.loads(fp.read_text(encoding="utf-8"))
        g = doc["Generalization"]
        mb = g["mobile_base"]
        wb = g["wholebody"]

        entries = doc["Rigid"]["plastic_bottle_silver_cap"]
        assert len(entries) == 6
        seen_slots.add(g["target_slot"])
        pitches.append(g["pitch_m"])
        pyaws.append(g["pyramid_yaw_deg"])

        # Pairwise spacing invariant after rotation + jitter + plus.transform
        pts = np.array([e["default_pos"][:2] for e in entries])
        for i in range(6):
            for j in range(i + 1, 6):
                assert float(np.linalg.norm(pts[i] - pts[j])) >= 0.079

        # Whole-body posture diversity
        table_zs.append(wb["table_top_z"])
        init_lifts.append(wb["init_lift"])
        init_pitches.append(wb["init_waist_pitch"])
        ijp = doc["Robot"]["init_joint_pos"]
        assert ijp["LZ_mt_Joint"] == pytest.approx(wb["init_lift"] / 2.0, abs=1e-4)
        assert ijp["LZ_it_Joint"] == pytest.approx(wb["init_lift"] / 2.0, abs=1e-4)
        assert ijp["Yaw_Joint"] == pytest.approx(wb["init_waist_pitch"], abs=1e-4)

        # Scene appearance & camera DR
        if doc["Room"].get("appearance"):
            has_mat += 1
        if doc.get("Light"):
            has_light += 1
        if doc.get("Camera"):
            has_cam += 1
        if doc.get("Imaging"):
            has_img += 1

        # Mobile base: exact round-trip transform consistency (robot at stop_base reaches stop_desk!)
        sx, sy, syaw_deg = mb["start_desk"]
        tx, ty, tyaw_deg = mb["stop_desk"]
        bx, by, byaw = mb["stop_base"]
        stop_xs.append(tx)
        stop_ys.append(ty)
        stop_yaws.append(tyaw_deg)
        start_ys.append(sy)
        assert sy <= -0.25

        # Moving robot from [0, -0.73] by (bx, by, byaw) in world (+bx=+Y, +by=-X) puts target at exact local pos
        base_stop_w = np.array([plus.ROBOT_ROOT[0] - by, plus.ROBOT_ROOT[1] + bx], dtype=float)
        tgt_w = np.array(next(e for e in entries if e["label"] == "target_bottle")["default_pos"][:2], dtype=float)
        right_w, fwd_w = pbs_pyr.robot_frame_axes(byaw)
        loc_x = float(np.dot(tgt_w - base_stop_w, right_w[:2]))
        loc_fwd = float(np.dot(tgt_w - base_stop_w, fwd_w[:2]))

        # Compare against direct desk-frame relative position at stop_desk
        tdx, tdy = g["target_xy_desk"][0] - tx, g["target_xy_desk"][1] - (plus.ROBOT_ROOT[1] + ty)
        c, s = math.cos(math.radians(tyaw_deg)), math.sin(math.radians(tyaw_deg))
        exp_loc_x = c * tdx + s * tdy
        exp_loc_fwd = -s * tdx + c * tdy
        assert loc_x == pytest.approx(exp_loc_x, abs=2e-3)
        assert loc_fwd == pytest.approx(exp_loc_fwd, abs=2e-3)
        assert abs(loc_x) <= 0.19
        assert 0.30 <= loc_fwd <= 0.54

    assert seen_slots == {0, 1, 2, 3, 4, 5}
    assert max(stop_xs) - min(stop_xs) > 0.15
    assert max(stop_ys) - min(stop_ys) > 0.05
    assert max(stop_yaws) - min(stop_yaws) > 10.0
    assert max(table_zs) - min(table_zs) > 0.12
    assert max(init_lifts) - min(init_lifts) > 0.20
    assert max(init_pitches) - min(init_pitches) > 0.12
    assert max(pitches) - min(pitches) > 0.005
    assert max(pyaws) - min(pyaws) > 15.0
    assert has_mat > 30 and has_light == 50 and has_cam == 50 and has_img == 50

    # Verify needed_assets includes silver-capped bottle + room + robots and ZERO Sand3D
    paths = sorted(
        set(
            needed_assets.needed(
                env_cfg="g1d_shenzhen_lab_sharpa_w01_se_pyramid_mobile_wb",
                task="g1d_pick_pyramid_bottle",
                layouts=[unit_dir],
            )
        )
    )
    assert any("plastic_bottle_silver_cap/00000" in p for p in paths)
    assert "Assets/Room/real_scene5" in paths
    assert "Assets/Robots" in paths
    assert not any("sand3d" in p.lower() for p in paths)


def test_mobile_frame_alignment_and_adaptive_lifts():
    """Verify grasp rotations, handover point, and adaptive lifts transform consistently with base_yaw & table_z."""
    for base_yaw_deg in (-30.0, 0.0, 18.5, 45.0):
        byaw = math.radians(base_yaw_deg)
        r_base = Rotation.from_euler("z", byaw)
        rot0, reach0 = pbs_pyr.top_cap_grasp(+1.0, base_yaw=0.0)
        rot_y, reach_y = pbs_pyr.top_cap_grasp(+1.0, base_yaw=byaw)
        assert np.allclose(reach0, reach_y)
        assert np.allclose(rot_y.as_matrix(), (r_base * rot0).as_matrix(), atol=1e-6)

        brot0, breach0, pin0 = pbs_pyr.body_side_grasp(-1.0, pbs.R, base_yaw=0.0)
        brot_y, breach_y, pin_y = pbs_pyr.body_side_grasp(-1.0, pbs.R, base_yaw=byaw)
        assert np.allclose(breach0, breach_y)
        assert np.allclose(brot_y.as_matrix(), (r_base * brot0).as_matrix(), atol=1e-6)
        assert np.allclose(pin_y, r_base.apply(pin0), atol=1e-6)

        # Handover point at base=[0, -0.84], yaw=0 must equal legacy [pick_out*0.015, -0.455, z]
        ho = pbs_pyr.compute_handover_cap_point(np.array([0.0, -0.84]), 0.0, +1.0, 1.20)
        assert ho == pytest.approx([pbs_pyr.HANDOVER_X_OFFSET, pbs_pyr.HANDOVER_Y, 1.20], abs=1e-6)

        # Rotated handover point must maintain exact torso-relative distance
        base_xy = np.array([0.25, -0.78])
        ho_r = pbs_pyr.compute_handover_cap_point(base_xy, byaw, -1.0, 1.15)
        right_w, fwd_w = pbs_pyr.robot_frame_axes(byaw)
        assert float(np.dot(ho_r[:2] - base_xy, right_w[:2])) == pytest.approx(-pbs_pyr.HANDOVER_X_OFFSET, abs=1e-6)
        assert float(np.dot(ho_r[:2] - base_xy, fwd_w[:2])) == pytest.approx(pbs_pyr.HANDOVER_FWD, abs=1e-6)

    for tz in (0.66, 0.75, 0.86):
        lg, le = pbs_pyr.compute_adaptive_lifts(tz)
        assert 0.005 <= lg < le <= 0.415
        assert le - lg == pytest.approx(pbs_pyr.LIFT_EXTRACT - pbs_pyr.LIFT_GRASP, abs=1e-6)


def test_top_cap_tripod_fk_and_neighbor_clearances():
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    root = ET.parse(robot_dir / "robot.urdf").getroot()
    spec = hr.SHARPA_WAVE_SPEC
    joints = contract["hands"]["right"]["joints"]

    def eval_pose(q22):
        tf = kin.fk(root, {j: float(v) for j, v in zip(joints, q22)})
        t_f = np.linalg.inv(tf["right_hand_flange"])
        pads = {}
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            t_loc = t_f @ tf[f"right_{f}_elastomer"]
            pad_loc = np.array(spec.thumb_pad_local if f == "thumb" else spec.finger_pad_local)
            pads[f] = (t_loc @ np.r_[pad_loc, 1.0])[:3]
        return pads, t_f, tf

    pads_open, _, _ = eval_pose(pbs_pyr.CAP_OPEN_POSE)
    pads_closed, _, _ = eval_pose(pbs_pyr.CAP_CLOSED_POSE)
    pads_hold, _, _ = eval_pose(pbs_pyr.CAP_HOLD_POSE)

    span_open = float(0.5 * (pads_open["index"][2] + pads_open["middle"][2]) - pads_open["thumb"][2])
    span_closed = float(0.5 * (pads_closed["index"][2] + pads_closed["middle"][2]) - pads_closed["thumb"][2])
    span_hold = float(0.5 * (pads_hold["index"][2] + pads_hold["middle"][2]) - pads_hold["thumb"][2])
    assert span_open > 0.045, f"CAP_OPEN span too tight: {span_open * 1000:.1f} mm"
    assert span_closed < 2.0 * pbs.CAP_R - 0.008, f"CAP_CLOSED lacks preload: {span_closed * 1000:.1f} mm"
    assert span_hold < span_closed

    ctr_open = 0.5 * (pads_open["thumb"] + 0.5 * (pads_open["index"] + pads_open["middle"]))
    ctr_closed = 0.5 * (pads_closed["thumb"] + 0.5 * (pads_closed["index"] + pads_closed["middle"]))
    assert float(np.linalg.norm(ctr_open - ctr_closed)) < 0.006, "Pinch center shifts > 6 mm on closure!"

    nbrs = [
        (pbl.DEFAULT_PITCH * np.cos(a), pbl.DEFAULT_PITCH * np.sin(a))
        for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ]
    cap_z_w = pbl.TABLE_HEIGHT + pbs_pyr.CAP_GRIP_Z_ABOVE_BOTTOM

    for side, out_sign in (("right", +1.0), ("left", -1.0)):
        side_joints = contract["hands"][side]["joints"]
        rot_cap, reach_cap = pbs_pyr.top_cap_grasp(out_sign)
        r_fw = rot_cap.as_matrix()
        p_flange_w = np.array([0.0, 0.0, cap_z_w]) - r_fw @ reach_cap
        for name, q22, min_req in (
            ("open", pbs_pyr.CAP_OPEN_POSE, 0.004),
            ("closed", pbs_pyr.CAP_CLOSED_POSE, 0.015 if side == "right" else 0.014),
        ):
            tf_s = kin.fk(root, {j: float(v) for j, v in zip(side_joints, q22)})
            t_f_s = np.linalg.inv(tf_s[f"{side}_hand_flange"])
            min_clr = 1e9
            for cap_s in spec.capsules:
                lname = f"{side}_{cap_s.link_suffix}"
                if lname not in tf_s:
                    continue
                t_loc = t_f_s @ tf_s[lname]
                for pt_loc in (cap_s.p0, cap_s.p1):
                    pw = p_flange_w + r_fw @ (t_loc @ np.r_[pt_loc, 1.0])[:3]
                    for nx, ny in nbrs:
                        dz_above = max(0.0, float(pw[2] - (pbl.TABLE_HEIGHT + pbs.H_CAPPED)))
                        r_nbr = pbs.outer_radius(float(pw[2] - pbl.TABLE_HEIGHT), with_cap=True)
                        d_xy = max(0.0, float(np.hypot(pw[0] - nx, pw[1] - ny) - r_nbr))
                        min_clr = min(min_clr, float(np.hypot(d_xy, dz_above) - cap_s.radius))
            assert min_clr >= min_req, f"Capsule neighbor clearance ({side}, {name}) too small: {min_clr * 1000:.1f} mm"


def test_body_side_grasp_preshape_clearance_and_balance():
    """Verify BOTH left and right hands clear the 64.7 mm bottle in preshape sweep and close with balanced hold."""
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    root = ET.parse(robot_dir / "robot.urdf").getroot()
    spec = hr.SHARPA_WAVE_SPEC
    r_body = float(pbs.R)
    cav = pbs.bottle_cavity_profile(with_cap=True)
    b_radii = pbs_beans.finger_radii(cav, 1.0, pbs_pyr.BODY_GRIP_UP)
    b_pre = pbs_beans.adapted_preshape_pose(b_radii)
    b_hold = pbs_beans.adapted_closed_pose(b_radii, **pbs_pyr.BODY_HOLD_EXTRA)

    for side, out_sign in (("left", -1.0), ("right", +1.0)):
        joints = contract["hands"][side]["joints"]
        rot_b, reach_b, palm_in = pbs_pyr.body_side_grasp(out_sign, r_body)
        r_fw = rot_b.as_matrix()
        axis_in_w = pbs_pyr.PALM_APPROACH_RELIEF * palm_in

        tf_pre = kin.fk(root, {j: float(v) for j, v in zip(joints, b_pre)})
        t_f_pre = np.linalg.inv(tf_pre[f"{side}_hand_flange"])
        min_clr = 1e9
        for s in np.linspace(0.0, pbs_pyr.BODY_SLIDE_CLEAR, 10):
            for cap_s in spec.capsules:
                lname = f"{side}_{cap_s.link_suffix}"
                if lname not in tf_pre:
                    continue
                t_loc = t_f_pre @ tf_pre[lname]
                p0 = r_fw @ ((t_loc @ np.r_[cap_s.p0, 1.0])[:3] - reach_b) - axis_in_w - s * palm_in
                p1 = r_fw @ ((t_loc @ np.r_[cap_s.p1, 1.0])[:3] - reach_b) - axis_in_w - s * palm_in
                for t in np.linspace(0.0, 1.0, 5):
                    pw = (1.0 - t) * p0 + t * p1
                    z_bot = pbs_pyr.BODY_GRIP_UP + float(pw[2])
                    rb_z = pbs.outer_radius(z_bot, with_cap=True) if 0.0 <= z_bot <= pbs.H_CAPPED else 0.0
                    if rb_z <= 0.0:
                        continue
                    min_clr = min(min_clr, float(np.hypot(pw[0], pw[1]) - rb_z - cap_s.radius))
        assert min_clr >= 0.006, f"{side} body preshape corridor clearance too small: {min_clr * 1000:.1f} mm"

        tf_hold = kin.fk(root, {j: float(v) for j, v in zip(joints, b_hold)})
        t_f_hold = np.linalg.inv(tf_hold[f"{side}_hand_flange"])
        z_couple = 0.0
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            t_loc = t_f_hold @ tf_hold[f"{side}_{f}_elastomer"]
            pad_loc = np.array(spec.thumb_pad_local if f == "thumb" else spec.finger_pad_local)
            pw = r_fw @ ((t_loc @ np.r_[pad_loc, 1.0])[:3] - reach_b) - axis_in_w
            rad = float(np.hypot(pw[0], pw[1]))
            pen_mm = max(0.0, r_body - rad) * 1000.0
            assert pen_mm >= 8.5, f"{side} {f} hold preload too weak: {pen_mm:.1f} mm"
            dp = -pw[:2] / max(rad, 1e-6)
            z_couple += float(pw[2] * 1000.0) * float(np.dot(dp, palm_in[:2])) * pen_mm
        assert abs(z_couple) < 120.0, f"{side} body hold Z-couple too large: {z_couple:+.1f} mm^2"


def test_dexhand_policy_and_mobile_env_cfg():
    if not (ROOT / "env_cfg/g1d_shenzhen_lab_sharpa_w01_se_pyramid_mobile_wb.yml").exists():
        pytest.skip("private scene pyramid config not included in public repo")
    mob_doc = yaml.safe_load((ROOT / "env_cfg/g1d_shenzhen_lab_sharpa_w01_se_pyramid_mobile_wb.yml").read_text())
    assert mob_doc["config_name"] == "g1d_shenzhen_lab"
    assert mob_doc["observation"]["robot"]["body_states"] is True
    assert mob_doc["observation"]["robot"]["mobile_base_states"] is True
    assert mob_doc["observation"]["vision"]["cameras"] == ["cam_head", "cam_head_right"]

    for env_cfg in (
        "g1d_shenzhen_lab_sharpa_w01_se_pyramid_mobile_wb",
        "g1d_shenzhen_lab_sharpa_w01_se_pyramid_wb",
    ):
        dec = dexhand_policy.evaluate(
            task="g1d_pick_pyramid_bottle",
            plugin="g1d_pick_pyramid_bottle_sharpa",
            env_cfg=env_cfg,
        )
        assert dec.ok and dec.hand == "sharpa_wave" and dec.status == "optimized"


def test_audit_accepts_clean_and_rejects_disturbed_neighbor():
    # Scalar summary mode
    good = {
        "frames": 420,
        "final_phase": "done",
        "release_cap_after_body_grasp": True,
        "target_dz_end": 0.245,
        "target_tilt_end_deg": 4.2,
        "max_other_xy_m": 0.0008,
        "max_other_z_m": 0.0004,
        "max_other_tilt_deg": 0.3,
        "post_release_drop_m": 0.004,
        "body_hand_peak_force_n": 3.5,
        "waist_yaw_max_abs_deg": 1.1,
        "min_arm_hand_table_clearance_mm": 29.5,
    }
    res = plugin.audit(good)
    assert res["accepted"] is True
    assert res["max_other_xy_mm"] == pytest.approx(0.8, abs=1e-2)
    assert res["min_arm_hand_table_clearance_mm"] == pytest.approx(29.5, abs=1e-2)

    for bad, msg in (
        (dict(good, min_arm_hand_table_clearance_mm=5.2), "arm/hand too close to tabletop"),
        (dict(good, max_other_xy_m=0.012), "neighbor bottle moved horizontally"),
        (dict(good, max_other_tilt_deg=5.0), "neighbor bottle tilted"),
        (dict(good, post_release_drop_m=0.05), "sagged after cap release"),
    ):
        with pytest.raises(AssertionError, match=msg):
            plugin.audit(bad)

    # HDF5 per-frame array mode (as invoked by `audit.py`)
    n = 120
    priv_arr = {
        "object_poses": np.zeros((n, 6, 7), dtype=np.float32),
        "target_dz": np.linspace(0.0, 0.25, n, dtype=np.float32),
        "target_tilt": np.full(n, 3.0, dtype=np.float32),
        "max_other_xy": np.full(n, 0.001, dtype=np.float32),
        "max_other_z": np.full(n, 0.0005, dtype=np.float32),
        "max_other_tilt": np.full(n, 0.4, dtype=np.float32),
        "table_clearance_mm": np.full(n, 35.0, dtype=np.float32),
    }
    priv_arr["target_dz"][-plugin.HOLD :] = 0.24
    qual = {
        "task": "g1d_pick_pyramid_bottle",
        "frames": n,
        "final_phase": "done",
        "release_cap_after_body_grasp": True,
        "post_release_drop_m": 0.005,
    }
    res_arr = plugin.audit(priv_arr, qual)
    assert res_arr["accepted"] is True
    assert res_arr["frames_checked"] == plugin.HOLD

    bad_arr = dict(priv_arr, max_other_xy=np.full(n, 0.009, dtype=np.float32))
    with pytest.raises(AssertionError, match="neighbor bottle moved horizontally"):
        plugin.audit(bad_arr, qual)


def test_episode_maps_both_arm_robots_and_hdf5_safe_privileged(monkeypatch):
    """Verify `Episode.step()` returns bool cleanly (replay-safe) and `privileged()` is strictly HDF5-numeric."""

    class _FakeRobot:
        def __init__(self, arm_name: str, is_body: bool = False):
            self.type = "target"
            self.arm_name = arm_name
            if is_body:
                self.body_dims = 3

    class _FakeRM:
        def __init__(self):
            self.robot_list = [_FakeRobot("left_arm", is_body=True), _FakeRobot("right_arm")]

        def process_name(self, name: str) -> str:
            return f"{name}_joint_state"

        def get_body_state(self, rb, env_idx_list=None):
            return {0: {"waist_joint_state": [0.01, 0.08], "lift_joint_state": [0.15]}}

    z_tgt = {"z": 0.865}

    class _FakeLM:
        def get_instance_pose(self, env_idx: int, label: str):
            z = z_tgt["z"] if label == "target_bottle" else 0.865
            return np.array([0.0, -0.45, z]), np.array([1.0, 0.0, 0.0, 0.0])

    class _FakeSM:
        layout_manager = _FakeLM()
        config = {
            "env0": {
                "Rigid": {
                    "plastic_bottle_silver_cap": [
                        {"label": "target_bottle"},
                        {"label": "bottle_1"},
                    ]
                }
            }
        }

    class _FakeEnv:
        scene_manager = _FakeSM()
        robot_manager = _FakeRM()

    env = _FakeEnv()
    ep = plugin.Episode(env)
    assert ep.reject is None
    assert set(ep.robots_by_arm.keys()) == {"left", "right"}
    ep.state["pick_arm_key"] = "right_arm_joint_state"
    ep.state["body_arm_key"] = "left_arm_joint_state"
    ep.state["phase"] = "body_hold_verify"

    def _fake_forces(_env, rb):
        if rb.arm_name == "left_arm":
            return np.array([14.2, 8.5, 9.1, 7.3, 6.2])
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0])

    monkeypatch.setattr(plugin.xas, "read_fingertip_forces", _fake_forces)
    # Not lifted yet -> step() must return False
    assert ep.step() is False
    # Lifted cleanly -> step() must return True (works identically in open-loop replay!)
    z_tgt["z"] = 1.12
    assert ep.step() is True

    priv = ep.privileged()
    for k, arr in priv.items():
        assert isinstance(arr, np.ndarray), f"privileged[{k!r}] must be ndarray for HDF5"
        assert arr.dtype.kind in ("f", "i", "u", "b"), f"privileged[{k!r}] non-numeric dtype {arr.dtype}"
    assert priv["object_poses"].shape == (2, 2, 7)

    summ = ep.summary()
    reserved = {
        "accepted",
        "frames",
        "replayed_frames",
        "stable_frames",
        "task_success",
        "cameras",
        "state_keys",
        "state_dims",
        "action_keys",
        "action_dims",
        "joint_names",
        "joint_limits",
        "motion",
        "trajectory_written",
        "max_state_deviation",
    }
    assert reserved.isdisjoint(summ.keys()), f"summary() collides with collect/replay keys: {reserved & set(summ)}"
    assert summ["body_hand_peak_force_n"] == pytest.approx(14.2, abs=1e-4)
    assert "waist_yaw_p2p_deg" in summ
    assert "waist_pitch_osc_deg" in summ
    assert "lift_total_travel_m" in summ
    assert "phase_waist_yaw_p2p_deg" in summ


def test_torso_stability_profile_and_scurve_invariants():
    """Verify C2 S-curve smoothness, single monotonic lift height, constant waist pitch, and gentle speed caps."""
    us = np.linspace(0.0, 1.0, 201)
    vals = np.array([pbs_pyr.scurve(u, ramp=0.25) for u in us])
    assert vals[0] == pytest.approx(0.0, abs=1e-12)
    assert vals[-1] == pytest.approx(1.0, abs=1e-12)
    du = np.diff(vals) / np.diff(us)
    assert float(np.min(du)) >= -1e-9
    assert float(du[0]) < 1e-3 and float(du[-1]) < 1e-3
    assert float(np.max(du)) == pytest.approx(1.0 / 0.75, rel=0.02)

    assert pbs_pyr.LIFT_EXTRACT == pytest.approx(pbs_pyr.LIFT_HANDOVER, abs=1e-6)
    assert pbs_pyr.LIFT_EXTRACT <= 0.285
    assert -0.040 <= pbs_pyr.WAIST_HANDOVER_PITCH <= pbs_pyr.WAIST_LIFT_PITCH <= pbs_pyr.WAIST_CARRY_PITCH <= 0.04
    assert -0.040 <= pbs_pyr.WAIST_CARRY_PITCH <= pbs_pyr.WAIST_GRASP_PITCH <= 0.04
    assert pbs_pyr.ARM_VMAX_EMPTY <= 0.85
    assert pbs_pyr.ARM_VMAX_LOADED <= 0.80
    assert pbs_pyr.WAIST_SMOOTH_VMAX <= 0.20
    assert pbs_pyr.LIFT_SMOOTH_VMAX <= 0.072

    l_hov, r_hov = pbs_pyr.cap_hover_seed_q(-1.0), pbs_pyr.cap_hover_seed_q(+1.0)
    assert l_hov[0] == pytest.approx(r_hov[0]) and l_hov[1] == pytest.approx(-r_hov[1])
    l_bdy, r_bdy = pbs_pyr.body_ready_q(-1.0), pbs_pyr.body_ready_q(+1.0)
    assert l_bdy[0] == pytest.approx(r_bdy[0]) and l_bdy[1] == pytest.approx(-r_bdy[1])


def test_episode_body_telemetry_and_rotated_desk_clearance():
    """Verify `Episode.summary()` body telemetry and desk-frame tabletop clearance under rotated mobile room."""

    class _FakeRobot:
        def __init__(self, arm_name: str, is_body: bool = False):
            self.type = "target"
            self.arm_name = arm_name
            if is_body:
                self.body_dims = 3

    states = [
        (np.array([0.0, 0.01]), np.array([0.08]), "pre_shape"),
        (np.array([np.deg2rad(0.4), np.deg2rad(1.5)]), np.array([0.10]), "approach"),
        (np.array([np.deg2rad(-0.2), np.deg2rad(2.0)]), np.array([0.20]), "vertical_lift"),
        (np.array([np.deg2rad(0.1), np.deg2rad(1.6)]), np.array([0.27]), "body_grasp"),
    ]
    idx = {"k": 0}

    # Rotate room by +20 deg around Z and shift by (+0.30, +0.50); place body 0 directly over rotated tabletop!
    r_room = Rotation.from_euler("z", math.radians(20.0))
    room_pos = np.array([0.30, 0.20, 0.0], dtype=float)
    q_xyzw = r_room.as_quat()
    room_ori = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    over_desk_world = room_pos + r_room.apply(np.array([0.10, -0.40, 0.80]) - plugin.ROOM_POS_CANONICAL)
    behind_desk_world = room_pos + r_room.apply(np.array([0.10, -0.95, 0.60]) - plugin.ROOM_POS_CANONICAL)

    class _FakeArtData:
        body_link_pose_w = np.array(
            [
                [
                    [*over_desk_world.tolist(), 1.0, 0.0, 0.0, 0.0],
                    [*behind_desk_world.tolist(), 1.0, 0.0, 0.0, 0.0],
                ]
            ],
            dtype=float,
        )

    class _FakeArt:
        body_names = ["right_hand_flange", "left_hand_flange"]
        data = _FakeArtData()

    class _FakeRM:
        def __init__(self):
            self.robot_list = [_FakeRobot("left_arm", is_body=True), _FakeRobot("right_arm")]
            self.robot_key = [_FakeArt(), _FakeArt()]

        def process_name(self, name: str) -> str:
            return f"{name}_joint_state"

        def get_body_state(self, rb, env_idx_list=None):
            w, lf, _ = states[idx["k"]]
            return {0: {"waist_joint_state": w, "lift_joint_state": lf}}

    class _FakeLM:
        def get_instance_pose(self, env_idx: int, label: str):
            z = 1.10 if label == "target_bottle" else 0.865
            return np.array([0.0, -0.45, z]), np.array([1.0, 0.0, 0.0, 0.0])

    class _FakeSM:
        layout_manager = _FakeLM()
        env_origins = np.zeros((1, 3), dtype=float)
        config = {
            "env0": {
                "Room": {"table_height": 0.75, "default_pos": room_pos.tolist(), "default_ori": room_ori},
                "Rigid": {
                    "plastic_bottle_silver_cap": [{"label": "target_bottle"}, {"label": "bottle_1"}],
                },
            }
        }

    class _FakeEnv:
        scene_manager = _FakeSM()
        robot_manager = _FakeRM()

    ep = plugin.Episode(_FakeEnv())
    for k, (_, _, ph) in enumerate(states):
        idx["k"] = k
        ep.state["phase"] = ph
        ep.step()
    summ = ep.summary()
    assert summ["waist_yaw_max_abs_deg"] == pytest.approx(0.4, abs=1e-4)
    assert summ["waist_yaw_p2p_deg"] == pytest.approx(0.6, abs=1e-3)
    assert summ["waist_pitch_osc_deg"] == pytest.approx(0.5, abs=1e-3)
    assert summ["lift_min_m"] == pytest.approx(0.08, abs=1e-4)
    assert summ["lift_max_m"] == pytest.approx(0.27, abs=1e-4)
    assert summ["lift_total_travel_m"] == pytest.approx(0.19, abs=1e-4)
    assert summ["waist_yaw_vel_max_dps"] > 0.0
    assert summ["min_arm_hand_table_clearance_mm"] == pytest.approx(40.0, abs=0.5)
    assert summ["min_arm_hand_table_clearance_link"] == "right_hand_flange"


def test_arm_hand_urdf_stl_tabletop_clearance():
    if not (ROOT / "env_cfg/g1d_shenzhen_lab_sharpa_w01_se_pyramid_mobile_wb.yml").exists():
        pytest.skip("private scene pyramid config not included in public repo")
    """Verify ALL 74 arm/hand URDF STL meshes stay >= +8.0 mm above tabletop (z=0.75 m, y>=-0.60 m) across phases."""
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    stl_ext = plugin.load_arm_hand_stl_extrema(robot_dir)
    assert len(stl_ext) >= 60, f"Expected >= 60 arm/hand STL links, got {len(stl_ext)}"
    aabb_path = ROOT / "scripts/dexhands/g1d_sharpa_link_aabbs.json"
    assert aabb_path.exists(), "Missing pre-extracted AABB fallback JSON for headless/no-LFS 5090 nodes"
    aabb_data = json.loads(aabb_path.read_text(encoding="utf-8"))
    for lname, verts in stl_ext.items():
        assert lname in aabb_data, f"Missing link {lname} in g1d_sharpa_link_aabbs.json"
        mn, mx = np.asarray(aabb_data[lname][0]), np.asarray(aabb_data[lname][1])
        assert np.allclose(mn, verts.min(axis=0), atol=1e-4)
        assert np.allclose(mx, verts.max(axis=0), atol=1e-4)
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    root = ET.parse(robot_dir / "robot.urdf").getroot()

    t_base = np.eye(4)
    t_base[:3, :3] = Rotation.from_euler("z", np.pi / 2.0).as_matrix()
    t_base[:3, 3] = np.array([0.0, -0.84, 0.1115], dtype=float)

    jnames = [j.attrib["name"] for j in root.findall("joint") if j.attrib.get("type") != "fixed"]
    l_arm_j = [j for j in jnames if j.startswith("left_") and ("shoulder" in j or "elbow" in j or "wrist" in j)]
    r_arm_j = [j for j in jnames if j.startswith("right_") and ("shoulder" in j or "elbow" in j or "wrist" in j)]
    l_hand_j = contract["hands"]["left"]["joints"]
    r_hand_j = contract["hands"]["right"]["joints"]

    ql_init = np.array([0.30, 0.22, 0.45, 1.05, 0.0, 0.0, 0.0], dtype=float)
    qr_init = np.array([0.30, -0.22, -0.45, 1.05, 0.0, 0.0, 0.0], dtype=float)
    b_radii = pbs_beans.finger_radii(pbs.bottle_cavity_profile(with_cap=True), 1.0, pbs_pyr.BODY_GRIP_UP)
    h_open = pbs_beans.OPEN_POSE
    h_cap = pbs_pyr.CAP_OPEN_POSE
    h_b_pre = pbs_beans.adapted_preshape_pose(b_radii)

    def min_over_table_mm(lift_m: float, wp: float, ql: np.ndarray, qr: np.ndarray, hl: np.ndarray, hr_: np.ndarray):
        qd = {"LZ_mt_Joint": 0.5 * lift_m, "LZ_it_Joint": 0.5 * lift_m, "Yaw_Joint": wp, "torso_Joint": 0.0}
        for j, v in zip(l_arm_j, ql):
            qd[j] = float(v)
        for j, v in zip(r_arm_j, qr):
            qd[j] = float(v)
        for j, v in zip(l_hand_j, hl):
            qd[j] = float(v)
        for j, v in zip(r_hand_j, hr_):
            qd[j] = float(v)
        tf = kin.fk(root, qd)
        min_clr = float("inf")
        worst = None
        for lname, verts in stl_ext.items():
            if lname not in tf:
                continue
            mat = t_base @ tf[lname]
            vw = verts @ mat[:3, :3].T + mat[:3, 3]
            over = (vw[:, 1] >= plugin.TABLE_Y_MIN) & (np.abs(vw[:, 0]) <= plugin.TABLE_X_ABS)
            if np.any(over):
                clr_mm = float((vw[over, 2].min() - plugin.TABLE_HEIGHT_DEFAULT) * 1000.0)
                if clr_mm < min_clr:
                    min_clr = clr_mm
                    worst = lname
        return min_clr, worst

    for pick_side in ("right", "left"):
        pick_out = 1.0 if pick_side == "right" else -1.0
        body_out = -pick_out
        q_park = pbs_pyr.clear_park_q(pick_out)
        q_seed = pbs_pyr.cap_hover_seed_q(pick_out)
        q_ready = pbs_pyr.body_ready_q(body_out)
        p_init = qr_init if pick_side == "right" else ql_init
        b_init = ql_init if pick_side == "right" else qr_init

        def _pair(pq, bq, ph, bh):
            return (bq, pq, bh, ph) if pick_side == "right" else (pq, bq, ph, bh)

        for u in np.linspace(0.0, 1.0, 17):
            c0a, w0a = min_over_table_mm(
                0.075, 0.0, *_pair(p_init + u * (q_park - p_init), b_init, h_open + u * (h_cap - h_open), h_open)
            )
            assert c0a >= plugin.MIN_ARM_HAND_TABLE_CLEARANCE_MM, f"{pick_side} 0a u={u:.2f}: {c0a:.1f}mm ({w0a})"

            q_sw = pbs_pyr.phase0b_swing_q(float(u), q_park, q_seed, pick_out)
            c0b, w0b = min_over_table_mm(0.075 + 0.017 * u, 0.033 * u, *_pair(q_sw, b_init, h_cap, h_open))
            assert c0b >= plugin.MIN_ARM_HAND_TABLE_CLEARANCE_MM, f"{pick_side} 0b u={u:.2f}: {c0b:.1f}mm ({w0b})"

            c4b, w4b = min_over_table_mm(
                0.266, 0.026, *_pair(q_seed, b_init + u * (q_ready - b_init), h_cap, h_open + u * (h_b_pre - h_open))
            )
            assert c4b >= plugin.MIN_ARM_HAND_TABLE_CLEARANCE_MM, f"{pick_side} 4b u={u:.2f}: {c4b:.1f}mm ({w4b})"


def test_mobile_five_axis_phase0b_bottle_clearance_and_cross_body(tmp_path: Path):
    if not (ROOT / "env_cfg/g1d_shenzhen_lab_sharpa_w01_se_pyramid_mobile_wb.yml").exists():
        pytest.skip("private scene pyramid config not included in public repo")
    """Verify mobile-init 0a/0b/4b arm/hand STL trajectories clear ALL 6 pyramid bottles by >= 60 mm
    kinematically across randomized 5-axis mobile stops and never cross torso midline."""
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    stl_ext = plugin.load_arm_hand_stl_extrema(robot_dir)
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    root = ET.parse(robot_dir / "robot.urdf").getroot()

    jnames = [j.attrib["name"] for j in root.findall("joint") if j.attrib.get("type") != "fixed"]
    l_arm_j = [j for j in jnames if j.startswith("left_") and ("shoulder" in j or "elbow" in j or "wrist" in j)]
    r_arm_j = [j for j in jnames if j.startswith("right_") and ("shoulder" in j or "elbow" in j or "wrist" in j)]
    l_hand_j = contract["hands"]["left"]["joints"]
    r_hand_j = contract["hands"]["right"]["joints"]

    mob_robot_cfg = yaml.safe_load((ROOT / "env_cfg/robot/g1d_shenzhen_lab_sharpa_wave_w01_se.yml").read_text())
    ijp = mob_robot_cfg["robots"][0]["init_joint_pos"]
    ql_mob = np.array([ijp.get(j, 0.0) for j in l_arm_j], dtype=float)
    qr_mob = np.array([ijp.get(j, 0.0) for j in r_arm_j], dtype=float)
    h_open = pbs_beans.OPEN_POSE
    h_cap = pbs_pyr.CAP_OPEN_POSE
    b_radii = pbs_beans.finger_radii(pbs.bottle_cavity_profile(with_cap=True), 1.0, pbs_pyr.BODY_GRIP_UP)
    h_b_pre = pbs_beans.adapted_preshape_pose(b_radii)

    z_lut = np.linspace(0.0, pbs.H_CAPPED, 461)
    r_lut = np.array([pbs.outer_radius(float(z), with_cap=True) for z in z_lut])
    r90 = Rotation.from_euler("z", math.pi / 2.0).as_matrix()

    def fk_local(side: str, lift_m: float, wp: float, q_arm: np.ndarray, h_q: np.ndarray) -> np.ndarray:
        qd = {"LZ_mt_Joint": 0.5 * lift_m, "LZ_it_Joint": 0.5 * lift_m, "Yaw_Joint": wp, "torso_Joint": 0.0}
        for j, v in zip(l_arm_j if side == "left" else r_arm_j, q_arm):
            qd[j] = float(v)
        for j, v in zip(l_hand_j if side == "left" else r_hand_j, h_q):
            qd[j] = float(v)
        tf = kin.fk(root, qd)
        # Cross-body check in torso_link frame (+X forward, +Y left)
        t_inv = np.linalg.inv(tf["torso_link"])
        p_elb = (t_inv @ tf[f"{side}_elbow_link"])[:3, 3]
        p_wr = (t_inv @ tf[f"{side}_wrist_roll_link"])[:3, 3]
        side_y = 1.0 if side == "left" else -1.0
        assert side_y * float(p_elb[1]) >= -0.010, f"{side} elbow crossed torso midline: {p_elb}"
        assert not (side_y * float(p_wr[1]) < -0.040 and float(p_wr[0]) < 0.25), f"{side} wrist crossed chest: {p_wr}"
        pts = []
        for lname, verts in stl_ext.items():
            if not lname.startswith(side) or lname not in tf:
                continue
            mat = tf[lname]
            vr = verts @ mat[:3, :3].T + mat[:3, 3]
            pts.append(vr @ r90.T + np.array([0.0, 0.0, 0.1115]))
        return np.vstack(pts)

    traj: dict[tuple[str, str], list[np.ndarray]] = {}
    for side in ("left", "right"):
        po = 1.0 if side == "right" else -1.0
        q0 = qr_mob if side == "right" else ql_mob
        q_park = pbs_pyr.clear_park_q(po)
        q_seed = pbs_pyr.cap_hover_seed_q(po)
        q_ready = pbs_pyr.body_ready_q(po)
        traj[(side, "0a")] = [
            fk_local(side, 0.10, 0.0, q0 + u * (q_park - q0), h_open + u * (h_cap - h_open))
            for u in np.linspace(0.0, 1.0, 9)
        ]
        t0b = [
            fk_local(side, 0.10, 0.0, pbs_pyr.phase0b_swing_q(float(u), q_park, q_seed, po), h_cap)
            for u in np.linspace(0.0, 1.0, 13)
        ]
        traj[(side, "0b")] = t0b
        traj[(side, "4b")] = [
            fk_local(side, 0.275, -0.024, q0 + u * (q_ready - q0), h_open + u * (h_b_pre - h_open))
            for u in np.linspace(0.0, 1.0, 11)
        ]

    def min_clr_mm(pts: np.ndarray, bots_xy: np.ndarray) -> float:
        zr = pts[:, 2] - pbl.TABLE_HEIGHT
        dz_ab = np.maximum(0.0, zr - pbs.H_CAPPED)
        dz_bl = np.maximum(0.0, -zr)
        rb = np.interp(np.clip(zr, 0.0, pbs.H_CAPPED), z_lut, r_lut)
        dr = np.hypot(pts[:, 0:1] - bots_xy[None, :, 0], pts[:, 1:2] - bots_xy[None, :, 1]) - rb[:, None]
        dz = (dz_ab + dz_bl)[:, None]
        c = np.where(dz == 0.0, dr, np.hypot(np.maximum(0.0, dr), dz))
        return float(c.min() * 1000.0)

    gen = pbl.FiveAxisGenerator(tmp_path, wholebody=True, mobile_base=True)
    worst = {"0a": 1e9, "0b": 1e9, "4b": 1e9}
    for folder, n in ((8350, 12), (4320, 60)):
        for i in range(n):
            doc = gen.layout(folder, i)
            mb = doc["Generalization"]["mobile_base"]
            entries = doc["Rigid"]["plastic_bottle_silver_cap"]
            tgt = next(e for e in entries if e["label"] == "target_bottle")
            others = [e for e in entries if e["label"] != "target_bottle"]
            bx, by, byaw = mb["stop_base"]
            base_xy_w = np.array([plus.ROBOT_ROOT[0] - by, plus.ROBOT_ROOT[1] + bx])
            right_w, fwd_w = pbs_pyr.robot_frame_axes(byaw)

            def _loc(xy, _base=base_xy_w, _rw=right_w, _fw=fwd_w):
                r = np.asarray(xy, dtype=float) - _base
                return [float(np.dot(r, _rw[:2])), float(np.dot(r, _fw[:2]))]

            tgt_loc = _loc(tgt["default_pos"][:2])
            all_loc = np.array([_loc(e["default_pos"][:2]) for e in entries])
            oth_loc = np.array([_loc(e["default_pos"][:2]) for e in others])
            pick = "right" if tgt_loc[0] >= -1e-4 else "left"
            body = "left" if pick == "right" else "right"

            for ph, side, bots in (("0a", pick, all_loc), ("0b", pick, all_loc), ("4b", body, oth_loc)):
                for pts in traj[(side, ph)]:
                    worst[ph] = min(worst[ph], min_clr_mm(pts, bots))

    assert worst["0a"] >= 100.0, f"Mobile Phase 0a bottle clearance too tight: {worst['0a']:.1f} mm"
    assert worst["0b"] >= 60.0, f"Mobile Phase 0b bottle clearance too tight: {worst['0b']:.1f} mm"
    assert worst["4b"] >= 60.0, f"Mobile Phase 4b bottle clearance too tight: {worst['4b']:.1f} mm"


def test_step_audit_sag_consistency_and_early_abort():
    """Verify Episode.step() matches audit() sag limit strictly and early_abort catches monotonic failures."""
    assert plugin.MAX_LIVE_PEAK_DROP == pytest.approx(plugin.MAX_POST_RELEASE_DROP, abs=1e-9)
    assert plugin.STEP_LIM >= 1400

    class _FakeRobot:
        def __init__(self, arm_name: str, is_body: bool = False):
            self.type = "target"
            self.arm_name = arm_name
            if is_body:
                self.body_dims = 3

    class _FakeRM:
        def __init__(self):
            self.robot_list = [_FakeRobot("left_arm", is_body=True), _FakeRobot("right_arm")]

        def process_name(self, name: str) -> str:
            return f"{name}_joint_state"

        def get_body_state(self, rb, env_idx_list=None):
            return {0: {"waist_joint_state": [0.0, 0.0], "lift_joint_state": [0.15]}}

    poses = {"target_bottle": [0.0, -0.45, 0.865], "bottle_1": [0.082, -0.45, 0.865]}

    class _FakeLM:
        def get_instance_pose(self, env_idx: int, label: str):
            return np.array(poses[label], dtype=float), np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    class _FakeSM:
        layout_manager = _FakeLM()
        config = {
            "env0": {
                "Rigid": {"plastic_bottle_silver_cap": [{"label": "target_bottle"}, {"label": "bottle_1"}]},
            }
        }

    class _FakeEnv:
        scene_manager = _FakeSM()
        robot_manager = _FakeRM()

    ep = plugin.Episode(_FakeEnv())
    doomed = early_abort.for_episode(plugin, ep)
    assert doomed is not None

    # Lift target to +0.25 m -> step() True, early_abort None
    poses["target_bottle"] = [0.0, -0.45, 0.865 + 0.250]
    assert ep.step() is True
    assert doomed(ep) is None

    # Sag by 27 mm (> 25 mm audit threshold!) -> step() MUST reject (False), matching audit()!
    poses["target_bottle"] = [0.0, -0.45, 0.865 + 0.223]
    assert ep.step() is False
    assert doomed(ep) is None

    # Neighbor bottle shifts 8 mm (> 5 mm) -> step() False AND early_abort triggers immediately!
    poses["bottle_1"] = [0.082 + 0.008, -0.45, 0.865]
    assert ep.step() is False
    assert doomed(ep) == "neighbor_moved_xy"


def test_zero_init_lift_no_t0_motion_speed_jump():
    """Regression test: init_lift=0.0 (< LIFT_LIMITS[0,0]=0.002) must NOT produce a >0.0765 m/s jump at t=0."""
    assert pbl.WHOLEBODY_SPEC["init_lift"][0] >= float(pbs_beans.LIFT_LIMITS[0, 0])

    class _FakeArm:
        arm_key = "left_arm_joint_state"
        grip_key = "left_ee_joint_state"
        hand_limits = None

    arm = _FakeArm()
    q0 = np.zeros(7, dtype=float)
    h0 = np.zeros(pbs_beans.HAND_DIM, dtype=float)
    lim_arm = np.column_stack([-np.ones(7), np.ones(7)])
    lift0 = np.array([0.0], dtype=float)
    waist0 = np.array([0.0, 0.0], dtype=float)
    limiter = pbs_beans.WholeBodyLimiter(
        [arm], {arm.arm_key: q0}, {arm.grip_key: h0}, waist0, lift0, {arm.arm_key: lim_arm}
    )
    limiter.lift = np.clip(lift0, 0.0, 0.42).reshape(1).copy()
    limiter.waist = waist0.copy()

    # Simulate drive_session_to_base_pose step 0 advancing by lift_step = 0.0024 m from cur_lift=0.000
    step_cmd = {
        arm.arm_key: q0,
        arm.grip_key: h0,
        "waist_joint_state": [0.0, 0.0],
        "lift_joint_state": [0.0024],
    }
    emitted = list(limiter.step(step_cmd))
    first_lift = float(emitted[0]["lift_joint_state"][0])
    speed_t0 = abs(first_lift - float(lift0[0])) * pbs_beans.FPS
    assert speed_t0 <= 0.0765, f"t=0 lift speed jump violation: {speed_t0:.4f} m/s > 0.0765"

    # Even if raw command jumps to 0.0044 m (old buggy step 0 target), limiter subdivides smoothly <= 0.0765 m/s
    limiter.lift = np.array([0.0], dtype=float)
    emitted2 = list(limiter.step(dict(step_cmd, lift_joint_state=[0.0044])))
    assert len(emitted2) >= 2
    first_speed2 = abs(float(emitted2[0]["lift_joint_state"][0]) - 0.0) * pbs_beans.FPS
    assert first_speed2 <= 0.0765, f"subdivided t=0 lift speed violation: {first_speed2:.4f} m/s > 0.0765"
