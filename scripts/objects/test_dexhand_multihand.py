"""CPU unit tests for multi-dexhand `DexHandSpec` registry and `g1d_wuji_hand2_2` end-to-end generalization."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scripts.dexhands import kinematics as dex_kin
from scripts.objects import (
    affordance as aff,
    affordance_dexhand as dex_aff,
    dexhand_spec as dspec,
    verify_affordance_dexhand_sim as vdex,
)
from scripts.objects.test_affordance_dexhand import (
    _make_box_mesh,
    _make_cylinder_mesh,
    _make_mug_with_handle,
    _make_sphere_mesh,
    _write_obj,
)


def test_dexhand_spec_registry_and_inspire_extensibility():
    names = dspec.list_dexhand_specs()
    assert "sharpa_wave" in names
    assert "wuji_hand2_2" in names
    assert dspec.is_dexhand_gripper("sharpa_wave") is True
    assert dspec.is_dexhand_gripper("wuji_hand2_2") is True
    assert dspec.is_dexhand_gripper("dex1_1") is False

    with pytest.raises(KeyError):
        dspec.get_dexhand_spec("nonexistent_hand")

    # Extensibility: register a 6-DoF inspire_rh56dftp-like spec via config only
    zero6 = (0.0,) * 6
    tmpl6 = dspec.SynergyPoseTemplate(
        preshape_q=zero6,
        target_t0_q=zero6,
        target_t1_q=zero6,
        thumb_first_joints=2,
        thumb_lead_ratio=0.3,
    )
    inspire_mock = dataclasses.replace(
        dspec.WUJI_HAND2_2_SPEC,
        name="inspire_rh56dftp_test",
        robot_model="g1d_inspire_rh56dftp",
        id_prefix="ins",
        dof=6,
        ee_frames={"left": "left_inspire_base_link", "right": "right_inspire_base_link"},
        side_prefixes={"left": "left_", "right": "right_"},
        mcp_aa_indices=(),
        right_joint_signs=(1.0,) * 6,
        thumb_joint_count=2,
        pinch_active_joints=6,
        tripod_pinch_closed_q=zero6,
        tripod_pinch_open_q=zero6,
        tuck_ring_pinky_q=(),
        power_cylindrical=tmpl6,
        power_spherical=tmpl6,
        handle_hook=tmpl6,
        actuator_type="implicit",
        aliases=(),
    )
    try:
        dspec.register_dexhand_spec(inspire_mock)
        assert dspec.is_dexhand_gripper("inspire_rh56dftp_test")
        loaded = dspec.get_dexhand_spec("inspire_rh56dftp_test")
        assert loaded.dof == 6
        joints, lo, hi = loaded.load_joint_limits("left")
        assert len(joints) == 6 and len(lo) == 6 and len(hi) == 6

        # Mimic-joint FK exactness against reference kinematics.py:fk() on real g1d_inspire_rh56dftp URDF
        kin_ins = dex_aff.DexHandKinematics(loaded)
        urdf_ins = ET.parse(loaded.urdf_path).getroot()
        rng = np.random.default_rng(7)
        for side in ("left", "right"):
            q = rng.uniform(kin_ins.lower[side], kin_ins.upper[side])
            fast_tf = kin_ins.fk(q, side=side)
            ref_tf = dex_kin.fk(urdf_ins, dict(zip(kin_ins.joints[side], q)))
            T_root_inv = np.linalg.inv(ref_tf[loaded.ee_frame(side)])
            assert len(fast_tf) > 10
            for link, T_fast in fast_tf.items():
                assert np.allclose(T_fast, T_root_inv @ ref_tf[link], atol=1e-10), f"Inspire mimic FK mismatch: {link}"
    finally:
        dspec.DEXHAND_REGISTRY.pop("inspire_rh56dftp_test", None)

    # Validation guards on register_dexhand_spec
    for mut, pattern in (
        ({"right_joint_signs": (1.0,) * 5}, "right_joint_signs"),
        ({"actuator_type": "invalid_act"}, "actuator_type"),
        ({"hand_mirror_diag": (1.0, 1.0, 1.0)}, "reflection"),
        ({"pinch_active_joints": 10}, "pinch_active_joints"),
        ({"mcp_aa_indices": (25,)}, "mcp_aa_indices"),
    ):
        bad_spec = dataclasses.replace(dspec.WUJI_HAND2_2_SPEC, name="bad_test", **mut)
        with pytest.raises(ValueError, match=pattern):
            dspec.register_dexhand_spec(bad_spec)


def test_wuji_urdf_fk_and_joint_limits_both_sides():
    kin = dex_aff.get_dexhand_kinematics("wuji_hand2_2")
    spec = kin.spec
    assert spec.dof == 20
    assert spec.ee_frame("left") == "l_mount"
    assert spec.ee_frame("right") == "r_mount"

    urdf_root = ET.parse(spec.urdf_path).getroot()
    rng = np.random.default_rng(13)

    for side in ("left", "right"):
        assert len(kin.joints[side]) == 20
        q = rng.uniform(kin.lower[side], kin.upper[side])
        fast_tf = kin.fk(q, side=side)
        ref_tf = dex_kin.fk(urdf_root, dict(zip(kin.joints[side], q)))
        T_root_inv = np.linalg.inv(ref_tf[spec.ee_frame(side)])
        assert len(fast_tf) == 33
        for link, T_fast in fast_tf.items():
            T_ref = T_root_inv @ ref_tf[link]
            assert np.allclose(T_fast, T_ref, atol=1e-10), f"Wuji FK mismatch on {link}"

    # clip_qpos enforces contract limits & |mcp_abd| <= 0.15 rad, rejects wrong length
    extreme = np.full(20, 10.0)
    clipped = kin.clip_qpos(extreme, side="left", enforce_mcp_aa=True)
    assert np.all(clipped >= kin.lower["left"] - 1e-9)
    assert np.all(clipped <= kin.upper["left"] + 1e-9)
    for aa_idx in spec.mcp_aa_indices:
        assert abs(float(clipped[aa_idx])) <= spec.mcp_aa_safe_limit + 1e-9
    with pytest.raises(ValueError):
        kin.clip_qpos(np.zeros(22))
    with pytest.raises(ValueError):
        kin.fk(np.zeros(22))


def test_wuji_tripod_pinch_clearance_and_monotonicity():
    kin = dex_aff.get_dexhand_kinematics("wuji_hand2_2")
    geom = kin.tripod_pinch_geometry()

    assert geom.open_pad_clearance_m >= 0.075, f"Expected >= 75 mm, got {geom.open_pad_clearance_m * 1000:.1f} mm"
    assert geom.mp_corridor_clearance_m >= 0.050
    assert geom.closed_pad_gap_m <= 0.015

    prev_span = 0.0
    for w in (0.010, 0.025, 0.040, 0.055, 0.070):
        q_pre, q_tgt = dex_aff.tripod_pinch_qpos(w, kin)
        for q in (q_pre, q_tgt):
            assert q.shape == (20,)
            assert np.all(q >= kin.lower["left"] - 1e-6)
            assert np.all(q <= kin.upper["left"] + 1e-6)
            for aa_idx in kin.spec.mcp_aa_indices:
                assert abs(float(q[aa_idx])) <= kin.spec.mcp_aa_safe_limit + 1e-6
        pads = kin.elastomer_pads(q_pre, side="left")
        span = float(np.linalg.norm(pads["thumb"][0] - 0.5 * (pads["index"][0] + pads["middle"][0])))
        assert span >= prev_span - 1e-4
        prev_span = span

    assert dex_aff.main(["verify-pinch", "--hand", "wuji_hand2_2"]) == 0


def test_wuji_left_to_right_mirror_fk_error_under_1mm_all_primitives():
    kin = dex_aff.get_dexhand_kinematics("wuji_hand2_2")
    spec = kin.spec
    urdf_root = ET.parse(spec.urdf_path).getroot()

    v_mug, f_mug = _make_mug_with_handle()
    v_blk, f_blk = _make_box_mesh(0.032, 0.032, 0.032)
    v_sph, f_sph = _make_sphere_mesh(0.038)

    samples = []
    for verts, faces in ((v_mug, f_mug), (v_blk, f_blk), (v_sph, f_sph)):
        samples.extend(
            dex_aff.generate_dexhand_grasps(verts, faces, hand="wuji_hand2_2", max_grasps=28, seed=0, kin=kin)
        )

    by_type: dict[str, dict] = {}
    for g in samples:
        by_type.setdefault(g["grasp_type"], g)
    assert set(by_type) == {"power_cylindrical", "power_spherical", "tripod_pinch", "handle_hook"}

    for gtype, g_left in by_type.items():
        default_key = "approach_dir" if gtype in ("power_cylindrical", "handle_hook") else "closing_axis"
        u = np.asarray(g_left[default_key], dtype=np.float64)
        u /= np.linalg.norm(u)
        c = np.asarray(g_left["position"], dtype=np.float64)
        M_u = np.eye(3) - 2.0 * np.outer(u, u)

        # Auto-detect hand spec from ee_frame == "l_mount"
        g_right = dex_aff.mirror_grasp_left_to_right(g_left)
        assert g_right["hand_side"] == "right"
        assert g_right["ee_frame"] == "r_mount"
        assert len(g_right["preshape_qpos"]) == 20
        assert len(g_right["target_qpos"]) == 20
        # Explicit hand argument produces identical result
        assert dex_aff.mirror_grasp_left_to_right(g_left, hand="wuji_hand2_2") == g_right

        R_pos_r = dex_aff._quat_wxyz_to_rot(g_right["quaternion_wxyz"])
        R_sem_r = np.column_stack([g_right["approach_dir"], g_right["closing_axis"], g_right["thumb_dir"]])
        assert np.linalg.det(R_sem_r) > 0.99
        assert np.allclose(R_pos_r, R_sem_r, atol=2e-4)

        payload = {
            "schema_version": 1,
            "asset_id": "Rigid/test/00000",
            "mesh_hash": "sha256:0123456789abcdef",
            "scale_ref": 1.0,
            "bounds": {"min": [-0.05, -0.05, -0.05], "max": [0.05, 0.05, 0.05], "extents": [0.1, 0.1, 0.1]},
            "symmetry": {"z_axis": "none", "fold": 1},
            "grasps": {"wuji_hand2_2": [g_right]},
        }
        errs, _ = aff.validate_affordance(payload)
        assert errs == [], f"Mirrored Wuji {gtype} failed validation: {errs}"

        # Full reference URDF FK check across all 32 kinematic/collision links (excluding asymmetric PCB imu frame)
        R_wl = dex_aff._quat_wxyz_to_rot(g_left["wrist_quaternion_wxyz"])
        p_wl = np.asarray(g_left["wrist_position"], dtype=np.float64)
        R_wr = dex_aff._quat_wxyz_to_rot(g_right["wrist_quaternion_wxyz"])
        p_wr = np.asarray(g_right["wrist_position"], dtype=np.float64)

        for q_key in ("preshape_qpos", "target_qpos"):
            tf_l = dex_kin.fk(urdf_root, dict(zip(kin.joints["left"], g_left[q_key])))
            tf_r = dex_kin.fk(urdf_root, dict(zip(kin.joints["right"], g_right[q_key])))
            T_lf_inv = np.linalg.inv(tf_l["l_mount"])
            T_rf_inv = np.linalg.inv(tf_r["r_mount"])
            max_err = 0.0
            checked = 0
            for lname in kin.fk(g_left[q_key], side="left"):
                if "imu" in lname:
                    continue
                rname = "r_" + lname[2:]
                assert rname in tf_r
                pl_obj = p_wl + R_wl @ (T_lf_inv @ tf_l[lname])[:3, 3]
                pr_obj = p_wr + R_wr @ (T_rf_inv @ tf_r[rname])[:3, 3]
                expected_r = c + M_u @ (pl_obj - c)
                max_err = max(max_err, float(np.linalg.norm(pr_obj - expected_r)))
                checked += 1
            assert checked == 32
            assert max_err < 1e-3, f"Wuji {gtype}/{q_key} left->right FK mirror error {max_err * 1000:.3f} mm >= 1 mm"


def test_wuji_capsule_mirror_and_collision_checks():
    kin = dex_aff.get_dexhand_kinematics("wuji_hand2_2")
    M = kin.spec.hand_mirror_matrix()
    palm_n = kin.spec.palm_capsule_count

    for q in (kin.spec.tripod_pinch_open_q, kin.spec.tripod_pinch_closed_q, np.zeros(20)):
        p0_l, p1_l, r_l = kin.link_capsules(q, side="left")
        p0_r, p1_r, r_r = kin.link_capsules(q, side="right")
        assert len(r_l) == 18
        assert np.allclose(r_l, r_r)
        assert np.max(np.linalg.norm(p0_r - (p0_l @ M), axis=1)) < 1e-5
        assert np.max(np.linalg.norm(p1_r - (p1_l @ M), axis=1)) < 1e-5

        # Right-hand elastomer_pads positions and outward normals must also mirror under M_hand
        pads_l = kin.elastomer_pads(q, side="left")
        pads_r = kin.elastomer_pads(q, side="right")
        for finger in kin.spec.fingers:
            pl, nl = pads_l[finger]
            pr, nr = pads_r[finger]
            assert float(np.linalg.norm(pr - M @ pl)) < 1e-5, f"Wuji {finger} right pad pos mirror mismatch"
            assert float(np.linalg.norm(nr - M @ nl)) < 1e-4, f"Wuji {finger} right pad normal mirror mismatch"

    # Semantic frame in mirror_grasp_left_to_right stays inward even for X-reflection hands
    x_mirror_spec = dataclasses.replace(
        dspec.WUJI_HAND2_2_SPEC, name="wuji_x_mirror", hand_mirror_diag=(-1.0, 1.0, 1.0)
    )
    v_cyl, f_cyl = _make_cylinder_mesh(0.036, 0.12)
    g_sample = dex_aff.generate_dexhand_grasps(v_cyl, f_cyl, hand="wuji_hand2_2", max_grasps=4, seed=0, kin=kin)[0]
    g_x = dex_aff.mirror_grasp_left_to_right(g_sample, hand=x_mirror_spec)
    u = np.asarray(
        g_sample["approach_dir" if g_sample["grasp_type"] in ("power_cylindrical", "handle_hook") else "closing_axis"],
        dtype=np.float64,
    )
    u /= np.linalg.norm(u)
    M_u = np.eye(3) - 2.0 * np.outer(u, u)
    assert np.allclose(g_x["approach_dir"], M_u @ np.asarray(g_sample["approach_dir"]), atol=2e-4)
    assert np.linalg.det(np.column_stack([g_x["approach_dir"], g_x["closing_axis"], g_x["thumb_dir"]])) > 0.99

    p0, p1, r = kin.link_capsules(np.zeros(20), side="left")
    # 1. Far away from surface & above tabletop -> collision-free
    far_pts = np.array([[0.5, 0.5, 0.5]], dtype=np.float64)
    ok, palm_c, table_c = dex_aff.check_hand_capsules_collision(
        far_pts, p0, p1, r, np.zeros(3), np.eye(3), support_z=-0.5, palm_capsule_count=palm_n
    )
    assert ok and palm_c > 0.1 and table_c > 0.1

    # 2. Tabletop penetration rejected
    ok_tbl, _, tbl_c = dex_aff.check_hand_capsules_collision(
        far_pts, p0, p1, r, np.zeros(3), np.eye(3), support_z=-0.05, palm_capsule_count=palm_n
    )
    assert not ok_tbl and tbl_c < -0.005

    # 3. Palm collision rejected (point inside l_wrist palm capsule)
    palm_mid = 0.5 * (p0[1] + p1[1])
    ok_palm, palm_c2, _ = dex_aff.check_hand_capsules_collision(
        palm_mid[None, :], p0, p1, r, np.zeros(3), np.eye(3), support_z=-0.5, palm_capsule_count=palm_n
    )
    assert not ok_palm and palm_c2 < -0.003

    # 4. Finger collision rejected (point inside index distal capsule)
    finger_mid = 0.5 * (p0[-1] + p1[-1])
    ok_fin, _, _ = dex_aff.check_hand_capsules_collision(
        finger_mid[None, :], p0, p1, r, np.zeros(3), np.eye(3), support_z=-0.5, palm_capsule_count=palm_n
    )
    assert not ok_fin

    # 5. Empty surface_pts handled gracefully
    ok_empty, palm_inf, _ = dex_aff.check_hand_capsules_collision(
        np.zeros((0, 3)), p0, p1, r, np.zeros(3), np.eye(3), support_z=-0.5, palm_capsule_count=palm_n
    )
    assert ok_empty and np.isinf(palm_inf)


def test_wuji_stage1_representative_meshes_and_validation():
    kin = dex_aff.get_dexhand_kinematics("wuji_hand2_2")
    objects = [
        ("cup", *_make_cylinder_mesh(0.038, 0.11)),
        ("mug_handle", *_make_mug_with_handle()),
        ("bottle", *_make_cylinder_mesh(0.032, 0.18)),
        ("apple", *_make_sphere_mesh(0.038)),
        ("bowl", *_make_cylinder_mesh(0.048, 0.060)),
        ("cube_30mm", *_make_box_mesh(0.030, 0.030, 0.030)),
        ("small_box", *_make_box_mesh(0.055, 0.045, 0.075)),
        ("tall_box", *_make_box_mesh(0.065, 0.065, 0.140)),
        ("cap_disc", *_make_cylinder_mesh(0.024, 0.022)),
        ("slim_bar", *_make_box_mesh(0.026, 0.085, 0.030)),
    ]

    t0 = time.perf_counter()
    results: dict[str, set[str]] = {}
    for name, verts, faces in objects:
        res = dex_aff.annotate_mesh_dexhand(
            verts, faces, asset_id=f"Rigid/{name}/00000", hand="wuji_hand2_2", max_grasps=28, seed=0, kin=kin
        )
        errs, _ = aff.validate_affordance(res)
        assert errs == [], f"Wuji {name} validation errors: {errs}"
        grasps = res["grasps"]["wuji_hand2_2"]
        assert len(grasps) > 0, f"Wuji {name} produced 0 grasps"
        for g in grasps:
            assert g["id"].startswith("wj")
            assert g["ee_frame"] == "l_mount"
            for q_key in ("preshape_qpos", "target_qpos"):
                q = np.asarray(g[q_key], dtype=np.float64)
                assert q.shape == (20,)
                assert np.all(q >= kin.lower["left"] - 1e-4)
                assert np.all(q <= kin.upper["left"] + 1e-4)
                for aa_idx in kin.spec.mcp_aa_indices:
                    assert abs(float(q[aa_idx])) <= kin.spec.mcp_aa_safe_limit + 1e-4
        results[name] = {g["grasp_type"] for g in grasps}

    elapsed_per_obj = (time.perf_counter() - t0) / len(objects)
    assert elapsed_per_obj < 3.0, f"Wuji Stage 1 too slow: {elapsed_per_obj:.2f} s/object"

    assert "power_cylindrical" in results["cup"]
    assert "handle_hook" in results["mug_handle"]
    assert "power_cylindrical" in results["bottle"]
    assert "power_spherical" in results["apple"]
    assert "tripod_pinch" in results["cube_30mm"]
    assert "tripod_pinch" in results["cap_disc"]

    # Schema error cases specific to wuji_hand2_2
    v_cyl, f_cyl = _make_cylinder_mesh(0.036, 0.12)
    base = dex_aff.annotate_mesh_dexhand(v_cyl, f_cyl, asset_id="Rigid/cup/00000", hand="wuji_hand2_2", max_grasps=4)

    def _corrupt(**mut):
        bad = json.loads(json.dumps(base))
        bad["grasps"]["wuji_hand2_2"][0].update(mut)
        return aff.validate_affordance(bad)[0]

    assert any("ee_frame" in e for e in _corrupt(ee_frame="left_hand_flange"))
    assert any("preshape_qpos" in e for e in _corrupt(preshape_qpos=[0.0] * 22))
    bad_q = list(base["grasps"]["wuji_hand2_2"][0]["target_qpos"])
    bad_q[0] = 3.0  # l_thumb_cmc_flex upper is 1.291
    assert any("outside contract limits" in e for e in _corrupt(target_qpos=bad_q))
    assert any(
        "thumb_first_joints" in e for e in _corrupt(close_schedule={"thumb_first_joints": 21, "thumb_lead_ratio": 0.3})
    )


def test_wuji_stage2_urdf_dry_run_scoring_and_multihand_merge(tmp_path: Path):
    # 1. Standalone left Wuji URDF extraction
    out_urdf = vdex.build_left_hand_urdf(hand="wuji_hand2_2", out_urdf=tmp_path / "left_wuji.urdf")
    assert out_urdf.is_file()
    root = ET.parse(out_urdf).getroot()
    link_names = {el.get("name") for el in root.findall("link")}
    joint_names = {el.get("name") for el in root.findall("joint")}

    # 33 left Wuji links + 6 virtual wrist links = 39 links; 32 + 6 = 38 joints
    assert len(link_names) == 39
    assert len(joint_names) == 38
    assert "l_mount" in link_names
    assert not any(n.startswith("r_") for n in link_names if n)
    for j in vdex.VIRTUAL_WRIST_JOINTS:
        assert j in joint_names
    for link in dspec.WUJI_HAND2_2_SPEC.contact_links("left"):
        assert link in link_names
    for m in root.findall(".//mesh"):
        mp = Path(m.get("filename", ""))
        assert mp.is_absolute() and mp.is_file()

    # 2. IsaacSimDexHandVerifier initializes Wuji contract/limits cleanly on CPU (without launching Isaac)
    isaac_v = vdex.IsaacSimDexHandVerifier(hand="wuji_hand2_2")
    assert isaac_v.spec.name == "wuji_hand2_2"
    assert isaac_v.spec.actuator_type == "implicit"
    assert len(isaac_v._left_joints) == 20
    assert isaac_v._lower.shape == (20,) and isaac_v._upper.shape == (20,)

    # 3. 20-DoF close interpolation (thumb_first_joints=4)
    q0, q1 = np.zeros(20), np.ones(20)
    q_mid = vdex.interpolate_close_qpos(q0, q1, 0.30, thumb_first_joints=4, thumb_lead_ratio=0.30)
    np.testing.assert_allclose(q_mid[:4], 1.0, atol=1e-9)
    np.testing.assert_allclose(q_mid[4:], 0.0, atol=1e-9)

    # 4. Multi-hand merge: dex1_1 + sharpa_wave + wuji_hand2_2 coexist in one affordance.json
    v_cyl, f_cyl = _make_cylinder_mesh(radius=0.028, height=0.12)
    obj_path = tmp_path / "cyl.obj"
    aff_path = tmp_path / "affordance.json"
    _write_obj(obj_path, v_cyl, f_cyl)

    aff.annotate_asset(obj_path, output=aff_path, gripper_types=("dex1_1",), seed=0)
    assert dex_aff.main(["annotate", str(obj_path), "--hand", "sharpa_wave", "-o", str(aff_path), "--merge"]) == 0
    assert dex_aff.main(["annotate", str(obj_path), "--hand", "wuji_hand2_2", "-o", str(aff_path), "--merge"]) == 0
    assert dex_aff.main(["inspect", str(aff_path), "--hand", "wuji_hand2_2", "--validate"]) == 0

    merged = json.loads(aff_path.read_text(encoding="utf-8"))
    assert set(merged["grasps"]) == {"dex1_1", "sharpa_wave", "wuji_hand2_2"}
    assert all(len(merged["grasps"][k]) > 0 for k in ("dex1_1", "sharpa_wave", "wuji_hand2_2"))

    # 5. Stage 2 dry-run verification on wuji_hand2_2 is idempotent & preserves dex1_1 and sharpa_wave
    verifier = vdex.DryRunDexHandVerifier(score_threshold=0.50)
    once = vdex.apply_dexhand_verification(merged, verifier, gripper_type="wuji_hand2_2")
    twice = vdex.apply_dexhand_verification(once, verifier, gripper_type="wuji_hand2_2")
    assert once == twice
    assert once["grasps"]["dex1_1"] == merged["grasps"]["dex1_1"]
    assert once["grasps"]["sharpa_wave"] == merged["grasps"]["sharpa_wave"]
    assert any(g["verified"] for g in once["grasps"]["wuji_hand2_2"])
    errs, _ = aff.validate_affordance(once)
    assert errs == []

    # 6. CLI single-file & manifest dry-run for wuji_hand2_2
    out_single = tmp_path / "wuji_verified.json"
    rc = vdex.main([str(aff_path), "--gripper", "wuji_hand2_2", "-o", str(out_single), "--dry-run"])
    assert rc == 0
    d_single = json.loads(out_single.read_text(encoding="utf-8"))
    assert all("sim_metrics" in g for g in d_single["grasps"]["wuji_hand2_2"])

    manifest = [
        {
            "asset_id": "Rigid/box/00000",
            "asset_dir": str(tmp_path),
            "affordance_path": str(aff_path),
            "status": "ok",
        }
    ]
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rc_m = vdex.main(["--manifest", str(mpath), "--gripper", "wuji_hand2_2", "--dry-run"])
    assert rc_m == 0
    m_after = json.loads(mpath.read_text(encoding="utf-8"))
    assert m_after[0]["sim_verified_wuji_hand2_2"] >= 1
    assert m_after[0]["sim_total_wuji_hand2_2"] == len(merged["grasps"]["wuji_hand2_2"])


def test_reconciled_origin_main_specs_synergies_and_resolve_robot_dir(tmp_path: Path):
    names = set(dspec.list_dexhand_specs())
    assert {"sharpa_wave", "wuji_hand2_2", "wuji_hand2_1", "inspire_rh56dftp"} <= names
    assert dspec.get_dexhand_spec("g1d_sharpa_wave").name == "sharpa_wave"
    assert dspec.get_dexhand_spec("g1d_wuji_hand2_1").name == "wuji_hand2_1"
    assert dspec.get_dexhand_spec("g1d_wuji_hand2_2").name == "wuji_hand2_2"
    assert dspec.get_dexhand_spec("g1d_inspire_rh56dftp").name == "inspire_rh56dftp"

    # Preserved 04efb415 tuned Sharpa Wave synergies
    assert dspec.SHARPA_WAVE_SPEC.power_cylindrical.target_t0_q[0] == pytest.approx(0.72)
    assert dspec.SHARPA_WAVE_SPEC.power_cylindrical.target_t1_q[0] == pytest.approx(1.06)
    assert dspec.SHARPA_WAVE_SPEC.handle_hook.target_t0_q[0] == pytest.approx(1.05)
    assert dspec.SHARPA_WAVE_SPEC.handle_hook.target_t1_q[0] == pytest.approx(1.40)

    # Built-in Inspire RH56DFTP (6 active + 6 mimic joints + asymmetric thumb contact link)
    ins = dspec.get_dexhand_spec("inspire_rh56dftp")
    assert ins.dof == 6
    assert ins.actuator_type == "implicit"
    assert ins.contact_links("left")[0] == "left_thumb_3"
    assert ins.contact_links("right")[0] == "right_thumb_4"
    j_l, lo_l, hi_l = ins.load_joint_limits("left")
    assert len(j_l) == 6 and len(lo_l) == 6 and len(hi_l) == 6

    # Reconciled _generate_elongated_tripod_pinch path on elongated cylinder
    v_pen, f_pen = _make_cylinder_mesh(radius=0.008, height=0.14)
    pen_grasps = dex_aff.generate_dexhand_grasps(v_pen, f_pen, hand="sharpa_wave", max_grasps=16, seed=0)
    assert any(g.get("grasp_type") == "tripod_pinch" for g in pen_grasps)

    # resolve_robot_dir local fallback when override is given
    custom_dir = tmp_path / "custom_robot"
    custom_dir.mkdir()
    (custom_dir / "robot.urdf").write_text("<robot name='x'/>", encoding="utf-8")
    (custom_dir / "model_contract.json").write_text("{}", encoding="utf-8")
    assert dspec.resolve_robot_dir("g1d_sharpa_wave", override=custom_dir) == custom_dir
    assert dspec.SHARPA_WAVE_SPEC.resolved_robot_dir().is_dir()


def test_triangle_mesh_geom_preserves_hollow_concavity_and_signed_distance():
    # Open-top hollow cup (outer r=0.040, inner r=0.032, height=0.10): interior cavity must have positive SDF
    from scripts.objects.test_affordance import make_hollow_cup_mesh

    v_cup, f_cup = make_hollow_cup_mesh(0.040, 0.032, 0.10, n_seg=24)
    geom_pos = dex_aff.TriangleMeshGeom(v_cup, f_cup)
    geom_kw = dex_aff.TriangleMeshGeom(vertices=v_cup, faces=f_cup)
    pts = np.array(
        [
            [0.0, 0.0, 0.06],  # inside open hollow cavity -> outside solid material (> 0)
            [0.036, 0.0, 0.05],  # inside solid cup wall (< 0)
            [0.060, 0.0, 0.05],  # outside cup (> 0)
        ],
        dtype=np.float64,
    )
    sd_pos = geom_pos.local_signed_distance(pts)
    sd_kw = geom_kw.local_signed_distance(pts)
    assert np.allclose(sd_pos, sd_kw)
    assert sd_pos[0] > 0.015, f"Hollow cavity SDF should be positive, got {sd_pos[0]}"
    assert sd_pos[1] < -0.001, f"Solid wall SDF should be negative, got {sd_pos[1]}"
    assert sd_pos[2] > 0.015, f"Exterior SDF should be positive, got {sd_pos[2]}"


def test_3pose_schema_dual_compatibility_and_extensible_custom_hand_synthesis():
    v_cyl, f_cyl = _make_cylinder_mesh(radius=0.036, height=0.12)
    for hand_key, expected_dof in (("sharpa_wave", 22), ("wuji_hand2_2", 20)):
        payload = dex_aff.annotate_mesh_dexhand(
            v_cyl, f_cyl, asset_id="Rigid/test_cyl/00000", hand=hand_key, max_grasps=6, seed=0
        )
        assert aff.validate_affordance(payload)[0] == []
        g0 = payload["grasps"][hand_key][0]
        assert g0["hand_type"] == hand_key
        assert g0["qpos_pre"] == g0["preshape_qpos"]
        assert g0["qpos_squeeze"] == g0["target_qpos"]
        assert len(g0["qpos_grasp"]) == expected_dof
        assert g0["grip_fingers"] == g0["contact_fingers"]
        assert len(g0["contact_points_local"]) == len(g0["contact_normals_local"])
        assert len(g0["contact_points_local"]) >= 2
        m = g0["metrics"]
        assert set(m) >= {"q1", "press_fraction", "opposition_deg", "need_n", "penetration_mm"}
        assert m["q1"] >= 0.0 and 0.0 <= m["press_fraction"] <= 1.0 and m["penetration_mm"] >= 0.0

    # Register a new extensible 4-finger DexHandSpec clone cleanly without altering core synthesis logic
    custom_name = "test_custom_4f_m2"
    custom_spec = dataclasses.replace(
        dspec.WUJI_HAND2_2_SPEC,
        name=custom_name,
        id_prefix="c4f",
        fingers=("thumb", "index", "middle", "ring"),
    )
    dspec.register_dexhand_spec(custom_spec)
    try:
        custom_grasps = dex_aff.generate_dexhand_grasps(v_cyl, f_cyl, hand=custom_name, max_grasps=4, seed=0)
        assert len(custom_grasps) >= 1
        assert custom_grasps[0]["id"].startswith("c4f")
        assert custom_grasps[0]["hand_type"] == custom_name
        assert set(custom_grasps[0]["grip_fingers"]) <= {"thumb", "index", "middle", "ring"}

        ver = vdex.DryRunDexHandVerifier(score_threshold=0.0, hand=custom_name)
        res = ver.verify_batch(None, custom_grasps)
        assert len(res) == len(custom_grasps)
        assert any(r.passed for r in res)
        for g, r in zip(custom_grasps, res):
            if float(g["metrics"]["penetration_mm"]) <= ver.max_penetration_mm:
                assert r.passed is True
            else:
                assert r.passed is False and r.reason == "dry_run_excessive_penetration"
    finally:
        dspec.DEXHAND_REGISTRY.pop(custom_name, None)


def test_minimal_3pose_mirror_and_inspire_asymmetric_right_limit_clipping():
    from scripts.objects import affordance_wuji as wj_aff

    v_cyl, f_cyl = _make_cylinder_mesh(radius=0.036, height=0.12)

    # 1. Minimal 3-pose payloads (without preshape_qpos/target_qpos/contact_fingers) mirror cleanly
    for hand_key in ("sharpa_wave", "wuji_hand2_2", "wuji_hand2_1"):
        payload = dex_aff.annotate_mesh_dexhand(
            v_cyl, f_cyl, asset_id="Rigid/test_min3/00000", hand=hand_key, max_grasps=2, seed=0
        )
        g_min = dict(payload["grasps"][hand_key][0])
        for legacy_k in ("preshape_qpos", "target_qpos", "contact_fingers"):
            g_min.pop(legacy_k, None)

        min_payload = dict(payload, grasps={hand_key: [g_min]})
        assert aff.validate_affordance(min_payload)[0] == []

        g_r = dex_aff.mirror_grasp_left_to_right(g_min, hand=hand_key)
        assert g_r["hand_side"] == "right"
        assert "preshape_qpos" not in g_r and "target_qpos" not in g_r
        assert "qpos_pre" in g_r and "qpos_grasp" in g_r and "qpos_squeeze" in g_r
        assert aff.validate_affordance(dict(payload, grasps={hand_key: [g_r]}))[0] == []

        if hand_key == "wuji_hand2_1":
            g_rw = wj_aff.mirror_grasp_left_to_right(g_min)
            assert g_rw["hand_side"] == "right"
            assert "preshape_qpos" not in g_rw and "target_qpos" not in g_rw
            assert aff.validate_affordance(dict(payload, grasps={hand_key: [g_rw]}))[0] == []

    # 2. Asymmetric L/R limits (inspire_rh56dftp: left_thumb_1 [0.0, 0.92] -> right_thumb_2 [0.035, 0.90])
    ins_payload = dex_aff.annotate_mesh_dexhand(
        v_cyl, f_cyl, asset_id="Rigid/test_ins/00000", hand="inspire_rh56dftp", max_grasps=2, seed=0
    )
    g_ins = dict(ins_payload["grasps"]["inspire_rh56dftp"][0])
    # Set left_thumb_1_joint (index 4) to its left extremes [0.0, 0.92], both outside right [0.035, 0.90]
    g_ins["qpos_pre"] = list(g_ins["qpos_pre"])
    g_ins["qpos_grasp"] = list(g_ins["qpos_grasp"])
    g_ins["qpos_squeeze"] = list(g_ins["qpos_squeeze"])
    g_ins["qpos_pre"][4] = 0.0
    g_ins["qpos_grasp"][4] = 0.92
    g_ins["qpos_squeeze"][4] = 0.92
    g_ins["preshape_qpos"] = list(g_ins["qpos_pre"])
    g_ins["target_qpos"] = list(g_ins["qpos_squeeze"])

    g_ins_r = dex_aff.mirror_grasp_left_to_right(g_ins, hand="inspire_rh56dftp")
    assert g_ins_r["qpos_pre"][4] == pytest.approx(0.035, abs=1e-4)
    assert g_ins_r["qpos_grasp"][4] == pytest.approx(0.90, abs=1e-4)
    assert g_ins_r["qpos_squeeze"][4] == pytest.approx(0.90, abs=1e-4)
    assert aff.validate_affordance(dict(ins_payload, grasps={"inspire_rh56dftp": [g_ins_r]}))[0] == []


def test_wuji22_cube30mm_and_cap_disc_pass_dry_run_with_low_penetration():
    kin = dex_aff.get_dexhand_kinematics("wuji_hand2_2")
    for qname in ("tripod_pinch_open_q", "tripod_pinch_closed_q"):
        q_raw = getattr(dspec.WUJI_HAND2_2_SPEC, qname)
        for aa_idx in dspec.WUJI_HAND2_2_SPEC.mcp_aa_indices:
            assert abs(float(q_raw[aa_idx])) <= dspec.WUJI_HAND2_2_SPEC.mcp_aa_safe_limit + 1e-9, (
                f"WUJI_HAND2_2_SPEC.{qname}[{aa_idx}]={q_raw[aa_idx]} exceeds safe limit"
            )
    ver = vdex.DryRunDexHandVerifier(hand="wuji_hand2_2")
    for name, (v, f) in (
        ("cube_30mm", _make_box_mesh(0.030, 0.030, 0.030)),
        ("cap_disc", _make_cylinder_mesh(0.024, 0.022)),
    ):
        payload = dex_aff.annotate_mesh_dexhand(
            v, f, asset_id=f"Rigid/{name}/00000", hand="wuji_hand2_2", max_grasps=12, seed=0, kin=kin
        )
        assert aff.validate_affordance(payload)[0] == []
        grasps = payload["grasps"]["wuji_hand2_2"]
        assert len(grasps) > 0
        results = ver.verify_batch(None, grasps)
        assert any(r.passed for r in results), f"Expected passing DryRun grasp for {name}, got {results}"
        assert min(g["metrics"]["penetration_mm"] for g in grasps) <= 4.5


def test_concurrent_verify_affordance_file_preserves_all_grippers(tmp_path: Path):
    import threading

    from scripts.objects import verify_affordance_sim as vsim

    v_cyl, f_cyl = _make_cylinder_mesh(radius=0.028, height=0.12)
    obj_path = tmp_path / "cyl.obj"
    aff_path = tmp_path / "affordance.json"
    _write_obj(obj_path, v_cyl, f_cyl)

    aff.annotate_asset(obj_path, output=aff_path, gripper_types=("dex1_1",), seed=0)
    assert dex_aff.main(["annotate", str(obj_path), "--hand", "sharpa_wave", "-o", str(aff_path), "--merge"]) == 0
    assert dex_aff.main(["annotate", str(obj_path), "--hand", "wuji_hand2_2", "-o", str(aff_path), "--merge"]) == 0

    barrier = threading.Barrier(3)
    errors: list[BaseException] = []

    class _SlowDexVerifier(vdex.DryRunDexHandVerifier):
        def verify_batch(self, asset_path, grasps, *, asset_id=""):
            res = super().verify_batch(asset_path, grasps, asset_id=asset_id)
            barrier.wait(timeout=5.0)
            return res

    class _SlowDex1Verifier(vsim.DryRunVerifier):
        def verify_batch(self, asset_path, gripper_type, grasps):
            res = super().verify_batch(asset_path, gripper_type, grasps)
            barrier.wait(timeout=5.0)
            return res

    def _run_dex(gripper: str):
        try:
            vdex.verify_dexhand_affordance_file(
                aff_path,
                _SlowDexVerifier(score_threshold=0.0, hand=gripper),
                gripper_type=gripper,
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _run_dex1():
        try:
            vsim.verify_affordance_file(
                aff_path,
                _SlowDex1Verifier(score_threshold=0.0),
                gripper_type="dex1_1",
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=_run_dex, args=("wuji_hand2_2",)),
        threading.Thread(target=_run_dex, args=("sharpa_wave",)),
        threading.Thread(target=_run_dex1),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert errors == []
    merged = json.loads(aff_path.read_text(encoding="utf-8"))
    for key in ("dex1_1", "sharpa_wave", "wuji_hand2_2"):
        glist = merged["grasps"][key]
        assert len(glist) > 0
        assert all("sim_metrics" in g for g in glist), f"{key} lost sim_metrics during concurrent write"
