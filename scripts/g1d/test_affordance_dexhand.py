"""CPU unit tests for Sharpa Wave online affordance planner (`scripts/g1d/affordance_dexhand.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.g1d import affordance_dexhand as dex_plan
from scripts.objects import affordance as aff, affordance_dexhand as dex_aff
from scripts.objects.test_affordance_dexhand import _make_box_mesh, _make_cylinder_mesh


def _make_cylinder_affordance(radius: float = 0.036, height: float = 0.11) -> dict:
    verts, faces = _make_cylinder_mesh(radius=radius, height=height)
    payload = dex_aff.annotate_mesh_sharpa_wave(verts, faces, asset_id="Rigid/test_cup/00000", max_grasps=16, seed=0)
    # Mark first half verified to test verified/unverified ranking
    for i, g in enumerate(payload["grasps"]["sharpa_wave"]):
        if i % 2 == 0:
            g["verified"] = True
            g["sim_score"] = 0.90 - 0.01 * i
    return payload


def _make_small_box_affordance() -> dict:
    verts, faces = _make_box_mesh(0.032, 0.032, 0.035)
    payload = dex_aff.annotate_mesh_sharpa_wave(verts, faces, asset_id="Rigid/test_cube/00000", max_grasps=12, seed=0)
    for g in payload["grasps"]["sharpa_wave"]:
        g["verified"] = True
        g["sim_score"] = 0.88
    return payload


def test_left_and_right_hand_mirroring_and_fk_consistency():
    payload = _make_cylinder_affordance()
    planner = dex_plan.DexHandAffordancePlanner(continuous_sym_samples=4)
    obj_pos = np.array([0.15, -0.35, 0.80])
    obj_quat = [1.0, 0.0, 0.0, 0.0]

    left_cands = planner.plan_grasps(payload, obj_pos, obj_quat, hand_side="left", table_z=0.74, top_k=8)
    right_cands = planner.plan_grasps(payload, obj_pos, obj_quat, hand_side="right", table_z=0.74, top_k=8)
    assert len(left_cands) > 0
    assert len(right_cands) > 0

    kin = dex_aff.get_sharpa_kinematics()
    for c in left_cands:
        assert c.hand_side == "left"
        assert c.ee_frame == "left_hand_flange"
        assert np.isclose(np.linalg.det(c.wrist_rotation.as_matrix()), 1.0, atol=1e-5)
        assert np.all(c.preshape_qpos >= kin.lower["left"] - 1e-6)
        assert np.all(c.preshape_qpos <= kin.upper["left"] + 1e-6)
        assert np.all(c.target_qpos >= kin.lower["left"] - 1e-6)
        assert np.all(c.target_qpos <= kin.upper["left"] + 1e-6)

    for c in right_cands:
        assert c.hand_side == "right"
        assert c.ee_frame == "right_hand_flange"
        assert np.isclose(np.linalg.det(c.wrist_rotation.as_matrix()), 1.0, atol=1e-5)
        assert np.all(c.preshape_qpos >= kin.lower["right"] - 1e-6)
        assert np.all(c.preshape_qpos <= kin.upper["right"] + 1e-6)
        assert np.all(c.target_qpos >= kin.lower["right"] - 1e-6)
        assert np.all(c.target_qpos <= kin.upper["right"] + 1e-6)
        for aa_idx in dex_plan.MCP_AA_INDICES:
            assert abs(float(c.preshape_qpos[aa_idx])) <= dex_plan.MCP_AA_SAFE_LIMIT + 1e-6
            assert abs(float(c.target_qpos[aa_idx])) <= dex_plan.MCP_AA_SAFE_LIMIT + 1e-6

    # Invalid hand_side raises ValueError
    with pytest.raises(ValueError):
        planner.plan_grasps(payload, obj_pos, obj_quat, hand_side="center")


def test_dr_scale_and_closure_adaptation_preserves_hand_geometry():
    payload = _make_cylinder_affordance(radius=0.036, height=0.11)
    kin = dex_aff.get_sharpa_kinematics()
    sw = payload["grasps"]["sharpa_wave"]
    power_g = next(g for g in sw if g["grasp_type"] == "power_cylindrical")

    # 1. Scale=1.0 is identity
    p1, _, wp1, wr1, w1 = dex_plan.scale_dex_grasp_local(power_g, np.ones(3))
    np.testing.assert_allclose(p1, power_g["position"], atol=1e-6)
    np.testing.assert_allclose(wp1, power_g["wrist_position"], atol=1e-6)
    assert np.isclose(w1, power_g["width"], atol=1e-6)

    # 2. Scale=1.25 shifts wrist outward by 0.5*(w_sc - w_raw) rather than stretching the 13 cm hand by 1.25x
    p2, r2, wp2, _, w2 = dex_plan.scale_dex_grasp_local(power_g, np.full(3, 1.25))
    assert np.isclose(w2, 1.25 * power_g["width"], atol=1e-5)
    orig_dist = float(np.linalg.norm(wp1 - p1))
    scaled_dist = float(np.linalg.norm(wp2 - p2))
    # Delta distance should be ~0.5 * 0.25 * width (~9 mm), NOT 0.25 * 0.14 (~35 mm)
    assert abs((scaled_dist - orig_dist) - 0.5 * (w2 - w1)) < 0.005

    # 3. Closure adaptation: larger object relaxes closure, smaller tightens, both within contract limits
    q_pre_big, q_tgt_big = dex_plan.adapt_qpos_for_scale(
        power_g["preshape_qpos"], power_g["target_qpos"], w1, w1 * 1.25, side="left", kin=kin
    )
    q_pre_sml, q_tgt_sml = dex_plan.adapt_qpos_for_scale(
        power_g["preshape_qpos"], power_g["target_qpos"], w1, w1 * 0.80, side="left", kin=kin
    )
    # Finger flexion (index MCP_FE = idx 5) should be smaller for big object than for small object
    assert q_tgt_big[5] < q_tgt_sml[5]
    for q in (q_pre_big, q_tgt_big, q_pre_sml, q_tgt_sml):
        assert np.all(q >= kin.lower["left"] - 1e-6)
        assert np.all(q <= kin.upper["left"] + 1e-6)

    # 4. Extreme scale that violates width bounds is filtered out
    planner = dex_plan.DexHandAffordancePlanner()
    out_of_range = planner.plan_grasps(
        payload, [0.0, -0.35, 0.80], [1, 0, 0, 0], scale=4.0, grasp_types=["power_cylindrical"]
    )
    assert out_of_range == []

    # 5. Non-positive scale raises ValueError
    with pytest.raises(ValueError):
        planner.plan_grasps(payload, [0.0, -0.35, 0.80], [1, 0, 0, 0], scale=0.0)


def test_symmetry_expansion_and_part_tag_filtering():
    payload = _make_cylinder_affordance()
    # Keep a single power_cylindrical grasp with continuous Z symmetry
    one_g = next(g for g in payload["grasps"]["sharpa_wave"] if g["grasp_type"] == "power_cylindrical")
    one_g = dict(one_g, part_tag="body", verified=True, sim_score=0.9)
    handle_g = dict(one_g, id="sw_h", part_tag="handle", score=0.75, sim_score=0.75)
    slim = dict(
        payload, symmetry={"z_axis": "continuous", "axis_xy": [0.0, 0.0]}, grasps={"sharpa_wave": [one_g, handle_g]}
    )

    planner = dex_plan.DexHandAffordancePlanner(continuous_sym_samples=6)
    cands = planner.plan_grasps(slim, [0.0, -0.35, 0.82], [1, 0, 0, 0], part_tags=["body"], top_k=16)
    assert len(cands) >= 4  # expanded across azimuths
    assert all(c.part_tag == "body" for c in cands)

    # exclude_tags removes body, leaves handle
    only_handle = planner.plan_grasps(slim, [0.0, -0.35, 0.82], [1, 0, 0, 0], exclude_tags=["body"], top_k=16)
    assert len(only_handle) > 0
    assert all(c.part_tag == "handle" for c in only_handle)

    # prefer_tags boosts handle above body even though handle had lower sim_score
    pref = planner.plan_grasps(slim, [0.0, -0.35, 0.82], [1, 0, 0, 0], prefer_tags=["handle"], top_k=8)
    assert pref[0].part_tag == "handle"


def test_tabletop_and_obstacle_collision_filtering():
    payload = _make_cylinder_affordance(radius=0.036, height=0.11)
    planner = dex_plan.DexHandAffordancePlanner(continuous_sym_samples=4)
    obj_pos = np.array([0.0, -0.35, 0.80])
    obj_quat = [1.0, 0.0, 0.0, 0.0]

    # Normal tabletop below object (0.745): candidates pass
    ok_cands = planner.plan_grasps(payload, obj_pos, obj_quat, table_z=0.745, top_k=8)
    assert len(ok_cands) > 0

    # Raised tabletop cutting through object (0.95): all candidates rejected
    blocked_table = planner.plan_grasps(payload, obj_pos, obj_quat, table_z=0.95, top_k=8)
    assert blocked_table == []

    # Large distractor sphere engulfing the target blocks all grasps
    big_obs = [{"position": obj_pos, "radius": 0.35}]
    blocked_sphere = planner.plan_grasps(payload, obj_pos, obj_quat, table_z=0.745, obstacles=big_obs, top_k=8)
    assert blocked_sphere == []

    # Large AABB engulfing the target blocks all grasps
    big_aabb = [{"min": obj_pos - 0.35, "max": obj_pos + 0.35}]
    blocked_aabb = planner.plan_grasps(payload, obj_pos, obj_quat, table_z=0.745, obstacles=big_aabb, top_k=8)
    assert blocked_aabb == []

    # Far-away distractor does not block
    far_obs = [{"position": obj_pos + np.array([0.6, 0.0, 0.0]), "radius": 0.05}]
    unblocked = planner.plan_grasps(payload, obj_pos, obj_quat, table_z=0.745, obstacles=far_obs, top_k=8)
    assert len(unblocked) > 0


def test_wholebody_posture_ik_filter_and_dual_mode_routing():
    # Whole-body posture: power_* uses column lift and forward waist pitch; tripod_pinch uses gentler pitch
    p_power = dex_plan.compute_wholebody_posture("power_cylindrical", [-0.15, -0.35], 0.75, [0.0, 0.0], 0.07)
    p_pinch = dex_plan.compute_wholebody_posture("tripod_pinch", [-0.15, -0.35], 0.75, [0.0, 0.0], 0.07)
    assert p_power.use_column_lift is True
    assert p_pinch.use_column_lift is False
    assert p_power.waist_grasp[1] > p_pinch.waist_grasp[1]
    assert p_power.lift_up[0] > p_power.lift_grasp[0]

    # Shoulder base prediction shifts Z by dlift and preserves orthonormal rotation
    base0 = np.eye(4)
    base0[:3, 3] = [0.2, -0.6, 1.1]
    base1 = dex_plan.predict_shoulder_base_transform(base0, 0.07, [0.0, 0.0], 0.0, [0.0, 0.25])
    assert np.isclose(np.linalg.det(base1[:3, :3]), 1.0, atol=1e-6)
    assert base1[1, 3] > base0[1, 3]  # pitching forward (+0.25 rad) moves shoulder forward in +Y
    assert base1[2, 3] < base0[2, 3]  # lowering lift + pitching forward lowers shoulder Z

    # Dual-mode execution routing + PinchBridgeSpec
    cube_payload = _make_small_box_affordance()
    planner = dex_plan.DexHandAffordancePlanner()
    pinch_cands = planner.plan_grasps(
        cube_payload, [0.0, -0.35, 0.77], [1, 0, 0, 0], grasp_types=["tripod_pinch"], top_k=4
    )
    assert len(pinch_cands) > 0
    assert pinch_cands[0].execution_mode == "pinch_bridge"
    bridge = dex_plan.build_pinch_bridge_spec(pinch_cands[0])
    np.testing.assert_allclose(bridge.openness_to_qpos(1.0), bridge.preshape_qpos)
    np.testing.assert_allclose(bridge.openness_to_qpos(0.0), bridge.target_qpos)

    # IK filter callback rejects candidates when returning (False, ...) and penalizes score otherwise
    seen_calls = []

    def _ik_cb(wp, wr, gt, w):
        seen_calls.append((gt, w))
        return (wp[2] > 0.75, 0.12)

    cyl_payload = _make_cylinder_affordance()
    ik_cands = planner.plan_grasps(cyl_payload, [0.0, -0.35, 0.82], [1, 0, 0, 0], ik_filter=_ik_cb, top_k=4)
    assert len(seen_calls) > 0
    assert len(ik_cands) > 0
    assert all(c.wrist_position[2] > 0.75 for c in ik_cands)

    reject_all = planner.plan_grasps(
        cyl_payload, [0.0, -0.35, 0.82], [1, 0, 0, 0], ik_filter=lambda *_: (False, 1.0), top_k=4
    )
    assert reject_all == []


def test_sidecar_resolution_and_failure_attribution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    payload = _make_small_box_affordance()
    sidecar = tmp_path / "cube" / "00000" / "affordance.json"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    class _FakeEnv:
        def entries(self, env_idx: int = 0):
            return {"target": {"category": "cube", "category_idx": 0}}

    monkeypatch.setenv("OFW_AFFORDANCE_DIR", str(tmp_path))
    loaded = dex_plan.resolve_affordance_for_env(_FakeEnv(), "target")
    assert loaded is not None
    assert loaded["asset_id"] == "Rigid/test_cube/00000"

    # Failure attribution cases
    labels = ["distractor_0", "target"]
    start = np.array([[0.2, -0.35, 0.77], [-0.1, -0.35, 0.77]])
    # 1. ok
    poses_ok = np.zeros((40, 2, 7))
    poses_ok[:, 0, :3] = start[0]
    poses_ok[:, 1, :3] = start[1] + [0.0, 0.0, 0.12]
    assert dex_plan.classify_pick_failure(poses_ok, labels, start, hold_frames=30) == "ok"

    # 2. distractor_moved
    poses_dist = poses_ok.copy()
    poses_dist[-1, 0, 0] += 0.05
    assert dex_plan.classify_pick_failure(poses_dist, labels, start, hold_frames=30) == "distractor_moved"

    # 3. dropped_during_lift
    poses_drop = poses_ok.copy()
    poses_drop[-5:, 1, 2] = start[1, 2] + 0.01
    assert dex_plan.classify_pick_failure(poses_drop, labels, start, hold_frames=30) == "dropped_during_lift"

    # 4. no_lift
    poses_none = np.zeros((40, 2, 7))
    poses_none[:, 0, :3] = start[0]
    poses_none[:, 1, :3] = start[1]
    assert dex_plan.classify_pick_failure(poses_none, labels, start, hold_frames=30) == "no_lift"

    # 5. empty_trajectory
    assert dex_plan.classify_pick_failure(np.zeros((0, 2, 7)), labels, start) == "empty_trajectory"


def test_plugin_module_exports_and_temperature_sampling():
    from scripts.datagen.plugins import g1d_pick_anything_sharpa_wave as plugin

    assert plugin.TASK == "g1d_pick_anything"
    assert plugin.ACCEPTANCE == "pick_anything_sharpa_wave_v1"
    assert plugin.STEP_LIM == 900
    assert hasattr(plugin, "Episode")
    assert hasattr(plugin, "audit")

    # Deterministic softmax sampling with rng
    payload = _make_cylinder_affordance()
    planner = dex_plan.DexHandAffordancePlanner()
    c1 = planner.plan_grasps(
        payload, [0.0, -0.35, 0.82], [1, 0, 0, 0], sample_temperature=0.2, rng=np.random.default_rng(42), top_k=6
    )
    c2 = planner.plan_grasps(
        payload, [0.0, -0.35, 0.82], [1, 0, 0, 0], sample_temperature=0.2, rng=np.random.default_rng(42), top_k=6
    )
    assert [c.grasp_id for c in c1] == [c.grasp_id for c in c2]
    assert aff.SHARPA_WAVE_DOF == 22


def test_tripod_antipodal_flip_and_topdown_wrist_clearance_preference():
    # Non-symmetric small box with a single tripod_pinch grasp -> planner expands 180-deg antipodal flip
    payload = _make_small_box_affordance()
    pinch_g = next(g for g in payload["grasps"]["sharpa_wave"] if g["grasp_type"] == "tripod_pinch")
    slim = dict(payload, symmetry={"z_axis": "none"}, grasps={"sharpa_wave": [pinch_g]})
    planner = dex_plan.DexHandAffordancePlanner(table_clear=0.015)
    cands = planner.plan_grasps(slim, [0.0, -0.35, 0.77], [1, 0, 0, 0], table_z=0.75, top_k=8)
    ids = [c.grasp_id for c in cands]
    assert any(gid.endswith("_f") for gid in ids), f"expected 180-deg antipodal flip in {ids}"

    # Top-down high-wrist tripod_pinch outranks 45-deg tilted low-wrist tripod_pinch on a flat 2.5 cm object
    g_top = dict(
        pinch_g,
        id="sw_top",
        verified=True,
        sim_score=0.90,
        position=[0.0, 0.0, 0.005],
        wrist_position=[0.0, 0.0, 0.16],
        approach_dir=[0.0, 0.0, -1.0],
        quaternion_wxyz=[0.70710678, 0.0, 0.70710678, 0.0],
    )
    # Build a valid SO(3) semantic frame for 45-deg tilted approach [0, 0.707, -0.707]
    r_tilt = np.array([[0.0, -1.0, 0.0], [0.70710678, 0.0, 0.70710678], [-0.70710678, 0.0, 0.70710678]])
    from scipy.spatial.transform import Rotation

    q_xyzw = Rotation.from_matrix(r_tilt).as_quat()
    g_tilt = dict(
        pinch_g,
        id="sw_tilt",
        verified=True,
        sim_score=0.98,
        position=[0.0, 0.0, 0.005],
        wrist_position=[0.0, -0.08, 0.085],
        approach_dir=[0.0, 0.70710678, -0.70710678],
        quaternion_wxyz=[float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])],
    )
    flat_payload = dict(payload, symmetry={"z_axis": "none"}, grasps={"sharpa_wave": [g_tilt, g_top]})
    ranked = planner.plan_grasps(flat_payload, [0.0, -0.35, 0.728], [1, 0, 0, 0], table_z=0.715, top_k=8)
    assert len(ranked) >= 1
    assert ranked[0].grasp_id.startswith("sw_top")


def test_selected_grasp_live_tracking_and_route_a_multitask_plugins():
    from pathlib import Path

    import yaml

    from scripts.datagen import early_abort
    from scripts.datagen.plugins import (
        g1d_handover_anything_sharpa_wave as ho_wave,
        g1d_pick_anything_sharpa_wave as pick_wave,
        g1d_place_anything_sharpa_wave as place_wave,
        g1d_put_anything_in_sharpa_wave as put_wave,
    )

    # 1. All 4 Route A Sharpa Wave plugins export expected contracts & are registered in early_abort
    assert pick_wave.TASK == "g1d_pick_anything"
    assert place_wave.TASK == "g1d_place_anything" and place_wave.KIND == "support"
    assert put_wave.TASK == "g1d_put_anything_in" and put_wave.KIND == "container"
    assert ho_wave.TASK == "g1d_handover_anything" and ho_wave.KIND == "support"
    assert "scripts.datagen.plugins.g1d_pick_anything_sharpa_wave" in early_abort.PICK
    assert "scripts.datagen.plugins.g1d_place_anything_sharpa_wave" in early_abort.PLACE
    assert "scripts.datagen.plugins.g1d_put_anything_in_sharpa_wave" in early_abort.PLACE
    assert "scripts.datagen.plugins.g1d_handover_anything_sharpa_wave" in early_abort.HANDOVER

    # 2. _record_selected_grasp + resolve_live_selected_grasp_world tracks rigid object motion + rotation
    info: dict = {}
    obj_pos0 = np.array([0.10, -0.38, 0.76], dtype=np.float64)
    obj_quat0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    grasp0 = np.array([0.12, -0.38, 0.79], dtype=np.float64)
    dex_plan._record_selected_grasp(info, grasp0, obj_pos0, obj_quat0)
    assert np.allclose(info["selected_grasp_local"], [0.02, 0.0, 0.03], atol=1e-6)

    # Rotate object +90 deg around Z and lift +0.15 m
    q_z90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=np.float64)
    obj_pos1 = obj_pos0 + np.array([0.0, 0.0, 0.15])

    class _LM:
        def get_instance_pose(self, env_idx, label="target"):
            return obj_pos1, q_z90

    class _SM:
        layout_manager = _LM()

    class _Env:
        scene_manager = _SM()

    live = dex_plan.resolve_live_selected_grasp_world(_Env(), info)
    assert live is not None
    # Local (+0.02, 0, +0.03) rotated +90 deg around Z -> (0, +0.02, +0.03)
    np.testing.assert_allclose(live, obj_pos1 + np.array([0.0, 0.02, 0.03]), atol=1e-6)

    # 3. Unobstructed Sharpa start pose overrides cover all 6 shoulder joints + both elbows
    repo_root = Path(__file__).resolve().parents[2]
    req_keys = {
        "left_shoulder_pitch_joint",
        "right_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "right_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "right_shoulder_yaw_joint",
        "left_elbow_joint",
        "right_elbow_joint",
    }
    for fname in ("g1d_blocks_studio_wuji_hand2_1_with_glove.yml",):
        cfg = yaml.safe_load((repo_root / "env_cfg/robot" / fname).read_text())
        init_pos = cfg["robots"][0]["init_joint_pos"]
        assert req_keys.issubset(init_pos.keys()), f"{fname} missing explicit arm init keys"
        assert init_pos["left_shoulder_roll_joint"] == -init_pos["right_shoulder_roll_joint"]
        assert init_pos["left_shoulder_yaw_joint"] == -init_pos["right_shoulder_yaw_joint"]


def test_carry_waist_yaw_and_handover_taker_pinch_planner():
    from scipy.spatial.transform import Rotation

    # 1. Cross-midline waist yaw turns torso toward receptacle (+yaw = left/-X, -yaw = right/+X)
    yaw_l_to_r = dex_plan.compute_carry_waist_yaw("left", target_x=0.10, cur_waist_yaw=0.05)
    assert yaw_l_to_r < -0.45  # left arm reaching +0.10 turns torso right (-yaw)
    yaw_r_to_l = dex_plan.compute_carry_waist_yaw("right", target_x=-0.12, cur_waist_yaw=-0.05)
    assert yaw_r_to_l > 0.45  # right arm reaching -0.12 turns torso left (+yaw)

    # Narrow rectangular support that only fits the bar at rel_yaw ~ 0 constrains waist rotation
    narrow_rec = {"region": {"center": [0.0, 0.0], "half": [0.10, 0.035], "radius": 0.035}, "floor": 0.01, "rim": 0.01}
    yaw_narrow = dex_plan.compute_carry_waist_yaw(
        "left", target_x=0.10, cur_waist_yaw=0.0, rec_geom=narrow_rec, obj_size=[0.14, 0.03, 0.03], rel_yaw_now=0.0
    )
    assert abs(yaw_narrow) < abs(yaw_l_to_r)

    # 2. Handover taker pinch planner: horizontal bar held by left giver near -X end -> right taker grabs +X free end
    obj_pos = np.array([0.0, -0.37, 0.92])
    obj_rot = Rotation.identity()
    ext = np.array([0.14, 0.032, 0.045])  # long along X, narrow along Y
    # Simulated left giver fingers hovering around left end (-0.045, -0.37, 0.94..1.05)
    giver_pts_left = np.array(
        [
            [-0.045, -0.37, 0.94],
            [-0.055, -0.37, 1.00],
            [-0.080, -0.37, 1.08],
        ]
    )
    plan_r = dex_plan.plan_handover_taker_pinch(
        obj_pos, obj_rot, ext, taker_side="right", giver_link_pts=giver_pts_left, min_clash_gap=0.044
    )
    assert plan_r is not None
    assert plan_r.min_gap >= 0.044
    assert plan_r.wrist_pos[0] > obj_pos[0]  # right taker on +X free end
    assert plan_r.preshape_q.shape == (22,) and plan_r.target_q.shape == (22,)

    # Mirror: right giver holding +X end -> left taker grabs -X free end
    giver_pts_right = giver_pts_left.copy()
    giver_pts_right[:, 0] *= -1.0
    plan_l = dex_plan.plan_handover_taker_pinch(
        obj_pos, obj_rot, ext, taker_side="left", giver_link_pts=giver_pts_right, min_clash_gap=0.044
    )
    assert plan_l is not None
    assert plan_l.min_gap >= 0.044
    assert plan_l.wrist_pos[0] < obj_pos[0]

    # Tall object where top is crowded by giver -> selects lower_side_pinch cleanly
    tall_ext = np.array([0.11, 0.032, 0.11])
    giver_top_dense = np.array([[x, -0.37, z] for x in (-0.04, 0.0, 0.04) for z in (0.96, 1.01, 1.06)])
    plan_tall = dex_plan.plan_handover_taker_pinch(
        obj_pos, obj_rot, tall_ext, taker_side="right", giver_link_pts=giver_top_dense, min_clash_gap=0.044
    )
    assert plan_tall is not None
    assert plan_tall.mode == "lower_side_pinch"
    assert plan_tall.min_gap >= 0.044

    # IK filter rejecting all poses returns None
    assert (
        dex_plan.plan_handover_taker_pinch(obj_pos, obj_rot, ext, taker_side="right", ik_fn=lambda _p, _r: (False, 1.0))
        is None
    )


def test_handover_taker_wide_bottle_power_wrap_and_quad_pinch():
    from scipy.spatial.transform import Rotation

    from scripts.objects import affordance_dexhand as dex_aff

    kin = dex_aff.get_sharpa_kinematics()
    obj_pos = np.array([-0.015, -0.37, 0.92])
    obj_rot = Rotation.identity()
    # Wide cylindrical bottle/corn profile (144 mm long, 59 mm diameter)
    bottle_ext = np.array([0.144, 0.059, 0.058])
    giver_pts_left = np.array([[-0.065, -0.37, 0.96], [-0.075, -0.37, 1.02], [-0.095, -0.37, 1.10]])

    # 1. Both right and left takers select 4-finger equator quad_pinch on wide bottles with clash clearance
    for side, g_pts in (("right", giver_pts_left), ("left", giver_pts_left * np.array([-1.0, 1.0, 1.0]))):
        pos_s = obj_pos * np.array([-1.0 if side == "left" else 1.0, 1.0, 1.0])
        plan = dex_plan.plan_handover_taker_pinch(
            pos_s, obj_rot, bottle_ext, taker_side=side, giver_link_pts=g_pts, min_clash_gap=0.044
        )
        assert plan is not None
        assert plan.grasp_type == "quad_pinch"
        assert plan.mode.startswith("free_end_quad_")
        assert plan.min_gap >= 0.044
        pads_w = kin.elastomer_pads(plan.preshape_q, side=side)
        th_y = float((plan.wrist_pos + plan.wrist_rot.apply(pads_w["thumb"][0]))[1] - pos_s[1])
        ix_y = float((plan.wrist_pos + plan.wrist_rot.apply(pads_w["index"][0]))[1] - pos_s[1])
        # Opposing pads straddle the bottle centerline on opposite sides with wide total opening > bottle width
        assert th_y * ix_y < 0.0
        assert abs(th_y - ix_y) >= bottle_ext[1] + 0.012

    # 1b. Very long wide cylinder (19.1 cm cucumber) prefers 5-finger power_cylindrical wrap over cantilever end-pinch
    cuc_ext = np.array([0.191, 0.059, 0.058])
    plan_cuc = dex_plan.plan_handover_taker_pinch(
        obj_pos, obj_rot, cuc_ext, taker_side="right", giver_link_pts=giver_pts_left, min_clash_gap=0.044
    )
    assert plan_cuc is not None
    assert plan_cuc.grasp_type == "power_cylindrical"
    assert plan_cuc.mode == "free_end_power_wrap"
    assert plan_cuc.min_gap >= 0.044

    # 2. When side/overhead pinches are excluded (chest-side wrist only), falls back to desk-safe 5-finger wrap
    for side, g_pts in (("right", giver_pts_left), ("left", giver_pts_left * np.array([-1.0, 1.0, 1.0]))):
        pos_s = obj_pos * np.array([-1.0 if side == "left" else 1.0, 1.0, 1.0])
        plan_wrap = dex_plan.plan_handover_taker_pinch(
            pos_s,
            obj_rot,
            bottle_ext,
            taker_side=side,
            giver_link_pts=g_pts,
            min_clash_gap=0.044,
            ik_fn=lambda w_pos, _w_rot, ox=float(pos_s[0]), oy=float(pos_s[1]), oz=float(pos_s[2]): (
                float(w_pos[1]) > oy + 0.05 and float(w_pos[2]) >= oz + 0.03 and abs(float(w_pos[0]) - ox) <= 0.08,
                0.0,
            ),
        )
        assert plan_wrap is not None
        assert plan_wrap.mode == "free_end_power_wrap"
        assert plan_wrap.grasp_type == "power_cylindrical"
        assert plan_wrap.thumb_first_joints == 5
        assert plan_wrap.min_gap >= 0.044
        assert plan_wrap.wrist_pos[2] > pos_s[2] + 0.03
        obj_bot = float(pos_s[2]) - 0.5 * float(bottle_ext[2])
        rm = plan_wrap.wrist_rot.as_matrix()
        for q_hand in (plan_wrap.preshape_q, plan_wrap.target_q):
            p0, p1, r = kin.link_capsules(q_hand, side=side)
            min_z = float(
                min(
                    np.min((p0 @ rm.T + plan_wrap.wrist_pos)[:, 2] - r),
                    np.min((p1 @ rm.T + plan_wrap.wrist_pos)[:, 2] - r),
                )
            )
            assert min_z >= obj_bot - 0.011

    # 3. _taker_pinch_qpos closes symmetrically along the FK manifold (no thumb_ip inversion skew)
    gaps = []
    for w_mm in (0.058, 0.038, 0.018):
        q_pre, q_tgt = dex_plan._taker_pinch_qpos(w_mm, "right", kin, quad=True, squeeze_m=0.018)
        assert all(abs(q_tgt[i]) <= dex_aff.MCP_AA_SAFE_LIMIT + 1e-9 for i in dex_aff.MCP_AA_INDICES)
        # Ring finger recruited parallel to middle (not tucked to PIP=1.50 rad)
        assert q_pre[13] == pytest.approx(q_pre[9], abs=1e-6)
        assert q_pre[15] < 0.25 and q_tgt[13] == pytest.approx(q_tgt[9], abs=1e-6)
        pads = kin.elastomer_pads(q_tgt, side="right")
        d_ix = float(np.linalg.norm(pads["thumb"][0] - pads["index"][0]))
        d_mi = float(np.linalg.norm(pads["thumb"][0] - pads["middle"][0]))
        assert abs(d_ix - d_mi) < 0.004
        gaps.append(0.5 * (d_ix + d_mi))
    assert gaps[0] > gaps[1] > gaps[2]

    # 4. Compact 10.4 cm potato crowded from above on giver's half still yields a collision-free taker plan
    potato_ext = np.array([0.104, 0.046, 0.036])
    giver_dense_top = np.array([[x, -0.37, z] for x in (0.015, 0.045, 0.075) for z in (0.94, 0.99, 1.04)])
    plan_potato = dex_plan.plan_handover_taker_pinch(
        np.array([0.015, -0.37, 0.92]),
        obj_rot,
        potato_ext,
        taker_side="left",
        giver_link_pts=giver_dense_top,
        min_clash_gap=0.044,
    )
    assert plan_potato is not None
    assert plan_potato.min_gap >= 0.044


def test_real_lift_limits_speed_and_center_biased_placement():
    from scripts.dexhands import pour_beans_sharpa as pbs
    from scripts.g1d import wholebody_demo as wb
    from scripts.objects import place_anything as pa

    # 1. Lift limits & speed strictly obey CONTRACT.md / motion.py real robot bounds
    assert pbs.LIFT_VMAX <= wb.REAL_LIFT_VMAX
    assert 0.0 <= float(pbs.LIFT_LIMITS[0, 0]) < float(pbs.LIFT_LIMITS[0, 1]) <= 0.42
    assert 0.0 <= float(dex_plan.LIFT_LIMITS[0, 0]) < float(dex_plan.LIFT_LIMITS[0, 1]) <= 0.42

    # 2. Wholebody posture caps lift_grasp <= 0.28 so >= 0.13 m lift stroke always fits below 0.42 m
    p_tall = dex_plan.compute_wholebody_posture("tripod_pinch", [0.10, -0.40], 0.84, [0.0, 0.0], 0.05, wrist_z=1.30)
    assert float(p_tall.lift_grasp[0]) <= 0.28 + 1e-9
    assert float(p_tall.lift_up[0]) <= 0.42
    assert float(p_tall.lift_up[0] - p_tall.lift_grasp[0]) >= 0.13 - 1e-6

    # 3. _center_biased_spot stays strictly inside region and moves closer to center than pa.spot_toward
    rec_geom = {"region": {"center": [0.01, -0.02], "half": [0.10, 0.08], "radius": 0.08}, "floor": 0.01, "rim": 0.01}
    obj_size = [0.04, 0.04, 0.06]
    toward = [0.50, 0.40]
    edge = pa.spot_toward(rec_geom, obj_size, 0.0, toward)
    sup_spot = dex_plan._center_biased_spot(rec_geom, obj_size, 0.0, toward, "support")
    cnt_spot = dex_plan._center_biased_spot(rec_geom, obj_size, 0.0, toward, "container")
    center = np.array(rec_geom["region"]["center"])
    assert pa.in_region(rec_geom, sup_spot)
    assert pa.in_region(rec_geom, cnt_spot)
    assert np.linalg.norm(np.array(cnt_spot) - center) < np.linalg.norm(np.array(sup_spot) - center)
    assert np.linalg.norm(np.array(sup_spot) - center) < np.linalg.norm(np.array(edge) - center)


def test_manifold_pinch_closure_has_no_thumb_ip_inversion_across_widths():
    kin = dex_aff.get_sharpa_kinematics()
    geom = kin.tripod_pinch_geometry()
    for side in ("left", "right"):
        prev_gap = float("inf")
        for w_m in (0.068, 0.050, 0.035, 0.022, 0.012):
            _, q_firm = dex_plan._taker_pinch_qpos(
                w_m, side, kin, quad=False, squeeze_m=0.012 if w_m < 0.035 else 0.015, distal_curl=0.04
            )
            pads = kin.elastomer_pads(q_firm, side=side)
            cls_ax = (dex_aff.HAND_MIRROR_Y @ geom.closing_axis) if side == "right" else geom.closing_axis
            signed_gap = float(-np.dot(pads["thumb"][0] - pads["index"][0], cls_ax))
            opp_dot = float(np.dot(pads["thumb"][1], pads["index"][1]))
            # Strong antipodal opposition preserved across all widths (old +preload bug dropped opp_dot to -0.45)
            assert opp_dot <= -0.75, f"side={side} w={w_m} opp_dot={opp_dot}"
            # Monotonic non-increasing clearance (narrow 12 mm never opens wider than 22 mm!)
            assert signed_gap <= prev_gap + 1e-4, f"side={side} w={w_m} gap={signed_gap} > {prev_gap}"
            prev_gap = signed_gap


def test_collect_scene_obstacles_uses_tight_aabbs_not_giant_spheres():
    class _LM:
        def get_instance_pose(self, env_idx, label):
            if label == "receptacle":
                return np.array([0.0, -0.40, 0.76]), np.array([1.0, 0.0, 0.0, 0.0])
            raise KeyError(label)

        def get_instance_extents(self, env_idx, label):
            return np.array([0.24, 0.16, 0.02])

    class _SM:
        layout_manager = _LM()

    class _Env:
        scene_manager = _SM()

        def entries(self, idx=0):
            return {"target": {}, "receptacle": {"physics": {"size": [0.24, 0.16, 0.02]}}}

    # Patch sd.Robot.object directly to verify AABB calculation independent of Isaac Sim
    from unittest.mock import patch

    from scipy.spatial.transform import Rotation

    from scripts.g1d import scripted_demo as sd

    with patch.object(
        sd.Robot,
        "object",
        return_value=(np.array([0.0, -0.40, 0.76]), Rotation.identity(), np.array([0.24, 0.16, 0.02]), 0.75, 0.77),
    ):
        obs = dex_plan._collect_scene_obstacles(_Env(), exclude_label="target")
    assert len(obs) == 1
    assert "min" in obs[0] and "max" in obs[0]
    height = float(obs[0]["max"][2] - obs[0]["min"][2])
    assert height == pytest.approx(0.02, abs=1e-6)
    # A point 5 cm above the flat book must NOT collide (old 14 cm sphere falsely blocked it!)
    assert not dex_plan._collides_obstacles([np.array([0.0, -0.40, 0.82])], obs, margin=0.015)


def test_wide_pinch_preshape_clears_thumb_without_shifting_closed_center():
    kin = dex_aff.get_sharpa_kinematics()
    geom = kin.tripod_pinch_geometry()
    for side in ("left", "right"):
        cls_ax = (dex_aff.HAND_MIRROR_Y @ geom.closing_axis) if side == "right" else geom.closing_axis
        c_pinch = (dex_aff.HAND_MIRROR_Y @ geom.pinch_center) if side == "right" else geom.pinch_center
        for w_m in (0.015, 0.030, 0.046, 0.060, 0.065):
            q_pre, q_tgt = dex_plan._taker_pinch_qpos(w_m, side, kin, quad=(w_m >= 0.044), clear_m=0.028)
            pads_pre = kin.elastomer_pads(q_pre, side=side)
            pads_tgt = kin.elastomer_pads(q_tgt, side=side)
            th_pre = float(-np.dot(pads_pre["thumb"][0] - c_pinch, cls_ax))
            fg_pre = float(np.dot(0.5 * (pads_pre["index"][0] + pads_pre["middle"][0]) - c_pinch, cls_ax))
            # Strictly positive preshape clearance on BOTH thumb and fingers (old clear_m=0.018 had th_pre < 0.5*w_m!)
            assert th_pre > 0.5 * w_m + 0.0015, f"thumb collides side={side} w={w_m}: th_pre={th_pre:.4f}"
            assert fg_pre > 0.5 * w_m + 0.008, f"fingers tight side={side} w={w_m}: fg_pre={fg_pre:.4f}"
            # Closed target stays bracketed across c_pinch (zero one-sided off-center push-out)
            th_tgt = float(np.dot(pads_tgt["thumb"][0] - c_pinch, cls_ax))
            fg_tgt = float(np.dot(0.5 * (pads_tgt["index"][0] + pads_tgt["middle"][0]) - c_pinch, cls_ax))
            if w_m >= 0.030:
                assert th_tgt < 0.0 < fg_tgt, f"not bracketed side={side} w={w_m}: th={th_tgt} fg={fg_tgt}"
            assert abs(0.5 * (th_tgt + fg_tgt)) < 0.010, f"off-center target side={side} w={w_m}"


def test_tighten_power_qpos_pulls_thumb_inward_for_cylindrical_and_hook():
    kin = dex_aff.get_sharpa_kinematics()
    for r_cyl in (0.035, 0.045):
        q_pre, q_tgt = dex_aff.power_cylindrical_qpos(r_cyl, kin)
        cyl_c = dex_aff.PALM_SURFACE_POINT + (r_cyl + 0.001) * dex_aff.PALM_NORMAL_AXIS
        q_tight = dex_plan._tighten_power_qpos(q_pre, q_tgt, q_tgt, 0.12, "left", kin)
        # Thumb joints 2 and 4 must close negatively (smaller than target), not open positively
        assert q_tight[2] < q_tgt[2]
        assert q_tight[4] < q_tgt[4]
        p0 = kin.elastomer_pads(q_tgt, side="left")["thumb"][0] - cyl_c
        p1 = kin.elastomer_pads(q_tight, side="left")["thumb"][0] - cyl_c
        r0 = float(np.linalg.norm(p0 - np.dot(p0, dex_aff.PALM_THUMB_AXIS) * dex_aff.PALM_THUMB_AXIS))
        r1 = float(np.linalg.norm(p1 - np.dot(p1, dex_aff.PALM_THUMB_AXIS) * dex_aff.PALM_THUMB_AXIS))
        assert r1 < r0 - 0.001, f"thumb failed to tighten inward for r={r_cyl}: {r0:.4f} -> {r1:.4f}"
        assert np.all(np.abs(q_tight[list(dex_plan.MCP_AA_INDICES)]) <= dex_plan.MCP_AA_SAFE_LIMIT + 1e-9)


def test_adapt_qpos_for_scale_widens_preshape_when_upscaled():
    kin = dex_aff.get_sharpa_kinematics()
    q_pre0, q_tgt0 = dex_aff.tripod_pinch_qpos(0.045, kin)
    q_pre_big, q_tgt_big = dex_plan.adapt_qpos_for_scale(q_pre0, q_tgt0, 0.045, 0.045 * 1.25, side="left", kin=kin)
    p0 = kin.elastomer_pads(q_pre0, side="left")
    p1 = kin.elastomer_pads(q_pre_big, side="left")
    gap0 = float(np.linalg.norm(p0["thumb"][0] - p0["index"][0]))
    gap1 = float(np.linalg.norm(p1["thumb"][0] - p1["index"][0]))
    assert gap1 > gap0 + 0.002, f"preshape did not widen on DR upscale: {gap0:.4f} -> {gap1:.4f}"
    assert np.all(q_pre_big >= kin.lower["left"] - 1e-6)
    assert np.all(q_pre_big <= kin.upper["left"] + 1e-6)


def test_dexhand_planner_supports_wuji_hand2_2_and_3pose_adaptation():
    from scripts.objects.test_affordance_dexhand import _make_cylinder_mesh

    v_cyl, f_cyl = _make_cylinder_mesh(radius=0.036, height=0.12)
    payload = dex_aff.annotate_mesh_dexhand(
        v_cyl, f_cyl, asset_id="Rigid/cup/00002", hand="wuji_hand2_2", max_grasps=8, seed=0
    )
    planner = dex_plan.DexHandAffordancePlanner(hand="wuji_hand2_2")
    kin = dex_aff.get_dexhand_kinematics("wuji_hand2_2")
    cands = planner.plan_grasps(
        payload,
        [0.0, -0.35, 0.78],
        [1.0, 0.0, 0.0, 0.0],
        hand_side="left",
        scale=1.20,
        table_z=0.72,
        top_k=12,
    )
    assert len(cands) > 0
    for c in cands:
        assert c.hand_type == "wuji_hand2_2"
        assert c.ee_frame == "l_mount"
        assert c.qpos_pre is not None and c.qpos_grasp is not None and c.qpos_squeeze is not None
        assert c.qpos_pre.shape == (20,) and c.qpos_grasp.shape == (20,) and c.qpos_squeeze.shape == (20,)
        assert np.all(c.qpos_squeeze >= kin.lower["left"] - 1e-6)
        assert np.all(c.qpos_squeeze <= kin.upper["left"] + 1e-6)


def test_planners_accept_minimal_3pose_payloads_without_legacy_qpos_keys():
    from scripts.g1d import affordance_grasp as aff_g, affordance_wuji as wj_plan

    obj_pos = [0.0, -0.35, 0.78]
    obj_quat = [1.0, 0.0, 0.0, 0.0]
    verts, faces = _make_cylinder_mesh(radius=0.036, height=0.12)

    # 1. AffordancePlanner("sharpa_wave") on minimal 3-pose payload (left & right)
    sw_payload = dex_aff.annotate_mesh_dexhand(
        verts, faces, asset_id="Rigid/cup/00010", hand="sharpa_wave", max_grasps=6, seed=0
    )
    for g in sw_payload["grasps"]["sharpa_wave"]:
        for lk in ("preshape_qpos", "target_qpos", "contact_fingers"):
            g.pop(lk, None)
    assert aff.validate_affordance(sw_payload)[0] == []

    sw_planner = aff_g.AffordancePlanner(gripper_type="sharpa_wave")
    for side in ("left", "right"):
        cands = sw_planner.plan_grasps(sw_payload, obj_pos, obj_quat, hand_side=side, table_z=0.72, top_k=6)
        assert len(cands) > 0
        for c in cands:
            assert c.qpos_pre is not None and c.qpos_grasp is not None and c.qpos_squeeze is not None
            assert len(c.qpos_pre) == 22 and len(c.qpos_grasp) == 22 and len(c.qpos_squeeze) == 22

    # 2. WujiAffordancePlanner(hand="wuji_hand2_2") on minimal 3-pose payload (left & right)
    wj_payload = dex_aff.annotate_mesh_dexhand(
        verts, faces, asset_id="Rigid/cup/00011", hand="wuji_hand2_2", max_grasps=6, seed=0
    )
    for g in wj_payload["grasps"]["wuji_hand2_2"]:
        for lk in ("preshape_qpos", "target_qpos", "contact_fingers"):
            g.pop(lk, None)
    assert aff.validate_affordance(wj_payload)[0] == []

    wj_planner = wj_plan.WujiAffordancePlanner(hand="wuji_hand2_2")
    for side in ("left", "right"):
        cands = wj_planner.plan_grasps(wj_payload, obj_pos, obj_quat, hand_side=side, table_z=0.72, top_k=6)
        assert len(cands) > 0
        for c in cands:
            assert c.qpos_pre is not None and c.qpos_grasp is not None and c.qpos_squeeze is not None
            assert len(c.qpos_pre) == 20 and len(c.qpos_grasp) == 20 and len(c.qpos_squeeze) == 20


def _make_dex_affordance_mock_env(
    monkeypatch,
    spec,
    *,
    obj_pos: tuple[float, float, float] = (-0.15, -0.40, 0.80),
    obj_ext: tuple[float, float, float] = (0.04, 0.04, 0.06),
    rec_pos: tuple[float, float, float] = (0.12, -0.38, 0.76),
    affordance_payload: dict | None = None,
    tactile_fn=None,
):
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from scripts.g1d import scripted_demo as sd

    dof = int(spec.dof)
    arm_state = {"left_arm_joint_state": np.zeros(7), "right_arm_joint_state": np.zeros(7)}
    obj_pos_arr = np.asarray(obj_pos, dtype=np.float64)
    obj_ext_arr = np.asarray(obj_ext, dtype=np.float64)
    rec_pos_arr = np.asarray(rec_pos, dtype=np.float64)

    class MockArm:
        REACH = np.zeros(3, dtype=np.float64)
        rest = None

        def __init__(self, env, r):
            self.robot = r
            self.arm_key = r.arm_name
            self.grip_key = r.gripper_name
            self.cols = list(range(7))
            self.key = SimpleNamespace(
                data=SimpleNamespace(
                    soft_joint_pos_limits=np.array(
                        [[[-3.14, 3.14]] * 7],
                        dtype=np.float64,
                    )
                )
            )
            self._pos = np.array([-0.20 if self.arm_key.startswith("left") else 0.20, -0.35, 0.90], dtype=np.float64)
            self._rot = Rotation.identity()

        def q(self):
            return arm_state[self.arm_key].copy()

        def pose(self):
            return self._pos.copy(), self._rot

        def grasp_point(self):
            return self._pos + self._rot.apply(self.REACH)

        def ik(self, point, rot_t, smooth=False):
            self._rot = rot_t
            self._pos = np.asarray(point, dtype=np.float64) - self._rot.apply(self.REACH)
            return np.zeros(7, dtype=np.float64)

    class MockReach:
        def __init__(self, arm):
            self.arm = arm
            self.base = np.eye(4, dtype=np.float64)
            self.lim = np.tile(np.array([-3.0, 3.0], dtype=np.float64), (7, 1))

        def solve(self, point, rot_t, q_seed=None, iters=120):
            return np.zeros(7, dtype=np.float64), 0.002, 1.0

    monkeypatch.setattr(sd, "Arm", MockArm)
    monkeypatch.setattr(sd, "Reach", MockReach)

    def _mock_robot_object(dummy, label):
        if label == "target":
            return (
                obj_pos_arr.copy(),
                Rotation.identity(),
                obj_ext_arr.copy(),
                float(obj_pos_arr[2] - 0.5 * obj_ext_arr[2]),
                0.2,
            )
        if label == "receptacle":
            return (
                rec_pos_arr.copy(),
                Rotation.identity(),
                np.array([0.22, 0.18, 0.04], dtype=np.float64),
                float(rec_pos_arr[2] - 0.02),
                1.0,
            )
        raise KeyError(label)

    monkeypatch.setattr(sd.Robot, "object", _mock_robot_object)
    from scripts.g1d import affordance_grasp as aff_g

    monkeypatch.setattr(aff_g, "_rollout_step_ik", lambda *a, **k: (0.002, 1.0))

    r_l = SimpleNamespace(
        type="target",
        config_key="left",
        robot_name=spec.name,
        asset_name=spec.name,
        arm_name="left_arm_joint_state",
        gripper_name="left_ee_joint_state",
        body_dims={"waist_joint_state": 2, "lift_joint_state": 1},
    )
    r_r = SimpleNamespace(
        type="target",
        config_key="right",
        robot_name=spec.name,
        asset_name=spec.name,
        arm_name="right_arm_joint_state",
        gripper_name="right_ee_joint_state",
    )
    rm_kwargs = dict(
        robot_list=[r_l, r_r],
        process_name=lambda n: n,
        get_body_state=lambda r, env_idx_list=None: {0: {"waist_joint_state": [0.0, 0.0], "lift_joint_state": [0.05]}},
        get_hand_state=lambda r, env_idx_list=None: {0: {"ee_joint_state": np.zeros(dof, dtype=np.float64)}},
    )
    if tactile_fn is not None:
        rm_kwargs["get_tactile_contact"] = tactile_fn
    rm = SimpleNamespace(**rm_kwargs)
    lm = SimpleNamespace(
        get_instance_pose=lambda env_idx, label=None: (
            (obj_pos_arr.copy(), np.array([1.0, 0.0, 0.0, 0.0]))
            if label == "target"
            else (rec_pos_arr.copy(), np.array([1.0, 0.0, 0.0, 0.0]))
        ),
        get_instance_extents=lambda env_idx, label=None: (
            obj_ext_arr.copy() if label == "target" else np.array([0.22, 0.18, 0.04])
        ),
    )
    target_entry = {"scale": 1.0, "physics": {"mass": 0.2}}
    if affordance_payload is not None:
        target_entry["affordance"] = affordance_payload
    rec_entry = {
        "receptacle": {
            "region": {"center": [0.0, 0.0], "half": [0.08, 0.07], "radius": 0.07},
            "floor": 0.0,
            "rim": 0.02,
            "top": 0.02,
            "bottom": -0.02,
        }
    }
    env = SimpleNamespace(
        robot_manager=rm,
        scene_manager=SimpleNamespace(layout_manager=lm),
        entries=lambda env_idx=0: {"target": target_entry, "receptacle": rec_entry},
        cfg=SimpleNamespace(robot={"robots": [{"robot_name": spec.name}]}),
    )
    return env


def test_custom_6dof_and_22dof_dexhand_pick_place_put_both_arms_and_fallbacks(monkeypatch):
    from dataclasses import replace

    from scripts.dexhands.hand_registry import (
        DEXHAND_REGISTRY,
        INSPIRE_RH56DFTP_SPEC,
        SHARPA_WAVE_SPEC,
        register_dexhand_spec,
    )
    from scripts.g1d import affordance_grasp as aff_g

    custom6 = replace(
        INSPIRE_RH56DFTP_SPEC,
        name="custom_inspire6_probe",
        aliases=("custom_inspire6_probe",),
    )
    custom22 = replace(
        SHARPA_WAVE_SPEC,
        name="custom_sharpa22_probe",
        aliases=("custom_sharpa22_probe",),
    )
    register_dexhand_spec(custom6)
    register_dexhand_spec(custom22)
    try:
        # 1. Custom 6-DoF hand on BOTH left & right arms across pick/place/put_in (fallback_pinch & chosen is None)
        for side, obj_x in (("left", -0.15), ("right", 0.15)):
            # 1a. fallback_pinch path (compact narrow box, no affordance.json)
            for fn_name, fn in (
                ("pick", aff_g.pick_anything_affordance_actions),
                ("place", aff_g.place_anything_affordance_actions),
                ("put_in", aff_g.put_anything_in_affordance_actions),
            ):
                env_fb = _make_dex_affordance_mock_env(
                    monkeypatch,
                    custom6,
                    obj_pos=(obj_x, -0.40, 0.79),
                    obj_ext=(0.04, 0.04, 0.06),
                )
                info_fb: dict = {}
                acts_fb = list(fn(env_fb, info_out=info_fb))
                assert len(acts_fb) > 20, (side, fn_name)
                assert len(acts_fb[0]["left_ee_joint_state"]) == 6
                assert len(acts_fb[0]["right_ee_joint_state"]) == 6
                assert info_fb["hand_name"] == "custom_inspire6_probe"
                assert info_fb["hand_side"] == side
                assert info_fb["grasp_id"] == "fallback_pinch"
                assert "stage_attribution" in info_fb and info_fb["stage_attribution"]["ok"] is True
                assert hasattr(env_fb, "_dexhand_stage_summary") and env_fb._dexhand_stage_summary.ok is True

            # 1b. chosen is None path (wide/tall object bypassing fallback_pinch, no affordance.json)
            for fn_name, fn in (
                ("pick", aff_g.pick_anything_affordance_actions),
                ("place", aff_g.place_anything_affordance_actions),
                ("put_in", aff_g.put_anything_in_affordance_actions),
            ):
                env_none = _make_dex_affordance_mock_env(
                    monkeypatch,
                    custom6,
                    obj_pos=(obj_x, -0.40, 0.84),
                    obj_ext=(0.11, 0.11, 0.16),
                )
                info_none: dict = {}
                acts_none = list(fn(env_none, info_out=info_none))
                assert len(acts_none) > 20, (side, fn_name)
                assert len(acts_none[0]["left_ee_joint_state"]) == 6
                assert len(acts_none[0]["right_ee_joint_state"]) == 6
                assert info_none["hand_name"] == "custom_inspire6_probe"
                assert info_none["hand_side"] == side
                assert info_none["execution_mode"] == "fallback_dexhand"
                assert "stage_attribution" in info_none and info_none["stage_attribution"]["ok"] is True
                assert hasattr(env_none, "_dexhand_stage_summary") and env_none._dexhand_stage_summary.ok is True

        # 1c. Early close during chosen is None fallback still emits lift via try...finally
        env_early = _make_dex_affordance_mock_env(
            monkeypatch,
            custom6,
            obj_pos=(0.15, -0.40, 0.84),
            obj_ext=(0.11, 0.11, 0.16),
        )
        info_early: dict = {}
        gen_early = aff_g.pick_anything_affordance_actions(env_early, info_out=info_early)
        for _ in range(400):
            next(gen_early)
            stages_seen = [o["stage"] for o in info_early.get("stage_attribution", {}).get("outcomes", [])]
            if "close_contact" in stages_seen:
                # Step a few ticks into the lift try...finally block, then close early
                for _ in range(10):
                    next(gen_early)
                break
        gen_early.close()
        assert "stage_attribution" in info_early
        assert "lift" in [o["stage"] for o in info_early["stage_attribution"]["outcomes"]]

        # 2. Custom 22-DoF hand (different name from sharpa_wave) routes to _GenericDexWholeBodySession
        env_22 = _make_dex_affordance_mock_env(
            monkeypatch,
            custom22,
            obj_pos=(0.15, -0.40, 0.84),
            obj_ext=(0.11, 0.11, 0.16),
        )
        info_22: dict = {}
        acts_22 = list(aff_g.pick_anything_affordance_actions(env_22, info_out=info_22))
        assert len(acts_22) > 20
        assert len(acts_22[0]["left_ee_joint_state"]) == 22
        assert info_22["execution_mode"] == "fallback_dexhand"
        assert info_22["stage_attribution"]["ok"] is True
    finally:
        DEXHAND_REGISTRY.pop("custom_inspire6_probe", None)
        DEXHAND_REGISTRY.pop("custom_sharpa22_probe", None)


def test_affordance_dexhand_consumes_repair_params_on_close_retry(monkeypatch):
    from scripts.dexhands.hand_registry import INSPIRE_RH56DFTP_SPEC
    from scripts.g1d import affordance_grasp as aff_g

    calls = {"n": 0}
    links = list(INSPIRE_RH56DFTP_SPEC.contact_links("right"))
    poses = np.tile(np.array([0.15, -0.40, 0.80, 1.0, 0.0, 0.0, 0.0], dtype=np.float64), (len(links), 1))

    def _tactile_fail_then_pass(_rb, env_idx_list=None):
        calls["n"] += 1
        if calls["n"] == 1:
            # First close attempt: zero force -> triggers E_NO_CONTACT -> RepairPolicy updates repair_params
            vecs = np.zeros((5, 3), dtype=np.float64)
        else:
            # Bounded retry: opposing thumb (+x) and index/middle (-x) contact forces -> E_OK
            vecs = np.array(
                [[3.0, 0.0, 0.2], [-3.0, 0.0, 0.2], [-2.5, 0.0, 0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                dtype=np.float64,
            )
        return {
            0: {
                "schema": "robodojo.native_normal_contact.v1",
                "link_names": links,
                "normal_force_world_N": vecs,
                "link_pose_wxyz": poses,
            }
        }

    env = _make_dex_affordance_mock_env(
        monkeypatch,
        INSPIRE_RH56DFTP_SPEC,
        obj_pos=(0.15, -0.40, 0.79),
        obj_ext=(0.04, 0.04, 0.06),
        tactile_fn=_tactile_fail_then_pass,
    )
    info: dict = {}
    acts = list(aff_g.pick_anything_affordance_actions(env, info_out=info))
    assert len(acts) > 30
    assert calls["n"] >= 2
    assert info["stage_attribution"]["retries"] >= 1
    assert info["stage_attribution"]["ok"] is True
    close_hist = [o for o in info["stage_attribution"]["outcomes"] if o["stage"] == "close_contact"]
    assert len(close_hist) == 2
    assert close_hist[0]["ok"] is False and close_hist[0]["code"] in ("E_NO_CONTACT", "E_LOW_OPPOSITION")
    assert close_hist[1]["ok"] is True and close_hist[1]["code"] == "E_OK"


def test_affordance_dexhand_fallback_settles_arm_and_manages_retry_exhausted(monkeypatch):
    from scripts.dexhands.hand_registry import INSPIRE_RH56DFTP_SPEC
    from scripts.g1d import affordance_grasp as aff_g

    env = _make_dex_affordance_mock_env(
        monkeypatch,
        INSPIRE_RH56DFTP_SPEC,
        obj_pos=(0.15, -0.40, 0.84),
        obj_ext=(0.11, 0.11, 0.16),
    )
    settle_calls = {"n": 0}
    orig_settle = dex_plan._settle_arm_closed_loop

    def _spy_settle(*args, **kwargs):
        settle_calls["n"] += 1
        return orig_settle(*args, **kwargs)

    monkeypatch.setattr(dex_plan, "_settle_arm_closed_loop", _spy_settle)

    info: dict = {}
    saw_descend_not_exhausted = False
    for _act in aff_g.pick_anything_affordance_actions(env, info_out=info):
        stages = [o["stage"] for o in info.get("dexhand_stage_outcomes", [])]
        if "descend" in stages and "lift" not in stages:
            assert env._dexhand_retry_exhausted is False
            saw_descend_not_exhausted = True

    assert saw_descend_not_exhausted is True
    assert settle_calls["n"] >= 1
    assert env._dexhand_retry_exhausted is True
    assert info["stage_attribution"]["ok"] is True, info["stage_attribution"]


def test_affordance_wuji_pos_err_proceeds_to_closure_and_prefers_alt_side_on_retry(monkeypatch):
    from types import SimpleNamespace

    from scripts.datagen import early_abort
    from scripts.dexhands import pour_beans_sharpa as pbs, x_anything_wuji as xaw
    from scripts.dexhands.hand_registry import WUJI_HAND2_2_SPEC
    from scripts.g1d import affordance_wuji as wj_plan, scripted_demo as sd

    # Build a mock env with HandArm offset on left side so attempt==0 hits pos_err=0.04 > 0.025
    env = _make_dex_affordance_mock_env(
        monkeypatch,
        WUJI_HAND2_2_SPEC,
        obj_pos=(-0.05, -0.40, 0.79),
        obj_ext=(0.04, 0.04, 0.06),
    )
    for rb in env.robot_manager.robot_list:
        rb.hand_limits = lambda side=rb.config_key: np.column_stack(
            [
                WUJI_HAND2_2_SPEC.load_joint_limits(side)[1],
                WUJI_HAND2_2_SPEC.load_joint_limits(side)[2],
            ]
        )

    class OffsetHandArm(sd.Arm):
        def __init__(self, e, r, reach=None):
            super().__init__(e, r)
            self.REACH = np.zeros(3, dtype=np.float64) if reach is None else np.asarray(reach, dtype=np.float64)
            self.hand_limits = r.hand_limits()

        def pose(self):
            p, rot = super().pose()
            if self.arm_key.startswith("left"):
                # Persistent 4 cm IK offset on left arm -> triggers pos_err=0.04 > 0.025 (descend:E_IK_UNREACHABLE)
                return p + np.array([0.04, 0.0, 0.0], dtype=np.float64), rot
            return p, rot

    monkeypatch.setattr(pbs, "HandArm", OffsetHandArm)
    monkeypatch.setattr(xaw, "default_wuji_limits", lambda side="left": np.tile([-1.5, 1.5], (20, 1)))
    monkeypatch.setattr(wj_plan, "_make_live_wuji_ik_filter", lambda _arm, **_kw: lambda *_: (True, 0.0))

    # Keep object un-lifted on attempt==0 (left) so attempt==1 runs on alternate side (right)
    from scripts.dexhands import x_anything_sharpa as xas

    orig_get_pose = env.scene_manager.layout_manager.get_instance_pose
    sides_seen: list[str] = []
    lifted = {"done": False}

    def _pose_with_lift(env_idx, label="target"):
        p, q = orig_get_pose(env_idx, label=label)
        if label == "target" and lifted["done"]:
            p = p + np.array([0.0, 0.0, 0.10], dtype=np.float64)
        return p, q

    env.scene_manager.layout_manager.get_instance_pose = _pose_with_lift
    monkeypatch.setattr(
        xas,
        "_target_geometry",
        lambda e: (
            _pose_with_lift(0, "target")[0],
            sd.from_wxyz(_pose_with_lift(0, "target")[1]),
            np.array([0.04, 0.04, 0.06], dtype=np.float64),
            0.76,
            0.2,
        ),
    )
    orig_lift_fn = xaw._lift_with_ceiling_protection

    def _lift_and_mark(sess, idx_arg, *args, **kwargs):
        if sess.robots[idx_arg].config_key == "right":
            lifted["done"] = True
        yield from orig_lift_fn(sess, idx_arg, *args, **kwargs)

    monkeypatch.setattr(xaw, "_lift_with_ceiling_protection", _lift_and_mark)

    info: dict = {}
    start_arr = np.array([[-0.05, -0.40, 0.79, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    ep_monitor = SimpleNamespace(
        labels=["target"],
        meta={"start": start_arr.tolist()},
        history={"object_poses": [start_arr]},
        env=env,
        dexhand_stage_outcomes=[],
    )
    checker = early_abort.for_episode(
        SimpleNamespace(__name__="scripts.datagen.plugins.g1d_pick_anything_wuji_hand2_1"),
        ep_monitor,
    )

    gen = wj_plan.pick_anything_wuji_affordance_actions(env, hand="wuji_hand2_2", info_out=info)
    for _ in gen:
        side_now = info.get("hand_side")
        if side_now and (not sides_seen or sides_seen[-1] != side_now):
            sides_seen.append(side_now)
        ep_monitor.dexhand_stage_outcomes = list(getattr(env, "_dexhand_stage_outcomes", ()))
        # Must NOT prematurely abort on attempt==0 descend:E_IK_UNREACHABLE!
        if len(sides_seen) == 1:
            assert checker(ep_monitor) is None
            assert env._dexhand_retry_exhausted is False

    assert sides_seen == ["left", "right"]
    assert env._dexhand_retry_exhausted is True
    assert info["stage_attribution"]["ok"] is True, info["stage_attribution"]


def test_datagen_plugins_close_gen_in_summary_populates_lift_stage(monkeypatch):
    from types import SimpleNamespace

    from scripts.datagen.plugins import (
        g1d_pick_anything_sharpa_wave as plug_pick_sw,
        g1d_pick_anything_wuji_hand2_1 as plug_pick_wj,
    )
    from scripts.dexhands.hand_registry import SHARPA_WAVE_SPEC, WUJI_HAND2_2_SPEC

    for plug_mod, spec, fn_owner, fn_name in (
        (plug_pick_sw, SHARPA_WAVE_SPEC, plug_pick_sw.dex_plan, "pick_anything_sharpa_affordance_actions"),
        (plug_pick_wj, WUJI_HAND2_2_SPEC, plug_pick_wj.wuji_plan, "pick_anything_wuji_affordance_actions"),
    ):
        env = _make_dex_affordance_mock_env(
            monkeypatch,
            spec,
            obj_pos=(0.15, -0.40, 0.84),
            obj_ext=(0.11, 0.11, 0.16),
        )
        env.entries = lambda env_idx=0: {
            "target": {"category": "box", "category_idx": 0, "scale": 1.0, "physics": {"mass": 0.2}}
        }
        env.names = lambda env_idx=0, lang="en": {"target": ["box"]}
        env.scene_manager.layout_manager.get_label_descriptions = lambda env_idx, label, lang="en": ["box"]
        env.cfg = SimpleNamespace(
            robot={"robots": [{"robot_name": spec.robot_model}]},
            layout={"objects": [{"label": "target", "category": "box", "category_idx": 0}]},
        )
        env.task_name = "g1d_pick_anything"

        def _fake_actions(_env, *, info_out=None, _spec=spec, **_kw):
            coord = dex_plan.DexHandClosedLoopCoordinator(
                _env,
                _spec,
                side="right",
                expert_mode="optimized",
                info_out=info_out or {},
            )
            open_q = np.zeros(int(_spec.dof), dtype=np.float64)
            coord.record_pre_shape_and_approach(open_q, open_q)
            coord.ctx.record(dex_plan.cl_descend(coord.ctx, ik_err_m=0.0, steps=1))
            coord.ctx.held = True
            coord.ctx.record(dex_plan.PrimitiveOutcome(ok=True, stage="close_contact", code="E_OK", steps_used=1))
            coord.ctx.record(dex_plan.PrimitiveOutcome(ok=True, stage="verify_hold", code="E_OK", steps_used=0))
            coord._emit_live()
            try:
                for i in range(5):
                    yield {"step": i}
            finally:
                if "lift" not in coord.ctx.last_outcomes:
                    coord.finish_lift(0.84, target_lift_m=0.08)

        monkeypatch.setattr(fn_owner, fn_name, _fake_actions)
        ep = plug_mod.Episode(env)
        gen = ep.actions()
        next(gen)
        # Early break (like collect.py on accepted=True) without exhausting generator; summary() must close self._gen
        ep.history["object_poses"] = [
            np.array([[0.15, -0.40, 0.84, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            np.array([[0.15, -0.40, 0.94, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        ]
        summary = ep.summary()
        assert ep._gen is None
        outcomes = summary["stage_attribution"]["outcomes"]
        assert "lift" in [o["stage"] for o in outcomes]
