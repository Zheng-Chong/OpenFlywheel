"""Pure-CPU tests for kinematics_preview.py and spatial_constraints.py."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.dexhands import (
    closed_loop_primitives as clp,
    cpu_geometry as cg,
    dexagent_tools as dt,
    hand_registry as hr,
    kinematics_preview as kp,
    spatial_constraints as sc,
)

# ---------------------------------------------------------------------------
# Group 1: Import Hygiene, URDF Subtree Isolation & Capsule / LFS Fallback
# ---------------------------------------------------------------------------


def test_pure_cpu_import_hygiene_preview_and_constraints():
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import scripts.dexhands.kinematics_preview as kp, "
        "scripts.dexhands.spatial_constraints as sc; "
        "assert kp.check_no_banned_sim_imports(), 'Banned imports via kinematics_preview'; "
        "assert sc.check_no_banned_sim_imports(), 'Banned imports via spatial_constraints'"
    )
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_subtree_isolation_and_lfs_pointer_capsule_fallback(tmp_path: Path):
    # 1. Sharpa and Inspire URDF subtrees strictly exclude leaked arm links
    for name, expected_count in (("sharpa_wave", 35), ("inspire_rh56dftp", 13)):
        for side in ("left", "right"):
            rig = dt.HandRig.from_spec(name, side)
            subtree = kp.hand_subtree_links(rig)
            assert len(subtree) == expected_count
            assert not any("shoulder" in lk or "elbow" in lk for lk in subtree)
            entries, used_cap = kp.get_hand_link_geoms(rig, geometry_mode="auto")
            assert used_cap is False
            assert all(e.link in subtree for e in entries)

            cap_entries, used_cap_forced = kp.get_hand_link_geoms(rig, geometry_mode="capsule")
            assert used_cap_forced is True
            assert len(cap_entries) >= 10
            assert all(e.link in subtree for e in cap_entries)
            if name == "inspire_rh56dftp" and side == "right":
                assert "right_thumb_4" in subtree
                assert any(e.link == "right_thumb_4" for e in cap_entries)

    # 2. Custom registered DexHandSpec with <256 B Git LFS pointer STLs falls back cleanly to CapsuleGeom
    robot_dir = tmp_path / "custom_lfs_hand"
    meshes_dir = robot_dir / "meshes"
    meshes_dir.mkdir(parents=True)
    pointer_stl = meshes_dir / "palm.stl"
    pointer_stl.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 12345\n")
    assert pointer_stl.stat().st_size < 256

    src_contract = json.loads(hr.INSPIRE_RH56DFTP_SPEC.contract_path.read_text(encoding="utf-8"))
    (robot_dir / "model_contract.json").write_text(json.dumps(src_contract), encoding="utf-8")
    urdf_text = """<robot name="custom_lfs_hand">
  <link name="base_link"/>
  <link name="left_inspire_base_link">
    <collision><geometry><mesh filename="meshes/palm.stl"/></geometry></collision>
  </link>
  <link name="left_thumb_3"/>
  <link name="left_index_2"/>
  <link name="left_middle_2"/>
  <link name="left_ring_2"/>
  <link name="left_little_2"/>
  <link name="right_inspire_base_link"/>
  <link name="right_thumb_4"/>
  <link name="right_index_2"/>
  <link name="right_middle_2"/>
  <link name="right_ring_2"/>
  <link name="right_little_2"/>
  <joint name="base_to_left" type="fixed">
    <parent link="base_link"/><child link="left_inspire_base_link"/>
  </joint>
  <joint name="base_to_right" type="fixed">
    <parent link="base_link"/><child link="right_inspire_base_link"/>
  </joint>
  <joint name="left_thumb_1_joint" type="revolute">
    <parent link="left_inspire_base_link"/><child link="left_thumb_3"/>
    <origin xyz="-0.03 0.08 0.04"/><axis xyz="0 1 0"/><limit lower="0" upper="1.5" effort="1" velocity="1"/>
  </joint>
  <joint name="left_thumb_swing_joint" type="revolute">
    <parent link="left_inspire_base_link"/><child link="left_index_2"/>
    <origin xyz="-0.02 0.10 0.08"/><axis xyz="0 1 0"/><limit lower="0" upper="1.5" effort="1" velocity="1"/>
  </joint>
  <joint name="left_index_1_joint" type="fixed">
    <parent link="left_inspire_base_link"/><child link="left_middle_2"/>
  </joint>
  <joint name="left_middle_1_joint" type="fixed">
    <parent link="left_inspire_base_link"/><child link="left_ring_2"/>
  </joint>
  <joint name="left_ring_1_joint" type="fixed">
    <parent link="left_inspire_base_link"/><child link="left_little_2"/>
  </joint>
  <joint name="right_thumb_2_joint" type="fixed">
    <parent link="right_inspire_base_link"/><child link="right_thumb_4"/>
  </joint>
  <joint name="right_index_fix" type="fixed">
    <parent link="right_inspire_base_link"/><child link="right_index_2"/>
  </joint>
  <joint name="right_middle_fix" type="fixed">
    <parent link="right_inspire_base_link"/><child link="right_middle_2"/>
  </joint>
  <joint name="right_ring_fix" type="fixed">
    <parent link="right_inspire_base_link"/><child link="right_ring_2"/>
  </joint>
  <joint name="right_little_fix" type="fixed">
    <parent link="right_inspire_base_link"/><child link="right_little_2"/>
  </joint>
</robot>"""
    (robot_dir / "robot.urdf").write_text(urdf_text, encoding="utf-8")

    custom_spec = replace(
        hr.INSPIRE_RH56DFTP_SPEC,
        name="custom_lfs_pointer_hand",
        robot_model="custom_lfs_hand",
        robot_dir_override=robot_dir,
        aliases=(),
    )
    hr.register_dexhand_spec(custom_spec)
    try:
        rig_lfs = dt.HandRig.from_spec(custom_spec, "left")
        entries, used_cap = kp.get_hand_link_geoms(rig_lfs, geometry_mode="auto")
        assert used_cap is True
        assert len(entries) > 0
        assert all(isinstance(e.geom, cg.CapsuleGeom | cg.SphereGeom) for e in entries)
    finally:
        hr.DEXHAND_REGISTRY.pop(custom_spec.name, None)


# ---------------------------------------------------------------------------
# Group 2: Demo2Skill Wrist-vs-Finger Separation (preview_grasp_kinematics)
# ---------------------------------------------------------------------------


def test_preview_grasp_kinematics_wrist_vs_finger_and_sharpa_cube_overhang():
    rig = dt.HandRig.from_spec("sharpa_wave", "left")
    q_open = rig.finger_targets(0.0)
    Tw = np.eye(4, dtype=np.float64)

    # 1. Clear pre-grasp
    T_far = np.eye(4, dtype=np.float64)
    T_far[:3, 3] = np.array([0.08, -0.02, 0.14])
    res_ok = kp.preview_grasp_kinematics(rig, Tw, q_open, (cg.CylinderGeom(radius=0.025, half_length=0.05), T_far))
    assert res_ok.clear is True
    assert res_ok.diagnosis == "ok"
    assert res_ok.colliding_links == []

    # 2. Misaligned palm -> adjust_wrist with non-zero hint
    res_palm = kp.preview_grasp_kinematics(
        rig,
        Tw,
        q_open,
        (cg.CylinderGeom(radius=0.025, half_length=0.05), T_far),
        desired_palm_point_w=np.array([0.12, 0.0, 0.13]),
    )
    assert res_palm.clear is False
    assert res_palm.diagnosis == "adjust_wrist"
    assert res_palm.palm_error_m > 0.05
    assert np.linalg.norm(res_palm.wrist_delta_hint_w) > 0.01

    # 3. Sharpa 30 mm cube overhang on index_MP / index_elastomer while palm & thumb are clear -> adjust_fingers
    tf_pre = rig.link_transforms(q_open, T_wrist=Tw)
    idx_mp_pos = tf_pre["left_index_MP"][:3, 3]
    T_cube = np.eye(4, dtype=np.float64)
    T_cube[:3, 3] = idx_mp_pos + np.array([0.008, -0.014, 0.015])  # overlaps index_MP corridor only
    cube_30mm = cg.BoxGeom(half_extents=(0.015, 0.015, 0.015))
    res_overhang = kp.preview_grasp_kinematics(
        rig,
        Tw,
        q_open,
        (cube_30mm, T_cube),
        active_fingers=("thumb", "index", "middle"),
    )
    assert res_overhang.clear is False
    assert res_overhang.diagnosis == "adjust_fingers"
    assert any("index" in lk for lk in res_overhang.colliding_links)
    assert res_overhang.corridor_clearance_m["left_index_MP"] < 0.0
    assert res_overhang.finger_adjustments_rad["index"] < 0.0

    # 4. Multi-hand coverage including Wuji 2.2, Wuji 2.1, and Inspire right_thumb_4
    for hand_name, side in (
        ("wuji_hand2_2", "left"),
        ("wuji_hand2_1", "right"),
        ("inspire_rh56dftp", "right"),
    ):
        r = dt.HandRig.from_spec(hand_name, side)
        res_h = kp.preview_grasp_kinematics(
            r,
            np.eye(4),
            r.finger_targets(0.0),
            (cg.SphereGeom(radius=0.02), T_far),
        )
        assert set(res_h.per_finger_clearance_m) == set(r.spec.fingers)


# ---------------------------------------------------------------------------
# Group 3: Grasp-Onset Timing Adaptation (adapt_grasp_onset)
# ---------------------------------------------------------------------------


def test_adapt_grasp_onset_lag_collision_corridor_and_ready():
    rig = dt.HandRig.from_spec("wuji_hand2_2", "left")
    Tw_cmd = np.eye(4, dtype=np.float64)
    Tw_meas = np.eye(4, dtype=np.float64)
    q_cmd = rig.finger_targets(0.5)
    q_meas = dict(q_cmd)

    # Place sphere right inside closure corridor (~1.5 cm from index pad)
    pad_idx = rig.pad_positions(q_meas, T_wrist=Tw_meas)["index"]
    T_obj = np.eye(4, dtype=np.float64)
    T_obj[:3, 3] = pad_idx + np.array([0.0, -0.035, 0.0])
    sph = cg.SphereGeom(radius=0.012)

    # 1. Ready when settled & in corridor
    ready = kp.adapt_grasp_onset(rig, Tw_cmd, Tw_meas, q_cmd, q_meas, (sph, T_obj), active_fingers=("index",))
    assert ready.should_trigger_closure is True
    assert ready.onset_scale == pytest.approx(1.0)
    assert ready.reason == "ready"

    # 2. High hand tracking lag (~0.17 rad from FOUR_HAND_VALIDATION.md) delays closure
    q_lagged = dict(q_cmd)
    for j in rig.flexion_joints("index"):
        q_lagged[j] = q_cmd[j] - 0.17
    lag_dec = kp.adapt_grasp_onset(rig, Tw_cmd, Tw_meas, q_cmd, q_lagged, (sph, T_obj), active_fingers=("index",))
    assert lag_dec.should_trigger_closure is False
    assert lag_dec.onset_scale > 1.0
    assert lag_dec.reason == "tracking_lag_wait"

    # 3. Early penetration on approach -> early_collision_on_approach
    T_obj_hit = np.eye(4, dtype=np.float64)
    T_obj_hit[:3, 3] = pad_idx
    col_dec = kp.adapt_grasp_onset(rig, Tw_cmd, Tw_meas, q_cmd, q_meas, (sph, T_obj_hit), active_fingers=("index",))
    assert col_dec.should_trigger_closure is False
    assert col_dec.reason == "early_collision_on_approach"

    # 4. Too far outside corridor -> outside_corridor
    T_obj_far = np.eye(4, dtype=np.float64)
    T_obj_far[:3, 3] = pad_idx + np.array([0.0, -0.15, 0.0])
    far_dec = kp.adapt_grasp_onset(rig, Tw_cmd, Tw_meas, q_cmd, q_meas, (sph, T_obj_far), active_fingers=("index",))
    assert far_dec.should_trigger_closure is False
    assert far_dec.reason == "outside_corridor"


# ---------------------------------------------------------------------------
# Group 4: Spatial Constraint Chains & Solver
# ---------------------------------------------------------------------------


def test_spatial_constraints_all_primitives_symmetry_and_solver():
    # 1. Left/right mirror symmetry across built-in and custom specs
    for name in ("sharpa_wave", "wuji_hand2_2", "inspire_rh56dftp"):
        fl = sc.hand_semantic_frame(name, "left")
        fr = sc.hand_semantic_frame(name, "right")
        M = hr.get_dexhand_spec(name).hand_mirror_matrix()
        assert np.allclose(fr.palm_surface_point, M @ fl.palm_surface_point)
        assert np.allclose(fr.palm_normal_axis, M @ fl.palm_normal_axis)
        assert np.allclose(fr.pinch_axis, M @ fl.pinch_axis)

    # 2. All 5 constraint kinds + solver convergence (< 1 mm, < 0.5 deg)
    T_id = np.eye(4, dtype=np.float64)
    c_p2p = sc.SpatialConstraint(
        "p2p",
        "point2point",
        act_point=(0.0, 0.0, 0.1),
        ref_point=(0.2, 0.1, 0.1),
        tol_hi=0.001,
    )
    c_p2l = sc.SpatialConstraint(
        "p2l",
        "point2line",
        act_point=(0.0, 0.0, 0.1),
        ref_point=(0.2, 0.1, 0.0),
        ref_axis=(0.0, 0.0, 1.0),
        tol_hi=0.001,
    )
    c_l2p = sc.SpatialConstraint(
        "l2p",
        "line2point",
        act_point=(0.0, 0.0, 0.0),
        act_axis=(1.0, 0.0, 0.0),
        ref_point=(0.2, 0.5, 0.0),
        tol_hi=0.001,
    )
    c_par = sc.SpatialConstraint(
        "par",
        "parallel",
        act_axis=(1.0, 0.0, 0.0),
        ref_axis=(0.0, 1.0, 0.0),
        tol_hi=math.radians(0.5),
    )

    chain = sc.ConstraintChain(
        stage_name="approach",
        constraints=(c_p2p, c_p2l, c_l2p, c_par),
        nominal_wrist_T=T_id,
        w_reg=1e-4,
    )
    T_sol, eval_res = sc.solve_wrist_pose(chain, T_id)
    assert eval_res.satisfied is True
    assert eval_res.residuals["p2p"] < 0.001
    assert eval_res.residuals["par"] < math.radians(0.5)

    # 3. axial_arc with attached_object_T_in_hand (F_act expansion for 57 deg door arc)
    hinge_pos = (0.0, 0.0, 0.8)
    hinge_axis = (0.0, 0.0, 1.0)
    radius = 0.40
    angle_rad = math.radians(57.0)
    T_attached = np.eye(4, dtype=np.float64)
    T_attached[:3, 3] = np.array([0.05, 0.0, 0.0])  # handle offset in hand frame

    c_arc = sc.SpatialConstraint(
        name="car_door_arc",
        kind="axial_arc",
        act_point=(0.0, 0.0, 0.0),
        act_in_object_frame=True,
        ref_point=hinge_pos,
        ref_axis=hinge_axis,
        tol_hi=0.002,
        arc_angle_rad=angle_rad,
        arc_radius_m=radius,
        arc_start_dir=(1.0, 0.0, 0.0),
    )
    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, 3] = np.array([0.35, 0.05, 0.8])
    arc_chain = sc.ConstraintChain(
        stage_name="arc_pull",
        constraints=(c_arc,),
        attached_object_T_in_hand=T_attached,
    )
    T_arc_sol, arc_eval = sc.solve_wrist_pose(arc_chain, T_init)
    assert arc_eval.satisfied is True
    p_handle = (T_arc_sol @ T_attached)[:3, 3]
    expected_handle = np.array([radius * math.cos(angle_rad), radius * math.sin(angle_rad), 0.8])
    assert np.linalg.norm(p_handle - expected_handle) < 0.002


# ---------------------------------------------------------------------------
# Group 5: Dynamic CollisionIgnoreManager
# ---------------------------------------------------------------------------


def test_collision_ignore_manager_stage_lifecycle():
    mgr = sc.CollisionIgnoreManager(forbidden_objects={"table", "distractor_0"})
    mgr.enter_stage("approach", target_ids=("cup",))
    assert mgr.is_ignored("cup") is False
    assert mgr.is_ignored("distractor_0") is False

    mgr.enter_stage("close_contact", target_ids=("cup", "distractor_0"))
    assert mgr.is_ignored("cup") is True
    assert mgr.is_ignored("distractor_0") is False
    assert mgr.is_ignored("table") is False

    mgr.enter_stage("retract", target_ids=("cup",))
    assert mgr.is_ignored("cup") is False


# ---------------------------------------------------------------------------
# Group 6: Deterministic STCR RepairPolicy
# ---------------------------------------------------------------------------


def test_stcr_repair_policy_all_error_codes_and_truncate_resume():
    failure_codes = [c for c in clp.CANONICAL_ERROR_CODES if c != "E_OK"]
    assert len(failure_codes) == 11

    for code in failure_codes:
        policy = sc.RepairPolicy(max_attempts_per_stage=3, max_total_repairs=6)
        ctx_params = {"budget_left": 20, "measured_yaw_off": 0.35}
        seen_strategies: list[str] = []
        aborted = False
        for _ in range(5):
            act = policy.propose_repair(code, stage="close_contact", context_params=ctx_params)
            if act.terminal_abort:
                aborted = True
                break
            assert act.strategy not in seen_strategies
            seen_strategies.append(act.strategy)
        assert aborted is True

    # STCR truncate_and_resume preserves prefix, patches params, and avoids repeating repairs
    policy = sc.RepairPolicy(max_attempts_per_stage=3)
    segments = ["pre_shape", "approach", "descend", "close_contact", "lift"]
    params = {"standoff_m": 0.04, "onset_scale": 1.0, "thumb_first": False}
    outcome = clp.PrimitiveOutcome(ok=False, stage="descend", code="E_ONSET_EARLY_COLLISION", steps_used=3)

    resumed, act = policy.truncate_and_resume(segments, 2, outcome, params)
    assert resumed == ["descend", "close_contact", "lift"]
    assert act.terminal_abort is False
    assert params["onset_scale"] == pytest.approx(1.35)

    # E_OBJECT_TOPPLED escalates to fallback_grasp_type="tripod_pinch" on attempt 2
    p2 = {"slide_speed_scale": 1.0}
    out_topple = clp.PrimitiveOutcome(ok=False, stage="descend", code="E_OBJECT_TOPPLED", steps_used=2)
    _, a1 = policy.truncate_and_resume(segments, 2, out_topple, p2)
    assert a1.param_deltas["thumb_first"] is True
    _, a2 = policy.truncate_and_resume(segments, 2, out_topple, p2)
    assert a2.fallback_grasp_type == "tripod_pinch"
    assert p2["grasp_type"] == "tripod_pinch"


def test_adapt_grasp_onset_and_preview_regressions():
    # 1. MP-corridor collision blocks closure even when distal elastomer tip is clear
    sharpa = dt.HandRig.from_spec("sharpa_wave", "left")
    q_open = sharpa.finger_targets(0.0)
    Tw = np.eye(4, dtype=np.float64)
    tf_pre = sharpa.link_transforms(q_open, T_wrist=Tw)
    T_cube = np.eye(4, dtype=np.float64)
    T_cube[:3, 3] = tf_pre["left_index_MP"][:3, 3] + np.array([0.008, -0.014, 0.015])
    cube_30mm = cg.BoxGeom(half_extents=(0.015, 0.015, 0.015))
    corridor_dec = kp.adapt_grasp_onset(
        sharpa,
        Tw,
        Tw,
        q_open,
        q_open,
        (cube_30mm, T_cube),
        active_fingers=("index",),
    )
    assert corridor_dec.should_trigger_closure is False
    assert corridor_dec.reason == "early_collision_on_approach"

    # 2. Palm collision blocks closure even when active finger pad is clear
    wuji = dt.HandRig.from_spec("wuji_hand2_2", "left")
    q_w = wuji.finger_targets(0.5)
    pad_idx = wuji.pad_positions(q_w, T_wrist=Tw)["index"]
    palm_pos = wuji.link_transforms(q_w, T_wrist=Tw)[wuji.palm_link][:3, 3]
    T_obj = np.eye(4, dtype=np.float64)
    T_obj[:3, 3] = pad_idx + np.array([0.0, -0.035, 0.0])
    T_palm = np.eye(4, dtype=np.float64)
    T_palm[:3, 3] = palm_pos
    palm_dec = kp.adapt_grasp_onset(
        wuji,
        Tw,
        Tw,
        q_w,
        q_w,
        [(cg.SphereGeom(radius=0.012), T_obj), (cg.SphereGeom(radius=0.04), T_palm)],
        active_fingers=("index",),
    )
    assert palm_dec.should_trigger_closure is False
    assert palm_dec.reason == "early_collision_on_approach"

    # 3. Empty active_fingers rejected
    empty_dec = kp.adapt_grasp_onset(wuji, Tw, Tw, q_w, q_w, (cg.SphereGeom(radius=0.012), T_obj), active_fingers=())
    assert empty_dec.should_trigger_closure is False
    assert empty_dec.reason == "no_active_fingers"

    # 4. Non-finite states rejected in adapt_grasp_onset and preview_grasp_kinematics
    Tw_nan = np.eye(4, dtype=np.float64)
    Tw_nan[0, 3] = float("nan")
    q_inf = dict(q_w)
    q_inf[wuji.joints[0]] = float("inf")
    assert kp.adapt_grasp_onset(wuji, Tw_nan, Tw, q_w, q_w, (cg.SphereGeom(radius=0.012), T_obj)).reason == (
        "invalid_nonfinite_state"
    )
    assert kp.adapt_grasp_onset(wuji, Tw, Tw, q_inf, q_w, (cg.SphereGeom(radius=0.012), T_obj)).reason == (
        "invalid_nonfinite_state"
    )
    prev_nan = kp.preview_grasp_kinematics(wuji, Tw_nan, q_w, (cg.SphereGeom(radius=0.012), T_obj))
    assert prev_nan.clear is False and prev_nan.diagnosis == "adjust_wrist"
    prev_qnan = kp.preview_grasp_kinematics(wuji, Tw, q_inf, (cg.SphereGeom(radius=0.012), T_obj))
    assert prev_qnan.clear is False and prev_qnan.diagnosis == "adjust_wrist"


def test_spatial_constraints_and_repair_regressions():
    # 1. apply_repair_params adds deltas onto base keys instead of overwriting standoff_m negative
    policy = sc.RepairPolicy()
    params = {"standoff_m": 0.04, "finger_flex_rad": 0.80, "open_frac": 0.55}
    out_miss = clp.PrimitiveOutcome(ok=False, stage="approach", code="E_FINGERTIP_MISS", steps_used=1)
    _, act = policy.truncate_and_resume(["pre_shape", "approach"], 1, out_miss, params)
    assert params["standoff_m"] == pytest.approx(0.03)
    assert params["finger_flex_rad"] == pytest.approx(0.92)
    assert "standoff_delta_m" in act.param_deltas

    # propose_repair also accepts Outcome dict (to_dict())
    act_dict = policy.propose_repair(out_miss.to_dict(), stage="approach")
    assert act_dict.code == "E_FINGERTIP_MISS"
    assert act_dict.strategy == "widen_pinch_aperture_with_preview"

    # 2. Inf/NaN direction raises ValueError cleanly (zero RuntimeWarning)
    c_inf = sc.SpatialConstraint("bad_p2l", "point2line", ref_axis=(float("inf"), 0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        sc.evaluate_constraint(c_inf, np.eye(4))

    # 3. Positive [tol_lo, tol_hi] band targeting satisfies bounds despite w_reg
    c_band = sc.SpatialConstraint(
        "band",
        "point2point",
        act_point=(0.0, 0.0, 0.0),
        ref_point=(0.0, 0.0, 0.0),
        tol_lo=0.05,
        tol_hi=0.10,
        weight=1.0,
    )
    band_chain = sc.ConstraintChain(stage_name="approach", constraints=(c_band,), nominal_wrist_T=np.eye(4), w_reg=0.05)
    _, band_eval = sc.solve_wrist_pose(band_chain, np.eye(4))
    assert band_eval.satisfied is True
    assert 0.05 <= band_eval.residuals["band"] <= 0.10

    # 4. 180-degree antiparallel flip on parallel constraint converges
    c_par180 = sc.SpatialConstraint(
        "par180",
        "parallel",
        act_axis=(1.0, 0.0, 0.0),
        ref_axis=(-1.0, 0.0, 0.0),
        tol_hi=math.radians(0.5),
    )
    par_chain = sc.ConstraintChain(stage_name="approach", constraints=(c_par180,))
    _, par_eval = sc.solve_wrist_pose(par_chain, np.eye(4))
    assert par_eval.satisfied is True
    assert par_eval.residuals["par180"] < math.radians(0.5)

    # 5. CollisionIgnoreManager.set_stage_rule(..., permit_targets=False) takes effect immediately on current_stage
    mgr = sc.CollisionIgnoreManager()
    mgr.enter_stage("close_contact", target_ids=("cup",))
    assert mgr.is_ignored("cup", stage="close_contact") is True
    mgr.set_stage_rule("close_contact", permit_targets=False)
    assert mgr.is_ignored("cup", stage="close_contact") is False
    assert mgr.is_ignored("cup") is False


def test_apply_repair_params_clamps_standoff_and_open_frac():
    act_neg_standoff = sc.RepairAction(
        code="E_FINGERTIP_MISS",
        strategy="tighten",
        param_deltas={"standoff_delta_m": -0.05},
    )
    out1 = sc.apply_repair_params({"standoff_m": 0.01, "open_frac": 0.5}, act_neg_standoff)
    assert out1["standoff_m"] == 0.0
    assert out1["open_frac"] == pytest.approx(0.5)

    act_low_open = sc.RepairAction(
        code="E_PREGRASP_COLLISION",
        strategy="narrow",
        param_deltas={"open_frac_delta": -0.4},
    )
    out2 = sc.apply_repair_params({"open_frac": 0.1}, act_low_open)
    assert out2["open_frac"] == 0.0

    act_high_open = sc.RepairAction(
        code="E_ONSET_EARLY_COLLISION",
        strategy="widen",
        param_deltas={"open_frac_delta": 0.4},
    )
    out3 = sc.apply_repair_params({"open_frac": 0.85}, act_high_open)
    assert out3["open_frac"] == 1.0
