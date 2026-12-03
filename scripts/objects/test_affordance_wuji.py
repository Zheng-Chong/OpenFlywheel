"""Unit tests for Wuji Hand 2.1 Stage 1/2 affordance & online obstacle-aware planner."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1d import affordance_wuji as wuji_plan
from scripts.objects import (
    affordance as aff,
    affordance_wuji as wj_aff,
    verify_affordance_dexhand_sim as v_sim,
)


def _make_cylinder(radius: float = 0.032, height: float = 0.14, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    verts = np.vstack(
        [
            np.c_[radius * np.cos(ang), radius * np.sin(ang), np.zeros(n)],
            np.c_[radius * np.cos(ang), radius * np.sin(ang), np.full(n, height)],
            [[0.0, 0.0, 0.0], [0.0, 0.0, height]],
        ]
    )
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return verts, np.asarray(faces, dtype=np.int64)


def _make_box(sx: float = 0.12, sy: float = 0.04, sz: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    hx, hy = 0.5 * sx, 0.5 * sy
    verts = np.array(
        [
            [-hx, -hy, 0.0],
            [hx, -hy, 0.0],
            [hx, hy, 0.0],
            [-hx, hy, 0.0],
            [-hx, -hy, sz],
            [hx, -hy, sz],
            [hx, hy, sz],
            [-hx, hy, sz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def test_wuji_kinematics_tripod_and_mirror():
    kin = wj_aff.get_wuji_kinematics()
    geom = kin.tripod_pinch_geometry()
    assert geom.open_pad_clearance_m >= 0.080
    assert geom.closed_pad_gap_m <= 0.005

    # Monotonic opening across interpolation
    gaps = []
    for a in np.linspace(0.0, 1.0, 9):
        q = (1.0 - a) * geom.closed_qpos + a * geom.open_qpos
        pads = kin.distal_pads(q, side="left")
        gaps.append(
            min(
                float(np.linalg.norm(pads["thumb"][0] - pads["index"][0])),
                float(np.linalg.norm(pads["thumb"][0] - pads["middle"][0])),
            )
        )
    assert all(gaps[i + 1] >= gaps[i] - 1e-4 for i in range(len(gaps) - 1))

    # Left vs right capsule mirror symmetry (< 1 mm)
    q_test = wj_aff.power_cylindrical_qpos(0.032, kin)[1]
    p0_l, p1_l, _ = kin.link_capsules(q_test, side="left")
    p0_r, p1_r, _ = kin.link_capsules(q_test, side="right")
    M_y = np.diag([1.0, -1.0, 1.0])
    assert float(np.max(np.linalg.norm(p0_l @ M_y.T - p0_r, axis=-1))) < 1e-3
    assert float(np.max(np.linalg.norm(p1_l @ M_y.T - p1_r, axis=-1))) < 1e-3


def test_wuji_stage1_cylinder_and_box_validate():
    for name, (v, f) in [("cup", _make_cylinder()), ("bar", _make_box())]:
        payload = wj_aff.annotate_mesh_wuji_hand2_1(v, f, asset_id=f"Rigid/test_{name}/00000")
        errs, _ = aff.validate_affordance(payload)
        assert not errs, f"{name} schema errors: {errs}"
        grasps = payload["grasps"]["wuji_hand2_1"]
        assert len(grasps) > 0
        for g in grasps:
            assert g["ee_frame"] == "l_mount"
            assert len(g["preshape_qpos"]) == 20
            assert len(g["target_qpos"]) == 20
            for idx in wj_aff.MCP_ABD_INDICES:
                assert abs(g["preshape_qpos"][idx]) <= wj_aff.MCP_ABD_SAFE_LIMIT + 1e-6
                assert abs(g["target_qpos"][idx]) <= wj_aff.MCP_ABD_SAFE_LIMIT + 1e-6

        g_r = wj_aff.mirror_grasp_left_to_right(grasps[0])
        assert g_r["hand_side"] == "right"
        assert g_r["ee_frame"] == "r_mount"


def test_wuji_stage2_urdf_extraction_and_dry_run(tmp_path: Path):
    spec = v_sim.HAND_SPECS["wuji_hand2_1"]
    urdf_out = tmp_path / "wuji_left.urdf"
    built = v_sim.build_left_hand_urdf(
        spec.robot_dir / "robot.urdf",
        out_urdf=urdf_out,
        root_link=spec.root_link,
        standalone_name=spec.standalone_name,
        cache_tag=spec.cache_tag,
    )
    assert built.is_file()
    root = ET.parse(built).getroot()
    link_names = {el.get("name") for el in root.findall("link")}
    joint_names = {el.get("name") for el in root.findall("joint")}
    assert "l_mount" in link_names
    for cl in spec.contact_links:
        assert cl in link_names
    for vj in v_sim.VIRTUAL_WRIST_JOINTS:
        assert vj in joint_names

    # Dry-run verification writeback for wuji_hand2_1
    v, f = _make_cylinder()
    payload = wj_aff.annotate_mesh_wuji_hand2_1(v, f, asset_id="Rigid/test_cup/00000")
    aff_file = tmp_path / "affordance.json"
    aff_file.write_text(json.dumps(payload), encoding="utf-8")
    updated = v_sim.verify_dexhand_affordance_file(
        aff_file,
        v_sim.DryRunDexHandVerifier(score_threshold=0.40),
        gripper_type="wuji_hand2_1",
    )
    gs = updated["grasps"]["wuji_hand2_1"]
    assert any(g.get("verified") for g in gs)
    assert all(isinstance(g.get("sim_metrics"), dict) for g in gs)


def test_wuji_planner_obstacle_filtering_and_handover_clearance():
    v, f = _make_cylinder(radius=0.032, height=0.14)
    payload = wj_aff.annotate_mesh_wuji_hand2_1(v, f, asset_id="Rigid/test_cup/00000")
    planner = wuji_plan.WujiAffordancePlanner()
    obj_pos = [0.0, -0.35, 0.72]
    obj_quat = [1.0, 0.0, 0.0, 0.0]

    free_cands = planner.plan_grasps(payload, obj_pos, obj_quat, hand_side="left", table_z=0.72, top_k=200)
    assert len(free_cands) > 0

    # Place a tall obstacle directly on the -X approach side of the object
    obs_left = [{"min": [-0.22, -0.45, 0.72], "max": [-0.05, -0.25, 0.92]}]
    filtered = planner.plan_grasps(
        payload, obj_pos, obj_quat, hand_side="left", table_z=0.72, obstacles=obs_left, top_k=200
    )
    # Obstacle-filtered candidates must have strictly fewer or rotated approaches (never colliding on -X)
    assert len(filtered) < len(free_cands)
    for c in filtered:
        assert float(c.wrist_position[0]) > -0.05 or float(c.wrist_position[2]) > 0.92

    # Handover taker clearance check: giver on left (-x) end of a 0.16 m horizontal bar
    giver_pts = np.array([[-0.08, -0.37, 0.97], [-0.14, -0.37, 0.97], [-0.18, -0.37, 0.97]])
    taker = wuji_plan.plan_wuji_handover_taker(
        obj_pos=[0.0, -0.37, 0.97],
        obj_rot=Rotation.identity(),
        ext=[0.18, 0.045, 0.045],
        taker_side="right",
        giver_link_pts=giver_pts,
        min_clash_gap=0.048,
    )
    assert taker is not None
    assert taker.min_gap_m >= 0.048

    # Handover taker clearance check: giver holding TOP (+z) of a 0.12 m vertical can via tripod_pinch
    giver_top = np.array([[-0.02, -0.37, 1.04], [-0.05, -0.37, 1.09], [-0.08, -0.37, 1.15]])
    taker_low = wuji_plan.plan_wuji_handover_taker(
        obj_pos=[-0.02, -0.37, 0.96],
        obj_rot=Rotation.identity(),
        ext=[0.055, 0.055, 0.12],
        taker_side="right",
        giver_link_pts=giver_top,
        min_clash_gap=0.048,
    )
    assert taker_low is not None
    assert taker_low.min_gap_m >= 0.048
    assert float(taker_low.wrist_position[2]) < 0.98


def test_wuji_mirror_preserves_top_down_approach_and_right_hand_planning():
    v, f = _make_cylinder(radius=0.028, height=0.12)
    payload = wj_aff.annotate_mesh_wuji_hand2_1(v, f, asset_id="Rigid/test_can/00000")
    grasps = payload["grasps"]["wuji_hand2_1"]
    top_down = [
        g for g in grasps if g["grasp_type"] in ("tripod_pinch", "power_spherical") and g["approach_dir"][2] < -0.5
    ]
    assert len(top_down) > 0
    for g in top_down:
        g_r = wj_aff.mirror_grasp_left_to_right(g)
        assert g_r["approach_dir"][2] < -0.5, f"mirror flipped {g['grasp_type']} upside down: {g_r['approach_dir']}"
        assert abs(g_r["wrist_position"][2] - g["wrist_position"][2]) < 0.025
        assert g_r["wrist_position"][2] > 0.10

    planner = wuji_plan.WujiAffordancePlanner()
    right_cands = planner.plan_grasps(
        payload, [0.10, -0.35, 0.72], [1.0, 0.0, 0.0, 0.0], hand_side="right", table_z=0.72, top_k=20
    )
    assert any(c.grasp_type == "tripod_pinch" for c in right_cands)


def test_wuji_handover_compact_side_pinch_and_ik_filter():
    # Compact 0.085 m tall object held from above by giver fingertips near z=1.00 m
    giver_compact = np.array([[-0.02, -0.37, 0.995], [-0.04, -0.37, 1.04], [-0.06, -0.37, 1.09]])
    taker = wuji_plan.plan_wuji_handover_taker(
        obj_pos=[-0.02, -0.37, 0.955],
        obj_rot=Rotation.identity(),
        ext=[0.050, 0.050, 0.085],
        taker_side="right",
        giver_link_pts=giver_compact,
        min_clash_gap=0.044,
    )
    assert taker is not None
    assert taker.min_gap_m >= 0.044
    assert taker.approach_dir is not None

    # Also verify left-hand taker planning on square/compact object and proper rotation matrices
    giver_right = np.array([[0.02, -0.37, 0.995], [0.04, -0.37, 1.04], [0.06, -0.37, 1.09]])
    taker_left = wuji_plan.plan_wuji_handover_taker(
        obj_pos=[0.02, -0.37, 0.955],
        obj_rot=Rotation.identity(),
        ext=[0.050, 0.050, 0.085],
        taker_side="left",
        giver_link_pts=giver_right,
        min_clash_gap=0.044,
    )
    assert taker_left is not None
    assert taker_left.min_gap_m >= 0.044
    assert np.isclose(np.linalg.det(taker_left.wrist_rotation.as_matrix()), 1.0, atol=1e-6)
    assert np.isclose(np.linalg.det(taker.wrist_rotation.as_matrix()), 1.0, atol=1e-6)

    # ik_fn rejection must filter out candidates cleanly
    rejected = wuji_plan.plan_wuji_handover_taker(
        obj_pos=[-0.02, -0.37, 0.955],
        obj_rot=Rotation.identity(),
        ext=[0.050, 0.050, 0.085],
        taker_side="right",
        giver_link_pts=giver_compact,
        ik_fn=lambda _p, _r: (False, 1.0),
        min_clash_gap=0.044,
    )
    assert rejected is None
