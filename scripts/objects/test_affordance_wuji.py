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


def test_wuji_planner_table_clearance_sign_and_tripod_antipodal_flip():
    # Low flat box (3 cm tall) with non-continuous symmetry: tripod_pinch must expand 180-deg antipodal flip
    # and tabletop clearance must allow up to `table_clear` slack below `table_z` (never reject at table_z + 2 mm).
    v, f = _make_box(sx=0.11, sy=0.045, sz=0.030)
    payload = wj_aff.annotate_mesh_wuji_hand2_1(v, f, asset_id="Rigid/test_flat_box/00000")
    payload["symmetry"] = {"z_axis": "none"}
    planner = wuji_plan.WujiAffordancePlanner(table_clear=0.006)
    cands = planner.plan_grasps(
        payload,
        obj_pos=[0.0, -0.35, 0.72],
        obj_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        hand_side="left",
        table_z=0.72,
        top_k=32,
    )
    assert len(cands) > 0
    tripods = [c for c in cands if c.grasp_type == "tripod_pinch"]
    assert any(c.grasp_id.endswith("_f") for c in tripods), "missing 180-deg antipodal flip for tripod_pinch"

    # Raising table_z by +0.003 m (within 6 mm slack) still keeps candidates; +0.08 m rejects them
    cands_slack = planner.plan_grasps(
        payload,
        obj_pos=[0.0, -0.35, 0.72],
        obj_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        hand_side="left",
        table_z=0.723,
        top_k=32,
    )
    assert len(cands_slack) > 0
    cands_buried = planner.plan_grasps(
        payload,
        obj_pos=[0.0, -0.35, 0.72],
        obj_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        hand_side="left",
        table_z=0.82,
        top_k=32,
    )
    assert len(cands_buried) == 0


def test_wuji_planner_uses_sim_score_and_deprioritizes_power_spherical():
    v, f = _make_cylinder(radius=0.032, height=0.14)
    payload = wj_aff.annotate_mesh_wuji_hand2_1(v, f, asset_id="Rigid/test_cyl_score/00000")
    for g in payload["grasps"]["wuji_hand2_1"]:
        g["verified"] = True
        g["sim_score"] = 0.85 if g["grasp_type"] == "power_cylindrical" else 0.80
    planner = wuji_plan.WujiAffordancePlanner()
    cands = planner.plan_grasps(
        payload, [0.0, -0.35, 0.72], [1.0, 0.0, 0.0, 0.0], hand_side="left", table_z=0.72, top_k=12
    )
    assert len(cands) > 0
    assert cands[0].grasp_type != "power_spherical"
    # Verify sim_score propagated into base_score
    cyls = [c for c in cands if c.grasp_type == "power_cylindrical"]
    if cyls:
        assert cyls[0].base_score == 0.85


def test_wuji_tighten_qpos_no_dip_hyperextension_and_cradle():
    kin = wj_aff.get_wuji_kinematics()
    lim_bounds = np.column_stack([kin.lower["left"], kin.upper["left"]])
    for w in (0.020, 0.035, 0.055):
        qp, qt = wj_aff.tripod_pinch_qpos(w, kin)
        q_tight = wuji_plan._tighten_wuji_qpos(
            qp, qt, "tripod_pinch", "left", lim_bounds, frac=0.60, distal_curl=0.25, kin=kin
        )
        # DIP joints must curl positively (never hyperextend negative) and thumb MCP/IP must cradle positively
        assert q_tight[7] > qt[7] > 0.0
        assert q_tight[11] > qt[11] > 0.0
        assert q_tight[2] > qt[2] and q_tight[3] > qt[3]
        assert q_tight[6] > qt[6] and q_tight[10] > qt[10]
        # Ring/pinky remain untouched
        assert np.allclose(q_tight[12:], qt[12:])

    # Power cylindrical tightening must advance strictly along positive flexion indices
    qp_p, qt_p = wj_aff.power_cylindrical_qpos(0.032, kin)
    q_tight_p = wuji_plan._tighten_wuji_qpos(
        qp_p, qt_p, "power_cylindrical", "left", lim_bounds, frac=0.35, distal_curl=0.14, kin=kin
    )
    assert np.all(q_tight_p[[2, 3, 4, 6, 7, 8, 10, 11]] >= qt_p[[2, 3, 4, 6, 7, 8, 10, 11]] - 1e-9)


def test_wuji_glove_contract_matches_default_limits():
    import json
    from pathlib import Path

    from scripts.dexhands import x_anything_wuji as xaw

    glove_contract = (
        Path(__file__).resolve().parents[2]
        / "real2sim"
        / "robot"
        / "g1d_wuji_hand2_1_with_glove"
        / "model_contract.json"
    )
    data = json.loads(glove_contract.read_text(encoding="utf-8"))
    for side in ("left", "right"):
        assert data["tactile"][side]["mode"] == "no_tip_sensor_in_vendor_model"
        hand = data["hands"][side]
        lim = np.array(
            [[float(hand["limits"][j]["lower"]), float(hand["limits"][j]["upper"])] for j in hand["joints"]],
            dtype=np.float64,
        )
        assert np.allclose(lim, xaw.default_wuji_limits(side), atol=1e-6)


def test_wuji_handover_strict_clearance_and_extended_forearm_proxy():
    giver_pts = np.array([[-0.03, -0.37, 0.995], [-0.05, -0.37, 1.045], [-0.07, -0.37, 1.095]])
    taker = wuji_plan.plan_wuji_handover_taker(
        obj_pos=[-0.02, -0.37, 0.955],
        obj_rot=Rotation.identity(),
        ext=[0.050, 0.050, 0.095],
        taker_side="right",
        giver_link_pts=giver_pts,
        min_clash_gap=0.056,
    )
    assert taker is not None
    assert taker.min_gap_m >= 0.056
    # Placing a giver link right at taker's extended +115 mm forearm proxy must invalidate that pose
    proxy_hit = taker.wrist_position + taker.wrist_rotation.as_matrix() @ np.array([0.0, 0.0, 0.115])
    taker_blocked = wuji_plan.plan_wuji_handover_taker(
        obj_pos=[-0.02, -0.37, 0.955],
        obj_rot=Rotation.identity(),
        ext=[0.050, 0.050, 0.095],
        taker_side="right",
        giver_link_pts=np.vstack([giver_pts, proxy_hit.reshape(1, 3)]),
        min_clash_gap=0.056,
    )
    if taker_blocked is not None:
        assert float(np.linalg.norm(taker_blocked.wrist_position - taker.wrist_position)) > 1e-3 or (
            float((taker_blocked.wrist_rotation * taker.wrist_rotation.inv()).magnitude()) > 1e-3
        )


def test_wuji_hand2_1_delegation_id_prefix_and_3pose_fields():
    v_cyl, f_cyl = _make_cylinder(radius=0.036, height=0.12)
    payload = wj_aff.annotate_mesh_wuji_hand2_1(v_cyl, f_cyl, asset_id="Rigid/wj21_cyl/00000", max_grasps=8, seed=0)
    assert aff.validate_affordance(payload)[0] == []
    wj_grasps = payload["grasps"]["wuji_hand2_1"]
    assert len(wj_grasps) > 0
    for g in wj_grasps:
        assert g["id"].startswith("wj21"), f"Expected wj21 prefix, got {g['id']!r}"
        assert g["hand_type"] == "wuji_hand2_1"
        assert len(g["qpos_pre"]) == 20 and len(g["qpos_grasp"]) == 20 and len(g["qpos_squeeze"]) == 20
        assert g["qpos_pre"] == g["preshape_qpos"]
        assert g["qpos_squeeze"] == g["target_qpos"]
        assert len(g["contact_points_local"]) >= 2


def test_wuji21_tripod_pinch_monotonic_dip_and_registry_parity():
    from scripts.dexhands.hand_registry import WUJI_HAND2_1_SPEC
    from scripts.objects import affordance_dexhand as dex_aff

    q_open = np.asarray(WUJI_HAND2_1_SPEC.tripod_pinch_open_q, dtype=np.float64)
    q_closed = np.asarray(WUJI_HAND2_1_SPEC.tripod_pinch_closed_q, dtype=np.float64)
    assert np.allclose(q_open, wj_aff.TRIPOD_PINCH_OPEN_Q, atol=1e-9)
    assert np.allclose(q_closed, wj_aff.TRIPOD_PINCH_CLOSED_Q, atol=1e-9)

    kin = dex_aff.get_dexhand_kinematics("wuji_hand2_1")
    lo, hi = kin.lower["left"], kin.upper["left"]
    assert np.all(q_open >= lo - 1e-6) and np.all(q_open <= hi + 1e-6)
    assert np.all(q_closed >= lo - 1e-6) and np.all(q_closed <= hi + 1e-6)
    for aa_idx in WUJI_HAND2_1_SPEC.mcp_aa_indices:
        assert abs(float(q_open[aa_idx])) <= WUJI_HAND2_1_SPEC.mcp_aa_safe_limit + 1e-9
        assert abs(float(q_closed[aa_idx])) <= WUJI_HAND2_1_SPEC.mcp_aa_safe_limit + 1e-9

    # Guard against DIP=0 reverse-extension: all thumb (0..3) and index/middle flexion joints
    # (MCP_F=4,8; PIP=6,10; DIP=7,11) must close monotonically (closed >= open), with strictly positive DIP flexion.
    for j in (0, 1, 2, 3, 4, 6, 7, 8, 10, 11):
        assert q_closed[j] >= q_open[j] - 1e-9, f"Joint {j} reverses on close: open={q_open[j]}, closed={q_closed[j]}"
    assert q_closed[7] > q_open[7] and q_closed[11] > q_open[11]

    # End-to-end tripod_pinch annotation must yield monotonic DIP across qpos_pre -> qpos_grasp -> qpos_squeeze
    v_box, f_box = _make_box(0.05, 0.04, 0.03)
    payload = dex_aff.annotate_mesh_dexhand(
        v_box, f_box, asset_id="Rigid/wj21_pinch_box/00000", hand="wuji_hand2_1", max_grasps=12, seed=0
    )
    assert aff.validate_affordance(payload)[0] == []
    tripods = [g for g in payload["grasps"]["wuji_hand2_1"] if g["grasp_type"] == "tripod_pinch"]
    assert len(tripods) > 0
    for g in tripods:
        for dip_idx in (7, 11):
            assert g["qpos_grasp"][dip_idx] >= g["qpos_pre"][dip_idx] - 1e-5
            assert g["qpos_squeeze"][dip_idx] >= g["qpos_grasp"][dip_idx] - 1e-5


def test_wuji21_verified_saff95_pool_invariants():
    root = Path(__file__).resolve().parents[2]
    commercial = json.loads(
        (root / "scripts" / "objects" / "wuji_x_anything_pool_saff95_verified.json").read_text(encoding="utf-8")
    )
    handover = json.loads(
        (root / "scripts" / "objects" / "wuji_handover_pool_saff95_verified.json").read_text(encoding="utf-8")
    )
    objs = commercial["objects"]
    assert commercial["count"] == len(objs)
    assert len(objs) >= 800
    keys = [(o["cat"], int(o["idx"])) for o in objs]
    assert len(keys) == len(set(keys))
    assert sum(int(o["wuji_verified_grasps"]) for o in objs) == commercial["verified_grasps"]
    assert sum(int(v) for v in commercial["verified_by_type"].values()) == commercial["verified_grasps"]
    assert all(int(o["wuji_verified_grasps"]) >= 1 and int(o["verified_grasps"]) >= 1 for o in objs)

    ho_keys = [(o["cat"], int(o["idx"])) for o in handover["objects"]]
    assert len(ho_keys) == len(set(ho_keys))
    assert set(ho_keys).issubset(set(keys))
