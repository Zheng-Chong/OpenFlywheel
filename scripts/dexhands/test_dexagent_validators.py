"""Pure-CPU unit tests for DexAgent tools, validators, STL hulls, grasp priors, and TactileContactBridge."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scripts.dexhands import (
    cpu_geometry as cg,
    dexagent_tools as dt,
    hand_registry as hr,
    tactile_bridge_unified as tbu,
)

# ---------------------------------------------------------------------------
# Group 1: Pure-CPU import hygiene, SDF primitives, and Sharpa STL hulls
# ---------------------------------------------------------------------------


def test_pure_cpu_import_hygiene_no_sim_or_trimesh():
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "import scripts.dexhands.hand_registry, "
        "scripts.dexhands.cpu_geometry, "
        "scripts.dexhands.dexagent_tools, "
        "scripts.dexhands.tactile_bridge_unified; "
        "banned = ('isaacsim', 'omni', 'pxr', 'mujoco', 'open3d', 'trimesh'); "
        "found = [m for m in sys.modules if any(m == b or m.startswith(b + '.') for b in banned)]; "
        "assert not found, f'Banned imports loaded: {found}'"
    )
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_analytic_sdfs_and_sharpa_stl_hulls():
    box = cg.BoxGeom(half_extents=(0.02, 0.03, 0.04))
    assert cg.geom_signed_distance(box, np.array([[0.0, 0.0, 0.0]]))[0] == pytest.approx(-0.02)
    assert cg.geom_signed_distance(box, np.array([[0.05, 0.0, 0.0]]))[0] == pytest.approx(0.03)

    sph = cg.SphereGeom(radius=0.025)
    assert cg.geom_signed_distance(sph, np.array([[0.0, 0.0, 0.0]]))[0] == pytest.approx(-0.025)
    assert cg.geom_signed_distance(sph, np.array([[0.05, 0.0, 0.0]]))[0] == pytest.approx(0.025)

    cap = cg.CapsuleGeom(radius=0.01, half_length=0.02)
    assert cg.geom_signed_distance(cap, np.array([[0.0, 0.0, 0.0]]))[0] == pytest.approx(-0.01)
    assert cg.geom_signed_distance(cap, np.array([[0.0, 0.0, 0.04]]))[0] == pytest.approx(0.01)

    cyl = cg.CylinderGeom(radius=0.02, half_length=0.03)
    assert cg.geom_signed_distance(cyl, np.array([[0.0, 0.0, 0.0]]))[0] == pytest.approx(-0.02)
    assert cg.geom_signed_distance(cyl, np.array([[0.04, 0.0, 0.0]]))[0] == pytest.approx(0.02)

    # Real Sharpa Wave URDF + STL hull check (with zero trimesh)
    rig = dt.HandRig.from_spec("sharpa_wave", "left")
    assert rig.flange_to_palm_z_m == pytest.approx(dt.SHARPA_FLANGE_TO_PALM_Z_M, abs=1e-5)
    assert abs(rig.pad_to_tip_offsets["thumb"][1]) == pytest.approx(0.02761, abs=1e-3)
    assert abs(rig.pad_to_tip_offsets["index"][1]) == pytest.approx(0.02601, abs=1e-3)

    hulls = rig.hull_geoms()
    assert len(hulls) == 3
    palm_hull = hulls["left_hand_C_MC"]
    assert float(cg.geom_signed_distance(palm_hull, palm_hull.center[None, :])[0]) < -0.005

    # Object intersecting palm visual hull fails clearance check
    q0 = rig.finger_targets(0.0)
    tf0 = rig.link_transforms(q0)
    palm_world_c = tf0["left_hand_C_MC"][:3, :3] @ palm_hull.center + tf0["left_hand_C_MC"][:3, 3]
    T_obj_inside = np.eye(4)
    T_obj_inside[:3, 3] = palm_world_c
    bad_clr = dt.check_palm_thumb_hull_clearance(rig, q0, (cg.SphereGeom(radius=0.015), T_obj_inside))
    assert bad_clr["ok"] is False
    assert bad_clr["min_clearance_m"] < 0.0

    T_obj_far = np.eye(4)
    T_obj_far[:3, 3] = np.array([0.0, 0.0, 0.5])
    good_clr = dt.check_palm_thumb_hull_clearance(rig, q0, (cg.SphereGeom(radius=0.015), T_obj_far))
    assert good_clr["ok"] is True


# ---------------------------------------------------------------------------
# Group 2: Multi-hand HandRig, Euler branches, & synergy pose utilities
# ---------------------------------------------------------------------------


def test_multihand_rig_joint_roles_and_euler_branch():
    assert dt.finger_of_joint("left_thumb_CMC_FE") == "thumb"
    assert dt.finger_of_joint("l_index_finger_pip") == "index"
    assert dt.finger_of_joint("right_little_1_joint") == "pinky"
    assert dt.finger_of_joint("RFJ2") == "ring"

    assert dt.joint_role("left_thumb_CMC_AA") == "thumb_oppose"
    assert dt.joint_role("l_index_finger_mcp_abd") == "abduct"
    assert dt.joint_role("l_thumb_ip") == "flex"
    assert dt.joint_role("left_little_1_joint") == "flex"
    assert dt.joint_role("LFJ5") == "pinky_arch"

    for name in ("sharpa_wave", "wuji_hand2_2", "wuji_hand2_1", "inspire_rh56dftp"):
        rig = dt.HandRig.from_spec(name, "left")
        assert len(rig.joints) == hr.get_dexhand_spec(name).dof
        q_open = rig.finger_targets(0.0)
        q_closed = rig.finger_targets(0.8)
        tips_open = rig.tip_positions(q_open)
        tips_closed = rig.tip_positions(q_closed)
        assert set(tips_open) == set(dt.FINGERS)
        assert float(np.linalg.norm(tips_open["index"] - tips_closed["index"])) > 0.005

    # Inspire asymmetric right thumb contact link
    ins_r = dt.HandRig.from_spec("inspire_rh56dftp", "right")
    assert ins_r.pad_links["thumb"] == "right_thumb_4"

    # Equivalent Euler branch recovery
    prev = np.array([0.2, 0.4, -0.3])
    e_equiv = np.array([prev[0] + np.pi, np.pi - prev[1], prev[2] + np.pi])
    best = dt.nearest_euler_branch(e_equiv, prev)
    assert np.allclose(dt.euler_to_mat(best), dt.euler_to_mat(e_equiv), atol=1e-9)
    assert np.max(np.abs(best - prev)) < 0.1


def test_synergy_utilities_and_executor_clamp():
    rig = dt.HandRig.from_spec("sharpa_wave", "left")
    closed = rig.finger_targets(0.75)

    opened = dt.open_targets(rig, closed, frac=0.6, curl=("middle", "ring", "pinky"))
    assert opened["left_index_MCP_FE"] < closed["left_index_MCP_FE"]

    spread = dt.spread_idle_fingers(rig, closed, ("ring", "pinky"))
    assert len(spread) == len(rig.joints)

    pressed = dt.press_targets(rig, closed, ("thumb", "index"), depth_rad=0.35, max_travel_m=0.004)
    shift = np.linalg.norm(rig.tip_positions(pressed)["index"] - rig.tip_positions(closed)["index"])
    assert shift <= 0.0045

    # One-sided press moving AWAY from surface normal triggers grip_posed + wrist_press
    p0 = rig.tip_positions(closed)["index"]
    p1 = rig.tip_positions(dt.press_targets(rig, closed, ("index",), depth_rad=0.25))["index"]
    # Point object normal along +(p1 - p0) so -(normal) opposes pad motion (lifting off surface)
    away_normal = p1 - p0
    pose = {
        "pos": [0.0, 0.0, 0.2],
        "euler": [0.0, 0.0, 0.0],
        "finger_targets": closed,
        "grip_fingers": ["index"],
        "normals": {"index": away_normal.tolist()},
    }
    clamp = dt.executor_clamp(rig, pose)
    assert clamp["one_sided"] is True
    assert clamp["grip_posed"] is True
    assert clamp["wrist_press"] is not None
    assert np.isclose(np.linalg.norm(clamp["wrist_press"]), dt.ONE_SIDED_PRESS_M, atol=1e-5)

    app_q = dt.approach_open_targets(rig, closed, frac=0.55, grip_fingers=("index",), grip_posed=True)
    assert app_q["left_index_MCP_FE"] == pytest.approx(closed["left_index_MCP_FE"])

    # cinch_fingers stops cleanly on contact against a placed sphere
    q_start = rig.finger_targets(0.1)
    tip_pos = rig.tip_positions(rig.finger_targets(0.5))["index"]
    T_sph = np.eye(4)
    T_sph[:3, 3] = tip_pos
    cinch = dt.cinch_fingers(rig, q_start, (cg.SphereGeom(radius=0.015), T_sph), fingers=("index",), max_steps=60)
    assert cinch["per_finger"]["index"]["gap_mm"] <= 5.0


# ---------------------------------------------------------------------------
# Group 3: Wrench quality (q1_metric, press_fraction, _hold_lp, grip_hold_quality)
# ---------------------------------------------------------------------------


def test_wrench_and_hold_quality_opposing_vs_one_sided():
    com = np.array([0.0, 0.0, 0.1])
    opposing_pinch = [
        {
            "link": "thumb",
            "geom": "thumb_pad",
            "point": np.array([-0.02, 0.0, 0.1]),
            "pos": np.array([-0.02, 0.0, 0.1]),
            "normal": np.array([1.0, 0.0, 0.0]),
            "force": 5.0,
            "mu": 1.2,
            "mu_torsion": 0.02,
        },
        {
            "link": "index",
            "geom": "index_pad",
            "point": np.array([0.02, 0.0, 0.1]),
            "pos": np.array([0.02, 0.0, 0.1]),
            "normal": np.array([-1.0, 0.0, 0.0]),
            "force": 5.0,
            "mu": 1.2,
            "mu_torsion": 0.02,
        },
    ]
    assert dt.q1_metric(opposing_pinch, com) > 0.01
    assert dt.press_fraction(opposing_pinch) < 0.05
    hq_ok = dt.grip_hold_quality(opposing_pinch, com, mass=0.15)
    assert hq_ok["opposed"] is True
    assert hq_ok["need_n"] is not None and hq_ok["need_n"] < dt.HOLD_NEED_OK_N

    # One-sided press (all pushing -z) has zero force closure and press_fraction ~ 1.0
    one_sided = [
        {
            "link": "index",
            "point": np.array([0.01, 0.0, 0.12]),
            "normal": np.array([0.0, 0.0, -1.0]),
            "force": 5.0,
            "mu": 1.2,
            "mu_torsion": 0.02,
        },
        {
            "link": "middle",
            "point": np.array([-0.01, 0.0, 0.12]),
            "normal": np.array([0.0, 0.0, -1.0]),
            "force": 5.0,
            "mu": 1.2,
            "mu_torsion": 0.02,
        },
    ]
    assert dt.q1_metric(one_sided, com) == pytest.approx(0.0)
    assert dt.press_fraction(one_sided) > 0.99
    hq_bad = dt.grip_hold_quality(one_sided, com, mass=0.15)
    assert hq_bad["opposed"] is False
    assert hq_bad["need_n"] is None

    # Off-COM pinch needs strictly more force than centered 3-finger pinch
    off_com_pinch = [
        dict(opposing_pinch[0], point=np.array([-0.02, 0.0, 0.14]), pos=np.array([-0.02, 0.0, 0.14])),
        dict(opposing_pinch[1], point=np.array([0.02, 0.0, 0.14]), pos=np.array([0.02, 0.0, 0.14])),
    ]
    hq_off = dt.grip_hold_quality(off_com_pinch, com, mass=0.20)
    three_finger = opposing_pinch + [
        {
            "link": "middle",
            "point": np.array([0.02, 0.02, 0.1]),
            "pos": np.array([0.02, 0.02, 0.1]),
            "normal": np.array([-1.0, 0.0, 0.0]),
            "force": 5.0,
            "mu": 1.2,
            "mu_torsion": 0.02,
        }
    ]
    hq_three = dt.grip_hold_quality(three_finger, com, mass=0.20)
    assert hq_off["need_n"] is not None and hq_three["need_n"] is not None
    assert hq_off["need_n"] > hq_three["need_n"]


# ---------------------------------------------------------------------------
# Group 4: Verifiers (static_grip, penetration, opposition, force closure)
# ---------------------------------------------------------------------------


def test_cpu_verifiers_static_grip_penetration_and_opposition():
    rig = dt.HandRig.from_spec("sharpa_wave", "left")
    q = rig.finger_targets(0.45)
    pads = rig.pad_positions(q)
    mid = 0.5 * (pads["thumb"] + pads["index"])
    radius = float(np.linalg.norm(pads["index"] - pads["thumb"]) * 0.5)
    T_sph = np.eye(4)
    T_sph[:3, 3] = mid

    cons = dt.static_grip(rig, q, (cg.SphereGeom(radius=radius), T_sph), band_m=0.015, fingers=("thumb", "index"))
    assert len(cons) >= 2

    pen_bad = dt.check_penetration(rig, q, (cg.SphereGeom(radius=0.05), T_sph), floor_z=1.0, pen_ok_m=0.002)
    assert pen_bad["ok"] is False
    assert pen_bad["floor_pen_m"] > 0.5

    obs_a = tbu.ContactObservation(
        finger="thumb",
        link_name="left_thumb_elastomer",
        side="left",
        source="native_contact",
        unit="N",
        normal_force_N=4.0,
        position_w=np.array([-0.02, 0.0, 0.0]),
        normal_w=np.array([1.0, 0.0, 0.0]),
    )
    obs_b = tbu.ContactObservation(
        finger="index",
        link_name="left_index_elastomer",
        side="left",
        source="native_contact",
        unit="N",
        normal_force_N=4.0,
        position_w=np.array([0.02, 0.0, 0.0]),
        normal_w=np.array([-1.0, 0.0, 0.0]),
    )
    opp_ok = dt.grasp_opposition_test([obs_a, obs_b], com=np.zeros(3))
    assert opp_ok["ok"] is True
    assert opp_ok["opposition_deg"] == pytest.approx(180.0)

    fc_ok = dt.force_closure_check([obs_a, obs_b], com=np.zeros(3))
    assert fc_ok["ok"] is True
    assert fc_ok["q1"] > 0.01

    assert dt.check_contact([obs_a, obs_b], required_links=("thumb", "index"))["ok"] is True
    assert dt.check_contact([obs_a], min_links=2)["ok"] is False
    assert dt.check_contact_force([obs_a, obs_b], min_force_N=2.0)["ok"] is True
    assert dt.check_contact_force([obs_a, obs_b], min_force_N=12.0)["ok"] is False


# ---------------------------------------------------------------------------
# Group 5: Grasp priors (URDF sign, BODex, DexGraspNet, Video)
# ---------------------------------------------------------------------------


def test_grasp_prior_adapters(tmp_path: Path):
    rig = dt.HandRig.from_spec("sharpa_wave", "left")
    assert dt.joint_sign_from_urdf(rig.kin.urdf_path, "", rig) == 1.0

    # Mirrored synthetic URDF triggers -1.0 sign detection
    jname = rig.joints[0]
    lo, hi = rig.finger_range[jname]
    mirrored_xml = ET.Element("robot", name="mirror")
    j_el = ET.SubElement(mirrored_xml, "joint", name=jname, type="revolute")
    ET.SubElement(j_el, "limit", lower=str(-hi), upper=str(-lo))
    assert dt.joint_sign_from_urdf(mirrored_xml, "", rig) == -1.0

    # BODex .npz adapter -> DexAgentGraspPrior -> affordance dict
    npz_path = tmp_path / "bodex.npz"
    T_rel = np.eye(4)
    T_rel[:3, 3] = np.array([0.0, 0.0, 0.15])
    base_pose_rel = np.broadcast_to(T_rel, (2, 3, 4, 4)).copy()
    joints_arr = np.zeros((2, 3, len(rig.joints)), dtype=np.float64)
    joints_arr[0, 1, :] = 0.25
    joints_arr[0, 2, :] = 0.45
    np.savez(
        npz_path,
        grasp_error=np.array([0.05, 0.4]),
        joint_names=np.array(list(rig.joints)),
        base_pose_rel=base_pose_rel,
        joints=joints_arr,
    )
    cands = dt.adapt_bodex_prior(npz_path, rig, top_k=1)
    assert len(cands) == 1
    assert cands[0].source == "bodex"
    aff_entry = cands[0].to_affordance_dict(rig.spec)
    assert len(aff_entry["target_qpos"]) == 22

    # DexGraspNet adapter drops below-table grasps (p_w.z < min_wrist_z)
    rest_palm = rig.link_transforms()[rig.palm_link][:3, 3]
    dgn_grasps = [
        {"translation": [0.0, 0.0, -0.5], "rotation": np.eye(3).tolist(), "qpos": {}, "energy": -1.0},
        {
            "translation": [0.0, 0.0, float(rest_palm[2]) + 0.12],
            "rotation": np.eye(3).tolist(),
            "qpos": {rig.joints[0]: 0.3},
            "energy": 0.2,
            "E_fc": 0.05,
            "E_dis": 0.001,
            "E_pen": 0.0,
        },
    ]
    dgn_cands = dt.adapt_dexgraspnet_prior(dgn_grasps, rig, min_wrist_z=0.05)
    assert len(dgn_cands) == 1
    assert dgn_cands[0].pos[2] >= 0.05

    # Video prior from EgoDex-style keypoints
    kp = {
        "wrist": [0.0, 0.0, 0.3],
        "index": [[0.03, 0.07, 0.3], [0.03, 0.11, 0.3]],
        "middle": [[0.01, 0.07, 0.3], [0.01, 0.11, 0.3]],
        "ring": [[-0.01, 0.07, 0.3], [-0.01, 0.11, 0.3]],
        "pinky": [[-0.03, 0.07, 0.3], [-0.03, 0.11, 0.3]],
    }
    vp = dt.adapt_video_prior(kp, rig)
    assert vp.source == "video_prior"
    assert len(vp.finger_targets) == 22


# ---------------------------------------------------------------------------
# Group 6: Unified Tactile & Contact Bridge
# ---------------------------------------------------------------------------


def _pack_wuji_packet(point_unit: str, fx_pts: list[float], agg_fx: float = 0.0) -> tuple[dict, bytes]:
    fmt = {
        "v": 1,
        "encoding": "point_array",
        "unit": point_unit,
        "point_count": len(fx_pts),
        "point_stride": 12,
        "aggregate_stride": 16,
        "point_fields": [
            {"name": "fx", "type": "f32", "offset": 0, "unit": point_unit},
            {"name": "fy", "type": "f32", "offset": 4, "unit": point_unit},
            {"name": "fz", "type": "f32", "offset": 8, "unit": point_unit},
        ],
        "aggregate_fields": [
            {"name": "fx", "type": "f32", "offset": 0},
            {"name": "fy", "type": "f32", "offset": 4},
            {"name": "fz", "type": "f32", "offset": 8},
            {"name": "temperature", "type": "f32", "offset": 12},
        ],
    }
    buf = bytearray()
    for val in fx_pts:
        buf.extend(struct.pack("<fff", float(val), 0.0, 0.0))
    buf.extend(struct.pack("<ffff", float(agg_fx), 0.0, 0.0, 29.5))
    return fmt, bytes(buf)


def test_tactile_bridge_native_tacmap_wuji_and_lag():
    bridge = tbu.TactileContactBridge("sharpa_wave", side="left")

    # 1. Native RobotManager.get_tactile_contact() schema (Newtons)
    native_payload = {
        0: {
            "schema": "robodojo.native_normal_contact.v1",
            "timestamp_s": 1.2,
            "link_names": ["left_thumb_elastomer", "left_index_elastomer", "left_pinky_elastomer"],
            "normal_force_world_N": [[-3.5, 0.0, 0.0], [3.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "link_pose_wxyz": [
                [-0.02, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
                [0.02, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
                [0.04, 0.03, 0.1, 1.0, 0.0, 0.0, 0.0],
            ],
            "unit": "N",
            "hardware_connected": False,
        }
    }

    class _MockRM:
        def get_tactile_contact(self, robot, env_idx_list=None):
            return native_payload

    class _MockTacmap:
        def metric_depth(self):
            arr = np.zeros((1, 5, 8, 8), dtype=np.float64)
            arr[0, 0, 4, 4] = 0.0022  # 2.2 mm depth on thumb (STRICTLY metres, never Newtons!)
            return arr

    # 2. Calibrated joint lag detector
    joints, _, _ = bridge.spec.load_joint_limits("left")
    cmd_seq = np.zeros((10, len(joints)), dtype=np.float64)
    meas_seq = np.zeros((10, len(joints)), dtype=np.float64)
    meas_seq[:, :] = -0.015  # 0.015 rad normal free-air tracking lag
    bridge.calibrator.fit_baseline(cmd_seq, meas_seq, joints)

    q_cmd = np.zeros(len(joints), dtype=np.float64)
    q_meas = np.full(len(joints), -0.015, dtype=np.float64)
    # Normal lag -> NOT in contact
    lag_free = bridge.from_joint_lag(q_cmd, q_meas, joints)
    assert all(not o.in_contact for o in lag_free)

    # Blocked middle finger lags 0.12 rad -> triggers contact
    mid_idx = next(i for i, j in enumerate(joints) if "middle_MCP_FE" in j)
    q_meas[mid_idx] = -0.12
    snap = bridge.read_from_robot_manager(
        _MockRM(),
        robot=object(),
        env_idx=0,
        tacmap=_MockTacmap(),
        q_cmd=q_cmd,
        q_meas=q_meas,
        joint_names=joints,
    )

    assert "thumb" in snap.active_fingers and "index" in snap.active_fingers
    assert "middle" in snap.active_fingers
    assert "pinky" not in snap.active_fingers
    assert snap.total_normal_force_N == pytest.approx(7.0)
    assert snap.max_metric_depth_m == pytest.approx(0.0022)

    tac_obs = [o for o in snap.observations if o.source == "tacmap"]
    assert all(o.unit == "m" and o.normal_force_N is None for o in tac_obs)

    # Opposing contact & DexAgent force closure directly from snapshot
    opp = snap.opposing_contact(com=np.array([0.0, 0.0, 0.1]))
    assert opp["ok"] is True
    assert set(opp["pair"]) == {"thumb", "index"}
    fc = dt.force_closure_check(snap.to_dexagent_contacts(), com=np.array([0.0, 0.0, 0.1]))
    assert fc["ok"] is True

    # 3. Wuji tactile unit safety: "normalized" NEVER sets normal_force_N; "N" populates it
    wuji_bridge = tbu.TactileContactBridge("wuji_hand2_2", side="left")
    fmt_norm, raw_norm = _pack_wuji_packet("normalized", [0.45, 0.60], agg_fx=0.0)
    obs_norm = wuji_bridge.from_wuji_packet(fmt_norm, raw_norm, finger="thumb")
    assert obs_norm.unit == "normalized"
    assert obs_norm.normal_force_N is None
    assert obs_norm.normalized_load == pytest.approx(0.60)
    assert obs_norm.in_contact is True

    fmt_n, raw_n = _pack_wuji_packet("N", [1.5, 2.0], agg_fx=3.5)
    obs_n = wuji_bridge.from_wuji_packet(fmt_n, raw_n, finger="index")
    assert obs_n.unit == "N"
    assert obs_n.normal_force_N == pytest.approx(3.5)
    assert obs_n.in_contact is True

    # Unit guard: ContactObservation forbids normal_force_N when unit != "N"
    with pytest.raises(ValueError, match="Unit mismatch"):
        tbu.ContactObservation(
            finger="thumb",
            link_name="thumb",
            side="left",
            source="tacmap",
            unit="m",
            normal_force_N=1.0,
        )


# ---------------------------------------------------------------------------
# Group 7: Iteration-2 adversarial regressions (Capsule witness, NaN/zero-norm,
#          hull-vs-floor, Inspire right_thumb_1_joint, HAND_SPECS pruning)
# ---------------------------------------------------------------------------


def test_capsule_surface_witness_and_static_grip_on_capsule():
    box = cg.BoxGeom(half_extents=(0.05, 0.05, 0.05))
    cap = cg.CapsuleGeom(radius=0.02, half_length=0.04, axis="z")
    T_cap = np.eye(4, dtype=np.float64)
    T_cap[:3, 3] = np.array([0.10, 0.0, 0.0])

    # Off-axis CapsuleGeom.signed_distance must reflect true radial distance
    assert cg.geom_signed_distance(cap, np.array([[0.02, 0.0, 0.0]]))[0] == pytest.approx(0.0, abs=1e-9)
    assert cg.geom_signed_distance(cap, np.array([[0.05, 0.0, 0.0]]))[0] == pytest.approx(0.03, abs=1e-9)

    d, pa, pb = cg.pair_closest_distance(box, np.eye(4, dtype=np.float64), cap, T_cap)
    assert d == pytest.approx(0.03, abs=1e-4)
    assert pa[0] == pytest.approx(0.05, abs=1e-4)
    assert pb[0] == pytest.approx(0.08, abs=1e-4)
    assert float(cap.signed_distance(pb[None, :], T_world=T_cap)[0]) == pytest.approx(0.0, abs=1e-4)

    rig = dt.HandRig.from_spec("sharpa_wave", "left")
    q_open = rig.finger_targets(0.0)
    tip_idx = rig.tip_positions(q_open)["index"]
    T_cap_obj = np.eye(4, dtype=np.float64)
    T_cap_obj[:3, 3] = tip_idx + np.array([0.0, -0.025, 0.0])
    cap_obj = cg.CapsuleGeom(radius=0.025, half_length=0.05, axis="z")

    cons = dt.static_grip(rig, q_open, (cap_obj, T_cap_obj), band_m=0.02, fingers=("index",))
    assert len(cons) >= 1
    for c in cons:
        sd = float(cap_obj.signed_distance(c["pos"][None, :], T_world=T_cap_obj)[0])
        assert abs(sd) < 1e-4


def test_degenerate_zero_norm_and_non_finite_contacts_rejected():
    import warnings

    com = np.array([0.0, 0.0, 0.10])
    zero_norm = [
        {"link": "thumb", "pos": [-0.03, 0.0, 0.10], "normal": [0.0, 0.0, 0.0], "force": 2.0},
        {"link": "index", "pos": [0.03, 0.0, 0.10], "normal": [-1.0, 0.0, 0.0], "force": 2.0},
    ]
    nan_pos = [
        {"link": "thumb", "pos": [float("nan"), 0.0, 0.10], "normal": [1.0, 0.0, 0.0], "force": 3.0},
        {"link": "index", "pos": [0.03, 0.0, 0.10], "normal": [-1.0, 0.0, 0.0], "force": 3.0},
    ]
    # Include two valid opposing contacts alongside one Inf contact to verify no ok=True leak
    mixed_inf = [
        {"link": "thumb", "pos": [-0.03, 0.0, 0.10], "normal": [1.0, 0.0, 0.0], "force": 3.0},
        {"link": "index", "pos": [0.03, 0.0, 0.10], "normal": [-1.0, 0.0, 0.0], "force": 3.0},
        {"link": "middle", "pos": [0.03, 0.02, 0.10], "normal": [-1.0, 0.0, 0.0], "force": float("inf")},
    ]
    good = mixed_inf[:2]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert dt.friction_cone_edges([0.0, 0.0, 0.0], 1.2) == []
        assert dt.friction_cone_edges([float("nan"), 0.0, 0.0], 1.2) == []

        for contacts, cm in ((zero_norm, com), (nan_pos, com), (mixed_inf, com), (good, [0.0, float("nan"), 0.1])):
            assert dt.q1_metric(contacts, cm) == 0.0
            assert dt._hold_lp(contacts, cm, [0.0, 0.0, -1.0, 0.0, 0.0, 0.0], 1.0, 0.02) is None
            hq = dt.grip_hold_quality(contacts, cm, mass=0.2)
            assert hq["opposed"] is False
            assert hq["need_n"] is None
            opp = dt.grasp_opposition_test(contacts, cm)
            assert opp["ok"] is False
            assert opp["issues"]
            fc = dt.force_closure_check(contacts, cm)
            assert fc["ok"] is False
            assert fc["q1"] == 0.0
            assert fc["issues"]

        assert dt.press_fraction(zero_norm) == 1.0
        assert dt.press_fraction(nan_pos) == 1.0
        assert dt.press_fraction(mixed_inf) == 1.0
        assert dt.check_contact(mixed_inf)["ok"] is False
        assert dt.check_contact_force(mixed_inf)["ok"] is False


def test_hull_vs_floor_penetration_and_inspire_thumb_and_compat_sync():
    # 1. Hull-vs-floor check catches visual hull protrusion below coarse collision geoms
    rig = dt.HandRig.from_spec("sharpa_wave", "left")
    q = rig.finger_targets(0.3)
    Tw = np.eye(4, dtype=np.float64)
    Tw[:3, :3] = dt.euler_to_mat([np.pi, 1.1780972450961724, 0.0])
    tf = rig.link_transforms(q, T_wrist=Tw)
    col_min_z = min(
        float(
            np.min(
                e.geom.hull_vertices @ e.geom._effective_T(tf[e.link])[2, :3] + e.geom._effective_T(tf[e.link])[2, 3]
            )
        )
        if isinstance(e.geom, cg.ConvexHullGeom)
        else float(np.min(e.geom.surface_samples(n=48, T_world=tf[e.link])[:, 2]))
        for e in rig.collision_geoms()
        if e.link in tf
    )
    hull_min_z = min(
        float(np.min(h.hull_vertices @ h._effective_T(tf[lk])[2, :3] + h._effective_T(tf[lk])[2, 3]))
        for lk, h in rig.hull_geoms().items()
        if lk in tf
    )
    assert hull_min_z < col_min_z - 0.0008
    floor_z = 0.5 * (hull_min_z + col_min_z)

    pen_no_hull = dt.check_penetration(rig, q, (), T_wrist=Tw, floor_z=floor_z, pen_ok_m=0.0002, include_hulls=False)
    pen_with_hull = dt.check_penetration(rig, q, (), T_wrist=Tw, floor_z=floor_z, pen_ok_m=0.0002, include_hulls=True)
    assert pen_no_hull["floor_pen_m"] == pytest.approx(0.0)
    assert pen_with_hull["ok"] is False
    assert pen_with_hull["floor_pen_m"] > 0.0004

    # 2. Inspire right_thumb_1_joint role + HandRig palm_link_suffix resolution
    assert dt.joint_role("right_thumb_1_joint") == "thumb_oppose"
    assert dt.joint_role("left_thumb_swing_joint") == "thumb_oppose"
    assert dt.joint_role("left_thumb_1_joint") == "flex"
    ins_r = dt.HandRig.from_spec("inspire_rh56dftp", "right")
    assert "right_thumb_1_joint" not in ins_r.flexion_joints("thumb")
    assert "right_thumb_2_joint" in ins_r.flexion_joints("thumb")
    wuji_rig = dt.HandRig.from_spec("wuji_hand2_2", "left")
    assert wuji_rig.palm_link == "l_wrist"

    # 3. _CompatHandSpecs._sync prunes keys removed from DEXHAND_REGISTRY
    from dataclasses import replace

    from scripts.objects import verify_affordance_dexhand_sim as vads

    temp_spec = replace(hr.INSPIRE_RH56DFTP_SPEC, name="temp_prune_test_hand", aliases=())
    hr.register_dexhand_spec(temp_spec)
    try:
        assert "temp_prune_test_hand" in vads.HAND_SPECS
    finally:
        hr.DEXHAND_REGISTRY.pop("temp_prune_test_hand", None)
    assert "temp_prune_test_hand" not in vads.HAND_SPECS
    assert "temp_prune_test_hand" not in list(vads.HAND_SPECS.keys())


def test_grasp_opposition_test_zero_forces_with_min_force_zero_no_warning():
    import warnings

    com = np.array([0.0, 0.0, 0.10])
    zero_forces = [
        {"link": "thumb", "pos": [-0.03, 0.0, 0.10], "normal": [1.0, 0.0, 0.0], "force": 0.0},
        {"link": "index", "pos": [0.03, 0.0, 0.10], "normal": [-1.0, 0.0, 0.0], "force": 0.0},
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        opp = dt.grasp_opposition_test(zero_forces, com, min_force_N=0.0)
    assert opp["ok"] is False
    assert opp["groups"] == []
    assert opp["total_force_N"] == 0.0
