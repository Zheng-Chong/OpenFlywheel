"""CPU unit tests for `g1d_pick_beverage_row` (dense 3-column retail-shelf beverage lineup, full 350 ml can &
550 ml water bottle simulated masses, CPU-FK + real URDF STL narrow-corridor overhead descent & neighbor clearances
across all 3 columns, vendor-Kp static force equilibrium, dexhand_policy compliance, and zero-disturbance audit)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.datagen import dexhand_policy
from scripts.datagen.plugins import (
    g1d_pick_beverage_row_sharpa as plugin,
    g1d_place_beverage_sharpa as place_plugin,
)
from scripts.dexhands import (
    beverage_row_layouts as brl,
    beverage_row_sharpa as brs,
    hand_registry as hr,
    kinematics as kin,
)
from scripts.objects import plastic_bottle_shape as pbs

ROOT = Path(__file__).resolve().parents[2]


def _load_stl_verts(path: Path) -> np.ndarray:
    data = path.read_bytes()
    ntri = struct.unpack("<I", data[80:84])[0]
    arr = np.frombuffer(
        data,
        dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")]),
        offset=84,
        count=ntri,
    )
    pts = arr["v"].reshape(-1, 3).astype(np.float64)
    q = np.round(pts * 1000.0).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_index=True)
    return pts[idx]


def _load_hand_stl_meshes(robot_dir: Path, urdf_root: ET.Element, side: str) -> dict[str, np.ndarray]:
    prefixes = (
        f"{side}_hand_",
        f"{side}_thumb_",
        f"{side}_index_",
        f"{side}_middle_",
        f"{side}_ring_",
        f"{side}_pinky_",
        f"{side}_wrist_yaw",
    )
    out: dict[str, np.ndarray] = {}
    for link in urdf_root.findall("link"):
        name = link.attrib["name"]
        if not name.startswith(prefixes):
            continue
        pts_list = []
        for col in link.findall("collision"):
            mesh_el = col.find(".//mesh")
            if mesh_el is None:
                continue
            p = robot_dir / mesh_el.attrib["filename"]
            if not p.exists() or p.stat().st_size <= 256:
                continue
            v = _load_stl_verts(p)
            orig = col.find("origin")
            if orig is not None:
                xyz = np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()])
                rpy = np.array([float(x) for x in orig.attrib.get("rpy", "0 0 0").split()])
                v = (Rotation.from_euler("xyz", rpy).as_matrix() @ v.T).T + xyz
            pts_list.append(v)
        if pts_list:
            out[name] = np.vstack(pts_list)
    return out


def _drink_outer_radius(bev_key: str, r_body: float, z_rel: np.ndarray) -> np.ndarray | float:
    if bev_key != "water_bottle":
        return r_body
    r_nbr = np.where(z_rel <= pbs.Z_SH, pbs.R, np.where(z_rel >= pbs.CAP_Z0, pbs.CAP_R, pbs.R))
    sh_mask = (z_rel > pbs.Z_SH) & (z_rel < pbs.CAP_Z0)
    if np.any(sh_mask):
        r_nbr = r_nbr.copy()
        r_nbr[sh_mask] = [pbs.outer_radius(float(z), with_cap=True) for z in z_rel[sh_mask]]
    return r_nbr


@pytest.mark.parametrize("per_col", [4, 5])
def test_beverage_row_layout_geometry_and_full_masses(tmp_path: Path, per_col: int):
    out_dir = brl.generate_seed(tmp_path, seed=8400, count=3, per_col=per_col)
    seen_targets = []
    for lid in range(3):
        data = json.loads((out_dir / f"g1d_pick_beverage_row_{lid}.json").read_text(encoding="utf-8"))
        gen = data["Generalization"]
        assert gen["per_col"] == per_col
        assert gen["total_drinks"] == 3 * per_col
        seen_targets.append(gen["target_beverage"])

        entries = [e for es in data["Rigid"].values() for e in es]
        assert len(entries) == 3 * per_col
        labels = [e["label"] for e in entries]
        assert labels.count("target_drink") == 1
        assert len(set(labels)) == 3 * per_col

        # Verify 3 densely packed columns, each containing `per_col` items of a single beverage type
        by_col: dict[int, list[dict]] = {}
        for e in entries:
            by_col.setdefault(e["column_idx"], []).append(e)
        assert sorted(by_col.keys()) == [0, 1, 2]
        for ci, col_entries in by_col.items():
            assert len(col_entries) == per_col
            assert len({e["beverage_type"] for e in col_entries}) == 1
            bev = col_entries[0]["beverage_type"]
            for e in col_entries:
                m = float(e["physics"]["mass"])
                mcap = float(e["physics"]["mass_cap"])
                assert m <= mcap, f"mass {m} would be clipped by mass_cap {mcap}"
                if bev in ("sprite", "pepsi"):
                    assert m == pytest.approx(brl.FULL_CAN_350ML_MASS_KG, abs=1e-4)
                    assert m >= plugin.MIN_CAN_MASS_KG
                elif bev == "water_bottle":
                    assert m >= plugin.MIN_WATER_BOTTLE_MASS_KG
                # Verify tabletop bounds (1.20 m x 0.60 m desk: x in [-0.55, 0.55], y in [-0.56, -0.04])
                x, y, z = e["default_pos"]
                assert -0.55 <= x <= 0.55
                assert -0.56 <= y <= -0.04
                assert z > brl.TABLE_HEIGHT

        # Verify realistic dense retail-shelf spacing: zero overlap AND genuinely tight gaps!
        col_x = gen["col_x_m"]
        col_pitches = [col_x[1] - col_x[0], col_x[2] - col_x[1]]
        for cp in col_pitches:
            assert 0.080 <= cp <= 0.092, f"column pitch {cp * 1000:.1f}mm outside dense retail-shelf range 80-92 mm"
        assert 0.076 <= gen["row_pitch_m"] <= 0.088, (
            f"row pitch {gen['row_pitch_m'] * 1000:.1f}mm outside dense retail-shelf range 76-88 mm"
        )

        pts = np.array([e["default_pos"][:2] for e in entries])
        rads = [float(e["beverage_radius_m"]) for e in entries]
        min_gap = 1e9
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                d = float(np.linalg.norm(pts[i] - pts[j]))
                gap = d - rads[i] - rads[j]
                min_gap = min(min_gap, gap)
                assert gap >= 0.015, f"pair ({i},{j}) overlapping or too close: gap={gap * 1000:.1f}mm"
        # Confirm layout is genuinely dense (not sparse > 40 mm open-air gaps!)
        assert min_gap <= 0.025, f"layout too sparse (min surface gap={min_gap * 1000:.1f}mm > 25 mm)"

    assert seen_targets == ["sprite", "pepsi", "water_bottle"]


def test_overhead_narrow_corridor_clearances_across_all_three_dense_columns():
    """Verify swept vertical descent (`OPEN`) and contact (`CLOSED`) clearances across all 3 dense columns
    using real URDF STL meshes (when present locally) and Sharpa capsules."""
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    urdf_root = ET.parse(robot_dir / "robot.urdf").getroot()
    spec = hr.SHARPA_WAVE_SPEC

    grid = brl.column_slot_positions(per_col=brl.DEFAULT_PER_COL)
    drinks = []
    for ci, bev_key in enumerate(brl.DEFAULT_COLUMN_ORDER):
        sp = brl.BEVERAGE_SPECS[bev_key]
        for ri, (x, y) in enumerate(grid[ci]):
            drinks.append((bev_key, ci, ri, x, y, sp.radius_m, sp.height_m))

    for ci, bev_key in enumerate(brl.DEFAULT_COLUMN_ORDER):
        sp = brl.BEVERAGE_SPECS[bev_key]
        tx, ty = grid[ci][0]
        out = -1.0 if tx < -0.02 else 1.0
        side = "left" if out < 0 else "right"
        joints = contract["hands"][side]["joints"]
        flange = f"{side}_hand_flange"

        if bev_key == "water_bottle":
            rot, reach = brs.top_cap_grasp(out)
            grip_z = brl.TABLE_HEIGHT + brs.CAP_GRIP_Z_ABOVE_BOTTOM
            q_open, q_cls = brs.CAP_OPEN_POSE, brs.CAP_CLOSED_POSE
            dz_sweep = (0.0, 0.015, 0.030, 0.060)
        else:
            rot, reach = brs.can_top_grasp(out, sp.radius_m, bev_type=bev_key)
            grip_z = brl.TABLE_HEIGHT + sp.height_m - brs.CAN_GRIP_DEPTH_M
            q_open, q_cls, _ = brs.can_claw_poses(sp.radius_m, bev_type=bev_key)
            dz_sweep = (0.0, 0.012, 0.025, 0.050, 0.090)
        r_fw = rot.as_matrix()

        # 1. Capsule check (always runs, even without LFS STLs)
        for phase, q22, dzs in (("open", q_open, dz_sweep), ("closed", q_cls, (0.0,))):
            tf = kin.fk(urdf_root, {j: float(v) for j, v in zip(joints, q22)})
            t_f = np.linalg.inv(tf[flange])
            min_nbr = 1e9
            min_table = 1e9
            for dz in dzs:
                p_fl = np.array([tx, ty, grip_z + dz]) - r_fw @ reach
                for cap in spec.capsules:
                    lname = f"{side}_{cap.link_suffix}"
                    if lname not in tf:
                        continue
                    t_loc = t_f @ tf[lname]
                    for s in (0.0, 0.5, 1.0):
                        pt_loc = (1.0 - s) * np.array(cap.p0) + s * np.array(cap.p1)
                        pw = p_fl + r_fw @ (t_loc @ np.r_[pt_loc, 1.0])[:3]
                        min_table = min(min_table, float(pw[2] - brl.TABLE_HEIGHT - cap.radius))
                        for d_bk, d_ci, d_ri, dx, dy, dr, dh in drinks:
                            if d_ci == ci and d_ri == 0:
                                continue
                            z_rel = float(pw[2] - brl.TABLE_HEIGHT)
                            dz_above = max(0.0, z_rel - dh)
                            r_nbr = pbs.outer_radius(z_rel, with_cap=True) if d_bk == "water_bottle" else dr
                            d_xy = max(0.0, float(np.hypot(pw[0] - dx, pw[1] - dy) - r_nbr))
                            min_nbr = min(min_nbr, float(np.hypot(d_xy, dz_above) - cap.radius))
            assert min_table >= 0.080, f"{bev_key} {phase} table clearance too small: {min_table * 1000:.1f}mm"
            assert min_nbr >= 0.005, f"{bev_key} {phase} capsule neighbor clearance too small: {min_nbr * 1000:.1f}mm"

        # 2. Exact URDF STL vertex check (runs whenever real STL meshes are present locally)
        meshes = _load_hand_stl_meshes(robot_dir, urdf_root, side)
        if meshes:
            for phase, q22, dzs in (("open", q_open, dz_sweep), ("closed", q_cls, (0.0,))):
                tf = kin.fk(urdf_root, {j: float(v) for j, v in zip(joints, q22)})
                t_f = np.linalg.inv(tf[flange])
                min_nbr_stl = 1e9
                min_self_stl = 1e9
                for dz in dzs:
                    p_fl = np.array([tx, ty, grip_z + dz]) - r_fw @ reach
                    for lname, verts in meshes.items():
                        if lname not in tf:
                            continue
                        t_loc = t_f @ tf[lname]
                        pw = (r_fw @ ((t_loc[:3, :3] @ verts.T) + t_loc[:3, 3:4])).T + p_fl
                        z_rel = pw[:, 2] - brl.TABLE_HEIGHT
                        if phase == "open":
                            r_self = _drink_outer_radius(bev_key, sp.radius_m, z_rel)
                            d_self = np.hypot(
                                np.maximum(0.0, np.hypot(pw[:, 0] - tx, pw[:, 1] - ty) - r_self),
                                np.maximum(0.0, z_rel - sp.height_m),
                            )
                            min_self_stl = min(min_self_stl, float(d_self.min()))
                        for d_bk, d_ci, d_ri, dx, dy, dr, dh in drinks:
                            if d_ci == ci and d_ri == 0:
                                continue
                            r_nbr = _drink_outer_radius(d_bk, dr, z_rel)
                            d_nbr = np.hypot(
                                np.maximum(0.0, np.hypot(pw[:, 0] - dx, pw[:, 1] - dy) - r_nbr),
                                np.maximum(0.0, z_rel - dh),
                            )
                            min_nbr_stl = min(min_nbr_stl, float(d_nbr.min()))
                assert min_nbr_stl >= 0.005, (
                    f"{bev_key} {phase} real-STL neighbor clearance too small: {min_nbr_stl * 1000:.1f}mm"
                )
                if phase == "open":
                    assert min_self_stl >= 0.005, (
                        f"{bev_key} open real-STL descent self-clearance too small: {min_self_stl * 1000:.1f}mm"
                    )


def test_pregrasp_transit_and_idle_arm_clear_tall_water_bottle():
    """Verify init -> pick_abduct_q -> overhead_ready_q sweep and idle clear_park_q clear table & all 15 drinks."""
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    root = ET.parse(robot_dir / "robot.urdf").getroot()
    spec = hr.SHARPA_WAVE_SPEC
    r_root = Rotation.from_quat([0.0, 0.0, 0.70710678, 0.70710678]).as_matrix()
    p_root = np.array([0.0, -0.82, 0.1115], dtype=float)

    grid = brl.column_slot_positions(per_col=brl.DEFAULT_PER_COL)
    drinks = [
        (bk, x, y, brl.BEVERAGE_SPECS[bk].radius_m, brl.BEVERAGE_SPECS[bk].height_m)
        for ci, bk in enumerate(brl.DEFAULT_COLUMN_ORDER)
        for x, y in grid[ci]
    ]

    def _world_capsules(side: str, lift: float, wp: float, q_arm: np.ndarray, q_hand: np.ndarray):
        arm_joints = [
            f"{side}_shoulder_pitch_joint",
            f"{side}_shoulder_roll_joint",
            f"{side}_shoulder_yaw_joint",
            f"{side}_elbow_joint",
            f"{side}_wrist_roll_joint",
            f"{side}_wrist_pitch_joint",
            f"{side}_wrist_yaw_joint",
        ]
        qd = {"LZ_mt_Joint": 0.5 * lift, "LZ_it_Joint": 0.5 * lift, "torso_Joint": 0.0, "Yaw_Joint": wp}
        for j, v in zip(arm_joints, q_arm):
            qd[j] = float(v)
        for j, v in zip(contract["hands"][side]["joints"], q_hand):
            qd[j] = float(v)
        tf = kin.fk(root, qd)
        pts = []
        for cap in spec.capsules:
            ln = f"{side}_{cap.link_suffix}"
            if ln not in tf:
                continue
            t_loc = tf[ln]
            for s in (0.0, 0.5, 1.0):
                pl = (t_loc @ np.r_[(1.0 - s) * np.array(cap.p0) + s * np.array(cap.p1), 1.0])[:3]
                pw = p_root + r_root @ pl
                pts.append((pw, cap.radius))
        return pts

    # 1. Idle arm (clear_park_q) hangs naturally at side behind the table edge (max_y <= -0.66 m)
    for side, out in (("left", -1.0), ("right", 1.0)):
        q_park = brs.clear_park_q(out)
        i_hand = brs.relaxed_idle_hand_pose()
        for lift, wp in (
            (brs.LIFT_GRASP_CAN, brs.WAIST_GRASP_PITCH_CAN),
            (brs.LIFT_HOVER_BOTTLE, brs.WAIST_GRASP_PITCH_BOTTLE),
        ):
            pts = _world_capsules(side, lift, wp, q_park, i_hand)
            max_y = max(pw[1] + r for pw, r in pts)
            min_abs_x = min(abs(pw[0]) - r for pw, r in pts)
            assert max_y <= -0.66, f"{side} idle park reaches into table at lift={lift}: max_y={max_y:.3f}m"
            assert min_abs_x >= 0.20, f"{side} idle park collides with torso: min_abs_x={min_abs_x:.3f}m"

    # 2. Both left (water) & right (sprite + center pepsi) overhead transits clear table & all 15 drinks
    for side, out, is_c, q_hand, lf_h, wp_h in (
        ("left", -1.0, False, brs.CAP_OPEN_POSE, brs.LIFT_HOVER_BOTTLE, brs.WAIST_GRASP_PITCH_BOTTLE),
        ("right", +1.0, False, brs.CAN_SPRITE_OPEN_POSE, brs.LIFT_HOVER_CAN, brs.WAIST_GRASP_PITCH_CAN),
        ("right", +1.0, True, brs.CAN_PEPSI_OPEN_POSE, brs.LIFT_HOVER_CAN, brs.WAIST_GRASP_PITCH_CAN),
    ):
        q0 = brs.clear_park_q(out)
        qa = brs.pick_abduct_q(out)
        qr_o = brs.overhead_ready_q(out, is_center=False)
        segs = [(q0, qa, 0.07, lf_h), (qa, qr_o, lf_h, lf_h)]
        if is_c:
            segs.append((qr_o, brs.overhead_ready_q(out, is_center=True), lf_h, lf_h))
        min_sweep_clr = 1e9
        min_tbl_clr = 1e9
        for seg_start, seg_end, lf0, lf1 in segs:
            for u in np.linspace(0.0, 1.0, 9):
                q_arm = (1.0 - u) * seg_start + u * seg_end
                lf = (1.0 - u) * lf0 + u * lf1
                pts = _world_capsules(side, lf, wp_h, q_arm, q_hand)
                for pw, cr in pts:
                    dy_t = max(0.0, -0.60 - float(pw[1]))
                    dz_t = max(0.0, float(pw[2]) - brl.TABLE_HEIGHT)
                    min_tbl_clr = min(min_tbl_clr, float(np.hypot(dy_t, dz_t) - cr))
                    for _, dx, dy, dr, dh in drinks:
                        dz_above = max(0.0, float(pw[2] - (brl.TABLE_HEIGHT + dh)))
                        d_xy = max(0.0, float(np.hypot(pw[0] - dx, pw[1] - dy) - dr))
                        min_sweep_clr = min(min_sweep_clr, float(np.hypot(d_xy, dz_above) - cr))
        assert min_tbl_clr >= 0.030, (
            f"{side} (center={is_c}) overhead transit too close to table: {min_tbl_clr * 1000:.1f}mm"
        )
        assert min_sweep_clr >= 0.020, (
            f"{side} (center={is_c}) overhead transit too close to drinks: {min_sweep_clr * 1000:.1f}mm"
        )

    # 3. Verify center-column Pepsi overhead arm branch clears robot chest/torso by >= +20 mm in real STL!
    torso_links = ("LZ_ot_Link", "Yaw_Link", "torso_link", "head_link")
    arm_check_links = (
        "right_elbow_link",
        "right_wrist_roll_link",
        "right_wrist_pitch_link",
        "right_wrist_yaw_link",
        "right_hand_flange",
        "right_hand_wrist",
        "right_hand_C_MC",
    )
    loaded = {}
    for link in root.findall("link"):
        ln = link.attrib["name"]
        if ln not in torso_links and ln not in arm_check_links:
            continue
        pts_list = []
        for col in link.findall("collision"):
            mesh_el = col.find(".//mesh")
            if mesh_el is None:
                continue
            p = robot_dir / mesh_el.attrib["filename"]
            if not p.exists() or p.stat().st_size <= 256:
                continue
            v = _load_stl_verts(p)
            q_vox = np.round(v / 0.008).astype(np.int64)
            _, idx = np.unique(q_vox, axis=0, return_index=True)
            v = v[idx]
            orig = col.find("origin")
            if orig is not None:
                xyz = np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()])
                rpy = np.array([float(x) for x in orig.attrib.get("rpy", "0 0 0").split()])
                v = (Rotation.from_euler("xyz", rpy).as_matrix() @ v.T).T + xyz
            pts_list.append(v)
        if pts_list:
            loaded[ln] = np.vstack(pts_list)
    if all(ln in loaded for ln in torso_links) and all(ln in loaded for ln in arm_check_links):
        arm_j = [
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        ]
        q_center = brs.overhead_ready_q(+1.0, is_center=True)
        for lf in (brs.LIFT_GRASP_CAN, brs.LIFT_HOVER_CAN):
            qd = {
                "LZ_mt_Joint": 0.5 * lf,
                "LZ_it_Joint": 0.5 * lf,
                "torso_Joint": 0.0,
                "Yaw_Joint": brs.WAIST_GRASP_PITCH_CAN,
            }
            for j, val in zip(arm_j, q_center):
                qd[j] = float(val)
            tf = kin.fk(root, qd)
            t_pts = np.vstack([(tf[ln][:3, :3] @ loaded[ln].T).T + tf[ln][:3, 3] for ln in torso_links])
            min_torso = 1e9
            for ln in arm_check_links:
                ap = (tf[ln][:3, :3] @ loaded[ln].T).T + tf[ln][:3, 3]
                min_torso = min(min_torso, float(np.sqrt(((ap[:, None, :] - t_pts[None, :, :]) ** 2).sum(-1)).min()))
            assert min_torso >= 0.020, f"center Pepsi arm too close to torso at lift={lf}: {min_torso * 1000:.1f}mm"


def test_overhead_can_claw_static_force_equilibrium():
    """Verify Pepsi & Sprite 4-finger overhead HOLD poses achieve balanced >= 28 N purely radial clamp under real
    vendor Kp & effort limits with near-zero net XY shove and zero vertical slip-off force."""
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    urdf_root = ET.parse(robot_dir / "robot.urdf").getroot()
    spec = hr.SHARPA_WAVE_SPEC
    joints = contract["hands"]["right"]["joints"]
    kps = np.array([contract["hands"]["right"]["mjcf_position_gains"][j]["kp"] for j in joints], dtype=float)
    effs = np.array([contract["hands"]["right"]["limits"][j]["effort"] for j in joints], dtype=float)
    finger_jidx = {"thumb": [0, 1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12], "ring": [13, 14, 15, 16]}

    def pad_world(q22: np.ndarray, reach: np.ndarray, r_fw: np.ndarray, f: str) -> np.ndarray:
        tf = kin.fk(urdf_root, {j: float(v) for j, v in zip(joints, q22)})
        t_loc = np.linalg.inv(tf["right_hand_flange"]) @ tf[f"right_{f}_elastomer"]
        pad_loc = np.array(spec.thumb_pad_local if f == "thumb" else spec.finger_pad_local)
        return -r_fw @ reach + r_fw @ (t_loc @ np.r_[pad_loc, 1.0])[:3]

    for bev_key in ("pepsi", "sprite"):
        sp = brl.BEVERAGE_SPECS[bev_key]
        rot, reach = brs.can_top_grasp(+1.0, sp.radius_m, bev_type=bev_key, inward_yaw_deg=0.0)
        r_fw = rot.as_matrix()
        q_open, q_cls, q_hold = brs.can_claw_poses(sp.radius_m, bev_type=bev_key)

        net_xy = np.zeros(2, dtype=float)
        tot_rad = 0.0
        max_tau_ratio = 0.0
        for f, jidxs in finger_jidx.items():
            p0 = pad_world(q_cls, reach, r_fw, f)
            p_open = pad_world(q_open, reach, r_fw, f)
            # Closed pad touches exact cylinder wall at z=0; open pad clears cylinder wall by >= +8 mm
            assert abs(float(np.hypot(p0[0], p0[1])) - sp.radius_m) <= 0.001, f"{bev_key} {f} closed radius mismatch"
            assert abs(float(p0[2])) <= 0.001, f"{bev_key} {f} closed z mismatch"
            assert float(np.hypot(p_open[0], p_open[1])) >= sp.radius_m + 0.008, f"{bev_key} {f} open span too tight"

            jac = np.zeros((3, len(jidxs)), dtype=float)
            eps = 1e-5
            for k, ji in enumerate(jidxs):
                qp = q_cls.copy()
                qp[ji] += eps
                jac[:, k] = (pad_world(qp, reach, r_fw, f) - p0) / eps
            tau = kps[jidxs] * (q_hold[jidxs] - q_cls[jidxs])
            max_tau_ratio = max(max_tau_ratio, float((np.abs(tau) / effs[jidxs]).max()))
            f_vec, _, _, _ = np.linalg.lstsq(jac.T, np.clip(tau, -effs[jidxs], effs[jidxs]), rcond=None)
            r = max(float(np.hypot(p0[0], p0[1])), 1e-6)
            f_rad = float(np.dot(f_vec, [-p0[0] / r, -p0[1] / r, 0.0]))
            assert f_rad >= 4.5, f"{bev_key} {f} radial clamp too weak: {f_rad:.2f}N"
            assert abs(float(f_vec[2])) <= 0.30, f"{bev_key} {f} excessive vertical force: {f_vec[2]:+.2f}N"
            tot_rad += f_rad
            net_xy += f_vec[:2]

        assert tot_rad >= 28.0, f"{bev_key} total radial clamp too weak: {tot_rad:.1f}N"
        assert float(np.linalg.norm(net_xy)) <= 0.25, f"{bev_key} imbalanced net XY force: {net_xy}"
        assert max_tau_ratio <= 0.65, f"{bev_key} actuator torque saturation risk: {max_tau_ratio:.2f}"


def test_overhead_cap_tripod_static_force_equilibrium_and_midair_drop_abort():
    """Verify water_bottle 3-finger overhead cap tripod achieves balanced >= 30 N purely radial clamp
    with 2D force-closure (max angular gap <= 155 deg), zero tangential shear, zero net XY shove, and
    positive self-centering stiffness across +-2 mm perturbations, plus verify mid-air drop early-abort."""
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    urdf_root = ET.parse(robot_dir / "robot.urdf").getroot()
    spec = hr.SHARPA_WAVE_SPEC
    joints = contract["hands"]["left"]["joints"]
    kps = np.array([contract["hands"]["left"]["mjcf_position_gains"][j]["kp"] for j in joints], dtype=float)
    effs = np.array([contract["hands"]["left"]["limits"][j]["effort"] for j in joints], dtype=float)
    finger_jidx = {"thumb": [0, 1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12]}

    rot, reach = brs.top_cap_grasp(-1.0)
    r_fw = rot.as_matrix()

    def pad_world(q22: np.ndarray, f: str) -> np.ndarray:
        tf = kin.fk(urdf_root, {j: float(v) for j, v in zip(joints, q22)})
        t_loc = np.linalg.inv(tf["left_hand_flange"]) @ tf[f"left_{f}_elastomer"]
        pad_loc = np.array(spec.thumb_pad_local if f == "thumb" else spec.finger_pad_local)
        return -r_fw @ reach + r_fw @ (t_loc @ np.r_[pad_loc, 1.0])[:3]

    net_xy = np.zeros(2, dtype=float)
    tot_rad = 0.0
    max_tau_ratio = 0.0
    angs: list[float] = []
    for f, jidxs in finger_jidx.items():
        p0 = pad_world(brs.CAP_CLOSED_POSE, f)
        p_open = pad_world(brs.CAP_OPEN_POSE, f)
        r_c = float(np.hypot(p0[0], p0[1]))
        assert abs(r_c - pbs.R_NECK) <= 0.001, f"water_bottle {f} closed radius mismatch: {r_c * 1000:.2f}mm"
        assert abs(float(p0[2])) <= 0.001, f"water_bottle {f} closed z mismatch: {p0[2] * 1000:.2f}mm"
        assert float(np.hypot(p_open[0], p_open[1])) >= pbs.CAP_R + 0.008, f"water_bottle {f} open span too tight"
        angs.append(float(np.degrees(np.arctan2(p0[1], p0[0]))))

        jac = np.zeros((3, len(jidxs)), dtype=float)
        eps = 1e-5
        for k, ji in enumerate(jidxs):
            qp = brs.CAP_CLOSED_POSE.copy()
            qp[ji] += eps
            jac[:, k] = (pad_world(qp, f) - p0) / eps
        tau = kps[jidxs] * (brs.CAP_HOLD_POSE[jidxs] - brs.CAP_CLOSED_POSE[jidxs])
        max_tau_ratio = max(max_tau_ratio, float((np.abs(tau) / effs[jidxs]).max()))
        f_vec, _, _, _ = np.linalg.lstsq(jac.T, np.clip(tau, -effs[jidxs], effs[jidxs]), rcond=None)
        u_in = np.array([-p0[0] / r_c, -p0[1] / r_c], dtype=float)
        t_dir = np.array([-u_in[1], u_in[0]], dtype=float)
        f_rad = float(np.dot(f_vec[:2], u_in))
        f_tan = float(np.dot(f_vec[:2], t_dir))
        assert f_rad >= 6.5, f"water_bottle {f} radial clamp too weak: {f_rad:.2f}N"
        assert abs(f_tan) <= 0.25, f"water_bottle {f} excessive tangential shear: {f_tan:+.2f}N"
        assert -0.20 <= float(f_vec[2]) <= 1.20, (
            f"water_bottle {f} vertical force out of gentle seat band: {f_vec[2]:+.2f}N"
        )
        tot_rad += f_rad
        net_xy += f_vec[:2]

    angs_sorted = sorted(angs)
    gaps = [angs_sorted[1] - angs_sorted[0], angs_sorted[2] - angs_sorted[1], 360.0 - (angs_sorted[2] - angs_sorted[0])]
    assert max(gaps) <= 155.0, f"water_bottle cap tripod lacks 2D force-closure margin: gaps={gaps}"
    assert tot_rad >= 30.0, f"water_bottle total radial clamp too weak: {tot_rad:.1f}N"
    assert float(np.linalg.norm(net_xy)) <= 0.25, f"water_bottle imbalanced net XY force: {net_xy}"
    assert max_tau_ratio <= 0.65, f"water_bottle actuator torque saturation risk: {max_tau_ratio:.2f}"

    # Mid-air drop early-abort detector edge cases
    assert brs.detect_midair_drop(0.244, 0.2, 0) == (False, 0)
    assert brs.detect_midair_drop(0.160, 4.5, 0) == (False, 0)
    # Brief tilt bump (< 30 deg) resets counter and never aborts
    assert brs.detect_midair_drop(0.240, 12.0, 5) == (False, 0)
    # Hard drop / topple aborts immediately
    ab, cnt = brs.detect_midair_drop(0.03, 5.0, 0)
    assert ab is True and cnt == 1
    ab, cnt = brs.detect_midair_drop(0.20, 50.0, 0)
    assert ab is True and cnt == 1
    # Soft drop / severe tilt aborts only after MIDAIR_DROP_PERSIST_STEPS consecutive steps
    c = 0
    for step_i in range(brs.MIDAIR_DROP_PERSIST_STEPS - 1):
        ab, c = brs.detect_midair_drop(0.06, 15.0, c)
        assert ab is False and c == step_i + 1
    ab, c = brs.detect_midair_drop(0.06, 15.0, c)
    assert ab is True and c == brs.MIDAIR_DROP_PERSIST_STEPS


def test_fast_hardware_pace_limits_strictly_within_motion_audit():
    """Verify both Pick and Place pacing constants stay strictly below real G1-D motion.py limits."""
    from scripts.dexhands import place_beverage_sharpa as place_exp, pour_beans_sharpa as pour_exp
    from scripts.g1d import scripted_demo as sd, wholebody_demo as wd

    fps = float(pour_exp.FPS)
    for name, val in (
        ("pick.ARM_VMAX_LOADED", brs.ARM_VMAX_LOADED),
        ("pick.ARM_VMAX_EMPTY", brs.ARM_VMAX_EMPTY),
        ("place.ARM_VMAX_LOADED_PLACE", place_exp.ARM_VMAX_LOADED_PLACE),
        ("place.ARM_VMAX_EMPTY_PLACE", place_exp.ARM_VMAX_EMPTY_PLACE),
    ):
        assert 0.50 <= val < sd.REAL_ARM_VMAX, f"{name}={val} not strictly below REAL_ARM_VMAX={sd.REAL_ARM_VMAX}"

    for name, val in (
        ("pick.WAIST_SMOOTH_VMAX", brs.WAIST_SMOOTH_VMAX),
        ("place.WAIST_VMAX_PLACE", place_exp.WAIST_VMAX_PLACE),
    ):
        assert 0.10 <= val < wd.REAL_WAIST_VMAX, f"{name}={val} not strictly below REAL_WAIST_VMAX={wd.REAL_WAIST_VMAX}"

    for name, val in (
        ("pick.LIFT_SMOOTH_VMAX", brs.LIFT_SMOOTH_VMAX),
        ("place.LIFT_VMAX_PLACE", place_exp.LIFT_VMAX_PLACE),
    ):
        assert 0.04 <= val < wd.REAL_LIFT_VMAX, f"{name}={val} not strictly below REAL_LIFT_VMAX={wd.REAL_LIFT_VMAX}"

    for name, val in (
        ("pick.HAND_VMAX", brs.HAND_VMAX),
        ("place.HAND_VMAX_PLACE", place_exp.HAND_VMAX_PLACE),
    ):
        rate = val / fps
        assert rate < sd.REAL_GRIP_RATE, f"{name}/FPS={rate:.4f} >= REAL_GRIP_RATE={sd.REAL_GRIP_RATE:.4f}"


def test_dexhand_policy_accepts_beverage_row_plugin():
    for task_name, plug_name in (
        ("g1d_pick_beverage_row", "g1d_pick_beverage_row_sharpa"),
        ("g1d_place_beverage", "g1d_place_beverage_sharpa"),
    ):
        for env_cfg in (
            "g1d_sharpa_wave_w01_se",
            "g1d_sharpa_x_anything_wb",
        ):
            dec = dexhand_policy.evaluate(
                task=task_name,
                plugin=plug_name,
                env_cfg=env_cfg,
            )
            assert dec.hand == "sharpa_wave"
            assert dec.status == "optimized"


def test_place_beverage_layouts_and_bimanual_stl_clearances(tmp_path: Path):
    """Verify Task 5 clean-table layouts (1 drink, full realistic mass, base_x_joint=+0.06 -> root_y=-0.84 m)
    AND verify bimanual hand-to-hand STL clearance + touchdown table clearance across all 3 beverages."""
    out_dir = brl.generate_place_seed(tmp_path, seed=8500, count=3)
    seen = []
    for lid in range(3):
        data = json.loads((out_dir / f"g1d_place_beverage_{lid}.json").read_text(encoding="utf-8"))
        gen = data["Generalization"]
        entries = [e for es in data["Rigid"].values() for e in es]
        assert len(entries) == 1, "Task 5 must have a completely clean tabletop with ONLY 1 target beverage"
        assert entries[0]["label"] == "target_drink"
        bev = gen["target_beverage"]
        seen.append(bev)
        assert data["Robot"]["init_joint_pos"]["base_x_joint"] == pytest.approx(brl.PLACE_BASE_X_OFFSET, abs=1e-4)
        m = float(entries[0]["physics"]["mass"])
        if bev in ("sprite", "pepsi"):
            assert m == pytest.approx(brl.FULL_CAN_350ML_MASS_KG, abs=1e-4)
            assert gen["body_side"] == "left"
        else:
            assert m >= place_plugin.MIN_WATER_BOTTLE_MASS_KG
            assert gen["body_side"] == "right"
    assert seen == ["sprite", "pepsi", "water_bottle"]

    # Real-STL bimanual hand-to-hand clearance & body-hand lowest Z above drink bottom (table clearance)
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    urdf_root = ET.parse(robot_dir / "robot.urdf").getroot()
    meshes_by_side = {s: _load_hand_stl_meshes(robot_dir, urdf_root, s) for s in ("left", "right")}
    if meshes_by_side["left"] and meshes_by_side["right"]:
        for bev, pick_side, body_side in (
            ("sprite", "right", "left"),
            ("pepsi", "right", "left"),
            ("water_bottle", "left", "right"),
        ):
            sp = brl.BEVERAGE_SPECS[bev]
            p_out = -1.0 if pick_side == "left" else 1.0
            b_out = -p_out
            if bev == "water_bottle":
                p_rot, p_reach = brs.top_cap_grasp(p_out)
                top_z = brs.CAP_GRIP_Z_ABOVE_BOTTOM
                q_p = brs.CAP_HOLD_POSE
            else:
                p_rot, p_reach = brs.can_top_grasp(p_out, sp.radius_m, bev_type=bev)
                top_z = sp.height_m - brs.CAN_GRIP_DEPTH_M
                _, _, q_p = brs.can_claw_poses(sp.radius_m, bev_type=bev)
            b_rot, b_reach, _ = brs.body_side_grasp(b_out, sp.radius_m)
            b_poses = brs.body_hand_poses(sp.radius_m)

            def _pts(side: str, q22: np.ndarray, p_g: np.ndarray, rot: Rotation, reach: np.ndarray) -> np.ndarray:
                tf = kin.fk(urdf_root, {j: float(v) for j, v in zip(contract["hands"][side]["joints"], q22)})
                t_f = np.linalg.inv(tf[f"{side}_hand_flange"])
                rm = rot.as_matrix()
                p_fl = p_g - rm @ reach
                arrs = []
                for ln, v in meshes_by_side[side].items():
                    if ln not in tf:
                        continue
                    tl = t_f @ tf[ln]
                    arrs.append((rm @ ((tl[:3, :3] @ v.T) + tl[:3, 3:4])).T + p_fl)
                return np.vstack(arrs)

            from scipy.spatial import cKDTree

            from scripts.dexhands import place_beverage_sharpa as pbs_place

            pts_top = _pts(pick_side, q_p, np.array([0.0, 0.0, top_z]), p_rot, p_reach)
            ho_grip_up = (
                brs.SPRITE_HANDOVER_BODY_GRIP_UP_M
                if bev == "sprite"
                else (brs.PEPSI_HANDOVER_BODY_GRIP_UP_M if bev == "pepsi" else sp.grip_up_m)
            )
            pts_bod_ho = _pts(body_side, b_poses["hold"], np.array([0.0, 0.0, ho_grip_up]), b_rot, b_reach)
            pts_bod_pre = _pts(body_side, b_poses["pre_low"], np.array([0.0, 0.0, ho_grip_up]), b_rot, b_reach)
            d_hh_hold = float(cKDTree(pts_top).query(pts_bod_ho, k=1)[0].min())
            d_hh_pre = float(cKDTree(pts_top).query(pts_bod_pre, k=1)[0].min())
            assert d_hh_hold >= 0.020, f"{bev} bimanual hold hand-to-hand STL gap too tight: {d_hh_hold * 1000:.1f}mm"
            assert d_hh_pre >= 0.020, f"{bev} bimanual pre hand-to-hand STL gap too tight: {d_hh_pre * 1000:.1f}mm"

            place_grip_up = max(sp.grip_up_m, pbs_place.PLACE_GRIP_UP_OVERRIDES.get(bev, sp.grip_up_m))
            pts_bod_place = _pts(body_side, b_poses["hold"], np.array([0.0, 0.0, place_grip_up]), b_rot, b_reach)
            min_z_above_bottom = float(pts_bod_place[:, 2].min())
            assert min_z_above_bottom >= 0.020, (
                f"{bev} Task 5 body hand too close to tabletop at touchdown: {min_z_above_bottom * 1000:.1f}mm"
            )


def test_audit_accepts_clean_and_rejects_disturbed_slip_or_underweight():
    good_can = {
        "frames": 380,
        "final_phase": "done",
        "target_beverage": "sprite",
        "target_mass_kg": 0.365,
        "simulated_masses_by_type_kg": {"sprite": 0.365, "pepsi": 0.365, "water_bottle": 0.55},
        "target_dz_end": 0.170,
        "target_tilt_end_deg": 1.4,
        "hold_slip_m": 0.001,
        "post_release_drop_m": 0.001,
        "pregrasp_target_xy_m": 0.0005,
        "pregrasp_target_tilt_deg": 0.4,
        "max_other_xy_m": 0.0005,
        "max_other_z_m": 0.0003,
        "max_other_tilt_deg": 0.2,
        "pick_hand_peak_force_n": 13.5,
        "body_hand_peak_force_n": 11.2,
        "waist_yaw_max_abs_deg": 0.8,
        "min_arm_hand_table_clearance_m": 0.045,
        "worst_table_link": "left_pinky_MC",
        "worst_table_phase": "stand_hold",
        "min_inter_hand_clearance_m": 0.022,
        "worst_hh_left_link": "left_index_DP",
        "worst_hh_right_link": "right_thumb_DP",
        "worst_hh_phase": "bimanual_hold",
    }
    res = plugin.audit(good_can)
    assert res["accepted"] is True
    assert res["target_mass_kg"] == pytest.approx(0.365, abs=1e-4)
    assert res["min_arm_hand_table_clearance_mm"] == pytest.approx(45.0, abs=0.1)
    assert res["min_inter_hand_clearance_mm"] == pytest.approx(22.0, abs=0.1)

    # Reject arm/hand table contact (< +8.0 mm)
    with pytest.raises(AssertionError, match="arm/hand touched or came too close to table"):
        plugin.audit(dict(good_can, min_arm_hand_table_clearance_m=0.003))

    # Reject inter-hand handoff collision (< +10.0 mm)
    with pytest.raises(AssertionError, match="left and right hands collided or came too close"):
        plugin.audit(dict(good_can, min_inter_hand_clearance_m=0.004))

    # Reject missing second-hand body grasp
    with pytest.raises(AssertionError, match="second hand body grasp too weak"):
        plugin.audit(dict(good_can, body_hand_peak_force_n=0.0))

    # Reject underweight target can (e.g. empty or un-overridden 227 g USD mass!)
    with pytest.raises(AssertionError, match="350 ml can simulated mass too light"):
        plugin.audit(dict(good_can, target_mass_kg=0.227))

    # Reject underweight non-target can in simulated_masses_by_type_kg
    with pytest.raises(AssertionError, match="350 ml can \\(pepsi\\) simulated mass too light"):
        plugin.audit(
            dict(good_can, simulated_masses_by_type_kg={"sprite": 0.365, "pepsi": 0.150, "water_bottle": 0.55})
        )

    # Reject underweight water bottle
    with pytest.raises(AssertionError, match="550 ml water bottle simulated mass too light"):
        plugin.audit(dict(good_can, target_beverage="water_bottle", target_mass_kg=0.180))

    # Reject pre-grasp collision/smack on target drink (e.g. cap graze!)
    with pytest.raises(AssertionError, match="target beverage tilted before grasp"):
        plugin.audit(dict(good_can, pregrasp_target_tilt_deg=14.0))
    with pytest.raises(AssertionError, match="target beverage bumped before grasp"):
        plugin.audit(dict(good_can, pregrasp_target_xy_m=0.021))

    # Reject excessive final tilt (> 3.5 deg)
    with pytest.raises(AssertionError, match="target_tilt_end="):
        plugin.audit(dict(good_can, target_tilt_end_deg=9.4))

    # Reject hold slip (> 5 mm)
    with pytest.raises(AssertionError, match="beverage slipped during hold"):
        plugin.audit(dict(good_can, hold_slip_m=0.012))

    # Reject disturbed neighbor
    with pytest.raises(AssertionError, match="neighbor beverage moved horizontally"):
        plugin.audit(dict(good_can, max_other_xy_m=0.012))

    # Reject tilted neighbor (> 1.0 deg)
    with pytest.raises(AssertionError, match="neighbor beverage tilted"):
        plugin.audit(dict(good_can, max_other_tilt_deg=1.4))

    # Reject excessive post-release drop (> 2.0 mm)
    with pytest.raises(AssertionError, match="beverage dropped during top-hand release"):
        plugin.audit(dict(good_can, post_release_drop_m=0.003))

    # Reject excessive torso waist yaw (> 2.0 deg default, > 1.5 deg on round-table)
    with pytest.raises(AssertionError, match="torso waist yaw too large"):
        plugin.audit(dict(good_can, waist_yaw_max_abs_deg=2.6))
    with pytest.raises(AssertionError, match="torso waist yaw too large"):
        plugin.audit(dict(good_can, scene_profile="round_lounge_table", waist_yaw_max_abs_deg=1.65))
    # Reject chair collision (< +20.0 mm) on round-table
    with pytest.raises(AssertionError, match="touched or came too close to chair"):
        plugin.audit(
            dict(
                good_can,
                scene_profile="round_lounge_table",
                min_chair_clearance_m=0.012,
                worst_chair_link="AGV_link",
            )
        )
    res_qj = plugin.audit(dict(good_can, scene_profile="round_lounge_table", min_chair_clearance_m=0.029))
    assert res_qj["min_chair_clearance_mm"] == pytest.approx(29.0, abs=0.1)


def test_place_beverage_audit_accepts_clean_and_rejects_table_hit_or_tilt():
    good_place = {
        "frames": 260,
        "final_phase": "done",
        "target_beverage": "pepsi",
        "target_mass_kg": 0.365,
        "start_dz_m": 0.165,
        "final_dz_m": 0.0005,
        "tail_max_dz_m": 0.0008,
        "final_tilt_deg": 0.4,
        "tail_max_tilt_deg": 0.6,
        "release_drift_xy_m": 0.002,
        "drink_dz_at_release_m": 0.0015,
        "drink_tilt_at_release_deg": 1.6,
        "min_tail_body_hand_openness": 0.98,
        "min_tail_idle_hand_openness": 0.98,
        "max_tail_waist_err_rad": 0.01,
        "max_tail_lift_err_m": 0.002,
        "max_tail_body_arm_err_rad": 0.02,
        "max_tail_idle_arm_err_rad": 0.01,
        "waist_yaw_max_abs_deg": 0.6,
        "min_arm_hand_table_clearance_m": 0.016,
        "worst_table_link": "left_pinky_MC",
        "worst_table_phase": "touchdown",
    }
    res = place_plugin.audit(good_place)
    assert res["accepted"] is True
    assert res["min_arm_hand_table_clearance_mm"] == pytest.approx(16.0, abs=0.1)

    with pytest.raises(AssertionError, match="arm/hand touched or came too close to table"):
        place_plugin.audit(dict(good_place, min_arm_hand_table_clearance_m=0.004))
    with pytest.raises(AssertionError, match="beverage tilted on table"):
        place_plugin.audit(dict(good_place, tail_max_tilt_deg=1.8))
    with pytest.raises(AssertionError, match="beverage not seated flat on table"):
        place_plugin.audit(dict(good_place, tail_max_dz_m=0.0025))
    with pytest.raises(AssertionError, match="beverage released too high above table"):
        place_plugin.audit(dict(good_place, drink_dz_at_release_m=0.0068))
    with pytest.raises(AssertionError, match="beverage tilted before release"):
        place_plugin.audit(dict(good_place, drink_tilt_at_release_deg=2.94))
    with pytest.raises(AssertionError, match="torso waist yaw too large"):
        place_plugin.audit(dict(good_place, waist_yaw_max_abs_deg=2.4))
    with pytest.raises(AssertionError, match="torso waist yaw too large"):
        place_plugin.audit(dict(good_place, scene_profile="round_lounge_table", waist_yaw_max_abs_deg=1.65))
    with pytest.raises(AssertionError, match="touched or came too close to chair"):
        place_plugin.audit(
            dict(
                good_place,
                scene_profile="round_lounge_table",
                min_chair_clearance_m=0.015,
                worst_chair_link="AGV_link",
            )
        )
    with pytest.raises(AssertionError, match="350 ml can simulated mass too light"):
        place_plugin.audit(dict(good_place, target_mass_kg=0.200))


def test_arm_table_clearance_monitor_samples_2d_body_poses():
    """Verify ArmTableClearanceMonitor loads all 70 collision links (including shoulders & fixed-joint children),
    handles flattened sd.as_np output, resolves fixed-joint merged links via parent_movable, and detects contact."""
    from types import SimpleNamespace

    hulls = brs._load_monitored_arm_hand_hulls()
    assert len(hulls) == 70, f"expected all 70 left/right arm+hand collision hulls, got {len(hulls)}"
    for must_have in (
        "left_shoulder_pitch_link",
        "left_shoulder_yaw_link",
        "right_shoulder_yaw_link",
        "left_hand_C_MC",
        "right_pinky_elastomer",
    ):
        assert must_have in hulls

    # Omit fixed-joint children (`left_hand_C_MC`, `left_hand_wrist`, `left_hand_flange`) to verify parent resolution!
    body_names = [
        "AGV_link",
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
        "right_wrist_pitch_link",
        "left_pinky_MC",
    ]
    poses_clear = np.array(
        [
            [0.0, -0.84, 0.11, 1.0, 0.0, 0.0, 0.0],
            [-0.22, -0.75, 1.15, 1.0, 0.0, 0.0, 0.0],
            [-0.20, -0.45, 0.95, 1.0, 0.0, 0.0, 0.0],
            [-0.12, -0.43, 0.95, 1.0, 0.0, 0.0, 0.0],
            [0.15, -0.43, 0.90, 1.0, 0.0, 0.0, 0.0],
            [-0.10, -0.43, 0.88, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    art = SimpleNamespace(body_names=body_names, data=SimpleNamespace(body_link_pose_w=poses_clear[None, :, :]))
    env = SimpleNamespace(scene_manager=SimpleNamespace(env_origins=np.zeros((1, 3), dtype=float)))
    mon = brs.ArmTableClearanceMonitor(env, art, table_z=0.75)
    monitored_names = {e[0] for e in mon.entries}
    assert "left_hand_C_MC" in monitored_names, "fixed-joint palm must resolve through left_wrist_yaw_link!"
    assert "left_shoulder_yaw_link" in monitored_names, "upper-arm shoulder_yaw_link must be monitored!"

    c1 = mon.sample(0, "approach")
    assert c1 > 0.05, f"expected generous clearance at z>=0.88, got {c1 * 1000:.1f}mm"

    poses_hit = poses_clear.copy()
    poses_hit[5, 2] = 0.740  # left_pinky_MC STL scraping tabletop!
    art.data.body_link_pose_w = poses_hit[None, :, :]
    c2 = mon.sample(1, "touchdown")
    assert c2 < 0.008, f"expected table contact detection, got {c2 * 1000:.1f}mm"
    assert mon.worst_link == "left_pinky_MC"
    assert mon.worst_phase == "touchdown"

    # Verify InterHandClearanceMonitor detects both safe separation and inter-hand collision
    hh_mon = brs.InterHandClearanceMonitor(env, art)
    assert any(e[0] == "left_hand_C_MC" for e in hh_mon.left_entries)
    art.data.body_link_pose_w = poses_clear[None, :, :]
    hh_clear = hh_mon.sample(0, "carry_transfer")
    assert hh_clear > 0.05, f"expected wide inter-hand clearance, got {hh_clear * 1000:.1f}mm"

    poses_collide = poses_clear.copy()
    poses_collide[4, :3] = poses_clear[5, :3]  # right_wrist_pitch_link colliding with left_pinky_MC
    art.data.body_link_pose_w = poses_collide[None, :, :]
    hh_hit = hh_mon.sample(1, "bimanual_hold")
    assert hh_hit < 0.010, f"expected inter-hand collision detection, got {hh_hit * 1000:.1f}mm"
    assert hh_mon.worst_phase == "bimanual_hold"


def test_round_lounge_table_layouts_and_circular_clearance_monitor(tmp_path: Path):
    """Verify round-lounge-table (`lounge_tbl_0`, r=0.38 m, top_z=0.62 m) pick/place layouts, rim margins,
    Room prop hiding, SE(2) clamp_hand_rotation invariance, and circular ArmTableClearanceMonitor."""
    from types import SimpleNamespace

    pick_dir = brl.generate_seed(tmp_path, seed=8600, count=3, scene="round_lounge_table")
    place_dir = brl.generate_place_seed(tmp_path, seed=8700, count=3, scene="round_lounge_table")
    cx, cy = brl.LOUNGE_TABLE_CENTER_XY
    rad = brl.LOUNGE_TABLE_RADIUS

    for lid, expected_bev in enumerate(brl.TARGET_BEVERAGE_ORDER):
        pdata = json.loads((pick_dir / f"g1d_pick_beverage_row_{lid}.json").read_text(encoding="utf-8"))
        assert pdata["Room"]["default"] == brl.LOUNGE_ROOM_CATEGORY
        assert pdata["Room"]["table_height"] == pytest.approx(brl.LOUNGE_TABLE_HEIGHT)
        assert pdata["Room"]["static_bodies"] is True
        assert "Background/Props/Lounge1F/bottle_0" in pdata["Room"]["hide_prims"]
        assert "Background/Props/Lounge1F/brochure_0" in pdata["Room"]["hide_prims"]
        gen = pdata["Generalization"]
        assert gen["table_shape"] == "circle"
        assert gen["table_radius_m"] == pytest.approx(rad)
        assert gen["target_beverage"] == expected_bev
        assert gen["base_align_center_lateral"] is False

        entries = [e for es in pdata["Rigid"].values() for e in es]
        assert len(entries) == 15
        for e in entries:
            x, y, z = e["default_pos"]
            r_outer = float(np.hypot(x - cx, y - cy)) + float(e["beverage_radius_m"])
            assert r_outer <= rad - 0.080, f"drink {e['label']} too close to circular rim: r_outer={r_outer:.3f}m"
            assert z > brl.LOUNGE_TABLE_HEIGHT

        pl_data = json.loads((place_dir / f"g1d_place_beverage_{lid}.json").read_text(encoding="utf-8"))
        assert pl_data["Room"]["static_bodies"] is True
        assert "Background/Props/Lounge1F/bottle_0" in pl_data["Room"]["hide_prims"]
        pl_entries = [e for es in pl_data["Rigid"].values() for e in es]
        assert len(pl_entries) == 1
        px, py, pz = pl_entries[0]["default_pos"]
        assert float(np.hypot(px - cx, py - cy)) + float(pl_entries[0]["beverage_radius_m"]) <= rad - 0.180
        assert pz > brl.LOUNGE_TABLE_HEIGHT
        assert pl_data["Robot"]["init_joint_pos"]["base_x_joint"] == pytest.approx(0.060)
        assert len(pl_data["Generalization"]["chair_obstacles"]) == 3

    # Verify circular ArmTableClearanceMonitor (from_layout, inside hit, outside clear, chord crossing)
    sample_layout = json.loads((pick_dir / "g1d_pick_beverage_row_0.json").read_text(encoding="utf-8"))
    body_names = ["AGV_link", "left_pinky_MC", "right_wrist_pitch_link"]
    poses_safe = np.array(
        [
            [9.89, 20.68, 0.11, 1.0, 0.0, 0.0, 0.0],
            [cx, cy, 0.78, 1.0, 0.0, 0.0, 0.0],
            [cx + 0.55, cy, 0.62, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    art = SimpleNamespace(body_names=body_names, data=SimpleNamespace(body_link_pose_w=poses_safe[None, :, :]))
    env = SimpleNamespace(scene_manager=SimpleNamespace(env_origins=np.zeros((1, 3), dtype=float)))
    mon = brs.ArmTableClearanceMonitor.from_layout(env, art, sample_layout)
    assert mon.table_shape == "circle"
    assert mon.table_z == pytest.approx(0.62)
    assert mon.table_radius == pytest.approx(0.38)
    assert mon.sample(0, "approach") > 0.08

    # Direct tabletop hit inside circular oak table
    poses_hit = poses_safe.copy()
    poses_hit[1, 2] = 0.615
    art.data.body_link_pose_w = poses_hit[None, :, :]
    assert mon.sample(1, "touchdown") < 0.008
    assert mon.worst_link == "left_pinky_MC"

    # Outside circular rim at tabletop height (radial distance 0.45 - 0.38 = 0.07 m -> clear by > 20 mm)
    poses_rim = poses_safe.copy()
    poses_rim[1] = [cx + 0.45, cy, 0.62, 1.0, 0.0, 0.0, 0.0]
    art.data.body_link_pose_w = poses_rim[None, :, :]
    c_rim = mon.sample(2, "retract", record=False)
    assert 0.015 < c_rim < 0.080

    # Exact chord-crossing test: two vertices outside circle (x = cx +/- 0.50) whose connecting chord crosses center!
    chord_pts = np.array([[cx - 0.50, cy, 0.63], [cx + 0.50, cy, 0.63]], dtype=float)
    assert brs._circle_chord_min_z(chord_pts, cx, cy, 0.38) == pytest.approx(0.63, abs=1e-6)
    miss_pts = np.array([[cx - 0.50, cy + 0.50, 0.63], [cx + 0.50, cy + 0.50, 0.63]], dtype=float)
    assert not np.isfinite(brs._circle_chord_min_z(miss_pts, cx, cy, 0.38))

    # Verify SE(2) station-yaw invariance of clamp_hand_rotation
    r_sta = Rotation.from_euler("z", np.deg2rad(117.5))
    r_nom_0 = Rotation.identity()
    r_des_0 = Rotation.from_euler("xyz", [np.deg2rad(15.0), np.deg2rad(12.0), np.deg2rad(10.0)])
    c0 = brs.clamp_hand_rotation(r_nom_0, r_des_0, max_dev_deg=6.0, max_roll_deg=20.0)
    c1 = brs.clamp_hand_rotation(r_sta * r_nom_0, r_sta * r_des_0, max_dev_deg=6.0, max_roll_deg=20.0, frame_rot=r_sta)
    ang_diff = float(np.degrees(np.linalg.norm(((r_sta * c0) * c1.inv()).as_rotvec())))
    assert ang_diff < 1e-6, f"clamp_hand_rotation not SE(2)-invariant: diff={ang_diff} deg"


def test_round_lounge_flanked_chair_and_table_clearance():
    """Verify round-lounge-table (`lounge_tbl_0`) left & right arm raise/fold transitions clear ALL 3 flanking
    cream shell chairs (`-35, +90, +215 deg`, `r=0.88 m`) by >= +40 mm AND the circular oak tabletop by >= +20 mm."""
    import math

    import yaml

    robot_cfg_path = ROOT / "env_cfg/robot/g1d_blocks_studio_sharpa_wave_w01_se.yml"
    robot_cfg = yaml.safe_load(robot_cfg_path.read_text(encoding="utf-8"))["robots"][0]
    init_j = robot_cfg.get("init_joint_pos", {})
    root_pos_init = np.asarray(robot_cfg["default_root_pos"], dtype=float)
    robot_yaw = float(np.deg2rad(brl.LOUNGE_STATION_YAW_DEG + 90.0))  # facing +Y_station (-152.5 deg)
    fwd_dir = np.array([math.cos(robot_yaw), math.sin(robot_yaw), 0.0], dtype=float)
    root_pos_aligned = root_pos_init + 0.060 * fwd_dir

    urdf_root = ET.parse(ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se/robot.urdf").getroot()
    contract = json.loads((ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se/model_contract.json").read_text())
    hulls = brs._load_monitored_arm_hand_hulls()
    if not hulls:
        pytest.skip("Robot collision STL meshes unavailable")

    t_xy = np.asarray(brl.LOUNGE_TABLE_CENTER_XY, dtype=float)
    t_r = float(brl.LOUNGE_TABLE_RADIUS)
    t_z = float(brl.LOUNGE_TABLE_HEIGHT)
    chairs = [
        (
            np.array(
                [t_xy[0] + 0.88 * math.cos(math.radians(ang)), t_xy[1] + 0.88 * math.sin(math.radians(ang)), 0.0],
                dtype=float,
            ),
            math.radians(ang + 180.0),
        )
        for ang in (-35.0, 90.0, 215.0)
    ]
    prof = brl.SCENE_PROFILES["round_lounge_table"]
    grid = brl.column_slot_positions(front_y=prof.front_y, per_col=brl.DEFAULT_PER_COL)
    drinks = [
        (
            *brl.station_to_world_xy(xy_loc, prof.station_origin_xy, prof.station_yaw_deg),
            brl.BEVERAGE_SPECS[bk].radius_m,
            brl.BEVERAGE_SPECS[bk].height_m,
        )
        for ci, bk in enumerate(brl.DEFAULT_COLUMN_ORDER)
        for xy_loc in grid[ci]
    ]

    def dist_obb(pts: np.ndarray, center: np.ndarray, yaw: float, lo: np.ndarray, hi: np.ndarray) -> float:
        rmat = Rotation.from_euler("z", -yaw).as_matrix()
        loc = (rmat @ (pts - center).T).T
        d = np.maximum(0.0, np.maximum(lo - loc, loc - hi))
        dist = np.linalg.norm(d, axis=1)
        ins = np.all((loc >= lo) & (loc <= hi), axis=1)
        if np.any(ins):
            dist[ins] = -np.minimum(loc[ins] - lo, hi - loc[ins]).min(axis=1)
        return float(dist.min())

    r_root = Rotation.from_euler("z", robot_yaw).as_matrix()
    h_open = np.zeros(22, dtype=float)
    h_bpre = brs.body_hand_poses(brl.BEVERAGE_SPECS["pepsi"].radius_m)["pre_low"]
    for side, out in (("left", -1.0), ("right", 1.0)):
        arm_j = [
            f"{side}_shoulder_pitch_joint",
            f"{side}_shoulder_roll_joint",
            f"{side}_shoulder_yaw_joint",
            f"{side}_elbow_joint",
            f"{side}_wrist_roll_joint",
            f"{side}_wrist_pitch_joint",
            f"{side}_wrist_yaw_joint",
        ]
        hand_j = contract["hands"][side]["joints"]
        q0 = np.array([float(init_j.get(jn, 0.0)) for jn in arm_j], dtype=float)
        qm = brs.flanked_raise_q(out)
        qm_hi = brs.flanked_high_transit_q(out)
        q_ov = brs.overhead_ready_q(out, is_center=False)
        q_bh = brs.body_high_ready_q(out)
        q_ret = brs.flanked_retract_high_q(out)
        h_pre = brs.CAP_OPEN_POSE if side == "left" else brs.CAN_SPRITE_OPEN_POSE
        lf_g = 0.010 if side == "left" else 0.005
        wp_g = 0.08 if side == "left" else 0.18
        # Total lift values split 50/50 across LZ_mt_Joint & LZ_it_Joint (matching real G1-D kinematics!)
        segs = [
            (q0, qm, h_open, h_pre, root_pos_aligned, 0.025, 0.025, 0.0, 0.0, 0.0),
            (qm, q_ov, h_pre, h_pre, root_pos_aligned, 0.025, lf_g, 0.0, wp_g, -0.10),
            (q0, qm_hi, h_open, h_open, root_pos_aligned, 0.110, 0.110, -0.01, -0.01, 0.0),
            (qm_hi, q_bh, h_open, h_bpre, root_pos_aligned, 0.110, 0.110, -0.01, -0.01, 0.0),
            (q_ret, qm_hi, h_open, h_open, root_pos_aligned, 0.110, 0.110, -0.01, -0.01, 0.0),
            (qm_hi, q0, h_open, h_open, root_pos_aligned, 0.110, 0.020, -0.01, 0.0, 0.0),
            (q0, qm, h_open, h_open, root_pos_init, 0.025, 0.025, 0.0, 0.0, 0.0),
        ]
        min_ch = 9.0
        min_tbl = 9.0
        min_drk = 9.0
        for q_a, q_b, h_a, h_b, rpos, l_a, l_b, w_a, w_b, sp_hump in segs:
            for u in np.linspace(0.0, 1.0, 9):
                q_u = q_a + u * (q_b - q_a)
                q_u[0] += sp_hump * float(np.sin(np.pi * u) ** 2)
                h_u = h_a + u * (h_b - h_a)
                lf = 0.5 * (l_a + u * (l_b - l_a))
                wp = w_a + u * (w_b - w_a)
                qd = {"LZ_mt_Joint": lf, "LZ_it_Joint": lf, "torso_Joint": 0.0, "Yaw_Joint": wp}
                for jn, val in zip(arm_j, q_u):
                    qd[jn] = float(val)
                for jn, val in zip(hand_j, h_u):
                    qd[jn] = float(val)
                tf = kin.fk(urdf_root, qd)
                for lname, h in hulls.items():
                    if not lname.startswith(side + "_") or lname not in tf:
                        continue
                    t_loc = tf[lname]
                    pts = ((r_root @ t_loc[:3, :3]) @ h["verts"].T).T + (r_root @ t_loc[:3, 3] + rpos)
                    pad = float(h["pad_m"])
                    rad = np.linalg.norm(pts[:, :2] - t_xy, axis=1)
                    d_t = np.hypot(np.maximum(0.0, rad - t_r), np.maximum(0.0, pts[:, 2] - t_z))
                    ins = (rad <= t_r) & (pts[:, 2] <= t_z)
                    if np.any(ins):
                        d_t[ins] = -np.minimum(t_z - pts[ins, 2], t_r - rad[ins])
                    min_tbl = min(min_tbl, float(d_t.min()) - pad)
                    ch_lo = np.array([-0.38, -0.37, 0.0])
                    ch_hi = np.array([0.38, 0.37, 0.80])
                    for cpos, cyaw in chairs:
                        dc = dist_obb(pts, cpos, cyaw, ch_lo, ch_hi) - pad
                        min_ch = min(min_ch, dc)
                    for dx, dy, dr, dh in drinks:
                        d_xy = np.maximum(0.0, np.hypot(pts[:, 0] - dx, pts[:, 1] - dy) - dr)
                        d_z = np.maximum(0.0, np.maximum(t_z - pts[:, 2], pts[:, 2] - (t_z + dh)))
                        min_drk = min(min_drk, float(np.hypot(d_xy, d_z).min()) - pad)
        assert min_ch >= 0.045, f"{side} arm too close to lounge chair box: {min_ch * 1000:.1f}mm"
        assert min_tbl >= 0.045, f"{side} arm too close to round-table circular table: {min_tbl * 1000:.1f}mm"
        assert min_drk >= 0.035, f"{side} arm too close to round-table 15 drinks: {min_drk * 1000:.1f}mm"


def test_chair_clearance_monitor_and_active_waist_yaw_damper(tmp_path: Path):
    """Verify ChairClearanceMonitor checks AGV_link + all 70 arm/hand links against all 3 lounge shell chairs
    and ActiveWaistYawDamper smoothly cancels static yaw sag & decays cleanly when disabled."""
    from types import SimpleNamespace

    from scripts.dexhands import place_beverage_sharpa as pbs_place

    pick_dir = brl.generate_seed(tmp_path, seed=8600, count=1, scene="round_lounge_table")
    qj_layout = json.loads((pick_dir / "g1d_pick_beverage_row_0.json").read_text(encoding="utf-8"))
    sz_dir = brl.generate_seed(tmp_path, seed=8400, count=1, scene="shenzhen_lab")
    sz_layout = json.loads((sz_dir / "g1d_pick_beverage_row_0.json").read_text(encoding="utf-8"))

    robot_yaw = float(np.deg2rad(brl.LOUNGE_STATION_YAW_DEG + 90.0))
    q_robot = Rotation.from_euler("z", robot_yaw).as_quat()  # xyzw
    wxyz_robot = np.array([q_robot[3], q_robot[0], q_robot[1], q_robot[2]], dtype=float)
    fwd_dir = np.array([np.cos(robot_yaw), np.sin(robot_yaw), 0.0], dtype=float)
    agv_init = np.array([9.8886, 20.6825, 0.1115], dtype=float)
    agv_aligned = agv_init + 0.060 * fwd_dir

    body_names = ["AGV_link", "left_wrist_pitch_link", "right_wrist_pitch_link"]
    poses_safe = np.array(
        [
            [*agv_aligned, *wxyz_robot],
            [9.25, 20.35, 0.85, 1.0, 0.0, 0.0, 0.0],
            [9.25, 20.35, 0.85, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    art = SimpleNamespace(body_names=body_names, data=SimpleNamespace(body_link_pose_w=poses_safe[None, :, :]))
    env = SimpleNamespace(scene_manager=SimpleNamespace(env_origins=np.zeros((1, 3), dtype=float)))

    # Inactive on ShenZhen lab
    mon_sz = brs.ChairClearanceMonitor.from_layout(env, art, sz_layout)
    assert mon_sz.active is False
    assert mon_sz.sample(0, "init") == pytest.approx(1.0)

    # Active on round lounge table: AGV at bx=0.060 clears all 3 cream shell chairs by >= +20 mm (~21.4 mm surface!)
    mon_qj = brs.ChairClearanceMonitor.from_layout(env, art, qj_layout)
    assert mon_qj.active is True
    c_safe = mon_qj.sample(0, "base_align")
    assert 0.020 <= c_safe <= 0.023, (
        f"AGV at bx=0.060 clearance unexpected (must be >=20mm and not overestimated): {c_safe * 1000:.2f}mm"
    )

    # Mid-roll AGV at bx=0.040 must NOT overestimate clearance on flat side edge (true ~22.6 mm; old hull gave 46.8 mm!)
    poses_mid = poses_safe.copy()
    poses_mid[0, :3] = agv_init + 0.040 * fwd_dir
    art.data.body_link_pose_w = poses_mid[None, :, :]
    c_mid = mon_qj.sample(0, "base_align", record=False)
    assert 0.020 <= c_mid <= 0.024, f"AGV at bx=0.040 flat-side clearance overestimated: {c_mid * 1000:.2f}mm"

    # Adversarial needle box right near middle of AGV flat side edge (true ~4.8 mm; old 80-pt hull gave +51.3 mm!)
    poses_agv0 = poses_safe.copy()
    poses_agv0[0] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    poses_agv0[1, :3] = [0.0, 0.0, 2.0]
    poses_agv0[2, :3] = [0.0, 0.0, 2.0]
    art.data.body_link_pose_w = poses_agv0[None, :, :]
    mon_needle = brs.ChairClearanceMonitor(
        env,
        art,
        obstacles=[
            {
                "name": "needle_chair",
                "center_xy": [0.0, 0.0],
                "yaw_deg": 0.0,
                "boxes": [[[-0.125, 0.255, 0.0], [-0.115, 0.455, 0.20]]],
            }
        ],
    )
    c_needle = mon_needle.sample(0, "base_align", record=False)
    assert c_needle <= 0.006, f"AGV mid-edge needle box missed by ChairClearanceMonitor: {c_needle * 1000:.2f}mm"

    # Large obstacle (> 0.90 m half-diagonal) must NOT be skipped by radial lower-bound reject!
    mon_big = brs.ChairClearanceMonitor(
        env,
        art,
        obstacles=[
            {
                "name": "wide_sofa",
                "center_xy": [2.2, 0.0],
                "yaw_deg": 0.0,
                "boxes": [[[-2.0, -0.5, -0.2], [2.0, 0.5, 0.5]]],
            }
        ],
    )
    c_big = mon_big.sample(0, "base_align", record=False)
    assert c_big < 0.0, f"large obstacle penetrating AGV_link was skipped by radial bound: {c_big * 1000:.2f}mm"

    # Detects arm/chair collision immediately
    poses_hit = poses_safe.copy()
    c0_xy = qj_layout["Generalization"]["chair_obstacles"][0]["center_xy"]
    poses_hit[1, :3] = [c0_xy[0], c0_xy[1], 0.35]
    art.data.body_link_pose_w = poses_hit[None, :, :]
    c_hit = mon_qj.sample(1, "pre_shape")
    assert c_hit < 0.0, f"expected negative chair penetration, got {c_hit * 1000:.1f}mm"
    assert mon_qj.worst_link == "left_wrist_pitch_link"

    # ActiveWaistYawDamper opposes positive yaw sag cleanly, stays bounded & slew-limited, and decays when disabled
    damper = brs.ActiveWaistYawDamper()
    prev_cmd = 0.0
    for _ in range(30):
        cmd = damper.step(0.025, enabled=True)
        assert abs(cmd - prev_cmd) <= damper.slew + 1e-9
        assert abs(cmd) <= damper.max_cmd_rad + 1e-9
        prev_cmd = cmd
    assert prev_cmd < -0.020, f"expected strong negative counter-trim for +0.025 rad yaw sag, got {prev_cmd:.4f}"
    for _ in range(60):
        prev_cmd = damper.step(0.0, enabled=False)
    assert abs(prev_cmd) < 1e-3

    # Idle arm counter-pitch returns exact stand_q at wp=0 and reduces shoulder_pitch at wp=0.58
    q0 = np.array([0.65, -0.14, 0.08, 1.15, 0.0, 0.0, 0.0], dtype=float)
    assert np.allclose(pbs_place.idle_arm_counter_pitch_q(q0, +1.0, 0.0), q0)
    q_cp = pbs_place.idle_arm_counter_pitch_q(q0, +1.0, 0.58)
    assert q_cp[0] < q0[0] - 0.45
    assert brs.flanked_retract_high_q(-1.0)[3] == pytest.approx(-0.85)

    # Full-STL synchronized 5-digit release keeps thumb (`thumb_PP`/`thumb_MC`) & 4 fingers balanced during unload!
    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    urdf_root = ET.parse(robot_dir / "robot.urdf").getroot()
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    hulls = brs._load_monitored_arm_hand_hulls()
    if hulls:
        for bev in ("sprite", "pepsi", "water_bottle"):
            for side in ("left", "right"):
                sp = brl.BEVERAGE_SPECS[bev]
                out = -1.0 if side == "left" else 1.0
                b_rot, b_reach, _ = brs.body_side_grasp(out, sp.radius_m, inward_yaw_deg=brs.STAND_BODY_INWARD_YAW_DEG)
                poses = brs.body_hand_poses(sp.radius_m)
                q_sync = pbs_place.synchronized_release_mid_pose(poses["hold"], poses["release"], radius=sp.radius_m)
                q_half = 0.5 * (poses["hold"] + q_sync)
                q_75 = 0.25 * poses["hold"] + 0.75 * q_sync
                rm = b_rot.as_matrix()

                def _group_min_stl(
                    q22: np.ndarray, side_s: str, radius_m: float, _rm=rm, _br=b_reach
                ) -> dict[str, float]:
                    tf_k = kin.fk(urdf_root, {j: float(v) for j, v in zip(contract["hands"][side_s]["joints"], q22)})
                    t_f = np.linalg.inv(tf_k[f"{side_s}_hand_flange"])
                    res: dict[str, float] = {}
                    for grp in ("thumb", "index", "middle", "ring", "pinky"):
                        md = 1e9
                        for ln, h in hulls.items():
                            if not ln.startswith(f"{side_s}_{grp}_") or ln not in tf_k:
                                continue
                            tl = t_f @ tf_k[ln]
                            pw = (_rm @ ((tl[:3, :3] @ h["verts"].T) + tl[:3, 3:4])).T - _rm @ _br
                            md = min(md, float((np.hypot(pw[:, 0], pw[:, 1]) - radius_m).min()) - h["pad_m"])
                        res[grp] = md
                    return res

                d_half = _group_min_stl(q_half, side, sp.radius_m)
                # Thumb and 4-finger mean penetration stay tightly balanced (`<= 3.2 mm`) during force unload!
                f4_mean = float(np.mean([d_half[g] for g in ("index", "middle", "ring", "pinky")]))
                assert abs(d_half["thumb"] - f4_mean) <= 0.0032, (
                    f"{bev} ({side}) asymmetric unload: thumb={d_half['thumb'] * 1000:.1f}mm "
                    f"vs 4-finger={f4_mean * 1000:.1f}mm"
                )
                d_sync = _group_min_stl(q_sync, side, sp.radius_m)
                assert min(d_sync.values()) >= 0.002, (
                    f"{bev} ({side}) digit too tight at sync_mid (causes lateral drift / tilt): {d_sync}"
                )
                if bev in ("sprite", "pepsi"):
                    d_75 = _group_min_stl(q_75, side, sp.radius_m)
                    spread_75 = max(d_75.values()) - min(d_75.values())
                    assert spread_75 <= 0.0015, (
                        f"{bev} ({side}) uneven 5-finger detachment at 75%: spread={spread_75 * 1000:.2f}mm"
                    )


def test_render_json_safe_and_task_step_lim_consistency():
    """Verify render_beverage_row sanitizes NaNs for RFC-8259 JSON, passes summary metadata into audit(),
    and TaskEnv STEP_LIM matches plugin STEP_LIM for both Task 4 Pick and Task 5 Place."""
    import re

    from scripts.dexhands import render_beverage_row as rbr

    # 1. TaskEnv STEP_LIM must match plugin STEP_LIM (avoid premature timeout truncation during jittered rollouts!)
    pick_task_src = (ROOT / "task/RoboDojo/tasks/g1d_pick_beverage_row.py").read_text(encoding="utf-8")
    place_task_src = (ROOT / "task/RoboDojo/tasks/g1d_place_beverage.py").read_text(encoding="utf-8")
    m_pick = re.search(r"STEP_LIM\s*=\s*(\d+)", pick_task_src)
    m_place = re.search(r"STEP_LIM\s*=\s*(\d+)", place_task_src)
    assert m_pick and int(m_pick.group(1)) == plugin.STEP_LIM
    assert m_place and int(m_place.group(1)) == place_plugin.STEP_LIM

    # 2. _json_safe converts NaN/Inf/numpy scalars cleanly so allow_nan=False succeeds
    dirty = {
        "min_chair_clearance_m": float("nan"),
        "nested": [float("inf"), np.float32(1.25), np.int64(7), np.bool_(True)],
    }
    clean = rbr._json_safe(dirty)
    encoded = json.dumps(clean, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["min_chair_clearance_m"] is None
    assert decoded["nested"] == [None, pytest.approx(1.25), 7, True]

    # 3. Audit with HDF5-only privileged() + metadata in quality (matching render_beverage_row & collect.py)
    priv_hdf5 = {
        "frames": 1800,
        "is_round_table": 1,
        "target_beverage_code": 0,
        "target_mass_kg": 0.365,
        "min_can_mass_live_kg": 0.365,
        "min_water_mass_live_kg": 0.550,
        "final_phase_ok": 1,
        "target_dz_end": 0.178,
        "target_tilt_end_deg": 0.9,
        "hold_slip_m": 0.0001,
        "post_release_drop_m": 0.0010,
        "pregrasp_target_xy_m": 0.0005,
        "pregrasp_target_tilt_deg": 0.3,
        "max_other_xy_m": 0.0005,
        "max_other_z_m": 0.0001,
        "max_other_tilt_deg": 0.3,
        "pick_hand_peak_force_n": 14.0,
        "body_hand_peak_force_n": 9.5,
        "waist_yaw_max_abs_deg": 1.2,
        "min_arm_hand_table_clearance_m": 0.060,
        "min_inter_hand_clearance_m": 0.022,
        "chair_monitor_active": 1,
        "min_chair_clearance_m": 0.0214,
    }
    quality_meta = {
        "frames": 1800,
        "scene_profile": "round_lounge_table",
        "target_beverage": "sprite",
        "final_phase": "done",
        "worst_hh_left_link": "left_thumb_PP",
        "worst_hh_right_link": "right_thumb_DP",
        "worst_hh_phase": "top_release",
        "worst_chair_link": "AGV_link",
    }
    res = plugin.audit(priv_hdf5, quality_meta)
    assert res["accepted"] is True
    assert res["worst_hh_pair"] == "left_thumb_PP<->right_thumb_DP"
    assert res["worst_hh_phase"] == "top_release"
    assert res["worst_chair_link"] == "AGV_link"
    assert res["min_chair_clearance_mm"] == pytest.approx(21.4, abs=0.1)


def test_five_axis_all_six_column_orders_and_symmetric_lr_grasps():
    """Verify full L/R symmetry for ALL 3 beverages (top pick + bimanual handoff + clean-table placement)
    and real-STL swept descent neighbor clearances across ALL 6 column-order permutations (18 combos)."""
    from scipy.spatial import cKDTree

    from scripts.dexhands import place_beverage_sharpa as pbs_place

    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    urdf_root = ET.parse(robot_dir / "robot.urdf").getroot()
    spec = hr.SHARPA_WAVE_SPEC

    # 1. Exact L/R pad radius, Z alignment, open clearance, and static radial force equilibrium for ALL 3 drinks
    for bev in ("water_bottle", "pepsi", "sprite"):
        sp = brl.BEVERAGE_SPECS[bev]
        for side, out in (("left", -1.0), ("right", 1.0)):
            joints = contract["hands"][side]["joints"]
            kps = np.array([contract["hands"][side]["mjcf_position_gains"][j]["kp"] for j in joints], dtype=float)
            effs = np.array([contract["hands"][side]["limits"][j]["effort"] for j in joints], dtype=float)
            if bev == "water_bottle":
                rot, reach = brs.top_cap_grasp(out)
                q_open, q_cls, q_hold = brs.CAP_OPEN_POSE, brs.CAP_CLOSED_POSE, brs.CAP_HOLD_POSE
                target_r = pbs.R_NECK
                open_ref_r = pbs.CAP_R
                finger_jidx = {"thumb": [0, 1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12]}
            else:
                rot, reach = brs.can_top_grasp(out, sp.radius_m, bev_type=bev)
                q_open, q_cls, q_hold = brs.can_claw_poses(sp.radius_m, bev_type=bev)
                target_r = sp.radius_m
                open_ref_r = sp.radius_m
                finger_jidx = {
                    "thumb": [0, 1, 2, 3, 4],
                    "index": [5, 6, 7, 8],
                    "middle": [9, 10, 11, 12],
                    "ring": [13, 14, 15, 16],
                }
            r_fw = rot.as_matrix()

            def _pad_w(q22: np.ndarray, fname: str, *, _j=joints, _s=side, _rfw=r_fw, _rc=reach) -> np.ndarray:
                tf = kin.fk(urdf_root, {j: float(v) for j, v in zip(_j, q22)})
                t_loc = np.linalg.inv(tf[f"{_s}_hand_flange"]) @ tf[f"{_s}_{fname}_elastomer"]
                pl = np.array(spec.thumb_pad_local if fname == "thumb" else spec.finger_pad_local)
                return -_rfw @ _rc + _rfw @ (t_loc @ np.r_[pl, 1.0])[:3]

            tot_rad = 0.0
            net_xy = np.zeros(2, dtype=float)
            for fname, jidxs in finger_jidx.items():
                p0 = _pad_w(q_cls, fname)
                po = _pad_w(q_open, fname)
                r0 = float(np.hypot(p0[0], p0[1]))
                assert abs(r0 - target_r) <= 0.001, f"{bev} {side} {fname} closed r err"
                assert abs(float(p0[2])) <= 0.001, f"{bev} {side} {fname} closed z err"
                assert float(np.hypot(po[0], po[1])) >= open_ref_r + 0.008, f"{bev} {side} {fname} open span tight"
                jac = np.zeros((3, len(jidxs)), dtype=float)
                eps = 1e-5
                for k, ji in enumerate(jidxs):
                    qp = q_cls.copy()
                    qp[ji] += eps
                    jac[:, k] = (_pad_w(qp, fname) - p0) / eps
                tau = np.clip(kps[jidxs] * (q_hold[jidxs] - q_cls[jidxs]), -effs[jidxs], effs[jidxs])
                fv, _, _, _ = np.linalg.lstsq(jac.T, tau, rcond=None)
                tot_rad += float(np.dot(fv, [-p0[0] / r0, -p0[1] / r0, 0.0]))
                net_xy += fv[:2]
            assert tot_rad >= 28.0, f"{bev} {side} weak clamp {tot_rad:.1f}N"
            assert float(np.linalg.norm(net_xy)) <= 0.25, f"{bev} {side} net XY shove {net_xy}"

    # 2. All 6 column-order permutations x 3 drinks real-STL hand clearance + symmetric L/R bimanual & Place clearance
    meshes_by_side = {s: _load_hand_stl_meshes(robot_dir, urdf_root, s) for s in ("left", "right")}
    if meshes_by_side["left"] and meshes_by_side["right"]:
        grid = brl.column_slot_positions(per_col=5)
        for order in brl.ALL_COLUMN_ORDERS:
            drinks = []
            for ci, bk in enumerate(order):
                sp = brl.BEVERAGE_SPECS[bk]
                for ri, (x, y) in enumerate(grid[ci]):
                    drinks.append((bk, ci, ri, x, y, sp.radius_m, sp.height_m))
            for ci, bk in enumerate(order):
                sp = brl.BEVERAGE_SPECS[bk]
                tx, ty = grid[ci][0]
                side = "left" if ci == 0 else "right"
                out = -1.0 if side == "left" else 1.0
                joints = contract["hands"][side]["joints"]
                flange = f"{side}_hand_flange"
                if bk == "water_bottle":
                    rot, reach = brs.top_cap_grasp(out)
                    grip_z = brl.TABLE_HEIGHT + brs.CAP_GRIP_Z_ABOVE_BOTTOM
                    q_open, q_cls = brs.CAP_OPEN_POSE, brs.CAP_CLOSED_POSE
                else:
                    rot, reach = brs.can_top_grasp(out, sp.radius_m, bev_type=bk)
                    grip_z = brl.TABLE_HEIGHT + sp.height_m - brs.CAN_GRIP_DEPTH_M
                    q_open, q_cls, _ = brs.can_claw_poses(sp.radius_m, bev_type=bk)
                r_fw = rot.as_matrix()
                min_nbr = 1e9
                for q22, dzs in ((q_open, (0.0, 0.025, 0.060)), (q_cls, (0.0,))):
                    tf = kin.fk(urdf_root, {j: float(v) for j, v in zip(joints, q22)})
                    t_f = np.linalg.inv(tf[flange])
                    for dz in dzs:
                        p_fl = np.array([tx, ty, grip_z + dz]) - r_fw @ reach
                        for ln, verts in meshes_by_side[side].items():
                            if ln not in tf:
                                continue
                            tl = t_f @ tf[ln]
                            pw = (r_fw @ ((tl[:3, :3] @ verts.T) + tl[:3, 3:4])).T + p_fl
                            z_rel = pw[:, 2] - brl.TABLE_HEIGHT
                            for d_bk, d_ci, d_ri, dx, dy, dr, dh in drinks:
                                if d_ci == ci and d_ri == 0:
                                    continue
                                rn = _drink_outer_radius(d_bk, dr, z_rel)
                                d = np.hypot(
                                    np.maximum(0.0, np.hypot(pw[:, 0] - dx, pw[:, 1] - dy) - rn),
                                    np.maximum(0.0, z_rel - dh),
                                )
                                min_nbr = min(min_nbr, float(d.min()))
                assert min_nbr >= 0.005, f"order={order} col={ci} ({bk}, {side}) STL clr={min_nbr * 1000:.1f}mm"

        # Symmetric BOTH hands for bimanual handoff AND Place touchdown across all 3 drinks
        def _hand_pts(side: str, q22: np.ndarray, p_g: np.ndarray, rot: Rotation, reach: np.ndarray) -> np.ndarray:
            tf = kin.fk(urdf_root, {j: float(v) for j, v in zip(contract["hands"][side]["joints"], q22)})
            t_f = np.linalg.inv(tf[f"{side}_hand_flange"])
            rm = rot.as_matrix()
            p_fl = p_g - rm @ reach
            return np.vstack(
                [
                    (rm @ ((tl[:3, :3] @ v.T) + tl[:3, 3:4])).T + p_fl
                    for ln, v in meshes_by_side[side].items()
                    if ln in tf
                    for tl in (t_f @ tf[ln],)
                ]
            )

        for bev in ("sprite", "pepsi", "water_bottle"):
            sp = brl.BEVERAGE_SPECS[bev]
            for pick_side, body_side in (("left", "right"), ("right", "left")):
                p_out = -1.0 if pick_side == "left" else 1.0
                b_out = -p_out
                if bev == "water_bottle":
                    p_rot, p_reach = brs.top_cap_grasp(p_out)
                    top_z = brs.CAP_GRIP_Z_ABOVE_BOTTOM
                    q_p = brs.CAP_HOLD_POSE
                    ho_up = sp.grip_up_m
                else:
                    p_rot, p_reach = brs.can_top_grasp(p_out, sp.radius_m, bev_type=bev)
                    top_z = sp.height_m - brs.CAN_GRIP_DEPTH_M
                    _, _, q_p = brs.can_claw_poses(sp.radius_m, bev_type=bev)
                    ho_up = brs.SPRITE_HANDOVER_BODY_GRIP_UP_M if bev == "sprite" else brs.PEPSI_HANDOVER_BODY_GRIP_UP_M
                b_rot, b_reach, _ = brs.body_side_grasp(b_out, sp.radius_m)
                b_poses = brs.body_hand_poses(sp.radius_m)
                pts_top = _hand_pts(pick_side, q_p, np.array([0.0, 0.0, top_z]), p_rot, p_reach)
                pts_bod = _hand_pts(body_side, b_poses["hold"], np.array([0.0, 0.0, ho_up]), b_rot, b_reach)
                d_hh = float(cKDTree(pts_top).query(pts_bod, k=1)[0].min())
                assert d_hh >= 0.020, f"{bev} pick={pick_side}->body={body_side} H2H gap {d_hh * 1000:.1f}mm"

                place_up = max(sp.grip_up_m, pbs_place.PLACE_GRIP_UP_OVERRIDES.get(bev, sp.grip_up_m))
                pts_pl = _hand_pts(body_side, b_poses["hold"], np.array([0.0, 0.0, place_up]), b_rot, b_reach)
                assert float(pts_pl[:, 2].min()) >= 0.020, f"{bev} {body_side} Place touchdown table clr too low"


def test_five_axis_plugins_fixed_base_and_variable_counts(tmp_path: Path):
    """Verify Pick & Place plugins resolve dynamic `body_side` across all 6 column orders, handle 9..15 drinks,
    enforce `fixed_base_align` base_motion <= 5 mm, and support `round_lounge_table_2` (`lounge_tbl_1`)."""
    # 1. Pick Episode._resolve_expected_body_side across all 6 column orders & fallback precedence
    for order in brl.ALL_COLUMN_ORDERS:
        for ci, bev in enumerate(order):
            ep = plugin.Episode.__new__(plugin.Episode)
            ep.target_beverage = bev
            expected = "right" if ci == 0 else "left"
            # Explicit body_side
            ep.gen_meta = {"body_side": expected, "column_order": list(order), "target_col_idx": ci}
            assert ep._resolve_expected_body_side() == expected
            # Derived from pick_side when body_side absent
            ep.gen_meta = {"pick_side": "left" if ci == 0 else "right"}
            assert ep._resolve_expected_body_side() == expected
            # Derived from target_col_idx when sides absent
            ep.gen_meta = {"target_col_idx": ci}
            assert ep._resolve_expected_body_side() == expected
            # Derived from column_order alone
            ep.gen_meta = {"column_order": list(order)}
            assert ep._resolve_expected_body_side() == expected

    # 2. Variable 9..15 drink counts in make_layout (3..5 per column)
    for counts in ((3, 3, 3), (3, 4, 5), (5, 3, 4), (5, 5, 5)):
        lay = brl.make_layout(
            tmp_path,
            target_beverage="sprite",
            per_col=counts,
            column_order=("sprite", "water_bottle", "pepsi"),
            scene="round_lounge_table",
        )
        entries = [e for es in lay["Rigid"].values() for e in es]
        assert len(entries) == sum(counts)
        assert lay["Generalization"]["total_drinks"] == sum(counts)
        assert lay["Generalization"]["pick_side"] == "left"
        assert lay["Generalization"]["body_side"] == "right"

    # 3. Pick audit enforces fixed_base_align base_motion <= 5 mm & recognizes round_lounge_table_2
    base_good = {
        "frames": 1100,
        "is_round_table": 1,
        "fixed_base_align": 1,
        "base_motion_m": 0.0012,
        "final_phase": "done",
        "target_beverage": "water_bottle",
        "target_mass_kg": 0.550,
        "target_dz_end": 0.190,
        "target_tilt_end_deg": 0.5,
        "hold_slip_m": 0.0005,
        "post_release_drop_m": 0.0005,
        "pregrasp_target_xy_m": 0.0002,
        "pregrasp_target_tilt_deg": 0.2,
        "max_other_xy_m": 0.0003,
        "max_other_z_m": 0.0002,
        "max_other_tilt_deg": 0.1,
        "pick_hand_peak_force_n": 14.0,
        "body_hand_peak_force_n": 11.0,
        "waist_yaw_max_abs_deg": 1.1,
        "min_arm_hand_table_clearance_m": 0.055,
        "min_inter_hand_clearance_m": 0.025,
        "chair_monitor_active": 1,
        "min_chair_clearance_m": 0.022,
    }
    assert plugin.audit(base_good)["accepted"] is True
    with pytest.raises(AssertionError, match="fixed_base_align robot base moved"):
        plugin.audit(dict(base_good, base_motion_m=0.012))

    # 4. Place audit recognizes `round_lounge_table_2` (`lounge_tbl_1`) strict 1.5 deg yaw gate
    place_good = {
        "frames": 460,
        "scene_profile": "round_lounge_table_2",
        "final_phase": "done",
        "target_beverage": "sprite",
        "target_mass_kg": 0.365,
        "start_dz_m": 0.190,
        "final_dz_m": 0.0003,
        "tail_max_dz_m": 0.0004,
        "final_tilt_deg": 0.2,
        "tail_max_tilt_deg": 0.3,
        "release_drift_xy_m": 0.0018,
        "drink_dz_at_release_m": 0.0005,
        "drink_tilt_at_release_deg": 0.3,
        "min_tail_body_hand_openness": 0.99,
        "min_tail_idle_hand_openness": 0.99,
        "max_tail_waist_err_rad": 0.01,
        "max_tail_lift_err_m": 0.002,
        "max_tail_body_arm_err_rad": 0.01,
        "max_tail_idle_arm_err_rad": 0.01,
        "waist_yaw_max_abs_deg": 1.2,
        "min_arm_hand_table_clearance_m": 0.022,
        "chair_monitor_active": 1,
        "min_chair_clearance_m": 0.022,
    }
    assert place_plugin.audit(place_good)["accepted"] is True
    with pytest.raises(AssertionError, match="torso waist yaw too large"):
        place_plugin.audit(dict(place_good, waist_yaw_max_abs_deg=1.65))
    assert place_plugin.audit(dict(place_good, fixed_base_align=1, base_motion_m=0.001))["accepted"] is True
    with pytest.raises(AssertionError, match="fixed_base_align robot base moved"):
        place_plugin.audit(dict(place_good, fixed_base_align=1, base_motion_m=0.012))

    # 4b. ChairClearanceMonitor.from_layout resolves Table #2 (`lounge_tbl_1`) chairs even when chair_obstacles omitted
    from types import SimpleNamespace

    tbl1_layout = {
        "Generalization": {
            "scene_profile": "round_lounge_table_place",
            "table_idx": 1,
            "table_center_xy": list(brl.LOUNGE_PLACE_TABLE_CENTER_XY),
        }
    }
    ch1_cxy = brl.lounge_chair_obstacles(table_idx=1)[0]["center_xy"]
    poses_tbl1 = np.array([[ch1_cxy[0], ch1_cxy[1], 0.30, 1.0, 0.0, 0.0, 0.0]], dtype=float)
    art_tbl1 = SimpleNamespace(
        body_names=["left_wrist_pitch_link"], data=SimpleNamespace(body_link_pose_w=poses_tbl1[None, :, :])
    )
    env_tbl1 = SimpleNamespace(scene_manager=SimpleNamespace(env_origins=np.zeros((1, 3), dtype=float)))
    mon_tbl1 = brs.ChairClearanceMonitor.from_layout(env_tbl1, art_tbl1, tbl1_layout)
    assert mon_tbl1.active is True
    assert mon_tbl1.obstacles[0][0] == "lounge_ch_1_0"
    assert mon_tbl1.sample(0, "start_hold") < 0.0

    # 5. Flanked stand_hold constants match between Pick & Place and give >= +25 mm margin over chair backrest
    assert brs.FLANKED_STAND_HOLD_X == pytest.approx(0.135)
    assert brs.FLANKED_STAND_HOLD_LIFT == pytest.approx(0.195)
    assert brs.FLANKED_STAND_HOLD_LIFT > brs.STAND_HOLD_LIFT


def test_flanked_stand_hold_chair_clearance_both_hands_under_base_jitter():
    """Verify FLANKED_STAND_HOLD_X=0.135 / FLANKED_STAND_HOLD_LIFT=0.195 clears all 3 lounge shell chairs by
    >= +25 mm for BOTH left and right hands even at worst-case backward/yawed base jitter and -25 mm gravity sag."""
    import math

    robot_dir = ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se"
    urdf_root = ET.parse(robot_dir / "robot.urdf").getroot()
    contract = json.loads((robot_dir / "model_contract.json").read_text(encoding="utf-8"))
    hulls = brs._load_monitored_arm_hand_hulls()
    if not hulls:
        pytest.skip("Robot collision STL meshes unavailable")

    j_limits = {
        j.attrib["name"]: (
            float(j.find("limit").attrib.get("lower", -3.14)),
            float(j.find("limit").attrib.get("upper", 3.14)),
        )
        for j in urdf_root.findall("joint")
        if j.find("limit") is not None
    }
    prof = brl.SCENE_PROFILES["round_lounge_table"]
    r_root0 = Rotation.from_quat(
        [
            brl.LOUNGE_ROBOT_ROOT_ROT_WXYZ[1],
            brl.LOUNGE_ROBOT_ROOT_ROT_WXYZ[2],
            brl.LOUNGE_ROBOT_ROOT_ROT_WXYZ[3],
            brl.LOUNGE_ROBOT_ROOT_ROT_WXYZ[0],
        ]
    )
    p_root0 = np.asarray(brl.LOUNGE_ROBOT_ROOT_POS, dtype=float)
    chair_obs = [
        (
            o["name"],
            np.asarray(o["center_xy"], float),
            Rotation.from_euler("z", -math.radians(o["yaw_deg"])).as_matrix(),
            [(np.asarray(b[0], float), np.asarray(b[1], float)) for b in o["boxes"]],
        )
        for o in brl.lounge_chair_obstacles()
    ]
    sp = brl.BEVERAGE_SPECS["sprite"]
    qh = brs.body_hand_poses(sp.radius_m)["hold"]
    # Exact 9511/0 failure pose + symmetric mirror + OOD bx=0.020 worst yaw corners
    base_cases = [
        (0.03762, -0.00395, 1.88),
        (0.03762, 0.00395, -1.88),
        (0.020, -0.008, 2.9),
        (0.020, 0.008, -2.9),
    ]
    for side, out in (("left", -1.0), ("right", 1.0)):
        aj = [
            f"{side}_{jn}"
            for jn in (
                "shoulder_pitch_joint",
                "shoulder_roll_joint",
                "shoulder_yaw_joint",
                "elbow_joint",
                "wrist_roll_joint",
                "wrist_pitch_joint",
                "wrist_yaw_joint",
            )
        ]
        hj = contract["hands"][side]["joints"]
        lims = np.array([j_limits[j] for j in aj], dtype=float) + [0.025, -0.025]
        qp = brs.horizontal_forearm_pref_q(out)
        for bx, by, yd in base_cases:
            if brl.lounge_agv_chair_clearance_mm(bx, by, yd) < 21.4:
                continue
            pr = p_root0 + r_root0.apply(np.array([bx, by, 0.0]))
            rr = r_root0 * Rotation.from_euler("z", math.radians(yd))
            rm = rr.as_matrix()
            rbz = Rotation.from_euler("z", math.radians(prof.station_yaw_deg + yd))
            st = rbz.apply(np.array([out * brs.FLANKED_STAND_HOLD_X, brs.STAND_HOLD_FWD, 0.0]))
            brot, breach, _ = brs.body_side_grasp(
                out,
                sp.radius_m,
                inward_yaw_deg=brs.STAND_BODY_INWARD_YAW_DEG,
                base_yaw_rad=math.radians(prof.station_yaw_deg + yd),
            )
            # Check lowest grip_up (Pick sprite 45 mm) with -25 mm worst-case gravity sag & lift=0.011!
            pt = np.array(
                [pr[0] + st[0], pr[1] + st[1], prof.table_height + brs.FLANKED_STAND_HOLD_LIFT + 0.045 - 0.025]
            )
            q = np.clip(qp.copy(), lims[:, 0], lims[:, 1])
            flange = f"{side}_hand_flange"
            base_qd = {"LZ_mt_Joint": 0.0055, "LZ_it_Joint": 0.0055, "torso_Joint": 0.0, "Yaw_Joint": 0.0}
            for _ in range(25):
                qd = dict(base_qd)
                for j, v in zip(aj, q):
                    qd[j] = float(v)
                tf = kin.fk(urdf_root, qd)
                p_fl = pr + rm @ tf[flange][:3, 3]
                r_fl = rr * Rotation.from_matrix(tf[flange][:3, :3])
                gp = p_fl + r_fl.apply(breach)
                err_p = pt - gp
                err_r = (brot * r_fl.inv()).as_rotvec()
                if np.linalg.norm(err_p) < 3e-4 and np.linalg.norm(err_r) < 3e-3:
                    break
                err = np.r_[err_p, 0.45 * err_r]
                jac = np.zeros((6, 7), dtype=float)
                eps = 1e-5
                for k in range(7):
                    qd[aj[k]] = float(q[k] + eps)
                    tfp = kin.fk(urdf_root, qd)
                    qd[aj[k]] = float(q[k])
                    p_flp = pr + rm @ tfp[flange][:3, 3]
                    r_flp = rr * Rotation.from_matrix(tfp[flange][:3, :3])
                    jac[:3, k] = ((p_flp + r_flp.apply(breach)) - gp) / eps
                    jac[3:, k] = 0.45 * (r_flp * r_fl.inv()).as_rotvec() / eps
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.025**2 * np.eye(6), err)
                pinv = jac.T @ np.linalg.inv(jac @ jac.T + 0.03**2 * np.eye(6))
                pref_e = 0.08 * (qp - q) * np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
                dq += (np.eye(7) - pinv @ jac) @ pref_e * np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
                q = np.clip(q + 0.7 * dq, lims[:, 0], lims[:, 1])

            qd = dict(base_qd)
            for j, v in zip(aj, q):
                qd[j] = float(v)
            for j, v in zip(hj, qh):
                qd[j] = float(v)
            tf = kin.fk(urdf_root, qd)
            min_ch = 1e9
            for ln, h in hulls.items():
                if not ln.startswith(f"{side}_") or ln not in tf:
                    continue
                pw = ((rm @ tf[ln][:3, :3]) @ h["verts"].T).T + (rm @ tf[ln][:3, 3] + pr)
                for _cn, cxy, rmat_inv, boxes in chair_obs:
                    for lo, hi in boxes:
                        min_ch = min(min_ch, brs._point_cloud_obb_distance(pw, cxy, rmat_inv, lo, hi) - h["pad_m"])
            assert min_ch >= 0.025, (
                f"{side} flanked stand_hold chair clr too tight at ({bx},{by},{yd}d): {min_ch * 1000:.1f}mm"
            )
