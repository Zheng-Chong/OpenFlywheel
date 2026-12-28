"""CPU unit tests for G1-D Sharpa Wave W01 SE 66D-state / 63D-action mobile wholebody pour-beans
(env_cfgs, 5-axis L0-L2 mobile layout generator, robot-frame alignment, Phase-0 mobile approach,
W01 SE proximal-weighted grasp closure, safety guards, and optimized plugin)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import (  # noqa: E402
    dexhand_policy,
    early_abort,
    export,
    pour_beans_mobile_layouts as mob_lay,
    pour_beans_plus_layouts as plus,
)
from scripts.datagen.plugins import g1d_pour_beans_plus_sharpa_wave as opt_plugin  # noqa: E402
from scripts.dexhands import pour_beans_sharpa as expert, x_anything_sharpa as xas  # noqa: E402
from scripts.g1d import scripted_demo as sd  # noqa: E402

W01_SE_CONTRACT = ROOT / "real2sim" / "robot" / "g1d_sharpa_wave_w01_se" / "model_contract.json"
SHARPA_POOL = ROOT / "real2sim" / "tasks" / "g1d_pour_beans_plus" / "cups.json"
SHARPA_GRASPS = ROOT / "real2sim" / "tasks" / "g1d_pour_beans_plus" / "grasps.json"
SHARPA_INSTR = ROOT / "real2sim" / "tasks" / "g1d_pour_beans_plus" / "instructions.json"


def _w01_se_limits(side: str = "left") -> np.ndarray:
    data = json.loads(W01_SE_CONTRACT.read_text(encoding="utf-8"))["hands"][side]
    lim = data["limits"]
    return np.array([[lim[j]["lower"], lim[j]["upper"]] for j in data["joints"]], dtype=float)


def _make_urdf_reach_stub(side: str, base_T: np.ndarray | None = None):
    urdf = ROOT / "real2sim" / "robot" / "g1d_sharpa_wave_w01_se" / "robot.urdf"
    jnames = [
        f"{side}_{j}_joint"
        for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    ]
    chain = sd.urdf_chain(str(urdf), f"{side}_hand_flange", jnames, {})

    class _ReachStub:
        def __init__(self):
            self.chain = chain
            self.base = np.eye(4, dtype=np.float64) if base_T is None else np.asarray(base_T, dtype=np.float64).copy()

        def fk(self, q, axes=None):
            t = np.eye(4, dtype=np.float64)
            for origin, axis, v in self.chain:
                t = t @ origin
                if axis is not None:
                    angle = float(q[v]) if isinstance(v, int) else float(v)
                    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                    m = np.eye(4, dtype=np.float64)
                    m[:3, :3] += math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
                    if axes is not None and isinstance(v, int):
                        axes.append((t[:3, 3].copy(), t[:3, :3] @ axis))
                    t = t @ m
            return t

    return _ReachStub()


def test_mobile_beans_env_cfgs_66d_63d_and_policy():
    if not (ROOT / "env_cfg/g1d_shenzhen_lab_sharpa_w01_se_beans_mobile_wb.yml").exists():
        pytest.skip("private scene mobile beans configs not included in public repo")
    robot_info = json.loads((ROOT / "env_cfg" / "robot" / "_robot_info.json").read_text(encoding="utf-8"))
    for env_name, cfg_name, expected_robot in (
        (
            "g1d_shenzhen_lab_sharpa_w01_se_beans_mobile_wb",
            "g1d_shenzhen_lab",
            "g1d_shenzhen_lab_sharpa_wave_w01_se",
        ),
        (
            "g1d_office_sharpa_w01_se_beans_mobile_wb",
            "g1d",
            "g1d_office_sharpa_wave_w01_se",
        ),
    ):
        cfg = yaml.safe_load((ROOT / "env_cfg" / f"{env_name}.yml").read_text(encoding="utf-8"))
        assert cfg["config_name"] == cfg_name
        assert cfg["config"]["sim"] == "g1d_beans_rigid_sim"
        assert cfg["config"]["robot"] == expected_robot
        assert cfg["config"]["camera"] == "g1d_dexhands_camera"
        assert cfg["observation"]["robot"]["body_states"] is True
        assert cfg["observation"]["robot"]["mobile_base_states"] is True
        assert cfg["observation"]["vision"]["cameras"] == ["cam_head", "cam_head_right"]

        info = robot_info[expected_robot]
        assert info == {"arm_dim": [7, 7], "ee_dim": [22, 22]}
        state_dim = sum(info["arm_dim"]) + sum(info["ee_dim"]) + sum(export.BODY_STATE_DIMS.values())
        action_dim = (
            sum(info["arm_dim"])
            + sum(info["ee_dim"])
            + sum(export.BODY_STATE_DIMS[k] for k in ("waist_joint_state", "lift_joint_state", "base_velocity"))
        )
        assert state_dim == 66
        assert action_dim == 63

        assert dexhand_policy.detect_hand(env_name) == "sharpa_wave"
        dec_opt = dexhand_policy.evaluate("g1d_pour_beans_plus", "g1d_pour_beans_plus_sharpa_wave", env_name)
        assert dec_opt.ok and dec_opt.status == "optimized" and not dec_opt.warnings
        dec_leg = dexhand_policy.evaluate("g1d_pour_beans_plus", "g1d_pour_beans_plus_sharpa", env_name)
        assert not dec_leg.ok and "g1d_pour_beans_plus_sharpa_wave" in dec_leg.error


def test_sharpa_cup_filter_bounds_and_diversity():
    pool = json.loads(SHARPA_POOL.read_text(encoding="utf-8"))
    grasps = json.loads(SHARPA_GRASPS.read_text(encoding="utf-8"))

    all_cups = mob_lay.SharpaCups(pool, grasps, sharpa_filter=False)
    filtered = mob_lay.SharpaCups(pool, grasps, sharpa_filter=True)
    assert len(all_cups.train) > len(filtered.train)
    assert len(filtered.train) >= 40  # retains rich multi-dozen diversity across cup families
    families = {filtered.all[c]["family"] for c in filtered.train}
    assert len(families) >= 10

    for cid in filtered.train:
        cup = filtered.all[cid]
        assert cup["cavity"].get("handle") is None
        _, r_grip, _, _, h = expert.cup_grip_params(cup["cavity"], 1.0)
        assert mob_lay.SHARPA_CUP_BOUNDS["height_m"][0] <= h <= mob_lay.SHARPA_CUP_BOUNDS["height_m"][1]
        assert mob_lay.SHARPA_CUP_BOUNDS["r_grip_m"][0] <= r_grip <= mob_lay.SHARPA_CUP_BOUNDS["r_grip_m"][1]
        assert max(cup["cavity"]["body"]["r"]) <= mob_lay.SHARPA_CUP_BOUNDS["max_body_r_m"]
        assert cup["mass"] <= mob_lay.SHARPA_CUP_BOUNDS["max_scaled_mass_kg"]

    # Extreme scaled cups (too narrow / too wide / too heavy) are rejected by fits()
    assert not filtered.fits("Real2Sim/Rigid/plastic_cup/00000", 0.50, target=True)
    assert not filtered.fits("Real2Sim/Rigid/plastic_cup/00000", 2.00, target=False)


def test_mobile_layout_generator_zero_l3_leak_and_bimanual_stop_zone(tmp_path):
    # Reject L3 levels & held-out scene
    with pytest.raises(ValueError, match="zero-L3-leak"):
        mob_lay.validate_l0_l2_levels({"spatial": 3, "visual": 2, "object": 2, "camera": 2, "language": 2})
    with pytest.raises(ValueError, match="zero-L3-leak"):
        mob_lay.parse_levels_arg("object=3")

    # Build minimal template assets & bean packs under tmp_path
    cup_tpl = {
        "category": "plastic_cup",
        "category_idx": 0,
        "label": "source_cup",
        "default_pos": [-0.12, -0.35, 0.78],
        "default_ori": [1.0, 0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "physics": {"mass": 0.03, "size": [0.072, 0.072, 0.095], "type": "rigid"},
        "visual": {},
    }
    fluid_tpl = {
        "category": "wuliangye",
        "category_idx": 0,
        "label": "beans",
        "default_pos": [-0.12, -0.35, 0.78],
        "default_ori": [1.0, 0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "physics": {},
        "visual": {},
    }
    for sc in mob_lay.TRAIN_SCENES:
        tpl_path = tmp_path / plus.TEMPLATE.format(scene=sc)
        tpl_path.parent.mkdir(parents=True, exist_ok=True)
        tpl = {
            "Room": {
                "default": "room",
                "default_pos": [0.0, -0.30, 0.0],
                "default_ori": [1.0, 0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "collision": False,
            },
            "Rigid": {"plastic_cup": [cup_tpl]},
            "Fluid": {"wuliangye": [fluid_tpl]},
        }
        tpl_path.write_text(json.dumps(tpl), encoding="utf-8")

    # Minimal bean pack npz for all bean kinds
    rng_np = np.random.default_rng(42)
    zs = np.linspace(0.010, 0.085, 600)
    ang = rng_np.uniform(0, 2 * np.pi, 600)
    rad = rng_np.uniform(0.0, 0.015, 600)
    pose = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), zs, np.ones(600), np.zeros((600, 3))])
    hull = np.array([[0.004, 0.003, 0.003], [-0.004, -0.003, -0.003]], dtype=np.float32)
    for kind in plus.BEANS:
        p_path = tmp_path / plus.BEAN_PACK.format(kind=kind)
        p_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p_path,
            pose=pose.astype(np.float32),
            scale=np.ones((600, 3), dtype=np.float32),
            hull=hull,
            volume=np.float32(1.2e-7),
            packing=np.float32(0.55),
        )

    pool = json.loads(SHARPA_POOL.read_text(encoding="utf-8"))
    grasps = json.loads(SHARPA_GRASPS.read_text(encoding="utf-8"))
    templates = json.loads(SHARPA_INSTR.read_text(encoding="utf-8"))
    cups = mob_lay.SharpaCups(pool, grasps, sharpa_filter=True)

    with pytest.raises(ValueError, match="Only training scenes"):
        mob_lay.MobilePourBeansGenerator(tmp_path, cups, templates, scenes=("g1d_lab",))

    gen = mob_lay.MobilePourBeansGenerator(tmp_path, cups, templates)
    pivot = np.array([plus.ROBOT_ROOT[0], plus.ROBOT_ROOT[1], 0.0], dtype=float)

    stops_x, stops_y, stops_yaw = [], [], []
    cup_ids_seen = set()
    for i in range(24):
        lv = {d: (2 if i >= 4 else (i % 3)) for d in mob_lay.DIMS}
        sc, lay, text = gen.layout(f"test-mob-{i}", lv, round_name="unit-test")
        assert sc in mob_lay.TRAIN_SCENES
        assert lay["Generalization"]["split"] == "train"
        assert all(0 <= v <= 2 for v in lay["Generalization"]["levels"].values())
        assert "zh" in text and "en" in text

        # Robot metadata & wholebody initial posture
        rob = lay["Robot"]
        assert len(rob["init_pos"]) == 3 and len(rob["init_rot"]) == 4
        assert abs(np.linalg.norm(rob["init_rot"]) - 1.0) < 1e-4
        assert set(rob["init_joint_pos"]) == {"LZ_mt_Joint", "LZ_it_Joint", "Yaw_Joint", "torso_Joint"}

        # Mobile base & exact rigid inverse verification
        mob = lay["Generalization"]["mobile_base"]
        sx, sy, syaw_deg = mob["start_desk"]
        tx, ty, tyaw_deg = mob["stop_desk"]
        sbx, sby, sbyaw = mob["stop_base"]
        assert -0.09 <= ty <= -0.02
        stops_x.append(tx)
        stops_y.append(ty)
        stops_yaw.append(tyaw_deg)
        assert rob["init_pos"][0] == pytest.approx(float(plus.ROBOT_ROOT[0]) + sx, abs=1e-4)
        assert rob["init_pos"][1] == pytest.approx(float(plus.ROBOT_ROOT[1]) + sy, abs=1e-4)

        # Source cup & Fluid stay identically transformed
        entries = {e["label"]: e for group in lay["Rigid"].values() for e in group}
        src_e, tgt_e = entries["source_cup"], entries["target_cup"]
        fluid_e = lay["Fluid"]["wuliangye"][0]
        np.testing.assert_allclose(fluid_e["default_pos"], src_e["default_pos"], atol=1e-5)
        np.testing.assert_allclose(fluid_e["default_ori"], src_e["default_ori"], atol=1e-5)
        cup_ids_seen.add(lay["Generalization"]["cups"]["source_cup"])
        cup_ids_seen.add(lay["Generalization"]["cups"]["target_cup"])

        # After driving to stop_base, one cup is strictly on robot left and the other strictly on robot right!
        base_world_xy = np.array([pivot[0] - sby, pivot[1] + sbx], dtype=float)
        src_loc = xas.world_to_robot_desk_xy(src_e["default_pos"][:2], base_world_xy, sbyaw, ref_root_y=pivot[1])
        tgt_loc = xas.world_to_robot_desk_xy(tgt_e["default_pos"][:2], base_world_xy, sbyaw, ref_root_y=pivot[1])
        xs_loc = sorted([float(src_loc[0]), float(tgt_loc[0])])
        assert xs_loc[0] <= -0.030, (i, xs_loc)
        assert xs_loc[1] >= 0.030, (i, xs_loc)

    # Confirm genuinely varied stop zone and diverse cups
    assert max(stops_x) - min(stops_x) > 0.05
    assert max(stops_y) - min(stops_y) > 0.03
    assert max(stops_yaw) - min(stops_yaw) > 5.0
    assert len(cup_ids_seen) >= 8


@pytest.mark.parametrize("base_yaw_deg", [-32.0, -12.0, 0.0, 15.0, 28.0])
@pytest.mark.parametrize("base_xy", [(0.0, -0.73), (0.18, -0.58), (-0.22, -0.82)])
def test_robot_frame_transforms_and_pour_standoff_non_zero_base(base_xy, base_yaw_deg):
    byaw = math.radians(base_yaw_deg)
    # Exact round-trip between world_to_robot_desk_xy and robot_desk_to_world_xy
    for local_pt in ([-0.14, -0.36], [0.16, -0.42], [0.015, expert.MEET_Y]):
        w_pt = expert.robot_desk_to_world_xy(local_pt, base_xy, byaw)
        back = xas.world_to_robot_desk_xy(w_pt, base_xy, byaw, ref_root_y=expert.DEFAULT_ROOT_Y)
        np.testing.assert_allclose(back, local_pt, atol=1e-9)

    # side_grasp_world rotates fingers, palm, thumb, and palm_in by base_yaw
    r_base = Rotation.from_euler("z", byaw)
    for out in (-1.0, 1.0):
        rot_w, reach, palm_in = expert.side_grasp_world(out, 0.038, byaw)
        mirror = np.array([1.0, -1.0, 1.0]) if out > 0 else np.ones(3)
        np.testing.assert_allclose(rot_w.apply(expert.FINGERS * mirror), r_base.apply([0.0, 1.0, 0.0]), atol=1e-6)
        np.testing.assert_allclose(rot_w.apply(expert.PALM * mirror), r_base.apply([-out, 0.0, 0.0]), atol=1e-6)
        np.testing.assert_allclose(rot_w.apply(expert.THUMB * mirror), [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(palm_in, r_base.apply([-out, 0.0, 0.0]), atol=1e-6)
        assert reach[0] == pytest.approx(0.025 + 0.038 + expert.PALM_CLEAR, abs=1e-6)

        # pour_arc_lip_target standoff & glide in rotated base frame
        side = out
        s_hand_pour = Rotation.from_euler("z", out * expert.POUR_INWARD_YAW) * rot_w
        roll_axis = s_hand_pour.apply(expert.FINGERS)
        pour_dir = -side * np.cross(roll_axis, np.array([0.0, 0.0, 1.0]))
        pour_dir /= np.linalg.norm(pour_dir)
        mouth_xy = expert.robot_desk_to_world_xy([-side * expert.MEET_X, expert.MEET_Y], base_xy, byaw)
        mouth_z = 0.92
        tgt_r_rim, src_r_max, tgt_r_mouth = 0.038, 0.038, 0.034
        corners_c = expert.cylinder_envelope([0.0, 0.0, 0.0], src_r_max, 0.055)
        lip_c = np.array([src_r_max, 0.0, 0.055])

        # At theta=0: gently stood off along -pour_dir AND entire source cup cylinder strictly >= BODY_CLEAR above rim
        lip0 = expert.pour_arc_lip_target(
            0.0,
            mouth_xy,
            mouth_z,
            side,
            pour_dir,
            Rotation.identity(),
            corners_c,
            lip_c,
            tgt_r_rim,
            src_r_max,
            tgt_r_mouth,
            base_yaw=byaw,
        )
        dist0 = float(np.linalg.norm(lip0[:2] - mouth_xy))
        assert dist0 == pytest.approx(expert.LATERAL_STANDOFF_XY, abs=1e-6)
        assert lip0[2] >= mouth_z + expert.BODY_CLEAR + 0.11 - 1e-6  # entire 11 cm cup bottom clears target rim

        # At theta=60 deg: lip glides cleanly over target mouth center (within 8 mm pullback) and clears rim
        theta_pour = math.radians(60.0)
        rot_p = Rotation.from_rotvec(-side * theta_pour * roll_axis)
        lip_p = expert.pour_arc_lip_target(
            theta_pour,
            mouth_xy,
            mouth_z,
            side,
            pour_dir,
            rot_p,
            corners_c,
            lip_c,
            tgt_r_rim,
            src_r_max,
            tgt_r_mouth,
            base_yaw=byaw,
        )
        assert float(np.linalg.norm(lip_p[:2] - mouth_xy)) <= 0.0085
        assert lip_p[2] >= mouth_z + expert.LIP_CLEAR - 1e-6

        # On return with extra_z=RETURN_LIFT: stays strictly elevated & backs out laterally
        lip_ret = expert.pour_arc_lip_target(
            0.0,
            mouth_xy,
            mouth_z,
            side,
            pour_dir,
            Rotation.identity(),
            corners_c,
            lip_c,
            tgt_r_rim,
            src_r_max,
            tgt_r_mouth,
            extra_z=expert.RETURN_LIFT,
            base_yaw=byaw,
        )
        assert lip_ret[2] >= lip0[2] + expert.RETURN_LIFT - 1e-6


@pytest.mark.parametrize("base_yaw_deg", [-20.0, 0.0, 20.0])
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_phase4_pour_trajectory_smooth_zero_touching_and_lip_aiming(base_yaw_deg, side):
    """Regression guard for probe-44149: verify smooth src_z (no Z jump), zero cup-to-cup touching across 0..120 deg
    (both left->right and right->left pouring at non-zero base_yaw), and accurate lip aiming over tgt_mouth_xy."""
    from scripts.objects import cup_profile

    pool = json.loads(SHARPA_POOL.read_text(encoding="utf-8"))["cups"]
    cup_ids = (
        "Real2Sim/Rigid/plastic_cup/00000",  # 9.5 cm twin
        "Real2Sim/Rigid/wide_cup/00001",  # 7.2 cm short wide
        "Real2Sim/Rigid/tapered_cup/00005",  # 10.0 cm tapered
        "Real2Sim/Rigid/tumbler/00000",  # 17.4 cm tall
    )
    byaw = math.radians(base_yaw_deg)
    base_xy = np.array([0.12, -0.62], dtype=float)
    mouth_xy = expert.robot_desk_to_world_xy([-side * expert.MEET_X, expert.MEET_Y_OPT], base_xy, byaw)
    tgt_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    for s_id in cup_ids:
        s_cav = pool[s_id]["cavity"]
        s_h = float(s_cav["top"]) - float(s_cav["bottom"])
        b_r = float(max(s_cav["body"]["r"]))
        s_centre = np.r_[np.asarray(s_cav["axis"], float), 0.5 * (float(s_cav["bottom"]) + float(s_cav["top"]))]
        corners_c = expert.cylinder_envelope(s_centre, b_r, 0.5 * s_h, n_z=5)

        rot_w, _, _ = expert.side_grasp_world(side, b_r, byaw)
        s_hand_pour = Rotation.from_euler("z", side * expert.POUR_INWARD_YAW_OPT) * rot_w
        s_rot_pour = Rotation.from_euler("z", side * expert.POUR_INWARD_YAW_OPT) * Rotation.from_euler("z", byaw)
        roll_axis = s_hand_pour.apply(expert.FINGERS)
        roll_axis /= np.linalg.norm(roll_axis)
        pour_dir = -side * np.cross(roll_axis, np.array([0.0, 0.0, 1.0]))
        pour_dir /= np.linalg.norm(pour_dir)
        toward_local = s_rot_pour.inv().apply(pour_dir)[:2]
        toward_local /= np.linalg.norm(toward_local)
        lip_xy_c = np.asarray(s_cav["axis"], float) + float(s_cav["body"]["r"][-1]) * toward_local
        lip_c = np.r_[lip_xy_c, float(s_cav["top"])]

        for t_id in cup_ids:
            t_cav = pool[t_id]["cavity"]
            tgt_pos = np.array([mouth_xy[0], mouth_xy[1], 0.94], dtype=float)
            mouth_z = float(tgt_pos[2]) + float(t_cav["top"])
            t_r_rim = float(t_cav["body"]["r"][-1])
            t_r_mouth = float(t_cav["r"][-1])

            prev_src_z = None
            prev_lip_z = None
            for deg in range(0, 121, 2):
                th = math.radians(deg)
                tilt = Rotation.from_rotvec(-side * th * roll_axis)
                rot = tilt * s_rot_pour
                lip = expert.pour_arc_lip_target(
                    th, mouth_xy, mouth_z, side, pour_dir, rot, corners_c, lip_c, t_r_rim, b_r, t_r_mouth, base_yaw=byaw
                )
                src_pos = lip - rot.apply(lip_c)
                src_quat = np.roll(rot.as_quat(), 1)
                # 1. Strictly zero cup-to-cup contact across entire 0..120 deg pour sweep
                assert not cup_profile.touching((src_pos, src_quat), s_cav, (tgt_pos, tgt_quat), t_cav, 1.0, 1.0), (
                    f"touched at deg={deg} s={s_id} t={t_id} side={side} yaw={base_yaw_deg}"
                )
                # 2. Smooth vertical trajectory (no discontinuous +8cm/-8cm jump) & monotonically non-increasing lip_z
                if prev_src_z is not None:
                    assert abs(src_pos[2] - prev_src_z) < 0.006, f"Z jump at deg={deg}: {src_pos[2] - prev_src_z:+.4f}m"
                if prev_lip_z is not None:
                    assert lip[2] <= prev_lip_z + 1e-4, f"lip_z jumped upward at deg={deg}: {lip[2] - prev_lip_z:+.4f}m"
                prev_src_z = float(src_pos[2])
                prev_lip_z = float(lip[2])
                # 3. Centered lip aiming during active pour (deg >= 40) & tight drop height (deg >= 85)
                if deg >= 40:
                    assert float(np.linalg.norm(lip[:2] - mouth_xy)) <= 0.0085
                if deg >= 85:
                    assert expert.LIP_CLEAR - 1e-5 <= (lip[2] - mouth_z) <= 0.065

            # 4. Return stroke with RETURN_LIFT also has zero cup-to-cup contact
            for deg in (90, 60, 30, 0):
                th = math.radians(deg)
                tilt = Rotation.from_rotvec(-side * th * roll_axis)
                rot = tilt * s_rot_pour
                lip = expert.pour_arc_lip_target(
                    th,
                    mouth_xy,
                    mouth_z,
                    side,
                    pour_dir,
                    rot,
                    corners_c,
                    lip_c,
                    t_r_rim,
                    b_r,
                    t_r_mouth,
                    extra_z=expert.RETURN_LIFT,
                    base_yaw=byaw,
                )
                src_pos = lip - rot.apply(lip_c)
                src_quat = np.roll(rot.as_quat(), 1)
                assert not cup_profile.touching((src_pos, src_quat), s_cav, (tgt_pos, tgt_quat), t_cav, 1.0, 1.0)


def test_w01_se_proximal_weighted_grasp_and_release_poses():
    closed_w, src_hold_w, tgt_hold_w = expert.select_grasp_extras(is_w01_se=True, expert_mode="optimized")
    closed_b, src_hold_b, tgt_hold_b = expert.select_grasp_extras(is_w01_se=True, expert_mode="baseline")
    assert src_hold_w["extra_mcp"] > src_hold_b["extra_mcp"]
    assert src_hold_w["extra_thumb"] > src_hold_b["extra_thumb"]
    assert tgt_hold_w["extra_mcp"] > tgt_hold_b["extra_mcp"]
    assert tgt_hold_w["extra_thumb"] > tgt_hold_b["extra_thumb"]

    for side in ("left", "right"):
        lim = _w01_se_limits(side)
        for radius in (0.026, 0.032, 0.040, 0.046):
            pre = expert.adapted_preshape_pose(radius, lim)
            rel = expert.adapted_preshape_pose(radius + expert.RELEASE_RADIUS_PAD, lim)
            c_w = expert.adapted_closed_pose(radius, lim, **closed_w)
            s_w = expert.adapted_closed_pose(radius, lim, **src_hold_w)
            t_w = expert.adapted_closed_pose(radius, lim, **tgt_hold_w)
            s_b = expert.adapted_closed_pose(radius, lim, **src_hold_b)
            for p in (pre, rel, c_w, s_w, t_w):
                assert p.shape == (22,)
                assert np.all(p >= lim[:, 0]) and np.all(p <= lim[:, 1])
            # Stronger proximal MCP_FE (idx 5) & thumb CMC_FE (idx 0) on W01 SE than baseline
            assert s_w[5] > s_b[5]
            assert s_w[0] >= s_b[0]
            # Release C-shape is strictly wider (less curled) than preshape
            assert rel[0] < pre[0] and rel[5] < pre[5]


def test_wholebody_limiter_63d_mobile_vs_61d_fixed():
    lim_l = _w01_se_limits("left")
    lim_r = _w01_se_limits("right")
    arm_l = SimpleNamespace(arm_key="left_arm_joint_state", grip_key="left_ee_joint_state", hand_limits=lim_l)
    arm_r = SimpleNamespace(arm_key="right_arm_joint_state", grip_key="right_ee_joint_state", hand_limits=lim_r)
    arm_limits = {
        "left_arm_joint_state": np.tile([-2.0, 2.0], (7, 1)),
        "right_arm_joint_state": np.tile([-2.0, 2.0], (7, 1)),
    }
    init_q = {"left_arm_joint_state": np.zeros(7), "right_arm_joint_state": np.zeros(7)}
    init_h = {"left_ee_joint_state": np.zeros(22), "right_ee_joint_state": np.zeros(22)}

    lim_61 = expert.WholeBodyLimiter(
        [arm_l, arm_r], init_q, init_h, [0.0, 0.0], [0.05], arm_limits, emit_base_velocity=False
    )
    out_61 = list(lim_61.step({"waist_joint_state": [0.0, 0.05]}))
    assert all("base_velocity" not in cmd for cmd in out_61)

    lim_63 = expert.WholeBodyLimiter(
        [arm_l, arm_r], init_q, init_h, [0.0, 0.0], [0.05], arm_limits, emit_base_velocity=True
    )
    out_drive = list(lim_63.step({"waist_joint_state": [0.0, 0.0]}, base_vel=(0.25, -0.15)))
    assert all(cmd["base_velocity"] == [0.25, -0.15] for cmd in out_drive)
    out_manip = list(lim_63.step({"left_arm_joint_state": np.full(7, 0.1)}))
    assert all(cmd["base_velocity"] == [0.0, 0.0] for cmd in out_manip)


def test_safety_guards_leveler_desk_clamp_and_arm_checks():
    # ContinuousVesselLeveler cancels tilt with zero yaw drift and bounded trim
    ref = Rotation.from_euler("z", 25.0, degrees=True)
    lvl = expert.ContinuousVesselLeveler(ref, max_trim_deg=14.0, alpha=0.30)
    tilted = Rotation.from_euler("xy", [18.0, -12.0], degrees=True)
    for _ in range(15):
        r_cmd = lvl.target_rotation(tilted)
    assert abs(lvl.rv_trim[2]) < 1e-12
    assert np.linalg.norm(lvl.rv_trim) <= math.radians(14.0) + 1e-9
    assert isinstance(r_cmd, Rotation)

    # Desk-clearance clamp backs off aggressive pitch on high desk
    wg, lg, wp, lp, clamped = expert.clamp_pour_posture_for_desk_clearance(
        np.array([0.0, 0.65]),
        np.array([0.002]),
        np.array([0.0, 0.16]),
        np.array([0.12]),
        base_xy=np.array([0.0, -0.73]),
        base_yaw=0.0,
        table_z=0.90,
        desk_front_fwd_m=0.15,
    )
    assert clamped is True
    assert wg[1] < 0.65 or lg[0] > 0.002
    assert wp[1] <= wg[1] and lp[0] >= lg[0] + expert.LIFT_UP - 1e-6

    # Arm-torso & arm-environment guard on real G1-D W01 SE URDF
    base_T = np.eye(4, dtype=np.float64)
    base_T[:3, :3] = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    base_T[:3, 3] = [0.0, -0.68, 0.85]
    reach_l = _make_urdf_reach_stub("left", base_T)
    ok_good, _ = expert._check_arm_safety(
        reach_l, np.array([-0.40, 0.15, 0.10, -0.70, 0.0, 0.0, 0.0]), "left", 0.72, []
    )
    assert ok_good
    ok_clash, reason_clash = expert._check_arm_safety(
        reach_l, np.array([-0.30, -0.35, -0.70, -0.90, 0.0, 0.0, 0.0]), "left", 0.72, []
    )
    assert not ok_clash and ("self_collision" in reason_clash or "cross_body" in reason_clash)
    ok_tbl, reason_tbl = expert._check_arm_safety(
        reach_l, np.array([-0.40, 0.15, 0.10, -0.70, 0.0, 0.0, 0.0]), "left", 0.92, []
    )
    assert not ok_tbl and "table" in reason_tbl


def test_phase0_mobile_approach_emits_63d_and_records_telemetry(monkeypatch):
    """Run sharpa_pour_actions through Phase -1 mobile approach on a synthetic mobile W01 SE env."""
    from env.robot_manager.robot_class.g1d_sysid import G1D_BODY_SYSID, AxisResponseSim

    lim_l = _w01_se_limits("left")
    lim_r = _w01_se_limits("right")

    class _FakeArmStub:
        def __init__(self, env, robot, reach=None):
            self.env = env
            self.robot = robot
            self.arm_key = f"{robot.arm_name}_joint_state"
            self.grip_key = f"{robot.gripper_name}_joint_state"
            self.REACH = np.zeros(3) if reach is None else np.asarray(reach, dtype=float)
            self.hand_limits = robot.hand_limits()
            self.cols = list(range(7))
            self.origin = np.zeros(3)
            self.key = SimpleNamespace(
                body_names=["base"],
                data=SimpleNamespace(soft_joint_pos_limits=np.tile([-2.0, 2.0], (1, 7, 1))),
            )

        def q(self):
            return self.env.arm_q[self.arm_key].copy()

        def pose(self):
            return self.env.ee_pos[self.arm_key].copy(), Rotation.identity()

        def grasp_point(self):
            return self.env.ee_pos[self.arm_key].copy()

        def ik(self, pos, rot, smooth=True):
            return self.q()

    monkeypatch.setattr(expert.sd, "Arm", _FakeArmStub)
    monkeypatch.setattr(expert, "HandArm", _FakeArmStub)

    cavity = {
        "axis": [0.0, 0.0],
        "bottom": -0.05,
        "top": 0.05,
        "z": [-0.045, 0.045],
        "r": [0.030, 0.035],
        "body": {"z": [-0.05, 0.05], "r": [0.033, 0.037]},
    }
    rb_l = SimpleNamespace(
        type="target",
        robot_name="g1d_sharpa_wave_w01_se",
        arm_name="left_arm",
        gripper_name="left_ee",
        mobile=True,
        default_root_pos=[0.0, -0.73, 0.1115],
        body_dims={"waist_joint_state": 2, "lift_joint_state": 1, "base_velocity": 2},
        hand_limits=lambda: lim_l,
    )
    rb_r = SimpleNamespace(
        type="target",
        robot_name="g1d_sharpa_wave_w01_se",
        arm_name="right_arm",
        gripper_name="right_ee",
        mobile=True,
        default_root_pos=[0.0, -0.73, 0.1115],
        body_dims={},
        hand_limits=lambda: lim_r,
    )

    stop_base = [0.45, -0.10, math.radians(10.0)]
    base_world_at_stop = np.array([0.0 - stop_base[1], -0.73 + stop_base[0]], dtype=float)
    src_xy = expert.robot_desk_to_world_xy([-0.14, -0.35], base_world_at_stop, stop_base[2])
    tgt_xy = expert.robot_desk_to_world_xy([0.14, -0.35], base_world_at_stop, stop_base[2])
    cup_poses = {
        "source_cup": (np.array([src_xy[0], src_xy[1], 0.80]), np.array([1.0, 0.0, 0.0, 0.0])),
        "target_cup": (np.array([tgt_xy[0], tgt_xy[1], 0.80]), np.array([1.0, 0.0, 0.0, 0.0])),
    }
    beans_pts = np.tile(np.array([src_xy[0], src_xy[1], 0.79]), (10, 1))
    fluid_obj = SimpleNamespace(
        init_pos=np.zeros(3),
        init_ori=np.array([1.0, 0.0, 0.0, 0.0]),
        get_particle_positions=lambda: [beans_pts],
    )
    cup_obj = SimpleNamespace(scale=(1.0, 1.0, 1.0), instance_config={"cavity": cavity})

    class _FakeEnv:
        def __init__(self):
            self.base_pose = np.zeros(3, dtype=float)
            self.base_vel = np.zeros(2, dtype=float)
            self.waist = np.array([0.0, 0.08], dtype=float)
            self.lift = np.array([0.03], dtype=float)
            self.lin = AxisResponseSim(G1D_BODY_SYSID.linear)
            self.ang = AxisResponseSim(G1D_BODY_SYSID.angular)
            self.arm_q = {
                "left_arm_joint_state": np.array([0.80, 0.65, 0.70, -0.30, 0.0, 0.0, 0.0]),
                "right_arm_joint_state": np.array([0.80, -0.65, -0.70, -0.30, 0.0, 0.0, 0.0]),
            }
            self.ee_pos = {
                "left_arm_joint_state": np.array([src_xy[0], src_xy[1], 0.85]),
                "right_arm_joint_state": np.array([tgt_xy[0], tgt_xy[1], 0.85]),
            }
            self.robot_manager = SimpleNamespace(
                robot_list=[rb_l, rb_r],
                process_name=lambda n: f"{n}_joint_state",
                get_body_state=lambda rb, env_idx_list=None: {
                    0: {
                        "waist_joint_state": self.waist.tolist(),
                        "lift_joint_state": self.lift.tolist(),
                        "base_velocity": self.base_vel.tolist(),
                        "base_pose": self.base_pose.tolist(),
                    }
                },
            )
            self.obs_manager = SimpleNamespace(robot_cfg={"body_states": True, "mobile_base_states": True})
            self.scene_manager = SimpleNamespace(
                env_origins=np.zeros((1, 3)),
                layout_manager=SimpleNamespace(
                    saved_layouts=[
                        {
                            "Room": {"table_height": 0.75, "default_ori": [1.0, 0.0, 0.0, 0.0]},
                            "Generalization": {"mobile_base": {"stop_base": stop_base}},
                        }
                    ],
                    get_instance_name=lambda idx, label: label,
                    get_scene_object=lambda idx, name: fluid_obj if name == "beans" else cup_obj,
                    get_instance_pose=lambda idx, label: cup_poses[label],
                    get_labels_by_prefix=lambda idx, pref: [],
                ),
            )

        def step_cmd(self, cmd):
            vx_c, vw_c = cmd["base_velocity"]
            dt = 1.0 / 30.0
            vx = self.lin.step(vx_c, dt)
            vw = self.ang.step(vw_c, dt)
            ym = self.base_pose[2] + 0.5 * vw * dt
            self.base_pose[0] += vx * math.cos(ym) * dt
            self.base_pose[1] += vx * math.sin(ym) * dt
            self.base_pose[2] += vw * dt
            self.base_vel = np.array([vx, vw], dtype=float)
            self.waist = np.asarray(cmd["waist_joint_state"], dtype=float)
            self.lift = np.asarray(cmd["lift_joint_state"], dtype=float)
            self.arm_q["left_arm_joint_state"] = np.asarray(cmd["left_arm_joint_state"], dtype=float)
            self.arm_q["right_arm_joint_state"] = np.asarray(cmd["right_arm_joint_state"], dtype=float)

    env = _FakeEnv()
    state = {}
    actions = []
    for cmd in expert.sharpa_pour_actions(env, state=state, expert_mode="optimized"):
        assert "base_velocity" in cmd and len(cmd["base_velocity"]) == 2
        assert len(cmd["left_ee_joint_state"]) == 22 and len(cmd["right_ee_joint_state"]) == 22
        env.step_cmd(cmd)
        actions.append(cmd)
        # Stop after Phase 2 lift abort (cups stay fixed on table in stub -> triggers clean lift abort!)
        if len(actions) > 1500:
            break

    assert "mobile_approach" in state
    assert state["mobile_approach"]["pos_err_m"] < 0.035
    assert state["mobile_approach"]["yaw_err_deg"] < 3.0
    assert state["hand_name"] == "sharpa_wave_w01_se"
    assert state["source_arm_key"] == "left_arm_joint_state"
    assert state["target_arm_key"] == "right_arm_joint_state"
    # Non-zero base velocity during Phase -1 drive, strictly [0, 0] after approach finishes
    n_drive = state["mobile_approach"]["steps"]
    assert any(abs(a["base_velocity"][0]) > 0.05 for a in actions[:n_drive])
    assert all(a["base_velocity"] == [0.0, 0.0] for a in actions[n_drive + 6 :])
    assert any(o["stage"] == "mobile_approach" and o["ok"] for o in state["stage_outcomes"])


def test_optimized_plugin_contract_and_audit():
    assert opt_plugin.__name__ in early_abort.PLUS
    assert opt_plugin.ACCEPTANCE == "sharpa_plus_v1"
    assert opt_plugin.STEP_LIM >= 2500
    assert opt_plugin.IN_B == pytest.approx(0.95)
    assert opt_plugin.RECORD_TO_END is True

    cavity = {
        "axis": [0.0, 0.0],
        "bottom": 0.0,
        "top": 0.10,
        "z": [0.01, 0.095],
        "r": [0.035, 0.040],
        "body": {"z": [0.0, 0.10], "r": [0.038, 0.042]},
    }
    frames = 40
    n_beans = 20
    pose_a = np.array([-0.15, -0.35, 0.75, 1.0, 0.0, 0.0, 0.0])
    pose_b = np.array([0.15, -0.35, 0.75, 1.0, 0.0, 0.0, 0.0])
    privileged = dict(
        initial_particles=np.tile(np.array([-0.15, -0.35, 0.79]), (n_beans, 1)).astype(np.float32),
        particles=np.tile(np.array([0.15, -0.35, 0.79]), (frames, n_beans, 1)).astype(np.float32),
        cup_poses=np.tile(np.stack([pose_a, pose_b]), (frames, 1, 1)).astype(np.float32),
        distractor_poses=np.zeros((frames, 0, 7), dtype=np.float32),
        distractor_poses_start=np.zeros((0, 7), dtype=np.float32),
        hand_openness=np.full((frames, 2), 0.96, dtype=np.float32),
    )
    quality = dict(
        frames=frames,
        initial_counts=dict(total=n_beans, source=n_beans, target=0, outside=0),
        cups={"source_cup": {"cavity": cavity, "scale": 1.0}, "target_cup": {"cavity": cavity, "scale": 1.0}},
        start_z=[0.75, 0.75],
    )
    metrics = opt_plugin.audit(privileged, quality)
    assert metrics["in_target_share"] == 1.0
    assert metrics["min_tail_hand_openness"] >= 0.9

    # Closed hand in tail fails strict audit
    with pytest.raises(AssertionError):
        opt_plugin.audit(dict(privileged, hand_openness=np.full((frames, 2), 0.25, dtype=np.float32)), quality)
