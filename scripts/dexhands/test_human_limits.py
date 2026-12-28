"""Unit and integration tests for ``scripts/dexhands/human_limits.py``."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.dexhands import (
    arm_kin,
    human_limits as hl,
    pour_beans_sharpa as pbs,
    x_anything_wuji as xaw,
)

ROOT = Path(__file__).resolve().parents[2]
WUJI_GLOVE_URDF = ROOT / "real2sim/robot/g1d_wuji_hand2_1_with_glove/robot.urdf"


def test_profile_resolution_and_env_override(monkeypatch):
    monkeypatch.delenv(hl.ENV_VAR, raising=False)
    assert hl.active_profile() == hl.PROFILE_ANATOMICAL
    monkeypatch.setenv(hl.ENV_VAR, "hardware")
    assert hl.active_profile() == hl.PROFILE_HARDWARE
    assert hl.human_arm_limits("left") is None
    assert hl.human_hand_limits("wuji") is None
    monkeypatch.setenv(hl.ENV_VAR, "comfort")
    assert hl.active_profile() == hl.PROFILE_COMFORT
    assert hl.active_profile("anatomical") == hl.PROFILE_ANATOMICAL
    with pytest.raises(ValueError):
        hl.active_profile("invalid_profile_xyz")


def test_arm_limits_symmetry_and_subset_of_urdf(monkeypatch):
    monkeypatch.delenv(hl.ENV_VAR, raising=False)
    l_anat = hl.human_arm_limits("left", profile="anatomical")
    r_anat = hl.human_arm_limits("right", profile="anatomical")
    l_comf = hl.human_arm_limits("left", profile="comfort")
    assert l_anat.shape == (7, 2)
    assert r_anat.shape == (7, 2)
    assert np.all(l_anat[:, 0] < l_anat[:, 1])
    assert np.all(l_comf[:, 0] >= l_anat[:, 0] - 1e-12)
    assert np.all(l_comf[:, 1] <= l_anat[:, 1] + 1e-12)

    # Mirrored joints: shoulder_roll (1), shoulder_yaw (2), wrist_roll (4), wrist_yaw (6)
    for idx in (1, 2, 4, 6):
        assert np.allclose(r_anat[idx], [-l_anat[idx, 1], -l_anat[idx, 0]])
    # Unmirrored joints: shoulder_pitch (0), elbow (3), wrist_pitch (5)
    for idx in (0, 3, 5):
        assert np.allclose(r_anat[idx], l_anat[idx])

    # Strictly inside G1-D URDF hardware limits and zero backward elbow hyperextension
    for side in ("l", "r"):
        ch_hw = arm_kin.Chain(f"{side}_mount", "torso_link", WUJI_GLOVE_URDF, human_profile="hardware")
        ch_hu = arm_kin.Chain(f"{side}_mount", "torso_link", WUJI_GLOVE_URDF, human_profile="anatomical")
        assert np.all(ch_hu.limits[:, 0] >= ch_hw.limits[:, 0] - 1e-9)
        assert np.all(ch_hu.limits[:, 1] <= ch_hw.limits[:, 1] + 1e-9)
        # Elbow upper bound must stay strictly below straight-arm angle (~1.434 rad)
        elbow_idx = ch_hu.names.index(f"{'left' if side == 'l' else 'right'}_elbow_joint")
        assert ch_hu.limits[elbow_idx, 1] < 1.40
        assert ch_hw.limits[elbow_idx, 1] > 2.00  # raw URDF allows +120 deg backward bend
        # Wrist pitch (radial/ulnar deviation) must be dramatically tighter than +-92.5 deg
        wp_idx = ch_hu.names.index(f"{'left' if side == 'l' else 'right'}_wrist_pitch_joint")
        assert ch_hu.limits[wp_idx, 0] >= -math.radians(26.0)
        assert ch_hu.limits[wp_idx, 1] <= math.radians(41.0)


def test_wuji_hand_limits_eliminate_backward_hyperextension(monkeypatch):
    monkeypatch.delenv(hl.ENV_VAR, raising=False)
    hw_lim = xaw.default_wuji_limits("left")
    # Raw hardware allows -60 deg backward bend on PIP/DIP/MCP/thumb
    assert hw_lim[6, 0] < -1.0  # index_pip hardware lower = -1.047 rad
    assert hw_lim[0, 0] < -1.1  # thumb_cmc_flex hardware lower = -1.187 rad

    extreme_backward = np.full(20, -1.5, dtype=np.float64)
    clipped = xaw.clip_wuji_hand(extreme_backward, hw_lim)
    # Zero backward hyperextension on thumb flex/mcp/ip and all 4 fingers mcp_flex/pip/dip
    for idx in (0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19):
        assert clipped[idx] >= 0.0 - 1e-12
    # Thumb abduction capped at -48 deg so thumb-to-index angle stays <= 90 deg perpendicular
    assert clipped[1] >= math.radians(-48.0) - 1e-9

    # Geometric FK check: at human thumb_cmc_abd lower bound, thumb-to-index angle <= 90 deg
    import xml.etree.ElementTree as ET

    from scripts.dexhands import kinematics as dex_kin

    comp = dex_kin.compile_urdf(ET.parse(WUJI_GLOVE_URDF).getroot())
    tf = comp.fk({"l_thumb_cmc_flex": 0.0, "l_thumb_cmc_abd": float(clipped[1]), "l_thumb_mcp": 0.0, "l_thumb_ip": 0.0})
    r_m = tf["l_mount"][:3, :3]
    vt = r_m.T @ (tf["l_thumb_tip"][:3, 3] - tf["l_thumb_proximal_abd"][:3, 3])
    vi = r_m.T @ (tf["l_index_finger_tip"][:3, 3] - tf["l_index_finger_proximal_abd"][:3, 3])
    ang_deg = math.degrees(math.acos(float(np.clip(np.dot(vt, vi) / (np.linalg.norm(vt) * np.linalg.norm(vi)), -1, 1))))
    assert ang_deg <= 90.0, f"Thumb-index angle {ang_deg:.1f} deg exceeds 90 deg perpendicular"

    # Hardware profile bypass restores raw URDF bounds
    monkeypatch.setenv(hl.ENV_VAR, "hardware")
    clipped_hw = xaw.clip_wuji_hand(extreme_backward, hw_lim)
    assert np.allclose(clipped_hw, hw_lim[:, 0])


def test_wholebody_limiter_and_clip_hand_enforce_human_limits(monkeypatch):
    monkeypatch.delenv(hl.ENV_VAR, raising=False)
    hw_arm = np.array(
        [
            [-3.089, 2.670],
            [-1.588, 2.252],
            [-2.618, 2.618],
            [-1.047, 2.094],
            [-1.972, 1.972],
            [-1.614, 1.614],
            [-1.614, 1.614],
        ],
        dtype=np.float64,
    )
    hw_wuji = xaw.default_wuji_limits("left")
    arm = SimpleNamespace(
        arm_key="left_arm_joint_state",
        grip_key="left_ee_joint_state",
        hand_limits=hw_wuji,
        key=None,
        cols=None,
    )
    limiter = pbs.WholeBodyLimiter(
        [arm],
        {"left_arm_joint_state": np.zeros(7)},
        {"left_ee_joint_state": np.zeros(20)},
        np.zeros(2),
        np.zeros(1),
        {"left_arm_joint_state": hw_arm},
    )
    # Command hyperextended elbow (+2.0 rad), broken wrist_pitch (+1.5 rad), and backward-bent fingers (-1.0 rad)
    bad_cmd = {
        "left_arm_joint_state": np.array([0.0, -1.2, 2.5, 2.0, 1.9, 1.5, 1.5]),
        "left_ee_joint_state": np.full(20, -1.0),
        "waist_joint_state": [0.0, 0.0],
        "lift_joint_state": [0.0],
    }
    steps = list(limiter.step(bad_cmd))
    q_final = np.asarray(steps[-1]["left_arm_joint_state"])
    h_final = np.asarray(steps[-1]["left_ee_joint_state"])
    assert q_final[3] <= math.radians(78.0) + 1e-6  # elbow never hyperextends
    assert q_final[5] <= math.radians(40.0) + 1e-6  # wrist_pitch never snaps sideways
    assert q_final[1] >= math.radians(8.0) - 1e-6  # shoulder_roll stays >= +8 deg outward (zero torso rub)
    assert hl.arm_torso_clearance(q_final, "left") >= hl.DEFAULT_TORSO_CLEARANCE_M - 1e-3
    assert h_final[6] >= 0.0  # index_pip never bends backwards
    assert h_final[7] >= 0.0  # index_dip never bends backwards


def test_affordance_kinematics_clip_qpos_enforces_human_limits(monkeypatch):
    monkeypatch.delenv(hl.ENV_VAR, raising=False)
    from scripts.objects import affordance_dexhand as ad

    kin = ad.get_dexhand_kinematics("wuji_hand2_1")
    extreme = np.full(20, -1.5, dtype=np.float64)
    clipped = kin.clip_qpos(extreme, side="left", enforce_mcp_aa=True)
    for idx in (0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19):
        assert clipped[idx] >= 0.0 - 1e-12
    assert np.all(clipped >= kin.lower["left"] - 1e-9)
    assert np.all(clipped <= kin.upper["left"] + 1e-9)


def test_dip_pip_coupling():
    q = np.zeros(20, dtype=np.float64)
    q[6] = 0.2  # index_pip slightly bent
    q[7] = 1.2  # index_dip hooked unnaturally
    coupled = hl.apply_dip_pip_coupling(q, hand_type="wuji")
    assert coupled[7] <= 0.68 * 0.2 + 0.25 + 1e-9
    assert coupled[7] >= 0.0


def test_wuji_mcp_abd_prevents_inter_finger_collision():
    import xml.etree.ElementTree as ET

    from scripts.dexhands import kinematics as dex_kin

    comp = dex_kin.compile_urdf(ET.parse(WUJI_GLOVE_URDF).getroot())
    lim = hl.WUJI_LIMITS_ANATOMICAL
    # Adversarial neighbor-clash combinations: push every adjacent pair as close as human limits allow
    clash_cases = (
        {"l_index_finger_mcp_abd": lim[5, 1], "l_middle_finger_mcp_abd": lim[9, 0]},
        {"l_middle_finger_mcp_abd": lim[9, 1], "l_ring_finger_mcp_abd": lim[13, 0]},
        {"l_ring_finger_mcp_abd": lim[13, 1], "l_pinky_mcp_abd": lim[17, 0]},
    )
    for q_map in clash_cases:
        tf = comp.fk(q_map)
        tips = [tf[n][:3, 3] for n in ("l_index_finger_tip", "l_middle_finger_tip", "l_ring_finger_tip", "l_pinky_tip")]
        for i in range(3):
            dist_mm = float(np.linalg.norm(tips[i] - tips[i + 1])) * 1000.0
            assert dist_mm >= 19.5, f"Adjacent fingertip collision: {dist_mm:.1f} mm for {q_map}"


def test_torso_clearance_guard_rescues_colliding_arm_and_hand_poses(monkeypatch):
    monkeypatch.delenv(hl.ENV_VAR, raising=False)
    monkeypatch.delenv(hl.TORSO_CLEARANCE_ENV_VAR, raising=False)

    # Normal working & park postures remain untouched (zero perturbation)
    for side in ("left", "right"):
        q_nat = hl.natural_arm_posture(side)
        lim = hl.human_arm_limits(side)
        assert hl.arm_torso_clearance(q_nat, side) >= 0.05
        assert np.allclose(hl.project_arm_clear_of_torso(q_nat, side, lim), q_nat)
        assert np.allclose(hl.torso_repulsion_dq(q_nat, side), 0.0)

    # Adversarial deep chest-penetrating & Monte-Carlo poses are pushed strictly clear (>= 25 mm)
    rng = np.random.default_rng(7)
    for side in ("left", "right"):
        sgn = 1.0 if side == "left" else -1.0
        lim = hl.human_arm_limits(side)
        q_bad = np.array([-0.35, sgn * 0.14, -sgn * 1.35, -0.95, 0.0, 0.0, 0.0], dtype=np.float64)
        assert hl.arm_torso_clearance(q_bad, side) < -0.05  # penetrates torso before projection
        q_safe = hl.project_arm_clear_of_torso(q_bad, side, lim)
        assert hl.arm_torso_clearance(q_safe, side) >= hl.DEFAULT_TORSO_CLEARANCE_M - 1e-3
        assert np.all(q_safe >= lim[:, 0] - 1e-9) and np.all(q_safe <= lim[:, 1] + 1e-9)

        for _ in range(100):
            q_rand = rng.uniform(lim[:, 0], lim[:, 1])
            q_proj = hl.project_arm_clear_of_torso(q_rand, side, lim)
            assert hl.arm_torso_clearance(q_proj, side) >= hl.DEFAULT_TORSO_CLEARANCE_M - 2e-3
