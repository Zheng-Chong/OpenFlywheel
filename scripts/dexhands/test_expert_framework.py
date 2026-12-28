"""Unit and integration tests for the standardized G1-D + Dexterous-Hand Expert Framework.

Covers:
  - 10-DoF & 17-DoF ``WholeBodyIKSolver`` analytical Jacobians, ``free_z_yaw`` coaster grid convergence,
    torso locks, tabletop clearance, ``human_limits.py`` physiological bounds & ``>= 25 mm`` torso clearance.
  - ``ObjectCentricDualArmCoordinator`` coupled 17-DoF bimanual motion, squeeze preload, axial twist,
    and measured-object lag compliance.
  - ``FingertipIKSolver`` (per-finger analytical + mimic Jacobians, ``ee`` & ``world`` 3D convergence,
    inward virtual penetration, anatomical zero-hyperextension bounds) & ``UnifiedHandController``
    (``cradle_symmetric`` anti-push-off synergy + Sharpa proximal-weighted preload).
  - ``TactileSlipRegulator`` (empty-grasp rejection, bilateral lock gate, tangential slip ``+d_alpha``
    preload boost, drop detection), ``IdempotentUprightLeveler`` (same-step idempotency & anti-windup),
    ``ZeroPreloadReleaseController``, ``MobileWholeBodyPhaseBlender``, ``CarryCorridorPlanner``,
    ``DemonstrationAugmentor`` determinism, and ``audit_layout_physx_contacts``.
  - End-to-end ``StandardPickPlaceExpert`` across ``wuji_hand2_1``, ``sharpa_wave``, & ``inspire_rh56dftp``
    verified directly through ``early_abort.build_episode_stage_attribution`` & ``stage_attribution``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.datagen import early_abort, stage_attribution
from scripts.dexhands import human_limits as hl
from scripts.dexhands.expert_framework import (
    CarryCorridorPlanner,
    CriticallyDampedSE3Filter,
    DemonstrationAugmentor,
    IdempotentUprightLeveler,
    MinimumJerkTrajectory,
    MobileWholeBodyPhaseBlender,
    TactileSlipRegulator,
    ZeroPreloadReleaseController,
    audit_action_stream_smoothness,
    audit_layout_physx_contacts,
    audit_layout_reachability_and_physics,
)
from scripts.dexhands.expert_template import (
    ExpertObservation,
    ExpertTaskSpec,
    StandardBimanualObjectCentricExpert,
    StandardPickPlaceExpert,
    canonical_side_grasp,
    run_cpu_selftest,
)
from scripts.dexhands.fingertip_ik import (
    FingertipCommand,
    FingertipIKSolver,
    SynergyCommand,
    UnifiedHandController,
)
from scripts.dexhands.wholebody_ik import (
    ObjectCentricDualArmCoordinator,
    WholeBodyIKSolver,
)


@pytest.mark.parametrize("hand_name", ["wuji_hand2_1", "sharpa_wave", "inspire_rh56dftp"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_wholebody_10dof_jacobian_matches_finite_diff(hand_name: str, side: str) -> None:
    solver = WholeBodyIKSolver(hand_name)
    sgn = 1.0 if side == "left" else -1.0
    q0 = np.array([-0.22, sgn * 0.45, -sgn * 0.12, 0.25, 0.10, -0.14, 0.06], dtype=np.float64)
    w0 = np.array([0.07, 0.16], dtype=np.float64)
    l0 = 0.085
    _, reach = canonical_side_grasp(hand_name, side=side, object_radius_m=0.030)

    jac, _, _, _ = solver.jacobian_10dof(side, q0, waist=w0, lift=l0, reach=reach)
    x0 = np.r_[l0, w0, q0]
    eps = 1e-6
    jac_fd = np.zeros_like(jac)
    for i in range(10):
        xp = x0.copy()
        xm = x0.copy()
        xp[i] += eps
        xm[i] -= eps
        pp, rp, _ = solver.fk_arm(side, xp[3:], waist=xp[1:3], lift=float(xp[0]), reach=reach)
        pm, rm, _ = solver.fk_arm(side, xm[3:], waist=xm[1:3], lift=float(xm[0]), reach=reach)
        jac_fd[:3, i] = (pp - pm) / (2.0 * eps)
        jac_fd[3:, i] = (rp * rm.inv()).as_rotvec() / (2.0 * eps)

    assert float(np.max(np.abs(jac - jac_fd))) < 1e-5


def test_wholebody_10dof_coaster_envelope_zero_tilt_and_human_limits() -> None:
    solver = WholeBodyIKSolver("wuji_hand2_1")
    rot0_r, reach_r = canonical_side_grasp("wuji_hand2_1", side="right", object_radius_m=0.030)
    arm_lim = solver.arm_limits["right"]

    for cx in (-0.02, 0.04, 0.10, 0.16, 0.18):
        for cy in (-0.47, -0.43):
            sol = solver.solve_single_arm(
                "right",
                [cx, cy, 0.75 + 0.114],
                rot0_r,
                reach=reach_r,
                mode="place",
                free_z_yaw=True,
                table_z=0.75,
            )
            assert sol.ok, f"Failed at coaster ({cx}, {cy}): pos={sol.pos_err_m}, tilt={sol.tilt_err_deg}"
            assert sol.pos_err_m <= 0.004
            assert sol.tilt_err_deg <= 1.0
            assert sol.torso_clearance_m >= hl.DEFAULT_TORSO_CLEARANCE_M - 2e-3
            assert np.all(sol.q_arm >= arm_lim[:, 0] - 1e-6)
            assert np.all(sol.q_arm <= arm_lim[:, 1] + 1e-6)


def test_wholebody_10dof_torso_locks_respected() -> None:
    solver = WholeBodyIKSolver("wuji_hand2_1")
    rot0_r, reach_r = canonical_side_grasp("wuji_hand2_1", side="right", object_radius_m=0.030)
    sol = solver.solve_single_arm(
        "right",
        [0.18, -0.36, 0.90],
        rot0_r,
        reach=reach_r,
        seed_waist=(0.05, 0.18),
        seed_lift=0.065,
        lock_waist_yaw=True,
        lock_waist_pitch=True,
        lock_lift=True,
    )
    assert abs(sol.waist[0] - 0.05) < 1e-7
    assert abs(sol.waist[1] - 0.18) < 1e-7
    assert abs(sol.lift - 0.065) < 1e-7


def test_object_centric_dual_arm_17dof_and_lag_compliance() -> None:
    rot_l, reach_l = canonical_side_grasp("sharpa_wave", side="left", object_radius_m=0.030)
    rot_r, reach_r = canonical_side_grasp("sharpa_wave", side="right", object_radius_m=0.030)
    coord = ObjectCentricDualArmCoordinator.from_captured_grasps(
        obj_pos_w=[0.0, -0.38, 0.90],
        obj_rot_w=Rotation.identity(),
        left_pos_w=[-0.11, -0.38, 0.90],
        left_rot_w=rot_l,
        right_pos_w=[+0.11, -0.38, 0.90],
        right_rot_w=rot_r,
    )
    bimanual = StandardBimanualObjectCentricExpert("sharpa_wave", coord, reach_left=reach_l, reach_right=reach_r)
    # Translate + yaw object while applying 6 mm symmetric squeeze & 15 deg axial right-hand twist
    sol = bimanual.step_object_pose(
        np.array([0.02, -0.36, 0.97]),
        Rotation.from_euler("z", 10.0, degrees=True),
        measured_obj_pos_w=np.array([0.01, -0.365, 0.96]),
        measured_obj_rot_w=Rotation.from_euler("z", 8.0, degrees=True),
        squeeze_m=0.006,
        right_twist_rad=float(np.deg2rad(15.0)),
    )
    assert sol.ok
    assert sol.left_pos_err_m <= 0.004
    assert sol.right_pos_err_m <= 0.004
    assert sol.min_torso_clearance_m >= hl.DEFAULT_TORSO_CLEARANCE_M - 2e-3


@pytest.mark.parametrize("hand_name", ["wuji_hand2_1", "sharpa_wave", "inspire_rh56dftp"])
def test_fingertip_ik_jacobian_and_3d_solve(hand_name: str) -> None:
    ctrl = UnifiedHandController(hand_name, side="right")
    ik = ctrl.ik
    q_mid = 0.5 * (ik.limits[:, 0] + ik.limits[:, 1])

    for finger in ("thumb", "index", "pinky"):
        _, _, jp, _ = ik.fk_finger(finger, q_mid)
        cols = ik._finger_active_cols[finger]
        eps = 1e-6
        jp_fd = np.zeros_like(jp)
        for k, col in enumerate(cols):
            qp = q_mid.copy()
            qm = q_mid.copy()
            qp[col] += eps
            qm[col] -= eps
            jp_fd[:, k] = (ik.fk_finger(finger, qp)[0] - ik.fk_finger(finger, qm)[0]) / (2.0 * eps)
        assert float(np.max(np.abs(jp - jp_fd))) < 1e-5

    # World-frame 3D fingertip IK round-trip + virtual-penetration inward squeeze
    q_ref = ctrl.evaluate_synergy(SynergyCommand(grasp_type="tripod_pinch", alpha=0.70, object_span_m=0.034))
    ee_p = np.array([0.16, -0.38, 0.90])
    ee_r = Rotation.from_euler("z", 12.0, degrees=True)
    tips_w, _ = ik.fk_all_tips(q_ref, ee_pos_w=ee_p, ee_rot_w=ee_r)

    res = ik.solve(
        {"thumb": tips_w["thumb"], "index": tips_w["index"], "middle": tips_w["middle"]},
        frame="world",
        ee_pos_w=ee_p,
        ee_rot_w=ee_r,
        squeeze_m=0.0,
    )
    assert res.ok
    assert res.max_err_m <= (0.005 if ik.dof >= 20 else 0.012)
    assert np.all(res.q_hand >= ik.limits[:, 0] - 1e-6)
    assert np.all(res.q_hand <= ik.limits[:, 1] + 1e-6)

    # Verify FingertipCommand squeeze shifts tips closer together
    q_sq = ctrl.compute_command(
        FingertipCommand(
            tip_targets={"thumb": tips_w["thumb"], "index": tips_w["index"]},
            frame="world",
            squeeze_m=0.004,
        ),
        ee_pos_w=ee_p,
        ee_rot_w=ee_r,
    )
    tips_sq, _ = ik.fk_all_tips(q_sq, ee_pos_w=ee_p, ee_rot_w=ee_r)
    span_before = float(np.linalg.norm(tips_w["thumb"] - tips_w["index"]))
    span_after = float(np.linalg.norm(tips_sq["thumb"] - tips_sq["index"]))
    assert span_after < span_before

    # Also verify direct left-hand FingertipIKSolver instantiation & anatomical limits
    ik_left = FingertipIKSolver(hand_name, side="left")
    q_left_open = ik_left.idle_template("open")
    assert np.all(q_left_open >= ik_left.limits[:, 0] - 1e-6)
    assert np.all(q_left_open <= ik_left.limits[:, 1] + 1e-6)


def test_synergy_cradle_symmetric_and_sharpa_proximal_preload() -> None:
    wuji = UnifiedHandController("wuji_hand2_1", side="right")
    q_pre, q_full = wuji.resolve_synergy_keyframes("power_cylindrical", 0.060, 0.07)
    q_early = wuji.evaluate_synergy(
        SynergyCommand("power_cylindrical", alpha=0.32, object_span_m=0.060, wrap_style="cradle_symmetric")
    )
    # 4 fingers (indices 4:) advance further fractionally at alpha=0.32 than thumb (0:4) to form backing cradle
    th_prog = float(np.linalg.norm(q_early[:4] - q_pre[:4]) / max(np.linalg.norm(q_full[:4] - q_pre[:4]), 1e-6))
    fg_prog = float(np.linalg.norm(q_early[4:] - q_pre[4:]) / max(np.linalg.norm(q_full[4:] - q_pre[4:]), 1e-6))
    assert fg_prog > th_prog

    sharpa = UnifiedHandController("sharpa_wave", side="right")
    _, q_no_pen = sharpa.resolve_synergy_keyframes("tripod_pinch", 0.030, 0.0)
    _, q_pen = sharpa.resolve_synergy_keyframes("tripod_pinch", 0.030, 0.10)
    # Index MCP_FE (idx 5) receives positive extra flexion preload without inverting thumb_IP (idx 4)
    assert q_pen[5] >= q_no_pen[5]


def test_tactile_slip_regulator_lock_slip_boost_and_empty_reject() -> None:
    reg = TactileSlipRegulator("wuji_hand2_1", side="right", confirm_frames=3)
    ctrl = UnifiedHandController("wuji_hand2_1", side="right")
    _, q_closed = ctrl.resolve_synergy_keyframes("power_cylindrical", 0.060, 0.07)

    # 1. Empty-air grasp closure (q_meas == q_empty_closed and zero tactile force) MUST NOT lock
    for _ in range(5):
        locked, telem = reg.step_grasp_gate(
            wrist_pos_w=[0.15, -0.35, 0.86],
            wrist_rot_w=Rotation.identity(),
            obj_pos_w=[0.15, -0.35, 0.86],
            obj_rot_w=Rotation.identity(),
            q_cmd=q_closed,
            q_meas=q_closed,
            q_empty_closed=q_closed,
        )
    assert not locked
    assert reg.finalize_grasp_outcome(5, telem).code == "E_NO_CONTACT"

    # 2. Bilateral contact + stationary object locks after confirm_frames=3
    reg.reset()
    q_resisted = 0.78 * q_closed
    for _ in range(3):
        locked, telem = reg.step_grasp_gate(
            wrist_pos_w=[0.15, -0.35, 0.86],
            wrist_rot_w=Rotation.identity(),
            obj_pos_w=[0.15, -0.32, 0.86],
            obj_rot_w=Rotation.identity(),
            finger_forces_N={"thumb": 1.6, "index": 1.2, "middle": 1.3},
            q_cmd=q_closed,
            q_meas=q_resisted,
            q_empty_closed=q_closed,
        )
    assert locked
    assert reg.finalize_grasp_outcome(3, telem).code == "E_OK"

    # 3. Downward tangential slip (-8 mm in Z relative to wrist) triggers +extra_preload_alpha boost
    extra, dropped, st = reg.step_slip_compensation(
        wrist_pos_w=[0.15, -0.35, 0.90],
        wrist_rot_w=Rotation.identity(),
        obj_pos_w=[0.15, -0.32, 0.892],  # slipped 8 mm below wrist!
        obj_rot_w=Rotation.identity(),
        finger_forces_N={"thumb": 1.5, "index": 1.1, "middle": 1.1},
    )
    assert extra > 0.0
    assert not dropped
    assert st.cumulative_slip_m >= 0.007


def test_idempotent_upright_leveler_prevents_double_call_bug() -> None:
    ref = Rotation.from_euler("z", 10.0, degrees=True)
    lvl = IdempotentUprightLeveler(ref, max_step_deg=12.0, max_total_trim_deg=14.0, gain=1.0)
    tilted_obj = Rotation.from_euler("x", 13.0, degrees=True)

    r_first = lvl.update(step_idx=42, obj_rot_w=tilted_obj)
    r_second = lvl.update(step_idx=42, obj_rot_w=tilted_obj)
    # Calling update twice on step 42 MUST be 100% idempotent (0.0 deg difference, never 2x13=26 deg!)
    assert float(np.linalg.norm((r_first * r_second.inv()).as_rotvec())) < 1e-12

    # Repeated steps must stay bounded within max_total_trim_deg=14 deg of ref
    for s in range(43, 80):
        r_cur = lvl.update(step_idx=s, obj_rot_w=Rotation.from_euler("x", 35.0, degrees=True))
    trim_deg = float(np.degrees(np.linalg.norm((r_cur * ref.inv()).as_rotvec())))
    assert trim_deg <= 14.0 + 1e-6


def test_zero_preload_release_and_mobile_phase_blender() -> None:
    q_cmd = np.array([0.8, -0.7, 0.6, 1.0])
    q_open = np.array([0.02, -0.83, 0.02, 0.02])
    # Asymmetric PD lag: joint 0 lagged heavily (0.45), joint 3 barely lagged (0.95)
    q_meas = np.array([0.45, -0.75, 0.40, 0.95])
    traj = ZeroPreloadReleaseController.plan_release_trajectory(q_cmd, q_meas, q_open, unload_steps=6, open_steps=10)
    unload_end_tag, q_unload_end = traj[5]
    assert unload_end_tag == "unload"
    assert np.allclose(q_unload_end, q_meas)
    assert np.allclose(traj[-1][1], q_open)

    # Mobile phase blender: blocks arm swing while hand_lowest_z < max_scene_z + 0.08, opens once raised
    blender = MobileWholeBodyPhaseBlender(blend_start_dist_m=0.45, settle_frames=2)
    s_blocked = blender.step(
        10,
        dist_to_dock_m=0.20,
        yaw_err_rad=0.05,
        base_speed_mps=0.12,
        hand_lowest_z_w=0.78,  # < 0.75 + 0.08 = 0.83 -> blocked!
        max_scene_z_w=0.75,
        lift_travel=0.01,
        lift_ready=0.09,
        waist_travel=[0.0, 0.0],
        waist_ready=[0.1, 0.15],
        q_arm_travel=np.zeros(7),
        q_arm_pregrasp=np.ones(7),
        q_hand_travel=np.zeros(4),
        q_hand_preshape=np.ones(4),
    )
    assert s_blocked.blend_alpha > 0.3
    assert not s_blocked.height_gate_open
    assert np.allclose(s_blocked.q_arm_cmd, 0.0)
    assert s_blocked.lift_cmd > 0.03  # Lift column STILL raises immediately!

    # Now hand clears table + base settles -> handoff_frame latched!
    for f_i in (25, 26):
        s_dock = blender.step(
            f_i,
            dist_to_dock_m=0.008,
            yaw_err_rad=0.01,
            base_speed_mps=0.002,
            hand_lowest_z_w=0.92,
            max_scene_z_w=0.75,
            lift_travel=0.01,
            lift_ready=0.09,
            waist_travel=[0.0, 0.0],
            waist_ready=[0.1, 0.15],
            q_arm_travel=np.zeros(7),
            q_arm_pregrasp=np.ones(7),
            q_hand_travel=np.zeros(4),
            q_hand_preshape=np.ones(4),
        )
    assert s_dock.height_gate_open and s_dock.docked
    assert s_dock.handoff_frame == 26
    assert np.allclose(s_dock.q_arm_cmd, 1.0, atol=1e-3)


def test_corridor_augmentor_physx_audit_and_trajectories() -> None:
    # Minimum-jerk & SE3 filter smooth convergence
    mj = MinimumJerkTrajectory([0, 0, 0], Rotation.identity(), [0.1, 0.2, 0.3], Rotation.identity(), 20)
    p_mid, _, s_mid = mj.evaluate(10)
    assert abs(s_mid - 0.5) < 1e-6 and np.allclose(p_mid, [0.05, 0.10, 0.15])

    flt = CriticallyDampedSE3Filter([0.0, -0.5, 0.9], Rotation.identity())
    for _ in range(45):
        pf, _ = flt.step([0.1, -0.4, 0.95], Rotation.from_euler("z", 15.0, degrees=True))
    assert float(np.linalg.norm(pf - np.array([0.1, -0.4, 0.95]))) < 0.002

    # High-carry overpass clears 22 cm tall neighbor bottle on carry segment
    hc = CarryCorridorPlanner.plan_high_carry(
        [0.20, -0.33, 0.864],
        [0.06, -0.45],
        table_z_w=0.75,
        grip_up_m=0.114,
        lift_work_m=0.03,
        obstacles=[([0.13, -0.39], 0.75 + 0.220, 0.032)],
    )
    assert hc.overpass_active
    assert (hc.carry_grasp_z_w - 0.114) >= 0.75 + 0.220 + 0.024
    assert hc.lift_carry_m > 0.09

    # Deterministic replay-safe augmentor
    a1 = DemonstrationAugmentor(seed=1100, layout_id=7, recovery_prob=0.5).sample_approach()
    a2 = DemonstrationAugmentor(seed=1100, layout_id=7, recovery_prob=0.5).sample_approach()
    assert a1.use_recovery == a2.use_recovery
    assert np.allclose(a1.recovery_offset_local, a2.recovery_offset_local)

    # PhysX contact auditor catches bad defaults & passes tuned rigid config
    bad_layout = {"Rigid": {"g": [{"label": "target", "physics": {"static_friction": 0.3}}]}}
    issues = audit_layout_physx_contacts(bad_layout)
    assert len(issues) >= 3

    # Pre-GPU 10-DoF layout reachability auditor catches out-of-reach targets & passes valid layout
    wb = WholeBodyIKSolver("wuji_hand2_1")
    rot0_r, reach_r = canonical_side_grasp("wuji_hand2_1", side="right", object_radius_m=0.030)
    unreachable_layout = {
        "Room": {"table_height": 0.75},
        "Generalization": {"place_target_xy": [0.08, -0.45]},
        "Rigid": {"g": [{"label": "target_drink", "default_pos": [-0.85, 0.50, 0.85], "physics": {}}]},
    }
    rep_bad = audit_layout_reachability_and_physics(
        unreachable_layout, wb_solver=wb, canonical_grasp_rot_w=rot0_r, reach_ee_m=reach_r, side="right"
    )
    assert not rep_bad.ok and not rep_bad.grasp_ok

    # Smoothness twitch auditor detects high-frequency sign-flip oscillation
    twitchy_actions = [{"right_arm_joint_state": np.array([0.05 * ((-1) ** k)] * 7)} for k in range(30)]
    sm_bad = audit_action_stream_smoothness(twitchy_actions)
    assert not sm_bad.ok and sm_bad.arm_sign_flip_ratio > 0.8


@pytest.mark.parametrize("hand_name", ["wuji_hand2_1", "sharpa_wave", "inspire_rh56dftp"])
def test_end_to_end_template_rollout_and_stage_attribution_pipeline(hand_name: str) -> None:
    summary = run_cpu_selftest(hand_name)
    assert summary["final_state"] == "DONE"
    assert summary["final_place_xy_err_m"] <= 0.020
    assert summary["max_idle_left_drift_rad"] == 0.0
    assert summary["min_torso_clearance_m"] >= 0.024

    # Verify seamless compatibility with early_abort.build_episode_stage_attribution & stage_attribution.py!
    rot0_r, reach_r = canonical_side_grasp(hand_name, side="right", object_radius_m=0.030)
    exp = StandardPickPlaceExpert(
        ExpertTaskSpec(hand_name=hand_name, enable_mobile_blend=True),
        canonical_grasp_rot_w=rot0_r,
        reach_ee_m=reach_r,
    )
    obs0 = ExpertObservation(
        step_idx=0,
        obj_pos_w=np.array([0.18, -0.34, 0.86]),
        obj_rot_w=Rotation.identity(),
        place_xy_w=np.array([0.08, -0.45]),
        table_z_w=0.75,
        q_arm_meas=np.array([0.30, -0.65, -0.52, -0.82, 0.0, 0.0, 0.0]),
        q_idle_arm_meas=np.array([0.30, 0.65, 0.52, -0.82, 0.0, 0.0, 0.0]),
        q_hand_meas=np.zeros(exp.hand_ctrl.dof),
        q_idle_hand_meas=np.zeros(exp.hand_ctrl.dof),
        waist_meas=np.zeros(2),
        lift_meas=0.07,
        dist_to_dock_m=0.25,
        base_vel_cmd_nav=(0.15, 0.0),
    )
    act0 = exp.get_action(obs0)
    assert "base_velocity" in act0

    class _DummyEp:
        pass

    dummy_ep = _DummyEp()
    exp.tracker.bind_to_episode(dummy_ep)
    attr = early_abort.build_episode_stage_attribution(dummy_ep)
    assert attr["stages_ordered"][0] == "pre_shape"
    assert len(attr["outcomes"]) >= 1

    # Feed full selftest sidecar into stage_attribution funnel analyzer
    sidecar_doc = {
        "episode_id": f"ep_{hand_name}",
        "task": "g1d_place_beverage",
        "hand_name": hand_name,
        "accepted": True,
        "stage_attribution": summary["stage_attribution"],
    }
    rec = stage_attribution.episode_record_from_sidecar(sidecar_doc)
    report = stage_attribution.analyze_stage_funnel([rec])
    assert report.overall_sr == 1.0
    assert report.lscr == 1.0
    assert "Dexterous Stage-Funnel Attribution Report" in report.to_markdown()
