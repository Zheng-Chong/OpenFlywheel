#!/usr/bin/env python3
"""Canonical Reference Expert & Datagen Plugin Template for G1-D + Dexterous Hands (Wuji / Sharpa / Inspire).

Copy or subclass ``StandardPickPlaceExpert`` (single-arm 10-DoF) or ``StandardBimanualObjectCentricExpert``
(dual-arm 17-DoF) when building a new OpenFlywheel scripted demonstration policy.

Architectural checklist satisfied out of the box:
  1. **Task-space whole-body IK + synergy/3D-fingertip decoupling**:
     10-DoF ``WholeBodyIKSolver`` (coupled ``lift + waist_yaw + waist_pitch + arm_q7`` with ``free_z_yaw``)
     paired with ``UnifiedHandController`` (``SynergyCommand`` for macro wraps OR ``FingertipCommand`` for
     3D fingertip precision).
  2. **Event-driven state machine (zero hardcoded blind sleeps)**:
     Transitions gated on live pose error, bilateral tactile/joint-lag opposition + object quiescence,
     high-carry waypoint blend radius, live bottom clearance ``<= 0.5 mm``, and 2-phase zero-preload release.
  3. **Frame-by-frame closed-loop ``obj_pose`` tracking + ``CriticallyDampedSE3Filter``**:
     Re-reads live object pose on every step during ``PRE_GRASP`` and ``DESCEND`` up until contact latch,
     smoothing target updates without jerk spikes and blending smoothly across via-points.
  4. **Online tangential slip compensation & idempotent upright leveling**:
     ``TactileSlipRegulator`` boosts virtual penetration ``+d_alpha`` if tangential slip occurs during lift;
     ``IdempotentUprightLeveler`` prevents double-call tilt bugs and windup.
  5. **Mobile-base Phase Blending & VLA/IL Recovery Trajectory Augmentation**:
     ``MobileWholeBodyPhaseBlender`` overlaps final 0.45 m docking deceleration with pre-shaping;
     ``DemonstrationAugmentor`` deterministically injects 25% off-axis recovery trajectories.
  6. **100% ``human_limits.py``, ``dexhand_policy.py``, & ``stage_attribution.py`` compliance**.

Quick local pure-CPU self-test (no Isaac Sim required):
    PYTHONPATH=. python scripts/dexhands/expert_template.py --selftest
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.datagen import dexhand_policy
from scripts.dexhands import human_limits as hl
from scripts.dexhands.expert_framework import (
    CarryCorridorPlanner,
    CriticallyDampedSE3Filter,
    DemonstrationAugmentor,
    DexWholeBodyExpertFSM,
    IdempotentUprightLeveler,
    LayoutReachabilityReport,
    MobileWholeBodyPhaseBlender,
    StageAttributionTracker,
    TactileSlipRegulator,
    ZeroPreloadReleaseController,
    audit_action_stream_smoothness,
    audit_layout_physx_contacts,
    audit_layout_reachability_and_physics,
)
from scripts.dexhands.fingertip_ik import (
    FingertipCommand,
    SynergyCommand,
    UnifiedHandController,
)
from scripts.dexhands.spatial_constraints import hand_semantic_frame
from scripts.dexhands.wholebody_ik import (
    ObjectCentricDualArmCoordinator,
    WholeBodyDualArmSolution,
    WholeBodyIKSolver,
)


def canonical_side_grasp(
    hand_name: str,
    side: str = "right",
    object_radius_m: float = 0.030,
) -> tuple[Rotation, np.ndarray]:
    """Compute universal side-grasp ``(rot_w, reach_ee_m)`` for ANY registered ``DexHandSpec``.

    Maps ``HandSemanticFrame`` in ``ee_frame`` so that:
      - ``palm_normal_axis`` points inward (``[-1, 0, 0]`` for right hand, ``[+1, 0, 0]`` for left),
      - ``palm_fingers_axis`` points forward along ``[0, +1, 0]``,
      - ``palm_thumb_axis`` points upward along ``[0, 0, +1]``,
      - ``reach_ee_m = palm_surface_point + object_radius_m * palm_normal_axis``.
    """
    sf = hand_semantic_frame(hand_name, side=side)
    inward_x = -1.0 if side == "right" else 1.0
    src_basis = np.column_stack([sf.palm_normal_axis, sf.palm_fingers_axis, sf.palm_thumb_axis])
    dst_basis = np.column_stack([[inward_x, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    rot_mat = dst_basis @ np.linalg.inv(src_basis)
    u, _, vt = np.linalg.svd(rot_mat)
    rot_ortho = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    reach = sf.palm_surface_point + float(object_radius_m) * sf.palm_normal_axis
    return Rotation.from_matrix(rot_ortho), reach


@dataclass(frozen=True)
class ExpertObservation:
    """Minimal hardware/simulator-agnostic observation snapshot consumed on each 30 Hz control frame."""

    step_idx: int
    obj_pos_w: np.ndarray  # (3,) live target object position in world frame
    obj_rot_w: Rotation  # live target object orientation in world frame
    place_xy_w: np.ndarray  # (2,) target placement XY in world frame
    table_z_w: float  # tabletop surface Z in world frame
    q_arm_meas: np.ndarray  # (7,) active arm measured joints
    q_idle_arm_meas: np.ndarray  # (7,) idle arm measured joints
    q_hand_meas: np.ndarray  # (dof,) active hand measured joints
    q_idle_hand_meas: np.ndarray  # (dof,) idle hand measured joints
    waist_meas: np.ndarray  # (2,) [waist_yaw, waist_pitch] rad
    lift_meas: float  # scalar m (LZ_mt + LZ_it)
    finger_forces_N: Mapping[str, float] | None = None
    obstacles: tuple[tuple[np.ndarray, float, float], ...] = ()  # ((xy_w, top_z_w, radius_m), ...)
    desk_yaw_rad: float = 0.0
    # Optional mobile-base fields (for 66D state / 63D action mobile whole-body tasks)
    dist_to_dock_m: float = 0.0
    dock_yaw_err_rad: float = 0.0
    base_speed_mps: float = 0.0
    base_vel_cmd_nav: tuple[float, float] = (0.0, 0.0)


@dataclass
class ExpertTaskSpec:
    """Declarative task geometry & control thresholds for ``StandardPickPlaceExpert``."""

    hand_name: str = "wuji_hand2_1"
    pick_side: str = "right"
    right_only: bool = True
    grasp_type: str = "power_cylindrical"  # or "tripod_pinch" / "power_spherical" / "handle_hook"
    object_radius_m: float = 0.030
    grip_up_m: float = 0.114
    virtual_penetration_frac: float = 0.07
    free_z_yaw: bool = True
    standoff_m: float = 0.135
    lateral_relief_m: float = 0.012
    pregrasp_tol_m: float = 0.014
    descend_tol_m: float = 0.004
    carry_blend_radius_m: float = 0.035
    hover_clear_m: float = 0.055
    place_xy_tol_m: float = 0.006
    place_tilt_tol_deg: float = 1.5
    touchdown_clear_tol_m: float = 0.0006
    max_hand_step_rad: float = 0.14
    enable_mobile_blend: bool = False
    seed: int = 0
    layout_id: int = 0
    recovery_prob: float = 0.25


class StandardPickPlaceExpert(DexWholeBodyExpertFSM):
    """Event-driven 10-DoF Whole-Body + Dexterous-Hand Pick-and-Place Reference Policy.

    Can be driven step-by-step via ``policy.get_action(obs)`` OR wrapped as a generator for
    ``scripts/datagen/collect.py`` via ``run_episode_generator(read_obs_fn, policy)``.
    """

    def __init__(
        self,
        cfg: ExpertTaskSpec,
        *,
        canonical_grasp_rot_w: Rotation,
        reach_ee_m: np.ndarray,
        root_pos_w: np.ndarray | None = None,
        root_rot_w: Rotation | None = None,
        step_budget: int = 900,
    ) -> None:
        side = "right" if cfg.right_only else cfg.pick_side
        super().__init__(cfg.hand_name, side=side, step_budget=step_budget)
        self.cfg = cfg
        self.idle_side = "left" if side == "right" else "right"
        self.rot0_grasp = canonical_grasp_rot_w
        self.reach = np.asarray(reach_ee_m, dtype=np.float64).reshape(3)

        ik_kw: dict[str, Any] = {}
        if root_pos_w is not None:
            ik_kw["root_pos_w"] = root_pos_w
        if root_rot_w is not None:
            ik_kw["root_rot_w"] = root_rot_w
        self.wb_ik = WholeBodyIKSolver(cfg.hand_name, **ik_kw)
        self.hand_ctrl = UnifiedHandController(cfg.hand_name, side=side)
        self.idle_hand_ctrl = UnifiedHandController(cfg.hand_name, side=self.idle_side)
        self.slip_reg = TactileSlipRegulator(cfg.hand_name, side=side)
        self.augmentor = DemonstrationAugmentor(cfg.seed, cfg.layout_id, recovery_prob=cfg.recovery_prob)
        self.mobile_blender = MobileWholeBodyPhaseBlender() if cfg.enable_mobile_blend else None

        self._se3_filter: CriticallyDampedSE3Filter | None = None
        self._leveler: IdempotentUprightLeveler | None = None
        self._aug = self.augmentor.sample_approach()
        self._recovery_done = not self._aug.use_recovery

        self._q_arm_cmd: np.ndarray | None = None
        self._q_idle_arm_lock: np.ndarray | None = None
        self._q_idle_hand_lock: np.ndarray | None = None
        self._q_hand_cmd: np.ndarray = self.hand_ctrl.ik.idle_template("open")
        self._q_hand_slewed: np.ndarray = self._q_hand_cmd.copy()
        self._waist_cmd = np.zeros(2, dtype=np.float64)
        self._lift_cmd = 0.070

        self._approach_yaw_w = 0.0
        self._rot_grip_w = canonical_grasp_rot_w
        self._fing_dir_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._palm_dir_w = np.array([-1.0 if side == "right" else 1.0, 0.0, 0.0], dtype=np.float64)
        self._grasp_alpha = 0.0
        self._locked_grasp_pos_w = np.zeros(3, dtype=np.float64)
        self._start_obj_z_w = 0.0
        self._carry_stage = "lift_up"
        self._release_frames: list[tuple[str, np.ndarray]] = []
        self._release_cursor = 0
        self._retreat_target_w = np.zeros(3, dtype=np.float64)
        self._stage_enter_step = 0
        self._init_q_arm: np.ndarray | None = None
        self._init_waist: np.ndarray | None = None
        self._init_lift: float = 0.070

    def _enter(self, next_state: str, step_idx: int) -> None:
        self.transition(next_state)
        self._stage_enter_step = int(step_idx)

    def initialize_from_obs(self, obs: ExpertObservation) -> None:
        """Latch initial idle-arm posture, select swept approach corridor, and prime SE(3) filter."""
        self._init_q_arm = obs.q_arm_meas.copy()
        self._init_waist = obs.waist_meas.copy()
        self._init_lift = float(obs.lift_meas)
        self._q_arm_cmd = self.augmentor.sample_init_arm_jitter(self.side, obs.q_arm_meas)
        self._q_idle_arm_lock = obs.q_idle_arm_meas.copy()
        self._q_idle_hand_lock = self.idle_hand_ctrl.ik.sanitize_q(obs.q_idle_hand_meas)
        self._q_hand_slewed = self.hand_ctrl.ik.sanitize_q(obs.q_hand_meas)
        self._waist_cmd = obs.waist_meas.copy()
        self._lift_cmd = float(obs.lift_meas)
        self._start_obj_z_w = float(obs.obj_pos_w[2])

        obs_pts = [np.array([xy[0], xy[1], tz]) for (xy, tz, _r) in obs.obstacles]
        yaw_w, _clr, _tight = CarryCorridorPlanner.select_approach_yaw(
            self.side,
            obs.obj_pos_w,
            obs_pts,
            desk_yaw_rad=obs.desk_yaw_rad,
        )
        self._approach_yaw_w = yaw_w
        self._rot_grip_w = Rotation.from_euler("z", yaw_w) * self.rot0_grasp

        # Derive horizontal approach & palm normal unit vectors in world frame
        desk_rot = Rotation.from_euler("z", obs.desk_yaw_rad + (yaw_w - obs.desk_yaw_rad))
        self._fing_dir_w = desk_rot.apply(np.array([0.0, 1.0, 0.0], dtype=np.float64))
        out_sgn = 1.0 if self.side == "right" else -1.0
        self._palm_dir_w = desk_rot.apply(np.array([-out_sgn, 0.0, 0.0], dtype=np.float64))

        pg0, rg0, _ = self.wb_ik.fk_arm(
            self.side, self._q_arm_cmd, waist=self._waist_cmd, lift=self._lift_cmd, reach=self.reach
        )
        self._se3_filter = CriticallyDampedSE3Filter(pg0, rg0)
        self._leveler = IdempotentUprightLeveler(self._rot_grip_w)
        first_state = "MOBILE_BLEND" if self.mobile_blender is not None else "PRE_GRASP"
        self.tracker.record_stage("pre_shape", "E_OK", steps_used=1, detail="initialized preshape & corridor")
        self._enter(first_state, obs.step_idx)

    def get_action(
        self,
        obs: ExpertObservation,
        *,
        fine_fingertip_cmd: FingertipCommand | None = None,
    ) -> dict[str, Any]:
        """Compute one 30 Hz closed-loop whole-body + dexterous-hand action dictionary."""
        if self.state == "IDLE" or self._se3_filter is None or self._q_arm_cmd is None:
            self.initialize_from_obs(obs)
        assert self._se3_filter is not None and self._q_arm_cmd is not None and self._leveler is not None

        self.step_idx = int(obs.step_idx)
        stage_steps = max(1, self.step_idx - self._stage_enter_step)
        z_grip_w = float(obs.table_z_w) + float(self.cfg.grip_up_m)
        pg_meas, rg_meas, _ = self.wb_ik.fk_arm(
            self.side, obs.q_arm_meas, waist=obs.waist_meas, lift=obs.lift_meas, reach=self.reach
        )

        q_preshape, q_empty_closed = self.hand_ctrl.resolve_synergy_keyframes(
            self.cfg.grasp_type,
            2.0 * self.cfg.object_radius_m,
            self.cfg.virtual_penetration_frac,
        )
        base_vel_out = (0.0, 0.0)

        # ------------------------------------------------------------------
        # Stage 0: Optional Mobile-Base + Upper-Body Phase Blending
        # ------------------------------------------------------------------
        if self.state == "MOBILE_BLEND" and self.mobile_blender is not None:
            max_sz = max([obs.table_z_w] + [tz for (_xy, tz, _r) in obs.obstacles])
            kpts = self.wb_ik.arm_keypoint_heights_w(
                self.side, obs.q_arm_meas, waist=obs.waist_meas, lift=obs.lift_meas
            )
            hand_low_z = float(kpts["ee"][2]) - 0.12
            p_pre_guess = np.array([obs.obj_pos_w[0], obs.obj_pos_w[1], z_grip_w], float) - (
                self.cfg.standoff_m * self._fing_dir_w
            )
            sol_pre = self.wb_ik.solve_single_arm(
                self.side, p_pre_guess, self._rot_grip_w, reach=self.reach, free_z_yaw=self.cfg.free_z_yaw
            )
            bstate = self.mobile_blender.step(
                self.step_idx,
                dist_to_dock_m=obs.dist_to_dock_m,
                yaw_err_rad=obs.dock_yaw_err_rad,
                base_speed_mps=obs.base_speed_mps,
                hand_lowest_z_w=hand_low_z,
                max_scene_z_w=max_sz,
                lift_travel=self._init_lift,
                lift_ready=sol_pre.lift,
                waist_travel=np.zeros(2),
                waist_ready=sol_pre.waist,
                q_arm_travel=self._init_q_arm if self._init_q_arm is not None else obs.q_arm_meas,
                q_arm_pregrasp=sol_pre.q_arm,
                q_hand_travel=self.hand_ctrl.ik.idle_template("open"),
                q_hand_preshape=q_preshape,
            )
            self._q_arm_cmd = bstate.q_arm_cmd
            self._q_hand_cmd = bstate.q_hand_cmd
            self._waist_cmd = bstate.waist_cmd
            self._lift_cmd = bstate.lift_cmd
            base_vel_out = (0.0, 0.0) if bstate.docked else obs.base_vel_cmd_nav
            if bstate.docked:
                pg_now, rg_now, _ = self.wb_ik.fk_arm(
                    self.side, self._q_arm_cmd, waist=self._waist_cmd, lift=self._lift_cmd, reach=self.reach
                )
                self._se3_filter.reset(pg_now, rg_now)
                self._enter("PRE_GRASP", self.step_idx)

        # ------------------------------------------------------------------
        # Stage 1: PRE_GRASP (synchronized wrist motion + finger pre-shaping)
        # ------------------------------------------------------------------
        elif self.state == "PRE_GRASP":
            p_obj_grip = np.array([obs.obj_pos_w[0], obs.obj_pos_w[1], z_grip_w], dtype=np.float64)
            standoff = self.cfg.standoff_m * self._aug.standoff_scale
            p_pre = (
                p_obj_grip
                - standoff * self._fing_dir_w
                + self.cfg.lateral_relief_m * (-self._palm_dir_w)
                + np.array([0.0, 0.0, self._aug.arc_lift_m], dtype=np.float64)
            )
            pt_f, rt_f = self._se3_filter.step(p_pre, self._rot_grip_w)
            self._q_arm_cmd, self._waist_cmd, self._lift_cmd = self.wb_ik.step_single_arm(
                self.side,
                pt_f,
                rt_f,
                q_arm_cur=self._q_arm_cmd,
                waist_cur=self._waist_cmd,
                lift_cur=self._lift_cmd,
                reach=self.reach,
                free_z_yaw=self.cfg.free_z_yaw,
                table_z=obs.table_z_w,
            )
            # Synchronize finger pre-shaping smoothly with distance to pre-grasp
            dist_pre = float(np.linalg.norm(pg_meas - p_pre))
            pre_ratio = float(np.clip(1.0 - dist_pre / 0.25, 0.25, 1.0))
            q_open0 = self.hand_ctrl.ik.idle_template("open")
            self._q_hand_cmd = self.hand_ctrl.ik.sanitize_q(q_open0 + pre_ratio * (q_preshape - q_open0))

            if dist_pre <= self.cfg.pregrasp_tol_m or stage_steps >= 75:
                code = "E_OK" if dist_pre <= 0.045 else "E_IK_UNREACHABLE"
                self.tracker.record_stage(
                    "approach", code, steps_used=stage_steps, metrics={"pregrasp_err_m": round(dist_pre, 5)}
                )
                self._enter("DESCEND", self.step_idx)

        # ------------------------------------------------------------------
        # Stage 2: DESCEND (frame-by-frame live obj_pose tracking + 25% recovery servo)
        # ------------------------------------------------------------------
        elif self.state == "DESCEND":
            p_obj_live = np.array([obs.obj_pos_w[0], obs.obj_pos_w[1], z_grip_w], dtype=np.float64)
            if not self._recovery_done:
                rec = self._aug.recovery_offset_local
                p_goal = (
                    p_obj_live
                    + rec[0] * self._fing_dir_w
                    + rec[1] * self._palm_dir_w
                    + np.array([0.0, 0.0, rec[2]], dtype=np.float64)
                )
                if float(np.linalg.norm(pg_meas - p_goal)) <= 0.012 or stage_steps >= 28:
                    self._recovery_done = True
            else:
                p_goal = p_obj_live

            pt_f, rt_f = self._se3_filter.step(p_goal, self._rot_grip_w)
            self._q_arm_cmd, self._waist_cmd, self._lift_cmd = self.wb_ik.step_single_arm(
                self.side,
                pt_f,
                rt_f,
                q_arm_cur=self._q_arm_cmd,
                waist_cur=self._waist_cmd,
                lift_cur=self._lift_cmd,
                reach=self.reach,
                free_z_yaw=self.cfg.free_z_yaw,
            )
            self._q_hand_cmd = (
                self.hand_ctrl.compute_command(fine_fingertip_cmd, seed_q=obs.q_hand_meas)
                if fine_fingertip_cmd is not None
                else q_preshape
            )
            err_grip = float(np.linalg.norm(pg_meas - p_obj_live))
            if (self._recovery_done and err_grip <= self.cfg.descend_tol_m) or stage_steps >= 65:
                self._locked_grasp_pos_w = pg_meas.copy()
                self._grasp_alpha = 0.0
                self.slip_reg.reset()
                code = "E_OK" if err_grip <= 0.020 else "E_FINGERTIP_MISS"
                self.tracker.record_stage(
                    "descend", code, steps_used=stage_steps, metrics={"grasp_align_err_m": round(err_grip, 5)}
                )
                self._enter("GRASP", self.step_idx)

        # ------------------------------------------------------------------
        # Stage 3: GRASP (locked wrist, cradle_symmetric wrap + event-driven tactile lock)
        # ------------------------------------------------------------------
        elif self.state == "GRASP":
            self._grasp_alpha = min(1.0, self._grasp_alpha + 0.045)
            if fine_fingertip_cmd is not None:
                self._q_hand_cmd = self.hand_ctrl.compute_command(
                    fine_fingertip_cmd, seed_q=obs.q_hand_meas, ee_pos_w=pg_meas, ee_rot_w=rg_meas
                )
            else:
                self._q_hand_cmd = self.hand_ctrl.evaluate_synergy(
                    SynergyCommand(
                        grasp_type=self.cfg.grasp_type,
                        alpha=self._grasp_alpha,
                        object_span_m=2.0 * self.cfg.object_radius_m,
                        virtual_penetration_frac=self.cfg.virtual_penetration_frac,
                        wrap_style="cradle_symmetric",
                    )
                )
            locked, telem = self.slip_reg.step_grasp_gate(
                wrist_pos_w=pg_meas,
                wrist_rot_w=rg_meas,
                obj_pos_w=obs.obj_pos_w,
                obj_rot_w=obs.obj_rot_w,
                finger_forces_N=obs.finger_forces_N,
                q_cmd=self._q_hand_cmd,
                q_meas=obs.q_hand_meas,
                q_empty_closed=q_empty_closed,
            )
            if (locked and self._grasp_alpha >= 0.75) or stage_steps >= 48:
                self.tracker.record_stage(
                    "close_contact",
                    "E_OK" if len(telem.active_fingers) > 0 else "E_NO_CONTACT",
                    steps_used=stage_steps,
                    metrics={"active_fingers": list(telem.active_fingers)},
                )
                hold_out = self.slip_reg.finalize_grasp_outcome(steps_used=stage_steps, last_telem=telem)
                self.tracker.record_stage(
                    "verify_hold", hold_out.code, steps_used=0, detail=hold_out.detail, metrics=hold_out.metrics
                )
                self._carry_stage = "lift_up"
                self._se3_filter.reset(pg_meas, rg_meas)
                self._enter("LIFT_CARRY", self.step_idx)

        # ------------------------------------------------------------------
        # Stage 4: LIFT_CARRY (high-carry overpass + tangential slip boost + corner blend)
        # ------------------------------------------------------------------
        elif self.state == "LIFT_CARRY":
            extra_alpha, dropped, slip_t = self.slip_reg.step_slip_compensation(
                wrist_pos_w=pg_meas,
                wrist_rot_w=rg_meas,
                obj_pos_w=obs.obj_pos_w,
                obj_rot_w=obs.obj_rot_w,
                finger_forces_N=obs.finger_forces_N,
                q_cmd=self._q_hand_cmd,
                q_meas=obs.q_hand_meas,
            )
            self._q_hand_cmd = self.hand_ctrl.evaluate_synergy(
                SynergyCommand(
                    grasp_type=self.cfg.grasp_type,
                    alpha=1.0,
                    object_span_m=2.0 * self.cfg.object_radius_m,
                    virtual_penetration_frac=self.cfg.virtual_penetration_frac + extra_alpha,
                    wrap_style="cradle_symmetric",
                )
            )

            hc_plan = CarryCorridorPlanner.plan_high_carry(
                self._locked_grasp_pos_w,
                obs.place_xy_w,
                table_z_w=obs.table_z_w,
                grip_up_m=self.cfg.grip_up_m,
                lift_work_m=self._init_lift,
                obstacles=obs.obstacles,
                carried_radius_m=self.cfg.object_radius_m,
            )
            xy_off = pg_meas[:2] - obs.obj_pos_w[:2]
            rot_lvl = self._leveler.update(self.step_idx, obs.obj_rot_w)

            if self._carry_stage == "lift_up":
                wp_target = np.array(
                    [self._locked_grasp_pos_w[0], self._locked_grasp_pos_w[1], hc_plan.carry_grasp_z_w], float
                )
                ik_mode = "high_carry"
                if float(np.linalg.norm(pg_meas - wp_target)) <= self.cfg.carry_blend_radius_m or stage_steps >= 36:
                    self._carry_stage = "over_target"
            elif self._carry_stage == "over_target":
                wp_target = np.array(
                    [obs.place_xy_w[0] + xy_off[0], obs.place_xy_w[1] + xy_off[1], hc_plan.carry_grasp_z_w], float
                )
                ik_mode = "high_carry"
                if float(np.linalg.norm(pg_meas - wp_target)) <= self.cfg.carry_blend_radius_m or stage_steps >= 72:
                    self._carry_stage = "align_hover"
            else:
                wp_target = np.array(
                    [obs.place_xy_w[0] + xy_off[0], obs.place_xy_w[1] + xy_off[1], z_grip_w + self.cfg.hover_clear_m],
                    float,
                )
                ik_mode = "place"

            pt_f, rt_f = self._se3_filter.step(wp_target, rot_lvl)
            self._q_arm_cmd, self._waist_cmd, self._lift_cmd = self.wb_ik.step_single_arm(
                self.side,
                pt_f,
                rt_f,
                q_arm_cur=self._q_arm_cmd,
                waist_cur=self._waist_cmd,
                lift_cur=self._lift_cmd,
                reach=self.reach,
                mode=ik_mode,
                free_z_yaw=self.cfg.free_z_yaw,
            )

            xy_err_obj = float(np.linalg.norm(obs.obj_pos_w[:2] - obs.place_xy_w))
            z_up_obj = obs.obj_rot_w.apply(np.array([0.0, 0.0, 1.0]))
            tilt_deg = float(math.degrees(math.acos(float(np.clip(z_up_obj[2], -1.0, 1.0)))))
            hover_reached = (
                self._carry_stage == "align_hover"
                and xy_err_obj <= max(self.cfg.place_xy_tol_m, 0.015)
                and abs(pg_meas[2] - (z_grip_w + self.cfg.hover_clear_m)) <= 0.015
            )
            if dropped:
                self.tracker.record_stage(
                    "lift",
                    "E_SLIP_OR_DROP",
                    steps_used=stage_steps,
                    metrics={"cumulative_slip_m": round(slip_t.cumulative_slip_m, 5)},
                )
                self._enter("DONE", self.step_idx)
            elif hover_reached or stage_steps >= 120:
                self.tracker.record_stage(
                    "lift",
                    "E_OK",
                    steps_used=stage_steps,
                    metrics={
                        "hover_xy_err_m": round(xy_err_obj, 5),
                        "hover_tilt_deg": round(tilt_deg, 3),
                        "extra_preload_alpha": round(extra_alpha, 4),
                    },
                )
                self._enter("TOUCHDOWN", self.step_idx)

        # ------------------------------------------------------------------
        # Stage 5: TOUCHDOWN (closed-loop vertical descent until bottom clearance <= 0.6 mm)
        # ------------------------------------------------------------------
        elif self.state == "TOUCHDOWN":
            z_up_obj = obs.obj_rot_w.apply(np.array([0.0, 0.0, 1.0]))
            tilt_rad = math.acos(float(np.clip(z_up_obj[2], -1.0, 1.0)))
            base_floor = self._start_obj_z_w + 0.65 * self.cfg.object_radius_m * math.sin(tilt_rad)
            clear_z = float(obs.obj_pos_w[2]) - base_floor
            xy_off = pg_meas[:2] - obs.obj_pos_w[:2]
            z_des = pg_meas[2] - float(np.clip(clear_z, 0.0, 0.004))
            p_td = np.array([obs.place_xy_w[0] + xy_off[0], obs.place_xy_w[1] + xy_off[1], z_des], float)
            rot_lvl = self._leveler.update(self.step_idx, obs.obj_rot_w)
            self._q_arm_cmd, self._waist_cmd, self._lift_cmd = self.wb_ik.step_single_arm(
                self.side,
                p_td,
                rot_lvl,
                q_arm_cur=self._q_arm_cmd,
                waist_cur=self._waist_cmd,
                lift_cur=self._lift_cmd,
                reach=self.reach,
                mode="place",
                free_z_yaw=self.cfg.free_z_yaw,
            )
            if clear_z <= self.cfg.touchdown_clear_tol_m or stage_steps >= 45:
                self._release_frames = ZeroPreloadReleaseController.plan_release_trajectory(
                    self._q_hand_cmd,
                    obs.q_hand_meas,
                    q_preshape,
                    unload_steps=8,
                    open_steps=14,
                    hand_type=self.cfg.hand_name,
                    side=self.side,
                )
                self._release_cursor = 0
                self._retreat_target_w = (
                    pg_meas - 0.11 * (0.8 * self._palm_dir_w + 0.6 * self._fing_dir_w) + np.array([0.0, 0.0, 0.04])
                )
                self._enter("RELEASE_RETRACT", self.step_idx)

        # ------------------------------------------------------------------
        # Stage 6: RELEASE_RETRACT (2-phase zero-preload release -> retreat -> stand recover)
        # ------------------------------------------------------------------
        elif self.state == "RELEASE_RETRACT":
            if self._release_cursor < len(self._release_frames):
                _phase_tag, q_rel = self._release_frames[self._release_cursor]
                self._q_hand_cmd = q_rel
                self._release_cursor += 1
            else:
                pt_f, rt_f = self._se3_filter.step(self._retreat_target_w, rg_meas)
                self._q_arm_cmd, self._waist_cmd, self._lift_cmd = self.wb_ik.step_single_arm(
                    self.side,
                    pt_f,
                    rt_f,
                    q_arm_cur=self._q_arm_cmd,
                    waist_cur=self._waist_cmd,
                    lift_cur=self._lift_cmd,
                    reach=self.reach,
                    free_z_yaw=self.cfg.free_z_yaw,
                )
                self._q_hand_cmd = self.hand_ctrl.ik.idle_template("open")
                if float(np.linalg.norm(pg_meas - self._retreat_target_w)) <= 0.020 or stage_steps >= 52:
                    z_up_obj = obs.obj_rot_w.apply(np.array([0.0, 0.0, 1.0]))
                    final_tilt = float(math.degrees(math.acos(float(np.clip(z_up_obj[2], -1.0, 1.0)))))
                    code = "E_OK" if final_tilt <= 10.0 else "E_PLACE_TILT"
                    self.tracker.record_stage(
                        "place_release",
                        code,
                        steps_used=stage_steps,
                        metrics={"post_release_tilt_deg": round(final_tilt, 3)},
                    )
                    self._enter("DONE", self.step_idx)

        # ------------------------------------------------------------------
        # Stage 7: DONE (smoothly return to ready posture & hold)
        # ------------------------------------------------------------------
        elif self.state == "DONE":
            if self._init_q_arm is not None and self._init_waist is not None:
                arm_lim = self.wb_ik.arm_limits[self.side]
                dq_home = np.clip(0.12 * (self._init_q_arm - self._q_arm_cmd), -0.06, 0.06)
                q_cand = np.clip(self._q_arm_cmd + dq_home, arm_lim[:, 0], arm_lim[:, 1])
                self._q_arm_cmd = hl.project_arm_clear_of_torso(q_cand, self.side, arm_lim)
                self._waist_cmd = self._waist_cmd + np.clip(0.10 * (self._init_waist - self._waist_cmd), -0.015, 0.015)
                dl = np.clip(0.10 * (self._init_lift - self._lift_cmd), -0.0025, 0.0025)
                self._lift_cmd = float(self._lift_cmd + dl)

        return self._pack_action(base_vel_out)

    def _pack_action(self, base_vel: tuple[float, float]) -> dict[str, Any]:
        assert self._q_arm_cmd is not None and self._q_idle_arm_lock is not None and self._q_idle_hand_lock is not None
        dh = np.clip(
            self._q_hand_cmd - self._q_hand_slewed,
            -float(self.cfg.max_hand_step_rad),
            float(self.cfg.max_hand_step_rad),
        )
        self._q_hand_slewed = self.hand_ctrl.ik.sanitize_q(self._q_hand_slewed + dh)
        if self.side == "right":
            l_arm, r_arm = self._q_idle_arm_lock, self._q_arm_cmd
            l_hand, r_hand = self._q_idle_hand_lock, self._q_hand_slewed
        else:
            l_arm, r_arm = self._q_arm_cmd, self._q_idle_arm_lock
            l_hand, r_hand = self._q_hand_slewed, self._q_idle_hand_lock

        act: dict[str, Any] = {
            "left_arm_joint_state": l_arm.copy(),
            "right_arm_joint_state": r_arm.copy(),
            "left_hand_joint_state": l_hand.copy(),
            "right_hand_joint_state": r_hand.copy(),
            "waist_joint_state": self._waist_cmd.tolist(),
            "lift_joint_state": [float(self._lift_cmd)],
            "expert_phase": self.state,
        }
        if self.cfg.enable_mobile_blend:
            act["base_velocity"] = [float(base_vel[0]), float(base_vel[1])]
        return act


class StandardBimanualObjectCentricExpert:
    """Reference 17-DoF Object-Centric Dual-Arm Coordinator (box carry / bottle uncap / vessel pour).

    Demonstrates coupling left & right hands via ``ObjectCentricDualArmCoordinator`` + shared-torso
    17-DoF ``WholeBodyIKSolver`` so neither arm ever fights over waist/lift or tears the shared object.
    """

    def __init__(
        self,
        hand_name: str,
        coordinator: ObjectCentricDualArmCoordinator,
        *,
        reach_left: np.ndarray | None = None,
        reach_right: np.ndarray | None = None,
    ) -> None:
        self.wb_ik = WholeBodyIKSolver(hand_name)
        self.coordinator = coordinator
        self.reach_left = np.zeros(3) if reach_left is None else np.asarray(reach_left, float)
        self.reach_right = np.zeros(3) if reach_right is None else np.asarray(reach_right, float)
        self.left_hand = UnifiedHandController(hand_name, side="left")
        self.right_hand = UnifiedHandController(hand_name, side="right")

    def step_object_pose(
        self,
        planned_obj_pos_w: np.ndarray,
        planned_obj_rot_w: Rotation,
        *,
        measured_obj_pos_w: np.ndarray | None = None,
        measured_obj_rot_w: Rotation | None = None,
        squeeze_m: float = 0.005,
        right_twist_rad: float = 0.0,
        q_left_cur: np.ndarray | None = None,
        q_right_cur: np.ndarray | None = None,
        waist_cur: np.ndarray = np.array([0.0, 0.12]),
        lift_cur: float = 0.070,
    ) -> WholeBodyDualArmSolution:
        return self.coordinator.solve_coupled(
            self.wb_ik,
            planned_obj_pos_w,
            planned_obj_rot_w,
            reach_left=self.reach_left,
            reach_right=self.reach_right,
            measured_obj_pos_w=measured_obj_pos_w,
            measured_obj_rot_w=measured_obj_rot_w,
            squeeze_m=squeeze_m,
            right_twist_rad=right_twist_rad,
            seed_q_left=q_left_cur,
            seed_q_right=q_right_cur,
            seed_waist=waist_cur,
            seed_lift=lift_cur,
            max_iters=20,
        )


def run_episode_generator(
    read_obs_fn: Callable[[int], ExpertObservation],
    policy: StandardPickPlaceExpert,
    *,
    max_steps: int = 450,
    done_hold_steps: int = 12,
) -> Iterator[dict[str, Any]]:
    """Adapter turning ``policy.get_action(obs)`` into a ``collect.py`` generator."""
    done_counter = 0
    for step_i in range(int(max_steps)):
        obs = read_obs_fn(step_i)
        act = policy.get_action(obs)
        yield act
        if policy.state == "DONE":
            done_counter += 1
            if done_counter >= int(done_hold_steps):
                break


class IsaacSimExpertBridge:
    """Plug-and-play runtime adapter wiring ``StandardPickPlaceExpert`` into a live ``TaskEnv``.

    Handles:
      1. Live extraction of ``ExpertObservation`` (object & obstacle poses, arm/hand/waist/lift states,
         and native ``xas.read_fingertip_forces`` tactile readings).
      2. ``WholeBodyLimiter`` velocity/acceleration bounding (``motion_over_real_limits == 0``).
      3. 30 Hz zero-lag privileged waist-velocity active damping so recorded HDF5 actions match
         executed actions 1:1 under ``scripts/datagen/replay.py`` (``<= 1e-3 rad``).
    """

    def __init__(
        self,
        env: Any,
        policy: StandardPickPlaceExpert,
        *,
        target_label: str = "target_drink",
        obstacle_prefix: str = "neighbor_",
    ) -> None:
        from scripts.dexhands import pour_beans_sharpa as pbs, x_anything_sharpa as xas, x_anything_wuji as xaw
        from scripts.g1d import scripted_demo as sd

        self._pbs = pbs
        self._xas = xas
        self._sd = sd
        self.env = env
        self.policy = policy
        self.target_label = target_label
        self.lm = env.scene_manager.layout_manager

        robots = [r for r in env.robot_manager.robot_list if r.type == "target"]
        self.arms: dict[str, Any] = {}
        for r in robots:
            s = "left" if "left" in r.arm_name else "right"
            _, reach_s = canonical_side_grasp(policy.cfg.hand_name, side=s, object_radius_m=policy.cfg.object_radius_m)
            arm_obj = pbs.HandArm(env, r, reach_s)
            if arm_obj.hand_limits is None and "wuji" in policy.cfg.hand_name:
                arm_obj.hand_limits = xaw.default_wuji_limits(s)
            self.arms[s] = arm_obj
        self.arm_list = [self.arms["left"], self.arms["right"]]
        self.body_rb = next(r for r in robots if hasattr(r, "body_dims"))
        self.art = self.arm_list[0].key
        jnames = list(getattr(self.art, "joint_names", ()) or ())
        self._wy_jidx = jnames.index("torso_Joint") if "torso_Joint" in jnames else None
        self._wp_jidx = jnames.index("Yaw_Joint") if "Yaw_Joint" in jnames else None

        body0 = env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        waist0 = np.asarray(body0["waist_joint_state"], dtype=np.float64).copy()
        lift0 = np.asarray(body0["lift_joint_state"], dtype=np.float64).reshape(1).copy()
        q0 = {a.arm_key: a.q().copy() for a in self.arm_list}
        h0 = {a.grip_key: policy.hand_ctrl.ik.idle_template("open") for a in self.arm_list}
        arm_lims = {
            a.arm_key: sd.as_np(a.key.data.soft_joint_pos_limits[0, a.cols]).reshape(-1, 2) for a in self.arm_list
        }
        self.limiter = pbs.WholeBodyLimiter(self.arm_list, q0, h0, waist0, lift0, arm_lims)

        layout = self.lm.saved_layouts[0] or {}
        gen = layout.get("Generalization") or {}
        self.table_z = float((layout.get("Room") or {}).get("table_height", 0.75))
        self.place_xy = np.asarray(gen.get("place_target_xy") or [0.0, -0.46], dtype=np.float64).reshape(2)
        self.desk_yaw_rad = float(gen.get("desk_yaw_rad", 0.0))
        rigid = env.scene_manager.config["env0"]["Rigid"]
        self.obstacle_labels = [
            str(e["label"]) for es in rigid.values() for e in es if str(e.get("label", "")).startswith(obstacle_prefix)
        ]

    def read_observation(self, step_idx: int) -> ExpertObservation:
        sd = self._sd
        p_t, q_t = self.lm.get_instance_pose(0, label=self.target_label)
        obs_list = []
        for lbl in self.obstacle_labels:
            po, _ = self.lm.get_instance_pose(0, label=lbl)
            po_np = sd.as_np(po)
            obs_list.append((po_np[:2].copy(), max(self.table_z + 0.16, float(po_np[2]) + 0.11), 0.033))

        side = self.policy.side
        idle = self.policy.idle_side
        pick_arm = self.arms[side]
        idle_arm = self.arms[idle]
        g_cols_p = list(getattr(pick_arm.robot, "gripper_joint_indices", ()) or ())
        g_cols_i = list(getattr(idle_arm.robot, "gripper_joint_indices", ()) or ())
        q_hp = sd.as_np(pick_arm.key.data.joint_pos[0, g_cols_p]) if g_cols_p else np.zeros(self.policy.hand_ctrl.dof)
        q_hi = sd.as_np(idle_arm.key.data.joint_pos[0, g_cols_i]) if g_cols_i else np.zeros(self.policy.hand_ctrl.dof)
        body = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
        raw_f = self._xas.read_fingertip_forces(self.env, pick_arm.robot)
        forces = dict(raw_f) if isinstance(raw_f, Mapping) else None

        return ExpertObservation(
            step_idx=step_idx,
            obj_pos_w=sd.as_np(p_t),
            obj_rot_w=sd.from_wxyz(sd.as_np(q_t)),
            place_xy_w=self.place_xy,
            table_z_w=self.table_z,
            q_arm_meas=pick_arm.q(),
            q_idle_arm_meas=idle_arm.q(),
            q_hand_meas=q_hp,
            q_idle_hand_meas=q_hi,
            waist_meas=np.asarray(body["waist_joint_state"], dtype=np.float64),
            lift_meas=float(np.asarray(body["lift_joint_state"], dtype=np.float64).flat[0]),
            finger_forces_N=forces,
            obstacles=tuple(obs_list),
            desk_yaw_rad=self.desk_yaw_rad,
        )

    def _apply_30hz_waist_damper(self, act: dict[str, Any]) -> dict[str, Any]:
        if (
            hasattr(getattr(self.art, "data", None), "joint_vel")
            and self._wy_jidx is not None
            and self._wp_jidx is not None
        ):
            jv = self._sd.as_np(self.art.data.joint_vel[0])
            wv = np.array([float(jv[self._wy_jidx]), float(jv[self._wp_jidx])], dtype=np.float64)
        else:
            wv = np.zeros(2, dtype=np.float64)
        w_nom = np.asarray(act["waist_joint_state"], dtype=np.float64)
        d_yaw = float(np.clip(-0.08 * wv[0], -0.025, 0.025))
        d_pitch = float(np.clip(-0.018 * wv[1], -0.012, 0.012))
        w_out = np.clip(
            w_nom + np.array([d_yaw, d_pitch]),
            self._pbs.WAIST_LIMITS[:, 0],
            self._pbs.WAIST_LIMITS[:, 1],
        )
        out = dict(act)
        out["waist_joint_state"] = w_out.tolist()
        return out

    def actions(self, max_steps: int = 480) -> Iterator[dict[str, Any]]:
        """Yield velocity-limited, 30 Hz waist-damped ``collect.py`` actions."""
        l_arm_k, r_arm_k = self.arms["left"].arm_key, self.arms["right"].arm_key
        l_grip_k, r_grip_k = self.arms["left"].grip_key, self.arms["right"].grip_key
        for raw_act in run_episode_generator(self.read_observation, self.policy, max_steps=max_steps):
            mapped = {
                l_arm_k: np.asarray(raw_act["left_arm_joint_state"], dtype=np.float64),
                r_arm_k: np.asarray(raw_act["right_arm_joint_state"], dtype=np.float64),
                l_grip_k: np.asarray(raw_act["left_hand_joint_state"], dtype=np.float64),
                r_grip_k: np.asarray(raw_act["right_hand_joint_state"], dtype=np.float64),
                "waist_joint_state": list(raw_act["waist_joint_state"]),
                "lift_joint_state": list(raw_act["lift_joint_state"]),
            }
            is_loaded = self.policy.state in ("GRASP", "LIFT_CARRY", "TOUCHDOWN")
            active_k = self.arms[self.policy.side].arm_key
            for sub_act in self.limiter.step(mapped, loaded={active_k: is_loaded}):
                yield self._apply_30hz_waist_damper(sub_act)


def build_plugin_summary_metadata(
    hand_name: str,
    tracker: StageAttributionTracker,
    *,
    handoff_frame: int | None = None,
    physx_issues_count: int = 0,
) -> dict[str, Any]:
    """Standard metadata payload for ``Episode.summary()`` in ``scripts/datagen/plugins/<task>.py``."""
    expert_mode = dexhand_policy.resolve_expert_mode()
    return {
        "hand_name": hand_name,
        "expert_mode": expert_mode,
        "handoff_frame": handoff_frame,
        "physx_audit_warnings": int(physx_issues_count),
        "stage_attribution": {
            "ok": tracker.ok,
            "stages_ordered": list(tracker.stages_ordered),
            "steps_used": tracker.steps_used,
            "step_budget": tracker.step_budget,
            "first_failed_stage": tracker.first_failed_stage,
            "terminal_code": tracker.terminal_code,
            "outcomes": [o.to_dict() for o in tracker.outcomes],
        },
    }


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test Harness (verifies full FSM lifecycle without Isaac Sim)
# ---------------------------------------------------------------------------


def run_cpu_selftest(hand_name: str = "wuji_hand2_1") -> dict[str, Any]:
    """Simulate a realistic closed-loop kinematic + compliant-contact pick-and-place episode on CPU."""
    rot0_r, reach_r = canonical_side_grasp(hand_name, side="right", object_radius_m=0.030)

    cfg = ExpertTaskSpec(
        hand_name=hand_name,
        pick_side="right",
        right_only=True,
        object_radius_m=0.030,
        grip_up_m=0.114,
        seed=42,
        layout_id=0,
        recovery_prob=1.0,  # Force recovery trajectory path in self-test!
    )
    expert = StandardPickPlaceExpert(cfg, canonical_grasp_rot_w=rot0_r, reach_ee_m=reach_r)

    table_z = 0.75
    obj_pos = np.array([0.18, -0.34, table_z + 0.110], dtype=np.float64)
    obj_rot = Rotation.identity()
    place_xy = np.array([0.08, -0.45], dtype=np.float64)
    obstacles = ((np.array([0.13, -0.39]), table_z + 0.220, 0.032),)

    q_r = np.array([0.30, -0.65, -0.52, -0.82, 0.0, 0.0, 0.0], dtype=np.float64)
    q_l = np.array([0.30, +0.65, +0.52, -0.82, 0.0, 0.0, 0.0], dtype=np.float64)
    h_r = expert.hand_ctrl.ik.idle_template("open")
    h_l = expert.idle_hand_ctrl.ik.idle_template("open")
    waist = np.array([0.0, 0.02], dtype=np.float64)
    lift = 0.070

    attached_offset: np.ndarray | None = None
    max_left_drift = 0.0
    min_torso_clr = 1.0
    recorded_actions: list[dict[str, Any]] = []

    for step_i in range(420):
        # Simulate pre-contact 8 mm object nudge at step 35 to test closed-loop DESCEND tracking
        if step_i == 35 and expert.state in ("PRE_GRASP", "DESCEND"):
            obj_pos[:2] += np.array([-0.006, 0.005])

        pg_now, rg_now, _ = expert.wb_ik.fk_arm("right", q_r, waist=waist, lift=lift, reach=reach_r)
        grip_target = np.array([obj_pos[0], obj_pos[1], table_z + cfg.grip_up_m])
        in_grasp_zone = float(np.linalg.norm(pg_now - grip_target)) < 0.035

        forces = None
        h_meas = h_r.copy()
        if expert.state in ("GRASP", "LIFT_CARRY", "TOUCHDOWN") and (in_grasp_zone or attached_offset is not None):
            if expert._grasp_alpha >= 0.45 or expert.state != "GRASP":
                # Compliant surface resistance creates realistic joint lag & normal contact forces
                h_meas = 0.82 * h_r
                forces = {"thumb": 1.8, "index": 1.4, "middle": 1.5, "ring": 1.1, "pinky": 0.8}
                if attached_offset is None and expert._grasp_alpha >= 0.65:
                    attached_offset = obj_pos - pg_now

        if attached_offset is not None and expert.state in ("LIFT_CARRY", "TOUCHDOWN"):
            obj_pos = pg_now + attached_offset
            obj_pos[2] = max(table_z + 0.110, obj_pos[2])

        obs = ExpertObservation(
            step_idx=step_i,
            obj_pos_w=obj_pos.copy(),
            obj_rot_w=obj_rot,
            place_xy_w=place_xy,
            table_z_w=table_z,
            q_arm_meas=q_r.copy(),
            q_idle_arm_meas=q_l.copy(),
            q_hand_meas=h_meas,
            q_idle_hand_meas=h_l.copy(),
            waist_meas=waist.copy(),
            lift_meas=lift,
            finger_forces_N=forces,
            obstacles=obstacles,
        )
        act = expert.get_action(obs)
        recorded_actions.append(act)

        # Simulate damped PD plant tracking
        q_r = 0.25 * q_r + 0.75 * np.asarray(act["right_arm_joint_state"], float)
        q_l_cmd = np.asarray(act["left_arm_joint_state"], float)
        max_left_drift = max(max_left_drift, float(np.max(np.abs(q_l_cmd - q_l))))
        h_r = np.asarray(act["right_hand_joint_state"], float)
        waist = 0.20 * waist + 0.80 * np.asarray(act["waist_joint_state"], float)
        lift = 0.20 * lift + 0.80 * float(act["lift_joint_state"][0])
        min_torso_clr = min(min_torso_clr, float(hl.arm_torso_clearance(q_r, "right")))

        if expert.state == "DONE" and step_i > 80:
            break

    layout_sample = {
        "Room": {"table_height": table_z},
        "Generalization": {"place_target_xy": place_xy.tolist(), "desk_yaw_rad": 0.0},
        "Rigid": {
            "drinks": [
                {
                    "label": "target_drink",
                    "default_pos": [0.18, -0.34, table_z + 0.110],
                    "physics": {
                        "static_friction": 1.2,
                        "dynamic_friction": 1.0,
                        "torsional_patch_radius": 0.02,
                        "solver_position_iteration_count": 32,
                        "max_depenetration_velocity": 0.5,
                    },
                }
            ]
        },
    }
    reach_rep = audit_layout_reachability_and_physics(
        layout_sample,
        wb_solver=expert.wb_ik,
        canonical_grasp_rot_w=rot0_r,
        reach_ee_m=reach_r,
        side="right",
        grip_up_m=cfg.grip_up_m,
    )
    smooth_rep = audit_action_stream_smoothness(recorded_actions)
    issues = audit_layout_physx_contacts(layout_sample)
    summary = build_plugin_summary_metadata(hand_name, expert.tracker, physx_issues_count=len(issues))
    summary["final_state"] = expert.state
    summary["final_place_xy_err_m"] = round(float(np.linalg.norm(obj_pos[:2] - place_xy)), 5)
    summary["max_idle_left_drift_rad"] = round(max_left_drift, 8)
    summary["min_torso_clearance_m"] = round(min_torso_clr, 5)
    summary["layout_reachability_ok"] = reach_rep.ok
    summary["smoothness_ok"] = smooth_rep.ok
    summary["arm_sign_flip_ratio"] = round(smooth_rep.arm_sign_flip_ratio, 4)
    return summary


def audit_layout_files(
    paths: list[Path],
    hand_name: str = "wuji_hand2_1",
    side: str = "right",
) -> list[LayoutReachabilityReport]:
    """Run pure-CPU 10-DoF reachability + corridor + PhysX audit across layout JSON files."""
    wb = WholeBodyIKSolver(hand_name)
    rot0, reach = canonical_side_grasp(hand_name, side=side, object_radius_m=0.030)
    reports: list[LayoutReachabilityReport] = []
    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        rep = audit_layout_reachability_and_physics(
            doc, wb_solver=wb, canonical_grasp_rot_w=rot0, reach_ee_m=reach, side=side
        )
        reports.append(rep)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="Run pure-CPU closed-loop self-test")
    parser.add_argument("--hand", default="wuji_hand2_1", help="Registered hand name (or 'all')")
    parser.add_argument("--audit-layouts", nargs="*", help="Layout JSON files or directories to pre-screen on CPU")
    parser.add_argument("--side", default="right", choices=("left", "right"))
    args = parser.parse_args()
    if args.audit_layouts:
        json_files: list[Path] = []
        for item in args.audit_layouts:
            pt = Path(item)
            json_files.extend(sorted(pt.rglob("*.json")) if pt.is_dir() else [pt])
        reps = audit_layout_files(json_files, hand_name=args.hand, side=args.side)
        n_ok = sum(1 for r in reps if r.ok)
        print(f"[LAYOUT_AUDIT] hand={args.hand} side={args.side} passed={n_ok}/{len(reps)}")
        for p, r in zip(json_files, reps):
            if not r.ok or r.physx_issues:
                print(
                    f"  {p.name}: ok={r.ok} grasp={r.grasp_ok} carry={r.carry_ok} place={r.place_ok} "
                    f"corr={r.corridor_clearance_m * 1000:.0f}mm tilt={r.place_tilt_err_deg:.1f}deg "
                    f"physx_issues={len(r.physx_issues)}"
                )
    if args.selftest:
        all_hands = ("wuji_hand2_1", "sharpa_wave", "inspire_rh56dftp")
        hands = all_hands if args.hand == "all" else (args.hand, "sharpa_wave")
        for hn in dict.fromkeys(hands):
            res = run_cpu_selftest(hn)
            ok = (
                res["final_state"] == "DONE"
                and res["stage_attribution"]["ok"]
                and res["final_place_xy_err_m"] <= 0.020
                and res["max_idle_left_drift_rad"] == 0.0
                and res["min_torso_clearance_m"] >= 0.024
                and res["layout_reachability_ok"]
                and res["smoothness_ok"]
            )
            print(
                f"[SELFTEST {hn}] ok={ok} state={res['final_state']} "
                f"xy_err={res['final_place_xy_err_m'] * 1000:.2f}mm "
                f"min_clr={res['min_torso_clearance_m'] * 1000:.1f}mm "
                f"flip={res['arm_sign_flip_ratio']:.3f} "
                f"stages={[o['stage'] + ':' + o['code'] for o in res['stage_attribution']['outcomes']]}"
            )
            if not ok:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
